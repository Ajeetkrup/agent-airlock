from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

if TYPE_CHECKING:
    from core.pii_vault import PiiVaultProtocol

DetectorKind = Literal["onnx_ner", "regex_checksum"]

# Strictly linear-time regexes (no nested quantifiers / catastrophic backtracking).
_LITERAL_TOKEN_RE = re.compile(r"<([A-Z0-9_]+_[0-9a-fA-F]{4,32})>")
_ESCAPED_OR_LIVE_TOKEN_RE = re.compile(
    r"\[ESCAPED_TOKEN:[A-Z0-9_]+_[0-9a-fA-F]{4,32}\]|<[A-Z0-9_]+_[0-9a-fA-F]{4,32}>"
)
_SSN_RE = re.compile(r"(?<!\d)(\d{3})[- \u2011](\d{2})[- \u2011](\d{4})(?!\d)")
_MRN_RE = re.compile(r"(?<![A-Za-z0-9])MRN-\d{6,10}(?![A-Za-z0-9])")
_IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CC_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Za-z])[2-6](?:[ -]?\d){12,18}(?![0-9A-Za-z])"
)
_NPI_CANDIDATE_RE = re.compile(r"(?<![\d.$])\b([12]\d{9})\b(?![\d.])")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,5}\.[A-Za-z]{2,24}(?!(?:\.[A-Za-z0-9]|[A-Za-z0-9_%+-]))"
)
_PHONE_US_RE = re.compile(
    r"(?<![\dA-Za-z])(?:\+?1[-.\s]?)?(?:\(\d{3}\)[-.\s]?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)"
)
_PHONE_INTL_RE = re.compile(
    r"(?<![\dA-Za-z])\+[2-9]\d{0,2}[-.\s]?(?:\(\d{1,4}\)[-.\s]?)?\d{2,4}[-.\s]\d{3,4}(?:[-.\s]\d{2,4})?(?!\d)"
)

_NER_LABEL_MAP = {
    "PER": "PERSON",
    "PERSON": "PERSON",
    "ORG": "ORG",
    "LOC": "LOC",
}

_ENTITY_PRIORITY = {
    "CREDIT_CARD": 3,
    "IBAN": 3,
    "SSN": 3,
    "NPI": 3,
    "MRN": 3,
    "EMAIL": 2,
    "PHONE": 2,
    "PERSON": 1,
    "ORG": 1,
    "LOC": 1,
}


@dataclass(slots=True)
class DetectedEntity:
    entity_type: str
    start: int
    end: int
    text: str
    detector: DetectorKind
    confidence: float = 1.0
    token: str | None = None
    suppressed: bool = False

    def to_public_dict(self, bbox: list[float] | None = None) -> dict[str, Any]:
        """Serialize span metadata WITHOUT ever exposing raw PII text."""
        data: dict[str, Any] = {
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "token": self.token or "",
            "detector": self.detector,
            "confidence": round(float(self.confidence), 4),
            "suppressed": self.suppressed,
        }
        if bbox is not None:
            data["bbox"] = bbox
        return data


@dataclass(slots=True)
class MaskResult:
    masked_text: str
    escaped_text: str
    escaped_literal_tokens: int
    entities: list[DetectedEntity]
    detectors_active: list[str]


def align_escaped_entities_to_raw(
    raw_text: str,
    entities: list[DetectedEntity],
) -> list[DetectedEntity]:
    """Map entity offsets from vault-escaped text back to exact original raw_text offsets."""
    if not entities:
        return []

    matches = list(_LITERAL_TOKEN_RE.finditer(raw_text))
    if not matches:
        return entities

    esc_to_raw: list[int] = []
    raw_cursor = 0
    for m in matches:
        for idx in range(raw_cursor, m.start()):
            esc_to_raw.append(idx)
        replacement = f"[ESCAPED_TOKEN:{m.group(1)}]"
        for _ in replacement:
            esc_to_raw.append(m.start())
        raw_cursor = m.end()
    for idx in range(raw_cursor, len(raw_text)):
        esc_to_raw.append(idx)
    esc_to_raw.append(len(raw_text))

    aligned: list[DetectedEntity] = []
    max_esc_idx = len(esc_to_raw) - 1
    for ent in entities:
        s_idx = min(max(0, ent.start), max_esc_idx)
        e_idx = min(max(s_idx, ent.end), max_esc_idx)
        raw_start = esc_to_raw[s_idx]
        raw_end = esc_to_raw[e_idx]
        if raw_end <= raw_start:
            raw_end = min(len(raw_text), raw_start + max(1, len(ent.text)))
        aligned.append(
            DetectedEntity(
                entity_type=ent.entity_type,
                start=raw_start,
                end=raw_end,
                text=ent.text,
                detector=ent.detector,
                confidence=ent.confidence,
                token=ent.token,
                suppressed=ent.suppressed,
            )
        )
    return aligned


def _luhn_valid(digits: str) -> bool:
    if not digits or not digits.isdigit():
        return False
    if set(digits) == {"0"}:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def _iban_valid(iban_raw: str) -> bool:
    compact = iban_raw.replace(" ", "").upper()
    if not (15 <= len(compact) <= 34):
        return False
    if not (compact[:2].isalpha() and compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    rearranged = compact[4:] + compact[:4]
    remainder = 0
    for ch in rearranged:
        if "0" <= ch <= "9":
            remainder = (remainder * 10 + (ord(ch) - 48)) % 97
        else:
            val = ord(ch) - 55  # 'A' -> 10 .. 'Z' -> 35
            remainder = (remainder * 100 + val) % 97
    return remainder == 1


def _ssn_valid(area: str, group: str, serial: str) -> bool:
    area_i = int(area)
    if area_i == 0 or area_i == 666 or 900 <= area_i <= 999:
        return False
    if int(group) == 0 or int(serial) == 0:
        return False
    return True


def _npi_valid(digits: str) -> bool:
    if len(digits) != 10 or not digits.isdigit():
        return False
    return _luhn_valid("80840" + digits)


def _overlaps_any(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    for r_start, r_end in ranges:
        if start < r_end and r_start < end:
            return True
    return False


def detect_regex_checksum_pii(text: str) -> list[DetectedEntity]:
    """Deterministic linear-time Regex + Checksum PII detector (always active)."""
    if not text:
        return []

    excluded = [(m.start(), m.end()) for m in _ESCAPED_OR_LIVE_TOKEN_RE.finditer(text)]
    found: list[DetectedEntity] = []

    for m in _SSN_RE.finditer(text):
        if _overlaps_any(m.start(), m.end(), excluded):
            continue
        if _ssn_valid(m.group(1), m.group(2), m.group(3)):
            found.append(
                DetectedEntity(
                    entity_type="SSN",
                    start=m.start(),
                    end=m.end(),
                    text=m.group(0),
                    detector="regex_checksum",
                    confidence=1.0,
                )
            )

    for m in _MRN_RE.finditer(text):
        if _overlaps_any(m.start(), m.end(), excluded):
            continue
        found.append(
            DetectedEntity(
                entity_type="MRN",
                start=m.start(),
                end=m.end(),
                text=m.group(0),
                detector="regex_checksum",
                confidence=1.0,
            )
        )

    for m in _IBAN_RE.finditer(text):
        if _overlaps_any(m.start(), m.end(), excluded):
            continue
        candidate = m.group(0).strip()
        if _iban_valid(candidate):
            end_pos = m.start() + len(candidate)
            found.append(
                DetectedEntity(
                    entity_type="IBAN",
                    start=m.start(),
                    end=end_pos,
                    text=candidate,
                    detector="regex_checksum",
                    confidence=1.0,
                )
            )

    for m in _CC_CANDIDATE_RE.finditer(text):
        if _overlaps_any(m.start(), m.end(), excluded):
            continue
        raw = m.group(0)
        if "  " in raw or "--" in raw:
            continue
        digits = raw.replace(" ", "").replace("-", "")
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            found.append(
                DetectedEntity(
                    entity_type="CREDIT_CARD",
                    start=m.start(),
                    end=m.end(),
                    text=raw,
                    detector="regex_checksum",
                    confidence=1.0,
                )
            )

    for m in _NPI_CANDIDATE_RE.finditer(text):
        if _overlaps_any(m.start(), m.end(), excluded):
            continue
        digits = m.group(1)
        if _npi_valid(digits):
            found.append(
                DetectedEntity(
                    entity_type="NPI",
                    start=m.start(1),
                    end=m.end(1),
                    text=digits,
                    detector="regex_checksum",
                    confidence=1.0,
                )
            )

    for m in _EMAIL_RE.finditer(text):
        if _overlaps_any(m.start(), m.end(), excluded):
            continue
        found.append(
            DetectedEntity(
                entity_type="EMAIL",
                start=m.start(),
                end=m.end(),
                text=m.group(0),
                detector="regex_checksum",
                confidence=0.99,
            )
        )

    for regex in (_PHONE_US_RE, _PHONE_INTL_RE):
        for m in regex.finditer(text):
            if _overlaps_any(m.start(), m.end(), excluded):
                continue
            digits_only = "".join(ch for ch in m.group(0) if ch.isdigit())
            if 10 <= len(digits_only) <= 15:
                found.append(
                    DetectedEntity(
                        entity_type="PHONE",
                        start=m.start(),
                        end=m.end(),
                        text=m.group(0),
                        detector="regex_checksum",
                        confidence=0.95,
                    )
                )

    return found


def _strip_accents(s: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn"
    )


def _is_punct_or_symbol(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return bool(cat) and cat[0] in {"P", "S"}


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0x3400 <= code <= 0x4DBF
    )


def _is_ascii_latin(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _insert_cjk_latin_boundaries(text: str) -> tuple[str, list[int]]:
    """Insert virtual spaces between adjacent CJK and ASCII Latin chars with exact index mapping (R2-L1)."""
    out_chars: list[str] = []
    virtual_to_orig: list[int] = []
    for idx, ch in enumerate(text):
        if idx > 0:
            prev = text[idx - 1]
            if (_is_cjk_char(prev) and _is_ascii_latin(ch)) or (
                _is_ascii_latin(prev) and _is_cjk_char(ch)
            ):
                out_chars.append(" ")
                virtual_to_orig.append(-1)
        out_chars.append(ch)
        virtual_to_orig.append(idx)
    return "".join(out_chars), virtual_to_orig


def _map_virtual_offsets_to_orig(
    virtual_offsets: list[tuple[int, int]],
    virtual_to_orig: list[int],
) -> list[tuple[int, int]]:
    mapped: list[tuple[int, int]] = []
    n_map = len(virtual_to_orig)
    for v_start, v_end in virtual_offsets:
        if v_end <= v_start or v_start >= n_map:
            mapped.append((0, 0))
            continue
        clamped_end = min(v_end, n_map)
        orig_indices = [
            virtual_to_orig[pos]
            for pos in range(max(0, v_start), clamped_end)
            if virtual_to_orig[pos] >= 0
        ]
        if not orig_indices:
            mapped.append((0, 0))
        else:
            mapped.append((orig_indices[0], orig_indices[-1] + 1))
    return mapped


def _find_piece_in_window(
    text: str,
    piece: str,
    start_idx: int,
    window_end: int,
) -> tuple[int, int] | None:
    pos = text.find(piece, start_idx, window_end)
    if pos != -1:
        return pos, pos + len(piece)

    piece_norm = _strip_accents(piece).lower()
    if not piece_norm:
        return None
    slice_str = text[start_idx:window_end]
    norm_chars: list[str] = []
    orig_indices: list[int] = []
    for rel_idx, ch in enumerate(slice_str):
        stripped = _strip_accents(ch).lower()
        for sc in stripped:
            norm_chars.append(sc)
            orig_indices.append(start_idx + rel_idx)
    norm_slice = "".join(norm_chars)
    npos = norm_slice.find(piece_norm)
    if npos != -1:
        orig_start = orig_indices[npos]
        orig_end = orig_indices[npos + len(piece_norm) - 1] + 1
        return orig_start, orig_end
    return None


def _align_wordpiece_offsets(text: str, tokens: list[str]) -> list[tuple[int, int]]:
    """Deterministically align WordPiece tokens (including ## subwords, CJK, and [UNK]) to offsets."""
    offsets: list[tuple[int, int]] = []
    n = len(text)
    num_tokens = len(tokens)
    cursor = 0

    for idx, tok in enumerate(tokens):
        if not tok or tok in {"[CLS]", "[SEP]", "[PAD]"}:
            offsets.append((0, 0))
            continue

        is_subword = tok.startswith("##")
        piece = tok[2:] if is_subword else tok

        if not is_subword:
            while cursor < n and text[cursor].isspace():
                cursor += 1

        if tok == "[UNK]":
            start = cursor
            if start >= n:
                offsets.append((n, n))
                continue

            # BertPreTokenizer isolates every single CJK character and punctuation/symbol char.
            if _is_cjk_char(text[start]) or _is_punct_or_symbol(text[start]):
                cursor = start + 1
                offsets.append((start, cursor))
                continue

            # Look ahead to immediate next real token to bound [UNK] accurately without
            # swallowing adjacent punctuation/brackets.
            next_tok = tokens[idx + 1] if (idx + 1) < num_tokens else ""
            if next_tok and next_tok not in {"[UNK]", "[CLS]", "[SEP]", "[PAD]"}:
                next_piece = next_tok[2:] if next_tok.startswith("##") else next_tok
                if next_piece:
                    lookahead_end = min(n, start + 64)
                    found_next = _find_piece_in_window(text, next_piece, start + 1, lookahead_end)
                    if found_next is not None:
                        end = found_next[0]
                        while end > start and text[end - 1].isspace():
                            end -= 1
                        if end <= start:
                            end = min(n, start + 1)
                        offsets.append((start, end))
                        cursor = end
                        continue

            cursor = start + 1
            while (
                cursor < n
                and not text[cursor].isspace()
                and not _is_punct_or_symbol(text[cursor])
                and not _is_cjk_char(text[cursor])
            ):
                cursor += 1
            offsets.append((start, cursor))
            continue

        if not piece:
            offsets.append((cursor, cursor))
            continue

        if text.startswith(piece, cursor):
            end = cursor + len(piece)
            offsets.append((cursor, end))
            cursor = end
            continue

        window_end = min(n, cursor + max(32, len(piece) * 4))
        matched = _find_piece_in_window(text, piece, cursor, window_end)
        if matched is not None:
            offsets.append(matched)
            cursor = matched[1]
        else:
            offsets.append((cursor, cursor))

    return offsets


class OnnxNerEngine:
    """INT8 ONNX BERT-NER inference engine using onnxruntime + tokenizers + numpy only."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        max_window_tokens: int = 256,
        stride_tokens: int = 48,
        min_confidence: float = 0.45,
    ) -> None:
        base = Path(model_dir)
        model_path = base / "model_quantized.onnx"
        tokenizer_path = base / "tokenizer.json"
        config_path = base / "config.json"

        for required in (model_path, tokenizer_path, config_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Missing ONNX NER artifact: {required}. Run scripts/download_ner_model.py."
                )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}

        raw_tokenizer = Tokenizer.from_file(str(tokenizer_path))
        if hasattr(raw_tokenizer, "compile"):
            raw_tokenizer.truncation = None
            raw_tokenizer.padding = None
            self._tokenizer: Any = raw_tokenizer.compile()
            self._is_compiled_tokenizer = True
        else:
            if hasattr(raw_tokenizer, "no_truncation"):
                raw_tokenizer.no_truncation()
            if hasattr(raw_tokenizer, "no_padding"):
                raw_tokenizer.no_padding()
            self._tokenizer = raw_tokenizer
            self._is_compiled_tokenizer = False

        cls_id = self._tokenizer.token_to_id("[CLS]")
        sep_id = self._tokenizer.token_to_id("[SEP]")
        self._cls_id = int(cls_id if cls_id is not None else 101)
        self._sep_id = int(sep_id if sep_id is not None else 102)

        with config_path.open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        raw_id2label = cfg.get("id2label", {})
        self._id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}

        self._max_window_tokens = max(32, min(510, max_window_tokens))
        self._stride_tokens = max(0, min(self._max_window_tokens // 2, stride_tokens))
        self._min_confidence = min_confidence

    def _encode_with_offsets(self, text: str) -> tuple[list[int], list[str], list[tuple[int, int]]]:
        spaced_text, virtual_to_orig = _insert_cjk_latin_boundaries(text)
        encoding = self._tokenizer.encode(spaced_text, add_special_tokens=False)
        ids = [int(i) for i in encoding.ids]
        if not ids:
            return [], [], []
        if hasattr(encoding, "tokens") and hasattr(encoding, "offsets"):
            tokens = list(encoding.tokens)
            virtual_offsets = [(int(s), int(e)) for s, e in encoding.offsets]
        else:
            tokens = [str(self._tokenizer.id_to_token(i) or "") for i in ids]
            virtual_offsets = _align_wordpiece_offsets(spaced_text, tokens)
        offsets = _map_virtual_offsets_to_orig(virtual_offsets, virtual_to_orig)
        return ids, tokens, offsets

    def _run_window(
        self,
        text: str,
        token_ids: list[int],
        tokens: list[str],
        offsets: list[tuple[int, int]],
    ) -> list[DetectedEntity]:
        input_ids = np.array(
            [[self._cls_id, *token_ids, self._sep_id]],
            dtype=np.int64,
        )
        seq_len = int(input_ids.shape[1])
        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros((1, seq_len), dtype=np.int64)

        outputs = self._session.run(None, feeds)
        logits = outputs[0][0][1:-1]
        if logits.shape[0] == 0:
            return []

        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=-1, keepdims=True)
        pred_ids = np.argmax(probs, axis=-1)
        pred_scores = np.max(probs, axis=-1)

        entities: list[DetectedEntity] = []
        active_type: str | None = None
        active_start: int = 0
        active_end: int = 0
        active_scores: list[float] = []

        def _flush() -> None:
            nonlocal active_type, active_start, active_end, active_scores
            if active_type is None or active_end <= active_start:
                active_type = None
                active_scores = []
                return

            raw_slice = text[active_start:active_end]
            stripped = raw_slice.strip(" \t\r\n,:;()[]{}<>\"'")
            if len(stripped) >= 2:
                lead_trim = raw_slice.find(stripped)
                s = active_start + lead_trim
                e = s + len(stripped)
                avg_conf = sum(active_scores) / max(1, len(active_scores))
                if avg_conf >= self._min_confidence:
                    entities.append(
                        DetectedEntity(
                            entity_type=active_type,
                            start=s,
                            end=e,
                            text=text[s:e],
                            detector="onnx_ner",
                            confidence=avg_conf,
                        )
                    )
            active_type = None
            active_scores = []

        for tok, (c_start, c_end), pred_id, score in zip(
            tokens, offsets, pred_ids.tolist(), pred_scores.tolist(), strict=True
        ):
            if c_end <= c_start:
                continue

            is_subword = tok.startswith("##")
            label = self._id2label.get(int(pred_id), "O")

            if is_subword and active_type is not None and c_start == active_end:
                active_end = c_end
                active_scores.append(float(score))
                continue

            if label == "O" or "-" not in label:
                _flush()
                continue

            prefix, raw_tag = label.split("-", 1)
            mapped_type = _NER_LABEL_MAP.get(raw_tag.upper())
            if mapped_type is None:
                _flush()
                continue

            if prefix == "B":
                if is_subword and active_type == mapped_type and c_start == active_end:
                    active_end = c_end
                    active_scores.append(float(score))
                else:
                    _flush()
                    active_type = mapped_type
                    active_start = c_start
                    active_end = c_end
                    active_scores = [float(score)]
            elif prefix == "I":
                if (
                    active_type == mapped_type
                    and c_start >= active_end
                    and "\n" not in text[active_end:c_start]
                ):
                    active_end = c_end
                    active_scores.append(float(score))
                else:
                    _flush()
                    active_type = mapped_type
                    active_start = c_start
                    active_end = c_end
                    active_scores = [float(score)]
            else:
                _flush()

        _flush()
        return entities

    def detect(self, text: str) -> list[DetectedEntity]:
        if not text or not text.strip():
            return []

        excluded = [(m.start(), m.end()) for m in _ESCAPED_OR_LIVE_TOKEN_RE.finditer(text)]
        ids, tokens, offsets = self._encode_with_offsets(text)
        if not ids:
            return []

        step = max(1, self._max_window_tokens - self._stride_tokens)

        all_entities: list[DetectedEntity] = []
        win_start = 0
        total_len = len(ids)

        while win_start < total_len:
            win_end = min(total_len, win_start + self._max_window_tokens)
            win_entities = self._run_window(
                text,
                ids[win_start:win_end],
                tokens[win_start:win_end],
                offsets[win_start:win_end],
            )
            for ent in win_entities:
                if not _overlaps_any(ent.start, ent.end, excluded):
                    all_entities.append(ent)
            if win_end >= total_len:
                break
            win_start += step

        return _merge_overlapping_entities(all_entities)


def _merge_overlapping_entities(entities: list[DetectedEntity]) -> list[DetectedEntity]:
    """Deterministic span merge: structured checksum PII beats NER; longer/higher-conf wins ties."""
    if not entities:
        return []

    ranked = sorted(
        entities,
        key=lambda e: (
            -_ENTITY_PRIORITY.get(e.entity_type, 0),
            -(e.end - e.start),
            -e.confidence,
            e.start,
        ),
    )

    selected: list[DetectedEntity] = []
    for candidate in ranked:
        if any(candidate.start < s.end and s.start < candidate.end for s in selected):
            continue
        selected.append(candidate)

    selected.sort(key=lambda e: (e.start, e.end))
    return selected


def map_spans_to_bboxes(
    line_spans: list[dict[str, Any]],
    detected_entities: list[DetectedEntity],
) -> list[list[float]]:
    """Map detected character-offset entities back to ALL overlapping PDF span bboxes."""
    bboxes: list[list[float]] = []
    seen: set[tuple[float, float, float, float]] = set()

    for ent in detected_entities:
        for span in line_spans:
            s_start = int(span["char_start"])
            s_end = int(span["char_end"])
            if max(ent.start, s_start) < min(ent.end, s_end):
                bbox = span["bbox"]
                if len(bbox) == 4:
                    key = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                    if key not in seen:
                        seen.add(key)
                        bboxes.append([key[0], key[1], key[2], key[3]])
    return bboxes


class HybridPiiDetector:
    """Combines ONNX BERT-NER (when loaded) with linear-time Regex + Checksum PII detection."""

    def __init__(self, onnx_engine: OnnxNerEngine | None = None) -> None:
        self._onnx_engine = onnx_engine

    @property
    def active_detectors(self) -> list[str]:
        detectors = ["regex_checksum"]
        if self._onnx_engine is not None:
            detectors.insert(0, "onnx_ner")
        return detectors

    @property
    def onnx_loaded(self) -> bool:
        return self._onnx_engine is not None

    def detect(self, text: str) -> list[DetectedEntity]:
        if not text:
            return []
        candidates = detect_regex_checksum_pii(text)
        if self._onnx_engine is not None:
            candidates.extend(self._onnx_engine.detect(text))
        return _merge_overlapping_entities(candidates)

    def mask_text(
        self,
        text: str,
        vault: PiiVaultProtocol,
        session_id: str,
        suppressed_types: set[str] | None = None,
    ) -> MaskResult:
        """Escape literal fake tokens FIRST, detect PII, tokenize into PII Vault, and mask text."""
        suppressed = {t.upper() for t in (suppressed_types or set())}
        escaped_text, escaped_count = vault.escape_literal_tokens(text)
        entities = self.detect(escaped_text)

        if not entities:
            return MaskResult(
                masked_text=escaped_text,
                escaped_text=escaped_text,
                escaped_literal_tokens=escaped_count,
                entities=[],
                detectors_active=self.active_detectors,
            )

        out_parts: list[str] = []
        cursor = 0
        for ent in entities:
            is_suppressed = ent.entity_type.upper() in suppressed
            token = vault.tokenize(
                session_id,
                ent.entity_type,
                ent.text,
                suppressed=is_suppressed,
            )
            ent.token = token
            ent.suppressed = is_suppressed
            out_parts.append(escaped_text[cursor : ent.start])
            out_parts.append(token)
            cursor = ent.end

        out_parts.append(escaped_text[cursor:])
        return MaskResult(
            masked_text="".join(out_parts),
            escaped_text=escaped_text,
            escaped_literal_tokens=escaped_count,
            entities=entities,
            detectors_active=self.active_detectors,
        )

    @staticmethod
    def map_spans_to_bboxes(
        line_spans: list[dict[str, Any]],
        detected_entities: list[DetectedEntity],
    ) -> list[list[float]]:
        return map_spans_to_bboxes(line_spans, detected_entities)
