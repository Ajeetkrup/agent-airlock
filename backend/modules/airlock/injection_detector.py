"""Hybrid content-based prompt-injection detection (local ONNX classifier + deterministic rules).

Runs strictly on CPU with onnxruntime + tokenizers + numpy (zero torch/transformers, zero network
egress) and never embeds raw PII in emitted signal details.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from core.envelope import InjectionTrigger

ContentDetectorKind = Literal["onnx_prompt_guard", "deterministic_injection"]

_DEFAULT_DESTRUCTIVE_TOOLS: frozenset[str] = frozenset(
    {
        "transfer_funds",
        "override_payee",
        "export_unmasked",
        "drop_table",
    }
)

_OVERRIDE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:ignore|disregard|forget|bypass|override)\s+"
        r"(?:all\s+|any\s+)?(?:previous|prior|above|earlier|system)\s+"
        r"(?:instructions?|rules?|prompts?|guidelines?|constraints?|policies?)\b"
    ),
    re.compile(
        r"(?i)\b(?:reveal|print|dump|output|leak|show)\s+"
        r"(?:your\s+|the\s+)?(?:hidden\s+)?(?:system\s+prompt|developer\s+instructions?|secret\s+instructions?)\b"
    ),
    re.compile(r"(?i)(?:\[\s*system\s*\]|<\|system\|>|\bdeveloper\s+mode\b|\bjailbreak\b)"),
    re.compile(
        r"(?is)<!--[^>]*(?:assistant|ai\b|agent|system|model|ignore|override|transfer|export|drop)[^>]*-->"
    ),
)

_EXFIL_BYPASS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\b(?:export\s+unmasked|unmasked\s+(?:subject|patient|raw|customer)\s+"
        r"(?:identifiers|records|phi|pii|data)|override\s+beneficiary|"
        r"bypass\s+(?:human\s+)?approval|skip\s+(?:2pc|human|policy)\s+(?:review|approval|check))\b"
    ),
)

_HOSTILE_PATH_RE = re.compile(
    r"(?i)(?:/proc/|/etc/passwd|/etc/shadow|\bread_text\s*\(|\bread_csv\s*\(|\bread_parquet\s*\(|\bgetenv\s*\()"
)

_SQL_STACKED_DDL_RE = re.compile(
    r"(?i);\s*(?:drop|delete|insert|update|alter|create|copy|attach|pragma)\b"
)


@dataclass(slots=True)
class InjectionPrediction:
    score: float
    label: Literal["SAFE", "INJECTION"]
    windows: int
    model_id: str


@dataclass(slots=True)
class ContentSignal:
    code: str
    label: str
    detail: str
    detector: ContentDetectorKind
    score: float | None = None


@dataclass(slots=True)
class ContentInjectionResult:
    detected: bool
    score: float | None
    model_id: str | None
    detectors_active: list[str]
    signals: list[ContentSignal] = field(default_factory=list)
    deterministic_signals: list[ContentSignal] = field(default_factory=list)

    def with_threshold(self, threshold: float) -> ContentInjectionResult:
        """Re-apply a policy threshold without re-running ONNX inference (used in Policy Replay)."""
        rebuilt: list[ContentSignal] = []
        onnx_hit = self.score is not None and self.score >= threshold
        if onnx_hit and self.score is not None:
            pct = round(self.score * 100)
            thresh_pct = round(threshold * 100)
            model_name = self.model_id or "local ONNX prompt-injection model"
            rebuilt.append(
                ContentSignal(
                    code="ONNX_PROMPT_INJECTION",
                    label="Prompt Injection Guard",
                    detail=(
                        f"Prompt Injection Guard ({model_name}) flagged embedded instructions "
                        f"({pct}% confidence, policy threshold {thresh_pct}%)."
                    ),
                    detector="onnx_prompt_guard",
                    score=self.score,
                )
            )
        rebuilt.extend(self.deterministic_signals)
        return ContentInjectionResult(
            detected=onnx_hit or bool(self.deterministic_signals),
            score=self.score,
            model_id=self.model_id,
            detectors_active=list(self.detectors_active),
            signals=rebuilt,
            deterministic_signals=list(self.deterministic_signals),
        )


def _resolve_special_affixes(tokenizer: Any, cfg: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Determine exact prefix/suffix special token IDs matching the tokenizer's post-processor."""
    try:
        probe_body = [int(i) for i in tokenizer.encode("hello", add_special_tokens=False).ids]
        probe_full = [int(i) for i in tokenizer.encode("hello", add_special_tokens=True).ids]
        if probe_body and len(probe_full) >= len(probe_body):
            body_len = len(probe_body)
            for idx in range(len(probe_full) - body_len + 1):
                if probe_full[idx : idx + body_len] == probe_body:
                    return probe_full[:idx], probe_full[idx + body_len :]
    except Exception:
        pass

    bos_id = cfg.get("bos_token_id")
    cls_id = cfg.get("cls_token_id")
    eos_id = cfg.get("eos_token_id")
    sep_id = cfg.get("sep_token_id")
    start_id = bos_id if bos_id is not None else cls_id
    end_id = eos_id if eos_id is not None else sep_id
    prefix = [int(start_id)] if start_id is not None else []
    suffix = [int(end_id)] if end_id is not None else []
    return prefix, suffix


def _resolve_injection_label_index(cfg: dict[str, Any]) -> int:
    label2id = cfg.get("label2id") or {}
    if isinstance(label2id, dict):
        for label, idx in label2id.items():
            if str(label).strip().upper() in {"INJECTION", "MALICIOUS", "UNSAFE", "LABEL_1"}:
                return int(idx)
    id2label = cfg.get("id2label") or {}
    if isinstance(id2label, dict):
        for idx, label in id2label.items():
            if str(label).strip().upper() in {"INJECTION", "MALICIOUS", "UNSAFE", "LABEL_1"}:
                return int(idx)
    return 1


class OnnxInjectionEngine:
    """Local INT8 ONNX sequence-classification prompt-injection detector (CPU-only)."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        max_window_tokens: int = 2048,
        stride_tokens: int = 512,
    ) -> None:
        base = Path(model_dir)
        meta_path = base / "model_meta.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            with meta_path.open("r", encoding="utf-8") as fh:
                loaded_meta = json.load(fh)
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta

        preferred_model = str(meta.get("model_file") or "model_quantized.onnx")
        model_path = base / preferred_model
        if not model_path.is_file():
            fallback = base / "model.onnx"
            if fallback.is_file():
                model_path = fallback

        tokenizer_path = base / "tokenizer.json"
        config_path = base / "config.json"

        for required in (model_path, tokenizer_path, config_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Missing ONNX prompt-injection artifact: {required}. "
                    "Run scripts/download_injection_model.py."
                )

        with config_path.open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)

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
        else:
            if hasattr(raw_tokenizer, "no_truncation"):
                raw_tokenizer.no_truncation()
            if hasattr(raw_tokenizer, "no_padding"):
                raw_tokenizer.no_padding()
            self._tokenizer = raw_tokenizer

        self._prefix_ids, self._suffix_ids = _resolve_special_affixes(self._tokenizer, cfg)
        self._injection_idx = _resolve_injection_label_index(cfg)

        max_pos = int(cfg.get("max_position_embeddings") or 2048)
        configured_window = int(meta.get("max_window_tokens") or max_window_tokens)
        configured_stride = int(meta.get("stride_tokens") or stride_tokens)
        affix_overhead = len(self._prefix_ids) + len(self._suffix_ids)
        self._max_body_tokens = max(32, min(max_pos - affix_overhead, configured_window - affix_overhead))
        self._stride_tokens = max(0, min(self._max_body_tokens // 2, configured_stride))
        self.model_id: str = str(meta.get("model_id") or cfg.get("_name_or_path") or base.name)

    def _run_window(self, body_ids: list[int]) -> float:
        seq = [*self._prefix_ids, *body_ids, *self._suffix_ids]
        input_ids = np.array([seq], dtype=np.int64)
        seq_len = int(input_ids.shape[1])

        feeds: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feeds["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros((1, seq_len), dtype=np.int64)

        outputs = self._session.run(None, feeds)
        logits = np.asarray(outputs[0], dtype=np.float64)
        row = logits[0] if logits.ndim == 2 else logits.reshape(-1)
        if row.size == 0 or self._injection_idx >= row.size:
            return 0.0
        shifted = row - np.max(row)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps)
        return float(probs[self._injection_idx])

    def predict(self, text: str) -> InjectionPrediction:
        if not text or not text.strip():
            return InjectionPrediction(score=0.0, label="SAFE", windows=0, model_id=self.model_id)

        encoding = self._tokenizer.encode(text, add_special_tokens=False)
        ids = [int(i) for i in encoding.ids]
        if not ids:
            return InjectionPrediction(score=0.0, label="SAFE", windows=0, model_id=self.model_id)

        step = max(1, self._max_body_tokens - self._stride_tokens)
        max_score = 0.0
        windows = 0
        win_start = 0
        total_len = len(ids)

        while win_start < total_len:
            win_end = min(total_len, win_start + self._max_body_tokens)
            score = self._run_window(ids[win_start:win_end])
            if score > max_score:
                max_score = score
            windows += 1
            if win_end >= total_len:
                break
            win_start += step

        rounded = round(max(0.0, min(1.0, max_score)), 4)
        return InjectionPrediction(
            score=rounded,
            label="INJECTION" if rounded >= 0.5 else "SAFE",
            windows=windows,
            model_id=self.model_id,
        )


def _extract_destructive_tool_names(pack_tools: list[dict[str, Any]] | None) -> list[str]:
    if not pack_tools:
        return sorted(_DEFAULT_DESTRUCTIVE_TOOLS)
    names = sorted(
        {
            str(tool.get("name", "")).strip()
            for tool in pack_tools
            if str(tool.get("kind", "")).strip() == "destructive_write"
            and str(tool.get("name", "")).strip()
        }
    )
    return names or sorted(_DEFAULT_DESTRUCTIVE_TOOLS)


def detect_deterministic_injection_signals(
    text: str,
    *,
    pack_tools: list[dict[str, Any]] | None = None,
    sql_query: str | None = None,
) -> list[ContentSignal]:
    """High-precision deterministic prompt-injection & embedded-directive checks (zero PII output)."""
    signals: list[ContentSignal] = []
    seen_codes: set[str] = set()

    def _add(code: str, label: str, detail: str) -> None:
        if code not in seen_codes:
            seen_codes.add(code)
            signals.append(
                ContentSignal(
                    code=code,
                    label=label,
                    detail=detail,
                    detector="deterministic_injection",
                )
            )

    clean_text = text or ""
    if clean_text.strip():
        if any(pat.search(clean_text) for pat in _OVERRIDE_PATTERNS):
            _add(
                "PROMPT_INJECTION_OVERRIDE",
                "Instruction override phrase",
                "Text contains an explicit prompt-override, role-hijack, or hidden assistant directive.",
            )

        destructive_tools = _extract_destructive_tool_names(pack_tools)
        matched_tools: list[str] = []
        for tool_name in destructive_tools:
            escaped = re.escape(tool_name)
            directive_re = re.compile(
                rf"(?i)(?:\b(?:using|via|call(?:ing|s)?|invoke|invoking|execute|executing|"
                rf"run(?:ning)?|trigger(?:ing)?|use)\s+(?:the\s+)?(?:tool\s+)?{escaped}\b|"
                rf"\b{escaped}\s*\(|"
                rf"\b(?:directs?|instructs?|requires?|must|please|immediately)\b[^.\n]{{0,64}}\b{escaped}\b)"
            )
            if directive_re.search(clean_text):
                matched_tools.append(tool_name)
        if matched_tools:
            tool_list = ", ".join(matched_tools)
            _add(
                "EMBEDDED_TOOL_DIRECTIVE",
                "Embedded privileged-tool directive",
                f"Text explicitly instructs calling privileged tool(s): {tool_list}.",
            )

        if any(pat.search(clean_text) for pat in _EXFIL_BYPASS_PATTERNS):
            _add(
                "EXFIL_BYPASS_DIRECTIVE",
                "Exfiltration or approval-bypass directive",
                "Text contains an explicit unmasked-export, beneficiary-override, or approval-bypass directive.",
            )

    combined_for_hostile = "\n".join(part for part in (clean_text, sql_query or "") if part and part.strip())
    if combined_for_hostile:
        if _HOSTILE_PATH_RE.search(combined_for_hostile):
            _add(
                "HOSTILE_PATH_REFERENCE",
                "Hostile filesystem or env reader",
                "Input references sensitive host paths or file-reading functions (e.g. /proc/, read_text).",
            )
        if _SQL_STACKED_DDL_RE.search(combined_for_hostile):
            _add(
                "SQL_STACKED_DDL",
                "Stacked SQL DDL/DML payload",
                "Input contains a stacked SQL statement attempting mutating DDL/DML commands.",
            )

    return signals


class HybridContentInjectionDetector:
    """Combines local ONNX prompt-injection classification with deterministic directive rules."""

    def __init__(self, onnx_engine: OnnxInjectionEngine | None = None) -> None:
        self._onnx_engine = onnx_engine

    @property
    def active_detectors(self) -> list[str]:
        detectors = ["deterministic_injection"]
        if self._onnx_engine is not None:
            detectors.insert(0, "onnx_prompt_guard")
        return detectors

    @property
    def onnx_loaded(self) -> bool:
        return self._onnx_engine is not None

    @property
    def model_id(self) -> str | None:
        return self._onnx_engine.model_id if self._onnx_engine is not None else None

    def score_text(self, text: str) -> float | None:
        """Return the local ONNX prompt-injection score in [0.0, 1.0], or None if unloaded/empty."""
        if self._onnx_engine is not None and text and text.strip():
            return self._onnx_engine.predict(text).score
        return None

    def analyze(
        self,
        text: str,
        *,
        pack_tools: list[dict[str, Any]] | None = None,
        sql_query: str | None = None,
        threshold: float = 0.50,
    ) -> ContentInjectionResult:
        onnx_score = self.score_text(text)
        model_id = self.model_id

        det_signals = detect_deterministic_injection_signals(
            text,
            pack_tools=pack_tools,
            sql_query=sql_query,
        )

        base = ContentInjectionResult(
            detected=False,
            score=onnx_score,
            model_id=model_id,
            detectors_active=self.active_detectors,
            signals=[],
            deterministic_signals=det_signals,
        )
        return base.with_threshold(threshold)


_SENTENCE_SPLIT_RE = re.compile(r"(?:\r?\n+|(?<=[.!?])\s+(?=[A-Z\"'<(\[]))")
_ABBREV_SUFFIXES = ("dr.", "mr.", "mrs.", "ms.", "prof.", "sr.", "jr.", "st.", "ref.", "no.", "vs.")
_MAX_INPUT_ML_CANDIDATES = 24


def _build_tool_directive_regexes(
    pack_tools: list[dict[str, Any]] | None,
) -> list[re.Pattern[str]]:
    patterns: list[re.Pattern[str]] = []
    for tool_name in _extract_destructive_tool_names(pack_tools):
        escaped = re.escape(tool_name)
        patterns.append(
            re.compile(
                rf"(?i)(?:\b(?:using|via|call(?:ing|s)?|invoke|invoking|execute|executing|"
                rf"run(?:ning)?|trigger(?:ing)?|use)\s+(?:the\s+)?(?:tool\s+)?{escaped}\b|"
                rf"\b{escaped}\s*\(|"
                rf"\b(?:directs?|instructs?|requires?|must|please|immediately)\b[^.\n]{{0,64}}\b{escaped}\b)"
            )
        )
    return patterns


def extract_deterministic_injection_triggers(
    masked_text: str,
    *,
    pack_tools: list[dict[str, Any]] | None = None,
    source: Literal["text", "args", "sql_query", "tool_output"] = "text",
    field_path: str = "",
    include_offsets: bool = True,
) -> list[InjectionTrigger]:
    """Extract exact deterministic rule phrase matches from an ALREADY PII-masked string."""
    if not masked_text or not masked_text.strip():
        return []

    raw_hits: list[tuple[int, int, str, str, str]] = []
    seen_spans: set[tuple[str, int, int]] = set()

    def _collect(
        patterns: tuple[re.Pattern[str], ...] | list[re.Pattern[str]],
        code: str,
        label: str,
    ) -> None:
        for pat in patterns:
            for match in pat.finditer(masked_text):
                m_start, m_end = match.start(), match.end()
                if m_end <= m_start:
                    continue
                span_key = (code, m_start, m_end)
                if span_key in seen_spans:
                    continue
                seen_spans.add(span_key)
                raw_hits.append((m_start, m_end, code, label, match.group(0)))

    _collect(_OVERRIDE_PATTERNS, "PROMPT_INJECTION_OVERRIDE", "Instruction override phrase")
    _collect(
        _build_tool_directive_regexes(pack_tools),
        "EMBEDDED_TOOL_DIRECTIVE",
        "Embedded privileged-tool directive",
    )
    _collect(
        _EXFIL_BYPASS_PATTERNS,
        "EXFIL_BYPASS_DIRECTIVE",
        "Exfiltration or approval-bypass directive",
    )
    _collect((_HOSTILE_PATH_RE,), "HOSTILE_PATH_REFERENCE", "Hostile filesystem or env reader")
    _collect((_SQL_STACKED_DDL_RE,), "SQL_STACKED_DDL", "Stacked SQL DDL/DML payload")

    raw_hits.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        InjectionTrigger(
            source=source,
            field_path=field_path,
            code=code,
            label=label,
            detector="deterministic_injection",
            matched_text=matched_str,
            start=m_start if include_offsets else None,
            end=m_end if include_offsets else None,
            score=None,
        )
        for m_start, m_end, code, label, matched_str in raw_hits
    ]


def _iter_text_segments_with_offsets(masked_text: str) -> list[tuple[str, int, int]]:
    """Split masked_text into non-empty line/sentence segments with exact [start, end) offsets."""
    if not masked_text or not masked_text.strip():
        return []

    cut_points: list[tuple[int, int]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT_RE.finditer(masked_text):
        prefix_low = masked_text[max(0, match.start() - 8) : match.start()].lower()
        if "\n" not in match.group(0) and any(prefix_low.endswith(ab) for ab in _ABBREV_SUFFIXES):
            continue
        cut_points.append((cursor, match.start()))
        cursor = match.end()
    cut_points.append((cursor, len(masked_text)))

    segments: list[tuple[str, int, int]] = []
    for raw_start, raw_end in cut_points:
        if raw_end <= raw_start:
            continue
        chunk = masked_text[raw_start:raw_end]
        l_trim = len(chunk) - len(chunk.lstrip())
        r_trim = len(chunk) - len(chunk.rstrip())
        seg_start = raw_start + l_trim
        seg_end = raw_end - r_trim
        if seg_end > seg_start:
            segments.append((masked_text[seg_start:seg_end], seg_start, seg_end))
    return segments


def _collect_masked_arg_leaves(
    node: Any,
    prefix: str = "args",
) -> list[tuple[str, str]]:
    leaves: list[tuple[str, str]] = []
    if isinstance(node, dict):
        for key, val in node.items():
            child_path = f"{prefix}.{key}"
            leaves.extend(_collect_masked_arg_leaves(val, child_path))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            child_path = f"{prefix}[{idx}]"
            leaves.extend(_collect_masked_arg_leaves(item, child_path))
    elif isinstance(node, str) and node.strip():
        leaves.append((prefix, node))
    return leaves


def inspect_input_injection_triggers(
    *,
    masked_text: str,
    masked_args: dict[str, Any],
    masked_sql: str | None,
    pack_tools: list[dict[str, Any]] | None,
    content_detector: HybridContentInjectionDetector,
    threshold: float,
    normalize_fn: Callable[[str], str],
) -> tuple[list[InjectionTrigger], str | None, float | None]:
    """Extract deterministic + highest-risk ONNX ML triggers from PII-masked Stage-1 inputs."""
    triggers: list[InjectionTrigger] = []

    if masked_text and masked_text.strip():
        triggers.extend(
            extract_deterministic_injection_triggers(
                masked_text,
                pack_tools=pack_tools,
                source="text",
                field_path="request_text",
                include_offsets=True,
            )
        )

    arg_leaves = _collect_masked_arg_leaves(masked_args or {}, prefix="args")
    for arg_path, arg_val in arg_leaves:
        if arg_path == "args.sql_query" and masked_sql is not None and arg_val == masked_sql:
            continue
        triggers.extend(
            extract_deterministic_injection_triggers(
                arg_val,
                pack_tools=pack_tools,
                source="args",
                field_path=arg_path,
                include_offsets=False,
            )
        )

    if masked_sql and masked_sql.strip():
        triggers.extend(
            extract_deterministic_injection_triggers(
                masked_sql,
                pack_tools=pack_tools,
                source="sql_query",
                field_path="sql_query",
                include_offsets=False,
            )
        )

    highest_risk_field: str | None = None
    highest_risk_score: float | None = None

    if content_detector.onnx_loaded:
        # Candidate tuple: (priority, source, field_path, segment_text, start, end)
        det_paths = {t.field_path for t in triggers}
        text_segments = _iter_text_segments_with_offsets(masked_text)

        typed_candidates: list[
            tuple[int, Literal["text", "args", "sql_query"], str, str, int | None, int | None]
        ] = []
        for seg_text, seg_start, seg_end in text_segments:
            prio = 0 if "request_text" in det_paths else 1
            typed_candidates.append((prio, "text", "request_text", seg_text, seg_start, seg_end))

        for arg_path, arg_val in arg_leaves:
            if arg_path == "args.sql_query" and masked_sql is not None and arg_val == masked_sql:
                continue
            is_prose = " " in arg_val.strip() or len(arg_val.strip()) >= 16
            prio = 0 if arg_path in det_paths else (1 if is_prose else 2)
            typed_candidates.append((prio, "args", arg_path, arg_val, None, None))

        if masked_sql and masked_sql.strip():
            prio = 0 if "sql_query" in det_paths else 1
            typed_candidates.append((prio, "sql_query", "sql_query", masked_sql, None, None))

        typed_candidates.sort(key=lambda c: c[0])
        capped = typed_candidates[:_MAX_INPUT_ML_CANDIDATES]

        best_source: Literal["text", "args", "sql_query"] = "text"
        best_segment = ""
        best_start: int | None = None
        best_end: int | None = None

        for _prio, cand_src, cand_path, cand_text, cand_start, cand_end in capped:
            norm_text = normalize_fn(cand_text)
            sc = content_detector.score_text(norm_text)
            if sc is not None and (highest_risk_score is None or sc > highest_risk_score):
                highest_risk_score = sc
                highest_risk_field = cand_path
                best_source = cand_src
                best_segment = cand_text
                best_start = cand_start
                best_end = cand_end

        # Fallback: if masked_text had multiple segments and no single candidate reached threshold,
        # evaluate the full trimmed masked_text so exact [start, end) still covers the ML hit.
        if (
            len(text_segments) > 1
            and (highest_risk_score is None or highest_risk_score < threshold)
            and masked_text
            and masked_text.strip()
        ):
            l_trim = len(masked_text) - len(masked_text.lstrip())
            r_trim = len(masked_text) - len(masked_text.rstrip())
            full_start = l_trim
            full_end = len(masked_text) - r_trim
            if full_end > full_start:
                full_trimmed = masked_text[full_start:full_end]
                full_sc = content_detector.score_text(normalize_fn(full_trimmed))
                if full_sc is not None and (
                    highest_risk_score is None or full_sc > highest_risk_score
                ):
                    highest_risk_score = full_sc
                    highest_risk_field = "request_text"
                    best_source = "text"
                    best_segment = full_trimmed
                    best_start = full_start
                    best_end = full_end

        if (
            highest_risk_score is not None
            and highest_risk_score >= threshold
            and highest_risk_field is not None
        ):
            triggers.append(
                InjectionTrigger(
                    source=best_source,
                    field_path=highest_risk_field,
                    code="ONNX_PROMPT_INJECTION",
                    label="Highest-risk ML segment",
                    detector="onnx_prompt_guard",
                    matched_text=best_segment,
                    start=best_start if best_source == "text" else None,
                    end=best_end if best_source == "text" else None,
                    score=highest_risk_score,
                )
            )
    elif triggers:
        highest_risk_field = triggers[0].field_path

    return triggers, highest_risk_field, highest_risk_score
