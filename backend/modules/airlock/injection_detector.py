"""Hybrid content-based prompt-injection detection (local ONNX classifier + deterministic rules).

Runs strictly on CPU with onnxruntime + tokenizers + numpy (zero torch/transformers, zero network
egress) and never embeds raw PII in emitted signal details.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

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

    def analyze(
        self,
        text: str,
        *,
        pack_tools: list[dict[str, Any]] | None = None,
        sql_query: str | None = None,
        threshold: float = 0.50,
    ) -> ContentInjectionResult:
        onnx_score: float | None = None
        model_id = self.model_id

        if self._onnx_engine is not None and text and text.strip():
            prediction = self._onnx_engine.predict(text)
            onnx_score = prediction.score
            model_id = prediction.model_id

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
