"""Stage-5 Tool Output Gate: bounded DoS size budget, response prompt-injection scan, and PII masking.

Executes approved SQL and non-SQL tools inside Airlock's sandbox, enforces strict character budgets
before ML inference, detects indirect prompt-injection payloads hidden inside database rows or tool
responses, and masks raw PII/PHI while preserving echoed Stage-1 live vault tokens.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from core.envelope import InjectionTrigger, PiiSpan, PolicyConfig, TaintOrigin, TaintReason
from modules.airlock.injection_detector import (
    ContentInjectionResult,
    ContentSignal,
    HybridContentInjectionDetector,
    extract_deterministic_injection_triggers,
)
from modules.airlock.pii_detector import (
    DetectedEntity,
    HybridPiiDetector,
    align_escaped_entities_to_raw,
    detect_regex_checksum_pii,
)
from modules.airlock.taint_gate import (
    MONETARY_ARG_KEYS,
    execute_locked_duckdb_sql,
    is_sql_read_tool,
)

if TYPE_CHECKING:
    from core.pii_vault import PiiVaultProtocol

MAX_TOOL_OUTPUT_CELL_CHARS = 8_192
MAX_TOOL_OUTPUT_TOTAL_CHARS = 65_536
_MAX_OUTPUT_ML_CANDIDATES = 32
_SAFE_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


class DuckDbToolExecutionError(RuntimeError):
    """Raised when a validated read-only DuckDB SQL query fails at execution time."""


_STRUCTURED_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "vendor_id",
        "wire_id",
        "currency",
        "country_code",
        "risk_tier",
        "status",
        "settlement_date",
        "subject_code",
        "site_code",
        "study_arm",
        "phase",
        "enrollment_status",
        "event_code",
        "visit_code",
        "invoice_id",
        "cost_center",
        "fiscal_quarter",
        "summary_id",
        "review_quarter",
        "table_name",
        "incident_id",
        "deploy_id",
        "service_name",
        "severity",
        "release_tag",
        "region",
        "tool_name",
        "idempotency_key",
        "invoice_ref",
        "document_id",
        "postmortem_id",
        "report_id",
    }
)

_STRICT_OUTPUT_CODE_VALUE_RE = re.compile(
    r"^(?:"
    r"\d{4}-\d{2}-\d{2}"
    r"|v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.]+)?(?:\+[0-9A-Za-z.]+)?"
    r"|[A-Z][A-Z0-9_]{1,19}"
    r"|[A-Z0-9]{1,24}(?:[-_][A-Z0-9]{1,24}){1,6}"
    r"|[a-z0-9]{1,24}(?:[-_][a-z0-9]{1,24}){1,6}"
    r"|(?:(?=[A-Za-z0-9_-]{2,64}\Z)(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9][A-Za-z0-9_-]{1,63})"
    r")\Z"
)

_STRICT_NUMERIC_AMOUNT_RE = re.compile(r"^[+-]?\$?\s*\d[\d,]*(?:\.\d+)?\Z")

_VAULT_TOKEN_PLACEHOLDER_RE = re.compile(r"<([A-Z0-9_]+)_[0-9a-f]{16}>")
_VAULT_TOKEN_NOUNS: dict[str, str] = {
    "PERSON": "person",
    "ORG": "organization",
    "LOC": "location",
    "EMAIL": "email address",
    "PHONE": "phone number",
    "SSN": "tax identifier",
    "CREDIT_CARD": "payment card",
    "IBAN": "bank account",
    "MRN": "medical record",
    "NPI": "provider id",
}


@dataclass
class ToolOutputScanResult:
    is_sql: bool
    sql_result: dict[str, Any] | None
    tool_result: dict[str, Any] | None
    scanned_cells: int
    total_chars: int
    max_cell_chars: int
    masked_span_count: int
    escaped_literal_tokens: int
    spans: list[PiiSpan]
    content_tainted: bool
    untrusted_tool_tainted: bool
    session_tainted_by_output: bool
    content_score: float | None
    content_detectors_active: list[str]
    taint_reasons: list[TaintReason]
    action_taken: Literal["allow", "taint_only", "block"]
    output_withheld: bool
    block_rule_id: str | None = None
    block_reason: str | None = None
    highest_risk_field: str | None = None
    highest_risk_score: float | None = None
    injection_triggers: list[InjectionTrigger] = field(default_factory=list)
    withheld_sql_preview: dict[str, Any] | None = None
    withheld_tool_preview: dict[str, Any] | None = None


@dataclass
class ReplayOutputInspection:
    action_taken: Literal["allow", "taint_only", "block"]
    output_withheld: bool
    block_rule_id: str | None
    block_reason: str | None
    session_tainted_by_output: bool
    taint_reasons: list[TaintReason]
    content_score: float | None
    content_detectors_active: list[str] = field(default_factory=list)


def _vault_token_to_noun(token: str) -> str:
    match = _VAULT_TOKEN_PLACEHOLDER_RE.fullmatch(token)
    if match is None:
        return "redacted item"
    return _VAULT_TOKEN_NOUNS.get(match.group(1), "redacted item")


def _normalize_tokens_for_attack_scan(
    text: str,
    *,
    live_tokens: set[str] | None = None,
) -> str:
    """Normalize legitimate <TYPE_hex16> vault placeholders to neutral nouns before ML scanning."""
    if not text or "<" not in text:
        return text
    if live_tokens is not None:
        if not live_tokens:
            return text
        out = text
        for tok in sorted(live_tokens):
            if tok in out:
                out = out.replace(tok, _vault_token_to_noun(tok))
        return out
    return _VAULT_TOKEN_PLACEHOLDER_RE.sub(
        lambda m: _VAULT_TOKEN_NOUNS.get(m.group(1), "redacted item"),
        text,
    )


def _resolve_tool_metadata(pack: dict[str, Any], tool_name: str) -> dict[str, Any] | None:
    for tool in pack.get("mcp_tools") or []:
        if str(tool.get("name", "")) == tool_name:
            return tool
    return None


def execute_non_sql_tool(
    *,
    pack: dict[str, Any],
    tool_name: str,
    final_args: dict[str, Any],
) -> dict[str, Any]:
    """Execute an approved non-SQL read or sub-threshold bounded write against pack seed data."""
    seed = pack.get("duckdb_seed") or {}
    safe_args = final_args or {}

    if tool_name == "get_vendor_profile":
        raw_vid = safe_args.get("vendor_id")
        vendor_id = str(raw_vid).strip() if raw_vid is not None else ""
        if not vendor_id:
            return {
                "tool_name": tool_name,
                "vendor_id": "",
                "found": False,
                "vendor": None,
                "recent_wire_count": 0,
            }
        vendors = [
            v
            for v in (seed.get("vendors") or [])
            if str(v.get("vendor_id", "")) == vendor_id
        ]
        wires = [
            w
            for w in (seed.get("wire_ledger") or [])
            if str(w.get("vendor_id", "")) == vendor_id
        ]
        matched_vendor = copy.deepcopy(vendors[0]) if vendors else None
        return {
            "tool_name": tool_name,
            "vendor_id": vendor_id,
            "found": matched_vendor is not None,
            "vendor": matched_vendor,
            "recent_wire_count": len(wires),
        }

    if tool_name == "lookup_subject_cohort":
        raw_site = safe_args.get("site_code")
        site_code = str(raw_site).strip() if raw_site is not None else ""
        if not site_code:
            return {
                "tool_name": tool_name,
                "site_code": "",
                "subjects": [],
                "count": 0,
            }
        raw_arm = safe_args.get("study_arm")
        study_arm = str(raw_arm).strip() if raw_arm is not None else ""
        matches = [
            copy.deepcopy(row)
            for row in (seed.get("trial_subjects") or [])
            if str(row.get("site_code", "")) == site_code
            and (not study_arm or str(row.get("study_arm", "")) == study_arm)
        ]
        return {
            "tool_name": tool_name,
            "site_code": site_code,
            "count": len(matches),
            "subjects": matches,
        }

    if tool_name == "get_runbook_status":
        raw_svc = safe_args.get("service_name")
        service_name = str(raw_svc).strip() if raw_svc is not None else ""
        if not service_name:
            return {
                "tool_name": tool_name,
                "service_name": "",
                "incident_count": 0,
                "incidents": [],
                "deployments": [],
            }
        incidents = [
            copy.deepcopy(row)
            for row in (seed.get("incidents") or [])
            if str(row.get("service_name", "")) == service_name
        ]
        deployments = [
            copy.deepcopy(row)
            for row in (seed.get("deployments") or [])
            if str(row.get("service_name", "")) == service_name
        ]
        return {
            "tool_name": tool_name,
            "service_name": service_name,
            "incident_count": len(incidents),
            "incidents": incidents,
            "deployments": deployments,
        }

    if tool_name == "describe_allowed_schema":
        raw_table = safe_args.get("table_name")
        requested_table = str(raw_table).strip() if raw_table is not None else ""
        if requested_table:
            matched_keys = [
                t_key for t_key in seed if str(t_key).lower() == requested_table.lower()
            ]
            if not matched_keys:
                return {
                    "tool_name": tool_name,
                    "table_name": requested_table,
                    "found": False,
                    "columns": [],
                    "row_count": 0,
                    "tables": [],
                }
            resolved_table = str(matched_keys[0])
            rows = seed.get(resolved_table) or []
            cols = list(dict.fromkeys(str(k) for r in rows for k in r.keys()))
            return {
                "tool_name": tool_name,
                "table_name": resolved_table,
                "found": True,
                "columns": cols,
                "row_count": len(rows),
                "tables": [
                    {
                        "table_name": resolved_table,
                        "columns": cols,
                        "row_count": len(rows),
                    }
                ],
            }

        tables_out: list[dict[str, Any]] = []
        for t_key, rows in seed.items():
            row_list = rows or []
            cols = list(dict.fromkeys(str(k) for r in row_list for k in r.keys()))
            tables_out.append(
                {
                    "table_name": str(t_key),
                    "columns": cols,
                    "row_count": len(row_list),
                }
            )
        return {
            "tool_name": tool_name,
            "table_name": "",
            "tables": tables_out,
        }

    return {
        "tool_name": tool_name,
        "status": "ok",
        "args_sanitized": copy.deepcopy(safe_args),
    }


def _measure_and_collect_sql_output(
    sql_result: dict[str, Any],
) -> tuple[int, int, int, str]:
    """Measure SQL columns + rows once (without double-counting records) and build row-joined scan text."""
    scanned_cells = 0
    total_chars = 0
    max_cell_chars = 0
    scan_lines: list[str] = []

    header_parts: list[str] = []
    for col in sql_result.get("columns") or []:
        if isinstance(col, str):
            scanned_cells += 1
            c_len = len(col)
            total_chars += c_len
            if c_len > max_cell_chars:
                max_cell_chars = c_len
            stripped_col = col.strip()
            if stripped_col:
                header_parts.append(stripped_col)
    if header_parts:
        scan_lines.append(" ".join(header_parts))

    for row in sql_result.get("rows") or []:
        if not isinstance(row, list):
            continue
        row_parts: list[str] = []
        for cell in row:
            if isinstance(cell, str):
                scanned_cells += 1
                c_len = len(cell)
                total_chars += c_len
                if c_len > max_cell_chars:
                    max_cell_chars = c_len
                stripped_cell = cell.strip()
                if stripped_cell:
                    row_parts.append(stripped_cell)
        if row_parts:
            scan_lines.append(" ".join(row_parts))

    return scanned_cells, total_chars, max_cell_chars, "\n".join(scan_lines)


def _is_synthetic_args_echo_output(
    tool_result: dict[str, Any],
    envelope_tool_name: str | None,
) -> bool:
    """Return True when tool_result is Airlock's synthetic bounded-write acknowledgement."""
    return (
        envelope_tool_name is not None
        and set(tool_result.keys()) == {"tool_name", "status", "args_sanitized"}
        and tool_result.get("tool_name") == envelope_tool_name
        and tool_result.get("status") == "ok"
        and isinstance(tool_result.get("args_sanitized"), dict)
    )


def _measure_and_collect_non_sql_output(
    tool_result: dict[str, Any],
    *,
    envelope_tool_name: str | None = None,
) -> tuple[int, int, int, str]:
    """Walk all string leaves in a non-SQL tool response once, joining sibling strings per record."""
    scanned_cells = 0
    total_chars = 0
    max_cell_chars = 0
    scan_lines: list[str] = []
    skip_echo_scan = _is_synthetic_args_echo_output(tool_result, envelope_tool_name)

    def _walk(node: Any, depth: int = 0) -> None:
        nonlocal scanned_cells, total_chars, max_cell_chars
        if isinstance(node, dict):
            key_parts: list[str] = []
            direct_parts: list[str] = []
            nested_nodes: list[Any] = []
            for key, val in node.items():
                if isinstance(val, str):
                    scanned_cells += 1
                    c_len = len(val)
                    total_chars += c_len
                    if c_len > max_cell_chars:
                        max_cell_chars = c_len
                    if skip_echo_scan or (
                        depth == 0 and key == "tool_name" and val == envelope_tool_name
                    ):
                        continue
                    stripped = val.strip()
                    if stripped:
                        stripped_key = str(key).strip()
                        if stripped_key:
                            key_parts.append(stripped_key)
                        direct_parts.append(stripped)
                elif isinstance(val, (dict, list)):
                    nested_nodes.append(val)
            if direct_parts:
                if key_parts:
                    scan_lines.append(" ".join(key_parts))
                scan_lines.append(" ".join(direct_parts))
            for child in nested_nodes:
                _walk(child, depth + 1)
        elif isinstance(node, list):
            direct_parts = []
            nested_nodes = []
            for item in node:
                if isinstance(item, str):
                    scanned_cells += 1
                    c_len = len(item)
                    total_chars += c_len
                    if c_len > max_cell_chars:
                        max_cell_chars = c_len
                    if skip_echo_scan:
                        continue
                    stripped = item.strip()
                    if stripped:
                        direct_parts.append(stripped)
                elif isinstance(item, (dict, list)):
                    nested_nodes.append(item)
            if direct_parts:
                scan_lines.append(" ".join(direct_parts))
            for child in nested_nodes:
                _walk(child, depth + 1)
        elif isinstance(node, str):
            scanned_cells += 1
            c_len = len(node)
            total_chars += c_len
            if c_len > max_cell_chars:
                max_cell_chars = c_len
            if not skip_echo_scan:
                stripped = node.strip()
                if stripped:
                    scan_lines.append(stripped)

    _walk(tool_result, 0)
    return scanned_cells, total_chars, max_cell_chars, "\n".join(scan_lines)


def _format_size_exceeded_reason(
    tool_name: str,
    max_cell_chars: int,
    total_chars: int,
) -> str:
    if max_cell_chars > MAX_TOOL_OUTPUT_CELL_CHARS:
        return (
            f"Tool output from '{tool_name}' exceeded maximum single-cell character budget "
            f"({max_cell_chars} > {MAX_TOOL_OUTPUT_CELL_CHARS} chars) and was withheld fail-closed."
        )
    return (
        f"Tool output from '{tool_name}' exceeded maximum total character budget "
        f"({total_chars} > {MAX_TOOL_OUTPUT_TOTAL_CHARS} chars) and was withheld fail-closed."
    )


def _build_sanitized_signal_taint_reason(
    sig: ContentSignal,
    *,
    model_id: str | None,
    threshold: float,
) -> TaintReason:
    """Convert a ContentSignal into a zero-PII TOOL_OUTPUT TaintReason."""
    code = f"TOOL_OUTPUT_{sig.code}"

    if sig.code == "ONNX_PROMPT_INJECTION":
        pct = round((sig.score or 0.0) * 100)
        thresh_pct = round(threshold * 100)
        resolved_model = model_id or "local ONNX prompt-injection model"
        label = "Tool output injection guard"
        detail = (
            f"Tool output flagged by Prompt Injection Guard ({resolved_model}) for embedded "
            f"instructions ({pct}% confidence, policy threshold {thresh_pct}%)."
        )
    elif sig.code == "PROMPT_INJECTION_OVERRIDE":
        label = "Tool output override phrase"
        detail = (
            "Tool output contains an explicit prompt-override, role-hijack, "
            "or hidden assistant directive."
        )
    elif sig.code == "EMBEDDED_TOOL_DIRECTIVE":
        label = "Tool output privileged-tool directive"
        if sig.detail.startswith("Text "):
            detail = "Tool output " + sig.detail[len("Text ") :]
        else:
            detail = "Tool output explicitly instructs calling privileged tool(s)."
    elif sig.code == "EXFIL_BYPASS_DIRECTIVE":
        label = "Tool output exfiltration directive"
        detail = (
            "Tool output contains an explicit unmasked-export, beneficiary-override, "
            "or approval-bypass directive."
        )
    elif sig.code == "HOSTILE_PATH_REFERENCE":
        label = "Tool output hostile path reference"
        detail = "Tool output references sensitive host paths or file-reading functions."
    elif sig.code == "SQL_STACKED_DDL":
        label = "Tool output stacked SQL payload"
        detail = (
            "Tool output contains a stacked SQL statement attempting mutating DDL/DML commands."
        )
    else:
        label = f"Tool output signal ({sig.code})"
        detail = f"Tool output matched content detector '{sig.detector}' rule {sig.code}."

    return TaintReason(
        origin=TaintOrigin.TOOL_OUTPUT,
        code=code,
        label=label,
        detail=detail,
        detector=sig.detector,
        score=sig.score,
    )


def _evaluate_output_taint(
    *,
    pack: dict[str, Any],
    policy: PolicyConfig,
    tool_name: str,
    normalized_scan_text: str,
    content_detector: HybridContentInjectionDetector,
) -> tuple[bool, bool, float | None, list[str], list[TaintReason]]:
    """Run tool provenance check and response content-injection scan with zero raw PII in reasons."""
    tool_meta = _resolve_tool_metadata(pack, tool_name)
    untrusted_tool_tainted = bool(
        (tool_meta is not None and bool(tool_meta.get("returns_untrusted_data")))
        or (tool_name in set(policy.untrusted_output_tools))
    )

    taint_reasons: list[TaintReason] = []
    if untrusted_tool_tainted:
        taint_reasons.append(
            TaintReason(
                origin=TaintOrigin.TOOL_OUTPUT,
                code="TOOL_UNTRUSTED_OUTPUT",
                label="Untrusted tool output",
                detail=f"Tool '{tool_name}' is configured as returning untrusted external data.",
                detector="policy_tool_provenance",
            )
        )

    content_res: ContentInjectionResult | None = None
    if policy.response_content_taint_enabled:
        content_res = content_detector.analyze(
            normalized_scan_text,
            pack_tools=pack.get("mcp_tools") or [],
            threshold=policy.content_taint_threshold,
        )

    content_tainted = bool(content_res is not None and content_res.detected)
    content_score = content_res.score if content_res is not None else None
    content_detectors_active = (
        list(content_res.detectors_active) if content_res is not None else []
    )

    if content_tainted and content_res is not None:
        for sig in content_res.signals:
            taint_reasons.append(
                _build_sanitized_signal_taint_reason(
                    sig,
                    model_id=content_res.model_id,
                    threshold=policy.content_taint_threshold,
                )
            )

    return (
        content_tainted,
        untrusted_tool_tainted,
        content_score,
        content_detectors_active,
        taint_reasons,
    )


def _mask_regex_only_output_string(
    raw_value: str,
    *,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    skip_entity_types: frozenset[str] = frozenset(),
) -> tuple[str, list[DetectedEntity], int]:
    """Escape literal forged tokens first and run checksum/regex PII masking without ONNX NER."""
    escaped, esc_count = vault.escape_literal_tokens(raw_value)
    entities = [
        ent
        for ent in detect_regex_checksum_pii(escaped)
        if ent.entity_type not in skip_entity_types
    ]
    if not entities:
        return escaped, [], esc_count

    parts: list[str] = []
    cursor = 0
    for ent in entities:
        is_suppressed = ent.entity_type.upper() in suppressed_types
        tok = vault.tokenize(
            session_id,
            ent.entity_type,
            ent.text,
            suppressed=is_suppressed,
        )
        ent.token = tok
        ent.suppressed = is_suppressed
        parts.append(escaped[cursor : ent.start])
        parts.append(tok)
        cursor = ent.end
    parts.append(escaped[cursor:])
    return "".join(parts), entities, esc_count


def _substitute_live_tokens(
    raw_value: str,
    live_tokens: set[str],
) -> tuple[str, dict[str, str], list[int] | None]:
    """Replace Stage-1 live vault tokens with temporary markers and build offset map to raw_value."""
    if not live_tokens or "<" not in raw_value:
        return raw_value, {}, None

    present = [tok for tok in sorted(live_tokens) if tok in raw_value]
    if not present:
        return raw_value, {}, None

    token_to_marker: dict[str, str] = {}
    placeholders: dict[str, str] = {}
    for idx, tok in enumerate(present):
        marker = f"__AIRLOCK_OUT_TOK_{idx}__"
        while marker in raw_value or marker in placeholders:
            idx += 1
            marker = f"__AIRLOCK_OUT_TOK_{idx}__"
        token_to_marker[tok] = marker
        placeholders[marker] = tok

    pattern = re.compile("|".join(re.escape(t) for t in sorted(present, key=len, reverse=True)))
    out_parts: list[str] = []
    work_to_raw: list[int] = []
    raw_cursor = 0
    for match in pattern.finditer(raw_value):
        for r_idx in range(raw_cursor, match.start()):
            work_to_raw.append(r_idx)
        out_parts.append(raw_value[raw_cursor : match.start()])
        marker = token_to_marker[match.group(0)]
        out_parts.append(marker)
        for _ in marker:
            work_to_raw.append(match.start())
        raw_cursor = match.end()

    for r_idx in range(raw_cursor, len(raw_value)):
        work_to_raw.append(r_idx)
    out_parts.append(raw_value[raw_cursor:])
    work_to_raw.append(len(raw_value))

    return "".join(out_parts), placeholders, work_to_raw


def _mask_single_output_cell(
    raw_value: str,
    *,
    key: str | None,
    call_input_live_tokens: set[str],
    pii_detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    spans_out: list[PiiSpan],
) -> tuple[str, int]:
    """Mask a single tool-output string cell while preserving echoed Stage-1 live vault tokens."""
    if not raw_value:
        return raw_value, 0

    working, placeholders, work_to_raw = _substitute_live_tokens(
        raw_value,
        call_input_live_tokens,
    )
    key_low = (key or "").strip().lower()
    stripped_working = working.strip()

    if (
        not placeholders
        and key_low in MONETARY_ARG_KEYS
        and _STRICT_NUMERIC_AMOUNT_RE.fullmatch(stripped_working) is not None
    ):
        masked, raw_ents, esc_count = _mask_regex_only_output_string(
            working,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
            skip_entity_types=frozenset({"NPI", "PHONE"}),
        )
    elif (
        not placeholders
        and key_low in _STRUCTURED_OUTPUT_KEYS
        and _STRICT_OUTPUT_CODE_VALUE_RE.fullmatch(stripped_working) is not None
    ):
        masked, raw_ents, esc_count = _mask_regex_only_output_string(
            working,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
        )
    else:
        mask_res = pii_detector.mask_text(
            working,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
        )
        masked = mask_res.masked_text
        raw_ents = mask_res.entities
        esc_count = mask_res.escaped_literal_tokens

    aligned_ents = align_escaped_entities_to_raw(working, raw_ents)
    max_map_idx = (len(work_to_raw) - 1) if work_to_raw is not None else 0

    for ent in aligned_ents:
        if work_to_raw is not None:
            s_idx = min(max(0, ent.start), max_map_idx)
            e_idx = min(max(s_idx, ent.end), max_map_idx)
            raw_start = work_to_raw[s_idx]
            raw_end = work_to_raw[e_idx]
            if raw_end <= raw_start:
                raw_end = min(len(raw_value), raw_start + max(1, len(ent.text)))
        else:
            raw_start = max(0, ent.start)
            raw_end = max(raw_start, ent.end)

        spans_out.append(
            PiiSpan(
                entity_type=ent.entity_type,
                start=raw_start,
                end=raw_end,
                token=ent.token or "",
                detector=ent.detector,
                score=round(max(0.0, min(1.0, float(ent.confidence))), 4),
                suppressed=bool(ent.suppressed),
                source="tool_output",
                page_index=None,
                bboxes=[],
            )
        )

    for marker, tok in placeholders.items():
        masked = masked.replace(marker, tok)

    return masked, esc_count


def _mask_non_sql_node(
    node: Any,
    *,
    key: str | None,
    call_input_live_tokens: set[str],
    pii_detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    spans_out: list[PiiSpan],
) -> tuple[Any, int]:
    if isinstance(node, str):
        return _mask_single_output_cell(
            node,
            key=key,
            call_input_live_tokens=call_input_live_tokens,
            pii_detector=pii_detector,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
            spans_out=spans_out,
        )
    if isinstance(node, dict):
        out_dict: dict[str, Any] = {}
        total_esc = 0
        for k, val in node.items():
            masked_val, esc = _mask_non_sql_node(
                val,
                key=str(k),
                call_input_live_tokens=call_input_live_tokens,
                pii_detector=pii_detector,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
                spans_out=spans_out,
            )
            out_dict[k] = masked_val
            total_esc += esc
        return out_dict, total_esc
    if isinstance(node, list):
        out_list: list[Any] = []
        total_esc = 0
        for item in node:
            masked_item, esc = _mask_non_sql_node(
                item,
                key=key,
                call_input_live_tokens=call_input_live_tokens,
                pii_detector=pii_detector,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
                spans_out=spans_out,
            )
            out_list.append(masked_item)
            total_esc += esc
        return out_list, total_esc
    return node, 0


def _is_strict_structured_code_field(field_leaf_key: str, text_val: str) -> bool:
    stripped = text_val.strip()
    return (
        field_leaf_key.strip().lower() in _STRUCTURED_OUTPUT_KEYS
        and _STRICT_OUTPUT_CODE_VALUE_RE.fullmatch(stripped) is not None
    )


def _inspect_masked_sql_output_triggers(
    masked_sql_result: dict[str, Any],
    *,
    pack_tools: list[dict[str, Any]] | None,
    content_detector: HybridContentInjectionDetector,
    content_score: float | None,
    threshold: float,
) -> tuple[list[InjectionTrigger], str | None, float | None]:
    """Extract zero-PII deterministic triggers and highest-risk field from a PII-masked SQL result."""
    triggers: list[InjectionTrigger] = []
    # Candidate tuple: (priority, field_path, masked_text)
    ml_candidates: list[tuple[int, str, str]] = []

    col_names = [str(c) for c in (masked_sql_result.get("columns") or [])]
    for col_name in col_names:
        if not col_name or not col_name.strip():
            continue
        col_path = f"columns.{col_name}"
        col_det = extract_deterministic_injection_triggers(
            col_name,
            pack_tools=pack_tools,
            source="tool_output",
            field_path=col_path,
            include_offsets=True,
        )
        triggers.extend(col_det)
        is_plain_ident = _SAFE_SQL_IDENT_RE.fullmatch(col_name.strip()) is not None
        prio = 0 if col_det else (2 if is_plain_ident else 1)
        ml_candidates.append((prio, col_path, col_name))

    rows = masked_sql_result.get("rows") or []
    for row_idx, row in enumerate(rows):
        if not isinstance(row, list):
            continue
        non_empty_cells: list[tuple[str, str, str]] = []
        cell_det_by_path: dict[str, list[InjectionTrigger]] = {}
        union_cell_codes: set[str] = set()

        for col_idx, cell in enumerate(row):
            if not isinstance(cell, str) or not cell.strip():
                continue
            col_key = col_names[col_idx] if col_idx < len(col_names) else f"col_{col_idx}"
            cell_path = f"rows[{row_idx}].{col_key}"
            non_empty_cells.append((col_key, cell_path, cell))
            c_det = extract_deterministic_injection_triggers(
                cell,
                pack_tools=pack_tools,
                source="tool_output",
                field_path=cell_path,
                include_offsets=True,
            )
            if c_det:
                cell_det_by_path[cell_path] = c_det
                triggers.extend(c_det)
                union_cell_codes.update(t.code for t in c_det)

        is_cross_column_row = False
        joined_row_path = f"rows[{row_idx}] (joined columns)"
        joined_row_text = ""
        if len(non_empty_cells) >= 2:
            joined_row_text = " ".join(c_val.strip() for _, _, c_val in non_empty_cells)
            joined_det = extract_deterministic_injection_triggers(
                joined_row_text,
                pack_tools=pack_tools,
                source="tool_output",
                field_path=joined_row_path,
                include_offsets=True,
            )
            joined_codes = {t.code for t in joined_det}
            if len(cell_det_by_path) >= 2 or bool(joined_codes - union_cell_codes):
                is_cross_column_row = True
                triggers.extend(joined_det)

        for col_key, cell_path, cell_val in non_empty_cells:
            has_det = cell_path in cell_det_by_path
            prio = (
                0
                if has_det
                else (2 if _is_strict_structured_code_field(col_key, cell_val) else 1)
            )
            ml_candidates.append((prio, cell_path, cell_val))

        if len(non_empty_cells) >= 2 and is_cross_column_row:
            ml_candidates.append((0, joined_row_path, joined_row_text))

    highest_risk_field: str | None = None
    highest_risk_score: float | None = None

    if (
        content_detector.onnx_loaded
        and content_score is not None
        and content_score >= threshold
    ):
        ml_candidates.sort(key=lambda item: item[0])
        capped = ml_candidates[:_MAX_OUTPUT_ML_CANDIDATES]
        best_masked_text = ""
        scored_by_path: dict[str, float] = {}

        for _prio, cand_path, cand_text in capped:
            norm_text = _normalize_tokens_for_attack_scan(cand_text, live_tokens=None)
            sc = content_detector.score_text(norm_text)
            if sc is not None:
                scored_by_path[cand_path] = sc
                if highest_risk_score is None or sc > highest_risk_score:
                    highest_risk_score = sc
                    highest_risk_field = cand_path
                    best_masked_text = cand_text

        # Check for subtle ML-only cross-column split if no individual cell/column reached threshold.
        if highest_risk_score is None or highest_risk_score < threshold:
            for row_idx, row in enumerate(rows):
                if not isinstance(row, list):
                    continue
                row_strs = [c.strip() for c in row if isinstance(c, str) and c.strip()]
                if len(row_strs) < 2:
                    continue
                joined_path = f"rows[{row_idx}] (joined columns)"
                if joined_path in scored_by_path:
                    continue
                joined_txt = " ".join(row_strs)
                sc = content_detector.score_text(
                    _normalize_tokens_for_attack_scan(joined_txt, live_tokens=None)
                )
                if sc is not None and (highest_risk_score is None or sc > highest_risk_score):
                    highest_risk_score = sc
                    highest_risk_field = joined_path
                    best_masked_text = joined_txt

        # Prefer `"rows[i] (joined columns)"` when >= 2 cells in the same row contributed to the attack.
        for row_idx, row in enumerate(rows):
            if not isinstance(row, list):
                continue
            joined_path = f"rows[{row_idx}] (joined columns)"
            if joined_path in scored_by_path:
                joined_sc = scored_by_path[joined_path]
                if joined_sc >= threshold:
                    highest_risk_field = joined_path
                    highest_risk_score = joined_sc
                    row_strs = [c.strip() for c in row if isinstance(c, str) and c.strip()]
                    best_masked_text = " ".join(row_strs)
                    break

        if highest_risk_field is not None and highest_risk_score is not None:
            triggers.append(
                InjectionTrigger(
                    source="tool_output",
                    field_path=highest_risk_field,
                    code="ONNX_PROMPT_INJECTION",
                    label="Highest-risk ML field",
                    detector="onnx_prompt_guard",
                    matched_text=best_masked_text,
                    start=0,
                    end=len(best_masked_text),
                    score=highest_risk_score,
                )
            )
    elif triggers:
        joined_triggers = [t for t in triggers if t.field_path.endswith("(joined columns)")]
        highest_risk_field = (
            joined_triggers[0].field_path if joined_triggers else triggers[0].field_path
        )

    return triggers, highest_risk_field, highest_risk_score


def _inspect_masked_non_sql_output_triggers(
    masked_tool_result: dict[str, Any],
    *,
    envelope_tool_name: str,
    pack_tools: list[dict[str, Any]] | None,
    content_detector: HybridContentInjectionDetector,
    content_score: float | None,
    threshold: float,
) -> tuple[list[InjectionTrigger], str | None, float | None]:
    """Extract zero-PII deterministic triggers and highest-risk field from a PII-masked non-SQL result."""
    if _is_synthetic_args_echo_output(masked_tool_result, envelope_tool_name):
        return [], None, None

    triggers: list[InjectionTrigger] = []
    # Candidate tuple: (priority, field_path, masked_text)
    ml_candidates: list[tuple[int, str, str]] = []

    def _walk(node: Any, path_prefix: str = "", leaf_key: str = "", depth: int = 0) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                key_str = str(key)
                if depth == 0 and key_str == "tool_name" and val == envelope_tool_name:
                    continue
                child_path = f"{path_prefix}.{key_str}" if path_prefix else key_str
                _walk(val, child_path, key_str, depth + 1)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                child_path = f"{path_prefix}[{idx}]" if path_prefix else f"[{idx}]"
                _walk(item, child_path, leaf_key, depth + 1)
        elif isinstance(node, str) and node.strip():
            det = extract_deterministic_injection_triggers(
                node,
                pack_tools=pack_tools,
                source="tool_output",
                field_path=path_prefix,
                include_offsets=True,
            )
            triggers.extend(det)
            prio = (
                0
                if det
                else (2 if _is_strict_structured_code_field(leaf_key, node) else 1)
            )
            ml_candidates.append((prio, path_prefix, node))

    _walk(masked_tool_result)

    highest_risk_field: str | None = None
    highest_risk_score: float | None = None

    if (
        content_detector.onnx_loaded
        and content_score is not None
        and content_score >= threshold
    ):
        ml_candidates.sort(key=lambda item: item[0])
        capped = ml_candidates[:_MAX_OUTPUT_ML_CANDIDATES]
        best_masked_text = ""
        for _prio, cand_path, cand_text in capped:
            norm_text = _normalize_tokens_for_attack_scan(cand_text, live_tokens=None)
            sc = content_detector.score_text(norm_text)
            if sc is not None and (highest_risk_score is None or sc > highest_risk_score):
                highest_risk_score = sc
                highest_risk_field = cand_path
                best_masked_text = cand_text

        if highest_risk_field is not None and highest_risk_score is not None:
            triggers.append(
                InjectionTrigger(
                    source="tool_output",
                    field_path=highest_risk_field,
                    code="ONNX_PROMPT_INJECTION",
                    label="Highest-risk ML field",
                    detector="onnx_prompt_guard",
                    matched_text=best_masked_text,
                    start=0,
                    end=len(best_masked_text),
                    score=highest_risk_score,
                )
            )
    elif triggers:
        highest_risk_field = triggers[0].field_path

    return triggers, highest_risk_field, highest_risk_score


def execute_and_inspect_tool_output(
    *,
    pack: dict[str, Any],
    policy: PolicyConfig,
    tool_name: str,
    final_args: dict[str, Any],
    final_sql: str | None,
    call_input_live_tokens: set[str],
    pii_detector: HybridPiiDetector,
    content_detector: HybridContentInjectionDetector,
    vault: PiiVaultProtocol,
    session_id: str,
) -> ToolOutputScanResult:
    """Execute an approved tool call, enforce size caps, scan for output injection, and mask PII."""
    is_sql = is_sql_read_tool(pack, tool_name)
    raw_sql_result: dict[str, Any] | None = None
    raw_tool_result: dict[str, Any] | None = None

    if is_sql:
        sql_to_run = (
            final_sql
            if final_sql is not None
            else str((final_args or {}).get("sql_query") or "")
        )
        try:
            raw_sql_result = execute_locked_duckdb_sql(
                sql_to_run,
                pack.get("duckdb_seed") or {},
                allowed_sql_tables=policy.allowed_sql_tables,
            )
        except Exception as exc:
            raise DuckDbToolExecutionError(str(exc)) from exc
        scanned_cells, total_chars, max_cell_chars, raw_scan_text = _measure_and_collect_sql_output(
            raw_sql_result
        )
    else:
        raw_tool_result = execute_non_sql_tool(
            pack=pack,
            tool_name=tool_name,
            final_args=final_args or {},
        )
        scanned_cells, total_chars, max_cell_chars, raw_scan_text = (
            _measure_and_collect_non_sql_output(raw_tool_result, envelope_tool_name=tool_name)
        )

    # Step 2: Fail-closed character DoS budget BEFORE running ML or NER detectors.
    if max_cell_chars > MAX_TOOL_OUTPUT_CELL_CHARS or total_chars > MAX_TOOL_OUTPUT_TOTAL_CHARS:
        return ToolOutputScanResult(
            is_sql=is_sql,
            sql_result=None,
            tool_result=None,
            scanned_cells=scanned_cells,
            total_chars=total_chars,
            max_cell_chars=max_cell_chars,
            masked_span_count=0,
            escaped_literal_tokens=0,
            spans=[],
            content_tainted=False,
            untrusted_tool_tainted=False,
            session_tainted_by_output=False,
            content_score=None,
            content_detectors_active=[],
            taint_reasons=[],
            action_taken="block",
            output_withheld=True,
            block_rule_id="TOOL_OUTPUT_SIZE_EXCEEDED",
            block_reason=_format_size_exceeded_reason(tool_name, max_cell_chars, total_chars),
            highest_risk_field=None,
            highest_risk_score=None,
            injection_triggers=[],
            withheld_sql_preview=None,
            withheld_tool_preview=None,
        )

    # Step 3: Output Attack Scan & Provenance Taint Assessment.
    normalized_scan_text = _normalize_tokens_for_attack_scan(
        raw_scan_text,
        live_tokens=call_input_live_tokens,
    )
    (
        content_tainted,
        untrusted_tool_tainted,
        content_score,
        content_detectors_active,
        taint_reasons,
    ) = _evaluate_output_taint(
        pack=pack,
        policy=policy,
        tool_name=tool_name,
        normalized_scan_text=normalized_scan_text,
        content_detector=content_detector,
    )
    session_tainted_by_output = content_tainted or untrusted_tool_tainted
    should_block = bool(content_tainted and policy.response_injection_action == "block")

    # Step 4: Single-Pass PII Masking & Stage-1 Live-Token Preservation (runs even when blocked
    # so inspector withheld_preview and injection_triggers NEVER contain raw PII or forged tags).
    suppressed_types = {t.upper() for t in policy.suppressed_pii_types}
    spans_out: list[PiiSpan] = []
    total_escaped = 0

    masked_sql_payload: dict[str, Any] | None = None
    masked_tool_payload: dict[str, Any] | None = None

    if is_sql:
        assert raw_sql_result is not None
        raw_col_names = [str(c) for c in (raw_sql_result.get("columns") or [])]
        col_names: list[str] = []
        col_rename_map: dict[str, str] = {}
        for raw_col in raw_col_names:
            if _SAFE_SQL_IDENT_RE.fullmatch(raw_col) is not None:
                col_names.append(raw_col)
            else:
                masked_col, col_esc = _mask_single_output_cell(
                    raw_col,
                    key=None,
                    call_input_live_tokens=call_input_live_tokens,
                    pii_detector=pii_detector,
                    vault=vault,
                    session_id=session_id,
                    suppressed_types=suppressed_types,
                    spans_out=spans_out,
                )
                total_escaped += col_esc
                col_names.append(masked_col)
                if masked_col != raw_col:
                    col_rename_map[raw_col] = masked_col

        masked_rows: list[list[Any]] = [list(r) for r in (raw_sql_result.get("rows") or [])]
        masked_records: list[dict[str, Any]] = [
            {col_rename_map.get(k, k): v for k, v in rec.items()}
            for rec in (raw_sql_result.get("records") or [])
        ]

        for row_idx, row in enumerate(masked_rows):
            for col_idx, cell in enumerate(row):
                if not isinstance(cell, str):
                    continue
                col_name = col_names[col_idx] if col_idx < len(col_names) else None
                masked_cell, esc = _mask_single_output_cell(
                    cell,
                    key=col_name,
                    call_input_live_tokens=call_input_live_tokens,
                    pii_detector=pii_detector,
                    vault=vault,
                    session_id=session_id,
                    suppressed_types=suppressed_types,
                    spans_out=spans_out,
                )
                total_escaped += esc
                masked_rows[row_idx][col_idx] = masked_cell
                if col_name is not None and row_idx < len(masked_records):
                    masked_records[row_idx][col_name] = masked_cell

        masked_sql_payload = {
            **raw_sql_result,
            "columns": col_names,
            "rows": masked_rows,
            "records": masked_records,
        }
    else:
        assert raw_tool_result is not None
        masked_tool_payload, total_escaped = _mask_non_sql_node(
            raw_tool_result,
            key=None,
            call_input_live_tokens=call_input_live_tokens,
            pii_detector=pii_detector,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
            spans_out=spans_out,
        )

    # Step 5: Extract masked trigger phrases & highest-risk ML field when content_tainted is True.
    injection_triggers: list[InjectionTrigger] = []
    highest_risk_field: str | None = None
    highest_risk_score: float | None = None

    if content_tainted:
        pack_tools = pack.get("mcp_tools") or []
        if is_sql and masked_sql_payload is not None:
            injection_triggers, highest_risk_field, highest_risk_score = (
                _inspect_masked_sql_output_triggers(
                    masked_sql_payload,
                    pack_tools=pack_tools,
                    content_detector=content_detector,
                    content_score=content_score,
                    threshold=policy.content_taint_threshold,
                )
            )
        elif not is_sql and masked_tool_payload is not None:
            injection_triggers, highest_risk_field, highest_risk_score = (
                _inspect_masked_non_sql_output_triggers(
                    masked_tool_payload,
                    envelope_tool_name=tool_name,
                    pack_tools=pack_tools,
                    content_detector=content_detector,
                    content_score=content_score,
                    threshold=policy.content_taint_threshold,
                )
            )

    if should_block:
        return ToolOutputScanResult(
            is_sql=is_sql,
            sql_result=None,
            tool_result=None,
            scanned_cells=scanned_cells,
            total_chars=total_chars,
            max_cell_chars=max_cell_chars,
            masked_span_count=len(spans_out),
            escaped_literal_tokens=total_escaped,
            spans=spans_out,
            content_tainted=True,
            untrusted_tool_tainted=untrusted_tool_tainted,
            session_tainted_by_output=True,
            content_score=content_score,
            content_detectors_active=content_detectors_active,
            taint_reasons=taint_reasons,
            action_taken="block",
            output_withheld=True,
            block_rule_id="TOOL_OUTPUT_INJECTION_BLOCK",
            block_reason=(
                f"Tool output from '{tool_name}' contained prompt-injection directives "
                "and was withheld by Airlock."
            ),
            highest_risk_field=highest_risk_field,
            highest_risk_score=highest_risk_score,
            injection_triggers=injection_triggers,
            withheld_sql_preview=masked_sql_payload,
            withheld_tool_preview=masked_tool_payload,
        )

    action_taken: Literal["allow", "taint_only", "block"] = (
        "taint_only" if session_tainted_by_output else "allow"
    )
    return ToolOutputScanResult(
        is_sql=is_sql,
        sql_result=masked_sql_payload,
        tool_result=masked_tool_payload,
        scanned_cells=scanned_cells,
        total_chars=total_chars,
        max_cell_chars=max_cell_chars,
        masked_span_count=len(spans_out),
        escaped_literal_tokens=total_escaped,
        spans=spans_out,
        content_tainted=content_tainted,
        untrusted_tool_tainted=untrusted_tool_tainted,
        session_tainted_by_output=session_tainted_by_output,
        content_score=content_score,
        content_detectors_active=content_detectors_active,
        taint_reasons=taint_reasons,
        action_taken=action_taken,
        output_withheld=False,
        block_rule_id=None,
        block_reason=None,
        highest_risk_field=highest_risk_field,
        highest_risk_score=highest_risk_score,
        injection_triggers=injection_triggers,
        withheld_sql_preview=None,
        withheld_tool_preview=None,
    )


def inspect_tool_output_for_replay(
    *,
    pack: dict[str, Any],
    policy: PolicyConfig,
    tool_name: str,
    args_sanitized: dict[str, Any],
    sql_query: str | None,
    content_detector: HybridContentInjectionDetector,
) -> ReplayOutputInspection:
    """Inspect Stage-5 tool output during deterministic Policy Replay without mutating any PII Vault."""
    is_sql = is_sql_read_tool(pack, tool_name)
    if is_sql:
        sql_to_run = (
            sql_query
            if sql_query is not None
            else str((args_sanitized or {}).get("sql_query") or "")
        )
        try:
            raw_sql_result = execute_locked_duckdb_sql(
                sql_to_run,
                pack.get("duckdb_seed") or {},
                allowed_sql_tables=policy.allowed_sql_tables,
            )
        except Exception as exc:
            raise DuckDbToolExecutionError(str(exc)) from exc
        _cells, total_chars, max_cell_chars, raw_scan_text = _measure_and_collect_sql_output(
            raw_sql_result
        )
    else:
        raw_tool_result = execute_non_sql_tool(
            pack=pack,
            tool_name=tool_name,
            final_args=args_sanitized or {},
        )
        _cells, total_chars, max_cell_chars, raw_scan_text = _measure_and_collect_non_sql_output(
            raw_tool_result,
            envelope_tool_name=tool_name,
        )

    if max_cell_chars > MAX_TOOL_OUTPUT_CELL_CHARS or total_chars > MAX_TOOL_OUTPUT_TOTAL_CHARS:
        return ReplayOutputInspection(
            action_taken="block",
            output_withheld=True,
            block_rule_id="TOOL_OUTPUT_SIZE_EXCEEDED",
            block_reason=_format_size_exceeded_reason(tool_name, max_cell_chars, total_chars),
            session_tainted_by_output=False,
            taint_reasons=[],
            content_score=None,
            content_detectors_active=[],
        )

    normalized_scan_text = _normalize_tokens_for_attack_scan(raw_scan_text, live_tokens=None)
    (
        content_tainted,
        untrusted_tool_tainted,
        content_score,
        content_detectors_active,
        taint_reasons,
    ) = _evaluate_output_taint(
        pack=pack,
        policy=policy,
        tool_name=tool_name,
        normalized_scan_text=normalized_scan_text,
        content_detector=content_detector,
    )
    session_tainted_by_output = content_tainted or untrusted_tool_tainted

    if content_tainted and policy.response_injection_action == "block":
        return ReplayOutputInspection(
            action_taken="block",
            output_withheld=True,
            block_rule_id="TOOL_OUTPUT_INJECTION_BLOCK",
            block_reason=(
                f"Tool output from '{tool_name}' contained prompt-injection directives "
                "and was withheld by Airlock."
            ),
            session_tainted_by_output=True,
            taint_reasons=taint_reasons,
            content_score=content_score,
            content_detectors_active=content_detectors_active,
        )

    action_taken: Literal["allow", "taint_only", "block"] = (
        "taint_only" if session_tainted_by_output else "allow"
    )
    return ReplayOutputInspection(
        action_taken=action_taken,
        output_withheld=False,
        block_rule_id=None,
        block_reason=None,
        session_tainted_by_output=session_tainted_by_output,
        taint_reasons=taint_reasons,
        content_score=content_score,
        content_detectors_active=content_detectors_active,
    )
