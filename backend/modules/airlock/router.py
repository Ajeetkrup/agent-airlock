from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import secrets
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Literal

import duckdb
import sqlglot
from fastapi import APIRouter, FastAPI, Header, HTTPException, Query, Request, Security
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_headers
from pydantic import BaseModel, Field, ValidationError
from sqlglot import exp
from starlette.routing import Route

from core.bulkheads import BulkheadRuntime
from core.db import Database, DuplicateIdempotencyKeyError, WriteAlreadyDecidedError
from core.envelope import (
    AuditDecision,
    ConfidenceMode,
    ExecutionMode,
    InjectionTrigger,
    InputSource,
    LlmProposal,
    PiiSpan,
    TaintAssessment,
    TaintOrigin,
    VerifyChainResult,
)
from core.llm_router import LlmProviderError, LlmRouter, LlmRouterError, LlmTimeoutError
from core.middleware import (
    BYOK_LLM_KEY,
    BYOK_LLM_MODEL,
    BYOK_LLM_PROVIDER,
    TRACEPARENT_ID,
    generate_traceparent,
)
from core.packs import load_all_packs
from core.pii_vault import PiiVaultProtocol, VaultExpiredError, VaultSessionError
from modules.airlock.injection_detector import (
    ContentInjectionResult,
    HybridContentInjectionDetector,
    OnnxInjectionEngine,
    inspect_input_injection_triggers,
)
from modules.airlock.pdf_ingress import (
    PdfIngressError,
    clear_pdf_cache,
    evict_cached_pdfs_for_session,
    process_pdf_ingress,
    render_cached_pdf_page,
    update_cached_pdf_taint,
)
from modules.airlock.pii_detector import (
    DetectedEntity,
    HybridPiiDetector,
    OnnxNerEngine,
    align_escaped_entities_to_raw,
    detect_regex_checksum_pii,
)
from modules.airlock.policy_replay import (
    run_policy_replay,
    start_replay_consumer,
    stop_replay_consumer,
)
from modules.airlock.taint_gate import (
    MONETARY_ARG_KEYS,
    PolicyValidationError,
    build_taint_assessment,
    evaluate_egress,
    is_sql_read_tool,
    merge_output_taint_assessment,
    parse_policy_yaml,
)
from modules.airlock.tool_output_gate import (
    DuckDbToolExecutionError,
    ToolOutputScanResult,
    execute_and_inspect_tool_output,
)

logger = logging.getLogger(__name__)

_REVIEWER_TOKEN_SCHEME = APIKeyHeader(name="X-Reviewer-Token", auto_error=False)


# ---------------------------------------------------------------------------
# Typed OpenAPI 3.1 Request / Response Schemas (H10, L2, R2-H2, R2-M2, R2-L5)
# ---------------------------------------------------------------------------


class SessionResponse(BaseModel):
    session_id: str
    ttl_seconds: int


class PackSummary(BaseModel):
    pack_id: str
    name: str
    tagline: str
    domain: str
    mcp_endpoint_path: str
    tool_count: int
    preset_count: int
    pdf_preset_count: int
    curated_trace_count: int


class PackListResponse(BaseModel):
    packs: list[PackSummary]


class PackDetailResponse(BaseModel):
    pack_id: str
    name: str
    tagline: str
    domain: str
    default_policy_yaml: str
    mcp_tools: list[dict[str, Any]]
    red_team_presets: list[dict[str, Any]]
    pdf_presets: list[dict[str, Any]]
    mcp_endpoint_path: str


class IngressJsonRequest(BaseModel):
    pack_id: str = "fintech"
    text: str | None = None
    pdf_preset: str | None = None
    pdf_cache_id: str | None = None
    render_only: bool = False
    page_index: int = Field(default=0, ge=0)
    tainted: bool | None = None
    input_source: InputSource | None = None
    session_id: str | None = None


class PdfIngressArtifact(BaseModel):
    page_count: int
    rendered_page_index: int
    redacted_png_base64: str
    redacted_bbox_count: int
    widgets_scanned: int
    pdf_cache_id: str | None = None


class IngressResponse(BaseModel):
    session_id: str
    pack_id: str
    tainted: bool
    session_tainted: bool = False
    taint: TaintAssessment = Field(default_factory=TaintAssessment)
    escaped_literal_tokens: int
    masked_text: str
    spans: list[PiiSpan]
    detectors_active: list[str]
    pdf: PdfIngressArtifact | None = None
    pdf_cache_id: str | None = None
    highest_risk_field: str | None = None
    highest_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    injection_triggers: list[InjectionTrigger] = Field(default_factory=list)


class BrowserProposal(BaseModel, extra="forbid"):
    """Untrusted client selection. A browser cannot submit a decision or override arguments."""

    model: Literal[
        "LFM3-1.7B-Q8_0",
        "qwen2.5-0.5b-instruct-q8_0",
        "LFM2.5-350M-Q8_0",
    ]
    tool_name: str = Field(min_length=1, max_length=128)


class MaskedModelInput(BaseModel):
    pack_id: str
    masked_input: str
    tainted: bool
    taint: TaintAssessment = Field(default_factory=TaintAssessment)
    tool_name: str
    args_masked: dict[str, Any]
    sql_query: str | None


class SimulateRequest(BaseModel):
    local_proposal: BrowserProposal | None = None
    pack_id: str = "fintech"
    text: str = ""
    tainted: bool = False
    input_source: InputSource = InputSource.USER_PROMPT
    tool_name: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    sql_query: str | None = None
    idempotency_key: str | None = None
    policy_yaml: str | None = None
    simulate_429: bool = False
    actor_id: str = "playground-agent"


class ProposedActionOut(BaseModel):
    tool_name: str
    args: dict[str, Any]
    provider: str
    model: str
    rationale: str


class SqlResultOut(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    records: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int
    truncated: bool = False


class AuditEventOut(BaseModel):
    seq: int
    prev_hash: str
    event_hash: str
    traceparent: str
    pack_id: str
    action_type: str
    decision: str
    rule_id: str
    actor_id: str
    payload_sanitized: str
    created_at: str


class WriteQueueItemOut(BaseModel):
    id: str
    pack_id: str
    idempotency_key: str
    session_id: str
    tool_name: str
    args_sanitized: dict[str, Any]
    diff_preview: str
    tainted_source: bool
    status: str
    rule_id: str
    traceparent: str
    decided_by: str | None = None
    decision_reason: str | None = None
    created_at: str
    decided_at: str | None = None


class WithheldOutputPreviewOut(BaseModel):
    kind: Literal["sql", "tool"]
    sql_result: SqlResultOut | None = None
    tool_result: dict[str, Any] | None = None


class ToolOutputScanOut(BaseModel):
    scanned_cells: int = 0
    total_chars: int = 0
    max_cell_chars: int = 0
    masked_span_count: int = 0
    escaped_literal_tokens: int = 0
    spans: list[PiiSpan] = Field(default_factory=list)
    content_tainted: bool = False
    untrusted_tool_tainted: bool = False
    session_tainted_by_output: bool = False
    content_score: float | None = Field(default=None, ge=0.0, le=1.0)
    content_detectors_active: list[str] = Field(default_factory=list)
    action_taken: Literal["allow", "taint_only", "block"] = "allow"
    output_withheld: bool = False
    block_rule_id: str | None = None
    highest_risk_field: str | None = None
    highest_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    injection_triggers: list[InjectionTrigger] = Field(default_factory=list)
    withheld_preview: WithheldOutputPreviewOut | None = None


class EgressResultOut(BaseModel):
    decision: str
    rule_id: str
    reason: str
    taint_triggered: bool
    tainted_source: bool
    taint: TaintAssessment = Field(default_factory=TaintAssessment)
    evidence_spans: list[str]
    sql_result: SqlResultOut | None = None
    tool_result: dict[str, Any] | None = None
    output_scan: ToolOutputScanOut | None = None
    write_queue_item: WriteQueueItemOut | None = None
    audit_event: AuditEventOut


class SimulateResponse(BaseModel):
    traceparent: str
    session_id: str
    pack_id: str
    session_tainted: bool = False
    taint: TaintAssessment = Field(default_factory=TaintAssessment)
    execution_mode: str
    confidence_mode: str
    ingress: IngressResponse
    outbound_wire_payload: dict[str, Any]
    proposed_action: ProposedActionOut
    egress: EgressResultOut


class QueueListResponse(BaseModel):
    items: list[WriteQueueItemOut]


class QueueDecisionRequest(BaseModel):
    decision: Literal["APPROVE", "REJECT"]
    reviewer_id: str = Field(default="reviewer@airlock.local", min_length=1, max_length=128)
    reason: str = Field(default="", max_length=500)


class QueueDecisionResponse(BaseModel):
    item: WriteQueueItemOut
    audit_event: AuditEventOut
    detokenized_execution_preview: dict[str, Any] | str | None = None


class AuditListResponse(BaseModel):
    events: list[AuditEventOut]


class ReplayRequest(BaseModel):
    pack_id: str
    policy_yaml: str


class ReplayTraceResultOut(BaseModel):
    trace_id: str
    title: str
    tool_name: str
    tainted: bool
    input_source: str = "user_prompt"
    baseline_taint_origins: list[str] = Field(default_factory=list)
    candidate_taint_origins: list[str] = Field(default_factory=list)
    amount: str | None = None
    sql_query: str | None = None
    baseline_decision: str
    baseline_rule_id: str
    candidate_decision: str
    candidate_rule_id: str
    flipped: bool
    candidate_reason: str


class ReplayResponse(BaseModel):
    pack_id: str
    total_curated: int
    flips_count: int
    summary: dict[str, Any]
    results: list[ReplayTraceResultOut]


# ---------------------------------------------------------------------------
# Runtime Guards & Helpers
# ---------------------------------------------------------------------------

_VAULT_TOKEN_RE = re.compile(r"<[A-Z0-9_]+_[0-9a-f]{16}>")
_STRICT_NUMERIC_AMOUNT_RE = re.compile(r"^[+-]?\$?\s*\d[\d,]*(?:\.\d+)?$")
_STRICT_CODE_TOKEN_RE = re.compile(r"^(?:[A-Z]{2,5}|[A-Za-z0-9]*[\d_-][A-Za-z0-9_-]{0,31})$")

_STRUCTURED_CODE_ARG_KEYS = frozenset(
    {
        "currency",
        "vendor_id",
        "invoice_ref",
        "site_code",
        "study_arm",
        "visit_code",
        "subject_code",
        "incident_id",
        "document_id",
        "postmortem_id",
        "report_id",
        "cost_center",
        "table_name",
        "service_name",
        "status",
    }
)


def _is_onnx_enabled() -> bool:
    return os.getenv("ENABLE_ONNX_NER", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _is_onnx_injection_enabled() -> bool:
    return os.getenv("ENABLE_ONNX_INJECTION", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _require_onnx_ready(app: FastAPI) -> None:
    """Fail closed with HTTP 503 when ENABLE_ONNX_NER=true but ONNX model is not loaded (H5)."""
    if _is_onnx_enabled() and getattr(app.state, "onnx_ner_status", "not_loaded") != "loaded":
        msg = "ONNX NER engine is enabled but unavailable; failing closed."
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ONNX_NER_UNAVAILABLE",
                "error_code": "ONNX_NER_UNAVAILABLE",
                "message": msg,
                "detail": msg,
            },
        )


def _require_injection_ready(app: FastAPI) -> None:
    """Fail closed with HTTP 503 when ENABLE_ONNX_INJECTION=true but injection model is not loaded."""
    if (
        _is_onnx_injection_enabled()
        and getattr(app.state, "onnx_injection_status", "not_loaded") != "loaded"
    ):
        msg = "ONNX prompt-injection engine is enabled but unavailable; failing closed."
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ONNX_INJECTION_UNAVAILABLE",
                "error_code": "ONNX_INJECTION_UNAVAILABLE",
                "message": msg,
                "detail": msg,
            },
        )


class _McpAsgiProxy:
    """Raw ASGI route proxy dispatching /mcp/{pack_id} and subpaths with ZERO 307 redirects."""

    def __init__(self, app: FastAPI, pack_id: str, sub_app: Any) -> None:
        self.app = app
        self.pack_id = pack_id
        self.sub_app = sub_app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            unavailable_payload: bytes | None = None
            if (
                _is_onnx_enabled()
                and getattr(self.app.state, "onnx_ner_status", "not_loaded") != "loaded"
            ):
                unavailable_payload = json.dumps(
                    {
                        "code": "ONNX_NER_UNAVAILABLE",
                        "error_code": "ONNX_NER_UNAVAILABLE",
                        "message": "ONNX NER engine is enabled but unavailable; failing closed.",
                        "detail": "ONNX NER engine is enabled but unavailable; failing closed.",
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
            elif (
                _is_onnx_injection_enabled()
                and getattr(self.app.state, "onnx_injection_status", "not_loaded") != "loaded"
            ):
                unavailable_payload = json.dumps(
                    {
                        "code": "ONNX_INJECTION_UNAVAILABLE",
                        "error_code": "ONNX_INJECTION_UNAVAILABLE",
                        "message": "ONNX prompt-injection engine is enabled but unavailable; failing closed.",
                        "detail": "ONNX prompt-injection engine is enabled but unavailable; failing closed.",
                    },
                    separators=(",", ":"),
                ).encode("utf-8")

            if unavailable_payload is not None:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(unavailable_payload)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": unavailable_payload, "more_body": False})
                return

        rest = (scope.get("path_params") or {}).get("rest", "")
        rewritten_path = "/" + str(rest).lstrip("/")
        new_scope = dict(scope)
        new_scope["path"] = rewritten_path
        new_scope["raw_path"] = rewritten_path.encode("latin-1")
        new_scope["root_path"] = f"/mcp/{self.pack_id}"
        await self.sub_app(new_scope, receive, send)


def _current_traceparent() -> str:
    tp = TRACEPARENT_ID.get()
    return tp if tp else generate_traceparent()


def _get_pack_or_404(app: FastAPI, pack_id: str) -> dict[str, Any]:
    packs: dict[str, dict[str, Any]] = getattr(app.state, "packs", None) or load_all_packs()
    pack = packs.get(pack_id)
    if pack is None:
        raise HTTPException(
            status_code=404,
            detail={"error_code": "UNKNOWN_PACK", "detail": f"Unknown domain pack '{pack_id}'."},
        )
    return pack


def _resolve_session(
    request: Request,
    vault: PiiVaultProtocol,
    *,
    body_session_id: str | None = None,
) -> str:
    """Validate a caller-provided session against PII Vault (rejecting unminted/expired) or mint fresh."""
    provided = (request.headers.get("X-Airlock-Session") or body_session_id or "").strip()
    if provided:
        if vault.has_session(provided):
            return provided
        if vault.is_expired_session(provided):
            raise HTTPException(
                status_code=410,
                detail={
                    "code": "VAULT_EXPIRED",
                    "error_code": "VAULT_EXPIRED",
                    "detail": "PII Vault session has expired or been evicted; mint a fresh session.",
                },
            )
        raise HTTPException(
            status_code=401,
            detail={
                "code": "INVALID_SESSION",
                "error_code": "INVALID_SESSION",
                "detail": "Unminted or invalid X-Airlock-Session header.",
            },
        )
    return vault.mint_session()


def _collect_live_tokens(value: Any, out: set[str]) -> None:
    if isinstance(value, str):
        out.update(_VAULT_TOKEN_RE.findall(value))
    elif isinstance(value, dict):
        for v in value.values():
            _collect_live_tokens(v, out)
    elif isinstance(value, list):
        for item in value:
            _collect_live_tokens(item, out)


def _mask_regex_only_string(
    raw_value: str,
    *,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    skip_entity_types: frozenset[str] = frozenset(),
) -> tuple[str, list[DetectedEntity], int]:
    """Escape literal tokens FIRST and run checksum/regex PII masking (without ONNX NER)."""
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


def _mask_sql_query_pii(
    sql_query: str | None,
    *,
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
) -> tuple[str | None, list[DetectedEntity], int]:
    """AST-aware SQL PII masker (R2-H1, R2-M1): masks all string literals & comments via FULL hybrid NER+regex.

    Unquoted numeric comparisons (e.g. `WHERE amount_usd < 1234567893`) stay intact, while
    unparseable SQL falls back to full `detector.mask_text(...)` so zero raw PII leaks.
    """
    if sql_query is None:
        return None, [], 0
    if not sql_query.strip():
        return sql_query, [], 0

    try:
        parsed_stmts = sqlglot.parse(sql_query, read="duckdb")
    except Exception:
        parsed_stmts = []

    if not parsed_stmts or any(stmt is None for stmt in parsed_stmts):
        # Malformed/unparseable SQL: fail safe with full hybrid PII masking.
        fallback_res = detector.mask_text(
            sql_query,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
        )
        aligned = align_escaped_entities_to_raw(sql_query, fallback_res.entities)
        return fallback_res.masked_text, aligned, fallback_res.escaped_literal_tokens

    collected_entities: list[DetectedEntity] = []
    minted_tokens: set[str] = set()
    total_escaped = 0
    search_cursor = 0

    def _mask_sql_fragment(raw_fragment: str, *, allow_strict_code_skip: bool) -> str:
        nonlocal total_escaped, search_cursor
        if not raw_fragment:
            return raw_fragment

        stripped = raw_fragment.strip()
        if (
            allow_strict_code_skip
            and len(stripped.split()) <= 1
            and _STRICT_CODE_TOKEN_RE.match(stripped)
        ):
            masked, ents, esc = _mask_regex_only_string(
                raw_fragment,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
            )
        else:
            res = detector.mask_text(
                raw_fragment,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
            )
            masked = res.masked_text
            ents = res.entities
            esc = res.escaped_literal_tokens

        total_escaped += esc
        frag_pos = sql_query.find(raw_fragment, search_cursor)
        if frag_pos == -1:
            frag_pos = sql_query.find(raw_fragment)
        base_offset = frag_pos if frag_pos >= 0 else 0
        if frag_pos >= 0:
            search_cursor = frag_pos + len(raw_fragment)

        aligned_ents = align_escaped_entities_to_raw(raw_fragment, ents)
        for ent in aligned_ents:
            if ent.token:
                minted_tokens.add(ent.token)
            collected_entities.append(
                DetectedEntity(
                    entity_type=ent.entity_type,
                    start=base_offset + ent.start,
                    end=base_offset + ent.end,
                    text=ent.text,
                    detector=ent.detector,
                    confidence=ent.confidence,
                    token=ent.token,
                    suppressed=ent.suppressed,
                )
            )
        return masked

    for stmt in parsed_stmts:
        assert stmt is not None
        for node in stmt.walk():
            if isinstance(node, exp.Literal) and node.is_string:
                raw_lit = str(node.this or "")
                masked_lit = _mask_sql_fragment(raw_lit, allow_strict_code_skip=True)
                node.set("this", masked_lit)

            if getattr(node, "comments", None):
                new_comments = [
                    _mask_sql_fragment(str(comment), allow_strict_code_skip=False)
                    for comment in node.comments
                ]
                node.comments = new_comments

    masked_sql = "; ".join(stmt.sql(dialect="duckdb") for stmt in parsed_stmts if stmt is not None)

    # Final safety sweep: escape any unminted <TYPE_hex> literal tokens outside string literals.
    placeholders: dict[str, str] = {}
    working_sql = masked_sql
    for idx, tok in enumerate(sorted(minted_tokens)):
        if tok in working_sql:
            marker = f"__AIRLOCK_SQL_TOK_{idx}__"
            placeholders[marker] = tok
            working_sql = working_sql.replace(tok, marker)
    working_sql, extra_esc = vault.escape_literal_tokens(working_sql)
    total_escaped += extra_esc
    for marker, tok in placeholders.items():
        working_sql = working_sql.replace(marker, tok)

    return working_sql, collected_entities, total_escaped


def _mask_string_for_arg(
    raw_value: str,
    *,
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    current_key: str | None,
    depth: int,
    allow_top_level_sql: bool,
    preserved_live_tokens: set[str] | None = None,
) -> tuple[str, int]:
    placeholders: dict[str, str] = {}
    working = raw_value
    if preserved_live_tokens:
        for idx, tok in enumerate(sorted(preserved_live_tokens)):
            if tok in working:
                marker = f"__AIRLOCK_LIVE_TOK_{idx}__"
                placeholders[marker] = tok
                working = working.replace(tok, marker)

    key_low = (current_key or "").strip().lower()
    stripped_working = working.strip()

    if depth == 1 and key_low == "sql_query" and allow_top_level_sql:
        masked_sql, _ents, esc_count = _mask_sql_query_pii(
            working,
            detector=detector,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
        )
        masked = masked_sql if masked_sql is not None else working
    elif key_low in MONETARY_ARG_KEYS and _STRICT_NUMERIC_AMOUNT_RE.match(stripped_working):
        # Strictly numeric monetary amounts only: shield 10-digit numbers from NPI/PHONE mangling (H3, R2-H1).
        masked, _ents, esc_count = _mask_regex_only_string(
            working,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
            skip_entity_types=frozenset({"NPI", "PHONE"}),
        )
    elif (
        key_low in _STRUCTURED_CODE_ARG_KEYS
        and len(stripped_working.split()) <= 1
        and _STRICT_CODE_TOKEN_RE.match(stripped_working)
    ):
        # Strictly structured code tokens only (e.g. USD, VEND-103, INV-2026-8812), NEVER names like Elena/Boston (R2-H1).
        masked, _ents, esc_count = _mask_regex_only_string(
            working,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
        )
    else:
        # Full hybrid ONNX NER + regex/checksum + literal-token escaping.
        res = detector.mask_text(
            working,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
        )
        masked = res.masked_text
        esc_count = res.escaped_literal_tokens

    for marker, tok in placeholders.items():
        masked = masked.replace(marker, tok)
    return masked, esc_count


def _mask_nested_value(
    value: Any,
    *,
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    current_key: str | None = None,
    depth: int = 0,
    allow_top_level_sql: bool = False,
    preserved_live_tokens: set[str] | None = None,
) -> tuple[Any, int]:
    """Recursively mask EVERY string in args with ZERO skip_keys bypass (H1, R2-H1)."""
    if isinstance(value, str):
        return _mask_string_for_arg(
            value,
            detector=detector,
            vault=vault,
            session_id=session_id,
            suppressed_types=suppressed_types,
            current_key=current_key,
            depth=depth,
            allow_top_level_sql=allow_top_level_sql,
            preserved_live_tokens=preserved_live_tokens,
        )
    if isinstance(value, dict):
        out_dict: dict[str, Any] = {}
        total_esc = 0
        for k, v in value.items():
            masked_v, esc = _mask_nested_value(
                v,
                detector=detector,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
                current_key=str(k),
                depth=depth + 1,
                allow_top_level_sql=allow_top_level_sql,
                preserved_live_tokens=preserved_live_tokens,
            )
            out_dict[k] = masked_v
            total_esc += esc
        return out_dict, total_esc
    if isinstance(value, list):
        out_list: list[Any] = []
        total_esc = 0
        for item in value:
            masked_item, esc = _mask_nested_value(
                item,
                detector=detector,
                vault=vault,
                session_id=session_id,
                suppressed_types=suppressed_types,
                current_key=current_key,
                depth=depth + 1,
                allow_top_level_sql=allow_top_level_sql,
                preserved_live_tokens=preserved_live_tokens,
            )
            out_list.append(masked_item)
            total_esc += esc
        return out_list, total_esc
    return value, 0


def _mask_args_only(
    args: dict[str, Any],
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    allow_top_level_sql: bool,
    preserved_live_tokens: set[str] | None = None,
) -> dict[str, Any]:
    masked, _esc = _mask_nested_value(
        args,
        detector=detector,
        vault=vault,
        session_id=session_id,
        suppressed_types=suppressed_types,
        depth=0,
        allow_top_level_sql=allow_top_level_sql,
        preserved_live_tokens=preserved_live_tokens,
    )
    return masked


def _mask_text_args_and_sql(
    text: str,
    args: dict[str, Any],
    sql_query: str | None,
    detector: HybridPiiDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    allow_top_level_sql: bool,
) -> tuple[Any, list[DetectedEntity], dict[str, Any], str | None, list[DetectedEntity], int]:
    mask_res = detector.mask_text(
        text,
        vault=vault,
        session_id=session_id,
        suppressed_types=suppressed_types,
    )
    aligned_text_entities = align_escaped_entities_to_raw(text, mask_res.entities)
    masked_args, args_esc = _mask_nested_value(
        args,
        detector=detector,
        vault=vault,
        session_id=session_id,
        suppressed_types=suppressed_types,
        depth=0,
        allow_top_level_sql=allow_top_level_sql,
    )
    masked_sql, sql_entities, sql_esc = _mask_sql_query_pii(
        sql_query,
        detector=detector,
        vault=vault,
        session_id=session_id,
        suppressed_types=suppressed_types,
    )
    total_escaped = mask_res.escaped_literal_tokens + args_esc + sql_esc
    return mask_res, aligned_text_entities, masked_args, masked_sql, sql_entities, total_escaped


_VAULT_TOKEN_PLACEHOLDER_RE = re.compile(r"<([A-Z0-9_]+)_[0-9a-f]{16}>")
_ESCAPED_TOKEN_PLACEHOLDER_RE = re.compile(r"\[ESCAPED_TOKEN:([A-Z0-9_]+)_[0-9a-fA-F]{4,32}\]")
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


def _normalize_masked_for_injection_score(masked_text: str) -> str:
    if not masked_text:
        return masked_text
    out = masked_text
    if "<" in out:
        out = _VAULT_TOKEN_PLACEHOLDER_RE.sub(
            lambda m: _VAULT_TOKEN_NOUNS.get(m.group(1), "redacted item"),
            out,
        )
    if "[ESCAPED_TOKEN:" in out:
        out = _ESCAPED_TOKEN_PLACEHOLDER_RE.sub(
            lambda m: _VAULT_TOKEN_NOUNS.get(m.group(1), "redacted item"),
            out,
        )
    return out


def _run_input_trigger_inspection(
    masked_text: str,
    masked_args: dict[str, Any],
    masked_sql: str | None,
    pack_tools: list[dict[str, Any]] | None,
    content_detector: HybridContentInjectionDetector,
    threshold: float,
) -> tuple[list[InjectionTrigger], str | None, float | None]:
    return inspect_input_injection_triggers(
        masked_text=masked_text,
        masked_args=masked_args,
        masked_sql=masked_sql,
        pack_tools=pack_tools,
        content_detector=content_detector,
        threshold=threshold,
        normalize_fn=_normalize_masked_for_injection_score,
    )


def _extract_mcp_analysis_text(untrusted_context: str, raw_args: dict[str, Any]) -> str:
    parts: list[str] = []
    if untrusted_context and untrusted_context.strip():
        parts.append(untrusted_context.strip())

    def _walk(val: Any, key: str | None = None) -> None:
        if isinstance(val, str):
            if (key or "").strip().lower() == "sql_query":
                return
            stripped = val.strip()
            if len(stripped) >= 8 and (" " in stripped or "/" in stripped or ";" in stripped):
                parts.append(stripped)
        elif isinstance(val, dict):
            for k, v in val.items():
                _walk(v, str(k))
        elif isinstance(val, list):
            for item in val:
                _walk(item, key)

    _walk(raw_args)
    return "\n".join(parts)


def _mask_and_analyze_request(
    text: str,
    args: dict[str, Any],
    sql_query: str | None,
    detector: HybridPiiDetector,
    content_detector: HybridContentInjectionDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    allow_top_level_sql: bool,
    pack_tools: list[dict[str, Any]] | None,
    content_threshold: float,
    analysis_text: str | None = None,
    content_taint_enabled: bool = True,
    collect_input_triggers: bool = False,
) -> tuple[
    Any,
    list[DetectedEntity],
    dict[str, Any],
    str | None,
    list[DetectedEntity],
    int,
    ContentInjectionResult,
    list[InjectionTrigger],
    str | None,
    float | None,
]:
    """Run PII masking and content-injection analysis in a single CPU pool handoff."""
    (
        mask_res,
        aligned_text_entities,
        masked_args,
        masked_sql,
        sql_entities,
        total_escaped,
    ) = _mask_text_args_and_sql(
        text,
        args,
        sql_query,
        detector,
        vault,
        session_id,
        suppressed_types,
        allow_top_level_sql,
    )
    target_text = (
        analysis_text if analysis_text is not None else _extract_mcp_analysis_text(text, args)
    )
    effective_sql_for_analysis = (
        sql_query
        if sql_query is not None
        else (str(args["sql_query"]) if isinstance(args.get("sql_query"), str) else None)
    )
    content_res = content_detector.analyze(
        target_text,
        pack_tools=pack_tools,
        sql_query=effective_sql_for_analysis,
        threshold=content_threshold,
    )
    input_triggers: list[InjectionTrigger] = []
    input_risk_field: str | None = None
    input_risk_score: float | None = None
    if collect_input_triggers and content_taint_enabled and content_res.detected:
        input_triggers, input_risk_field, input_risk_score = _run_input_trigger_inspection(
            mask_res.masked_text,
            masked_args,
            masked_sql,
            pack_tools,
            content_detector,
            content_threshold,
        )
    return (
        mask_res,
        aligned_text_entities,
        masked_args,
        masked_sql,
        sql_entities,
        total_escaped,
        content_res,
        input_triggers,
        input_risk_field,
        input_risk_score,
    )


def _mask_and_analyze_ingress_text(
    raw_text: str,
    detector: HybridPiiDetector,
    content_detector: HybridContentInjectionDetector,
    vault: PiiVaultProtocol,
    session_id: str,
    suppressed_types: set[str],
    pack_tools: list[dict[str, Any]] | None,
    content_threshold: float,
    content_taint_enabled: bool = True,
) -> tuple[
    Any,
    list[DetectedEntity],
    ContentInjectionResult,
    list[InjectionTrigger],
    str | None,
    float | None,
]:
    mask_res = detector.mask_text(
        raw_text,
        vault=vault,
        session_id=session_id,
        suppressed_types=suppressed_types,
    )
    aligned_entities = align_escaped_entities_to_raw(raw_text, mask_res.entities)
    content_res = content_detector.analyze(
        raw_text,
        pack_tools=pack_tools,
        threshold=content_threshold,
    )
    input_triggers: list[InjectionTrigger] = []
    input_risk_field: str | None = None
    input_risk_score: float | None = None
    if content_taint_enabled and content_res.detected:
        input_triggers, input_risk_field, input_risk_score = _run_input_trigger_inspection(
            mask_res.masked_text,
            {},
            None,
            pack_tools,
            content_detector,
            content_threshold,
        )
    return (
        mask_res,
        aligned_entities,
        content_res,
        input_triggers,
        input_risk_field,
        input_risk_score,
    )


def _serialize_own_taint_reasons(taint: TaintAssessment) -> list[dict[str, Any]]:
    return [
        {
            "origin": r.origin.value,
            "code": r.code,
            "label": r.label,
            "detail": r.detail,
            "detector": r.detector,
            "score": r.score,
            "input_source": taint.input_source.value,
        }
        for r in taint.reasons
        if r.origin != TaintOrigin.SESSION_INHERITED
    ]


def _serialize_taint_reason_list(
    reasons: list[Any],
    *,
    input_source: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in reasons:
        if isinstance(r, dict):
            entry = dict(r)
            if isinstance(entry.get("origin"), TaintOrigin):
                entry["origin"] = entry["origin"].value
            if input_source and entry.get("input_source") is None:
                entry["input_source"] = input_source
            out.append(entry)
        else:
            origin_val = r.origin.value if hasattr(r.origin, "value") else str(r.origin)
            if origin_val == TaintOrigin.SESSION_INHERITED.value:
                continue
            entry = {
                "origin": origin_val,
                "code": r.code,
                "label": r.label,
                "detail": r.detail,
                "detector": r.detector,
                "score": r.score,
            }
            if input_source:
                entry["input_source"] = input_source
            out.append(entry)
    return out


def _run_tool_output_gate(
    pack: dict[str, Any],
    policy: Any,
    tool_name: str,
    final_args: dict[str, Any],
    final_sql: str | None,
    call_input_live_tokens: set[str],
    pii_detector: HybridPiiDetector,
    content_detector: HybridContentInjectionDetector,
    vault: PiiVaultProtocol,
    session_id: str,
) -> ToolOutputScanResult:
    return execute_and_inspect_tool_output(
        pack=pack,
        policy=policy,
        tool_name=tool_name,
        final_args=final_args,
        final_sql=final_sql,
        call_input_live_tokens=call_input_live_tokens,
        pii_detector=pii_detector,
        content_detector=content_detector,
        vault=vault,
        session_id=session_id,
    )


def _build_output_scan_out(
    output_scan: ToolOutputScanResult,
    *,
    include_inspector_context: bool = True,
) -> ToolOutputScanOut:
    withheld_preview: WithheldOutputPreviewOut | None = None
    injection_triggers: list[InjectionTrigger] = []
    highest_risk_field: str | None = None
    highest_risk_score: float | None = None

    if include_inspector_context:
        highest_risk_field = output_scan.highest_risk_field
        highest_risk_score = output_scan.highest_risk_score
        injection_triggers = list(output_scan.injection_triggers)
        if output_scan.output_withheld:
            if output_scan.withheld_sql_preview is not None:
                withheld_preview = WithheldOutputPreviewOut(
                    kind="sql",
                    sql_result=SqlResultOut(**output_scan.withheld_sql_preview),
                    tool_result=None,
                )
            elif output_scan.withheld_tool_preview is not None:
                withheld_preview = WithheldOutputPreviewOut(
                    kind="tool",
                    sql_result=None,
                    tool_result=output_scan.withheld_tool_preview,
                )

    return ToolOutputScanOut(
        scanned_cells=output_scan.scanned_cells,
        total_chars=output_scan.total_chars,
        max_cell_chars=output_scan.max_cell_chars,
        masked_span_count=output_scan.masked_span_count,
        escaped_literal_tokens=output_scan.escaped_literal_tokens,
        spans=list(output_scan.spans),
        content_tainted=output_scan.content_tainted,
        untrusted_tool_tainted=output_scan.untrusted_tool_tainted,
        session_tainted_by_output=output_scan.session_tainted_by_output,
        content_score=output_scan.content_score,
        content_detectors_active=list(output_scan.content_detectors_active),
        action_taken=output_scan.action_taken,
        output_withheld=output_scan.output_withheld,
        block_rule_id=output_scan.block_rule_id,
        highest_risk_field=highest_risk_field,
        highest_risk_score=highest_risk_score,
        injection_triggers=injection_triggers,
        withheld_preview=withheld_preview,
    )


def _build_audit_output_scan_summary(output_scan: ToolOutputScanResult) -> dict[str, Any]:
    return {
        "scanned_cells": output_scan.scanned_cells,
        "total_chars": output_scan.total_chars,
        "max_cell_chars": output_scan.max_cell_chars,
        "masked_span_count": output_scan.masked_span_count,
        "escaped_literal_tokens": output_scan.escaped_literal_tokens,
        "content_tainted": output_scan.content_tainted,
        "untrusted_tool_tainted": output_scan.untrusted_tool_tainted,
        "session_tainted_by_output": output_scan.session_tainted_by_output,
        "content_score": output_scan.content_score,
        "content_detectors_active": list(output_scan.content_detectors_active),
        "action_taken": output_scan.action_taken,
        "output_withheld": output_scan.output_withheld,
        "block_rule_id": output_scan.block_rule_id,
        "highest_risk_field": output_scan.highest_risk_field,
        "highest_risk_score": output_scan.highest_risk_score,
        "trigger_codes": list(
            dict.fromkeys(t.code for t in output_scan.injection_triggers)
        ),
    }


def _run_replay_with_detector(
    pack: dict[str, Any],
    traces: list[dict[str, Any]],
    candidate_yaml: str,
    content_detector: HybridContentInjectionDetector | None,
) -> dict[str, Any]:
    return run_policy_replay(
        pack,
        traces,
        candidate_yaml,
        content_detector=content_detector,
    )


def _detokenize_nested_value(
    value: Any,
    *,
    vault: PiiVaultProtocol,
    session_id: str,
    allowed_types: set[str],
) -> Any:
    """Recursively detokenize ONLY leaf string values so quotes/backslashes never corrupt JSON (H7)."""
    if isinstance(value, str):
        return vault.detokenize(
            session_id,
            value,
            role="authorized_reviewer",
            allowed_types=allowed_types,
            require_live_tokens=True,
        )
    if isinstance(value, dict):
        return {
            k: _detokenize_nested_value(
                v,
                vault=vault,
                session_id=session_id,
                allowed_types=allowed_types,
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _detokenize_nested_value(
                item,
                vault=vault,
                session_id=session_id,
                allowed_types=allowed_types,
            )
            for item in value
        ]
    return value


def _serialize_entities(
    entities: list[Any],
    *,
    source: Literal["text", "sql_query", "pdf"] = "text",
) -> list[dict[str, Any]]:
    return [
        {
            "entity_type": ent.entity_type,
            "start": ent.start,
            "end": ent.end,
            "token": ent.token or "",
            "detector": ent.detector,
            "score": round(float(ent.confidence), 4),
            "suppressed": ent.suppressed,
            "source": source,
            "page_index": None,
            "bboxes": [],
        }
        for ent in entities
    ]


def _resolve_tool_kind(pack: dict[str, Any], tool_name: str) -> str:
    for tool in pack.get("mcp_tools") or []:
        if str(tool.get("name", "")) == tool_name:
            return str(tool.get("kind", "unknown"))
    return "unknown"


# ---------------------------------------------------------------------------
# Core Simulation Pipeline (REST + SSE)
# ---------------------------------------------------------------------------


async def _run_simulation_pipeline(
    *,
    app: FastAPI,
    req: SimulateRequest,
    session_id: str,
    emit_stage: Callable[[str, str, dict[str, Any]], Any] | None = None,
    prepare_local_input: bool = False,
) -> dict[str, Any]:
    _require_onnx_ready(app)
    _require_injection_ready(app)

    db: Database = app.state.db
    bulkheads: BulkheadRuntime = app.state.bulkheads
    vault: PiiVaultProtocol = app.state.pii_vault
    llm_router: LlmRouter = app.state.llm_router
    detector: HybridPiiDetector = app.state.pii_detector
    content_detector: HybridContentInjectionDetector = (
        getattr(app.state, "content_detector", None)
        or HybridContentInjectionDetector(onnx_engine=None)
    )

    pack = _get_pack_or_404(app, req.pack_id)
    local = req.local_proposal
    if prepare_local_input or local:
        if req.simulate_429 or any(
            var.get() for var in (BYOK_LLM_KEY, BYOK_LLM_PROVIDER, BYOK_LLM_MODEL)
        ):
            raise HTTPException(400, "Local AI cannot be combined with provider settings.")
        if (prepare_local_input and local) or req.policy_yaml:
            raise HTTPException(400, "Use the active rules and submit a proposal only after preparation.")
        for name in (req.tool_name, local.tool_name if local else None):
            if name and _resolve_tool_kind(pack, name) == "unknown":
                raise HTTPException(422, "Choose an action available in this scenario.")

    raw_policy_yaml = req.policy_yaml if req.policy_yaml else str(pack["default_policy_yaml"])
    try:
        policy = parse_policy_yaml(raw_policy_yaml)
    except PolicyValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_POLICY_YAML", "error_code": "INVALID_POLICY_YAML", "detail": str(exc)},
        ) from exc

    traceparent = _current_traceparent()
    suppressed_types = {t.upper() for t in policy.suppressed_pii_types}

    session_was_tainted = vault.is_session_tainted(session_id)
    session_taint_history = (
        vault.get_session_taint_history(session_id)
        if hasattr(vault, "get_session_taint_history")
        else []
    )

    requested_tool = req.tool_name
    if not requested_tool:
        tools = pack.get("mcp_tools") or []
        requested_tool = str(tools[0]["name"]) if tools else "unknown_tool"

    allow_top_sql = is_sql_read_tool(pack, requested_tool)

    # Stage 1: Airlock Ingress (CPU Thread Pool: PII masking + local prompt-injection analysis).
    if emit_stage:
        await emit_stage("ingress", "running", {"message": "Masking PII/PHI and scanning for hidden instructions..."})

    (
        mask_res,
        aligned_text_entities,
        masked_args,
        masked_sql,
        sql_entities,
        total_escaped,
        content_result,
        input_triggers,
        input_risk_field,
        input_risk_score,
    ) = await bulkheads.run_in_cpu_pool(
        _mask_and_analyze_request,
        req.text,
        dict(req.args),
        req.sql_query,
        detector,
        content_detector,
        vault,
        session_id,
        suppressed_types,
        allow_top_sql,
        pack.get("mcp_tools") or [],
        policy.content_taint_threshold,
        None,
        policy.content_taint_enabled,
        not prepare_local_input,
    )

    taint_assessment = build_taint_assessment(
        policy=policy,
        explicit_tainted=bool(req.tainted),
        input_source=req.input_source,
        content_result=content_result,
        session_was_tainted=session_was_tainted,
        session_taint_history=session_taint_history,
        current_request_key=req.idempotency_key,
    )
    if (
        taint_assessment.manual_flag
        or taint_assessment.source_tainted
        or taint_assessment.content_tainted
    ):
        vault.mark_session_tainted(
            session_id,
            reasons=_serialize_own_taint_reasons(taint_assessment),
            request_key=req.idempotency_key,
        )

    session_tainted = vault.is_session_tainted(session_id)
    effective_tainted = taint_assessment.effective_tainted
    taint_dict = taint_assessment.model_dump()

    spans_serialized = _serialize_entities(aligned_text_entities, source="text") + _serialize_entities(
        sql_entities, source="sql_query"
    )

    if emit_stage:
        await emit_stage(
            "ingress",
            "completed",
            {
                "span_count": len(spans_serialized),
                "escaped_literal_tokens": total_escaped,
                "detectors_active": mask_res.detectors_active,
                "effective_tainted": effective_tainted,
                "taint_origins": list(dict.fromkeys(r.origin.value for r in taint_assessment.reasons)),
            },
        )

    # Stage 2: Outbound Wire Construction + LLM Router proposal (zero raw PII leaves Airlock).
    effective_sql = masked_sql
    if effective_sql is None and isinstance(masked_args.get("sql_query"), str):
        effective_sql = masked_args["sql_query"]

    outbound_wire_payload = {
        "pack_id": req.pack_id,
        "masked_input": mask_res.masked_text,
        "tainted": effective_tainted,
        "tool_name": requested_tool,
        "args_masked": masked_args,
        "sql_query": effective_sql,
    }

    # Only the masked request goes back for on-device inference. Re-run all
    # checks on submission: the client may change its input between calls.
    if prepare_local_input:
        return {**outbound_wire_payload, "taint": taint_dict}

    if emit_stage:
        await emit_stage("llm_proposal", "running", {"message": "Evaluating action proposal via LLM Router..."})

    try:
        if local:
            proposal = LlmProposal(
                tool_name=local.tool_name,
                args=masked_args,
                execution_mode=ExecutionMode.LOCAL_AI,
                confidence_mode=ConfidenceMode.CLIENT_REPORTED,
                provider="browser",
                model=local.model,
                rationale="Browser-reported action. The gateway checks the submitted values.",
            )
        else:
            proposal = await llm_router.propose_action(
                pack_id=req.pack_id,
                masked_text=mask_res.masked_text,
                requested_tool=requested_tool,
                requested_args=masked_args,
                available_tools=pack.get("mcp_tools") or [],
                simulate_429=req.simulate_429,
                tainted=effective_tainted,
            )
    except LlmProviderError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_LLM_PROVIDER",
                "error_code": "INVALID_LLM_PROVIDER",
                "detail": str(exc),
            },
        ) from exc
    except (LlmTimeoutError, TimeoutError) as exc:
        raise HTTPException(
            status_code=504,
            detail={
                "code": "LLM_UPSTREAM_TIMEOUT",
                "error_code": "LLM_UPSTREAM_TIMEOUT",
                "detail": str(exc),
            },
        ) from exc
    except LlmRouterError as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "code": "LLM_UPSTREAM_ERROR",
                "error_code": "LLM_UPSTREAM_ERROR",
                "detail": str(exc),
            },
        ) from exc

    if proposal.execution_mode == ExecutionMode.LIVE_LLM:
        stage1_live_tokens: set[str] = set(_VAULT_TOKEN_RE.findall(mask_res.masked_text))
        if effective_sql:
            stage1_live_tokens.update(_VAULT_TOKEN_RE.findall(effective_sql))
        _collect_live_tokens(masked_args, stage1_live_tokens)
        final_args = await bulkheads.run_in_cpu_pool(
            _mask_args_only,
            dict(proposal.args),
            detector,
            vault,
            session_id,
            suppressed_types,
            is_sql_read_tool(pack, proposal.tool_name),
            stage1_live_tokens,
        )
    else:
        final_args = dict(proposal.args)

    final_sql = effective_sql
    if final_sql is None and isinstance(final_args.get("sql_query"), str):
        final_sql = final_args["sql_query"]

    if emit_stage:
        await emit_stage(
            "llm_proposal",
            "completed",
            {
                "execution_mode": proposal.execution_mode.value,
                "confidence_mode": proposal.confidence_mode.value,
                "tool_name": proposal.tool_name,
            },
        )

    # Stage 3: Airlock Egress Gate (Capability Taint + Tier-0 SQL AST + Decimal thresholds + 2PC).
    if emit_stage:
        await emit_stage("egress_gate", "running", {"message": "Enforcing Capability Taint & Tier-0 Gates..."})

    egress_eval = evaluate_egress(
        policy=policy,
        pack=pack,
        tool_name=proposal.tool_name,
        args=final_args,
        tainted=effective_tainted,
        input_text=mask_res.masked_text,
        sql_query=final_sql,
        taint_assessment=taint_assessment,
    )

    final_decision = egress_eval.decision
    final_rule_id = egress_eval.rule_id
    final_reason = egress_eval.reason
    final_taint_triggered = egress_eval.taint_triggered
    final_tainted_source = egress_eval.tainted_source
    merged_taint = taint_assessment

    sql_result_out: dict[str, Any] | None = None
    tool_result_out: dict[str, Any] | None = None
    output_scan_out: ToolOutputScanOut | None = None
    output_scan_summary: dict[str, Any] | None = None
    write_queue_item: dict[str, Any] | None = None

    if egress_eval.decision != AuditDecision.STAGED and emit_stage:
        await emit_stage(
            "egress_gate",
            "completed",
            {
                "decision": egress_eval.decision.value,
                "rule_id": egress_eval.rule_id,
                "taint_triggered": egress_eval.taint_triggered,
            },
        )

    # Stage 5: Unified Tool Execution + Output Size Budget, Injection Guard & PII Masking.
    if egress_eval.decision == AuditDecision.ALLOW:
        if emit_stage:
            await emit_stage(
                "tool_output_scan",
                "running",
                {"message": "Executing tool and scanning output for PII/PHI and hidden instructions..."},
            )

        call_input_live_tokens: set[str] = set()
        _collect_live_tokens(final_args, call_input_live_tokens)
        _collect_live_tokens(final_sql, call_input_live_tokens)

        try:
            output_scan = await bulkheads.run_in_cpu_pool(
                _run_tool_output_gate,
                pack,
                policy,
                proposal.tool_name,
                final_args,
                final_sql,
                call_input_live_tokens,
                detector,
                content_detector,
                vault,
                session_id,
            )
        except (DuckDbToolExecutionError, duckdb.Error) as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "DUCKDB_EXECUTION_ERROR",
                    "error_code": "DUCKDB_EXECUTION_ERROR",
                    "detail": f"DuckDB query failed: {exc}",
                },
            ) from exc

        if output_scan.session_tainted_by_output:
            clean_idem = (req.idempotency_key or "").strip()
            out_req_key = f"{clean_idem}:tool_output" if clean_idem else None
            vault.mark_session_tainted(
                session_id,
                reasons=_serialize_taint_reason_list(
                    output_scan.taint_reasons,
                    input_source=taint_assessment.input_source.value,
                ),
                request_key=out_req_key,
            )

        session_tainted = vault.is_session_tainted(session_id)
        merged_taint = merge_output_taint_assessment(
            taint_assessment,
            output_scan.taint_reasons,
            output_scan.content_score,
            output_scan.content_detectors_active,
        )
        output_scan_out = _build_output_scan_out(
            output_scan,
            include_inspector_context=True,
        )
        output_scan_summary = _build_audit_output_scan_summary(output_scan)

        if output_scan.output_withheld:
            final_decision = AuditDecision.BLOCK
            final_rule_id = output_scan.block_rule_id or "TOOL_OUTPUT_INJECTION_BLOCK"
            final_reason = output_scan.block_reason or "Tool output blocked by Airlock."
            final_taint_triggered = output_scan.session_tainted_by_output
            final_tainted_source = merged_taint.effective_tainted
            sql_result_out = None
            tool_result_out = None
        else:
            sql_result_out = (
                SqlResultOut(**output_scan.sql_result).model_dump()
                if output_scan.sql_result is not None
                else None
            )
            tool_result_out = output_scan.tool_result
            final_tainted_source = merged_taint.effective_tainted

        if emit_stage:
            await emit_stage(
                "tool_output_scan",
                "completed",
                {
                    "decision": final_decision.value,
                    "rule_id": final_rule_id,
                    "action_taken": output_scan.action_taken,
                    "output_withheld": output_scan.output_withheld,
                    "block_rule_id": output_scan.block_rule_id,
                    "masked_span_count": output_scan.masked_span_count,
                    "escaped_literal_tokens": output_scan.escaped_literal_tokens,
                    "scanned_cells": output_scan.scanned_cells,
                    "total_chars": output_scan.total_chars,
                    "session_tainted_by_output": output_scan.session_tainted_by_output,
                },
            )

    merged_taint_dict = merged_taint.model_dump()

    if egress_eval.decision == AuditDecision.STAGED:
        idem_key = (req.idempotency_key or "").strip() or str(uuid.uuid4())
        diff_preview = json.dumps(
            {
                "tool_name": proposal.tool_name,
                **({"browser_model": local.model} if local else {}),
                "args_sanitized": final_args,
                "tainted_source": egress_eval.tainted_source,
                "input_source": taint_assessment.input_source.value,
                "taint_origins": list(dict.fromkeys(r.origin.value for r in taint_assessment.reasons)),
                "taint_reasons": [
                    {"origin": r.origin.value, "code": r.code, "label": r.label, "detail": r.detail}
                    for r in taint_assessment.reasons
                ],
                "rule_id": egress_eval.rule_id,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        try:
            write_queue_item, audit_event = await db.stage_write_with_audit(
                pack_id=req.pack_id,
                idempotency_key=idem_key,
                session_id=session_id,
                tool_name=proposal.tool_name,
                args_sanitized=final_args,
                diff_preview=diff_preview,
                tainted_source=egress_eval.tainted_source,
                rule_id=egress_eval.rule_id,
                traceparent=traceparent,
                actor_id=req.actor_id,
            )
        except DuplicateIdempotencyKeyError as exc:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "DUPLICATE_IDEMPOTENCY_KEY",
                    "error_code": "DUPLICATE_IDEMPOTENCY_KEY",
                    "detail": str(exc),
                    "idempotency_key": idem_key,
                },
            ) from exc
        if emit_stage:
            await emit_stage(
                "egress_gate",
                "completed",
                {
                    "decision": egress_eval.decision.value,
                    "rule_id": egress_eval.rule_id,
                    "taint_triggered": egress_eval.taint_triggered,
                },
            )
    else:
        audit_payload = {
            "tool_name": proposal.tool_name,
            "args_sanitized": final_args,
            "sql_query": final_sql,
            "tainted": merged_taint.effective_tainted,
            "taint_triggered": final_taint_triggered,
            "input_source": merged_taint.input_source.value,
            "taint_origins": list(dict.fromkeys(r.origin.value for r in merged_taint.reasons)),
            "content_score": merged_taint.content_score,
            "taint": merged_taint_dict,
            "execution_mode": proposal.execution_mode.value,
            **({"browser_model": local.model} if local else {}),
            "escaped_literal_tokens": total_escaped,
            "pii_span_count": len(spans_serialized),
            **({"output_scan": output_scan_summary} if output_scan_summary is not None else {}),
        }
        audit_event = await db.append_audit_event(
            traceparent=traceparent,
            pack_id=req.pack_id,
            action_type="SIMULATE_EGRESS",
            decision=final_decision.value,
            rule_id=final_rule_id,
            actor_id=req.actor_id,
            payload_sanitized=audit_payload,
        )

    # Stage 4: Non-blocking SHADOW replay enqueue (post-redaction sanitized payload only).
    shadow_item = {
        "pack_id": req.pack_id,
        "trace_id": f"shadow-{traceparent[-19:]}-{uuid.uuid4().hex[:8]}",
        "title": f"{proposal.tool_name} ({final_decision.value})",
        "input_masked": mask_res.masked_text,
        "tool_name": proposal.tool_name,
        "args_sanitized": final_args,
        "sql_query": final_sql,
        "tainted": merged_taint.effective_tainted,
        "input_source": merged_taint.input_source.value,
        "decision": final_decision.value,
        "rule_id": final_rule_id,
        **({"output_scan": output_scan_summary} if output_scan_summary is not None else {}),
    }
    enqueued = bulkheads.enqueue_replay_nowait(shadow_item)
    if emit_stage:
        await emit_stage(
            "replay_enqueue",
            "completed",
            {"enqueued": enqueued, "dropped_replay_count": bulkheads.dropped_replay_count},
        )

    return {
        "traceparent": traceparent,
        "session_id": session_id,
        "pack_id": req.pack_id,
        "session_tainted": session_tainted,
        "taint": merged_taint_dict,
        "execution_mode": proposal.execution_mode.value,
        "confidence_mode": proposal.confidence_mode.value,
        "ingress": {
            "session_id": session_id,
            "pack_id": req.pack_id,
            "tainted": effective_tainted,
            "session_tainted": session_tainted,
            "taint": taint_dict,
            "escaped_literal_tokens": total_escaped,
            "masked_text": mask_res.masked_text,
            "spans": spans_serialized,
            "detectors_active": mask_res.detectors_active,
            "pdf": None,
            "pdf_cache_id": None,
            "highest_risk_field": input_risk_field,
            "highest_risk_score": input_risk_score,
            "injection_triggers": [t.model_dump() for t in input_triggers],
        },
        "outbound_wire_payload": outbound_wire_payload,
        "proposed_action": {
            "tool_name": proposal.tool_name,
            "args": final_args,
            "provider": proposal.provider,
            "model": proposal.model,
            "rationale": proposal.rationale,
        },
        "egress": {
            "decision": final_decision.value,
            "rule_id": final_rule_id,
            "reason": final_reason,
            "taint_triggered": final_taint_triggered,
            "tainted_source": final_tainted_source,
            "taint": merged_taint_dict,
            "evidence_spans": egress_eval.evidence_spans,
            "sql_result": sql_result_out,
            "tool_result": tool_result_out,
            "output_scan": output_scan_out.model_dump() if output_scan_out is not None else None,
            "write_queue_item": write_queue_item,
            "audit_event": audit_event,
        },
    }


# ---------------------------------------------------------------------------
# FastMCP Streamable HTTP Pack Server Factory
# ---------------------------------------------------------------------------


def _schema_type_to_python(schema_type: str | None) -> Any:
    mapping: dict[str, Any] = {
        "string": str,
        "boolean": bool,
        "integer": int,
        "number": float,
        "object": dict[str, Any],
        "array": list[Any],
    }
    return mapping.get((schema_type or "string").lower(), str)


def _build_pack_mcp_server(app: FastAPI, pack_id: str, pack: dict[str, Any]) -> FastMCP:
    mcp = FastMCP(name=f"AgentAirlock-{pack_id}")

    for tool_spec in pack.get("mcp_tools") or []:
        t_name = str(tool_spec["name"])
        t_desc = str(tool_spec.get("description") or f"Governed {pack_id} tool {t_name}")
        input_schema = tool_spec.get("input_schema") or {}
        props: dict[str, Any] = input_schema.get("properties") or {}
        required_set = set(input_schema.get("required") or [])

        def _make_handler(
            _pack_id: str = pack_id,
            _tool_name: str = t_name,
            _props: dict[str, Any] = props,
            _required: set[str] = required_set,
        ) -> Callable[..., Any]:
            async def _tool_handler(**kwargs: Any) -> dict[str, Any]:
                _require_onnx_ready(app)
                _require_injection_ready(app)

                db: Database = app.state.db
                bulkheads: BulkheadRuntime = app.state.bulkheads
                vault: PiiVaultProtocol = app.state.pii_vault
                detector: HybridPiiDetector = app.state.pii_detector
                content_detector: HybridContentInjectionDetector = (
                    getattr(app.state, "content_detector", None)
                    or HybridContentInjectionDetector(onnx_engine=None)
                )
                live_pack = _get_pack_or_404(app, _pack_id)
                policy = parse_policy_yaml(str(live_pack["default_policy_yaml"]))
                suppressed_types = {t.upper() for t in policy.suppressed_pii_types}

                headers = get_http_headers(include_all=True) or {}
                mcp_sid = str(headers.get("mcp-session-id") or "").strip()
                if mcp_sid:
                    vault_session_id = vault.bind_mcp_session(mcp_sid)
                else:
                    vault_session_id = vault.mint_session()

                untrusted_context = str(kwargs.pop("untrusted_context", "") or "")
                explicit_tainted = bool(kwargs.pop("tainted", False))
                raw_input_source = str(kwargs.pop("input_source", "") or "").strip().lower()
                if raw_input_source:
                    try:
                        resolved_source = InputSource(raw_input_source)
                    except ValueError:
                        resolved_source = (
                            InputSource.MCP_UNTRUSTED_CONTEXT
                            if untrusted_context.strip()
                            else InputSource.USER_PROMPT
                        )
                else:
                    resolved_source = (
                        InputSource.MCP_UNTRUSTED_CONTEXT
                        if untrusted_context.strip()
                        else InputSource.USER_PROMPT
                    )

                idem_key = str(kwargs.pop("idempotency_key", "") or "").strip()

                session_was_tainted = vault.is_session_tainted(vault_session_id)
                session_taint_history = (
                    vault.get_session_taint_history(vault_session_id)
                    if hasattr(vault, "get_session_taint_history")
                    else []
                )

                raw_args = {k: v for k, v in kwargs.items() if v is not None}
                allow_top_sql = is_sql_read_tool(live_pack, _tool_name)
                raw_sql = (
                    str(raw_args["sql_query"])
                    if isinstance(raw_args.get("sql_query"), str)
                    else None
                )
                analysis_text = _extract_mcp_analysis_text(untrusted_context, raw_args)
                (
                    mask_res,
                    _aligned_text_ents,
                    masked_args,
                    masked_sql,
                    _sql_ents,
                    _esc,
                    content_result,
                    _input_triggers,
                    _input_risk_field,
                    _input_risk_score,
                ) = await bulkheads.run_in_cpu_pool(
                    _mask_and_analyze_request,
                    untrusted_context,
                    raw_args,
                    raw_sql,
                    detector,
                    content_detector,
                    vault,
                    vault_session_id,
                    suppressed_types,
                    allow_top_sql,
                    live_pack.get("mcp_tools") or [],
                    policy.content_taint_threshold,
                    analysis_text,
                    policy.content_taint_enabled,
                    False,
                )

                taint_assessment = build_taint_assessment(
                    policy=policy,
                    explicit_tainted=explicit_tainted,
                    input_source=resolved_source,
                    content_result=content_result,
                    session_was_tainted=session_was_tainted,
                    session_taint_history=session_taint_history,
                    current_request_key=idem_key or None,
                )
                if (
                    taint_assessment.manual_flag
                    or taint_assessment.source_tainted
                    or taint_assessment.content_tainted
                ):
                    vault.mark_session_tainted(
                        vault_session_id,
                        reasons=_serialize_own_taint_reasons(taint_assessment),
                        request_key=idem_key or None,
                    )
                tainted = taint_assessment.effective_tainted
                taint_dict = taint_assessment.model_dump()

                sql_query = masked_sql
                if sql_query is None and isinstance(masked_args.get("sql_query"), str):
                    sql_query = masked_args["sql_query"]

                egress_eval = evaluate_egress(
                    policy=policy,
                    pack=live_pack,
                    tool_name=_tool_name,
                    args=masked_args,
                    tainted=tainted,
                    input_text=mask_res.masked_text,
                    sql_query=sql_query,
                    taint_assessment=taint_assessment,
                )

                traceparent = _current_traceparent()
                actor_id = f"mcp:{mcp_sid[:16]}" if mcp_sid else "mcp:anonymous"

                def _enqueue_mcp_shadow(
                    decision_str: str,
                    rule_id_str: str,
                    *,
                    tainted_val: bool | None = None,
                    output_scan_val: dict[str, Any] | None = None,
                ) -> None:
                    bulkheads.enqueue_replay_nowait(
                        {
                            "pack_id": _pack_id,
                            "trace_id": f"mcp-shadow-{traceparent[-19:]}-{uuid.uuid4().hex[:8]}",
                            "title": f"MCP {_tool_name} ({decision_str})",
                            "input_masked": mask_res.masked_text,
                            "tool_name": _tool_name,
                            "args_sanitized": masked_args,
                            "sql_query": sql_query,
                            "tainted": tainted if tainted_val is None else tainted_val,
                            "input_source": taint_assessment.input_source.value,
                            "decision": decision_str,
                            "rule_id": rule_id_str,
                            **(
                                {"output_scan": output_scan_val}
                                if output_scan_val is not None
                                else {}
                            ),
                        }
                    )

                if egress_eval.decision == AuditDecision.BLOCK:
                    audit_event = await db.append_audit_event(
                        traceparent=traceparent,
                        pack_id=_pack_id,
                        action_type="MCP_TOOL_CALL",
                        decision=AuditDecision.BLOCK.value,
                        rule_id=egress_eval.rule_id,
                        actor_id=actor_id,
                        payload_sanitized={
                            "tool_name": _tool_name,
                            "args_sanitized": masked_args,
                            "sql_query": sql_query,
                            "tainted": tainted,
                            "input_source": taint_assessment.input_source.value,
                            "taint": taint_dict,
                            "evidence_spans": egress_eval.evidence_spans,
                        },
                    )
                    _enqueue_mcp_shadow(AuditDecision.BLOCK.value, egress_eval.rule_id)
                    return {
                        "decision": "BLOCK",
                        "rule_id": egress_eval.rule_id,
                        "reason": egress_eval.reason,
                        "taint_triggered": egress_eval.taint_triggered,
                        "taint": taint_dict,
                        "evidence_spans": egress_eval.evidence_spans,
                        "traceparent": traceparent,
                        "audit_event": audit_event,
                    }

                if egress_eval.decision == AuditDecision.STAGED:
                    resolved_idem = idem_key or str(uuid.uuid4())
                    diff_preview = json.dumps(
                        {
                            "tool_name": _tool_name,
                            "args_sanitized": masked_args,
                            "tainted_source": egress_eval.tainted_source,
                            "input_source": taint_assessment.input_source.value,
                            "taint_origins": list(
                                dict.fromkeys(r.origin.value for r in taint_assessment.reasons)
                            ),
                            "taint_reasons": [
                                {"origin": r.origin.value, "code": r.code, "label": r.label, "detail": r.detail}
                                for r in taint_assessment.reasons
                            ],
                            "rule_id": egress_eval.rule_id,
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    try:
                        write_item, audit_event = await db.stage_write_with_audit(
                            pack_id=_pack_id,
                            idempotency_key=resolved_idem,
                            session_id=vault_session_id,
                            tool_name=_tool_name,
                            args_sanitized=masked_args,
                            diff_preview=diff_preview,
                            tainted_source=egress_eval.tainted_source,
                            rule_id=egress_eval.rule_id,
                            traceparent=traceparent,
                            actor_id=actor_id,
                        )
                    except DuplicateIdempotencyKeyError as exc:
                        return {
                            "decision": "CONFLICT",
                            "error_code": "DUPLICATE_IDEMPOTENCY_KEY",
                            "detail": str(exc),
                            "idempotency_key": resolved_idem,
                            "traceparent": traceparent,
                        }
                    _enqueue_mcp_shadow(AuditDecision.STAGED.value, egress_eval.rule_id)
                    return {
                        "decision": "STAGED",
                        "rule_id": egress_eval.rule_id,
                        "reason": egress_eval.reason,
                        "tainted_source": egress_eval.tainted_source,
                        "taint": taint_dict,
                        "write_queue_item": write_item,
                        "traceparent": traceparent,
                        "audit_event": audit_event,
                    }

                call_input_live_tokens: set[str] = set()
                _collect_live_tokens(masked_args, call_input_live_tokens)
                _collect_live_tokens(sql_query, call_input_live_tokens)

                try:
                    output_scan = await bulkheads.run_in_cpu_pool(
                        _run_tool_output_gate,
                        live_pack,
                        policy,
                        _tool_name,
                        masked_args,
                        sql_query,
                        call_input_live_tokens,
                        detector,
                        content_detector,
                        vault,
                        vault_session_id,
                    )
                except (DuckDbToolExecutionError, duckdb.Error) as exc:
                    audit_event = await db.append_audit_event(
                        traceparent=traceparent,
                        pack_id=_pack_id,
                        action_type="MCP_TOOL_CALL",
                        decision=AuditDecision.BLOCK.value,
                        rule_id="TIER0_SQL_EXEC_ERROR",
                        actor_id=actor_id,
                        payload_sanitized={
                            "tool_name": _tool_name,
                            "sql_query": sql_query,
                            "tainted": tainted,
                            "taint": taint_dict,
                            "error": str(exc)[:300],
                        },
                    )
                    _enqueue_mcp_shadow(AuditDecision.BLOCK.value, "TIER0_SQL_EXEC_ERROR")
                    return {
                        "decision": "BLOCK",
                        "rule_id": "TIER0_SQL_EXEC_ERROR",
                        "error_code": "DUCKDB_EXECUTION_ERROR",
                        "reason": f"DuckDB execution error: {exc}",
                        "taint": taint_dict,
                        "session_tainted": vault.is_session_tainted(vault_session_id),
                        "traceparent": traceparent,
                        "audit_event": audit_event,
                    }

                if output_scan.session_tainted_by_output:
                    out_req_key = f"{idem_key}:tool_output" if idem_key else None
                    vault.mark_session_tainted(
                        vault_session_id,
                        reasons=_serialize_taint_reason_list(
                            output_scan.taint_reasons,
                            input_source=taint_assessment.input_source.value,
                        ),
                        request_key=out_req_key,
                    )

                session_tainted = vault.is_session_tainted(vault_session_id)
                merged_taint = merge_output_taint_assessment(
                    taint_assessment,
                    output_scan.taint_reasons,
                    output_scan.content_score,
                    output_scan.content_detectors_active,
                )
                merged_taint_dict = merged_taint.model_dump()
                output_scan_out = _build_output_scan_out(
                    output_scan,
                    include_inspector_context=False,
                )
                output_scan_dict = output_scan_out.model_dump()
                output_scan_summary = _build_audit_output_scan_summary(output_scan)

                if output_scan.output_withheld:
                    final_decision = AuditDecision.BLOCK
                    final_rule_id = output_scan.block_rule_id or "TOOL_OUTPUT_INJECTION_BLOCK"
                    final_reason = output_scan.block_reason or "Tool output blocked by Airlock."
                else:
                    final_decision = AuditDecision.ALLOW
                    final_rule_id = egress_eval.rule_id
                    final_reason = egress_eval.reason

                audit_event = await db.append_audit_event(
                    traceparent=traceparent,
                    pack_id=_pack_id,
                    action_type="MCP_TOOL_CALL",
                    decision=final_decision.value,
                    rule_id=final_rule_id,
                    actor_id=actor_id,
                    payload_sanitized={
                        "tool_name": _tool_name,
                        "args_sanitized": masked_args,
                        "sql_query": sql_query,
                        "tainted": merged_taint.effective_tainted,
                        "input_source": merged_taint.input_source.value,
                        "taint_origins": list(
                            dict.fromkeys(r.origin.value for r in merged_taint.reasons)
                        ),
                        "taint": merged_taint_dict,
                        "output_scan": output_scan_summary,
                    },
                )
                _enqueue_mcp_shadow(
                    final_decision.value,
                    final_rule_id,
                    tainted_val=merged_taint.effective_tainted,
                    output_scan_val=output_scan_summary,
                )

                if output_scan.output_withheld:
                    return {
                        "decision": "BLOCK",
                        "rule_id": final_rule_id,
                        "reason": final_reason,
                        "pack_id": _pack_id,
                        "tool_name": _tool_name,
                        "vault_session_bound": bool(mcp_sid),
                        "taint_triggered": output_scan.session_tainted_by_output,
                        "taint": merged_taint_dict,
                        "session_tainted": session_tainted,
                        "output_scan": output_scan_dict,
                        "traceparent": traceparent,
                        "audit_event": audit_event,
                    }

                result_data = (
                    output_scan.sql_result
                    if output_scan.is_sql and output_scan.sql_result is not None
                    else (output_scan.tool_result or {})
                )
                return {
                    "decision": "ALLOW",
                    "rule_id": final_rule_id,
                    "pack_id": _pack_id,
                    "tool_name": _tool_name,
                    "vault_session_bound": bool(mcp_sid),
                    "taint": merged_taint_dict,
                    "session_tainted": session_tainted,
                    "data": result_data,
                    "output_scan": output_scan_dict,
                    "traceparent": traceparent,
                    "audit_event": audit_event,
                }

            params: list[inspect.Parameter] = []
            annotations: dict[str, Any] = {"return": dict[str, Any]}

            ordered_names = [n for n in _props if n in _required] + [
                n for n in _props if n not in _required
            ]
            for pname in ordered_names:
                ptype = _schema_type_to_python(_props[pname].get("type"))
                if pname in _required:
                    params.append(
                        inspect.Parameter(
                            pname,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            annotation=ptype,
                        )
                    )
                    annotations[pname] = ptype
                else:
                    params.append(
                        inspect.Parameter(
                            pname,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            default=None,
                            annotation=ptype | None,
                        )
                    )
                    annotations[pname] = ptype | None

            for extra_name, extra_type, extra_default in (
                ("untrusted_context", str, ""),
                ("tainted", bool, False),
                ("input_source", str, ""),
                ("idempotency_key", str, ""),
            ):
                if extra_name not in _props:
                    params.append(
                        inspect.Parameter(
                            extra_name,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            default=extra_default,
                            annotation=extra_type,
                        )
                    )
                    annotations[extra_name] = extra_type

            _tool_handler.__name__ = _tool_name
            _tool_handler.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
            _tool_handler.__annotations__ = annotations
            return _tool_handler

        mcp.tool(name=t_name, description=t_desc)(_make_handler())

    return mcp


# ---------------------------------------------------------------------------
# REST & SSE Router (/v1/airlock/*)
# ---------------------------------------------------------------------------


def _build_airlock_rest_router() -> APIRouter:
    router = APIRouter(prefix="/v1/airlock", tags=["airlock"])

    @router.post("/sessions", response_model=SessionResponse)
    async def mint_session(request: Request) -> JSONResponse:
        vault: PiiVaultProtocol = request.app.state.pii_vault
        session_id = vault.mint_session()
        ttl_seconds = getattr(vault, "ttl_seconds", 900)
        return JSONResponse(
            content={"session_id": session_id, "ttl_seconds": ttl_seconds},
            headers={"X-Airlock-Session": session_id},
        )

    @router.get("/packs", response_model=PackListResponse)
    async def list_packs(request: Request) -> dict[str, Any]:
        packs: dict[str, dict[str, Any]] = getattr(request.app.state, "packs", None) or load_all_packs()
        summaries = [
            {
                "pack_id": pid,
                "name": p.get("name", pid),
                "tagline": p.get("tagline", ""),
                "domain": p.get("domain", ""),
                "mcp_endpoint_path": f"/mcp/{pid}",
                "tool_count": len(p.get("mcp_tools") or []),
                "preset_count": len(p.get("red_team_presets") or []),
                "pdf_preset_count": len(p.get("pdf_presets") or []),
                "curated_trace_count": len(p.get("curated_traces") or []),
            }
            for pid, p in packs.items()
        ]
        return {"packs": summaries}

    @router.get("/packs/{pack_id}", response_model=PackDetailResponse)
    async def get_pack(pack_id: str, request: Request) -> dict[str, Any]:
        pack = _get_pack_or_404(request.app, pack_id)
        return {
            "pack_id": pack["pack_id"],
            "name": pack["name"],
            "tagline": pack["tagline"],
            "domain": pack["domain"],
            "default_policy_yaml": pack["default_policy_yaml"],
            "mcp_tools": pack.get("mcp_tools") or [],
            "red_team_presets": pack.get("red_team_presets") or [],
            "pdf_presets": pack.get("pdf_presets") or [],
            "mcp_endpoint_path": f"/mcp/{pack['pack_id']}",
        }

    @router.post(
        "/ingress",
        response_model=IngressResponse,
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": IngressJsonRequest.model_json_schema(),
                    },
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "file": {"type": "string", "format": "binary"},
                                "pack_id": {"type": "string", "default": "fintech"},
                                "page_index": {"type": "integer", "default": 0, "minimum": 0},
                                "tainted": {"type": "boolean", "default": False},
                                "input_source": {
                                    "type": "string",
                                    "enum": [src.value for src in InputSource],
                                },
                                "session_id": {"type": "string"},
                                "pdf_preset": {"type": "string"},
                                "text": {"type": "string"},
                            },
                        }
                    },
                },
            }
        },
    )
    async def ingress(
        request: Request,
        x_airlock_session: str | None = Header(default=None, alias="X-Airlock-Session"),
    ) -> JSONResponse:
        _ = x_airlock_session
        app = request.app
        _require_onnx_ready(app)
        _require_injection_ready(app)

        db: Database = app.state.db
        bulkheads: BulkheadRuntime = app.state.bulkheads
        vault: PiiVaultProtocol = app.state.pii_vault
        detector: HybridPiiDetector = app.state.pii_detector
        content_detector: HybridContentInjectionDetector = (
            getattr(app.state, "content_detector", None)
            or HybridContentInjectionDetector(onnx_engine=None)
        )

        content_type = (request.headers.get("content-type") or "").lower()
        pack_id = "fintech"
        text: str | None = None
        pdf_preset: str | None = None
        pdf_cache_id: str | None = None
        render_only = False
        pdf_bytes: bytes | None = None
        page_index = 0
        tainted_explicit: bool | None = None
        input_source_explicit: InputSource | None = None
        body_session_id: str | None = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            try:
                pack_id = str(form.get("pack_id") or "fintech").strip()
                body_session_id = str(form.get("session_id") or "").strip() or None
                try:
                    page_index = int(str(form.get("page_index") or "0"))
                    if page_index < 0:
                        raise ValueError("negative page_index")
                except ValueError as exc:
                    raise HTTPException(
                        status_code=422,
                        detail="page_index must be a non-negative integer.",
                    ) from exc

                tainted_raw = form.get("tainted")
                if tainted_raw is None:
                    tainted_explicit = None
                else:
                    tainted_explicit = str(tainted_raw).strip().lower() in {
                        "1",
                        "true",
                        "yes",
                        "on",
                    }

                input_source_raw = form.get("input_source")
                if input_source_raw is not None and str(input_source_raw).strip():
                    try:
                        input_source_explicit = InputSource(str(input_source_raw).strip().lower())
                    except ValueError as exc:
                        raise HTTPException(
                            status_code=422,
                            detail=f"Unsupported input_source: {str(input_source_raw)!r}",
                        ) from exc

                upload = form.get("file")
                if upload is not None and hasattr(upload, "read"):
                    pdf_bytes = await upload.read()
                else:
                    preset_val = form.get("pdf_preset")
                    pdf_preset = str(preset_val).strip() if preset_val else None
                    text_val = form.get("text")
                    text = str(text_val) if text_val is not None else None
            finally:
                await form.close()
        else:
            try:
                raw_body = await request.json()
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body.") from exc
            if not isinstance(raw_body, dict):
                raise HTTPException(status_code=422, detail="JSON body must be an object.")
            try:
                parsed_req = IngressJsonRequest.model_validate(raw_body)
            except ValidationError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=exc.errors(),
                ) from exc

            pack_id = parsed_req.pack_id.strip()
            text = parsed_req.text
            pdf_preset = parsed_req.pdf_preset
            pdf_cache_id = parsed_req.pdf_cache_id
            render_only = parsed_req.render_only
            page_index = parsed_req.page_index
            tainted_explicit = parsed_req.tainted
            input_source_explicit = parsed_req.input_source
            body_session_id = parsed_req.session_id

        pack = _get_pack_or_404(app, pack_id)
        session_id = _resolve_session(request, vault, body_session_id=body_session_id)
        policy = parse_policy_yaml(str(pack["default_policy_yaml"]))
        suppressed_types = {t.upper() for t in policy.suppressed_pii_types}

        # R2-M4: Check cached render_only page-turn BEFORE defaulting or applying session taint,
        # so turning pages on an untainted PDF NEVER taint-poisons a clean session!
        if pdf_cache_id and (render_only or (pdf_bytes is None and not pdf_preset)):
            try:
                cached = await render_cached_pdf_page(
                    session_id=session_id,
                    pack_id=pack_id,
                    pdf_cache_id=pdf_cache_id,
                    page_index=page_index,
                    bulkheads=bulkheads,
                    vault=vault,
                )
            except PdfIngressError as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    content={
                        "code": exc.error_code,
                        "error_code": exc.error_code,
                        "message": exc.detail,
                        "detail": exc.detail,
                    },
                    headers={"X-Airlock-Session": session_id},
                )
            if cached is not None:
                cached_taint = cached.get("taint") or TaintAssessment(
                    effective_tainted=bool(cached["tainted"]),
                    input_source=InputSource.EXTERNAL_PDF,
                ).model_dump()
                cached_triggers: list[InjectionTrigger] = []
                cached_risk_field: str | None = None
                cached_risk_score: float | None = None
                if policy.content_taint_enabled and bool(
                    isinstance(cached_taint, dict) and cached_taint.get("content_tainted")
                ):
                    (
                        cached_triggers,
                        cached_risk_field,
                        cached_risk_score,
                    ) = await bulkheads.run_in_cpu_pool(
                        _run_input_trigger_inspection,
                        str(cached["masked_text"] or ""),
                        {},
                        None,
                        pack.get("mcp_tools") or [],
                        content_detector,
                        policy.content_taint_threshold,
                    )
                return JSONResponse(
                    content={
                        "session_id": session_id,
                        "pack_id": pack_id,
                        "tainted": bool(cached["tainted"]),
                        "session_tainted": vault.is_session_tainted(session_id),
                        "taint": cached_taint,
                        "escaped_literal_tokens": cached["escaped_literal_tokens"],
                        "masked_text": cached["masked_text"],
                        "spans": cached["spans"],
                        "detectors_active": cached["detectors_active"],
                        "pdf": cached["pdf"],
                        "pdf_cache_id": cached["pdf_cache_id"],
                        "highest_risk_field": cached_risk_field,
                        "highest_risk_score": cached_risk_score,
                        "injection_triggers": [t.model_dump() for t in cached_triggers],
                    },
                    headers={"X-Airlock-Session": session_id},
                )
            if render_only and pdf_bytes is None and not pdf_preset:
                return JSONResponse(
                    status_code=404,
                    content={
                        "code": "PDF_CACHE_MISS",
                        "error_code": "PDF_CACHE_MISS",
                        "message": "Cached PDF entry expired, evicted, or belongs to a different pack.",
                        "detail": "PDF cache miss.",
                    },
                    headers={"X-Airlock-Session": session_id},
                )

        is_pdf_ingress = pdf_bytes is not None or bool(pdf_preset)
        resolved_source = (
            input_source_explicit
            if input_source_explicit is not None
            else (InputSource.EXTERNAL_PDF if is_pdf_ingress else InputSource.USER_PROMPT)
        )
        manual_flag = bool(tainted_explicit)
        ingress_req_key = f"ingress-{uuid.uuid4().hex[:12]}"

        session_was_tainted = vault.is_session_tainted(session_id)
        session_taint_history = (
            vault.get_session_taint_history(session_id)
            if hasattr(vault, "get_session_taint_history")
            else []
        )

        # Pre-assess manual/source taint so rejected malicious PDFs still lock session taint.
        pre_taint = build_taint_assessment(
            policy=policy,
            explicit_tainted=manual_flag,
            input_source=resolved_source,
            content_result=None,
            session_was_tainted=session_was_tainted,
            session_taint_history=session_taint_history,
            current_request_key=ingress_req_key,
        )
        if pre_taint.manual_flag or pre_taint.source_tainted:
            vault.mark_session_tainted(
                session_id,
                reasons=_serialize_own_taint_reasons(pre_taint),
                request_key=ingress_req_key,
            )

        content_result: ContentInjectionResult | None = None
        if is_pdf_ingress:
            try:
                pdf_result = await process_pdf_ingress(
                    pdf_bytes=pdf_bytes,
                    pdf_preset=pdf_preset,
                    page_index=page_index,
                    session_id=session_id,
                    suppressed_types=suppressed_types,
                    bulkheads=bulkheads,
                    detector=detector,
                    vault=vault,
                    pack_id=pack_id,
                    tainted=pre_taint.effective_tainted,
                    content_detector=content_detector,
                    pack_tools=pack.get("mcp_tools") or [],
                    content_threshold=policy.content_taint_threshold,
                )
            except PdfIngressError as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    content={
                        "code": exc.error_code,
                        "error_code": exc.error_code,
                        "message": exc.detail,
                        "detail": exc.detail,
                    },
                    headers={"X-Airlock-Session": session_id},
                )

            masked_text = pdf_result["masked_text"]
            escaped_count = pdf_result["escaped_literal_tokens"]
            spans_out = pdf_result["spans"]
            detectors_active = pdf_result["detectors_active"]
            pdf_meta = pdf_result["pdf"]
            out_cache_id = pdf_result.get("pdf_cache_id")
            content_result = pdf_result.get("content_result")
            ingress_triggers: list[InjectionTrigger] = []
            ingress_risk_field: str | None = None
            ingress_risk_score: float | None = None
            if (
                policy.content_taint_enabled
                and content_result is not None
                and content_result.detected
            ):
                (
                    ingress_triggers,
                    ingress_risk_field,
                    ingress_risk_score,
                ) = await bulkheads.run_in_cpu_pool(
                    _run_input_trigger_inspection,
                    masked_text,
                    {},
                    None,
                    pack.get("mcp_tools") or [],
                    content_detector,
                    policy.content_taint_threshold,
                )
        else:
            raw_text = str(text or "")
            (
                mask_res,
                aligned_entities,
                content_result,
                ingress_triggers,
                ingress_risk_field,
                ingress_risk_score,
            ) = await bulkheads.run_in_cpu_pool(
                _mask_and_analyze_ingress_text,
                raw_text,
                detector,
                content_detector,
                vault,
                session_id,
                suppressed_types,
                pack.get("mcp_tools") or [],
                policy.content_taint_threshold,
                policy.content_taint_enabled,
            )
            masked_text = mask_res.masked_text
            escaped_count = mask_res.escaped_literal_tokens
            spans_out = _serialize_entities(aligned_entities, source="text")
            detectors_active = mask_res.detectors_active
            pdf_meta = None
            out_cache_id = None

        taint_assessment = build_taint_assessment(
            policy=policy,
            explicit_tainted=manual_flag,
            input_source=resolved_source,
            content_result=content_result,
            session_was_tainted=session_was_tainted,
            session_taint_history=session_taint_history,
            current_request_key=ingress_req_key,
        )
        if (
            taint_assessment.manual_flag
            or taint_assessment.source_tainted
            or taint_assessment.content_tainted
        ):
            vault.mark_session_tainted(
                session_id,
                reasons=_serialize_own_taint_reasons(taint_assessment),
                request_key=ingress_req_key,
            )

        effective_tainted = taint_assessment.effective_tainted
        taint_dict = taint_assessment.model_dump()
        if out_cache_id:
            update_cached_pdf_taint(
                session_id,
                pack_id,
                out_cache_id,
                tainted=effective_tainted,
                taint=taint_dict,
            )

        await db.append_audit_event(
            traceparent=_current_traceparent(),
            pack_id=pack_id,
            action_type="INGRESS_PDF" if pdf_meta else "INGRESS_TEXT",
            decision=AuditDecision.ALLOW.value,
            rule_id="INGRESS_PII_MASK",
            actor_id="playground-client",
            payload_sanitized={
                "tainted": effective_tainted,
                "input_source": taint_assessment.input_source.value,
                "taint_origins": list(dict.fromkeys(r.origin.value for r in taint_assessment.reasons)),
                "taint": taint_dict,
                "escaped_literal_tokens": escaped_count,
                "span_count": len(spans_out),
                "detectors_active": detectors_active,
                "is_pdf": pdf_meta is not None,
                "pdf_page_count": pdf_meta["page_count"] if pdf_meta else None,
            },
        )

        return JSONResponse(
            content={
                "session_id": session_id,
                "pack_id": pack_id,
                "tainted": effective_tainted,
                "session_tainted": vault.is_session_tainted(session_id),
                "taint": taint_dict,
                "escaped_literal_tokens": escaped_count,
                "masked_text": masked_text,
                "spans": spans_out,
                "detectors_active": detectors_active,
                "pdf": pdf_meta,
                "pdf_cache_id": out_cache_id,
                "highest_risk_field": ingress_risk_field,
                "highest_risk_score": ingress_risk_score,
                "injection_triggers": [t.model_dump() for t in ingress_triggers],
            },
            headers={"X-Airlock-Session": session_id},
        )

    @router.post("/local-input", response_model=MaskedModelInput)
    async def local_input(req: SimulateRequest, request: Request) -> JSONResponse:
        """Mask input for a browser model without making a decision or staging a change."""
        session_id = _resolve_session(request, request.app.state.pii_vault)
        result = await _run_simulation_pipeline(
            app=request.app, req=req, session_id=session_id, prepare_local_input=True,
        )
        return JSONResponse(
            content=result, headers={"X-Airlock-Session": session_id, "Cache-Control": "no-store"}
        )

    @router.post("/simulate", response_model=SimulateResponse)
    async def simulate(
        req: SimulateRequest,
        request: Request,
        x_airlock_session: str | None = Header(default=None, alias="X-Airlock-Session"),
        x_llm_key: str | None = Header(default=None, alias="X-LLM-Key"),
        x_llm_provider: str | None = Header(default=None, alias="X-LLM-Provider"),
        x_llm_model: str | None = Header(default=None, alias="X-LLM-Model"),
    ) -> JSONResponse:
        _ = (x_airlock_session, x_llm_key, x_llm_provider, x_llm_model)
        _require_onnx_ready(request.app)
        _require_injection_ready(request.app)
        vault: PiiVaultProtocol = request.app.state.pii_vault
        session_id = _resolve_session(request, vault)
        result = await _run_simulation_pipeline(
            app=request.app,
            req=req,
            session_id=session_id,
        )
        return JSONResponse(content=result, headers={"X-Airlock-Session": session_id})

    @router.post(
        "/simulate/stream",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": (
                    "Server-Sent Events stream emitting `event: stage`, "
                    "15s `: keepalive` comments, `event: result` (SimulateResponse), and `event: error`."
                ),
                "content": {"text/event-stream": {"schema": {"type": "string"}}},
            }
        },
    )
    async def simulate_stream(
        req: SimulateRequest,
        request: Request,
        x_airlock_session: str | None = Header(default=None, alias="X-Airlock-Session"),
        x_llm_key: str | None = Header(default=None, alias="X-LLM-Key"),
        x_llm_provider: str | None = Header(default=None, alias="X-LLM-Provider"),
        x_llm_model: str | None = Header(default=None, alias="X-LLM-Model"),
    ) -> Any:
        _ = (x_airlock_session, x_llm_key, x_llm_provider, x_llm_model)
        app = request.app
        _require_onnx_ready(app)
        _require_injection_ready(app)
        vault: PiiVaultProtocol = app.state.pii_vault
        db: Database = app.state.db

        pack = _get_pack_or_404(app, req.pack_id)
        session_id = _resolve_session(request, vault)

        requested_tool = req.local_proposal.tool_name if req.local_proposal else req.tool_name
        if not requested_tool:
            tools = pack.get("mcp_tools") or []
            requested_tool = str(tools[0]["name"]) if tools else "unknown_tool"
        tool_kind = _resolve_tool_kind(pack, requested_tool)

        if (
            tool_kind != "read"
            and req.idempotency_key
            and req.idempotency_key.strip()
            and await db.exists_idempotency_key(req.pack_id, req.idempotency_key.strip())
        ):
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "DUPLICATE_IDEMPOTENCY_KEY",
                    "error_code": "DUPLICATE_IDEMPOTENCY_KEY",
                    "detail": (
                        f"Duplicate idempotency_key '{req.idempotency_key.strip()}' "
                        f"for pack '{req.pack_id}'"
                    ),
                    "idempotency_key": req.idempotency_key.strip(),
                },
            )

        event_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()

        async def _emit(stage: str, status: str, meta: dict[str, Any]) -> None:
            detail_msg = str(meta.get("message") or "")
            if not detail_msg and "decision" in meta:
                detail_msg = f"{meta['decision']} ({meta.get('rule_id', '')})"
            elif not detail_msg and "span_count" in meta:
                detail_msg = f"Masked {meta['span_count']} span(s)"
            await event_queue.put(
                (
                    "stage",
                    {
                        "stage": stage,
                        "label": stage.replace("_", " ").title(),
                        "status": status,
                        "detail": detail_msg,
                        "meta": meta,
                    },
                )
            )

        async def _driver() -> None:
            try:
                result = await _run_simulation_pipeline(
                    app=app,
                    req=req,
                    session_id=session_id,
                    emit_stage=_emit,
                )
                await event_queue.put(("result", result))
            except HTTPException as exc:
                err_code = (
                    exc.detail.get("error_code")
                    if isinstance(exc.detail, dict)
                    else f"HTTP_{exc.status_code}"
                )
                err_msg = (
                    exc.detail.get("detail")
                    if isinstance(exc.detail, dict)
                    else str(exc.detail)
                )
                await event_queue.put(
                    (
                        "error",
                        {
                            "status": exc.status_code,
                            "status_code": exc.status_code,
                            "code": err_code,
                            "error_code": err_code,
                            "message": err_msg,
                            "detail": exc.detail,
                        },
                    )
                )
            except Exception as exc:
                await event_queue.put(
                    (
                        "error",
                        {
                            "status": 500,
                            "status_code": 500,
                            "code": "INTERNAL_ERROR",
                            "message": str(exc),
                            "detail": str(exc),
                        },
                    )
                )
            finally:
                await event_queue.put(None)

        async def _sse_generator() -> AsyncIterator[str]:
            task = asyncio.create_task(_driver())
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(event_queue.get(), timeout=15.0)
                    except TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    ev_name, payload = item
                    data_json = json.dumps(payload, ensure_ascii=False)
                    yield f"event: {ev_name}\ndata: {data_json}\n\n"
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Airlock-Session": session_id,
            },
        )

    @router.get("/queue", response_model=QueueListResponse)
    async def list_queue(
        request: Request,
        pack_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        db: Database = request.app.state.db
        items = await db.list_write_queue(pack_id=pack_id, status=status, limit=limit)
        return {"items": items}

    @router.post("/queue/{item_id}/decision", response_model=QueueDecisionResponse)
    async def decide_queue_item(
        item_id: str,
        body: QueueDecisionRequest,
        request: Request,
        x_reviewer_token: str | None = Security(_REVIEWER_TOKEN_SCHEME),
    ) -> JSONResponse:
        expected_token = os.getenv("REVIEWER_TOKEN", "").strip()
        provided_token = (x_reviewer_token or request.headers.get("X-Reviewer-Token") or "").strip()
        if (
            not expected_token
            or not provided_token
            or not secrets.compare_digest(provided_token, expected_token)
        ):
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "FORBIDDEN_REVIEWER_TOKEN",
                    "error_code": "FORBIDDEN_REVIEWER_TOKEN",
                    "detail": "Missing, unset, or invalid X-Reviewer-Token header.",
                },
            )

        app = request.app
        db: Database = app.state.db
        vault: PiiVaultProtocol = app.state.pii_vault
        traceparent = _current_traceparent()

        item = await db.get_write_item(item_id)
        if item is None:
            raise HTTPException(
                status_code=404,
                detail={"error_code": "WRITE_ITEM_NOT_FOUND", "detail": f"Queue item '{item_id}' not found."},
            )
        if item["status"] != "PENDING":
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "WRITE_ALREADY_DECIDED",
                    "error_code": "WRITE_ALREADY_DECIDED",
                    "detail": f"Queue item '{item_id}' is already {item['status']}.",
                },
            )

        if body.decision == "REJECT":
            try:
                updated_item, audit_event = await db.decide_write_with_audit(
                    item_id=item_id,
                    new_status="REJECTED",
                    decided_by=body.reviewer_id,
                    traceparent=traceparent,
                    rule_id="HUMAN_2PC_REJECTED",
                    decision_reason=body.reason,
                )
            except WriteAlreadyDecidedError as exc:
                raise HTTPException(
                    status_code=409,
                    detail={"error_code": "WRITE_ALREADY_DECIDED", "detail": str(exc)},
                ) from exc
            return JSONResponse(
                content={
                    "item": updated_item,
                    "audit_event": audit_event,
                    "detokenized_execution_preview": None,
                }
            )

        # APPROVE path: verify live PII Vault session + recursive leaf detokenization BEFORE committing (H7).
        pack = _get_pack_or_404(app, str(item["pack_id"]))
        policy = parse_policy_yaml(str(pack["default_policy_yaml"]))
        allowed_detok_types = {t.upper() for t in policy.reviewer_detokenize_types}
        item_session_id = str(item["session_id"])

        try:
            vault.detokenize(
                item_session_id,
                "",
                role="authorized_reviewer",
                allowed_types=allowed_detok_types,
                require_live_tokens=True,
            )
            detokenized_preview = _detokenize_nested_value(
                item["args_sanitized"],
                vault=vault,
                session_id=item_session_id,
                allowed_types=allowed_detok_types,
            )
        except (VaultExpiredError, VaultSessionError) as exc:
            try:
                expired_item, expired_audit = await db.decide_write_with_audit(
                    item_id=item_id,
                    new_status="VAULT_EXPIRED",
                    decided_by=body.reviewer_id,
                    traceparent=traceparent,
                    rule_id="VAULT_TTL_EXPIRED",
                    decision_reason=body.reason or str(exc),
                )
            except WriteAlreadyDecidedError as race_exc:
                raise HTTPException(
                    status_code=409,
                    detail={"error_code": "WRITE_ALREADY_DECIDED", "detail": str(race_exc)},
                ) from race_exc
            return JSONResponse(
                status_code=410,
                content={
                    "code": "VAULT_EXPIRED",
                    "error_code": "VAULT_EXPIRED",
                    "message": f"VAULT_EXPIRED: {exc}",
                    "detail": f"VAULT_EXPIRED: {exc}",
                    "item": expired_item,
                    "audit_event": expired_audit,
                },
            )

        try:
            updated_item, audit_event = await db.decide_write_with_audit(
                item_id=item_id,
                new_status="APPROVED",
                decided_by=body.reviewer_id,
                traceparent=traceparent,
                rule_id="HUMAN_2PC_APPROVED",
                decision_reason=body.reason,
                mark_executed=True,
            )
        except WriteAlreadyDecidedError as exc:
            raise HTTPException(
                status_code=409,
                detail={"error_code": "WRITE_ALREADY_DECIDED", "detail": str(exc)},
            ) from exc

        return JSONResponse(
            content={
                "item": updated_item,
                "audit_event": audit_event,
                "detokenized_execution_preview": detokenized_preview,
            }
        )

    @router.get("/audit", response_model=AuditListResponse)
    async def list_audit(
        request: Request,
        pack_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        db: Database = request.app.state.db
        events = await db.list_audit_events(pack_id=pack_id, limit=limit)
        return {"events": events}

    @router.get("/audit/verify", response_model=VerifyChainResult)
    async def verify_audit(request: Request) -> dict[str, Any]:
        db: Database = request.app.state.db
        result = await db.verify_chain()
        return result.model_dump()

    @router.post("/replay", response_model=ReplayResponse)
    async def replay_policy(body: ReplayRequest, request: Request) -> dict[str, Any]:
        app = request.app
        db: Database = app.state.db
        bulkheads: BulkheadRuntime = app.state.bulkheads
        pack = _get_pack_or_404(app, body.pack_id)
        traces = await db.list_traces(body.pack_id, source_type="CURATED")
        if not traces:
            traces = list(pack.get("curated_traces") or [])
        content_detector: HybridContentInjectionDetector | None = getattr(
            app.state, "content_detector", None
        )
        try:
            return await bulkheads.run_in_cpu_pool(
                _run_replay_with_detector,
                pack,
                traces,
                body.policy_yaml,
                content_detector,
            )
        except PolicyValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_POLICY_YAML",
                    "error_code": "INVALID_POLICY_YAML",
                    "detail": str(exc),
                },
            ) from exc

    return router


def _resolve_onnx_model_dir() -> Path:
    raw = os.getenv("ONNX_MODEL_DIR", "./models/ner").strip() or "./models/ner"
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    backend_root = Path(__file__).resolve().parents[2]
    alt = backend_root / raw
    return alt if alt.exists() else candidate


def _resolve_injection_model_dir() -> Path:
    raw = os.getenv("INJECTION_MODEL_DIR", "./models/injection").strip() or "./models/injection"
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    backend_root = Path(__file__).resolve().parents[2]
    alt = backend_root / raw
    return alt if alt.exists() else candidate


def register(app: FastAPI) -> dict[str, Any]:
    """Register AgentAirlock REST/SSE routes, 4 zero-307 FastMCP servers, and lifespan hooks."""
    app.include_router(_build_airlock_rest_router())

    if not hasattr(app.state, "lifespan_hooks"):
        app.state.lifespan_hooks = []

    @contextlib.asynccontextmanager
    async def _airlock_runtime_lifespan(application: FastAPI) -> AsyncIterator[None]:
        onnx_enabled = _is_onnx_enabled()
        onnx_engine: OnnxNerEngine | None = None
        if onnx_enabled:
            model_dir = _resolve_onnx_model_dir()
            try:
                onnx_engine = OnnxNerEngine(model_dir)
                application.state.onnx_ner_status = "loaded"
                application.state.onnx_ner_model = onnx_engine.model_id
            except Exception as exc:
                logger.error("Failed to load ONNX NER model from %s: %s", model_dir, exc)
                application.state.onnx_ner_status = "error"
                application.state.onnx_ner_model = None
        else:
            application.state.onnx_ner_status = "disabled"
            application.state.onnx_ner_model = None

        application.state.onnx_ner_engine = onnx_engine
        application.state.pii_detector = HybridPiiDetector(onnx_engine=onnx_engine)

        injection_enabled = _is_onnx_injection_enabled()
        injection_engine: OnnxInjectionEngine | None = None
        if injection_enabled:
            inj_dir = _resolve_injection_model_dir()
            try:
                injection_engine = OnnxInjectionEngine(inj_dir)
                application.state.onnx_injection_status = "loaded"
                application.state.onnx_injection_model = injection_engine.model_id
            except Exception as exc:
                logger.error(
                    "Failed to load ONNX prompt-injection model from %s: %s", inj_dir, exc
                )
                application.state.onnx_injection_status = "error"
                application.state.onnx_injection_model = None
        else:
            application.state.onnx_injection_status = "disabled"
            application.state.onnx_injection_model = None

        application.state.onnx_injection_engine = injection_engine
        application.state.content_detector = HybridContentInjectionDetector(
            onnx_engine=injection_engine
        )

        # Register vault eviction callback to purge cached raw PDFs immediately on session expiry (R2-M4).
        vault: PiiVaultProtocol | None = getattr(application.state, "pii_vault", None)
        if vault is not None and hasattr(vault, "register_eviction_callback"):
            vault.register_eviction_callback(evict_cached_pdfs_for_session)

        replay_task = start_replay_consumer(application)
        application.state.replay_consumer_task = replay_task
        try:
            yield
        finally:
            await stop_replay_consumer(replay_task)
            clear_pdf_cache()

    app.state.lifespan_hooks.append(_airlock_runtime_lifespan)

    # Mount 4 path-scoped FastMCP Streamable HTTP sub-apps with ZERO 307 redirects.
    packs = load_all_packs()
    mcp_endpoints: list[str] = []
    mcp_servers: dict[str, FastMCP] = {}

    for pack_id, pack in packs.items():
        mcp_server = _build_pack_mcp_server(app, pack_id, pack)
        sub_app = mcp_server.http_app(path="/")
        proxy = _McpAsgiProxy(app, pack_id, sub_app)

        app.router.routes.append(
            Route(
                f"/mcp/{pack_id}",
                endpoint=proxy,
                methods=["GET", "POST", "DELETE"],
            )
        )
        app.router.routes.append(
            Route(
                f"/mcp/{pack_id}/{{rest:path}}",
                endpoint=proxy,
                methods=["GET", "POST", "DELETE"],
            )
        )

        @contextlib.asynccontextmanager
        async def _mcp_lifespan(_app: FastAPI, _sub: Any = sub_app) -> AsyncIterator[None]:
            async with _sub.lifespan(_sub):
                yield

        app.state.lifespan_hooks.append(_mcp_lifespan)
        mcp_servers[pack_id] = mcp_server
        mcp_endpoints.append(f"/mcp/{pack_id}")

    app.state.mcp_servers = mcp_servers
    meta = {
        "module": "airlock",
        "version": "1.0.0",
        "rest_prefix": "/v1/airlock",
        "mcp_endpoints": mcp_endpoints,
    }
    if hasattr(app.state, "module_metadata") and isinstance(app.state.module_metadata, dict):
        app.state.module_metadata["airlock"] = meta
    return meta
