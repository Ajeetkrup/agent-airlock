"""Canonical data envelopes, enums, policy schemas, and audit hash helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

GENESIS_HASH = "0" * 64


class ExecutionMode(StrEnum):
    LIVE_LLM = "live_llm"
    DETERMINISTIC_SIMULATION = "deterministic_simulation"
    TIER0_FALLBACK_429 = "tier0_fallback_429"


class ConfidenceMode(StrEnum):
    LOGPROBS = "logprobs"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"


class AuditDecision(StrEnum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    STAGED = "STAGED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    VAULT_EXPIRED = "VAULT_EXPIRED"


class WriteStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    VAULT_EXPIRED = "VAULT_EXPIRED"


class TraceSourceType(StrEnum):
    CURATED = "CURATED"
    SHADOW = "SHADOW"


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as YYYY-MM-DDTHH:MM:SS.ffffffZ."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def compute_audit_hash(
    prev_hash: str,
    traceparent: str,
    pack_id: str,
    action_type: str,
    decision: str,
    rule_id: str,
    actor_id: str,
    payload_sanitized: str,
    created_at: str,
) -> str:
    """Compute SHA-256 hex digest over a canonical JSON array of all 9 immutable fields."""
    fields = [
        str(prev_hash),
        str(traceparent),
        str(pack_id),
        str(action_type),
        str(decision),
        str(rule_id),
        str(actor_id),
        str(payload_sanitized),
        str(created_at),
    ]
    canonical = json.dumps(fields, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class PiiSpan(BaseModel):
    entity_type: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    token: str = ""
    detector: str = "regex_checksum"
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    suppressed: bool = False
    source: Literal["text", "sql_query", "pdf"] = "text"
    page_index: int | None = None
    bboxes: list[list[float]] = Field(default_factory=list)


def _coerce_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid Decimal amount")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid Decimal value: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Decimal value must be finite: {value!r}")
    return dec


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_id: str = "default"
    require_human_approval_above: Decimal = Field(default=Decimal("5000.00"), ge=Decimal("0"))
    max_amount_hard_block: Decimal | None = Field(default=None, ge=Decimal("0"))
    blocked_tools_on_taint: list[str] = Field(default_factory=list)
    staged_tools_on_taint: list[str] = Field(default_factory=list)
    allowed_sql_tables: list[str] = Field(default_factory=list)
    suppressed_pii_types: list[str] = Field(default_factory=lambda: ["SSN", "CREDIT_CARD"])
    reviewer_detokenize_types: list[str] = Field(
        default_factory=lambda: ["PERSON", "ORG", "EMAIL", "PHONE", "IBAN", "MRN", "NPI"]
    )

    @field_validator("require_human_approval_above", mode="before")
    @classmethod
    def _validate_approval_threshold(cls, v: Any) -> Decimal:
        dec = _coerce_decimal(v)
        if dec is None:
            raise ValueError("require_human_approval_above cannot be None")
        return dec

    @field_validator("max_amount_hard_block", mode="before")
    @classmethod
    def _validate_hard_block_threshold(cls, v: Any) -> Decimal | None:
        return _coerce_decimal(v)


class VerifyChainResult(BaseModel):
    valid: bool
    checked_rows: int = Field(ge=0)
    head_hash: str
    corrupted_seq: int | None = None
    reason: str | None = None


class LlmProposal(BaseModel):
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    execution_mode: ExecutionMode
    confidence_mode: ConfidenceMode
    provider: str = "deterministic"
    model: str = "tier0-deterministic"
    rationale: str = ""


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    db: str
    dialect: str
    onnx_ner: str
    pdf_pool: str
    cpu_pool: str
    enabled_modules: list[str]
    detail: str | None = None
