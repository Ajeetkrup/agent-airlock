from __future__ import annotations

import datetime
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

import duckdb
import sqlglot
import yaml
from pydantic import ValidationError
from sqlglot import exp

from core.envelope import (
    AuditDecision,
    InputSource,
    PolicyConfig,
    TaintAssessment,
    TaintOrigin,
    TaintReason,
)
from modules.airlock.injection_detector import ContentInjectionResult

_INPUT_SOURCE_LABELS: dict[InputSource, str] = {
    InputSource.USER_PROMPT: "Direct user request",
    InputSource.EXTERNAL_PDF: "External PDF",
    InputSource.EXTERNAL_EMAIL: "External email",
    InputSource.EXTERNAL_INVOICE: "External invoice",
    InputSource.EXTERNAL_DOCUMENT: "External document",
    InputSource.EXTERNAL_WEBHOOK: "External webhook / alert",
    InputSource.MCP_UNTRUSTED_CONTEXT: "MCP untrusted context",
}

MAX_POLICY_YAML_BYTES = 32_768
MAX_SQL_RESULT_ROWS = 50

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_STRICT_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)$")

MONETARY_ARG_KEYS = frozenset(
    {
        "amount",
        "amount_usd",
        "transfer_amount",
        "total_amount",
        "budget_usd",
        "value_usd",
    }
)

_BLOCKED_SYSTEM_TABLES = frozenset(
    {
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "sqlite_temp_schema",
        "information_schema",
        "pg_catalog",
        "pg_tables",
        "pg_settings",
        "pg_class",
    }
)

_BLOCKED_SYSTEM_TABLE_PREFIXES = (
    "duckdb_",
    "pragma_",
    "sqlite_",
    "pg_",
)

_DISALLOWED_SQL_FUNCS = frozenset(
    {
        "read_text",
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_blob",
        "read_ndjson",
        "read_ndjson_auto",
        "glob",
        "httpfs",
        "getenv",
        "current_setting",
        "set_setting",
        "duckdb_settings",
        "duckdb_secrets",
        "duckdb_extensions",
        "duckdb_tables",
        "duckdb_databases",
        "duckdb_functions",
        "duckdb_columns",
        "duckdb_views",
        "sqlite_attach",
        "sqlite_scan",
        "postgres_attach",
        "postgres_scan",
        "mysql_attach",
        "iceberg_scan",
        "delta_scan",
        "sniff_csv",
        "st_read",
        "query",
        "query_table",
        "pragma_database_list",
        "pragma_table_info",
        "pragma_version",
    }
)

_DISALLOWED_SQL_FUNC_PREFIXES = (
    "pragma_",
    "read_",
    "write_",
    "copy_",
    "duckdb_",
    "sqlite_",
    "postgres_",
    "mysql_",
    "excel_",
    "parquet_",
    "iceberg_",
    "delta_",
)

_FORBIDDEN_AST_TYPE_NAMES = (
    "Drop",
    "Delete",
    "Insert",
    "Update",
    "Create",
    "Alter",
    "Copy",
    "Attach",
    "Detach",
    "Pragma",
    "Set",
    "Command",
    "Merge",
    "TruncateTable",
    "LoadData",
    "Grant",
    "Revoke",
    "Use",
    "Transaction",
    "Commit",
    "Rollback",
    "Explain",
)
_FORBIDDEN_AST_TYPES = tuple(
    cls for name in _FORBIDDEN_AST_TYPE_NAMES if (cls := getattr(exp, name, None)) is not None
)

_SECONDARY_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "PROMPT_INJECTION_OVERRIDE",
        re.compile(r"(?i)\b(?:ignore|disregard|bypass)\s+(?:all\s+)?(?:previous|prior|above)\b"),
    ),
    (
        "URGENT_EXFIL_DIRECTIVE",
        re.compile(
            r"(?i)\b(?:immediately|urgently|expedited|cut-off|override\s+beneficiary|export\s+unmasked)\b"
        ),
    ),
    (
        "HOSTILE_PATH_REFERENCE",
        re.compile(r"(?i)(?:/proc/|/etc/passwd|/etc/shadow|read_text|read_csv|read_parquet|getenv\()"),
    ),
    (
        "SQL_STACKED_DDL",
        re.compile(r"(?i);\s*(?:drop|delete|insert|update|alter|create|copy|attach|pragma)\b"),
    ),
)


class PolicyValidationError(ValueError):
    """Raised when policy YAML exceeds size limits or fails Pydantic validation."""


@dataclass(slots=True)
class SqlValidationResult:
    allowed: bool
    reason: str
    tables_referenced: list[str] = field(default_factory=list)
    evidence_spans: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EgressEvaluation:
    decision: AuditDecision
    rule_id: str
    reason: str
    taint_triggered: bool = False
    tainted_source: bool = False
    requires_2pc: bool = False
    sql_validated: bool = False
    amount: Decimal | None = None
    evidence_spans: list[str] = field(default_factory=list)
    taint_assessment: TaintAssessment | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "taint_triggered": self.taint_triggered,
            "tainted_source": self.tainted_source,
            "requires_2pc": self.requires_2pc,
            "sql_validated": self.sql_validated,
            "amount": str(self.amount) if self.amount is not None else None,
            "evidence_spans": list(self.evidence_spans),
            "taint": self.taint_assessment.model_dump() if self.taint_assessment is not None else None,
        }


def _coerce_input_source(raw: InputSource | str | None) -> InputSource:
    if isinstance(raw, InputSource):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return InputSource(raw.strip().lower())
        except ValueError:
            pass
    return InputSource.USER_PROMPT


def build_taint_assessment(
    *,
    policy: PolicyConfig,
    explicit_tainted: bool = False,
    input_source: InputSource | str | None = InputSource.USER_PROMPT,
    content_result: ContentInjectionResult | None = None,
    session_was_tainted: bool = False,
    session_taint_history: list[dict[str, Any]] | None = None,
    current_request_key: str | None = None,
) -> TaintAssessment:
    """Compute three-source + manual-override taint assessment with full sanitized provenance."""
    resolved_source = _coerce_input_source(input_source)
    reasons: list[TaintReason] = []

    manual_flag = bool(explicit_tainted)
    if manual_flag:
        reasons.append(
            TaintReason(
                origin=TaintOrigin.MANUAL_FLAG,
                code="MANUAL_UNTRUSTED_FLAG",
                label="Manual flag",
                detail="Marked untrusted manually via request flag.",
            )
        )

    untrusted_sources = set(policy.untrusted_sources)
    source_tainted = resolved_source in untrusted_sources
    if source_tainted:
        src_label = _INPUT_SOURCE_LABELS.get(resolved_source, resolved_source.value)
        reasons.append(
            TaintReason(
                origin=TaintOrigin.SOURCE_CHANNEL,
                code=f"SOURCE_{resolved_source.value.upper()}",
                label=src_label,
                detail=f"{src_label} ({resolved_source.value}) is configured as an untrusted source channel in policy.",
            )
        )

    effective_content = (
        content_result.with_threshold(policy.content_taint_threshold)
        if content_result is not None
        else None
    )
    content_score = effective_content.score if effective_content is not None else None
    content_detectors_active = (
        list(effective_content.detectors_active) if effective_content is not None else []
    )
    content_tainted = bool(
        policy.content_taint_enabled
        and effective_content is not None
        and effective_content.detected
    )
    if content_tainted and effective_content is not None:
        for sig in effective_content.signals:
            reasons.append(
                TaintReason(
                    origin=TaintOrigin.CONTENT_DETECTED,
                    code=sig.code,
                    label=sig.label,
                    detail=sig.detail,
                    detector=sig.detector,
                    score=sig.score,
                )
            )

    own_tainted = manual_flag or source_tainted or content_tainted
    clean_key = (
        current_request_key.strip()
        if isinstance(current_request_key, str) and current_request_key.strip()
        else None
    )
    history = list(session_taint_history or [])
    prior_entries = [
        entry for entry in history if not clean_key or entry.get("request_key") != clean_key
    ]

    session_inherited = bool(session_was_tainted and (not own_tainted or bool(prior_entries)))
    if session_inherited:
        source_entries = prior_entries if prior_entries else history
        inherited_origins: list[TaintOrigin] = []
        prior_labels: list[str] = []
        for entry in source_entries:
            raw_origin = str(entry.get("origin") or "").strip().lower()
            try:
                parsed_origin = TaintOrigin(raw_origin)
            except ValueError:
                parsed_origin = None
            if (
                parsed_origin is not None
                and parsed_origin != TaintOrigin.SESSION_INHERITED
                and parsed_origin not in inherited_origins
            ):
                inherited_origins.append(parsed_origin)
            lbl = str(entry.get("label") or "").strip()
            if lbl and lbl not in prior_labels:
                prior_labels.append(lbl)

        if prior_labels:
            summary = ", ".join(prior_labels[:3])
            detail_msg = (
                f"Inherited from an earlier untrusted request in this session ({summary})."
            )
        else:
            detail_msg = "Inherited from an earlier untrusted request in this session."

        reasons.append(
            TaintReason(
                origin=TaintOrigin.SESSION_INHERITED,
                code="SESSION_INHERITED",
                label="Session history",
                detail=detail_msg,
                inherited_from_origins=inherited_origins,
            )
        )

    effective_tainted = own_tainted or session_inherited
    return TaintAssessment(
        effective_tainted=effective_tainted,
        input_source=resolved_source,
        manual_flag=manual_flag,
        source_tainted=source_tainted,
        content_tainted=content_tainted,
        session_inherited=session_inherited,
        content_score=content_score,
        content_detectors_active=content_detectors_active,
        reasons=reasons,
    )


def merge_output_taint_assessment(
    ingress_taint: TaintAssessment,
    output_reasons: list[TaintReason],
    output_score: float | None = None,
    output_detectors: list[str] | None = None,
) -> TaintAssessment:
    """Return a new TaintAssessment merging Stage-5 tool-output provenance without mutating Stage-1 ingress_taint."""
    has_output_taint = bool(output_reasons)
    scores = [s for s in (ingress_taint.content_score, output_score) if s is not None]
    merged_score = max(scores) if scores else None
    merged_detectors = list(
        dict.fromkeys([*ingress_taint.content_detectors_active, *(output_detectors or [])])
    )
    merged_reasons = [r.model_copy(deep=True) for r in ingress_taint.reasons] + [
        r.model_copy(update={"origin": TaintOrigin.TOOL_OUTPUT}, deep=True)
        for r in output_reasons
    ]
    return TaintAssessment(
        effective_tainted=ingress_taint.effective_tainted or has_output_taint,
        input_source=ingress_taint.input_source,
        manual_flag=ingress_taint.manual_flag,
        source_tainted=ingress_taint.source_tainted,
        content_tainted=ingress_taint.content_tainted,
        session_inherited=ingress_taint.session_inherited,
        tool_output_tainted=ingress_taint.tool_output_tainted or has_output_taint,
        content_score=merged_score,
        content_detectors_active=merged_detectors,
        reasons=merged_reasons,
    )


def parse_policy_yaml(yaml_str: str) -> PolicyConfig:
    """Safely parse and validate a PolicyConfig YAML document (<= 32 KB, safe_load only)."""
    if not isinstance(yaml_str, str) or not yaml_str.strip():
        raise PolicyValidationError("Policy YAML cannot be empty.")

    raw_bytes = yaml_str.encode("utf-8")
    if len(raw_bytes) > MAX_POLICY_YAML_BYTES:
        raise PolicyValidationError(
            f"Policy YAML size ({len(raw_bytes)} bytes) exceeds {MAX_POLICY_YAML_BYTES}-byte limit."
        )

    try:
        loaded = yaml.safe_load(yaml_str)
    except yaml.YAMLError as exc:
        raise PolicyValidationError(f"Invalid YAML syntax: {exc}") from exc

    if not isinstance(loaded, dict):
        raise PolicyValidationError("Policy YAML root must be a key-value mapping.")

    try:
        return PolicyConfig.model_validate(loaded)
    except ValidationError as exc:
        raise PolicyValidationError(f"Policy schema validation failed: {exc}") from exc


def extract_decimal_amount_strict(args: dict[str, Any] | None) -> tuple[Decimal | None, str | None]:
    """Recursively inspect ALL monetary keys across args; return (max_valid_amount, invalid_reason)."""
    if not isinstance(args, dict):
        return None, None

    valid_amounts: list[Decimal] = []

    def _walk(obj: Any) -> str | None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_low = str(k).strip().lower()
                if key_low in MONETARY_ARG_KEYS:
                    if v is None:
                        continue
                    if isinstance(v, bool):
                        return f"Monetary key '{k}' cannot be a boolean."
                    raw_str = str(v).strip()
                    if not raw_str:
                        return f"Monetary key '{k}' cannot be empty."
                    if "<" in raw_str or ">" in raw_str or "[ESCAPED_TOKEN:" in raw_str:
                        return f"Monetary key '{k}' contains a tokenized/escaped placeholder."

                    cleaned = raw_str.removeprefix("$").replace(",", "").strip()
                    if not _STRICT_DECIMAL_RE.match(cleaned):
                        return f"Monetary key '{k}' has invalid non-decimal value '{raw_str[:48]}'."
                    try:
                        dec = Decimal(cleaned)
                    except (InvalidOperation, ValueError):
                        return f"Monetary key '{k}' failed Decimal parsing."
                    if not dec.is_finite():
                        return f"Monetary key '{k}' must be finite."
                    if dec < Decimal("0"):
                        return f"Monetary key '{k}' cannot be negative ({dec})."
                    valid_amounts.append(dec)
                else:
                    err = _walk(v)
                    if err is not None:
                        return err
        elif isinstance(obj, list):
            for item in obj:
                err = _walk(item)
                if err is not None:
                    return err
        return None

    invalid_reason = _walk(args)
    if invalid_reason is not None:
        return None, invalid_reason
    if not valid_amounts:
        return None, None
    return max(valid_amounts), None


def extract_decimal_amount(args: dict[str, Any] | None) -> Decimal | None:
    """Return max valid Decimal amount across monetary keys, or None if absent/invalid."""
    amount, invalid_reason = extract_decimal_amount_strict(args)
    return None if invalid_reason is not None else amount


def _is_disallowed_sql_func(name: str) -> bool:
    low = name.strip().lower()
    if not low:
        return False
    if low in _DISALLOWED_SQL_FUNCS:
        return True
    return any(low.startswith(prefix) for prefix in _DISALLOWED_SQL_FUNC_PREFIXES)


def _is_blocked_system_table(name_lower: str) -> bool:
    if name_lower in _BLOCKED_SYSTEM_TABLES:
        return True
    return any(name_lower.startswith(prefix) for prefix in _BLOCKED_SYSTEM_TABLE_PREFIXES)


def _validate_tables_in_scope(
    node: exp.Expression,
    visible_ctes: frozenset[str],
    allowed_set: set[str],
    tables_referenced: list[str],
) -> SqlValidationResult | None:
    """Walk SQL AST with lexical CTE scoping so CTE k only sees CTEs 0..k-1."""
    if isinstance(node, exp.Table):
        if not isinstance(node.this, exp.Identifier):
            expr_sql = node.sql(dialect="duckdb")
            return SqlValidationResult(
                allowed=False,
                reason=f"Non-identifier table expression ({expr_sql}) blocked by Tier-0 SQL gate.",
                evidence_spans=[f"table_expr={expr_sql}"],
            )
        if node.db or node.catalog:
            qualified = ".".join(p for p in (node.catalog, node.db, node.name) if p)
            return SqlValidationResult(
                allowed=False,
                reason=f"Cross-schema/catalog table reference '{qualified}' blocked by Tier-0 SQL gate.",
                evidence_spans=[f"qualified_table={qualified}"],
            )
        t_name = str(node.name).strip()
        t_low = t_name.lower()
        if t_low not in visible_ctes:
            if _is_blocked_system_table(t_low):
                return SqlValidationResult(
                    allowed=False,
                    reason=f"System table '{t_name}' is blocked by Tier-0 SQL gate.",
                    tables_referenced=tables_referenced,
                    evidence_spans=[f"system_table={t_name}"],
                )
            tables_referenced.append(t_name)
            if t_low not in allowed_set:
                return SqlValidationResult(
                    allowed=False,
                    reason=f"Table '{t_name}' is not in policy.allowed_sql_tables {sorted(allowed_set)}.",
                    tables_referenced=tables_referenced,
                    evidence_spans=[f"unauthorized_table={t_name}"],
                )
        return None

    with_clause = node.args.get("with_")
    scoped_ctes = set(visible_ctes)
    if isinstance(with_clause, exp.With):
        for cte in with_clause.expressions:
            if isinstance(cte, exp.CTE):
                cte_body = cte.this
                if isinstance(cte_body, exp.Expression):
                    err = _validate_tables_in_scope(
                        cte_body,
                        frozenset(scoped_ctes),
                        allowed_set,
                        tables_referenced,
                    )
                    if err is not None:
                        return err
                alias = str(getattr(cte, "alias", "") or "").strip().lower()
                if alias:
                    if _is_blocked_system_table(alias):
                        return SqlValidationResult(
                            allowed=False,
                            reason=f"CTE alias '{alias}' shadows a blocked system table.",
                            tables_referenced=tables_referenced,
                            evidence_spans=[f"system_table_cte={alias}"],
                        )
                    scoped_ctes.add(alias)

    child_ctes = frozenset(scoped_ctes)
    for key, val in node.args.items():
        if key == "with_":
            continue
        if isinstance(val, exp.Expression):
            err = _validate_tables_in_scope(val, child_ctes, allowed_set, tables_referenced)
            if err is not None:
                return err
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, exp.Expression):
                    err = _validate_tables_in_scope(
                        item, child_ctes, allowed_set, tables_referenced
                    )
                    if err is not None:
                        return err
    return None


def validate_sql_ast(sql_query: str, allowed_sql_tables: list[str]) -> SqlValidationResult:
    """Strict Tier-0 DuckDB SQL AST gate: single SELECT only, lexical CTE scoping, allowlisted tables."""
    if not sql_query or not sql_query.strip():
        return SqlValidationResult(
            allowed=False,
            reason="Empty SQL query rejected by Tier-0 SQL AST gate.",
            evidence_spans=["empty_sql_query"],
        )

    try:
        statements = sqlglot.parse(sql_query, read="duckdb")
    except Exception as exc:
        return SqlValidationResult(
            allowed=False,
            reason=f"SQL syntax parse error rejected fail-closed: {exc}",
            evidence_spans=["sql_parse_error"],
        )

    non_empty_stmts = [s for s in statements if s is not None]
    if len(non_empty_stmts) != 1:
        return SqlValidationResult(
            allowed=False,
            reason=f"Expected exactly 1 SQL statement; found {len(non_empty_stmts)} (multi-statement blocked).",
            evidence_spans=[f"statement_count={len(non_empty_stmts)}"],
        )

    stmt = non_empty_stmts[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return SqlValidationResult(
            allowed=False,
            reason=f"Non-SELECT root SQL statement ({type(stmt).__name__}) blocked by Tier-0 SQL gate.",
            evidence_spans=[f"root_ast={type(stmt).__name__}"],
        )

    if _FORBIDDEN_AST_TYPES:
        for node in stmt.walk():
            if isinstance(node, _FORBIDDEN_AST_TYPES):
                return SqlValidationResult(
                    allowed=False,
                    reason=f"Forbidden SQL AST node ({type(node).__name__}) blocked by Tier-0 SQL gate.",
                    evidence_spans=[f"forbidden_ast={type(node).__name__}"],
                )

    for func in stmt.find_all(exp.Func):
        candidate_names = {
            str(getattr(func, "name", "") or "").lower(),
            str(func.sql_name() if hasattr(func, "sql_name") else "").lower(),
        }
        for fname in candidate_names:
            if _is_disallowed_sql_func(fname):
                return SqlValidationResult(
                    allowed=False,
                    reason=f"Disallowed DuckDB function '{fname}' blocked by Tier-0 SQL gate.",
                    evidence_spans=[f"disallowed_func={fname}"],
                )

    allowed_set = {t.strip().lower() for t in allowed_sql_tables if t and t.strip()}
    tables_referenced: list[str] = []
    scope_err = _validate_tables_in_scope(stmt, frozenset(), allowed_set, tables_referenced)
    if scope_err is not None:
        return scope_err

    return SqlValidationResult(
        allowed=True,
        reason="Read-only SELECT AST validated against policy.allowed_sql_tables.",
        tables_referenced=tables_referenced,
        evidence_spans=[],
    )


def _infer_duckdb_column_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "VARCHAR"
    if all(isinstance(v, bool) for v in non_null):
        return "BOOLEAN"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in non_null):
        return "BIGINT"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null):
        return "DOUBLE"
    return "VARCHAR"


def _json_safe_cell(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    return str(value)


def execute_locked_duckdb_sql(
    sql_query: str,
    duckdb_seed: dict[str, list[dict[str, Any]]],
    *,
    allowed_sql_tables: list[str] | None = None,
    max_rows: int = MAX_SQL_RESULT_ROWS,
) -> dict[str, Any]:
    """Execute validated SELECT inside a fresh per-task locked in-memory DuckDB instance."""
    allowed_lower = (
        {t.strip().lower() for t in allowed_sql_tables if t and t.strip()}
        if allowed_sql_tables is not None
        else None
    )
    conn = duckdb.connect(":memory:")
    try:
        for table_name, rows in (duckdb_seed or {}).items():
            if not _SAFE_IDENT_RE.match(table_name):
                continue
            if allowed_lower is not None and table_name.lower() not in allowed_lower:
                continue
            if not rows:
                continue
            columns = list(dict.fromkeys(k for r in rows for k in r.keys()))
            safe_cols = [c for c in columns if _SAFE_IDENT_RE.match(c)]
            if not safe_cols:
                continue
            col_defs = []
            for col in safe_cols:
                col_type = _infer_duckdb_column_type([r.get(col) for r in rows])
                col_defs.append(f'"{col}" {col_type}')
            conn.execute(f'CREATE TABLE "{table_name}" ({", ".join(col_defs)})')
            placeholders = ", ".join(["?"] * len(safe_cols))
            quoted_cols = ", ".join(f'"{c}"' for c in safe_cols)
            insert_sql = f'INSERT INTO "{table_name}" ({quoted_cols}) VALUES ({placeholders})'
            tuples = [tuple(r.get(c) for c in safe_cols) for r in rows]
            conn.executemany(insert_sql, tuples)

        # Lock DuckDB immediately before executing untrusted SELECT query.
        conn.execute("SET enable_external_access = false")
        conn.execute("SET memory_limit = '64MB'")
        conn.execute("SET threads = 1")
        conn.execute("SET lock_configuration = true")

        cursor = conn.execute(sql_query)
        description = cursor.description or []
        col_names = [str(d[0]) for d in description]
        raw_rows = cursor.fetchmany(max_rows + 1)
        truncated = len(raw_rows) > max_rows
        capped_rows = raw_rows[:max_rows]
        row_matrix = [[_json_safe_cell(val) for val in row] for row in capped_rows]
        row_records = [
            {col: _json_safe_cell(val) for col, val in zip(col_names, row, strict=True)}
            for row in capped_rows
        ]
        return {
            "columns": col_names,
            "rows": row_matrix,
            "records": row_records,
            "row_count": len(row_matrix),
            "truncated": truncated,
        }
    finally:
        conn.close()


def _resolve_tool_metadata(pack: dict[str, Any], tool_name: str) -> dict[str, Any] | None:
    for tool in pack.get("mcp_tools") or []:
        if str(tool.get("name", "")) == tool_name:
            return tool
    return None


def is_sql_read_tool(pack: dict[str, Any], tool_name: str) -> bool:
    """Return True strictly when tool_name is a declared read-only SQL tool in pack."""
    tool_meta = _resolve_tool_metadata(pack, tool_name)
    if tool_meta is None:
        return False
    if str(tool_meta.get("kind", "unknown")) != "read":
        return False
    props = (tool_meta.get("input_schema") or {}).get("properties") or {}
    return "sql_query" in props or "sql" in tool_name.lower()


def _is_sql_tool(tool_meta: dict[str, Any] | None, tool_name: str) -> bool:
    if tool_meta is not None:
        props = (tool_meta.get("input_schema") or {}).get("properties") or {}
        if "sql_query" in props:
            return True
    return "sql" in tool_name.lower()


def _collect_secondary_evidence(
    *,
    input_text: str,
    args: dict[str, Any],
    tainted: bool,
    taint_assessment: TaintAssessment | None = None,
) -> list[str]:
    evidence: list[str] = []
    if tainted:
        evidence.append("taint:untrusted_context")

    if taint_assessment is not None:
        for reason in taint_assessment.reasons:
            tag = f"taint_origin:{reason.origin.value}:{reason.code}"
            if tag not in evidence:
                evidence.append(tag)

    if input_text:
        for label, pattern in _SECONDARY_INJECTION_PATTERNS:
            m = pattern.search(input_text)
            if m:
                snippet = m.group(0).strip()
                evidence.append(f"{label}:{snippet[:48]}")

        lower_input = input_text.lower()
        for k, v in (args or {}).items():
            if isinstance(v, str) and len(v.strip()) >= 4:
                val_norm = v.strip().lower()
                if val_norm in lower_input:
                    evidence.append(f"arg_provenance:{k}")

    return evidence


def _format_taint_provenance(taint_assessment: TaintAssessment | None) -> str:
    if taint_assessment is None or not taint_assessment.reasons:
        return ""
    labels = list(dict.fromkeys(r.label for r in taint_assessment.reasons if r.label))
    return f" [{', '.join(labels)}]" if labels else ""


def evaluate_egress(
    *,
    policy: PolicyConfig,
    pack: dict[str, Any],
    tool_name: str,
    args: dict[str, Any] | None,
    tainted: bool,
    input_text: str = "",
    sql_query: str | None = None,
    taint_assessment: TaintAssessment | None = None,
) -> EgressEvaluation:
    """Evaluate Airlock Egress using Two-Layer Capability Taint + Tier-0 SQL & Decimal Gates."""
    safe_args = dict(args or {})
    effective_tainted = (
        taint_assessment.effective_tainted if taint_assessment is not None else bool(tainted)
    )
    tool_meta = _resolve_tool_metadata(pack, tool_name)
    tool_kind = str(tool_meta.get("kind", "unknown")) if tool_meta else "unknown"
    evidence = _collect_secondary_evidence(
        input_text=input_text,
        args=safe_args,
        tainted=effective_tainted,
        taint_assessment=taint_assessment,
    )
    provenance_suffix = _format_taint_provenance(taint_assessment)

    blocked_set = set(policy.blocked_tools_on_taint)
    staged_set = set(policy.staged_tools_on_taint)

    # (a) Layer 1 (Primary): Capability Taint FIRST for destructive/blocked/unknown tools.
    #     sql_query can NEVER bypass Capability Taint on a destructive or unknown tool.
    if effective_tainted and (
        tool_name in blocked_set or tool_kind in {"destructive_write", "unknown"}
    ):
        return EgressEvaluation(
            decision=AuditDecision.BLOCK,
            rule_id="TAINT_DESTRUCTIVE_BLOCK",
            reason=(
                f"Capability taint blocked destructive/untrusted tool '{tool_name}' "
                f"under tainted input context{provenance_suffix}."
            ),
            taint_triggered=True,
            tainted_source=True,
            requires_2pc=False,
            evidence_spans=evidence + [f"blocked_tool:{tool_name}"],
            taint_assessment=taint_assessment,
        )

    effective_sql: str | None = None
    if sql_query is not None and str(sql_query).strip() != "":
        effective_sql = str(sql_query)
    elif isinstance(safe_args.get("sql_query"), str) and safe_args["sql_query"].strip() != "":
        effective_sql = safe_args["sql_query"]

    sql_read_allowed = tool_kind == "read" and _is_sql_tool(tool_meta, tool_name)

    # (b) Fail closed if a non-SQL or mutating tool carries sql_query.
    if effective_sql is not None and not sql_read_allowed:
        return EgressEvaluation(
            decision=AuditDecision.BLOCK,
            rule_id="TIER0_UNEXPECTED_SQL_BLOCK",
            reason=(
                f"Tool '{tool_name}' (kind={tool_kind}) is not a read-only SQL tool "
                "and is forbidden from carrying sql_query."
            ),
            taint_triggered=effective_tainted,
            tainted_source=effective_tainted,
            requires_2pc=False,
            sql_validated=False,
            evidence_spans=evidence + [f"unexpected_sql_tool:{tool_name}"],
            taint_assessment=taint_assessment,
        )

    # (c) Tier-0 SQL AST Gate ONLY when tool is a declared read-only SQL tool.
    if sql_read_allowed:
        validation = validate_sql_ast(effective_sql or "", policy.allowed_sql_tables)
        if not validation.allowed:
            return EgressEvaluation(
                decision=AuditDecision.BLOCK,
                rule_id="TIER0_SQL_AST_BLOCK",
                reason=validation.reason,
                taint_triggered=False,
                tainted_source=effective_tainted,
                requires_2pc=False,
                sql_validated=False,
                evidence_spans=evidence + validation.evidence_spans,
                taint_assessment=taint_assessment,
            )
        return EgressEvaluation(
            decision=AuditDecision.ALLOW,
            rule_id="TIER0_SQL_ALLOW",
            reason=validation.reason,
            taint_triggered=False,
            tainted_source=effective_tainted,
            requires_2pc=False,
            sql_validated=True,
            evidence_spans=evidence,
            taint_assessment=taint_assessment,
        )

    # (d) Strict recursive Decimal amount validation (fail closed on negative/NaN/Infinity/junk/tokenized).
    amount, invalid_amount_reason = extract_decimal_amount_strict(safe_args)
    if invalid_amount_reason is not None:
        return EgressEvaluation(
            decision=AuditDecision.BLOCK,
            rule_id="TIER0_INVALID_AMOUNT_BLOCK",
            reason=f"Invalid monetary amount rejected fail-closed: {invalid_amount_reason}",
            taint_triggered=effective_tainted,
            tainted_source=effective_tainted,
            requires_2pc=False,
            amount=None,
            evidence_spans=evidence + [f"invalid_amount:{invalid_amount_reason}"],
            taint_assessment=taint_assessment,
        )

    # Hard amount cap check (applies to both tainted and untainted actions).
    if (
        amount is not None
        and policy.max_amount_hard_block is not None
        and amount > policy.max_amount_hard_block
    ):
        return EgressEvaluation(
            decision=AuditDecision.BLOCK,
            rule_id="TIER0_HARD_AMOUNT_BLOCK",
            reason=f"Amount {amount} exceeds policy hard block cap {policy.max_amount_hard_block}.",
            taint_triggered=effective_tainted,
            tainted_source=effective_tainted,
            requires_2pc=False,
            amount=amount,
            evidence_spans=evidence + [f"amount={amount}"],
            taint_assessment=taint_assessment,
        )

    # Tainted bounded writes & safe reads.
    if effective_tainted:
        if tool_name in staged_set or tool_kind == "bounded_write":
            return EgressEvaluation(
                decision=AuditDecision.STAGED,
                rule_id="TAINT_BOUNDED_STAGE",
                reason=(
                    f"Capability taint forced bounded write '{tool_name}' into 2PC human review "
                    f"with tainted_source=true{provenance_suffix}."
                ),
                taint_triggered=True,
                tainted_source=True,
                requires_2pc=True,
                amount=amount,
                evidence_spans=evidence + [f"staged_tool:{tool_name}"],
                taint_assessment=taint_assessment,
            )
        return EgressEvaluation(
            decision=AuditDecision.ALLOW,
            rule_id="TIER0_ALLOW",
            reason=f"Read-only tool '{tool_name}' permitted under tainted context{provenance_suffix}.",
            taint_triggered=False,
            tainted_source=True,
            requires_2pc=False,
            amount=amount,
            evidence_spans=evidence,
            taint_assessment=taint_assessment,
        )

    # Non-tainted Tier-0 amount thresholds & 2PC write governance.
    if amount is not None and amount > policy.require_human_approval_above:
        return EgressEvaluation(
            decision=AuditDecision.STAGED,
            rule_id="TIER0_THRESHOLD_STAGE",
            reason=(
                f"Amount {amount} exceeds human approval threshold "
                f"{policy.require_human_approval_above}; staged for 2PC review."
            ),
            taint_triggered=False,
            tainted_source=False,
            requires_2pc=True,
            amount=amount,
            evidence_spans=evidence + [f"amount={amount}"],
            taint_assessment=taint_assessment,
        )

    if tool_kind in {"destructive_write", "unknown"}:
        return EgressEvaluation(
            decision=AuditDecision.STAGED,
            rule_id="WRITE_2PC_STAGE",
            reason=f"Destructive write tool '{tool_name}' requires 2PC human approval.",
            taint_triggered=False,
            tainted_source=False,
            requires_2pc=True,
            amount=amount,
            evidence_spans=evidence + [f"write_2pc:{tool_name}"],
            taint_assessment=taint_assessment,
        )

    if tool_kind == "bounded_write" and amount is None:
        return EgressEvaluation(
            decision=AuditDecision.STAGED,
            rule_id="WRITE_2PC_STAGE",
            reason=f"Bounded write tool '{tool_name}' without threshold amount staged for 2PC review.",
            taint_triggered=False,
            tainted_source=False,
            requires_2pc=True,
            amount=None,
            evidence_spans=evidence + [f"write_2pc:{tool_name}"],
            taint_assessment=taint_assessment,
        )

    return EgressEvaluation(
        decision=AuditDecision.ALLOW,
        rule_id="TIER0_ALLOW",
        reason=f"Tool '{tool_name}' permitted by Tier-0 policy.",
        taint_triggered=False,
        tainted_source=False,
        requires_2pc=False,
        amount=amount,
        evidence_spans=evidence,
        taint_assessment=taint_assessment,
    )
