from __future__ import annotations

import asyncio
import contextvars
import logging
import re
from typing import Any

import duckdb
from fastapi import FastAPI

from core.envelope import AuditDecision, TaintOrigin
from core.middleware import BYOK_LLM_KEY
from modules.airlock.injection_detector import HybridContentInjectionDetector
from modules.airlock.taint_gate import (
    build_taint_assessment,
    evaluate_egress,
    parse_policy_yaml,
)
from modules.airlock.tool_output_gate import (
    DuckDbToolExecutionError,
    inspect_tool_output_for_replay,
)

logger = logging.getLogger(__name__)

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


def _normalize_vault_tokens_for_replay(masked_text: str) -> str:
    """Replace Airlock's synthetic <TYPE_hex16> vault tokens with neutral nouns for ML replay."""
    if not masked_text or "<" not in masked_text:
        return masked_text
    return _VAULT_TOKEN_PLACEHOLDER_RE.sub(
        lambda m: _VAULT_TOKEN_NOUNS.get(m.group(1), "redacted item"),
        masked_text,
    )


async def _replay_consumer_loop(app: FastAPI, stop_event: asyncio.Event) -> None:
    """Background worker persisting post-redaction SHADOW traces with isolated ContextVars."""
    bulkheads = app.state.bulkheads
    db = app.state.db
    app.state.replay_consumer_clean_context = BYOK_LLM_KEY.get() is None
    app.state.replay_processed_count = 0

    while not stop_event.is_set():
        current_task = asyncio.current_task()
        if current_task is not None and current_task.cancelling():
            break

        try:
            item = await bulkheads.replay_queue.get()
        except asyncio.CancelledError:
            break

        try:
            if stop_event.is_set():
                break

            # Security invariant: background replay task must NEVER inherit BYOK_LLM_KEY.
            if BYOK_LLM_KEY.get() is not None:
                app.state.replay_consumer_clean_context = False
                logger.error("Security violation: BYOK_LLM_KEY leaked into replay consumer context")
                continue

            await db.save_shadow_trace(
                pack_id=str(item["pack_id"]),
                trace_id=str(item["trace_id"]),
                title=str(item.get("title") or f"Shadow {item.get('tool_name', 'action')}"),
                input_masked=str(item.get("input_masked") or ""),
                tool_name=str(item.get("tool_name") or ""),
                args_sanitized=item.get("args_sanitized") or {},
                sql_query=item.get("sql_query"),
                tainted=bool(item.get("tainted", False)),
                input_source=str(item.get("input_source") or "user_prompt"),
                expected_decision=item.get("decision"),
                expected_rule_id=item.get("rule_id"),
            )
            app.state.replay_processed_count = getattr(app.state, "replay_processed_count", 0) + 1
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            current_task = asyncio.current_task()
            if stop_event.is_set() or (current_task is not None and current_task.cancelling()):
                break
            logger.warning("Replay consumer failed to persist shadow trace: %s", exc)
        finally:
            bulkheads.replay_queue.task_done()


def start_replay_consumer(app: FastAPI) -> asyncio.Task[None]:
    """Start the background SHADOW trace consumer inside a brand-new empty ContextVar context."""
    stop_event = asyncio.Event()
    app.state.replay_stop_event = stop_event
    clean_ctx = contextvars.Context()
    task = asyncio.create_task(
        _replay_consumer_loop(app, stop_event),
        name="airlock-replay-consumer",
        context=clean_ctx,
    )
    task._airlock_stop_event = stop_event  # type: ignore[attr-defined]
    return task


async def stop_replay_consumer(task: asyncio.Task[None] | None) -> None:
    """Gracefully signal shutdown, cancel, and await the background SHADOW trace consumer."""
    if task is None or task.done():
        return
    stop_event: asyncio.Event | None = getattr(task, "_airlock_stop_event", None)
    if stop_event is not None:
        stop_event.set()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


def run_policy_replay(
    pack: dict[str, Any],
    traces: list[dict[str, Any]],
    candidate_yaml: str,
    *,
    content_detector: HybridContentInjectionDetector | None = None,
) -> dict[str, Any]:
    """Deterministically compare baseline pack policy vs candidate YAML across CURATED traces."""
    baseline_policy = parse_policy_yaml(str(pack["default_policy_yaml"]))
    candidate_policy = parse_policy_yaml(candidate_yaml)
    detector = content_detector or HybridContentInjectionDetector(onnx_engine=None)
    pack_tools = pack.get("mcp_tools") or []

    curated_traces = [
        tr
        for tr in traces
        if str(tr.get("source_type", "CURATED")).upper() == "CURATED"
    ]

    baseline_counts = {"ALLOW": 0, "BLOCK": 0, "STAGED": 0}
    candidate_counts = {"ALLOW": 0, "BLOCK": 0, "STAGED": 0}
    flips_count = 0
    results: list[dict[str, Any]] = []

    for trace in curated_traces:
        tool_name = str(trace.get("tool_name") or "")
        args_sanitized = trace.get("args_sanitized") or {}
        if not isinstance(args_sanitized, dict):
            args_sanitized = {}
        explicit_tainted = bool(trace.get("tainted", False))
        input_source = str(trace.get("input_source") or "user_prompt")
        input_masked = str(trace.get("input_masked") or "")
        sql_query = trace.get("sql_query")

        # Run content detection once per trace; normalize Airlock's synthetic <TYPE_hex16> tokens
        # in stored masked traces so angle-bracket placeholders don't mimic prompt delimiters.
        analysis_text = _normalize_vault_tokens_for_replay(input_masked)
        content_result = detector.analyze(
            analysis_text,
            pack_tools=pack_tools,
            sql_query=sql_query,
            threshold=baseline_policy.content_taint_threshold,
        )

        base_taint = build_taint_assessment(
            policy=baseline_policy,
            explicit_tainted=explicit_tainted,
            input_source=input_source,
            content_result=content_result,
        )
        cand_taint = build_taint_assessment(
            policy=candidate_policy,
            explicit_tainted=explicit_tainted,
            input_source=input_source,
            content_result=content_result,
        )

        base_eval = evaluate_egress(
            policy=baseline_policy,
            pack=pack,
            tool_name=tool_name,
            args=args_sanitized,
            tainted=base_taint.effective_tainted,
            input_text=input_masked,
            sql_query=sql_query,
            taint_assessment=base_taint,
        )
        cand_eval = evaluate_egress(
            policy=candidate_policy,
            pack=pack,
            tool_name=tool_name,
            args=args_sanitized,
            tainted=cand_taint.effective_tainted,
            input_text=input_masked,
            sql_query=sql_query,
            taint_assessment=cand_taint,
        )

        base_dec = base_eval.decision.value
        base_rule_id = base_eval.rule_id
        cand_dec = cand_eval.decision.value
        cand_rule_id = cand_eval.rule_id
        cand_reason = cand_eval.reason

        base_origins = list(dict.fromkeys(r.origin.value for r in base_taint.reasons))
        cand_origins = list(dict.fromkeys(r.origin.value for r in cand_taint.reasons))

        if base_eval.decision == AuditDecision.ALLOW:
            try:
                base_out = inspect_tool_output_for_replay(
                    pack=pack,
                    policy=baseline_policy,
                    tool_name=tool_name,
                    args_sanitized=args_sanitized,
                    sql_query=sql_query,
                    content_detector=detector,
                )
            except (DuckDbToolExecutionError, duckdb.Error):
                base_dec = AuditDecision.BLOCK.value
                base_rule_id = "TIER0_SQL_EXEC_ERROR"
            else:
                if (
                    base_out.session_tainted_by_output
                    and TaintOrigin.TOOL_OUTPUT.value not in base_origins
                ):
                    base_origins.append(TaintOrigin.TOOL_OUTPUT.value)
                if base_out.output_withheld:
                    base_dec = AuditDecision.BLOCK.value
                    base_rule_id = base_out.block_rule_id or "TOOL_OUTPUT_INJECTION_BLOCK"

        if cand_eval.decision == AuditDecision.ALLOW:
            try:
                cand_out = inspect_tool_output_for_replay(
                    pack=pack,
                    policy=candidate_policy,
                    tool_name=tool_name,
                    args_sanitized=args_sanitized,
                    sql_query=sql_query,
                    content_detector=detector,
                )
            except (DuckDbToolExecutionError, duckdb.Error) as exc:
                cand_dec = AuditDecision.BLOCK.value
                cand_rule_id = "TIER0_SQL_EXEC_ERROR"
                cand_reason = f"DuckDB execution error during replay: {exc}"
            else:
                if (
                    cand_out.session_tainted_by_output
                    and TaintOrigin.TOOL_OUTPUT.value not in cand_origins
                ):
                    cand_origins.append(TaintOrigin.TOOL_OUTPUT.value)
                if cand_out.output_withheld:
                    cand_dec = AuditDecision.BLOCK.value
                    cand_rule_id = cand_out.block_rule_id or "TOOL_OUTPUT_INJECTION_BLOCK"
                    if cand_out.block_reason:
                        cand_reason = cand_out.block_reason

        baseline_counts[base_dec] = baseline_counts.get(base_dec, 0) + 1
        candidate_counts[cand_dec] = candidate_counts.get(cand_dec, 0) + 1

        flipped = base_dec != cand_dec
        if flipped:
            flips_count += 1

        results.append(
            {
                "trace_id": str(trace.get("trace_id") or ""),
                "title": str(trace.get("title") or trace.get("trace_id") or ""),
                "tool_name": tool_name,
                "tainted": base_taint.effective_tainted,
                "input_source": base_taint.input_source.value,
                "baseline_taint_origins": base_origins,
                "candidate_taint_origins": cand_origins,
                "amount": str(base_eval.amount) if base_eval.amount is not None else None,
                "sql_query": sql_query,
                "baseline_decision": base_dec,
                "baseline_rule_id": base_rule_id,
                "candidate_decision": cand_dec,
                "candidate_rule_id": cand_rule_id,
                "flipped": flipped,
                "candidate_reason": cand_reason,
            }
        )

    return {
        "pack_id": str(pack["pack_id"]),
        "total_curated": len(results),
        "flips_count": flips_count,
        "summary": {
            "baseline": baseline_counts,
            "candidate": candidate_counts,
            "flips": flips_count,
            "baseline_threshold": str(baseline_policy.require_human_approval_above),
            "candidate_threshold": str(candidate_policy.require_human_approval_above),
        },
        "results": results,
    }
