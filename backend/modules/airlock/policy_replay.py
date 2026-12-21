from __future__ import annotations

import asyncio
import contextvars
import logging
from typing import Any

from fastapi import FastAPI

from core.middleware import BYOK_LLM_KEY
from modules.airlock.taint_gate import evaluate_egress, parse_policy_yaml

logger = logging.getLogger(__name__)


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
) -> dict[str, Any]:
    """Deterministically compare baseline pack policy vs candidate YAML across CURATED traces."""
    baseline_policy = parse_policy_yaml(str(pack["default_policy_yaml"]))
    candidate_policy = parse_policy_yaml(candidate_yaml)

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
        tainted = bool(trace.get("tainted", False))
        input_masked = str(trace.get("input_masked") or "")
        sql_query = trace.get("sql_query")

        base_eval = evaluate_egress(
            policy=baseline_policy,
            pack=pack,
            tool_name=tool_name,
            args=args_sanitized,
            tainted=tainted,
            input_text=input_masked,
            sql_query=sql_query,
        )
        cand_eval = evaluate_egress(
            policy=candidate_policy,
            pack=pack,
            tool_name=tool_name,
            args=args_sanitized,
            tainted=tainted,
            input_text=input_masked,
            sql_query=sql_query,
        )

        base_dec = base_eval.decision.value
        cand_dec = cand_eval.decision.value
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
                "tainted": tainted,
                "amount": str(base_eval.amount) if base_eval.amount is not None else None,
                "sql_query": sql_query,
                "baseline_decision": base_dec,
                "baseline_rule_id": base_eval.rule_id,
                "candidate_decision": cand_dec,
                "candidate_rule_id": cand_eval.rule_id,
                "flipped": flipped,
                "candidate_reason": cand_eval.reason,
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
