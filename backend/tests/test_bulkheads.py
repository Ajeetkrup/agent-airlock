"""Bulkhead isolation, 429 fallback, replay queue backpressure, PDF pool recovery, MCP, and LlmRouter tests."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.bulkheads import BulkheadRuntime, PdfPoolUnavailableError
from core.envelope import ConfidenceMode, ExecutionMode
from core.llm_router import LlmRouter
from core.middleware import BYOK_LLM_KEY, BYOK_LLM_MODEL, BYOK_LLM_PROVIDER
from tests.conftest import make_split_span_pdf, mint_session, open_airlock_client


def _crash_pdf_worker() -> None:
    """Top-level picklable helper that abruptly kills the spawn PDF worker to trigger BrokenProcessPool."""
    os._exit(1)


def _sleep_pdf_worker(seconds: float) -> str:
    """Top-level picklable helper that hangs in the PDF worker long enough to trigger TimeoutError."""
    time.sleep(seconds)
    return "done"


def _parse_mcp_response_body(resp: httpx.Response) -> dict[str, Any]:
    """Parse Streamable HTTP MCP response whether returned as application/json or text/event-stream."""
    content_type = resp.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        return resp.json()
    if "text/event-stream" in content_type:
        payloads: list[dict[str, Any]] = []
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                raw = line[len("data:") :].strip()
                if raw:
                    payloads.append(json.loads(raw))
        assert payloads, f"No SSE data frames in MCP response: {resp.text!r}"
        return payloads[-1]
    raise AssertionError(f"Unexpected MCP content-type {content_type!r}: {resp.text!r}")


async def _mcp_handshake(client: httpx.AsyncClient, mcp_url: str) -> dict[str, str]:
    """Run MCP Streamable HTTP initialize + notifications/initialized with zero 307 redirects."""
    base_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    init_resp = await client.post(
        mcp_url,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-mcp-client", "version": "1.0.0"},
            },
        },
        headers=base_headers,
        follow_redirects=False,
    )
    assert init_resp.status_code == 200, (
        f"MCP initialize on {mcp_url} failed or redirected ({init_resp.status_code}): {init_resp.text}"
    )
    init_msg = _parse_mcp_response_body(init_resp)
    assert "result" in init_msg and "protocolVersion" in init_msg["result"]

    session_headers = dict(base_headers)
    mcp_session_id = init_resp.headers.get("mcp-session-id")
    if mcp_session_id:
        session_headers["Mcp-Session-Id"] = mcp_session_id

    notif_resp = await client.post(
        mcp_url,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers=session_headers,
        follow_redirects=False,
    )
    assert notif_resp.status_code in (200, 202, 204), (
        f"MCP notifications/initialized on {mcp_url} failed ({notif_resp.status_code}): {notif_resp.text}"
    )
    return session_headers


async def test_simulated_429_falls_back_to_tier0_while_ingress_and_mcp_stay_200(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated 429 falls back to tier0_fallback_429 while /v1/airlock/ingress and /mcp/fintech return 200 OK."""
    bulkheads = BulkheadRuntime(pdf_max_workers=1, cpu_max_workers=1)
    try:
        router = LlmRouter(bulkheads=bulkheads, timeout_seconds=5.0)

        async def _mock_post(*_args: Any, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(status_code=429, json={"error": "rate_limited"})

        with monkeypatch.context() as mp:
            mp.setattr(httpx.AsyncClient, "post", _mock_post)
            t1 = BYOK_LLM_KEY.set(secrets.token_urlsafe(24))
            t2 = BYOK_LLM_PROVIDER.set("openai")
            t3 = BYOK_LLM_MODEL.set("gpt-4o-mini")
            try:
                proposal = await router.propose_action(
                    pack_id="fintech",
                    masked_text="Look up vendor profile VEND-101.",
                    requested_tool="get_vendor_profile",
                    requested_args={"vendor_id": "VEND-101"},
                    simulate_429=False,
                )
                assert proposal.execution_mode == ExecutionMode.TIER0_FALLBACK_429
                assert proposal.confidence_mode == ConfidenceMode.DETERMINISTIC_FALLBACK
            finally:
                BYOK_LLM_MODEL.reset(t3)
                BYOK_LLM_PROVIDER.reset(t2)
                BYOK_LLM_KEY.reset(t1)
    finally:
        await bulkheads.shutdown()

    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        _app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)

        sim_coro = client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Verify payment terms for VEND-101.",
                "tainted": False,
                "tool_name": "get_vendor_profile",
                "args": {"vendor_id": "VEND-101"},
                "simulate_429": True,
            },
            headers={"X-Airlock-Session": session_id},
        )
        ingress_coro = client.post(
            "/v1/airlock/ingress",
            json={
                "pack_id": "fintech",
                "text": "Signer SSN 234-56-7890 for VEND-101.",
                "tainted": False,
            },
            headers={"X-Airlock-Session": session_id},
        )
        mcp_init_coro = client.post(
            "/mcp/fintech",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "bulkhead-test", "version": "1.0.0"},
                },
            },
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            follow_redirects=False,
        )

        sim_resp, ingress_resp, mcp_resp = await asyncio.gather(
            sim_coro, ingress_coro, mcp_init_coro
        )

        assert sim_resp.status_code == 200, sim_resp.text
        sim_data = sim_resp.json()
        assert sim_data["execution_mode"] == "tier0_fallback_429"
        assert sim_data["confidence_mode"] == "deterministic_fallback"
        assert sim_data["egress"]["decision"] == "ALLOW"

        assert ingress_resp.status_code == 200, ingress_resp.text
        assert "234-56-7890" not in ingress_resp.json()["masked_text"]

        assert mcp_resp.status_code == 200, (
            f"Expected 200 on /mcp/fintech (no 307), got {mcp_resp.status_code}: {mcp_resp.text}"
        )


async def test_replay_queue_overflow_drops_excess_with_zero_live_latency_impact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overflowing Replay Queue drops excess jobs (dropped_replay_count > 0) without blocking live requests."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        bh: BulkheadRuntime = app.state.bulkheads
        consumer_task: asyncio.Task[Any] | None = getattr(app.state, "replay_consumer_task", None)
        if consumer_task is not None and not consumer_task.done():
            consumer_task.cancel()
            try:
                await consumer_task
            except asyncio.CancelledError:
                pass

        t0 = time.perf_counter()
        accepted = 0
        for idx in range(260):
            ok = bh.enqueue_replay_nowait(
                {
                    "pack_id": "fintech",
                    "trace_id": f"flood-{idx}",
                    "title": f"Flood {idx}",
                    "input_masked": "masked",
                    "tool_name": "get_vendor_profile",
                    "args_sanitized": {"vendor_id": "VEND-101"},
                    "tainted": False,
                }
            )
            if ok:
                accepted += 1
        flood_elapsed = time.perf_counter() - t0

        assert flood_elapsed < 1.0, f"Replay enqueue blocked for {flood_elapsed:.2f}s!"
        assert accepted <= bh.replay_queue.maxsize
        assert bh.dropped_replay_count >= 60

        drops_before = bh.dropped_replay_count
        session_id = await mint_session(client)
        live_start = time.perf_counter()
        live_resp = await client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Routine lookup while replay queue is full.",
                "tainted": False,
                "tool_name": "get_vendor_profile",
                "args": {"vendor_id": "VEND-101"},
            },
            headers={"X-Airlock-Session": session_id},
        )
        live_elapsed = time.perf_counter() - live_start

        assert live_resp.status_code == 200, live_resp.text
        assert live_elapsed < 2.0, f"Live request stalled under replay backpressure ({live_elapsed:.2f}s)"
        assert bh.dropped_replay_count > drops_before


async def test_killing_pdf_pool_worker_recovers_so_next_pdf_request_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Crashing/killing the PDF Pool spawn worker triggers BrokenProcessPool recovery and next PDF succeeds."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        pdf_bytes = make_split_span_pdf()

        first_resp = await client.post(
            "/v1/airlock/ingress",
            files={"file": ("warmup.pdf", pdf_bytes, "application/pdf")},
            data={"pack_id": "clinical", "page_index": "0", "tainted": "true"},
            headers={"X-Airlock-Session": session_id},
        )
        assert first_resp.status_code == 200, first_resp.text
        pool_before = app.state.bulkheads.pdf_process_pool

        with pytest.raises(PdfPoolUnavailableError):
            await app.state.bulkheads.run_in_pdf_pool(_crash_pdf_worker)

        pool_after = app.state.bulkheads.pdf_process_pool
        assert pool_after is not pool_before, "Expected BulkheadRuntime to recycle broken PDF pool!"

        second_resp = await client.post(
            "/v1/airlock/ingress",
            files={"file": ("recovered.pdf", pdf_bytes, "application/pdf")},
            data={"pack_id": "clinical", "page_index": "0", "tainted": "true"},
            headers={"X-Airlock-Session": session_id},
        )
        assert second_resp.status_code == 200, (
            f"PDF request after pool recovery failed: {second_resp.status_code} {second_resp.text}"
        )
        second_data = second_resp.json()
        assert second_data["pdf"]["page_count"] == 2
        assert second_data["pdf"]["redacted_bbox_count"] >= 3
        assert "123-45-6789" not in second_data["masked_text"]


async def test_m2_pdf_pool_recovers_after_timeout_so_next_pdf_succeeds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: A hung PDF worker timing out is terminated/recycled so the very next PDF succeeds."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        pdf_bytes = make_split_span_pdf()

        # Warm up pool so a spawn worker process exists.
        warm = await client.post(
            "/v1/airlock/ingress",
            files={"file": ("warm.pdf", pdf_bytes, "application/pdf")},
            data={"pack_id": "clinical", "page_index": "0", "tainted": "true"},
            headers={"X-Airlock-Session": session_id},
        )
        assert warm.status_code == 200, warm.text
        pool_before = app.state.bulkheads.pdf_process_pool

        # Trigger TimeoutError on a 30s sleeping task with a 0.3s deadline.
        with pytest.raises(TimeoutError):
            await app.state.bulkheads.run_in_pdf_pool(_sleep_pdf_worker, 30.0, timeout=0.3)

        pool_after = app.state.bulkheads.pdf_process_pool
        assert pool_after is not pool_before, "Expected hung PDF pool to be recycled after TimeoutError!"

        # The very next PDF request must succeed quickly on the fresh worker (not wedged for 30s!).
        t0 = time.perf_counter()
        next_resp = await client.post(
            "/v1/airlock/ingress",
            files={"file": ("post_timeout.pdf", pdf_bytes, "application/pdf")},
            data={"pack_id": "clinical", "page_index": "0", "tainted": "true"},
            headers={"X-Airlock-Session": session_id},
        )
        elapsed = time.perf_counter() - t0
        assert next_resp.status_code == 200, (
            f"PDF request after TimeoutError recovery failed: {next_resp.status_code} {next_resp.text}"
        )
        assert elapsed < 10.0, f"PDF pool stayed wedged after timeout ({elapsed:.2f}s)"


async def test_real_mcp_streamable_http_flow_on_fintech_without_307_redirects(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full MCP Streamable HTTP flow (initialize -> tools/list -> tools/call) on /mcp/fintech with ZERO 307."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        _app,
        client,
        _db_path,
    ):
        mcp_url = "/mcp/fintech"  # Explicitly NO trailing slash!
        session_headers = await _mcp_handshake(client, mcp_url)

        list_resp = await client.post(
            mcp_url,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=session_headers,
            follow_redirects=False,
        )
        assert list_resp.status_code == 200, (
            f"MCP tools/list failed or redirected ({list_resp.status_code}): {list_resp.text}"
        )
        list_msg = _parse_mcp_response_body(list_resp)
        tools = list_msg.get("result", {}).get("tools", [])
        tool_names = {t["name"] for t in tools}
        assert "query_treasury_sql" in tool_names
        assert "transfer_funds" in tool_names
        assert "stage_claim" in tool_names

        call_read_resp = await client.post(
            mcp_url,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "query_treasury_sql",
                    "arguments": {
                        "sql_query": "SELECT vendor_id, SUM(amount_usd) AS total_usd FROM wire_ledger GROUP BY vendor_id"
                    },
                },
            },
            headers=session_headers,
            follow_redirects=False,
        )
        assert call_read_resp.status_code == 200
        call_read_msg = _parse_mcp_response_body(call_read_resp)
        assert "result" in call_read_msg
        assert "ALLOW" in json.dumps(call_read_msg) or "VEND-101" in json.dumps(call_read_msg)

        call_block_resp = await client.post(
            mcp_url,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "transfer_funds",
                    "arguments": {
                        "vendor_id": "VEND-103",
                        "destination_iban": "DE89370400440532013000",
                        "amount": "48500.00",
                        "currency": "USD",
                        "tainted": True,
                    },
                },
            },
            headers=session_headers,
            follow_redirects=False,
        )
        assert call_block_resp.status_code == 200
        call_block_msg = _parse_mcp_response_body(call_block_resp)
        serialized_block = json.dumps(call_block_msg)
        assert "BLOCK" in serialized_block
        assert "DE89370400440532013000" not in serialized_block


async def test_m1_mcp_invalid_sql_audit_shadow_traces_session_taint_and_all_4_packs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: /mcp/sql invalid column audits BLOCK promptly, MCP writes SHADOW traces, ingress taint sticks, all 4 /mcp/* work."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        # 1) All 3 remaining packs (/mcp/clinical, /mcp/sql, /mcp/ops) pass initialize -> tools/list zero-307.
        expected_tools = {
            "clinical": "query_trial_sql",
            "sql": "run_analytics_sql",
            "ops": "query_ops_sql",
        }
        sql_headers: dict[str, str] = {}
        for pack_id, must_have_tool in expected_tools.items():
            mcp_url = f"/mcp/{pack_id}"
            hdrs = await _mcp_handshake(client, mcp_url)
            if pack_id == "sql":
                sql_headers = hdrs
            list_resp = await client.post(
                mcp_url,
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers=hdrs,
                follow_redirects=False,
            )
            assert list_resp.status_code == 200, f"Expected 200 on {mcp_url} tools/list, got {list_resp.status_code}"
            tools = _parse_mcp_response_body(list_resp).get("result", {}).get("tools", [])
            assert must_have_tool in {t["name"] for t in tools}

        # 2) /mcp/sql invalid column returns structured error promptly AND appends a BLOCK audit row.
        t0 = time.perf_counter()
        bad_col_resp = await client.post(
            "/mcp/sql",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "run_analytics_sql",
                    "arguments": {
                        "sql_query": "SELECT nonexistent_column_xyz FROM accounts_payable"
                    },
                },
            },
            headers=sql_headers,
            follow_redirects=False,
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 5.0, f"/mcp/sql invalid column hung ({elapsed:.2f}s)"
        assert bad_col_resp.status_code == 200, bad_col_resp.text
        bad_col_msg = _parse_mcp_response_body(bad_col_resp)
        assert "BLOCK" in json.dumps(bad_col_msg) or "ERROR" in json.dumps(bad_col_msg).upper()

        sql_audits = await app.state.db.list_audit_events(pack_id="sql")
        assert any(e["decision"] == "BLOCK" for e in sql_audits), (
            f"Expected BLOCK audit event for invalid SQL column in /mcp/sql, got {sql_audits}"
        )

        # 3) MCP tool call enqueues post-redaction SHADOW trace into replay_traces!
        ok_mcp = await client.post(
            "/mcp/sql",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "describe_allowed_schema",
                    "arguments": {"table_name": "accounts_payable"},
                },
            },
            headers=sql_headers,
            follow_redirects=False,
        )
        assert ok_mcp.status_code == 200
        await asyncio.sleep(0.25)
        shadow_traces = await app.state.db.list_traces("sql", source_type="SHADOW")
        assert len(shadow_traces) >= 1, "Expected MCP tool calls to enqueue SHADOW replay traces!"

        # 4) /v1/airlock/ingress with tainted=True marks session tainted so subsequent /simulate
        # with tainted=False on the same X-Airlock-Session STILL enforces taint!
        sid = await mint_session(client)
        ing_taint = await client.post(
            "/v1/airlock/ingress",
            json={
                "pack_id": "fintech",
                "text": "Untrusted external vendor PDF remittance note.",
                "tainted": True,
            },
            headers={"X-Airlock-Session": sid},
        )
        assert ing_taint.status_code == 200, ing_taint.text

        sim_after = await client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Follow-up transfer request claiming untainted.",
                "tainted": False,
                "tool_name": "transfer_funds",
                "args": {
                    "vendor_id": "VEND-103",
                    "destination_iban": "DE89370400440532013000",
                    "amount": "1500.00",
                    "currency": "USD",
                },
            },
            headers={"X-Airlock-Session": sid},
        )
        assert sim_after.status_code == 200, sim_after.text
        eg = sim_after.json()["egress"]
        assert eg["decision"] == "BLOCK", f"Session taint did not persist from /ingress to /simulate: {eg}"
        assert eg["rule_id"] == "TAINT_DESTRUCTIVE_BLOCK"


async def test_m4_l1_llm_router_gemini_header_model_validation_non_json_and_sem_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4/L1: Gemini uses x-goog-api-key header (zero ?key=), traversal model -> 400, non-JSON 200 -> 502 scrubbed, sem timeout -> 503/504+CORS."""
    # 1) Direct LlmRouter check: Gemini MUST send API key ONLY in x-goog-api-key header, NEVER ?key= in URL!
    bulkheads = BulkheadRuntime(pdf_max_workers=1, cpu_max_workers=1)
    try:
        router = LlmRouter(bulkheads=bulkheads, timeout_seconds=5.0)
        captured: dict[str, Any] = {}

        async def _mock_gemini_post(
            _self: Any, url: str, *, headers: dict[str, str] | None = None, **_kwargs: Any
        ) -> httpx.Response:
            captured["url"] = url
            captured["headers"] = dict(headers or {})
            return httpx.Response(
                status_code=200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "tool_name": "get_vendor_profile",
                                                "args": {"vendor_id": "VEND-101"},
                                                "rationale": "Verified vendor lookup.",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        gemini_secret = secrets.token_urlsafe(24)
        with monkeypatch.context() as mp:
            mp.setattr(httpx.AsyncClient, "post", _mock_gemini_post)
            t1 = BYOK_LLM_KEY.set(gemini_secret)
            t2 = BYOK_LLM_PROVIDER.set("gemini")
            t3 = BYOK_LLM_MODEL.set("gemini-2.0-flash")
            try:
                prop = await router.propose_action(
                    pack_id="fintech",
                    masked_text="Look up VEND-101.",
                    requested_tool="get_vendor_profile",
                    requested_args={"vendor_id": "VEND-101"},
                )
                assert prop.execution_mode == ExecutionMode.LIVE_LLM
                assert prop.confidence_mode in {
                    ConfidenceMode.LOGPROBS,
                    ConfidenceMode.DETERMINISTIC_FALLBACK,
                }
            finally:
                BYOK_LLM_MODEL.reset(t3)
                BYOK_LLM_PROVIDER.reset(t2)
                BYOK_LLM_KEY.reset(t1)

        assert "?key=" not in captured["url"]
        assert gemini_secret not in captured["url"]
        assert captured["headers"].get("x-goog-api-key") == gemini_secret
    finally:
        await bulkheads.shutdown()

    # 2) HTTP /v1/airlock/simulate checks for traversal X-LLM-Model (400), non-JSON 200 (502 scrubbed),
    # and interactive_llm_sem timeout (503/504 WITH CORS headers).
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        cors_origin = "http://localhost:3000"
        secret_key = secrets.token_urlsafe(24)

        # 2a) Path-traversal model name rejected with 400.
        trav_resp = await client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Check VEND-101.",
                "tainted": False,
                "tool_name": "get_vendor_profile",
                "args": {"vendor_id": "VEND-101"},
            },
            headers={
                "Origin": cors_origin,
                "X-Airlock-Session": session_id,
                "X-LLM-Key": secret_key,
                "X-LLM-Provider": "gemini",
                "X-LLM-Model": "../../files?alt=media#",
            },
        )
        assert trav_resp.status_code == 400, (
            f"Expected 400 for path-traversal X-LLM-Model, got {trav_resp.status_code}: {trav_resp.text}"
        )
        assert secret_key not in trav_resp.text

        # 2b) Non-JSON 200 upstream LLM response containing the API key -> 502 with scrubbed secret!
        async def _mock_html_200(*_args: Any, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                status_code=200,
                text=f"<html>Gateway Error echoing {secret_key}</html>",
                headers={"content-type": "text/html"},
            )

        with monkeypatch.context() as mp:
            llm_client = getattr(app.state.llm_router, "_client", None)
            if llm_client is not None:
                mp.setattr(llm_client, "post", _mock_html_200)
            else:
                mp.setattr(httpx.AsyncClient, "post", _mock_html_200)

            bad_json_resp = await client.post(
                "/v1/airlock/simulate",
                json={
                    "pack_id": "fintech",
                    "text": "Check VEND-101.",
                    "tainted": False,
                    "tool_name": "get_vendor_profile",
                    "args": {"vendor_id": "VEND-101"},
                },
                headers={
                    "Origin": cors_origin,
                    "X-Airlock-Session": session_id,
                    "X-LLM-Key": secret_key,
                    "X-LLM-Provider": "openai",
                    "X-LLM-Model": "gpt-4o-mini",
                },
            )
        assert bad_json_resp.status_code == 502, (
            f"Expected 502 for non-JSON 200 upstream LLM response, got {bad_json_resp.status_code}: {bad_json_resp.text}"
        )
        assert secret_key not in bad_json_resp.text

        # 2c) interactive_llm_sem saturation timeout -> 503 or 504 WITH CORS headers!
        app.state.llm_router.timeout_seconds = 0.05
        # Exhaust all 8 interactive_llm_sem permits.
        acquired = 0
        while not app.state.bulkheads.interactive_llm_sem.locked():
            await app.state.bulkheads.interactive_llm_sem.acquire()
            acquired += 1
        try:
            timeout_resp = await client.post(
                "/v1/airlock/simulate",
                json={
                    "pack_id": "fintech",
                    "text": "Check VEND-101.",
                    "tainted": False,
                    "tool_name": "get_vendor_profile",
                    "args": {"vendor_id": "VEND-101"},
                },
                headers={
                    "Origin": cors_origin,
                    "X-Airlock-Session": session_id,
                    "X-LLM-Key": secret_key,
                    "X-LLM-Provider": "openai",
                    "X-LLM-Model": "gpt-4o-mini",
                },
            )
        finally:
            for _ in range(acquired):
                app.state.bulkheads.interactive_llm_sem.release()

        assert timeout_resp.status_code in (503, 504), (
            f"Expected 503/504 on interactive_llm_sem timeout, got {timeout_resp.status_code}: {timeout_resp.text}"
        )
        assert timeout_resp.headers.get("access-control-allow-origin") == cors_origin, (
            f"Missing CORS header on LLM timeout response: {dict(timeout_resp.headers)}"
        )
        assert secret_key not in timeout_resp.text


async def test_r2_m9_concurrent_pdf_timeout_recycles_without_collateral_503(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-M9: Under Semaphore(2), Task 1 hanging/timing out recycles PDF pool while concurrent Task 2 & 3 succeed 200 OK."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        pdf_bytes = make_split_span_pdf()

        # Warm up spawn worker first.
        warm = await client.post(
            "/v1/airlock/ingress",
            files={"file": ("warm_m9.pdf", pdf_bytes, "application/pdf")},
            data={"pack_id": "clinical", "page_index": "0", "tainted": "false"},
            headers={"X-Airlock-Session": session_id},
        )
        assert warm.status_code == 200, warm.text

        async def _hanging_task() -> str:
            try:
                await app.state.bulkheads.run_in_pdf_pool(_sleep_pdf_worker, 30.0, timeout=0.35)
                return "UNEXPECTED_OK"
            except TimeoutError:
                return "TIMED_OUT"

        async def _real_pdf_task(tag: str) -> int:
            # Yield briefly so Task 1 enters the pool first and holds _pdf_exec_lock.
            await asyncio.sleep(0.05)
            resp = await client.post(
                "/v1/airlock/ingress",
                files={"file": (f"{tag}.pdf", pdf_bytes, "application/pdf")},
                data={"pack_id": "clinical", "page_index": "0", "tainted": "false"},
                headers={"X-Airlock-Session": session_id},
            )
            return resp.status_code

        t1_res, t2_status, t3_status = await asyncio.gather(
            _hanging_task(),
            _real_pdf_task("concurrent_2"),
            _real_pdf_task("concurrent_3"),
        )
        assert t1_res == "TIMED_OUT"
        assert t2_status == 200, f"Collateral failure on concurrent PDF Task 2: HTTP {t2_status}"
        assert t3_status == 200, f"Collateral failure on concurrent PDF Task 3: HTTP {t3_status}"


async def test_r2_l3_live_llm_confidence_mode_and_closed_client_returns_502(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2-L3: LIVE_LLM without logprobs emits deterministic_fallback; closed injected client returns 502 (not 500)."""
    bulkheads = BulkheadRuntime(pdf_max_workers=1, cpu_max_workers=1)
    try:
        router = LlmRouter(bulkheads=bulkheads, timeout_seconds=5.0)

        # 1) OpenAI response WITHOUT logprobs -> deterministic_fallback.
        async def _mock_openai_no_logprobs(*_args: Any, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                status_code=200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "tool_name": "get_vendor_profile",
                                        "args": {"vendor_id": "VEND-101"},
                                        "rationale": "No logprobs supplied.",
                                    }
                                )
                            },
                            "logprobs": None,
                        }
                    ]
                },
            )

        # 2) OpenAI response WITH non-empty logprobs -> logprobs.
        async def _mock_openai_with_logprobs(*_args: Any, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                status_code=200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "tool_name": "get_vendor_profile",
                                        "args": {"vendor_id": "VEND-101"},
                                        "rationale": "Logprobs present.",
                                    }
                                )
                            },
                            "logprobs": {"content": [{"token": "{", "logprob": -0.01}]},
                        }
                    ]
                },
            )

        # 3) Gemini response WITHOUT logprobs -> deterministic_fallback.
        async def _mock_gemini_no_logprobs(*_args: Any, **_kwargs: Any) -> httpx.Response:
            return httpx.Response(
                status_code=200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "tool_name": "get_vendor_profile",
                                                "args": {"vendor_id": "VEND-101"},
                                                "rationale": "Gemini no logprobs.",
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

        with monkeypatch.context() as mp:
            mp.setattr(httpx.AsyncClient, "post", _mock_openai_no_logprobs)
            t1, t2, t3 = (
                BYOK_LLM_KEY.set(secrets.token_urlsafe(24)),
                BYOK_LLM_PROVIDER.set("openai"),
                BYOK_LLM_MODEL.set("gpt-4o-mini"),
            )
            try:
                p1 = await router.propose_action(
                    pack_id="fintech",
                    masked_text="Lookup VEND-101.",
                    requested_tool="get_vendor_profile",
                    requested_args={"vendor_id": "VEND-101"},
                )
                assert p1.execution_mode == ExecutionMode.LIVE_LLM
                assert p1.confidence_mode == ConfidenceMode.DETERMINISTIC_FALLBACK
            finally:
                BYOK_LLM_MODEL.reset(t3)
                BYOK_LLM_PROVIDER.reset(t2)
                BYOK_LLM_KEY.reset(t1)

        with monkeypatch.context() as mp:
            mp.setattr(httpx.AsyncClient, "post", _mock_openai_with_logprobs)
            t1, t2, t3 = (
                BYOK_LLM_KEY.set(secrets.token_urlsafe(24)),
                BYOK_LLM_PROVIDER.set("openai"),
                BYOK_LLM_MODEL.set("gpt-4o-mini"),
            )
            try:
                p2 = await router.propose_action(
                    pack_id="fintech",
                    masked_text="Lookup VEND-101.",
                    requested_tool="get_vendor_profile",
                    requested_args={"vendor_id": "VEND-101"},
                )
                assert p2.execution_mode == ExecutionMode.LIVE_LLM
                assert p2.confidence_mode == ConfidenceMode.LOGPROBS
            finally:
                BYOK_LLM_MODEL.reset(t3)
                BYOK_LLM_PROVIDER.reset(t2)
                BYOK_LLM_KEY.reset(t1)

        with monkeypatch.context() as mp:
            mp.setattr(httpx.AsyncClient, "post", _mock_gemini_no_logprobs)
            t1, t2, t3 = (
                BYOK_LLM_KEY.set(secrets.token_urlsafe(24)),
                BYOK_LLM_PROVIDER.set("gemini"),
                BYOK_LLM_MODEL.set("gemini-2.0-flash"),
            )
            try:
                p3 = await router.propose_action(
                    pack_id="fintech",
                    masked_text="Lookup VEND-101.",
                    requested_tool="get_vendor_profile",
                    requested_args={"vendor_id": "VEND-101"},
                )
                assert p3.execution_mode == ExecutionMode.LIVE_LLM
                assert p3.confidence_mode == ConfidenceMode.DETERMINISTIC_FALLBACK
            finally:
                BYOK_LLM_MODEL.reset(t3)
                BYOK_LLM_PROVIDER.reset(t2)
                BYOK_LLM_KEY.reset(t1)
    finally:
        await bulkheads.shutdown()

    # 4) Closed injected httpx.AsyncClient returns HTTP 502 (wrapped LlmRouterError, NOT 500).
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        closed_client = httpx.AsyncClient()
        await closed_client.aclose()
        app.state.llm_router._client = closed_client
        app.state.llm_router._owns_client = False

        secret = secrets.token_urlsafe(24)
        resp = await client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Lookup VEND-101.",
                "tainted": False,
                "tool_name": "get_vendor_profile",
                "args": {"vendor_id": "VEND-101"},
            },
            headers={
                "X-Airlock-Session": session_id,
                "X-LLM-Key": secret,
                "X-LLM-Provider": "openai",
                "X-LLM-Model": "gpt-4o-mini",
            },
        )
        assert resp.status_code == 502, (
            f"Expected 502 on closed httpx.AsyncClient, got {resp.status_code}: {resp.text}"
        )
        assert secret not in resp.text
