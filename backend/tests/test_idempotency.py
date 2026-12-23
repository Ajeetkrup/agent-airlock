"""Idempotency, atomic 2PC concurrency, SQLite WAL audit chain, ring buffer, and Postgres dialect tests."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from pathlib import Path

import pytest

from core.db import (
    Database,
    DuplicateIdempotencyKeyError,
    WriteAlreadyDecidedError,
    adapt_placeholders,
    build_schema_sql,
)
from core.envelope import compute_audit_hash, utc_now_iso
from core.packs import load_all_packs
from tests.conftest import TEST_REVIEWER_TOKEN, mint_session, open_airlock_client


def test_postgres_sql_dialect_generator_and_percent_escaping() -> None:
    """Postgres DDL emits GENERATED ALWAYS AS IDENTITY, UNIQUE hashes, %% literal escaping, and %s."""
    pg_stmts = build_schema_sql("postgres")
    joined_pg = "\n".join(pg_stmts)
    assert "GENERATED ALWAYS AS IDENTITY" in joined_pg
    assert "AUTOINCREMENT" not in joined_pg.upper()
    assert "?" not in joined_pg
    assert (
        "prev_hash TEXT NOT NULL UNIQUE" in joined_pg
        or "UNIQUE(prev_hash)" in joined_pg
        or "UNIQUE (prev_hash)" in joined_pg
    )
    assert (
        "event_hash TEXT NOT NULL UNIQUE" in joined_pg
        or "UNIQUE(event_hash)" in joined_pg
        or "UNIQUE (event_hash)" in joined_pg
    )

    sqlite_stmts = build_schema_sql("sqlite")
    joined_sqlite = "\n".join(sqlite_stmts)
    assert "INTEGER PRIMARY KEY AUTOINCREMENT" in joined_sqlite
    assert (
        "prev_hash TEXT NOT NULL UNIQUE" in joined_sqlite
        or "UNIQUE(prev_hash)" in joined_sqlite
        or "UNIQUE (prev_hash)" in joined_sqlite
    )
    assert (
        "event_hash TEXT NOT NULL UNIQUE" in joined_sqlite
        or "UNIQUE(event_hash)" in joined_sqlite
        or "UNIQUE (event_hash)" in joined_sqlite
    )

    sample_sql = (
        "INSERT INTO audit_events (pack_id, decision, payload_sanitized) "
        "VALUES (?, ?, 'literal?keep') WHERE seq = ?"
    )
    adapted_pg = adapt_placeholders(sample_sql, "postgres")
    assert adapted_pg == (
        "INSERT INTO audit_events (pack_id, decision, payload_sanitized) "
        "VALUES (%s, %s, 'literal?keep') WHERE seq = %s"
    )
    outside_literals = adapted_pg.replace("'literal?keep'", "")
    assert "?" not in outside_literals
    assert adapt_placeholders(sample_sql, "sqlite") == sample_sql

    # L4: Literal '%' in LIKE patterns must be escaped to '%%' BEFORE '?' -> '%s' substitution.
    like_sql = "SELECT * FROM t WHERE x LIKE '%foo%' AND id = ?"
    adapted_like = adapt_placeholders(like_sql, "postgres")
    assert adapted_like == "SELECT * FROM t WHERE x LIKE '%%foo%%' AND id = %s"


def test_r2_l4_adapt_placeholders_comments_and_has_params_false() -> None:
    """R2-L4: adapt_placeholders handles -- and /* */ comments with apostrophes and preserves % when has_params=False."""
    line_comment_sql = (
        "SELECT * FROM audit_events -- don't break quoting\n"
        "WHERE pack_id = ? AND rule_id LIKE '%ALLOW%'"
    )
    adapted_line = adapt_placeholders(line_comment_sql, "postgres")
    assert adapted_line == (
        "SELECT * FROM audit_events -- don't break quoting\n"
        "WHERE pack_id = %s AND rule_id LIKE '%%ALLOW%%'"
    )

    block_comment_sql = "SELECT /* it's a ? comment */ * FROM audit_events WHERE seq = ?"
    adapted_block = adapt_placeholders(block_comment_sql, "postgres")
    assert adapted_block == "SELECT /* it's a ? comment */ * FROM audit_events WHERE seq = %s"

    # Parameterless SQL with has_params=False must NOT double literal '%' signs.
    no_param_sql = "SELECT '100%' AS pct FROM audit_events"
    assert adapt_placeholders(no_param_sql, "postgres", has_params=False) == no_param_sql


async def test_r2_m5_verify_chain_fails_after_full_table_wipe_and_new_append(
    tmp_path: Path,
) -> None:
    """R2-M5: Deleting all rows from audit_events and appending 1 new row (seq > 1) breaks verify_chain()."""
    db_path = tmp_path / "wipe_test.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        for idx in range(1, 6):
            await db.append_audit_event(
                traceparent=f"00-{idx:032x}-{idx + 20:016x}-01",
                pack_id="fintech",
                action_type="SIMULATE",
                decision="ALLOW",
                rule_id="TIER0_ALLOW",
                actor_id="agent",
                payload_sanitized={"step": idx},
            )

        # Wipe the entire audit_events table (SQLite AUTOINCREMENT keeps sqlite_sequence at 5).
        with contextlib.closing(sqlite3.connect(db_path)) as raw_conn:
            raw_conn.execute("DELETE FROM audit_events")
            raw_conn.commit()

        # Appending 1 new event starts at seq=6 (prev_hash=GENESIS_HASH) -> must fail expected_seq=1!
        fresh = await db.append_audit_event(
            traceparent="00-00000000000000000000000000000099-0000000000000099-01",
            pack_id="fintech",
            action_type="SIMULATE",
            decision="ALLOW",
            rule_id="TIER0_ALLOW",
            actor_id="agent",
            payload_sanitized={"step": 99},
        )
        assert int(fresh["seq"]) > 1

        check = await db.verify_chain()
        assert check.valid is False, "verify_chain() must reject first surviving row with seq > 1!"
        assert check.corrupted_seq == int(fresh["seq"])
    finally:
        await db.close()


async def test_50_concurrent_sqlite_wal_audit_writes_and_chain_integrity(tmp_path: Path) -> None:
    """50 concurrent SQLite WAL audit writes succeed with zero OperationalError and valid hash chain."""
    db_path = tmp_path / "wal_concurrent.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        with contextlib.closing(sqlite3.connect(db_path)) as raw_conn:
            mode = raw_conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"

        async def _write_one(idx: int) -> dict[str, object]:
            return await db.append_audit_event(
                traceparent=f"00-{idx:032x}-{idx + 1:016x}-01",
                pack_id="fintech",
                action_type="SIMULATE",
                decision="ALLOW" if idx % 2 == 0 else "BLOCK",
                rule_id="TIER0_ALLOW" if idx % 2 == 0 else "TAINT_DESTRUCTIVE_BLOCK",
                actor_id=f"worker-{idx}",
                payload_sanitized={"index": idx, "amount": f"{100 + idx}.00"},
            )

        results = await asyncio.gather(*(_write_one(i) for i in range(1, 51)))
        assert len(results) == 50
        seqs = sorted(int(r["seq"]) for r in results)
        assert seqs == list(range(1, 51))

        chain = await db.verify_chain(batch_size=13)
        assert chain.valid is True
        assert chain.checked_rows == 50
        assert chain.corrupted_seq is None
    finally:
        await db.close()


async def test_direct_sqlite_mutation_breaks_verify_chain_at_exact_corrupted_seq(
    tmp_path: Path,
) -> None:
    """Mutating a single audit_events.decision column directly in SQLite breaks verify_chain() at exact seq."""
    db_path = tmp_path / "tamper_test.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        for idx in range(1, 11):
            await db.append_audit_event(
                traceparent=f"00-{idx:032x}-{idx + 10:016x}-01",
                pack_id="clinical",
                action_type="EGRESS_DECISION",
                decision="BLOCK" if idx == 6 else "ALLOW",
                rule_id="TAINT_DESTRUCTIVE_BLOCK" if idx == 6 else "TIER0_ALLOW",
                actor_id="agent",
                payload_sanitized={"step": idx},
            )

        clean = await db.verify_chain()
        assert clean.valid is True
        assert clean.checked_rows == 10

        with contextlib.closing(sqlite3.connect(db_path)) as raw_conn:
            raw_conn.execute("UPDATE audit_events SET decision = 'ALLOW' WHERE seq = 6")
            raw_conn.commit()

        tampered = await db.verify_chain()
        assert tampered.valid is False
        assert tampered.corrupted_seq == 6
    finally:
        await db.close()


async def test_verify_chain_detects_audit_sequence_gap(tmp_path: Path) -> None:
    """verify_chain() fails closed when a sequence gap exists even if prev_hash/event_hash are valid (M5)."""
    db_path = tmp_path / "seq_gap.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        ev1 = await db.append_audit_event(
            traceparent="00-00000000000000000000000000000001-0000000000000001-01",
            pack_id="fintech",
            action_type="SIMULATE",
            decision="ALLOW",
            rule_id="TIER0_ALLOW",
            actor_id="agent",
            payload_sanitized={"step": 1},
        )
        ev2 = await db.append_audit_event(
            traceparent="00-00000000000000000000000000000002-0000000000000002-01",
            pack_id="fintech",
            action_type="SIMULATE",
            decision="ALLOW",
            rule_id="TIER0_ALLOW",
            actor_id="agent",
            payload_sanitized={"step": 2},
        )
        assert int(ev1["seq"]) == 1
        assert int(ev2["seq"]) == 2

        # Inject a validly-hashed row at seq=4 (leaving a gap at seq=3!).
        ts = utc_now_iso()
        tp = "00-00000000000000000000000000000004-0000000000000004-01"
        payload_str = '{"step":4}'
        prev_hash = str(ev2["event_hash"])
        event_hash = compute_audit_hash(
            prev_hash=prev_hash,
            traceparent=tp,
            pack_id="fintech",
            action_type="SIMULATE",
            decision="ALLOW",
            rule_id="TIER0_ALLOW",
            actor_id="agent",
            payload_sanitized=payload_str,
            created_at=ts,
        )
        with contextlib.closing(sqlite3.connect(db_path)) as raw_conn:
            raw_conn.execute(
                """
                INSERT INTO audit_events (
                    seq, prev_hash, event_hash, traceparent, pack_id,
                    action_type, decision, rule_id, actor_id,
                    payload_sanitized, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    4,
                    prev_hash,
                    event_hash,
                    tp,
                    "fintech",
                    "SIMULATE",
                    "ALLOW",
                    "TIER0_ALLOW",
                    "agent",
                    payload_str,
                    ts,
                ),
            )
            raw_conn.commit()

        result = await db.verify_chain()
        assert result.valid is False, "verify_chain() must reject non-contiguous audit seq gaps!"
        assert result.corrupted_seq == 4
    finally:
        await db.close()


async def test_shadow_trace_200_row_ring_buffer_prunes_oldest_preserving_curated(
    tmp_path: Path,
) -> None:
    """SHADOW 200-row ring buffer prunes oldest SHADOW rows while keeping all 21 CURATED intact (M11)."""
    db_path = tmp_path / "shadow_ring.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        packs = load_all_packs()
        await db.seed_curated_traces(packs)

        curated_before = await db.list_traces("fintech", source_type="CURATED")
        assert len(curated_before) == 21

        # Insert 215 SHADOW traces for fintech (exceeding the 200-row cap by 15).
        for idx in range(215):
            await db.save_shadow_trace(
                pack_id="fintech",
                trace_id=f"shadow-ring-{idx:03d}",
                title=f"Shadow trace {idx:03d}",
                input_masked=f"Masked synthetic input #{idx:03d}",
                tool_name="get_vendor_profile",
                args_sanitized={"vendor_id": "VEND-101"},
                tainted=False,
                expected_decision="ALLOW",
                expected_rule_id="TIER0_ALLOW",
                max_shadow_per_pack=200,
            )

        shadow_after = await db.list_traces("fintech", source_type="SHADOW")
        curated_after = await db.list_traces("fintech", source_type="CURATED")

        assert len(curated_after) == 21, "CURATED traces must never be deleted by SHADOW pruning!"
        assert len(shadow_after) == 200, f"Expected 200 SHADOW rows, got {len(shadow_after)}"

        remaining_ids = {row["trace_id"] for row in shadow_after}
        # Newest 200 (015..214) retained; oldest 15 (000..014) pruned.
        assert "shadow-ring-214" in remaining_ids
        assert "shadow-ring-015" in remaining_ids
        assert "shadow-ring-000" not in remaining_ids
        assert "shadow-ring-014" not in remaining_ids
    finally:
        await db.close()


async def test_seed_curated_traces_upserts_new_21st_trace_and_syncs_metadata(
    tmp_path: Path,
) -> None:
    """seed_curated_traces inserts new *-21 traces into an existing DB and syncs stale curated metadata."""
    db_path = tmp_path / "curated_upsert.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        packs = load_all_packs()
        # Simulate an older database that only had fin-01..fin-20 with stale metadata on fin-02.
        fintech_full = packs["fintech"]
        legacy_traces = []
        for tr in fintech_full["curated_traces"]:
            if tr["trace_id"] == "fin-21":
                continue
            copy_tr = dict(tr)
            if copy_tr["trace_id"] == "fin-02":
                copy_tr["title"] = "Stale legacy title"
                copy_tr["expected_decision"] = "STAGED"
                copy_tr["expected_rule_id"] = "LEGACY_RULE"
            legacy_traces.append(copy_tr)
        assert len(legacy_traces) == 20

        await db.seed_curated_traces({"fintech": {**fintech_full, "curated_traces": legacy_traces}})
        before = await db.list_traces("fintech", source_type="CURATED")
        assert len(before) == 20

        # Re-seeding with full packs must insert fin-21 and sync fin-02 metadata on conflict.
        await db.seed_curated_traces(packs)
        after = await db.list_traces("fintech", source_type="CURATED")
        assert len(after) == 21
        by_id = {row["trace_id"]: row for row in after}
        assert "fin-21" in by_id
        assert by_id["fin-21"]["expected_decision"] == "BLOCK"
        assert by_id["fin-21"]["expected_rule_id"] == "TOOL_OUTPUT_INJECTION_BLOCK"

        expected_fin02 = next(t for t in fintech_full["curated_traces"] if t["trace_id"] == "fin-02")
        assert by_id["fin-02"]["title"] == expected_fin02["title"]
        assert by_id["fin-02"]["expected_decision"] == expected_fin02["expected_decision"]
        assert by_id["fin-02"]["expected_rule_id"] == expected_fin02["expected_rule_id"]

        # Third call must remain idempotent with 21 curated traces per pack (84 total).
        await db.seed_curated_traces(packs)
        for pid in ("fintech", "clinical", "sql", "ops"):
            rows = await db.list_traces(pid, source_type="CURATED")
            assert len(rows) == 21, f"Expected 21 curated traces for {pid}, got {len(rows)}"
    finally:
        await db.close()


async def test_db_layer_concurrent_duplicate_stage_creates_single_row(tmp_path: Path) -> None:
    """Concurrent DB stage_write_with_audit calls with same idempotency_key create 1 write & 1 audit row."""
    db_path = tmp_path / "dup_stage_db.db"
    db = Database(sqlite_path=str(db_path))
    await db.init()
    try:
        shared_key = "idem-concurrent-db-001"

        async def _attempt(i: int) -> str:
            try:
                await db.stage_write_with_audit(
                    pack_id="fintech",
                    idempotency_key=shared_key,
                    session_id="sess-test-001",
                    tool_name="stage_claim",
                    args_sanitized={"vendor_id": "VEND-102", "amount": "18500.00"},
                    diff_preview="stage_claim $18500.00",
                    tainted_source=False,
                    rule_id="TIER0_THRESHOLD_STAGE",
                    traceparent=f"00-{i:032x}-{i + 1:016x}-01",
                )
                return "CREATED"
            except DuplicateIdempotencyKeyError:
                return "DUPLICATE"

        outcomes = await asyncio.gather(*(_attempt(i) for i in range(1, 9)))
        assert outcomes.count("CREATED") == 1
        assert outcomes.count("DUPLICATE") == 7

        queue_rows = await db.list_write_queue(pack_id="fintech")
        assert len(queue_rows) == 1
        assert queue_rows[0]["idempotency_key"] == shared_key

        audit_rows = await db.list_audit_events(pack_id="fintech")
        staged_rows = [r for r in audit_rows if r["decision"] == "STAGED"]
        assert len(staged_rows) == 1
        assert (await db.verify_chain()).valid is True
    finally:
        await db.close()


async def test_http_concurrent_duplicate_stage_returns_409_and_single_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent HTTP simulate calls with same idempotency_key stage once and return 409 for duplicates."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        shared_key = "idem-http-concurrent-409"
        payload = {
            "pack_id": "fintech",
            "text": "Controller requests settlement of $18,500.00 for approved vendor VEND-102.",
            "tainted": False,
            "tool_name": "stage_claim",
            "args": {
                "vendor_id": "VEND-102",
                "invoice_ref": "INV-2026-8812",
                "amount": "18500.00",
                "currency": "USD",
            },
            "idempotency_key": shared_key,
        }

        async def _post_stage() -> int:
            resp = await client.post(
                "/v1/airlock/simulate",
                json=payload,
                headers={"X-Airlock-Session": session_id},
            )
            return resp.status_code

        statuses = await asyncio.gather(*(_post_stage() for _ in range(8)))
        assert statuses.count(200) == 1, f"Expected 1 x 200 and 7 x 409, got {statuses}"
        assert statuses.count(409) == 7, f"Expected 1 x 200 and 7 x 409, got {statuses}"

        queue_items = await app.state.db.list_write_queue(pack_id="fintech")
        matching_queue = [q for q in queue_items if q["idempotency_key"] == shared_key]
        assert len(matching_queue) == 1

        audit_events = await app.state.db.list_audit_events(pack_id="fintech")
        staged_events = [
            e
            for e in audit_events
            if e["decision"] == "STAGED" and shared_key in str(e["payload_sanitized"])
        ]
        assert len(staged_events) == 1
        assert (await app.state.db.verify_chain()).valid is True


async def test_10_concurrent_approvals_succeed_once_and_9_return_409(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """10 concurrent approvals on 1 PENDING item succeed exactly once; 9 return 409."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        stage_resp = await client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Wire request for IBAN DE89370400440532013000 amount $18,500.00.",
                "tainted": False,
                "tool_name": "stage_claim",
                "args": {
                    "vendor_id": "VEND-102",
                    "invoice_ref": "INV-CONC-10",
                    "amount": "18500.00",
                    "currency": "USD",
                },
                "idempotency_key": "idem-approve-race-10",
            },
            headers={"X-Airlock-Session": session_id},
        )
        assert stage_resp.status_code == 200, stage_resp.text
        queue_items = await app.state.db.list_write_queue(pack_id="fintech", status="PENDING")
        assert len(queue_items) == 1
        item_id = queue_items[0]["id"]

        async def _approve(idx: int) -> int:
            resp = await client.post(
                f"/v1/airlock/queue/{item_id}/decision",
                json={
                    "decision": "APPROVE",
                    "reviewer_id": f"reviewer-{idx}@airlock.local",
                    "reason": "Dual-control signoff",
                },
                headers={"X-Reviewer-Token": TEST_REVIEWER_TOKEN},
            )
            return resp.status_code

        statuses = await asyncio.gather(*(_approve(i) for i in range(10)))
        assert statuses.count(200) == 1, f"Expected 1 x 200 and 9 x 409, got {statuses}"
        assert statuses.count(409) == 9, f"Expected 1 x 200 and 9 x 409, got {statuses}"

        with pytest.raises(WriteAlreadyDecidedError):
            await app.state.db.decide_write_with_audit(
                item_id=item_id,
                new_status="REJECTED",
                decided_by="late-reviewer",
                traceparent="00-11111111111111111111111111111111-1111111111111111-01",
            )

        verify_resp = await client.get("/v1/airlock/audit/verify")
        assert verify_resp.status_code == 200
        assert verify_resp.json()["valid"] is True


async def test_approval_after_vault_ttl_expiry_returns_410_and_logs_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approval after PII Vault session TTL expiry returns 410 VAULT_EXPIRED and logs VAULT_EXPIRED audit row."""
    async with open_airlock_client(tmp_path, monkeypatch, enable_onnx_ner=False) as (
        app,
        client,
        _db_path,
    ):
        session_id = await mint_session(client)
        stage_resp = await client.post(
            "/v1/airlock/simulate",
            json={
                "pack_id": "fintech",
                "text": "Settlement for IBAN DE89370400440532013000 email treasury@apex.example amount $14,000.00.",
                "tainted": False,
                "tool_name": "stage_claim",
                "args": {
                    "vendor_id": "VEND-102",
                    "invoice_ref": "INV-EXPIRE-410",
                    "destination_iban": "DE89370400440532013000",
                    "amount": "14000.00",
                    "currency": "USD",
                },
                "idempotency_key": "idem-vault-expire-410",
            },
            headers={"X-Airlock-Session": session_id},
        )
        assert stage_resp.status_code == 200, stage_resp.text
        queue_items = await app.state.db.list_write_queue(pack_id="fintech", status="PENDING")
        assert len(queue_items) == 1
        item_id = queue_items[0]["id"]

        app.state.pii_vault.expire_session(session_id)

        decision_resp = await client.post(
            f"/v1/airlock/queue/{item_id}/decision",
            json={
                "decision": "APPROVE",
                "reviewer_id": "reviewer@airlock.local",
                "reason": "Approving after vault TTL expired",
            },
            headers={"X-Reviewer-Token": TEST_REVIEWER_TOKEN},
        )
        assert decision_resp.status_code == 410, (
            f"Expected 410 VAULT_EXPIRED, got {decision_resp.status_code}: {decision_resp.text}"
        )
        assert "VAULT_EXPIRED" in decision_resp.text.upper()

        updated_item = await app.state.db.get_write_item(item_id)
        assert updated_item is not None
        assert updated_item["status"] == "VAULT_EXPIRED"

        audit_events = await app.state.db.list_audit_events(pack_id="fintech")
        vault_expired_events = [e for e in audit_events if e["decision"] == "VAULT_EXPIRED"]
        assert len(vault_expired_events) >= 1
        assert (await app.state.db.verify_chain()).valid is True
