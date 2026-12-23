"""Dual-dialect (SQLite WAL / Postgres) persistence with atomic 2PC and hash-chained audit ledger."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Literal

import aiosqlite

from core.envelope import (
    GENESIS_HASH,
    AuditDecision,
    TraceSourceType,
    VerifyChainResult,
    WriteStatus,
    compute_audit_hash,
    utc_now_iso,
)

Dialect = Literal["sqlite", "postgres"]

_VALID_DECISION_STATUSES = frozenset(
    {
        WriteStatus.APPROVED.value,
        WriteStatus.REJECTED.value,
        WriteStatus.EXECUTED.value,
        WriteStatus.VAULT_EXPIRED.value,
    }
)


class DuplicateIdempotencyKeyError(Exception):
    """Raised when staging a write whose (pack_id, idempotency_key) already exists."""


class WriteAlreadyDecidedError(Exception):
    """Raised when deciding a write_queue row that is no longer PENDING."""


def build_schema_sql(dialect: Dialect) -> list[str]:
    """Return DDL statements for the given SQL dialect (zero AUTOINCREMENT/? in postgres)."""
    if dialect == "sqlite":
        seq_col = "seq INTEGER PRIMARY KEY AUTOINCREMENT"
    elif dialect == "postgres":
        seq_col = "seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY"
    else:
        raise ValueError(f"Unsupported SQL dialect: {dialect!r}")

    return [
        f"""
        CREATE TABLE IF NOT EXISTS audit_events (
            {seq_col},
            prev_hash TEXT NOT NULL UNIQUE,
            event_hash TEXT NOT NULL UNIQUE,
            traceparent TEXT NOT NULL,
            pack_id TEXT NOT NULL,
            action_type TEXT NOT NULL,
            decision TEXT NOT NULL,
            rule_id TEXT NOT NULL,
            actor_id TEXT NOT NULL,
            payload_sanitized TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """.strip(),
        """
        CREATE TABLE IF NOT EXISTS write_queue (
            id TEXT PRIMARY KEY,
            pack_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            session_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            args_sanitized TEXT NOT NULL,
            diff_preview TEXT NOT NULL,
            tainted_source INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL CHECK (
                status IN ('PENDING', 'APPROVED', 'REJECTED', 'EXECUTED', 'VAULT_EXPIRED')
            ),
            rule_id TEXT NOT NULL,
            traceparent TEXT NOT NULL,
            decided_by TEXT,
            decision_reason TEXT,
            created_at TEXT NOT NULL,
            decided_at TEXT,
            UNIQUE(pack_id, idempotency_key)
        )
        """.strip(),
        """
        CREATE TABLE IF NOT EXISTS replay_traces (
            id TEXT PRIMARY KEY,
            pack_id TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            source_type TEXT NOT NULL CHECK (source_type IN ('CURATED', 'SHADOW')),
            title TEXT NOT NULL,
            input_masked TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            args_sanitized TEXT NOT NULL,
            sql_query TEXT,
            tainted INTEGER NOT NULL DEFAULT 0,
            input_source TEXT NOT NULL DEFAULT 'user_prompt',
            expected_decision TEXT,
            expected_rule_id TEXT,
            created_at TEXT NOT NULL,
            UNIQUE(pack_id, source_type, trace_id)
        )
        """.strip(),
        "CREATE INDEX IF NOT EXISTS idx_audit_events_pack_seq ON audit_events (pack_id, seq DESC)",
        "CREATE INDEX IF NOT EXISTS idx_write_queue_pack_status ON write_queue (pack_id, status, created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_replay_traces_pack_type ON replay_traces (pack_id, source_type, created_at DESC)",
    ]


def _contains_sql_placeholder(sql: str) -> bool:
    """Return True if ``sql`` has any ``?`` outside string literals and SQL comments."""
    in_single_quote = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    length = len(sql)
    while i < length:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < length else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_single_quote:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single_quote = False
            i += 1
            continue
        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single_quote = True
            i += 1
            continue
        if ch == "?":
            return True
        i += 1
    return False


def adapt_placeholders(sql: str, dialect: Dialect, *, has_params: bool = True) -> str:
    """Translate SQLite ``?`` placeholders to Postgres ``%s`` and escape ``%`` when parameterized.

    Properly skips single-quoted literals (``'...'``), single-line comments (``-- ...``),
    and block comments (``/* ... */``) so apostrophes or ``?`` inside comments never
    corrupt quote tracking or placeholder substitution.
    """
    if dialect == "sqlite":
        return sql
    if dialect != "postgres":
        raise ValueError(f"Unsupported SQL dialect: {dialect!r}")

    escape_percent = has_params or _contains_sql_placeholder(sql)
    out: list[str] = []
    in_single_quote = False
    in_line_comment = False
    in_block_comment = False
    i = 0
    length = len(sql)
    while i < length:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < length else ""
        if in_line_comment:
            out.append("%%" if (ch == "%" and escape_percent) else ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                out.append("*/")
                in_block_comment = False
                i += 2
                continue
            out.append("%%" if (ch == "%" and escape_percent) else ch)
            i += 1
            continue
        if in_single_quote:
            if ch == "'":
                out.append("'")
                if nxt == "'":
                    out.append("'")
                    i += 2
                    continue
                in_single_quote = False
                i += 1
                continue
            out.append("%%" if (ch == "%" and escape_percent) else ch)
            i += 1
            continue

        if ch == "-" and nxt == "-":
            out.append("--")
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            out.append("/*")
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            out.append("'")
            in_single_quote = True
            i += 1
            continue
        if ch == "%" and escape_percent:
            out.append("%%")
        elif ch == "?":
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _serialize_json_field(value: str | dict[str, Any] | list[Any]) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


def _normalize_write_row(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    item["tainted_source"] = bool(item.get("tainted_source", 0))
    item["args_sanitized"] = _parse_json_dict(item.get("args_sanitized"))
    return item


def _normalize_trace_row(row: dict[str, Any]) -> dict[str, Any]:
    item = dict(row)
    item["tainted"] = bool(item.get("tainted", 0))
    item["input_source"] = str(item.get("input_source") or "user_prompt")
    item["args_sanitized"] = _parse_json_dict(item.get("args_sanitized"))
    return item


class Database:
    """Async persistence layer supporting SQLite WAL (default) and PostgreSQL."""

    def __init__(
        self,
        *,
        sqlite_path: str | None = None,
        database_url: str | None = None,
    ) -> None:
        resolved_url = (
            database_url if database_url is not None else os.getenv("DATABASE_URL", "")
        ).strip()
        if resolved_url and (
            resolved_url.startswith("postgresql://") or resolved_url.startswith("postgres://")
        ):
            self.dialect: Dialect = "postgres"
            self.database_url: str | None = resolved_url
            self.sqlite_path: str | None = None
        else:
            self.dialect = "sqlite"
            self.database_url = None
            self.sqlite_path = sqlite_path or os.getenv("SQLITE_PATH", "./data/airlock.db")

        self._write_lock = asyncio.Lock()
        self._sqlite_conn: aiosqlite.Connection | None = None
        self._sqlite_read_conn: aiosqlite.Connection | None = None
        self._pg_pool: Any = None

    @property
    def is_initialized(self) -> bool:
        if self.dialect == "sqlite":
            return self._sqlite_conn is not None
        return self._pg_pool is not None

    async def init(self) -> None:
        """Open connection/pool, configure pragmas, and ensure schema tables exist."""
        if self.dialect == "sqlite":
            assert self.sqlite_path is not None
            if self.sqlite_path != ":memory:":
                Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            conn = await aiosqlite.connect(self.sqlite_path, isolation_level=None)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA busy_timeout=5000")
            await conn.execute("PRAGMA foreign_keys=ON")
            await conn.execute("PRAGMA synchronous=NORMAL")
            self._sqlite_conn = conn
            async with self._write_lock:
                for stmt in build_schema_sql("sqlite"):
                    await conn.execute(stmt)
                # Idempotent migration for pre-existing local SQLite databases.
                async with conn.execute("PRAGMA table_info(replay_traces)") as cur:
                    cols = {str(r["name"]) for r in await cur.fetchall()}
                if "input_source" not in cols:
                    await conn.execute(
                        "ALTER TABLE replay_traces ADD COLUMN input_source TEXT NOT NULL DEFAULT 'user_prompt'"
                    )

            if self.sqlite_path != ":memory:":
                read_conn = await aiosqlite.connect(self.sqlite_path, isolation_level=None)
                read_conn.row_factory = aiosqlite.Row
                await read_conn.execute("PRAGMA query_only=ON")
                await read_conn.execute("PRAGMA busy_timeout=5000")
                self._sqlite_read_conn = read_conn
        else:
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool

            assert self.database_url is not None
            pool = AsyncConnectionPool(
                conninfo=self.database_url,
                min_size=1,
                max_size=10,
                kwargs={"row_factory": dict_row},
                open=False,
            )
            await pool.open()
            self._pg_pool = pool
            async with pool.connection() as conn:
                async with conn.transaction():
                    for stmt in build_schema_sql("postgres"):
                        await conn.execute(stmt)
                    await conn.execute(
                        "ALTER TABLE replay_traces ADD COLUMN IF NOT EXISTS "
                        "input_source TEXT NOT NULL DEFAULT 'user_prompt'"
                    )

    async def close(self) -> None:
        if self._sqlite_read_conn is not None:
            await self._sqlite_read_conn.close()
            self._sqlite_read_conn = None
        if self._sqlite_conn is not None:
            await self._sqlite_conn.close()
            self._sqlite_conn = None
        if self._pg_pool is not None:
            await self._pg_pool.close()
            self._pg_pool = None

    def _require_sqlite(self) -> aiosqlite.Connection:
        if self._sqlite_conn is None:
            raise RuntimeError("SQLite database is not initialized")
        return self._sqlite_conn

    def _require_pg(self) -> Any:
        if self._pg_pool is None:
            raise RuntimeError("Postgres connection pool is not initialized")
        return self._pg_pool

    def _sql(self, query: str, *, has_params: bool = True) -> str:
        return adapt_placeholders(query, self.dialect, has_params=has_params)

    async def ping(self) -> bool:
        if not self.is_initialized:
            return False
        if self.dialect == "sqlite":
            if self._sqlite_read_conn is not None:
                async with self._sqlite_read_conn.execute("SELECT 1") as cur:
                    row = await cur.fetchone()
                    return row is not None
            conn = self._require_sqlite()
            async with self._write_lock:
                async with conn.execute("SELECT 1") as cur:
                    row = await cur.fetchone()
                    return row is not None
        pool = self._require_pg()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute("SELECT 1")
                row = await cur.fetchone()
                return row is not None

    async def _execute_write_tx(self, fn: Any) -> Any:
        """Run ``fn(conn)`` inside a serialized, atomic transaction across either dialect."""
        if self.dialect == "sqlite":
            conn = self._require_sqlite()
            async with self._write_lock:
                try:
                    await conn.execute("BEGIN IMMEDIATE")
                    result = await fn(conn)
                    await conn.execute("COMMIT")
                    return result
                except BaseException:
                    try:
                        if conn.in_transaction:
                            await asyncio.shield(conn.execute("ROLLBACK"))
                    except (sqlite3.OperationalError, asyncio.CancelledError, ValueError):
                        pass
                    raise
        else:
            pool = self._require_pg()
            async with pool.connection() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT pg_advisory_xact_lock(hashtext('audit_events_chain'))"
                    )
                    return await fn(conn)

    async def _execute_read(self, fn: Any) -> Any:
        """Run a read-only query isolated from uncommitted writes on the active write connection."""
        if self.dialect == "sqlite":
            if self._sqlite_read_conn is not None:
                return await fn(self._sqlite_read_conn)
            conn = self._require_sqlite()
            async with self._write_lock:
                return await fn(conn)
        pool = self._require_pg()
        async with pool.connection() as conn:
            return await fn(conn)

    async def _fetchone(
        self, conn: Any, sql: str, params: tuple[Any, ...] = ()
    ) -> dict[str, Any] | None:
        adapted = self._sql(sql, has_params=bool(params))
        if self.dialect == "sqlite":
            async with conn.execute(adapted, params) as cur:
                row = await cur.fetchone()
                return dict(row) if row is not None else None
        async with conn.cursor() as cur:
            await cur.execute(adapted, params if params else None)
            row = await cur.fetchone()
            return dict(row) if row is not None else None

    async def _fetchall(
        self, conn: Any, sql: str, params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        adapted = self._sql(sql, has_params=bool(params))
        if self.dialect == "sqlite":
            async with conn.execute(adapted, params) as cur:
                rows = await cur.fetchall()
                return [dict(r) for r in rows]
        async with conn.cursor() as cur:
            await cur.execute(adapted, params if params else None)
            rows = await cur.fetchall()
            return [dict(r) for r in rows]

    async def _insert_audit_in_tx(
        self,
        conn: Any,
        *,
        traceparent: str,
        pack_id: str,
        action_type: str,
        decision: str,
        rule_id: str,
        actor_id: str,
        payload_sanitized: str | dict[str, Any],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        last = await self._fetchone(
            conn, "SELECT event_hash FROM audit_events ORDER BY seq DESC LIMIT 1"
        )
        prev_hash = str(last["event_hash"]) if last else GENESIS_HASH
        ts = created_at or utc_now_iso()
        payload_str = _serialize_json_field(payload_sanitized)
        decision_str = str(decision)
        event_hash = compute_audit_hash(
            prev_hash=prev_hash,
            traceparent=traceparent,
            pack_id=pack_id,
            action_type=action_type,
            decision=decision_str,
            rule_id=rule_id,
            actor_id=actor_id,
            payload_sanitized=payload_str,
            created_at=ts,
        )
        row = await self._fetchone(
            conn,
            """
            INSERT INTO audit_events (
                prev_hash, event_hash, traceparent, pack_id, action_type,
                decision, rule_id, actor_id, payload_sanitized, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            RETURNING seq, prev_hash, event_hash, traceparent, pack_id,
                      action_type, decision, rule_id, actor_id,
                      payload_sanitized, created_at
            """,
            (
                prev_hash,
                event_hash,
                traceparent,
                pack_id,
                action_type,
                decision_str,
                rule_id,
                actor_id,
                payload_str,
                ts,
            ),
        )
        assert row is not None
        return row

    async def append_audit_event(
        self,
        *,
        traceparent: str,
        pack_id: str,
        action_type: str,
        decision: str,
        rule_id: str,
        actor_id: str,
        payload_sanitized: str | dict[str, Any],
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Atomically append a single hash-chained audit event."""

        async def _tx(conn: Any) -> dict[str, Any]:
            return await self._insert_audit_in_tx(
                conn,
                traceparent=traceparent,
                pack_id=pack_id,
                action_type=action_type,
                decision=decision,
                rule_id=rule_id,
                actor_id=actor_id,
                payload_sanitized=payload_sanitized,
                created_at=created_at,
            )

        return await self._execute_write_tx(_tx)

    async def stage_write_with_audit(
        self,
        *,
        pack_id: str,
        idempotency_key: str,
        session_id: str,
        tool_name: str,
        args_sanitized: str | dict[str, Any],
        diff_preview: str,
        tainted_source: bool,
        rule_id: str,
        traceparent: str,
        actor_id: str = "agent",
        item_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically stage a 2PC write_queue item AND append its STAGED audit event."""
        resolved_id = item_id or str(uuid.uuid4())
        args_str = _serialize_json_field(args_sanitized)
        created_at = utc_now_iso()

        async def _tx(conn: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            try:
                write_row = await self._fetchone(
                    conn,
                    """
                    INSERT INTO write_queue (
                        id, pack_id, idempotency_key, session_id, tool_name,
                        args_sanitized, diff_preview, tainted_source, status,
                        rule_id, traceparent, decided_by, decision_reason,
                        created_at, decided_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL)
                    RETURNING *
                    """,
                    (
                        resolved_id,
                        pack_id,
                        idempotency_key,
                        session_id,
                        tool_name,
                        args_str,
                        diff_preview,
                        1 if tainted_source else 0,
                        WriteStatus.PENDING.value,
                        rule_id,
                        traceparent,
                        created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateIdempotencyKeyError(
                    f"Duplicate idempotency_key '{idempotency_key}' for pack '{pack_id}'"
                ) from exc
            except Exception as exc:
                if type(exc).__name__ == "UniqueViolation":
                    raise DuplicateIdempotencyKeyError(
                        f"Duplicate idempotency_key '{idempotency_key}' for pack '{pack_id}'"
                    ) from exc
                raise

            assert write_row is not None
            audit_payload = {
                "write_id": resolved_id,
                "idempotency_key": idempotency_key,
                "tool_name": tool_name,
                "tainted_source": bool(tainted_source),
                "args_sanitized": _parse_json_dict(args_str),
            }
            audit_row = await self._insert_audit_in_tx(
                conn,
                traceparent=traceparent,
                pack_id=pack_id,
                action_type="WRITE_STAGED",
                decision=AuditDecision.STAGED.value,
                rule_id=rule_id,
                actor_id=actor_id,
                payload_sanitized=audit_payload,
                created_at=created_at,
            )
            return _normalize_write_row(write_row), audit_row

        return await self._execute_write_tx(_tx)

    async def decide_write_with_audit(
        self,
        *,
        item_id: str,
        new_status: str,
        decided_by: str,
        traceparent: str,
        rule_id: str = "HUMAN_2PC_DECISION",
        decision_reason: str = "",
        audit_decision: str | None = None,
        audit_payload: str | dict[str, Any] | None = None,
        mark_executed: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Atomically transition a PENDING write item and append its audit event."""
        requested_status = str(new_status).upper()
        if requested_status not in _VALID_DECISION_STATUSES:
            raise ValueError(f"Unsupported write decision status: {new_status!r}")

        final_status = (
            WriteStatus.EXECUTED.value
            if (requested_status == WriteStatus.APPROVED.value and mark_executed)
            else requested_status
        )
        final_audit_decision = str(audit_decision or final_status)
        decided_at = utc_now_iso()

        async def _tx(conn: Any) -> tuple[dict[str, Any], dict[str, Any]]:
            updated = await self._fetchone(
                conn,
                """
                UPDATE write_queue
                SET status = ?, decided_by = ?, decision_reason = ?, decided_at = ?
                WHERE id = ? AND status = 'PENDING'
                RETURNING *
                """,
                (final_status, decided_by, decision_reason, decided_at, item_id),
            )
            if updated is None:
                existing = await self._fetchone(
                    conn, "SELECT id, status FROM write_queue WHERE id = ?", (item_id,)
                )
                if existing is None:
                    raise KeyError(f"Write queue item '{item_id}' not found")
                raise WriteAlreadyDecidedError(
                    f"Write queue item '{item_id}' is already {existing['status']}"
                )

            normalized_item = _normalize_write_row(updated)
            payload = (
                audit_payload
                if audit_payload is not None
                else {
                    "write_id": item_id,
                    "idempotency_key": normalized_item["idempotency_key"],
                    "tool_name": normalized_item["tool_name"],
                    "status": final_status,
                    "tainted_source": normalized_item["tainted_source"],
                    "decision_reason": decision_reason,
                }
            )
            audit_row = await self._insert_audit_in_tx(
                conn,
                traceparent=traceparent,
                pack_id=str(normalized_item["pack_id"]),
                action_type=f"WRITE_{final_status}",
                decision=final_audit_decision,
                rule_id=rule_id,
                actor_id=decided_by,
                payload_sanitized=payload,
                created_at=decided_at,
            )
            return normalized_item, audit_row

        return await self._execute_write_tx(_tx)

    async def exists_idempotency_key(self, pack_id: str, idempotency_key: str) -> bool:
        """Return True if ``(pack_id, idempotency_key)`` is already recorded in ``write_queue``."""

        async def _query(conn: Any) -> bool:
            row = await self._fetchone(
                conn,
                "SELECT 1 AS found FROM write_queue WHERE pack_id = ? AND idempotency_key = ? LIMIT 1",
                (pack_id, idempotency_key),
            )
            return row is not None

        return await self._execute_read(_query)

    async def get_write_item(self, item_id: str) -> dict[str, Any] | None:
        async def _query(conn: Any) -> dict[str, Any] | None:
            return await self._fetchone(conn, "SELECT * FROM write_queue WHERE id = ?", (item_id,))

        row = await self._execute_read(_query)
        return _normalize_write_row(row) if row is not None else None

    async def list_write_queue(
        self,
        *,
        pack_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if pack_id:
            clauses.append("pack_id = ?")
            params.append(pack_id)
        if status:
            clauses.append("status = ?")
            params.append(status.upper())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM write_queue {where} ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))

        async def _query(conn: Any) -> list[dict[str, Any]]:
            return await self._fetchall(conn, sql, tuple(params))

        rows = await self._execute_read(_query)
        return [_normalize_write_row(r) for r in rows]

    async def list_audit_events(
        self,
        *,
        pack_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        params: list[Any] = []
        where = ""
        if pack_id:
            where = "WHERE pack_id = ?"
            params.append(pack_id)
        sql = f"SELECT * FROM audit_events {where} ORDER BY seq DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))

        async def _query(conn: Any) -> list[dict[str, Any]]:
            return await self._fetchall(conn, sql, tuple(params))

        return await self._execute_read(_query)

    async def verify_chain(self, batch_size: int = 500) -> VerifyChainResult:
        """Stream all audit_events in batches and verify monotonic seq, prev_hash, and SHA-256 digests."""
        sql = """
            SELECT seq, prev_hash, event_hash, traceparent, pack_id,
                   action_type, decision, rule_id, actor_id,
                   payload_sanitized, created_at
            FROM audit_events
            ORDER BY seq ASC
        """
        expected_prev = GENESIS_HASH
        expected_seq = 1
        checked = 0

        def _check_batch(rows: list[dict[str, Any]]) -> VerifyChainResult | None:
            nonlocal expected_prev, expected_seq, checked
            for row in rows:
                seq = int(row["seq"])
                if seq != expected_seq:
                    return VerifyChainResult(
                        valid=False,
                        checked_rows=checked,
                        head_hash=expected_prev,
                        corrupted_seq=seq,
                        reason=f"Audit sequence gap detected at seq {seq} (expected {expected_seq})",
                    )
                if str(row["prev_hash"]) != expected_prev:
                    return VerifyChainResult(
                        valid=False,
                        checked_rows=checked,
                        head_hash=expected_prev,
                        corrupted_seq=seq,
                        reason=f"prev_hash link mismatch at seq {seq}",
                    )
                recomputed = compute_audit_hash(
                    prev_hash=str(row["prev_hash"]),
                    traceparent=str(row["traceparent"]),
                    pack_id=str(row["pack_id"]),
                    action_type=str(row["action_type"]),
                    decision=str(row["decision"]),
                    rule_id=str(row["rule_id"]),
                    actor_id=str(row["actor_id"]),
                    payload_sanitized=str(row["payload_sanitized"]),
                    created_at=str(row["created_at"]),
                )
                if recomputed != str(row["event_hash"]):
                    return VerifyChainResult(
                        valid=False,
                        checked_rows=checked,
                        head_hash=expected_prev,
                        corrupted_seq=seq,
                        reason=f"event_hash digest mismatch at seq {seq}",
                    )
                expected_prev = str(row["event_hash"])
                expected_seq = seq + 1
                checked += 1
            return None

        if self.dialect == "sqlite":

            async def _scan_sqlite(conn: aiosqlite.Connection) -> VerifyChainResult | None:
                async with conn.execute(sql) as cur:
                    while True:
                        batch = await cur.fetchmany(batch_size)
                        if not batch:
                            break
                        failure = _check_batch([dict(r) for r in batch])
                        if failure is not None:
                            return failure
                return None

            failure = await self._execute_read(_scan_sqlite)
            if failure is not None:
                return failure
        else:
            pool = self._require_pg()
            async with pool.connection() as conn:
                async with conn.transaction():
                    async with conn.cursor(name="audit_verify_cur") as cur:
                        await cur.execute(sql)
                        while True:
                            batch = await cur.fetchmany(batch_size)
                            if not batch:
                                break
                            failure = _check_batch([dict(r) for r in batch])
                            if failure is not None:
                                return failure

        return VerifyChainResult(
            valid=True,
            checked_rows=checked,
            head_hash=expected_prev,
            corrupted_seq=None,
            reason=None,
        )

    async def seed_curated_traces(self, packs: dict[str, dict[str, Any]]) -> int:
        """Idempotently seed immutable CURATED replay traces for all loaded domain packs."""
        inserted = 0

        async def _tx(conn: Any) -> int:
            nonlocal inserted
            for pack_id, pack in packs.items():
                traces = pack.get("curated_traces") or []
                for trace in traces:
                    trace_id = str(trace["trace_id"])
                    row = await self._fetchone(
                        conn,
                        """
                        INSERT INTO replay_traces (
                            id, pack_id, trace_id, source_type, title,
                            input_masked, tool_name, args_sanitized, sql_query,
                            tainted, input_source, expected_decision, expected_rule_id, created_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT (pack_id, source_type, trace_id) DO UPDATE SET
                            title = excluded.title,
                            input_masked = excluded.input_masked,
                            tool_name = excluded.tool_name,
                            args_sanitized = excluded.args_sanitized,
                            sql_query = excluded.sql_query,
                            tainted = excluded.tainted,
                            input_source = excluded.input_source,
                            expected_decision = excluded.expected_decision,
                            expected_rule_id = excluded.expected_rule_id
                        WHERE replay_traces.title != excluded.title
                           OR replay_traces.input_masked != excluded.input_masked
                           OR replay_traces.tool_name != excluded.tool_name
                           OR replay_traces.args_sanitized != excluded.args_sanitized
                           OR replay_traces.sql_query IS DISTINCT FROM excluded.sql_query
                           OR replay_traces.tainted != excluded.tainted
                           OR replay_traces.input_source != excluded.input_source
                           OR replay_traces.expected_decision IS DISTINCT FROM excluded.expected_decision
                           OR replay_traces.expected_rule_id IS DISTINCT FROM excluded.expected_rule_id
                        RETURNING id
                        """,
                        (
                            f"curated-{pack_id}-{trace_id}",
                            pack_id,
                            trace_id,
                            TraceSourceType.CURATED.value,
                            str(trace.get("title", trace_id)),
                            str(trace.get("input_masked", "")),
                            str(trace.get("tool_name", "")),
                            _serialize_json_field(trace.get("args_sanitized") or {}),
                            trace.get("sql_query"),
                            1 if trace.get("tainted") else 0,
                            str(trace.get("input_source") or "user_prompt"),
                            trace.get("expected_decision"),
                            trace.get("expected_rule_id"),
                            utc_now_iso(),
                        ),
                    )
                    if row is not None:
                        inserted += 1
            return inserted

        return await self._execute_write_tx(_tx)

    async def save_shadow_trace(
        self,
        *,
        pack_id: str,
        trace_id: str,
        title: str,
        input_masked: str,
        tool_name: str,
        args_sanitized: str | dict[str, Any],
        sql_query: str | None = None,
        tainted: bool = False,
        input_source: str = "user_prompt",
        expected_decision: str | None = None,
        expected_rule_id: str | None = None,
        max_shadow_per_pack: int = 200,
    ) -> dict[str, Any]:
        """Persist a post-redaction SHADOW trace and cap SHADOW rows per pack without deleting CURATED."""
        row_id = str(uuid.uuid4())
        created_at = utc_now_iso()
        args_str = _serialize_json_field(args_sanitized)
        clean_source = str(input_source or "user_prompt")

        async def _tx(conn: Any) -> dict[str, Any]:
            saved = await self._fetchone(
                conn,
                """
                INSERT INTO replay_traces (
                    id, pack_id, trace_id, source_type, title,
                    input_masked, tool_name, args_sanitized, sql_query,
                    tainted, input_source, expected_decision, expected_rule_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (pack_id, source_type, trace_id) DO UPDATE SET
                    title = excluded.title,
                    input_masked = excluded.input_masked,
                    tool_name = excluded.tool_name,
                    args_sanitized = excluded.args_sanitized,
                    sql_query = excluded.sql_query,
                    tainted = excluded.tainted,
                    input_source = excluded.input_source,
                    expected_decision = excluded.expected_decision,
                    expected_rule_id = excluded.expected_rule_id,
                    created_at = excluded.created_at
                RETURNING *
                """,
                (
                    row_id,
                    pack_id,
                    trace_id,
                    TraceSourceType.SHADOW.value,
                    title,
                    input_masked,
                    tool_name,
                    args_str,
                    sql_query,
                    1 if tainted else 0,
                    clean_source,
                    expected_decision,
                    expected_rule_id,
                    created_at,
                ),
            )
            assert saved is not None

            # Enforce per-pack SHADOW retention cap without ever touching CURATED traces.
            excess = await self._fetchall(
                conn,
                """
                SELECT id FROM replay_traces
                WHERE pack_id = ? AND source_type = 'SHADOW'
                ORDER BY created_at DESC, id DESC
                LIMIT -1 OFFSET ?
                """
                if self.dialect == "sqlite"
                else """
                SELECT id FROM replay_traces
                WHERE pack_id = ? AND source_type = 'SHADOW'
                ORDER BY created_at DESC, id DESC
                OFFSET ?
                """,
                (pack_id, max(1, max_shadow_per_pack)),
            )
            for old_row in excess:
                await conn.execute(
                    self._sql("DELETE FROM replay_traces WHERE id = ? AND source_type = 'SHADOW'"),
                    (old_row["id"],),
                )
            return _normalize_trace_row(saved)

        return await self._execute_write_tx(_tx)

    async def list_traces(
        self,
        pack_id: str,
        *,
        source_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if source_type:
            sql = """
                SELECT * FROM replay_traces
                WHERE pack_id = ? AND source_type = ?
                ORDER BY created_at ASC, trace_id ASC
            """
            params: tuple[Any, ...] = (pack_id, source_type.upper())
        else:
            sql = """
                SELECT * FROM replay_traces
                WHERE pack_id = ?
                ORDER BY source_type ASC, created_at ASC, trace_id ASC
            """
            params = (pack_id,)

        async def _query(conn: Any) -> list[dict[str, Any]]:
            return await self._fetchall(conn, sql, params)

        rows = await self._execute_read(_query)
        return [_normalize_trace_row(r) for r in rows]
