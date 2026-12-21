"""Ephemeral RAM-only PII Vault with 64-bit HMAC tokens, literal-token escaping, and bounded LRU/TTL."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

_LITERAL_TOKEN_RE = re.compile(r"<([A-Z0-9_]+_[0-9a-fA-F]{4,32})>")
_VAULT_TOKEN_RE = re.compile(r"<([A-Z0-9_]+_[0-9a-f]{16})>")
_MAX_TAINT_HISTORY_PER_SESSION = 20


class VaultSessionError(Exception):
    """Raised when a caller attempts to access an unminted or invalid PII Vault session."""


class VaultExpiredError(Exception):
    """Raised when a previously minted PII Vault session or token has expired or been evicted."""


@dataclass
class _VaultEntry:
    token: str
    entity_type: str
    raw_value: str
    normalized_value: str
    suppressed: bool


@dataclass
class _VaultSession:
    session_id: str
    secret: bytes
    created_at: float
    expires_at: float
    token_to_entry: OrderedDict[str, _VaultEntry]
    value_key_to_token: dict[tuple[str, str], str]
    tainted: bool = False
    taint_history: list[dict[str, Any]] = field(default_factory=list)


@runtime_checkable
class PiiVaultProtocol(Protocol):
    def mint_session(self) -> str: ...
    def bind_mcp_session(self, mcp_session_id: str) -> str: ...
    def has_session(self, session_id: str) -> bool: ...
    def is_expired_session(self, session_id: str) -> bool: ...
    def escape_literal_tokens(self, text: str) -> tuple[str, int]: ...
    def tokenize(
        self,
        session_id: str,
        entity_type: str,
        raw_value: str,
        suppressed: bool = False,
    ) -> str: ...
    def detokenize(
        self,
        session_id: str,
        text: str,
        role: Literal["viewer", "authorized_reviewer"],
        allowed_types: set[str] | None = None,
        require_live_tokens: bool = False,
    ) -> str: ...
    def expire_session(self, session_id: str) -> None: ...
    def mark_session_tainted(
        self,
        session_id: str,
        *,
        reasons: list[dict[str, Any]] | None = None,
        request_key: str | None = None,
    ) -> None: ...
    def is_session_tainted(self, session_id: str) -> bool: ...
    def get_session_taint_history(self, session_id: str) -> list[dict[str, Any]]: ...
    def session_remaining_ttl(self, session_id: str) -> float | None: ...
    def register_eviction_callback(self, callback: Callable[[str], None]) -> None: ...


class InMemoryPiiVault:
    """Thread-safe RAM-only PII Vault enforcing server-minted sessions, LRU bounds, and TTL."""

    def __init__(
        self,
        *,
        max_sessions: int = 500,
        max_entries_per_session: int = 500,
        ttl_seconds: int = 900,
        max_expired_history: int = 2_000,
    ) -> None:
        self.max_sessions = max(1, max_sessions)
        self.max_entries_per_session = max(1, max_entries_per_session)
        self.ttl_seconds = max(1, ttl_seconds)
        self._max_expired_history = max(16, max_expired_history)
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _VaultSession] = OrderedDict()
        self._mcp_bindings: OrderedDict[str, str] = OrderedDict()
        self._expired_session_hashes: OrderedDict[str, float] = OrderedDict()
        self._eviction_callbacks: list[Callable[[str], None]] = []

    @staticmethod
    def _hash_session_id(session_id: str) -> str:
        return hashlib.sha256(session_id.encode("utf-8")).hexdigest()

    def _record_expired_locked(self, session_id: str) -> None:
        digest = self._hash_session_id(session_id)
        self._expired_session_hashes[digest] = time.monotonic()
        self._expired_session_hashes.move_to_end(digest)
        while len(self._expired_session_hashes) > self._max_expired_history:
            self._expired_session_hashes.popitem(last=False)

    def register_eviction_callback(self, callback: Callable[[str], None]) -> None:
        """Register a callback ``cb(session_id)`` invoked whenever a session expires or is evicted."""
        with self._lock:
            if callback not in self._eviction_callbacks:
                self._eviction_callbacks.append(callback)

    def _notify_evicted(self, evicted_ids: list[str]) -> None:
        if not evicted_ids:
            return
        with self._lock:
            callbacks = list(self._eviction_callbacks)
        for sid in evicted_ids:
            for cb in callbacks:
                try:
                    cb(sid)
                except Exception:
                    pass

    def _prune_expired_locked(self) -> list[str]:
        now = time.monotonic()
        expired_ids = [
            sid for sid, sess in self._sessions.items() if now >= sess.expires_at
        ]
        for sid in expired_ids:
            self._sessions.pop(sid, None)
            self._record_expired_locked(sid)
        if expired_ids:
            expired_set = set(expired_ids)
            stale_mcp = [
                mcp_id for mcp_id, sid in self._mcp_bindings.items() if sid in expired_set
            ]
            for mcp_id in stale_mcp:
                self._mcp_bindings.pop(mcp_id, None)
        return expired_ids

    def _get_live_session_locked(self, session_id: str) -> tuple[_VaultSession, list[str]]:
        evicted = self._prune_expired_locked()
        if not session_id:
            return self._raise_with_notify(VaultSessionError("Missing PII Vault session ID"), evicted)
        session = self._sessions.get(session_id)
        if session is not None:
            self._sessions.move_to_end(session_id)
            return session, evicted
        if self._hash_session_id(session_id) in self._expired_session_hashes:
            return self._raise_with_notify(
                VaultExpiredError("PII Vault session has expired or been evicted"), evicted
            )
        return self._raise_with_notify(
            VaultSessionError("Unminted or unknown PII Vault session"), evicted
        )

    def _raise_with_notify(self, exc: Exception, evicted: list[str]) -> _VaultSession:
        # Store pending notifications for outer callers via exception attribute if needed.
        if evicted:
            exc._evicted_sessions = evicted  # type: ignore[attr-defined]
        raise exc

    def mint_session(self) -> str:
        """Mint a new high-entropy server-side PII Vault session."""
        evicted: list[str] = []
        with self._lock:
            evicted.extend(self._prune_expired_locked())
            session_id = secrets.token_urlsafe(32)
            now = time.monotonic()
            self._sessions[session_id] = _VaultSession(
                session_id=session_id,
                secret=secrets.token_bytes(32),
                created_at=now,
                expires_at=now + self.ttl_seconds,
                token_to_entry=OrderedDict(),
                value_key_to_token={},
            )
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > self.max_sessions:
                evicted_id, _ = self._sessions.popitem(last=False)
                self._record_expired_locked(evicted_id)
                evicted.append(evicted_id)
                stale_mcp = [
                    mcp_id
                    for mcp_id, bound_sid in self._mcp_bindings.items()
                    if bound_sid == evicted_id
                ]
                for mcp_id in stale_mcp:
                    self._mcp_bindings.pop(mcp_id, None)
        self._notify_evicted(evicted)
        return session_id

    def bind_mcp_session(self, mcp_session_id: str) -> str:
        """Bind an MCP session identifier to a server-minted PII Vault session."""
        if not mcp_session_id or not mcp_session_id.strip():
            raise VaultSessionError("MCP session ID cannot be empty")
        key = mcp_session_id.strip()
        evicted: list[str] = []
        with self._lock:
            evicted.extend(self._prune_expired_locked())
            existing = self._mcp_bindings.get(key)
            if existing and existing in self._sessions:
                self._mcp_bindings.move_to_end(key)
                self._sessions.move_to_end(existing)
                result_sid = existing
            else:
                new_sid = secrets.token_urlsafe(32)
                now = time.monotonic()
                self._sessions[new_sid] = _VaultSession(
                    session_id=new_sid,
                    secret=secrets.token_bytes(32),
                    created_at=now,
                    expires_at=now + self.ttl_seconds,
                    token_to_entry=OrderedDict(),
                    value_key_to_token={},
                )
                self._sessions.move_to_end(new_sid)
                while len(self._sessions) > self.max_sessions:
                    evicted_id, _ = self._sessions.popitem(last=False)
                    self._record_expired_locked(evicted_id)
                    evicted.append(evicted_id)
                    stale_mcp = [
                        mcp_id
                        for mcp_id, bound_sid in self._mcp_bindings.items()
                        if bound_sid == evicted_id
                    ]
                    for mcp_id in stale_mcp:
                        self._mcp_bindings.pop(mcp_id, None)
                self._mcp_bindings[key] = new_sid
                self._mcp_bindings.move_to_end(key)
                while len(self._mcp_bindings) > self.max_sessions * 2:
                    self._mcp_bindings.popitem(last=False)
                result_sid = new_sid
        self._notify_evicted(evicted)
        return result_sid

    def has_session(self, session_id: str) -> bool:
        if not session_id:
            return False
        with self._lock:
            evicted = self._prune_expired_locked()
            present = session_id in self._sessions
        self._notify_evicted(evicted)
        return present

    def is_expired_session(self, session_id: str) -> bool:
        if not session_id:
            return False
        with self._lock:
            evicted = self._prune_expired_locked()
            if session_id in self._sessions:
                expired = False
            else:
                expired = self._hash_session_id(session_id) in self._expired_session_hashes
        self._notify_evicted(evicted)
        return expired

    def session_remaining_ttl(self, session_id: str) -> float | None:
        """Return remaining TTL in seconds for a live session, or None if absent/expired."""
        if not session_id:
            return None
        with self._lock:
            evicted = self._prune_expired_locked()
            session = self._sessions.get(session_id)
            remaining = max(0.0, session.expires_at - time.monotonic()) if session is not None else None
        self._notify_evicted(evicted)
        return remaining

    def expire_session(self, session_id: str) -> None:
        """Explicitly expire a session (useful for rotation and deterministic expiry tests)."""
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id, None)
            self._record_expired_locked(session_id)
            stale_mcp = [
                mcp_id for mcp_id, bound_sid in self._mcp_bindings.items() if bound_sid == session_id
            ]
            for mcp_id in stale_mcp:
                self._mcp_bindings.pop(mcp_id, None)
        self._notify_evicted([session_id])

    @staticmethod
    def _sanitize_taint_reason(
        reason: dict[str, Any],
        *,
        request_key: str | None = None,
    ) -> dict[str, Any]:
        """Store strictly non-PII provenance metadata in RAM session taint history."""
        entry: dict[str, Any] = {
            "origin": str(reason.get("origin") or "manual_flag"),
            "code": str(reason.get("code") or "SESSION_TAINTED")[:64],
            "label": str(reason.get("label") or "Untrusted input")[:96],
            "detail": str(reason.get("detail") or "")[:240],
        }
        if reason.get("detector") is not None:
            entry["detector"] = str(reason["detector"])[:64]
        if reason.get("score") is not None:
            try:
                entry["score"] = round(float(reason["score"]), 4)
            except (TypeError, ValueError):
                pass
        if reason.get("input_source") is not None:
            entry["input_source"] = str(reason["input_source"])[:64]
        if request_key:
            entry["request_key"] = request_key
        return entry

    def mark_session_tainted(
        self,
        session_id: str,
        *,
        reasons: list[dict[str, Any]] | None = None,
        request_key: str | None = None,
    ) -> None:
        """Mark a live PII Vault session as tainted and record sanitized provenance (TTL-bound)."""
        clean_key = request_key.strip()[:128] if isinstance(request_key, str) and request_key.strip() else None
        evicted: list[str] = []
        try:
            with self._lock:
                session, evicted = self._get_live_session_locked(session_id)
                session.tainted = True
                raw_reasons = list(reasons or [])
                if not raw_reasons:
                    raw_reasons = [
                        {
                            "origin": "manual_flag",
                            "code": "MANUAL_UNTRUSTED_FLAG",
                            "label": "Manual flag",
                            "detail": "Marked untrusted manually via request flag.",
                        }
                    ]
                for item in raw_reasons:
                    if not isinstance(item, dict):
                        continue
                    sanitized = self._sanitize_taint_reason(item, request_key=clean_key)
                    if clean_key is not None and any(
                        existing.get("request_key") == clean_key
                        and existing.get("origin") == sanitized["origin"]
                        and existing.get("code") == sanitized["code"]
                        for existing in session.taint_history
                    ):
                        continue
                    session.taint_history.append(sanitized)
                if len(session.taint_history) > _MAX_TAINT_HISTORY_PER_SESSION:
                    session.taint_history = session.taint_history[-_MAX_TAINT_HISTORY_PER_SESSION:]
        except Exception as exc:
            evicted = getattr(exc, "_evicted_sessions", evicted)
            self._notify_evicted(evicted)
            raise
        self._notify_evicted(evicted)

    def get_session_taint_history(self, session_id: str) -> list[dict[str, Any]]:
        """Return a copy of sanitized taint provenance records for a live session."""
        if not session_id:
            return []
        with self._lock:
            evicted = self._prune_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                history: list[dict[str, Any]] = []
            else:
                self._sessions.move_to_end(session_id)
                history = [dict(entry) for entry in session.taint_history]
        self._notify_evicted(evicted)
        return history

    def is_session_tainted(self, session_id: str) -> bool:
        """Return True if ``session_id`` is live and marked tainted; False otherwise."""
        if not session_id:
            return False
        with self._lock:
            evicted = self._prune_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                tainted = False
            else:
                self._sessions.move_to_end(session_id)
                tainted = session.tainted
        self._notify_evicted(evicted)
        return tainted

    @staticmethod
    def escape_literal_tokens(text: str) -> tuple[str, int]:
        """Escape untrusted pre-existing token-like strings before masking to prevent smuggling."""
        return _LITERAL_TOKEN_RE.subn(r"[ESCAPED_TOKEN:\1]", text)

    def tokenize(
        self,
        session_id: str,
        entity_type: str,
        raw_value: str,
        suppressed: bool = False,
    ) -> str:
        """Store raw PII in RAM and return a deterministic 64-bit HMAC token ``<TYPE_hex16>``."""
        clean_type = re.sub(r"[^A-Z0-9_]", "_", entity_type.strip().upper()) or "PII"
        normalized = " ".join(raw_value.strip().split()).lower()

        evicted: list[str] = []
        try:
            with self._lock:
                session, evicted = self._get_live_session_locked(session_id)
                value_key = (clean_type, normalized)
                existing_token = session.value_key_to_token.get(value_key)
                if existing_token and existing_token in session.token_to_entry:
                    entry = session.token_to_entry[existing_token]
                    if suppressed:
                        entry.suppressed = True
                    session.token_to_entry.move_to_end(existing_token)
                    result_token = existing_token
                else:
                    base_msg = f"{clean_type}:{normalized}".encode()
                    attempt = 0
                    while True:
                        digest_input = base_msg if attempt == 0 else base_msg + f":{attempt}".encode()
                        hex16 = hmac.new(session.secret, digest_input, hashlib.sha256).hexdigest()[:16]
                        candidate = f"<{clean_type}_{hex16}>"
                        if candidate not in session.token_to_entry:
                            break
                        attempt += 1

                    while len(session.token_to_entry) >= self.max_entries_per_session:
                        _, evicted_entry = session.token_to_entry.popitem(last=False)
                        session.value_key_to_token.pop(
                            (evicted_entry.entity_type, evicted_entry.normalized_value), None
                        )

                    session.token_to_entry[candidate] = _VaultEntry(
                        token=candidate,
                        entity_type=clean_type,
                        raw_value=raw_value,
                        normalized_value=normalized,
                        suppressed=suppressed,
                    )
                    session.value_key_to_token[value_key] = candidate
                    result_token = candidate
        except Exception as exc:
            evicted = getattr(exc, "_evicted_sessions", evicted)
            self._notify_evicted(evicted)
            raise
        self._notify_evicted(evicted)
        return result_token

    def detokenize(
        self,
        session_id: str,
        text: str,
        role: Literal["viewer", "authorized_reviewer"],
        allowed_types: set[str] | None = None,
        require_live_tokens: bool = False,
    ) -> str:
        """Detokenize permitted non-suppressed tokens for authorized reviewers only.

        - ``viewer`` always receives masked text without revealing raw PII.
        - ``authorized_reviewer`` detokenizes only non-suppressed tokens whose
          ``entity_type`` is in ``allowed_types`` (fail-closed if ``allowed_types`` is None).
        - When ``require_live_tokens=True``, any ``<TYPE_hex16>`` token absent from the
          live session raises ``VaultExpiredError``.
        """
        evicted: list[str] = []
        try:
            with self._lock:
                session, evicted = self._get_live_session_locked(session_id)

                if role == "viewer":
                    if require_live_tokens:
                        for match in _VAULT_TOKEN_RE.finditer(text):
                            if match.group(0) not in session.token_to_entry:
                                raise VaultExpiredError(
                                    f"Token {match.group(0)} is no longer live in PII Vault"
                                )
                    result_text = text
                elif role != "authorized_reviewer":
                    raise VaultSessionError(f"Unsupported detokenization role: {role!r}")
                else:
                    normalized_allowed = (
                        {item.strip().upper() for item in allowed_types}
                        if allowed_types is not None
                        else set()
                    )

                    def _replace(match: re.Match[str]) -> str:
                        full_token = match.group(0)
                        entry = session.token_to_entry.get(full_token)
                        if entry is None:
                            if require_live_tokens:
                                raise VaultExpiredError(
                                    f"Token {full_token} is no longer live in PII Vault"
                                )
                            return full_token
                        session.token_to_entry.move_to_end(full_token)
                        if entry.suppressed or entry.entity_type not in normalized_allowed:
                            return full_token
                        return entry.raw_value

                    result_text = _VAULT_TOKEN_RE.sub(_replace, text)
        except Exception as exc:
            evicted = getattr(exc, "_evicted_sessions", evicted)
            self._notify_evicted(evicted)
            raise
        self._notify_evicted(evicted)
        return result_text

    def active_session_count(self) -> int:
        with self._lock:
            evicted = self._prune_expired_locked()
            count = len(self._sessions)
        self._notify_evicted(evicted)
        return count
