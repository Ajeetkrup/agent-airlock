"""Ephemeral RAM-only PII Vault with 64-bit HMAC tokens, literal-token escaping, and bounded LRU/TTL."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

_LITERAL_TOKEN_RE = re.compile(r"<([A-Z0-9_]+_[0-9a-fA-F]{4,32})>")
_VAULT_TOKEN_RE = re.compile(r"<([A-Z0-9_]+_[0-9a-f]{16})>")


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
    def mark_session_tainted(self, session_id: str) -> None: ...
    def is_session_tainted(self, session_id: str) -> bool: ...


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

    @staticmethod
    def _hash_session_id(session_id: str) -> str:
        return hashlib.sha256(session_id.encode("utf-8")).hexdigest()

    def _record_expired_locked(self, session_id: str) -> None:
        digest = self._hash_session_id(session_id)
        self._expired_session_hashes[digest] = time.monotonic()
        self._expired_session_hashes.move_to_end(digest)
        while len(self._expired_session_hashes) > self._max_expired_history:
            self._expired_session_hashes.popitem(last=False)

    def _prune_expired_locked(self) -> None:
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

    def _get_live_session_locked(self, session_id: str) -> _VaultSession:
        self._prune_expired_locked()
        if not session_id:
            raise VaultSessionError("Missing PII Vault session ID")
        session = self._sessions.get(session_id)
        if session is not None:
            self._sessions.move_to_end(session_id)
            return session
        if self._hash_session_id(session_id) in self._expired_session_hashes:
            raise VaultExpiredError("PII Vault session has expired or been evicted")
        raise VaultSessionError("Unminted or unknown PII Vault session")

    def mint_session(self) -> str:
        """Mint a new high-entropy server-side PII Vault session."""
        with self._lock:
            self._prune_expired_locked()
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
                stale_mcp = [
                    mcp_id
                    for mcp_id, bound_sid in self._mcp_bindings.items()
                    if bound_sid == evicted_id
                ]
                for mcp_id in stale_mcp:
                    self._mcp_bindings.pop(mcp_id, None)
            return session_id

    def bind_mcp_session(self, mcp_session_id: str) -> str:
        """Bind an MCP session identifier to a server-minted PII Vault session."""
        if not mcp_session_id or not mcp_session_id.strip():
            raise VaultSessionError("MCP session ID cannot be empty")
        key = mcp_session_id.strip()
        with self._lock:
            self._prune_expired_locked()
            existing = self._mcp_bindings.get(key)
            if existing and existing in self._sessions:
                self._mcp_bindings.move_to_end(key)
                self._sessions.move_to_end(existing)
                return existing
            new_sid = self.mint_session()
            self._mcp_bindings[key] = new_sid
            self._mcp_bindings.move_to_end(key)
            while len(self._mcp_bindings) > self.max_sessions * 2:
                self._mcp_bindings.popitem(last=False)
            return new_sid

    def has_session(self, session_id: str) -> bool:
        if not session_id:
            return False
        with self._lock:
            self._prune_expired_locked()
            return session_id in self._sessions

    def is_expired_session(self, session_id: str) -> bool:
        if not session_id:
            return False
        with self._lock:
            self._prune_expired_locked()
            if session_id in self._sessions:
                return False
            return self._hash_session_id(session_id) in self._expired_session_hashes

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

    def mark_session_tainted(self, session_id: str) -> None:
        """Mark a live PII Vault session as tainted (automatically expires with session TTL)."""
        with self._lock:
            session = self._get_live_session_locked(session_id)
            session.tainted = True

    def is_session_tainted(self, session_id: str) -> bool:
        """Return True if ``session_id`` is live and marked tainted; False otherwise."""
        if not session_id:
            return False
        with self._lock:
            self._prune_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                return False
            self._sessions.move_to_end(session_id)
            return session.tainted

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

        with self._lock:
            session = self._get_live_session_locked(session_id)
            value_key = (clean_type, normalized)
            existing_token = session.value_key_to_token.get(value_key)
            if existing_token and existing_token in session.token_to_entry:
                entry = session.token_to_entry[existing_token]
                if suppressed:
                    entry.suppressed = True
                session.token_to_entry.move_to_end(existing_token)
                return existing_token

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
                _, evicted = session.token_to_entry.popitem(last=False)
                session.value_key_to_token.pop(
                    (evicted.entity_type, evicted.normalized_value), None
                )

            session.token_to_entry[candidate] = _VaultEntry(
                token=candidate,
                entity_type=clean_type,
                raw_value=raw_value,
                normalized_value=normalized,
                suppressed=suppressed,
            )
            session.value_key_to_token[value_key] = candidate
            return candidate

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
        with self._lock:
            session = self._get_live_session_locked(session_id)

            if role == "viewer":
                if require_live_tokens:
                    for match in _VAULT_TOKEN_RE.finditer(text):
                        if match.group(0) not in session.token_to_entry:
                            raise VaultExpiredError(
                                f"Token {match.group(0)} is no longer live in PII Vault"
                            )
                return text

            if role != "authorized_reviewer":
                raise VaultSessionError(f"Unsupported detokenization role: {role!r}")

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

            return _VAULT_TOKEN_RE.sub(_replace, text)

    def active_session_count(self) -> int:
        with self._lock:
            self._prune_expired_locked()
            return len(self._sessions)
