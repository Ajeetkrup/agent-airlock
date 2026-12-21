"""Pure ASGI edge middleware: W3C traceparent, BYOK header stripping, IP rate limiting, and body size enforcement."""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, MutableMapping
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

TRACEPARENT_ID: ContextVar[str] = ContextVar("TRACEPARENT_ID", default="")
BYOK_LLM_KEY: ContextVar[str | None] = ContextVar("BYOK_LLM_KEY", default=None)
BYOK_LLM_PROVIDER: ContextVar[str | None] = ContextVar("BYOK_LLM_PROVIDER", default=None)
BYOK_LLM_MODEL: ContextVar[str | None] = ContextVar("BYOK_LLM_MODEL", default=None)
CLIENT_IP: ContextVar[str] = ContextVar("CLIENT_IP", default="unknown")

_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_DEFAULT_MAX_UPLOAD_BYTES = 10_485_760  # 10 MiB
_LOG_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"(?i)(Bearer\s+)\S+"),
    re.compile(r"(?i)(x-(?:goog-api|api|llm)-key[=:\s]+)\S+"),
)


def _scrub_log_message(message: str, llm_key: str | None) -> str:
    cleaned = message
    if llm_key:
        cleaned = cleaned.replace(llm_key, "[REDACTED_SECRET]")
    for pattern in _LOG_SECRET_PATTERNS:
        if pattern.groups >= 1:
            cleaned = pattern.sub(r"\1[REDACTED_SECRET]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    return cleaned

ASGIApp = Callable[
    [
        MutableMapping[str, Any],
        Callable[[], Awaitable[MutableMapping[str, Any]]],
        Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ],
    Awaitable[None],
]


class _PayloadTooLarge(BaseException):
    """Internal control-flow signal subclassing BaseException so ``except Exception`` cannot swallow 413."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"Payload exceeds maximum allowed size of {max_bytes} bytes")
        self.max_bytes = max_bytes


def generate_traceparent() -> str:
    """Generate a W3C traceparent header: 00-<32hex>-<16hex>-01."""
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def normalize_traceparent(raw_value: str | None) -> str:
    """Validate an incoming W3C traceparent header or generate a fresh one."""
    if raw_value:
        candidate = raw_value.strip().lower()
        match = _TRACEPARENT_RE.match(candidate)
        if match:
            trace_id, parent_id, _ = match.groups()
            if trace_id != "0" * 32 and parent_id != "0" * 16:
                return candidate
    return generate_traceparent()


class BoundedIpRateLimiter:
    """Per-IP token-bucket rate limiter backed by a bounded OrderedDict LRU."""

    def __init__(
        self,
        *,
        max_keys: int = 10_000,
        capacity: float = 300.0,
        refill_per_sec: float = 50.0,
    ) -> None:
        self.max_keys = max(1, max_keys)
        self.capacity = max(1.0, capacity)
        self.refill_per_sec = max(0.0, refill_per_sec)
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()

    def allow(self, ip: str, cost: float = 1.0) -> tuple[bool, float]:
        """Consume ``cost`` tokens for ``ip``. Returns ``(allowed, retry_after_seconds)``."""
        now = time.monotonic()
        entry = self._buckets.get(ip)
        if entry is None:
            tokens = self.capacity
            last_ts = now
        else:
            tokens, last_ts = entry
            elapsed = max(0.0, now - last_ts)
            tokens = min(self.capacity, tokens + elapsed * self.refill_per_sec)
            last_ts = now

        if tokens < cost:
            self._buckets[ip] = (tokens, last_ts)
            self._buckets.move_to_end(ip)
            self._evict_if_needed()
            deficit = cost - tokens
            retry_after = (deficit / self.refill_per_sec) if self.refill_per_sec > 0 else 1.0
            return False, max(0.1, retry_after)

        tokens -= cost
        self._buckets[ip] = (tokens, last_ts)
        self._buckets.move_to_end(ip)
        self._evict_if_needed()
        return True, 0.0

    def _evict_if_needed(self) -> None:
        while len(self._buckets) > self.max_keys:
            self._buckets.popitem(last=False)

    def __len__(self) -> int:
        return len(self._buckets)


async def _send_json_response(
    send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    status: int,
    payload: dict[str, Any],
    *,
    traceparent: str,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"traceparent", traceparent.encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


class EdgeMiddleware:
    """Pure ASGI middleware enforcing edge security invariants without BaseHTTPMiddleware."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_upload_bytes: int | None = None,
        rate_limit_max_keys: int = 10_000,
        rate_limit_capacity: float | None = None,
        rate_limit_refill_per_sec: float | None = None,
        trusted_proxy_header: str | None = None,
        trusted_proxy_hops: int | None = None,
    ) -> None:
        self.app = app
        self._explicit_max_upload_bytes = max_upload_bytes
        self._explicit_trusted_proxy_header = trusted_proxy_header
        self._explicit_trusted_proxy_hops = trusted_proxy_hops
        capacity = (
            rate_limit_capacity
            if rate_limit_capacity is not None
            else float(os.getenv("RATE_LIMIT_CAPACITY", "300"))
        )
        refill = (
            rate_limit_refill_per_sec
            if rate_limit_refill_per_sec is not None
            else float(os.getenv("RATE_LIMIT_REFILL_PER_SEC", "50"))
        )
        self.rate_limiter = BoundedIpRateLimiter(
            max_keys=rate_limit_max_keys,
            capacity=capacity,
            refill_per_sec=refill,
        )

    def _get_max_upload_bytes(self) -> int:
        if self._explicit_max_upload_bytes is not None:
            return self._explicit_max_upload_bytes
        raw = os.getenv("MAX_UPLOAD_BYTES", str(_DEFAULT_MAX_UPLOAD_BYTES))
        try:
            parsed = int(raw)
            return parsed if parsed > 0 else _DEFAULT_MAX_UPLOAD_BYTES
        except ValueError:
            return _DEFAULT_MAX_UPLOAD_BYTES

    def _get_trusted_proxy_header(self) -> str:
        if self._explicit_trusted_proxy_header is not None:
            return self._explicit_trusted_proxy_header.strip().lower()
        return os.getenv("TRUSTED_PROXY_HEADER", "").strip().lower()

    def _get_trusted_proxy_hops(self) -> int:
        if self._explicit_trusted_proxy_hops is not None:
            return max(1, self._explicit_trusted_proxy_hops)
        raw = os.getenv("TRUSTED_PROXY_HOPS", "1").strip()
        try:
            return max(1, int(raw))
        except ValueError:
            return 1

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
        send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        trusted_header_name = self._get_trusted_proxy_header().encode("latin-1")

        incoming_traceparent: str | None = None
        llm_key: str | None = None
        llm_provider: str | None = None
        llm_model: str | None = None
        content_length_raw: str | None = None
        proxy_ip_values: list[str] = []
        cleaned_headers: list[tuple[bytes, bytes]] = []

        for key_bytes, val_bytes in raw_headers:
            lower_key = key_bytes.lower()
            if lower_key == b"x-llm-key":
                # Strip ALL duplicate x-llm-key tuples from scope["headers"].
                candidate_key = val_bytes.decode("latin-1").strip()
                if candidate_key and llm_key is None:
                    llm_key = candidate_key
                continue

            cleaned_headers.append((key_bytes, val_bytes))

            if lower_key == b"traceparent" and incoming_traceparent is None:
                incoming_traceparent = val_bytes.decode("latin-1")
            elif lower_key == b"x-llm-provider" and llm_provider is None:
                val = val_bytes.decode("latin-1").strip().lower()
                llm_provider = val or None
            elif lower_key == b"x-llm-model" and llm_model is None:
                val = val_bytes.decode("latin-1").strip()
                llm_model = val or None
            elif lower_key == b"content-length" and content_length_raw is None:
                content_length_raw = val_bytes.decode("latin-1").strip()
            elif trusted_header_name and lower_key == trusted_header_name:
                val = val_bytes.decode("latin-1").strip()
                if val:
                    proxy_ip_values.append(val)

        # Replace scope headers on a shallow copy so downstream never sees X-LLM-Key.
        downstream_scope: MutableMapping[str, Any] = dict(scope)
        downstream_scope["headers"] = cleaned_headers

        traceparent = normalize_traceparent(incoming_traceparent)

        # Resolve client IP using rightmost trusted hop(s), never spoofable leftmost hop.
        client_ip = "unknown"
        if proxy_ip_values:
            hops = [
                hop.strip()
                for header_val in proxy_ip_values
                for hop in header_val.split(",")
                if hop.strip()
            ]
            if hops:
                trusted_hops = self._get_trusted_proxy_hops()
                idx = max(0, len(hops) - trusted_hops)
                client_ip = hops[idx]
        if client_ip == "unknown":
            client_tuple = scope.get("client")
            if client_tuple and len(client_tuple) >= 1 and client_tuple[0]:
                client_ip = str(client_tuple[0])

        tp_tok = TRACEPARENT_ID.set(traceparent)
        key_tok = BYOK_LLM_KEY.set(llm_key)
        prov_tok = BYOK_LLM_PROVIDER.set(llm_provider)
        model_tok = BYOK_LLM_MODEL.set(llm_model)
        ip_tok = CLIENT_IP.set(client_ip)

        try:
            # 1) Per-IP bounded token-bucket rate limit check.
            allowed, retry_after = self.rate_limiter.allow(client_ip)
            if not allowed:
                await _send_json_response(
                    send,
                    429,
                    {
                        "detail": "Too many requests from client IP",
                        "error_code": "RATE_LIMITED",
                    },
                    traceparent=traceparent,
                    extra_headers=[(b"retry-after", f"{int(retry_after) + 1}".encode("ascii"))],
                )
                return

            # 2) Pre-check Content-Length against MAX_UPLOAD_BYTES.
            max_bytes = self._get_max_upload_bytes()
            if content_length_raw is not None:
                try:
                    declared_len = int(content_length_raw)
                except ValueError:
                    declared_len = -1
                if declared_len > max_bytes:
                    await _send_json_response(
                        send,
                        413,
                        {
                            "detail": f"Request payload exceeds maximum allowed size of {max_bytes} bytes",
                            "error_code": "PAYLOAD_TOO_LARGE",
                            "max_upload_bytes": max_bytes,
                        },
                        traceparent=traceparent,
                    )
                    return

            # 3) Streaming receive byte counter + traceparent response injection.
            bytes_received = 0
            response_started = False

            async def limited_receive() -> MutableMapping[str, Any]:
                nonlocal bytes_received
                message = await receive()
                if message.get("type") == "http.request":
                    chunk = message.get("body") or b""
                    bytes_received += len(chunk)
                    if bytes_received > max_bytes:
                        raise _PayloadTooLarge(max_bytes)
                return message

            async def traced_send(message: MutableMapping[str, Any]) -> None:
                nonlocal response_started
                if message.get("type") == "http.response.start":
                    response_started = True
                    existing_headers = list(message.get("headers") or [])
                    has_tp = any(k.lower() == b"traceparent" for k, _ in existing_headers)
                    if not has_tp:
                        existing_headers.append((b"traceparent", traceparent.encode("ascii")))
                    message = {**message, "headers": existing_headers}
                await send(message)

            try:
                await self.app(downstream_scope, limited_receive, traced_send)
            except _PayloadTooLarge as exc:
                if not response_started:
                    await _send_json_response(
                        send,
                        413,
                        {
                            "detail": str(exc),
                            "error_code": "PAYLOAD_TOO_LARGE",
                            "max_upload_bytes": exc.max_bytes,
                        },
                        traceparent=traceparent,
                    )
            except Exception as exc:
                # Convert unhandled downstream exceptions into JSON 500 INSIDE CORSMiddleware
                # so browser clients always receive Access-Control-Allow-Origin and traceparent.
                safe_msg = _scrub_log_message(str(exc), llm_key)
                logger.error(
                    "Unhandled %s inside request (traceparent=%s): %s",
                    type(exc).__name__,
                    traceparent,
                    safe_msg,
                )
                if not response_started:
                    await _send_json_response(
                        send,
                        500,
                        {
                            "detail": "Internal server error",
                            "error_code": "INTERNAL_SERVER_ERROR",
                        },
                        traceparent=traceparent,
                    )
        finally:
            CLIENT_IP.reset(ip_tok)
            BYOK_LLM_MODEL.reset(model_tok)
            BYOK_LLM_PROVIDER.reset(prov_tok)
            BYOK_LLM_KEY.reset(key_tok)
            TRACEPARENT_ID.reset(tp_tok)
