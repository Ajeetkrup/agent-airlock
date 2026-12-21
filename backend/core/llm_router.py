"""BYOK LLM router with strict ContextVar key isolation, secret scrubbing, and 429 Tier-0 fallback."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import httpx

from core.bulkheads import BulkheadRuntime
from core.envelope import ConfidenceMode, ExecutionMode, LlmProposal
from core.middleware import BYOK_LLM_KEY, BYOK_LLM_MODEL, BYOK_LLM_PROVIDER

SUPPORTED_PROVIDERS = frozenset({"openai", "anthropic", "gemini"})

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "gemini": "gemini-2.0-flash",
}

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_MODEL_NAME_LEN = 128

_SECRET_PATTERNS = (
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"(?i)(x-(?:api|goog-api|llm)-key['\"]?\s*[:=]\s*['\"]?)[^\s,'\"\}]+"),
    re.compile(r"(?i)([?&]key=)[^&\s'\"]+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{8,}\b"),
)


class LlmRouterError(RuntimeError):
    """Raised on non-429 upstream LLM transport or provider failures (always secret-scrubbed)."""


class LlmProviderError(LlmRouterError):
    """Raised on invalid client-supplied X-LLM-Provider or X-LLM-Model headers (HTTP 400)."""


class LlmTimeoutError(LlmRouterError):
    """Raised when interactive_llm_sem acquisition or upstream LLM request times out."""


def scrub_secrets(text: str, secret: str | None) -> str:
    """Remove any literal BYOK key or recognizable auth token from error or log strings."""
    cleaned = text
    if secret:
        cleaned = cleaned.replace(secret, "[REDACTED_SECRET]")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 1:
            cleaned = pattern.sub(r"\1[REDACTED_SECRET]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    return cleaned


def validate_model_name(model: str) -> str:
    """Validate an explicit model identifier to prevent URL path/query/fragment injection."""
    candidate = model.strip()
    if (
        not candidate
        or len(candidate) > _MAX_MODEL_NAME_LEN
        or ".." in candidate
        or not _MODEL_NAME_RE.fullmatch(candidate)
    ):
        raise LlmProviderError(
            "Invalid X-LLM-Model header: model name must match ^[A-Za-z0-9._-]+$ without '..'."
        )
    return candidate


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    candidate = raw_text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3:
            candidate = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(candidate[start : end + 1])
                return parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                return None
    return None


class LlmRouter:
    """Routes masked prompts to an optional BYOK provider or deterministic Tier-0 simulator."""

    def __init__(
        self,
        bulkheads: BulkheadRuntime,
        *,
        timeout_seconds: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.bulkheads = bulkheads
        self.timeout_seconds = timeout_seconds
        self._client: httpx.AsyncClient | None = http_client
        self._owns_client: bool = http_client is None

    async def init(self) -> None:
        """Initialize a shared pooled httpx.AsyncClient during FastAPI lifespan."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
            self._owns_client = True

    async def close(self) -> None:
        """Close the shared httpx.AsyncClient cleanly during lifespan shutdown."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def propose_action(
        self,
        *,
        pack_id: str,
        masked_text: str,
        requested_tool: str,
        requested_args: dict[str, Any] | None = None,
        available_tools: list[dict[str, Any]] | None = None,
        simulate_429: bool = False,
        tainted: bool = False,
    ) -> LlmProposal:
        """Propose a tool call from masked input using BYOK LLM or deterministic fallback."""
        safe_args = dict(requested_args or {})
        provider = (BYOK_LLM_PROVIDER.get() or "").strip().lower()
        raw_model = (BYOK_LLM_MODEL.get() or "").strip()
        api_key = BYOK_LLM_KEY.get()

        if simulate_429:
            return LlmProposal(
                tool_name=requested_tool,
                args=safe_args,
                execution_mode=ExecutionMode.TIER0_FALLBACK_429,
                confidence_mode=ConfidenceMode.DETERMINISTIC_FALLBACK,
                provider=provider or "simulated_429",
                model=raw_model or "tier0-deterministic-fallback",
                rationale=(
                    "Simulated HTTP 429 rate-limit from upstream LLM; "
                    "switched deterministically to Tier-0 fallback."
                ),
            )

        if not api_key:
            return LlmProposal(
                tool_name=requested_tool,
                args=safe_args,
                execution_mode=ExecutionMode.DETERMINISTIC_SIMULATION,
                confidence_mode=ConfidenceMode.DETERMINISTIC_FALLBACK,
                provider="deterministic",
                model="tier0-deterministic-simulator",
                rationale=(
                    "No BYOK X-LLM-Key supplied; running deterministic simulation "
                    f"for pack '{pack_id}' (tainted={tainted})."
                ),
            )

        if provider not in SUPPORTED_PROVIDERS:
            raise LlmProviderError(
                "X-LLM-Provider must be explicitly set to one of "
                "'openai', 'anthropic', or 'gemini' when X-LLM-Key is provided."
            )

        resolved_model = validate_model_name(raw_model) if raw_model else DEFAULT_MODELS[provider]

        try:
            await asyncio.wait_for(
                self.bulkheads.interactive_llm_sem.acquire(),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:
            raise LlmTimeoutError(
                f"Interactive LLM bulkhead timed out after {self.timeout_seconds:.1f}s"
            ) from None

        try:
            return await self._call_provider(
                provider=provider,
                model=resolved_model,
                api_key=api_key,
                pack_id=pack_id,
                masked_text=masked_text,
                requested_tool=requested_tool,
                requested_args=safe_args,
                available_tools=available_tools or [],
                tainted=tainted,
            )
        finally:
            self.bulkheads.interactive_llm_sem.release()

    async def _send_provider_request(
        self,
        client: httpx.AsyncClient,
        *,
        provider: str,
        model: str,
        api_key: str,
        system_prompt: str,
        user_prompt: str,
    ) -> httpx.Response:
        if provider == "openai":
            return await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                },
            )
        if provider == "anthropic":
            return await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 512,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )
        # Gemini: NEVER send API key in URL query string; use x-goog-api-key header only.
        return await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0,
                    "responseMimeType": "application/json",
                },
            },
        )

    async def _call_provider(
        self,
        *,
        provider: str,
        model: str,
        api_key: str,
        pack_id: str,
        masked_text: str,
        requested_tool: str,
        requested_args: dict[str, Any],
        available_tools: list[dict[str, Any]],
        tainted: bool,
    ) -> LlmProposal:
        tool_names = [str(t.get("name", "")) for t in available_tools if t.get("name")]
        system_prompt = (
            "You are a tool-proposal planner operating inside AgentAirlock. "
            "All PII has already been replaced with opaque tokens. "
            "Return ONLY valid JSON with keys: tool_name (string), args (object), rationale (string). "
            f"Pack: {pack_id}. Available tools: {tool_names or [requested_tool]}."
        )
        user_prompt = json.dumps(
            {
                "masked_input": masked_text,
                "tainted": tainted,
                "requested_tool": requested_tool,
                "requested_args": requested_args,
            },
            ensure_ascii=False,
        )

        try:
            if self._client is not None:
                response = await self._send_provider_request(
                    self._client,
                    provider=provider,
                    model=model,
                    api_key=api_key,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    response = await self._send_provider_request(
                        client,
                        provider=provider,
                        model=model,
                        api_key=api_key,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )

            if response.status_code == 429:
                return LlmProposal(
                    tool_name=requested_tool,
                    args=requested_args,
                    execution_mode=ExecutionMode.TIER0_FALLBACK_429,
                    confidence_mode=ConfidenceMode.DETERMINISTIC_FALLBACK,
                    provider=provider,
                    model=model,
                    rationale=(
                        f"Upstream {provider} returned HTTP 429; "
                        "switched deterministically to Tier-0 fallback."
                    ),
                )

            if response.status_code >= 400:
                detail = scrub_secrets(response.text[:400], api_key)
                raise LlmRouterError(
                    f"Upstream LLM provider '{provider}' returned HTTP {response.status_code}: {detail}"
                )

            try:
                data = response.json()
            except (json.JSONDecodeError, ValueError) as exc:
                snippet = scrub_secrets(response.text[:300], api_key)
                err_msg = scrub_secrets(str(exc), api_key)
                raise LlmRouterError(
                    f"Upstream LLM provider '{provider}' returned non-JSON HTTP 200 payload: "
                    f"{err_msg} (body={snippet})"
                ) from None

            if not isinstance(data, dict):
                raise LlmRouterError(
                    f"Upstream LLM provider '{provider}' returned non-object JSON payload"
                )

            raw_content = self._extract_provider_text(provider, data)
            parsed = _extract_json_object(raw_content) or {}
            proposed_tool = str(parsed.get("tool_name") or requested_tool)
            proposed_args = parsed.get("args")
            if not isinstance(proposed_args, dict):
                proposed_args = requested_args
            rationale = str(parsed.get("rationale") or f"Proposed by {provider}/{model}.")
            confidence = (
                ConfidenceMode.LOGPROBS
                if self._has_non_empty_logprobs(provider, data)
                else ConfidenceMode.DETERMINISTIC_FALLBACK
            )

            return LlmProposal(
                tool_name=proposed_tool,
                args=proposed_args,
                execution_mode=ExecutionMode.LIVE_LLM,
                confidence_mode=confidence,
                provider=provider,
                model=model,
                rationale=scrub_secrets(rationale, api_key),
            )
        except LlmRouterError:
            raise
        except httpx.TimeoutException as exc:
            safe_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", api_key)
            raise LlmTimeoutError(
                f"Upstream LLM request timed out ({provider}): {safe_msg}"
            ) from None
        except httpx.HTTPError as exc:
            safe_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", api_key)
            raise LlmRouterError(
                f"Upstream LLM transport error ({provider}): {safe_msg}"
            ) from None
        except RuntimeError as exc:
            safe_msg = scrub_secrets(f"{type(exc).__name__}: {exc}", api_key)
            raise LlmRouterError(
                f"Upstream LLM client runtime error ({provider}): {safe_msg}"
            ) from None

    @staticmethod
    def _has_non_empty_logprobs(provider: str, data: dict[str, Any]) -> bool:
        if provider == "openai":
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                lp = choices[0].get("logprobs")
                if isinstance(lp, dict):
                    content = lp.get("content")
                    return bool(content) if content is not None else bool(lp)
                return bool(lp)
        elif provider == "gemini":
            candidates = data.get("candidates") or []
            if candidates and isinstance(candidates[0], dict):
                cand = candidates[0]
                if cand.get("logprobsResult") or cand.get("logprobs"):
                    return True
                if cand.get("avgLogprobs") is not None:
                    return True
        return bool(data.get("logprobs"))

    @staticmethod
    def _extract_provider_text(provider: str, data: dict[str, Any]) -> str:
        if provider == "openai":
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                return str((choices[0].get("message") or {}).get("content") or "")
        elif provider == "anthropic":
            blocks = data.get("content") or []
            texts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict)]
            return "\n".join(texts)
        elif provider == "gemini":
            candidates = data.get("candidates") or []
            if candidates and isinstance(candidates[0], dict):
                parts = ((candidates[0].get("content") or {}).get("parts")) or []
                texts = [str(p.get("text", "")) for p in parts if isinstance(p, dict)]
                return "\n".join(texts)
        return ""
