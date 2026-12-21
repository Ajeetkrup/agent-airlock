"""AgentAirlock FastAPI application entrypoint and hardened modular monolith bootstrap."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import mimetypes
import os
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from core.bulkheads import BulkheadRuntime
from core.db import Database
from core.envelope import HealthResponse, ReadyResponse
from core.llm_router import LlmRouter
from core.middleware import TRACEPARENT_ID, EdgeMiddleware
from core.pii_vault import InMemoryPiiVault

ALLOWED_MODULES: frozenset[str] = frozenset({"airlock", "cascade", "spanbridge", "replay"})

DEFAULT_ALLOWED_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"


def parse_enabled_modules(raw_value: str | None = None) -> list[str]:
    """Parse and validate ENABLED_MODULES against the strict allowlist (fail-fast)."""
    source = raw_value if raw_value is not None else os.getenv("ENABLED_MODULES", "airlock")
    tokens = [part.strip().lower() for part in source.split(",") if part.strip()]
    if not tokens:
        tokens = ["airlock"]

    unknown = sorted({mod for mod in tokens if mod not in ALLOWED_MODULES})
    if unknown:
        raise ValueError(
            f"Unknown module(s) in ENABLED_MODULES: {unknown}. "
            f"Allowed modules: {sorted(ALLOWED_MODULES)}"
        )

    deduped: list[str] = []
    for mod in tokens:
        if mod not in deduped:
            deduped.append(mod)
    return deduped


def _parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


def _is_onnx_enabled() -> bool:
    return os.getenv("ENABLE_ONNX_NER", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _is_onnx_injection_enabled() -> bool:
    return os.getenv("ENABLE_ONNX_INJECTION", "true").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _invoke_lifespan_hook(hook: Any, app: FastAPI) -> Any:
    if hasattr(hook, "__aenter__") and hasattr(hook, "__aexit__"):
        return hook
    sig = inspect.signature(hook)
    required_positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        and p.default is inspect.Parameter.empty
    ]
    if len(required_positional) >= 1:
        return hook(app)
    return hook()


def _register_module(app: FastAPI, module_name: str) -> Any:
    if module_name == "airlock":
        # modules/airlock/__init__.py MUST stay empty for spawn PDF workers; import router directly.
        module = importlib.import_module("modules.airlock.router")
    else:
        module = importlib.import_module(f"modules.{module_name}")
    register_fn = getattr(module, "register", None)
    if not callable(register_fn):
        raise RuntimeError(f"Module '{module_name}' does not expose a callable register(app)")
    return register_fn(app)


def create_app(enabled_modules: str | None = None) -> FastAPI:
    """Construct and configure the AgentAirlock FastAPI application."""
    resolved_modules = parse_enabled_modules(enabled_modules)

    @contextlib.asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        async with contextlib.AsyncExitStack() as stack:
            db = Database(
                sqlite_path=os.getenv("SQLITE_PATH", "./data/airlock.db"),
                database_url=os.getenv("DATABASE_URL", ""),
            )
            await db.init()
            stack.push_async_callback(db.close)

            from core.packs import load_all_packs

            packs = load_all_packs()
            await db.seed_curated_traces(packs)

            bulkheads = BulkheadRuntime()
            stack.push_async_callback(bulkheads.shutdown)

            ttl_raw = os.getenv("PII_VAULT_TTL_SECONDS", "900")
            try:
                vault_ttl = max(1, int(ttl_raw))
            except ValueError:
                vault_ttl = 900
            pii_vault = InMemoryPiiVault(ttl_seconds=vault_ttl)

            llm_router = LlmRouter(bulkheads=bulkheads)
            await llm_router.init()
            stack.push_async_callback(llm_router.close)

            application.state.db = db
            application.state.packs = packs
            application.state.bulkheads = bulkheads
            application.state.pii_vault = pii_vault
            application.state.vault = pii_vault
            application.state.llm_router = llm_router
            application.state.onnx_ner_status = "disabled" if not _is_onnx_enabled() else "not_loaded"
            application.state.onnx_ner_model = None
            application.state.onnx_injection_status = (
                "disabled" if not _is_onnx_injection_enabled() else "not_loaded"
            )
            application.state.onnx_injection_model = None

            for hook in list(getattr(application.state, "lifespan_hooks", [])):
                cm = _invoke_lifespan_hook(hook, application)
                await stack.enter_async_context(cm)

            yield

    application = FastAPI(
        title="AgentAirlock",
        version="3.0.0",
        description="Hardened modular monolith for deterministic AI agent ingress/egress security and MCP governance.",
        lifespan=lifespan,
    )

    application.state.enabled_modules = resolved_modules
    application.state.lifespan_hooks = []
    application.state.module_metadata = {}
    application.state.onnx_ner_status = "disabled"
    application.state.onnx_ner_model = None
    application.state.onnx_injection_status = "disabled"
    application.state.onnx_injection_model = None

    allowed_origins = _parse_allowed_origins()
    allowed_origins_set = set(allowed_origins)

    # Register EdgeMiddleware inner, then CORSMiddleware OUTERMOST so 413/429/500 carry CORS headers.
    application.add_middleware(EdgeMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=[
            "Content-Type",
            "X-LLM-Key",
            "X-LLM-Provider",
            "X-LLM-Model",
            "X-Airlock-Session",
            "X-Reviewer-Token",
            "traceparent",
            "Mcp-Session-Id",
        ],
        expose_headers=[
            "traceparent",
            "Mcp-Session-Id",
            "X-Airlock-Session",
        ],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, _exc: Exception) -> JSONResponse:
        headers: dict[str, str] = {}
        origin = request.headers.get("origin")
        if origin and ("*" in allowed_origins_set or origin in allowed_origins_set):
            headers["Access-Control-Allow-Origin"] = "*" if "*" in allowed_origins_set else origin
            headers["Access-Control-Expose-Headers"] = "traceparent, Mcp-Session-Id, X-Airlock-Session"
            headers["Vary"] = "Origin"
        traceparent = TRACEPARENT_ID.get()
        if traceparent:
            headers["traceparent"] = traceparent
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error_code": "INTERNAL_SERVER_ERROR"},
            headers=headers,
        )

    @application.get("/health", tags=["runtime"], response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get(
        "/ready",
        tags=["runtime"],
        response_model=ReadyResponse,
        responses={503: {"model": ReadyResponse}},
    )
    async def ready() -> JSONResponse:
        db: Database | None = getattr(application.state, "db", None)
        bulkheads: BulkheadRuntime | None = getattr(application.state, "bulkheads", None)
        db_ok = await db.ping() if db is not None else False
        pools_ok = bool(bulkheads is not None and bulkheads.is_ready)

        onnx_enabled = _is_onnx_enabled()
        onnx_status = str(
            getattr(
                application.state,
                "onnx_ner_status",
                "disabled" if not onnx_enabled else "not_loaded",
            )
        )
        onnx_ner_model = getattr(application.state, "onnx_ner_model", None)
        if "airlock" in resolved_modules and onnx_enabled:
            onnx_ok = onnx_status == "loaded"
        else:
            onnx_ok = onnx_status in {"loaded", "disabled"}

        injection_enabled = _is_onnx_injection_enabled()
        injection_status = str(
            getattr(
                application.state,
                "onnx_injection_status",
                "disabled" if not injection_enabled else "not_loaded",
            )
        )
        injection_model = getattr(application.state, "onnx_injection_model", None)
        if "airlock" in resolved_modules and injection_enabled:
            injection_ok = injection_status == "loaded"
        else:
            injection_ok = injection_status in {"loaded", "disabled"}

        is_ready = db_ok and pools_ok and onnx_ok and injection_ok
        detail: str | None = None
        if not is_ready:
            reasons: list[str] = []
            if not db_ok:
                reasons.append("database unavailable")
            if not pools_ok:
                reasons.append("bulkhead pools unavailable")
            if not onnx_ok:
                reasons.append(f"ONNX NER status={onnx_status}")
            if not injection_ok:
                reasons.append(f"ONNX injection status={injection_status}")
            detail = "; ".join(reasons)

        payload = ReadyResponse(
            status="ready" if is_ready else "not_ready",
            db="ok" if db_ok else "unavailable",
            dialect=db.dialect if db is not None else "unknown",
            onnx_ner=onnx_status,
            onnx_ner_model=str(onnx_ner_model) if onnx_ner_model else None,
            onnx_injection=injection_status,
            onnx_injection_model=str(injection_model) if injection_model else None,
            pdf_pool="ready" if pools_ok else "unavailable",
            cpu_pool="ready" if pools_ok else "unavailable",
            enabled_modules=list(resolved_modules),
            detail=detail,
        )
        return JSONResponse(content=payload.model_dump(), status_code=200 if is_ready else 503)

    for mod_name in resolved_modules:
        _register_module(application, mod_name)

    static_ui_raw = os.getenv("STATIC_UI_DIR", "").strip()
    if static_ui_raw:
        static_ui_dir = Path(static_ui_raw)
        if (static_ui_dir / "index.html").is_file():
            mimetypes.add_type("application/wasm", ".wasm")
            static_app = StaticFiles(directory=str(static_ui_dir), html=True)

            async def _static_with_isolation_headers(
                scope: MutableMapping[str, Any],
                receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
                send: Callable[[MutableMapping[str, Any]], Awaitable[None]],
            ) -> None:
                async def _wrapped_send(message: MutableMapping[str, Any]) -> None:
                    if message.get("type") == "http.response.start":
                        headers = list(message.get("headers") or [])
                        existing = {k.lower() for k, _ in headers}
                        for key, val in (
                            (b"cross-origin-opener-policy", b"same-origin"),
                            (b"cross-origin-embedder-policy", b"require-corp"),
                            (b"cross-origin-resource-policy", b"cross-origin"),
                        ):
                            if key not in existing:
                                headers.append((key, val))
                        message = {**message, "headers": headers}
                    await send(message)

                await static_app(scope, receive, _wrapped_send)

            application.mount("/", _static_with_isolation_headers, name="playground")

    return application


try:
    app = create_app()
except ModuleNotFoundError as _exc:
    # Allow importing core helpers / create_app even if optional peer modules are not yet present.
    if _exc.name == "modules.airlock.router":
        app = None  # type: ignore[assignment]
    else:
        raise
