"""v2 Module Stub: SpanBridge (cross-agent distributed trace & span correlation)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

MODULE_META: dict[str, Any] = {
    "name": "spanbridge",
    "version": "0.0.0-stub",
    "status": "stub",
    "description": "Reserved v2 module stub for cross-agent trace and span bridging.",
}


def register(app: FastAPI) -> dict[str, Any]:
    """No-op registration hook for the v2 SpanBridge module stub."""
    metadata = dict(MODULE_META)
    if hasattr(app.state, "module_metadata"):
        app.state.module_metadata["spanbridge"] = metadata
    return metadata
