"""v2 Module Stub: Replay (continuous offline policy benchmark & shadow replay engine)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

MODULE_META: dict[str, Any] = {
    "name": "replay",
    "version": "0.0.0-stub",
    "status": "stub",
    "description": "Reserved v2 module stub for continuous offline replay orchestration.",
}


def register(app: FastAPI) -> dict[str, Any]:
    """No-op registration hook for the v2 Replay module stub."""
    metadata = dict(MODULE_META)
    if hasattr(app.state, "module_metadata"):
        app.state.module_metadata["replay"] = metadata
    return metadata
