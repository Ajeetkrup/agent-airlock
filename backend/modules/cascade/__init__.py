"""v2 Module Stub: Cascade (cost-tiered LLM routing & fallback orchestration)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI

MODULE_META: dict[str, Any] = {
    "name": "cascade",
    "version": "0.0.0-stub",
    "status": "stub",
    "description": "Reserved v2 module stub for multi-tier LLM cascade routing.",
}


def register(app: FastAPI) -> dict[str, Any]:
    """No-op registration hook for the v2 Cascade module stub."""
    metadata = dict(MODULE_META)
    if hasattr(app.state, "module_metadata"):
        app.state.module_metadata["cascade"] = metadata
    return metadata
