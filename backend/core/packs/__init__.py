"""Domain pack loader for AgentAirlock.

Strict boundary: stdlib only (`json`, `pathlib`, `typing`).
Never import `modules/*`, `pymupdf`, `fitz`, or `onnxruntime`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PACK_IDS: tuple[str, ...] = ("clinical", "fintech", "sql", "ops")

_PACKS_DIR: Path = Path(__file__).resolve().parent
_RAW_PACK_CACHE: dict[str, str] = {}


def _read_pack_json(pack_id: str) -> str:
    cached = _RAW_PACK_CACHE.get(pack_id)
    if cached is not None:
        return cached
    pack_path = _PACKS_DIR / f"{pack_id}.json"
    if not pack_path.is_file():
        raise KeyError(f"Pack file missing for pack_id={pack_id!r}: {pack_path}")
    raw = pack_path.read_text(encoding="utf-8")
    _RAW_PACK_CACHE[pack_id] = raw
    return raw


def load_pack(pack_id: str) -> dict[str, Any]:
    """Load and return a fresh copy of a domain pack definition by ID."""
    if pack_id not in PACK_IDS:
        raise KeyError(f"Unknown pack_id: {pack_id!r}. Expected one of {PACK_IDS}.")
    data: dict[str, Any] = json.loads(_read_pack_json(pack_id))
    return data


def load_all_packs() -> dict[str, dict[str, Any]]:
    """Load all built-in domain packs keyed by `pack_id`."""
    return {pack_id: load_pack(pack_id) for pack_id in PACK_IDS}


__all__ = ["PACK_IDS", "load_pack", "load_all_packs"]
