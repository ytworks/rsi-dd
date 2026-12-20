"""Read public champion assignments. Only the selector owns registry.json.

Both files are atomically replaced. The host separately owns educators.json,
which can set teaching and/or curriculum after paired learning trials. Each
writer lists its own retained model keys in pins; retention reads BOTH files.
No field in either file selects a training parent.
"""

from __future__ import annotations

import re
from pathlib import Path

from .common import SKILLS, read


def _read(path):
    try:
        return read(path)
    except FileNotFoundError:
        return {}


def _key(value):
    if not isinstance(value, str) or not re.fullmatch("M0|[0-9a-f]{64}", value):
        raise ValueError("invalid champion key")
    return value


def read_registry(directory: Path) -> dict:
    """Resolve missing teaching or curriculum roles to the current general solver."""
    directory = Path(directory)
    state = _read(directory / "registry.json")
    educators = _read(directory / "educators.json")
    general = _key(state.get("general", "M0"))
    specialists = {
        skill: _key(state.get("specialists", {}).get(skill, general))
        for skill in SKILLS
    }
    teachers = {
        name: _key(educators.get(name, general)) for name in ("teaching", "curriculum")
    }
    pins = {
        general,
        *specialists.values(),
        *teachers.values(),
        *state.get("pins", []),
        *educators.get("pins", []),
    }
    return {
        **{k: v for k, v in state.items() if k != "scores"},
        "general": general,
        "specialists": specialists,
        **teachers,
        "pins": sorted(_key(k) for k in pins),
    }
