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


def specialist_assignment(reg, skill, family=None, topic=None):
    """Only confirmed assignments are routable. Historical draws remain separate."""
    confirmed = reg.get("family_teachers", {})
    for name in (topic, family):
        if name in confirmed:
            return name, _key(confirmed[name])
    return skill, _key(reg["specialists"][skill])


def resolve_specialist(reg, skill, family=None, topic=None):
    return specialist_assignment(reg, skill, family, topic)[1]


def read_registry(directory: Path) -> dict:
    """Enhanced runs require measured student gains to change either educator."""
    directory = Path(directory)
    state = _read(directory / "registry.json")
    educators = _read(directory / "educators.json")
    general = _key(state.get("general", "M0"))
    specialists = {
        skill: _key(state.get("specialists", {}).get(skill, general))
        for skill in SKILLS
    }
    fallback = "M0" if "family_teachers" in state else general
    teachers = {
        name: _key(educators.get(name, fallback)) for name in ("teaching", "curriculum")
    }
    family_teachers = {k: _key(v) for k, v in state.get("family_teachers", {}).items()}
    pins = {
        general,
        *specialists.values(),
        *teachers.values(),
        *family_teachers.values(),
        *state.get("pins", []),
        *educators.get("pins", []),
    }
    return {
        **{
            k: v
            for k, v in state.items()
            if k not in {"scores", "confirm_scores", "forms"}
        },
        "general": general,
        "specialists": specialists,
        "family_teachers": family_teachers,
        **teachers,
        "pins": sorted(_key(k) for k in pins),
    }
