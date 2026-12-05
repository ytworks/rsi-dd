"""Roles of the items of a user benchmark: ``steer``, ``gate`` and ``sealed`` (docs/BENCHMARKS.md).

    steer    may guide the curriculum and the capability analysis (never becomes training data)
    gate     may decide promotion (main evidence or veto)
    sealed   report only: no automated decision ever looks at it

The role of an item is a pure function of (benchmark name, cluster, release date, `RoleSpec`):

- a cluster is hashed to a point of [0, 1) and the fractions cut that interval into
  ``[sealed | gate | steer]``, so all items of a cluster share a role and the role does not
  depend on which other items exist: adding items never moves an old one;
- with a cut-off date (``after``), an item released after it gets ``after_role`` (``sealed``
  or ``gate``) whatever its hash says: material newer than the model's training data is the
  cleanest evidence and must not be spent on steering.

What does move items is changing the fractions, the cut-off or the benchmark's name. A spec is
therefore frozen once a benchmark is installed (``plugins`` refuses a different one), and
``ROLE_SALT`` must never change.

Bundled benchmarks have no steer role: their items keep the gate / sealed halves of
``base.half_of`` and ``RoleSpec`` does not apply to them.
"""
from __future__ import annotations

import datetime
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rsi.eval.benchmarks.base import ROLES, BenchItem

ROLE_SALT = "rsi-user-roles-v1"  # changing this reshuffles every sealed role: never change it
AFTER_ROLES: tuple[str, str] = ("sealed", "gate")
_KEYS = ("steer", "gate", "sealed", "after", "after_role")


class RoleError(ValueError):
    """An invalid role spec, or items that cannot be given a role under it."""


def iso_date(value: Any, what: str = "date") -> str:
    """``YYYY-MM-DD`` from a date string or a ``datetime.date`` (YAML parses bare dates into one)."""
    if isinstance(value, datetime.datetime):
        value = value.date()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, str):
        try:
            return datetime.date.fromisoformat(value.strip()[:10]).isoformat()
        except ValueError:
            pass
    raise RoleError(f"{what} must be an ISO date (YYYY-MM-DD), got {value!r}")


@dataclass(frozen=True)
class RoleSpec:
    steer: float = 0.3
    gate: float = 0.5
    sealed: float = 0.2
    after: str | None = None  # ISO date: items released after it get `after_role`
    after_role: str = "sealed"

    def __post_init__(self) -> None:
        for name in ROLES:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                raise RoleError(f"roles.{name} must be a fraction in [0, 1], got {v!r}")
        total = self.steer + self.gate + self.sealed
        if abs(total - 1.0) > 1e-9:
            raise RoleError(f"roles.steer + roles.gate + roles.sealed must be 1, got {total:g}")
        if self.after is not None:
            object.__setattr__(self, "after", iso_date(self.after, "roles.after"))
        if self.after_role not in AFTER_ROLES:
            raise RoleError(f"roles.after_role must be one of {AFTER_ROLES}, got {self.after_role!r}")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | RoleSpec | None) -> RoleSpec:
        """A spec from ``{steer, gate, sealed, after, after_role}``; all three fractions or none of them."""
        if data is None:
            return cls()
        if isinstance(data, RoleSpec):
            return data
        if not isinstance(data, Mapping):
            raise RoleError(f"roles must be a mapping with keys {_KEYS}, got {type(data).__name__}")
        unknown = sorted(set(data) - set(_KEYS))
        if unknown:
            raise RoleError(f"roles: unknown key(s) {unknown}; allowed: {list(_KEYS)}")
        given = [k for k in ROLES if k in data]
        if given and len(given) != len(ROLES):
            raise RoleError(f"roles: give all of steer, gate and sealed (they must sum to 1) or none; got {given}")
        return cls(**{k: data[k] for k in _KEYS if k in data and (k != "after" or data[k] is not None)})

    def to_json(self) -> dict[str, Any]:
        return {"steer": self.steer, "gate": self.gate, "sealed": self.sealed, "after": self.after,
                "after_role": self.after_role}


DEFAULT_ROLES = RoleSpec()


def unit_hash(benchmark: str, cluster: str) -> float:
    """The cluster's point in [0, 1): 64 bits of SHA-256, the same on every machine."""
    digest = hashlib.sha256(f"{ROLE_SALT}:{benchmark}:{cluster}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def hashed_role(benchmark: str, cluster: str, spec: RoleSpec = DEFAULT_ROLES) -> str:
    """The role of a cluster by its hash alone (no date rule)."""
    u = unit_hash(benchmark, cluster)
    if u < spec.sealed:
        return "sealed"
    if u < spec.sealed + spec.gate:
        return "gate"
    if spec.steer > 0.0:
        return "steer"
    return "gate" if spec.gate > 0.0 else "sealed"  # u at the rounding edge of an empty steer interval


def release_date(item: BenchItem) -> str | None:
    """``meta["release_date"]`` (or ``meta["date"]``, as the LiveCodeBench adapter names it), as ISO text."""
    raw = item.meta.get("release_date") or item.meta.get("date")
    return None if raw is None else iso_date(raw, f"{item.item_id}: release date")


def role_of(item: BenchItem, spec: RoleSpec = DEFAULT_ROLES) -> str:
    """The role of one item; depends on nothing but the item and the spec."""
    if spec.after is not None:
        released = release_date(item)
        if released is None:
            raise RoleError(f"{item.item_id}: no release_date, but the roles of {item.benchmark!r} use the "
                            f"cut-off date {spec.after}; give every item a release_date or drop roles.after")
        if released > spec.after:
            return spec.after_role
    return hashed_role(item.benchmark, item.cluster, spec)


def assign(items: Sequence[BenchItem], spec: RoleSpec = DEFAULT_ROLES) -> dict[str, str]:
    """item id -> role, after checking that every cluster has a single role.

    A cluster can only be torn apart by the date rule (its items lie on both sides of the
    cut-off). That is refused: items of one cluster are correlated, and a cluster with one foot
    in ``steer`` and one in ``sealed`` would leak. Give such items the same release date or
    different clusters.
    """
    out: dict[str, str] = {}
    by_cluster: dict[tuple[str, str], set[str]] = {}
    for it in items:
        role = role_of(it, spec)
        out[it.item_id] = role
        by_cluster.setdefault((it.benchmark, it.cluster), set()).add(role)
    torn = sorted(f"{b}:{c}" for (b, c), roles in by_cluster.items() if len(roles) > 1)
    if torn:
        shown = ", ".join(torn[:5]) + (f" and {len(torn) - 5} more" if len(torn) > 5 else "")
        raise RoleError(f"cluster(s) {shown} have items on both sides of the cut-off date {spec.after}: "
                        "give the items of a cluster one release_date, or put them in different clusters")
    return out


def select_role(items: Sequence[BenchItem], role: str, spec: RoleSpec = DEFAULT_ROLES) -> list[BenchItem]:
    """The items of one role, in input order."""
    if role not in ROLES:
        raise RoleError(f"role must be one of {ROLES}, got {role!r}")
    roles = assign(items, spec)
    return [it for it in items if roles[it.item_id] == role]


def split(items: Sequence[BenchItem], spec: RoleSpec = DEFAULT_ROLES) -> dict[str, list[BenchItem]]:
    """Every role with its items (a partition of ``items``)."""
    roles = assign(items, spec)
    out: dict[str, list[BenchItem]] = {r: [] for r in ROLES}
    for it in items:
        out[roles[it.item_id]].append(it)
    return out


def counts(items: Sequence[BenchItem], spec: RoleSpec = DEFAULT_ROLES) -> dict[str, dict[str, int]]:
    """Per role: number of items and of clusters."""
    return {role: {"items": len(part), "clusters": len({it.cluster for it in part})}
            for role, part in split(items, spec).items()}


def moved(old: Mapping[str, str], new: Mapping[str, str]) -> dict[str, tuple[str, str]]:
    """Items present in both assignments whose role differs: item id -> (old role, new role)."""
    return {k: (old[k], new[k]) for k in sorted(old.keys() & new.keys()) if old[k] != new[k]}
