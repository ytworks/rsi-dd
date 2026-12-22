"""Role split of user benchmarks: steer / gate / sealed by hashed cluster, with a release-date rule."""
import datetime
import hashlib
from collections import Counter

import pytest

from rsi.eval.benchmarks import roles
from rsi.eval.benchmarks.base import ROLES, BenchItem
from rsi.eval.benchmarks.roles import RoleError, RoleSpec


def item(cluster: str, suffix: str = "", bench: str = "mine", date: str | None = None) -> BenchItem:
    meta = {} if date is None else {"release_date": date}
    return BenchItem(item_id=f"{bench}/{cluster}{suffix}", benchmark=bench, cluster=cluster, prompt="p",
                     source_text="s", payload=1, meta=meta)


def test_spec_validation():
    assert RoleSpec().to_json() == {"steer": 0.3, "gate": 0.5, "sealed": 0.2, "after": None, "after_role": "sealed"}
    assert RoleSpec.from_mapping(None) == RoleSpec()
    assert RoleSpec.from_mapping({"steer": 0.1, "gate": 0.2, "sealed": 0.7}).sealed == 0.7
    assert RoleSpec.from_mapping({"steer": 0, "gate": 1, "sealed": 0}).gate == 1
    with pytest.raises(RoleError, match="must be 1"):
        RoleSpec(steer=0.5, gate=0.5, sealed=0.5)
    with pytest.raises(RoleError, match="fraction in"):
        RoleSpec(steer=-0.1, gate=0.6, sealed=0.5)
    with pytest.raises(RoleError, match="fraction in"):
        RoleSpec(steer=True, gate=0.0, sealed=0.0)
    with pytest.raises(RoleError, match="all of steer, gate and sealed"):
        RoleSpec.from_mapping({"steer": 0.5})
    with pytest.raises(RoleError, match="unknown key"):
        RoleSpec.from_mapping({"train": 1.0})
    with pytest.raises(RoleError, match="mapping"):
        RoleSpec.from_mapping([0.3, 0.5, 0.2])
    with pytest.raises(RoleError, match="after_role"):
        RoleSpec(after="2026-01-01", after_role="steer")  # new material must never be spent on steering
    with pytest.raises(RoleError, match="ISO date"):
        RoleSpec(after="January 2026")


def test_cut_off_accepts_a_yaml_date_and_keeps_fractions():
    spec = RoleSpec.from_mapping({"after": datetime.date(2026, 3, 1), "after_role": "gate"})
    assert spec.after == "2026-03-01" and spec.after_role == "gate" and spec.steer == 0.3
    assert RoleSpec.from_mapping({"after": None}) == RoleSpec()
    assert RoleSpec.from_mapping(spec) is spec


def test_role_is_a_pure_function_of_benchmark_and_cluster():
    digest = hashlib.sha256(f"{roles.ROLE_SALT}:mine:c7".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2.0**64
    assert roles.unit_hash("mine", "c7") == u
    expected = "sealed" if u < 0.2 else "gate" if u < 0.7 else "steer"
    assert roles.hashed_role("mine", "c7") == expected == roles.role_of(item("c7"))
    # The salt is part of the definition of the sealed role: changing it would leak sealed items.
    assert roles.ROLE_SALT == "rsi-user-roles-v1"
    assert {roles.hashed_role("mine", str(i)) for i in range(60)} == set(ROLES)
    assert any(roles.hashed_role("a", str(i)) != roles.hashed_role("b", str(i)) for i in range(60))


@pytest.mark.parametrize("fractions", [(0.3, 0.5, 0.2), (0.1, 0.1, 0.8), (0.0, 1.0, 0.0), (0.5, 0.0, 0.5)])
def test_fractions_are_respected_in_expectation(fractions):
    spec = RoleSpec(*fractions)
    items = [item(f"c{i}") for i in range(3000)]
    count = Counter(roles.assign(items, spec).values())
    for role, frac in zip(ROLES, fractions):
        assert abs(count[role] / 3000 - frac) < 0.03
        if frac == 0.0:
            assert count[role] == 0


def test_split_is_a_partition_and_clusters_stay_together():
    items = [item(f"c{i // 3}", f"-{i % 3}") for i in range(600)]  # three items per cluster
    parts = roles.split(items)
    assert sum(len(v) for v in parts.values()) == 600
    ids = [it.item_id for v in parts.values() for it in v]
    assert len(set(ids)) == 600
    by_cluster: dict[str, set[str]] = {}
    for role, part in parts.items():
        for it in part:
            by_cluster.setdefault(it.cluster, set()).add(role)
    assert all(len(r) == 1 for r in by_cluster.values())
    assert roles.select_role(items, "gate") == parts["gate"]
    count = roles.counts(items)
    assert count["gate"] == {"items": len(parts["gate"]), "clusters": len(parts["gate"]) // 3}
    with pytest.raises(RoleError):
        roles.select_role(items, "train")


def test_membership_never_moves_when_items_are_added():
    small = [item(f"c{i}") for i in range(200)]
    before = roles.assign(small)
    grown = small + [item(f"new{i}") for i in range(500)] + [item("c5", "-extra")]
    after = roles.assign(grown)
    assert all(after[k] == v for k, v in before.items())
    assert after["mine/c5-extra"] == before["mine/c5"]  # a new item of an old cluster joins its role
    assert roles.moved(before, after) == {}
    # what does move items is a different spec, which is why an installed spec is frozen
    other = roles.assign(small, RoleSpec(0.6, 0.2, 0.2))
    assert roles.moved(before, other) and all(a != b for a, b in roles.moved(before, other).values())


def test_release_date_rule_overrides_the_hash():
    spec = RoleSpec(after="2026-01-31")
    old = [item(f"c{i}", date="2025-06-01") for i in range(200)]
    new = [item(f"n{i}", date="2026-02-01") for i in range(200)]
    assigned = roles.assign(old + new, spec)
    assert {assigned[it.item_id] for it in new} == {"sealed"}
    assert {assigned[it.item_id] for it in old} == set(ROLES)  # older items keep the hashed split
    assert all(assigned[it.item_id] == roles.hashed_role("mine", it.cluster, spec) for it in old)
    assert roles.role_of(item("edge", date="2026-01-31"), spec) == roles.hashed_role("mine", "edge")  # not after
    gate_spec = RoleSpec(after="2026-01-31", after_role="gate")
    assert {roles.role_of(it, gate_spec) for it in new} == {"gate"}
    # the LiveCodeBench adapter calls the field "date"
    lcb_style = BenchItem("mine/x", "mine", "x", "p", "s", meta={"date": "2026-05-05"})
    assert roles.role_of(lcb_style, spec) == "sealed"


def test_release_date_rule_needs_dates_and_whole_clusters():
    spec = RoleSpec(after="2026-01-31")
    with pytest.raises(RoleError, match="no release_date"):
        roles.role_of(item("c1"), spec)
    assert roles.role_of(item("c1")) in ROLES  # without a cut-off a date is not needed
    steer_cluster = next(f"c{i}" for i in range(100) if roles.hashed_role("mine", f"c{i}") == "steer")
    torn = [item(steer_cluster, "-a", date="2025-01-01"), item(steer_cluster, "-b", date="2026-06-01")]
    with pytest.raises(RoleError, match="both sides of the cut-off"):
        roles.assign(torn, spec)
    with pytest.raises(RoleError, match="ISO date"):
        roles.role_of(item("c1", date="yesterday"), spec)
