"""Rasch ability scale for reporting (rsi/eval/ability.py)."""
import math
import random

import pytest

from rsi.eval import ability
from rsi.eval.harness import ItemResult

DOMAINS = ("algebra", "counting")
TEMPLATES = [(d, f"{d}.t{k}") for d in DOMAINS for k in range(8)]


def true_b(template: str, level: int) -> float:
    return (int(template[-1]) - 3.5) * 0.4 + (level - 1) * 1.2


def simulate(theta: float, ckpt: str, seed: int, n_per_cell: int = 60, failed_every: int = 0) -> list[ItemResult]:
    rng = random.Random(seed)
    out = []
    for domain, tpl in TEMPLATES:
        for level in range(3):
            p = 1 / (1 + math.exp(-(theta - true_b(tpl, level))))
            for i in range(n_per_cell):
                failed = bool(failed_every) and i % failed_every == 0
                out.append(ItemResult(task_id=f"{tpl}-{level}-{i}", domain=domain, cluster=tpl, difficulty=level,
                                      ckpt=ckpt, seed=0, correct=not failed and rng.random() < p, out_tokens=10,
                                      wall_s=1.0, failed=failed))
    return out


@pytest.fixture(scope="module")
def table():
    return ability.fit_difficulty(simulate(0.0, "base", seed=1, n_per_cell=300))


def test_difficulties_follow_the_generators_parameters(table):
    assert table.base_ckpt == "base" and len(table.cells) == len(TEMPLATES) * 3
    for (tpl, level), (b, n, k) in table.cells.items():
        assert n == 300 and abs(b - true_b(tpl, level)) < 0.6
    # harder level, larger difficulty, for every template
    assert all(table.cells[(t, 0)][0] < table.cells[(t, 1)][0] < table.cells[(t, 2)][0] for _, t in TEMPLATES)
    back = ability.DifficultyTable.from_json(table.to_json())
    assert back == table
    with pytest.raises(ValueError, match="version"):
        ability.DifficultyTable.from_json({**table.to_json(), "version": "other"})


def test_base_model_is_the_origin_and_known_abilities_are_recovered(table):
    base = ability.estimate_ability(simulate(0.0, "base", seed=2), table, n_boot=300)
    assert abs(base.theta) < 0.15 and base.lower < 0 < base.upper and not base.clamped
    for theta in (-1.0, 0.8, 2.0):
        a = ability.estimate_ability(simulate(theta, "m", seed=3), table, n_boot=300)
        assert abs(a.theta - theta) < 0.25 and a.lower <= a.theta <= a.upper
        assert a.lower - 0.2 < theta < a.upper + 0.2 and a.upper - a.lower < 1.0
        assert a.n_results == len(TEMPLATES) * 3 * 60 and a.n_unscaled == 0 and a.conf == 0.95


def test_the_scale_separates_models_that_accuracy_cannot(table):
    """Near the ceiling two models differ by little accuracy and by a clear margin in logits."""
    strong, stronger = simulate(3.0, "a", seed=4), simulate(4.0, "b", seed=5)
    acc = [sum(r.correct for r in rs) / len(rs) for rs in (strong, stronger)]
    assert acc[1] - acc[0] < 0.08
    g = ability.ability_gain(stronger, strong, table, n_boot=300)
    assert 0.6 < g.estimate < 1.4 and g.lower > 0.3 and g.lower <= g.estimate <= g.upper
    same = ability.ability_gain(strong, strong, table, n_boot=50)
    assert same.estimate == 0 and same.lower == 0 and same.upper == 0


def test_estimate_is_deterministic_and_monotone_in_the_results(table):
    rs = simulate(0.5, "m", seed=6)
    a = ability.estimate_ability(rs, table, n_boot=100, seed=7)
    assert a == ability.estimate_ability(rs, table, n_boot=100, seed=7)
    flipped = [r if r.correct or i % 10 else ItemResult(**{**r.__dict__, "correct": True}) for i, r in enumerate(rs)]
    assert ability.estimate_ability(flipped, table, n_boot=10).theta > a.theta


def test_all_or_nothing_is_clamped_not_infinite(table):
    rs = simulate(0.0, "m", seed=8)
    top = ability.estimate_ability([ItemResult(**{**r.__dict__, "correct": True}) for r in rs], table, n_boot=20)
    bottom = ability.estimate_ability([ItemResult(**{**r.__dict__, "correct": False}) for r in rs], table, n_boot=20)
    assert top.theta == ability.THETA_MAX and top.clamped and top.upper == ability.THETA_MAX
    assert bottom.theta == -ability.THETA_MAX and bottom.clamped


def test_failed_requests_and_unscaled_cells_are_left_out(table):
    rs = simulate(1.0, "m", seed=9, failed_every=4)
    a = ability.estimate_ability(rs, table, n_boot=100)
    assert a.n_results == sum(not r.failed for r in rs) and abs(a.theta - 1.0) < 0.3  # failures do not count as wrong
    extra = [ItemResult(task_id=f"new-{i}", domain="algebra", cluster="algebra.new", difficulty=0, ckpt="m", seed=0,
                        correct=False, out_tokens=1, wall_s=1.0) for i in range(50)]
    b = ability.estimate_ability(rs + extra, table, n_boot=100)
    assert b.n_unscaled == 50 and b.theta == a.theta
    with pytest.raises(ValueError, match="fitted difficulty"):
        ability.estimate_ability(extra, table)
    with pytest.raises(ValueError, match="share no template"):
        ability.ability_gain(extra, rs, table)


def test_fit_needs_one_model_and_usable_results():
    with pytest.raises(ValueError, match="one model"):
        ability.fit_difficulty(simulate(0.0, "a", 1, 5) + simulate(0.0, "b", 1, 5))
    with pytest.raises(ValueError, match="no usable results"):
        ability.fit_difficulty([])
    with pytest.raises(ValueError, match="conf"):
        ability.estimate_ability(simulate(0.0, "a", 1, 5), ability.fit_difficulty(simulate(0.0, "a", 1, 5)), conf=1.0)
    # a cell the base model never (or always) solves keeps a finite difficulty
    never = [ItemResult(task_id=str(i), domain="d", cluster="t", difficulty=2, ckpt="base", seed=0, correct=False,
                        out_tokens=1, wall_s=1.0) for i in range(20)]
    b = ability.fit_difficulty(never).cells[("t", 2)][0]
    assert b == pytest.approx(math.log(20.5 / 0.5)) and math.isfinite(b)
