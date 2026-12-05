import random

import pytest

from rsi.eval.stats import PairedItem, paired_bounds


def make(rng, n, p_parent, p_cand, domain="d", seeds=3, clusters=50):
    items = []
    for i in range(n):
        items.append(
            PairedItem(
                domain=domain,
                cluster=f"{domain}-t{i % clusters}",
                cand=tuple(float(rng.random() < p_cand) for _ in range(seeds)),
                parent=tuple(float(rng.random() < p_parent) for _ in range(seeds)),
            )
        )
    return items


def test_clear_improvement_has_positive_lower_bound():
    rng = random.Random(1)
    macro, per = paired_bounds(make(rng, 2000, 0.5, 0.6), alpha=0.05, n_boot=400)
    assert macro.estimate == pytest.approx(0.1, abs=0.03)
    assert macro.lower > 0
    assert per["d"].lower <= per["d"].estimate


def test_macro_average_weights_domains_equally():
    rng = random.Random(2)
    items = make(rng, 3000, 0.5, 0.5, "big") + make(rng, 300, 0.2, 0.6, "small")
    macro, per = paired_bounds(items, alpha=0.05, n_boot=200)
    assert macro.estimate == pytest.approx((per["big"].estimate + per["small"].estimate) / 2)
    assert macro.estimate > 0.15  # pooled by item count it would be about 0.04


def test_false_promotion_rate_is_near_alpha():
    # With no true difference, the lower bound should exceed 0 in roughly alpha of trials.
    rng = random.Random(3)
    trials, hits = 200, 0
    for t in range(trials):
        macro, _ = paired_bounds(make(rng, 300, 0.5, 0.5), alpha=0.05, n_boot=200, seed=t)
        hits += macro.lower > 0
    assert hits / trials < 0.12


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        paired_bounds([], alpha=0.05)
    with pytest.raises(ValueError):
        PairedItem("d", "c", (1.0,), (1.0, 0.0))
