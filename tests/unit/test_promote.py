import dataclasses
import inspect
import random

import pytest

from rsi.eval.harness import ItemResult, pair
from rsi.eval.promote import DEFAULT_CONFIG, PromotionConfig, PublicBenchBound, decide
from rsi.eval.stats import PairedItem, TokenPair, min_detectable_diff, token_reduction_bound

FAST = PromotionConfig(n_boot=300)
SEEDS = (1, 2, 3)


def synth(rng, p, n=400, tokens=1000.0, wall=10.0, trunc=0.0, clusters=20):
    """Results for one model; `p` maps domain -> accuracy. Items are identical across calls."""
    out = []
    for d in sorted(p):
        for i in range(n):
            for s in SEEDS:
                truncated = rng.random() < trunc
                correct = (not truncated) and rng.random() < p[d]
                out.append(ItemResult(f"{d}-{i}", d, f"{d}.t{i % clusters}", i % 3, "m", s, correct,
                                      int(tokens * rng.uniform(0.8, 1.2)), wall * rng.uniform(0.5, 1.5), truncated))
    return out


def same_ability(rng, parent, token_scale):
    """A candidate with exactly the parent's outcomes and scaled token use."""
    return [dataclasses.replace(r, out_tokens=int(r.out_tokens * token_scale * rng.uniform(0.9, 1.1))) for r in parent]


def test_thresholds_live_only_in_the_frozen_config():
    assert DEFAULT_CONFIG.alpha == pytest.approx(0.05 / 6)
    assert (DEFAULT_CONFIG.domain_margin, DEFAULT_CONFIG.ancestor_margin, DEFAULT_CONFIG.efficiency_acc_margin,
            DEFAULT_CONFIG.efficiency_token_reduction, DEFAULT_CONFIG.wall_ratio_max) == (-0.02, -0.01, -0.01, 0.10, 1.05)
    with pytest.raises(dataclasses.FrozenInstanceError):
        DEFAULT_CONFIG.domain_margin = -1.0
    assert set(inspect.signature(decide).parameters) == {"cand", "parent", "best_ancestor", "public_bench", "config"}


def test_clear_win_promotes_on_main_branch():
    rng = random.Random(1)
    parent = synth(rng, {"a": 0.6, "b": 0.5, "c": 0.7})
    cand = synth(rng, {"a": 0.72, "b": 0.62, "c": 0.8})
    d = decide(cand, parent, config=FAST)
    assert d.promote and d.branch == "main"
    assert all(c.passed for c in d.checks if c.name != "efficiency.tokens")
    main = d.check("main")
    assert main.estimate == pytest.approx(0.113, abs=0.03) and 0 < main.bound < main.estimate
    assert {c.name for c in d.checks} >= {"main", "efficiency.accuracy", "efficiency.tokens", "domain.a", "domain.b",
                                         "domain.c", "ancestor", "public_veto", "wall_time", "quality.truncated",
                                         "quality.format_violation", "quality.failed"}
    assert d.reasons[-1] == "PROMOTE" and d.alpha == pytest.approx(0.05 / 6)


def test_null_effect_rarely_promotes():
    cfg = PromotionConfig(n_generations=1, n_boot=150)  # alpha = 0.05
    rng = random.Random(2)
    trials, main_hits, promotions = 40, 0, 0
    for _ in range(trials):
        parent = synth(rng, {"a": 0.6, "b": 0.6}, n=100)
        cand = synth(rng, {"a": 0.6, "b": 0.6}, n=100)
        d = decide(cand, parent, config=cfg)
        main_hits += d.check("main").passed
        promotions += d.promote
        assert d.branch != "efficiency"
    assert main_hits <= 6  # nominal 2 of 40
    assert promotions <= main_hits


def test_win_with_one_regressing_domain_is_rejected():
    rng = random.Random(3)
    parent = synth(rng, {"a": 0.5, "b": 0.5, "c": 0.6})
    cand = synth(rng, {"a": 0.68, "b": 0.68, "c": 0.48})
    d = decide(cand, parent, config=FAST)
    assert d.check("main").passed and d.branch == "main"
    assert not d.check("domain.c").passed and d.check("domain.a").passed
    assert not d.promote
    assert any(r.startswith("guard failed: domain.c") for r in d.reasons) and d.reasons[-1] == "REJECT"


def test_efficiency_only_win_promotes_via_efficiency_branch():
    rng = random.Random(4)
    parent = synth(rng, {"a": 0.6, "b": 0.7})
    d = decide(same_ability(rng, parent, 0.8), parent, config=FAST)
    assert d.promote and d.branch == "efficiency"
    assert not d.check("main").passed
    tok = d.check("efficiency.tokens")
    assert tok.estimate == pytest.approx(0.2, abs=0.01) and 0.10 <= tok.bound <= tok.estimate + 1e-9


def test_small_token_saving_or_accuracy_drop_does_not_use_efficiency_branch():
    rng = random.Random(5)
    parent = synth(rng, {"a": 0.6, "b": 0.7})
    d = decide(same_ability(rng, parent, 0.95), parent, config=FAST)
    assert not d.promote and d.branch == "none" and not d.check("efficiency.tokens").passed
    worse = synth(rng, {"a": 0.55, "b": 0.65}, tokens=500.0)
    d = decide(worse, parent, config=FAST)
    assert not d.promote and d.check("efficiency.tokens").passed and not d.check("efficiency.accuracy").passed


def test_regression_against_best_ancestor_is_rejected():
    rng = random.Random(6)
    parent = synth(rng, {"a": 0.5, "b": 0.5})
    best = synth(rng, {"a": 0.7, "b": 0.7})
    cand = synth(rng, {"a": 0.62, "b": 0.62})
    assert decide(cand, parent, config=FAST).promote
    d = decide(cand, parent, best_ancestor=best, config=FAST)
    assert d.branch == "main" and not d.check("ancestor").passed and not d.promote
    assert decide(cand, parent, best_ancestor=parent, config=FAST).promote


def test_public_veto_wall_time_and_truncation_guards():
    rng = random.Random(7)
    parent = synth(rng, {"a": 0.5, "b": 0.5})
    cand = synth(rng, {"a": 0.65, "b": 0.65})
    assert decide(cand, parent, public_bench=PublicBenchBound(-0.01, 0.02), config=FAST).promote
    d = decide(cand, parent, public_bench=PublicBenchBound(-0.06, -0.01), config=FAST)
    assert not d.promote and not d.check("public_veto").passed

    slow = synth(rng, {"a": 0.65, "b": 0.65}, wall=12.0)
    d = decide(slow, parent, config=FAST)
    assert not d.promote and not d.check("wall_time").passed
    assert d.check("wall_time").estimate == pytest.approx(1.2, abs=0.08)

    cut = synth(rng, {"a": 0.7, "b": 0.7}, trunc=0.06)
    d = decide(cut, parent, config=FAST)
    assert d.check("main").passed and not d.check("quality.truncated").passed and not d.promote
    assert d.check("quality.truncated").estimate == pytest.approx(-0.06, abs=0.02)


def test_mismatched_results_are_an_error():
    rng = random.Random(8)
    parent = synth(rng, {"a": 0.5}, n=30)
    with pytest.raises(ValueError):
        decide(parent[3:], parent, config=FAST)


def test_token_reduction_bound():
    rng = random.Random(9)
    pairs = [TokenPair("d", f"t{i % 10}", 700 * rng.uniform(0.8, 1.2), 1000.0) for i in range(300)]
    b = token_reduction_bound(pairs, alpha=0.05, n_boot=300)
    assert b.estimate == pytest.approx(0.3, abs=0.02) and b.lower <= b.estimate and b.lower > 0.25
    with pytest.raises(ValueError):
        token_reduction_bound([], alpha=0.05)


def test_min_detectable_diff():
    rng = random.Random(10)
    # independent Bernoulli(0.5) scores, 3 seeds: per-item difference variance = 2 * 0.25 / 3
    items = [PairedItem("d", f"t{i % 30}", tuple(float(rng.random() < 0.5) for _ in range(3)),
                        tuple(float(rng.random() < 0.5) for _ in range(3))) for i in range(3000)]
    mdd = min_detectable_diff(items, n_per_domain=2000, alpha=0.05)
    assert mdd == pytest.approx((1.6449 + 0.8416) * (1 / 6 / 2000) ** 0.5, rel=0.12)
    assert min_detectable_diff(items, 8000, 0.05) < mdd < min_detectable_diff(items, 2000, 0.05 / 6)
    two = items + [dataclasses.replace(it, domain="e") for it in items]
    assert min_detectable_diff(two, 2000, 0.05) == pytest.approx(mdd / 2**0.5, rel=0.05)
    # a template-level effect puts a floor under the detectable difference
    shifted = [dataclasses.replace(it, cand=tuple(1.0 for _ in it.cand)) if int(it.cluster[1:]) % 2 else it
               for it in items]
    assert min_detectable_diff(shifted, 10**9, 0.05) > 0.05
    with pytest.raises(ValueError):
        min_detectable_diff([], 10, 0.05)


def test_pair_feeds_min_detectable_diff():
    rng = random.Random(11)
    parent = synth(rng, {"a": 0.6}, n=200)
    cand = synth(rng, {"a": 0.6}, n=200)
    assert 0 < min_detectable_diff(pair(cand, parent), 6000, DEFAULT_CONFIG.alpha) < 0.05
