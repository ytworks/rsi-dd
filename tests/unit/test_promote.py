import dataclasses
import inspect
import random

import pytest

from rsi.eval.harness import ItemResult, pair
from rsi.eval.promote import (
    DEFAULT_CONFIG,
    INSUFFICIENT,
    PromotionConfig,
    PublicBenchBound,
    SkillRequirement,
    SuiteRequirement,
    TargetSpec,
    decide,
)
from rsi.eval.stats import (
    PairedItem,
    TokenPair,
    min_detectable_diff,
    token_reduction_bound,
)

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
    assert set(inspect.signature(decide).parameters) == {"cand", "parent", "best_ancestor", "public_bench", "config",
                                                         "target"}
    assert (DEFAULT_CONFIG.general_margin, DEFAULT_CONFIG.skill_margin, DEFAULT_CONFIG.min_target_items,
            DEFAULT_CONFIG.min_target_clusters) == (-0.01, -0.05, 2, 2)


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


# ------------------------------------------------------------------ specialised decisions (a designated target)

def target_results(rng, p, n=200, bench="mine", tokens=1000.0, clusters=20):
    """One model on the designated target (domain `target:<bench>`, as `as_main_results` relabels it); `p` maps a
    skill to an accuracy; item ids are `<bench>/<skill>-<i>`. Wall time and tokens are fixed per call."""
    return [ItemResult(f"{bench}/{skill}-{i}", f"target:{bench}", f"{bench}:{skill}.t{i % clusters}", None, "m", s,
                       rng.random() < p[skill], int(tokens), 10.0)
            for skill in sorted(p) for i in range(n) for s in SEEDS]


def general_results(rng, p, n=200, tokens=1000.0):
    return [dataclasses.replace(r, out_tokens=int(tokens), wall_s=10.0) for r in synth(rng, p, n=n)]


def spec_of(results, *, skills=(), min_items=1, min_clusters=1, insufficient=()):
    suite = SuiteRequirement("mine", ("mine",), min_items, min_clusters, tuple(SkillRequirement(s) for s in skills))
    return TargetSpec((suite,), {r.task_id: r.task_id.split("/")[1].split("-")[0] for r in results},
                      tuple(insufficient))


def test_explicit_retention_suites_need_independent_noninferiority_evidence():
    rng = random.Random(89)
    gp = general_results(rng, {"math": 1.0}, n=40)
    tp = target_results(rng, {"x": 0.0}, n=40)
    tc = target_results(rng, {"x": 1.0}, n=40)
    spec = dataclasses.replace(spec_of(tp), retain={"multiturn:tool_use": 2.0})
    spec = TargetSpec.from_json(spec.to_json())
    assert decide(gp + tc, gp + tp, config=FAST, target=spec).branch == INSUFFICIENT
    all_general = dataclasses.replace(spec, retain={"procedural_gate": 2.0})
    assert decide(gp + tc, gp + tp, config=FAST, target=all_general).branch == INSUFFICIENT
    tools = [dataclasses.replace(r, task_id="tools/" + r.task_id, domain="retain:multiturn:tool_use")
             for r in gp]
    assert decide(gp + tc + tools, gp + tp + tools, config=FAST, target=spec).promote
    broken = [dataclasses.replace(r, correct=False) for r in tools]
    d = decide(gp + tc + broken, gp + tp + tools, config=FAST, target=spec)
    assert not d.promote and not d.check("retain.multiturn:tool_use").passed


def test_a_general_only_gain_is_not_a_specialised_promotion():
    """Review 4810811440: 40 general and 40 target items; the target stays at 50%, the general gate goes
    50% -> 100%. The old rule promoted through `main` (macro over both); the target alone decides now."""
    rng = random.Random(20)
    gp = general_results(rng, {"a": 0.5}, n=40)
    gc = [dataclasses.replace(r, correct=True) for r in gp]
    tp = target_results(rng, {"x": 0.5}, n=40)
    for target in (None, spec_of(tp)):  # implicit (the results carry target domains) and explicit
        d = decide(gc + tp, gp + tp, config=FAST, target=target)
        assert not d.promote and d.branch == "none" and not d.check("main").passed
        assert d.check("main").estimate == 0 and "designated target" in d.check("main").note
        assert d.check("general").passed and d.check("general").estimate > 0.4  # reported, not a branch
        assert not d.check("efficiency.tokens").passed
    # the same general gain without a designated target is a main-branch promotion, as before
    assert decide(gc, gp, config=FAST).branch == "main"


def test_no_target_data_is_insufficient_evidence_and_the_current_checkpoint_stays():
    """Acceptance (a): zero specialised items."""
    rng = random.Random(21)
    gp = general_results(rng, {"a": 0.5, "b": 0.5})
    gc = general_results(rng, {"a": 0.8, "b": 0.8})
    d = decide(gc, gp, config=FAST, target=spec_of([]))
    assert not d.promote and d.branch == INSUFFICIENT and d.status == INSUFFICIENT
    assert not d.check("evidence.mine").passed and d.reasons[-1] == "INSUFFICIENT_EVIDENCE"
    assert "0 item(s) in 0 cluster(s)" in d.check("evidence.mine").note
    assert not any(c.name == "main" for c in d.checks)  # nothing is judged without the evidence


def test_the_evidence_rule_counts_items_and_clusters_and_the_plans_findings():
    rng = random.Random(22)
    tp = target_results(rng, {"x": 0.5}, n=30, clusters=1)  # one cluster: no CI over clusters exists
    tc = target_results(rng, {"x": 0.9}, n=30, clusters=1)
    d = decide(tc, tp, config=FAST)
    assert d.branch == INSUFFICIENT and "30 item(s) in 1 cluster(s)" in d.check("evidence.mine").note
    tp, tc = (target_results(rng, {"x": q}, n=30, clusters=10) for q in (0.5, 0.9))
    assert decide(tc, tp, config=FAST).branch == "main"
    assert decide(tc, tp, config=FAST, target=spec_of(tp, min_items=31)).branch == INSUFFICIENT
    assert decide(tc, tp, config=FAST, target=spec_of(tp, min_clusters=11)).branch == INSUFFICIENT
    floors = PromotionConfig(n_boot=300, min_target_items=31)
    assert decide(tc, tp, config=floors).branch == INSUFFICIENT  # the config's floor applies whatever a suite says
    planned = decide(tc, tp, config=FAST, target=spec_of(tp, insufficient=("the request budget ...",)))
    assert planned.branch == INSUFFICIENT and not planned.check("evidence.plan").passed
    # a required skill with too few items
    d = decide(tc, tp, config=FAST, target=spec_of(tp, skills=("x", "y")))
    assert d.branch == INSUFFICIENT and not d.check("evidence.mine:y").passed and d.check("evidence.mine:x").passed
    spec = spec_of(tp, skills=("x",), min_items=3, insufficient=("n/a",))
    assert TargetSpec.from_json(spec.to_json()) == spec


def test_flat_target_with_a_general_gain_is_rejected():
    """Acceptance (b): the target does not move, only general capability improves."""
    rng = random.Random(23)
    gp = general_results(rng, {"a": 0.5, "b": 0.6})
    gc = general_results(rng, {"a": 0.8, "b": 0.9})
    tp = target_results(rng, {"x": 0.5, "y": 0.6}, n=300)
    tc = [dataclasses.replace(r) for r in tp]  # the same outcomes on every target item
    d = decide(gc + tc, gp + tp, config=FAST, target=spec_of(tp, skills=("x", "y")))
    assert not d.promote and d.branch == "none"
    assert d.check("general").passed and all(d.check(f"skill.mine:{s}").passed for s in "xy")


def test_a_regressing_important_skill_blocks_a_target_gain():
    """Acceptance (c): the target improves overall but one required skill regresses."""
    rng = random.Random(24)
    gp = general_results(rng, {"a": 0.6})
    tp = target_results(rng, {"x": 0.5, "y": 0.5, "z": 0.5}, n=300)
    tc = target_results(rng, {"x": 0.75, "y": 0.75, "z": 0.35}, n=300)
    d = decide(gp + tc, gp + tp, config=FAST, target=spec_of(tp, skills=("x", "y", "z")))
    assert d.check("main").passed and d.branch == "main" and not d.promote
    assert not d.check("skill.mine:z").passed and d.check("skill.mine:z").estimate < -0.1
    assert d.check("skill.mine:x").passed and any(r.startswith("guard failed: skill.mine:z") for r in d.reasons)
    # without z among the required skills the same results are a promotion: the skill guard decided
    assert decide(gp + tc, gp + tp, config=FAST, target=spec_of(tp, skills=("x", "y"))).promote


def test_a_cheaper_target_at_the_same_accuracy_is_promoted_only_through_the_efficiency_branch():
    """Acceptance (d): the target's accuracy holds and its solve cost drops; a saving on the general
    results alone is not a target efficiency gain."""
    rng = random.Random(25)
    gp = general_results(rng, {"a": 0.6, "b": 0.7})
    tp = target_results(rng, {"x": 0.6, "y": 0.7}, n=300)
    cheap_t = [dataclasses.replace(r, out_tokens=int(r.out_tokens * 0.7)) for r in tp]
    d = decide(gp + cheap_t, gp + tp, config=FAST, target=spec_of(tp, skills=("x", "y")))
    assert d.promote and d.branch == "efficiency" and not d.check("main").passed
    tok = d.check("efficiency.tokens")
    assert tok.estimate == pytest.approx(0.3, abs=0.01) and "designated target" in tok.note
    cheap_g = [dataclasses.replace(r, out_tokens=int(r.out_tokens * 0.7)) for r in gp]
    d = decide(cheap_g + tp, gp + tp, config=FAST, target=spec_of(tp, skills=("x", "y")))
    assert not d.promote and d.branch == "none" and not d.check("efficiency.tokens").passed


def test_general_retention_and_the_ancestor_anchors_are_kept_for_a_target_gain():
    rng = random.Random(26)
    gp = general_results(rng, {"a": 0.7, "b": 0.7})
    tp = target_results(rng, {"x": 0.5}, n=300)
    tc = target_results(rng, {"x": 0.8}, n=300)
    assert decide(gp + tc, gp + tp, config=FAST).promote
    worse = general_results(rng, {"a": 0.55, "b": 0.55})  # the target gain cost general capability
    d = decide(worse + tc, gp + tp, config=FAST)
    assert d.branch == "main" and not d.promote and not d.check("general").passed
    best_t = target_results(rng, {"x": 0.95}, n=300)
    d = decide(gp + tc, gp + tp, best_ancestor=gp + best_t, config=FAST)
    assert not d.check("ancestor").passed and d.check("ancestor.general").passed and not d.promote
