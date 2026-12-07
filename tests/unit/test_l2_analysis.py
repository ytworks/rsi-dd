"""Level 2 measures on synthetic results with a known truth."""
import dataclasses
import json
import random

import pytest

from rsi.eval import l2
from rsi.eval.harness import ItemResult
from rsi.pipeline.testing import synthetic_results


def results(accuracy: float, *, n=600, noise=None, seeds=(1, 2)) -> list[ItemResult]:
    """Item i has a fixed difficulty u_i; it is solved iff u_i < accuracy (coupled across models).
    With `noise` (a seed) each cell is flipped with probability 0.1: an independent training run."""
    shared = random.Random(7)
    own = random.Random(noise)
    out = []
    for dom in ("alpha", "beta", "gamma"):
        for i in range(n // 3):
            u = shared.random()
            for s in seeds:
                ok = u < accuracy
                if noise is not None and own.random() < 0.1:
                    ok = not ok
                out.append(ItemResult(task_id=f"{dom}-{i}", domain=dom, cluster=f"{dom}.t{i % 20}", difficulty=i % 3,
                                      ckpt="m", seed=s, correct=ok, out_tokens=100, wall_s=1.0))
    return out


KW = dict(n_boot=300, seed=3)


def test_self_gain_and_its_bounds():
    g = l2.self_gain(results(0.50), results(0.58), **KW)
    assert g.scale == "accuracy" and g.n_items == 600 and g.n_train_seeds == 1
    assert 0.04 < g.lower < g.estimate < g.upper < 0.13 and g.estimate == pytest.approx(0.08, abs=0.03)
    none = l2.self_gain(results(0.5, noise=1), results(0.5, noise=2), **KW)
    assert none.lower < 0 < none.upper
    with pytest.raises(ValueError):  # not the same items
        l2.self_gain(results(0.5, n=300), results(0.6), **KW)
    with pytest.raises(ValueError):
        l2.self_gain(results(0.5), results(0.6), alpha=0.7)


def test_self_gain_trend_tells_a_steady_gain_from_a_shrinking_one():
    steady = l2.self_gain_trend({g: (results(0.4 + 0.05 * g), results(0.45 + 0.05 * g)) for g in range(4)}, **KW)
    assert set(steady.gains) == {0, 1, 2, 3} and abs(steady.slope) < 0.01 and steady.lower < 0.005
    fading = l2.self_gain_trend({g: (results(0.4), results(0.4 + 0.12 - 0.04 * g)) for g in range(4)}, **KW)
    assert fading.slope == pytest.approx(-0.04, abs=0.015) and fading.lower < 0 and not fading.not_slowing
    growing = l2.self_gain_trend({g: (results(0.4), results(0.42 + 0.04 * g)) for g in range(4)}, **KW)
    assert growing.lower > 0 and growing.not_slowing
    with pytest.raises(ValueError):
        l2.self_gain_trend({0: (results(0.4), results(0.5))})


def test_self_gain_uses_every_training_seed_paired_within_the_seed():
    """Review 4810501707: with several training seeds every seed enters the gain and its bound."""
    before = [results(0.40, noise=40 + s) for s in range(2)]  # M_g as each seed's evaluation saw it
    up, down = results(0.52, noise=50), results(0.30, noise=51)  # seed 1 goes the other way
    both = l2.self_gain(before, [up, down], **KW)
    first = l2.self_gain(before[0], up, **KW)
    assert both.n_train_seeds == 2 and first.n_train_seeds == 1
    assert both.estimate == pytest.approx((first.estimate + l2.self_gain(before[1], down, **KW).estimate) / 2)
    assert both.estimate < first.estimate - 0.05 and both.lower < 0 < first.lower
    assert both.upper - both.lower > 2 * (first.upper - first.lower)  # the seeds disagree: a wider interval
    with pytest.raises(ValueError):
        l2.self_gain(before, [up, down, up], **KW)
    # the trend: a generation whose second seed reverses the gain pulls the slope and its bound down
    steady = {g: ([results(0.4, noise=60 + g)] * 2, [results(0.5, noise=70 + g), results(0.5, noise=80 + g)])
              for g in range(3)}
    t = l2.self_gain_trend(steady, **KW)
    assert all(e.n_train_seeds == 2 for e in t.gains.values()) and abs(t.slope) < 0.02
    worse = dict(steady) | {2: ([results(0.4, noise=62)] * 2, [results(0.5, noise=72), results(0.3, noise=82)])}
    w = l2.self_gain_trend(worse, **KW)
    assert w.gains[2].estimate < t.gains[2].estimate - 0.05 and w.slope < t.slope - 0.02 and w.lower < t.lower
    # with one seed per generation the trend is what it was before seeds were pooled
    one = {g: (b[0], a[0]) for g, (b, a) in steady.items()}
    assert l2.self_gain_trend(one, **KW).slope == pytest.approx(l2.self_gain_trend(
        {g: ([b], [a]) for g, (b, a) in one.items()}, **KW).slope)


def test_improver_ability_separates_teaching_from_data_volume():
    base = results(0.40)
    improver = [results(0.52, noise=10 + s) for s in range(3)]
    control = [results(0.46, noise=20 + s) for s in range(3)]
    ia = l2.improver_ability(base, improver, control, **KW)
    assert ia.improver.n_train_seeds == 3 and ia.improver.lower > 0.05
    assert 0 < ia.control.lower < ia.control.estimate < ia.improver.estimate
    assert ia.residual.estimate == pytest.approx(ia.improver.estimate - ia.control.estimate, abs=1e-9)
    assert ia.residual.lower > 0  # more than the amount of data explains
    same = l2.improver_ability(base, improver, [results(0.52, noise=30 + s) for s in range(3)], **KW)
    assert same.residual.lower < 0 < same.residual.upper
    alone = l2.improver_ability(base, improver[:1], **KW)
    assert alone.control is None and alone.residual is None and alone.improver.n_train_seeds == 1
    with pytest.raises(ValueError):
        l2.difference(improver, control[:2], **KW)


def test_match_control_matches_tokens_per_difficulty_band():
    rng = random.Random(0)
    target = [l2.ExampleStat(f"t{i}", rng.randint(200, 800), rng.choice([0.0, 0.125, 0.5, 0.875])) for i in range(60)]
    pool = [l2.ExampleStat(f"p{i}", rng.randint(200, 800), rng.choice([0.0, 0.125, 0.5, 0.875])) for i in range(400)]
    res = l2.match_control(target, pool, seed=1)
    assert res.ok and set(res.selected) <= {e.id for e in pool} and len(set(res.selected)) == len(res.selected)
    by_id = {e.id: e for e in pool}
    for band, row in res.bands.items():
        want = sum(e.tokens for e in target if l2.p_s_band(e.p_s) == band)
        got = sum(by_id[i].tokens for i in res.selected if l2.p_s_band(by_id[i].p_s) == band)
        assert row["target_tokens"] == want and row["matched_tokens"] == got and abs(got - want) <= 0.1 * want
    assert l2.match_control(target, pool, seed=1) == res and l2.match_control(target, pool, seed=2).selected != res.selected
    short = l2.match_control(target, [e for e in pool if e.p_s != 0.5][:40], seed=1)
    assert not short.ok and short.bands[l2.p_s_band(0.5)]["n_matched"] == 0  # the control needs more search
    assert [l2.p_s_band(p) for p in (0.0, 0.2, 0.5, 0.7, 0.9)] == ["b0", "b1", "b2", "b3", "b4"]
    assert l2.match_control([], pool).selected == () and l2.match_control([], pool).ok


def test_branch_points_compare_the_evolved_strategy_with_both_baselines():
    def point(evolved, gen0, rand, g):
        return {"evolved": [results(evolved, noise=100 * g + s) for s in range(2)],
                "gen0": [results(gen0, noise=100 * g + 10 + s) for s in range(2)],
                "random": [results(rand, noise=100 * g + 20 + s) for s in range(2)]}

    plan = dict(branches=(1, 2, 3), seeds=2)
    good = l2.branch_points({g: point(0.60, 0.50, 0.52, g) for g in (1, 2, 3)}, **plan, **KW)
    assert good.n_positive_vs_gen0 == 3 and good.pooled_vs_random.lower > 0 and good.supported
    assert good.complete and good.status == l2.SUPPORTED and not good.missing
    assert good.pooled_vs_gen0.estimate == pytest.approx(sum(e.estimate for e in good.vs_gen0.values()) / 3)
    assert good.pooled_vs_gen0.upper - good.pooled_vs_gen0.lower < good.vs_gen0[1].upper - good.vs_gen0[1].lower
    lucky = l2.branch_points({g: point(0.60, 0.50, 0.60, g) for g in (1, 2, 3)}, **plan, **KW)
    assert lucky.n_positive_vs_gen0 == 3 and not lucky.supported  # no better than random search
    assert lucky.status == l2.NOT_SUPPORTED
    assert l2.branch_points({}, **plan, **KW).status == l2.INCOMPLETE
    with pytest.raises(ValueError):  # a branch point is judged or a control, not both
        l2.branch_points({}, branches=(0, 1), seeds=2, controls=(0,), **KW)


def test_branch_points_are_judged_only_when_every_planned_seed_is_there():
    """Review 4810501634: G3 alone with one seed of each arm used to give supported=True."""
    point = {"evolved": [results(0.65, noise=1)], "gen0": [results(0.50, noise=2)], "random": [results(0.50, noise=3)]}
    e9 = dict(branches=(1, 2, 3, 4, 5, 6), seeds=2)
    alone = l2.branch_points({3: point}, **e9, **KW)
    assert alone.n_positive_vs_gen0 == 1 and alone.pooled_vs_random.lower > 0  # the aggregates are still there
    assert alone.status == l2.INCOMPLETE and not alone.supported and not alone.complete
    assert alone.missing == ("g1: 0 of 2 seeds", "g2: 0 of 2 seeds", "g3: 1 of 2 seeds", "g4: 0 of 2 seeds",
                             "g5: 0 of 2 seeds", "g6: 0 of 2 seeds")
    # every branch point with both seeds: judged
    def full(g):
        return {"evolved": [results(0.65, noise=10 * g + s) for s in range(2)],
                "gen0": [results(0.50, noise=10 * g + 5 + s) for s in range(2)],
                "random": [results(0.50, noise=10 * g + 7 + s) for s in range(2)]}
    done = l2.branch_points({g: full(g) for g in range(1, 7)}, **e9, **KW)
    assert done.complete and done.status == l2.SUPPORTED and done.n_positive_vs_gen0 == 6
    # one arm of one seed missing at one branch point is enough to withhold the judgement
    gap = {g: full(g) for g in range(1, 7)}
    gap[4] = {arm: lists[:1] for arm, lists in gap[4].items()}
    assert l2.branch_points(gap, **e9, **KW).status == l2.INCOMPLETE
    # branch point 0 is a same-condition control: reported, never judged (evolved == gen0 there)
    same = {"evolved": [results(0.5, noise=s) for s in range(2)], "gen0": [results(0.5, noise=s) for s in range(2)],
            "random": [results(0.5, noise=20 + s) for s in range(2)]}
    with_g0 = l2.branch_points({0: same, **{g: full(g) for g in range(1, 7)}}, **e9, controls=(0,), **KW)
    assert with_g0.status == l2.SUPPORTED and set(with_g0.vs_gen0) == set(range(1, 7))
    assert with_g0.same_condition[0]["gen0"].estimate == 0 and 0 not in with_g0.vs_gen0
    assert with_g0.pooled_vs_gen0 == done.pooled_vs_gen0


def test_ability_scale_is_used_when_given_and_optional_otherwise():
    solved = lambda rs: sum(r.correct for r in rs) / len(rs)  # noqa: E731 - a stand-in estimator
    g = l2.self_gain(results(0.5), results(0.6), scale=solved, **KW)
    assert g.scale == "ability" and g.estimate == pytest.approx(0.1, abs=0.03) and g.lower > 0
    assert l2.ability_scale() is None  # no base results, no table
    scale = l2.ability_scale(results(0.5))
    if scale is not None:  # rsi.eval.ability is installed: logits relative to the base model
        assert abs(scale(results(0.5))) < 0.05 and scale(results(0.7)) > 0.3
        assert l2.self_gain(results(0.5), results(0.7), scale=scale, n_boot=50).lower > 0


def test_report_reads_the_result_tree(tmp_path, capsys):
    def write(path, res):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in res))

    d = tmp_path / "l2"
    for g in (0, 1):
        write(d / "l2a" / f"g{g}" / "s0" / "before.jsonl", results(0.4))
        write(d / "l2a" / f"g{g}" / "s0" / "after.jsonl", results(0.45 + 0.05 * g))
        for s in range(2):
            write(d / "l2c" / f"g{g}" / f"s{s}" / "evolved.jsonl", results(0.6, noise=s))
            write(d / "l2c" / f"g{g}" / f"s{s}" / "gen0.jsonl", results(0.5, noise=10 + s))
            write(d / "l2c" / f"g{g}" / f"s{s}" / "random.jsonl", results(0.5, noise=20 + s))
    for s in range(2):
        write(d / "l2b" / "g3" / f"s{s}" / "base.jsonl", results(0.4))
        write(d / "l2b" / "g3" / f"s{s}" / "improver.jsonl", results(0.5, noise=s))
    write(d / "l2b" / "g3" / "s0" / "control.jsonl", results(0.45, noise=5))
    write(d / "l2c" / "g2" / "s0" / "evolved.jsonl", results(0.6))  # an incomplete seed is left out
    rep = l2.report(d, n_boot=100)
    assert rep["scale"] == "accuracy" and set(rep) >= {"l2a", "l2b", "l2c"} and "l2a_gate" not in rep
    assert set(rep["l2a"]["gains"]) == {"0", "1"} and rep["l2a"]["slope"] == pytest.approx(0.05, abs=0.02)
    row = rep["l2b"]["3"]
    assert row["improver"]["n_train_seeds"] == 2 and row["control"]["n_train_seeds"] == 1 and row["residual"]["estimate"] > 0
    # no plan recorded: the estimates are there, the judgement is not
    assert set(rep["l2c"]["vs_gen0"]) == {"0", "1"} and rep["l2c"]["n_positive_vs_gen0"] == 2
    assert rep["l2c"]["status"] == "incomplete" and not rep["l2c"]["supported"] and "no plan" in rep["l2c"]["missing"][0]
    assert rep["l2a"]["complete"] is False and "no plan" in rep["l2a"]["missing"][0]
    # the drivers record the plan before they start (scripts/experiments/l2_*.sh: l2_plan)
    assert l2.main(["plan", "--dir", str(d), "--measure", "l2c", "--gens", "0 1", "--seeds", "2"]) == 0
    assert l2.main(["plan", "--dir", str(d), "--measure", "l2a", "--gens", "0 1", "--seeds", "1"]) == 0
    assert l2.main(["plan", "--dir", str(d), "--measure", "l2b", "--gens", "3", "--seeds", "2"]) == 0
    capsys.readouterr()
    rep = l2.report(d, n_boot=100)
    assert set(rep["l2c"]["vs_gen0"]) == {"0", "1"} and rep["l2c"]["supported"] is True
    assert rep["l2c"]["status"] == "supported" and rep["l2c"]["complete"] and rep["l2c"]["missing"] == []
    assert rep["l2a"]["complete"] and rep["l2b_coverage"]["complete"]
    # a plan for more seeds than are there (a third seed of g3 was planned for L2b): incomplete, listed
    l2.record_plan(d, "l2b", [3], 3)
    assert l2.report(d, n_boot=100)["l2b_coverage"]["missing"] == ["g3: 2 of 3 seeds"]
    assert l2.main(["report", "--dir", str(d), "--n-boot", "50", "--raw"]) == 0
    assert json.loads((d / "summary.json").read_text())["l2c"]["n_positive_vs_gen0"] == 2
    assert json.loads(capsys.readouterr().out)["n_boot"] == 50
    # the summary is what `rsi status` prints
    from rsi.cli import _l2_lines
    lines = _l2_lines(json.loads((d / "summary.json").read_text()))
    assert any(ln.startswith("  L2a self-gain at fixed budget: g0 ") for ln in lines)
    assert any("L2b improver ability I(3)" in ln and "beyond matched data" in ln for ln in lines)
    assert any("positive at 2 of 2 branch points" in ln for ln in lines)
    assert "  L2c branch-point judgement: supported" in lines
    # the requirement only grows: a driver run for one more branch point keeps the earlier ones
    l2.record_plan(d, "l2c", [2], 1)
    assert l2.load_plan(d, "l2c") == {"measure": "l2c", "gens": [0, 1, 2], "seeds": 2, "controls": [], "depth": 1}
    l2.main(["report", "--dir", str(d), "--n-boot", "50", "--raw"])
    lines = _l2_lines(json.loads((d / "summary.json").read_text()))
    assert "  L2c branch-point judgement: incomplete; missing: g2: 0 of 2 seeds" in lines  # g2/s0 lacks two arms
    assert any("positive at 2 of 3 branch points" in ln for ln in lines)
    with pytest.raises(ValueError):
        l2.record_plan(d, "l2c", [3], 2, controls=[1])  # g1 is judged already
    assert l2.main(["plan", "--dir", str(d), "--measure", "l2c", "--gens", "x", "--seeds", "2"]) == 64
    assert len(synthetic_results(0.5)) == 120 and l2.report(tmp_path / "empty") == {"alpha": 0.05, "n_boot": 2000, "scale": "accuracy"}


def test_branch_lines_of_several_generations_are_judged_at_the_planned_depth(tmp_path, capsys):
    """Review 4819754618: a strategy whose effect shows only after some generations. Every arm is a line
    of three generations from M_g; the judgement is made at depth 3, depth 1 is the immediate effect."""
    def write(path, res):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in res))

    d = tmp_path / "l2"
    acc = {1: (0.50, 0.52, 0.50), 2: (0.52, 0.54, 0.52), 3: (0.66, 0.55, 0.54)}  # evolved, gen0, random per depth
    for g in (1, 2):
        for s in range(2):
            for k, (ev, g0, rnd) in acc.items():
                for arm, a in (("evolved", ev), ("gen0", g0), ("random", rnd)):
                    name = arm if k == 3 else l2.depth_arm(arm, k)
                    write(d / "l2c" / f"g{g}" / f"s{s}" / f"{name}.jsonl",
                          results(a, noise=1000 * k + 100 * g + 10 * s + len(arm)))
    assert l2.main(["plan", "--dir", str(d), "--measure", "l2c", "--gens", "1 2", "--seeds", "2", "--depth", "3"]) == 0
    with pytest.raises(ValueError, match="depth"):  # fixed once recorded
        l2.record_plan(d, "l2c", [1], 2, depth=1)
    with pytest.raises(ValueError, match="only L2c"):
        l2.record_plan(d, "l2a", [1], 1, depth=2)
    assert l2.allowed_arms("l2c", l2.load_plan(d, "l2c")) == (
        "evolved", "gen0", "random", "start", "evolved_d1", "gen0_d1", "random_d1", "evolved_d2", "gen0_d2", "random_d2")
    c = l2.report(d, n_boot=200)["l2c"]
    assert c["depth"] == 3 and c["status"] == l2.SUPPORTED and c["n_positive_vs_gen0"] == 2
    assert set(c["by_depth"]) == {"1", "2", "3"} and c["by_depth"]["3"]["status"] == l2.SUPPORTED
    imm = c["immediate"]
    assert imm == c["by_depth"]["1"] and imm["status"] == l2.NOT_SUPPORTED and imm["pooled_vs_gen0"]["estimate"] < 0
    assert imm["complete"] and c["by_depth"]["2"]["pooled_vs_gen0"]["estimate"] < 0
    # a depth that a seed never reached is missing there, and the judgement at that depth waits for it
    (d / "l2c" / "g2" / "s1" / "evolved.jsonl").unlink()
    c = l2.report(d, n_boot=200)["l2c"]
    assert c["status"] == l2.INCOMPLETE and c["missing"] == ["g2: 1 of 2 seeds"] and c["immediate"]["complete"]
    from rsi.cli import _l2_lines
    l2.main(["report", "--dir", str(d), "--n-boot", "50", "--raw"])
    capsys.readouterr()
    lines = _l2_lines(json.loads((d / "summary.json").read_text()))
    assert any(ln.startswith("  L2c evolved strategy vs generation-0 strategy after 3 generations from M_g:") for ln in lines)
    assert any(ln.startswith("  L2c immediate effect (one generation from M_g, reported apart):") for ln in lines)
    assert "  L2c branch-point judgement at depth 3: incomplete; missing: g2: 1 of 2 seeds" in lines


def test_gate_pairs_give_the_self_gain_of_every_generation(tmp_path):
    from rsi.orchestrator.promoter import dump_results
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    root = tmp_path / "run"
    reg, arts = Registry(root), ArtifactStore(root)
    for g, (parent, cand) in enumerate([(0.40, 0.46), (0.46, 0.52), (0.52, 0.58)]):
        (root / "orchestrator" / f"gen_{g:04d}").mkdir(parents=True)
        out = {"parent_results_ref": arts.put_bytes(dump_results(results(parent))),
               "cand_results_ref": arts.put_bytes(dump_results(results(cand)))}
        reg.mark_done(g, "EVAL", f"h{g}", arts.put_bytes(json.dumps({"output": out}).encode()))
    (root / "orchestrator" / "gen_0003").mkdir()  # started, no EVAL yet
    reg.mark_done(3, "ANALYZE", "h", arts.put_bytes(b"{}"))
    reg.close()
    pairs = l2.gate_pairs(root)
    assert sorted(pairs) == [0, 1, 2] and len(pairs[0][0]) == len(pairs[0][1]) == 1200
    rep = l2.report(root / "l2", root, n_boot=100)
    gate = rep["l2a_gate"]
    assert set(gate["gains"]) == {"0", "1", "2"} and all(e["lower"] > 0 for e in gate["gains"].values())
    assert abs(gate["slope"]) < 0.02 and "not_slowing" in gate
    assert l2.main(["report", "--run-root", str(root), "--n-boot", "30"]) == 0
    summary = json.loads((root / "l2" / "summary.json").read_text())
    try:
        import rsi.eval.ability  # noqa: F401
    except ImportError:
        assert "ability" not in summary
    else:  # the scale is fitted once on the base model's gate of generation 0 and kept
        assert summary["ability"]["scale"] == "ability" and (root / "l2" / "difficulty_table.json").is_file()
        assert all(e["estimate"] > 0 for e in summary["ability"]["l2a_gate"]["gains"].values())
