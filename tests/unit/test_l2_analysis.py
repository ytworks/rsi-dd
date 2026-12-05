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

    good = l2.branch_points({g: point(0.60, 0.50, 0.52, g) for g in range(3)}, **KW)
    assert good.n_positive_vs_gen0 == 3 and good.pooled_vs_random.lower > 0 and good.supported
    assert good.pooled_vs_gen0.estimate == pytest.approx(sum(e.estimate for e in good.vs_gen0.values()) / 3)
    assert good.pooled_vs_gen0.upper - good.pooled_vs_gen0.lower < good.vs_gen0[0].upper - good.vs_gen0[0].lower
    lucky = l2.branch_points({g: point(0.60, 0.50, 0.60, g) for g in range(3)}, **KW)
    assert lucky.n_positive_vs_gen0 == 3 and not lucky.supported  # no better than random search
    with pytest.raises(ValueError):
        l2.branch_points({}, **KW)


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
    assert set(rep["l2c"]["vs_gen0"]) == {"0", "1"} and rep["l2c"]["supported"] is True
    assert l2.main(["report", "--dir", str(d), "--n-boot", "50", "--raw"]) == 0
    assert json.loads((d / "summary.json").read_text())["l2c"]["n_positive_vs_gen0"] == 2
    assert json.loads(capsys.readouterr().out)["n_boot"] == 50
    # the summary is what `rsi status` prints
    from rsi.cli import _l2_lines
    lines = _l2_lines(json.loads((d / "summary.json").read_text()))
    assert any(ln.startswith("  L2a self-gain at fixed budget: g0 ") for ln in lines)
    assert any("L2b improver ability I(3)" in ln and "beyond matched data" in ln for ln in lines)
    assert any("positive at 2 of 2 branch points" in ln for ln in lines)
    assert len(synthetic_results(0.5)) == 120 and l2.report(tmp_path / "empty") == {"alpha": 0.05, "n_boot": 2000, "scale": "accuracy"}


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
