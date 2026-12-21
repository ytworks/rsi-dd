"""Offline experiments use manufactured observations. No access to a real holdout."""

import importlib.util
import json
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[2] / "scripts/medchem_l2.py"
module = importlib.util.spec_from_file_location("medchem_l2", script)
l2 = importlib.util.module_from_spec(module)
module.loader.exec_module(l2)


def plan(n=8, reps=2):
    spec = l2.template()
    spec.update(
        parents={str(i): f"weights-{i}" for i in range(7)},
        policies={name: f"protocol-{name}" for name in spec["policies"]},
        suite="frozen-evaluator",
        cohort=[
            {
                "t": f"task-{i}",
                "group": f"source-{i}",
                "skills": [sorted(l2.SKILLS)[i % 4]],
            }
            for i in range(n)
        ],
        inference_seeds=list(range(100, 100 + reps)),
    )
    return l2.register(spec)


def rows(p):
    for k in l2.trials(p["spec"]):
        row = l2.header(p, k)
        score = {
            "before": 0.1,
            "after": 0.2 + k.generation / 20,
            "matched": 0.21,
            "student": 0.2 + k.generation / 20,
            "fixed": 0.21,
            "evolved": 0.31 + k.depth / 10,
            "random": 0.25,
        }[k.arm]
        steps = []
        for depth in range(1, k.depth + 1):
            search = 1000 if k.arm in ("random", "evolved") else 0
            steps.append(
                {
                    "model": str(k._replace(depth=depth)),
                    "sources": f"training-{depth}",
                    "gpu_s": {
                        "train": 70000,
                        "rollout": 19000 - search,
                        "overhead": 1000,
                        "search": search,
                        "extra_match": 250 if k.arm == "matched" else 0,
                    },
                    "difficulty": {"easy": [2, 300], "hard": [3, 150]},
                }
            )
        cells = [
            {
                "group": t["group"],
                "t": t["t"],
                "seed": seed,
                "score": score,
                "components": {name: score for name in t["skills"]},
                "calls": 1,
                "tokens": 123,
                "seconds": 2,
                "gpu_seconds": 3,
            }
            for t in p["spec"]["cohort"]
            for seed in p["spec"]["inference_seeds"]
        ]
        yield dict(**row, steps=steps, cells=cells)


def primary(report, tier):
    t = report[tier]
    return t["comparisons"][t["primary"]]


def test_full_protocol_pairs_sources_counts_all_work_once():
    p = plan(99, 10)
    result = l2.analyze(p, rows(p))
    assert not result["issues"]
    for name, expected in zip(l2.PRIMARY, [0.3 / 25, 0.29, 0.4], strict=True):
        assert result[name]["status"] == "complete" and result[name]["supported"]
        stats = primary(result, name)
        assert stats["overall"]["sources"] == 99
        assert stats["overall"]["estimate"] == pytest.approx(expected)
        assert stats["overall"]["lower95"] == pytest.approx(expected)
        assert stats["overall"]["p_holm"] == pytest.approx(3 / 4001)
        assert len(stats["by_seed"]) == len(p["spec"]["train_seeds"][name])
        assert stats["by_seed"][1][106] == pytest.approx(expected)
        assert sum(stats[skill]["sources"] for skill in l2.SKILLS) == 99
    assert result["l2a"]["parent"][6]["headroom"] == 0.9
    assert result["l2b"]["comparisons"]["I_6"]["overall"]["estimate"] == pytest.approx(
        0.4
    )
    assert result["l2c"]["comparisons"]["evolved_minus_random_depth1"]["overall"][
        "estimate"
    ] == pytest.approx(0.16)
    # 36 branch lines * 3 generations. Depth-one snapshots share the same prefix.
    costs = result["costs"]
    assert len(costs["training"]) == 9 + 15 + 108
    assert costs["training_gpu_s"]["extra_match"] == 6 * 250
    assert sum(costs["training_gpu_s"].values()) == (9 + 15 + 108) * 90000 + 6 * 250
    assert costs["evaluation_gpu_s"] == (3 + 9 + 15 + 72) * 990 * 3
    assert "source-" not in json.dumps(result)


def test_pilot_and_unavailable_levels_do_not_make_claims(monkeypatch):
    monkeypatch.setattr(l2, "DRAWS", 100)
    p = plan()
    data = [r for r in rows(p) if r["measure"] != "l2c"]
    next(r for r in data if r["arm"] == "matched")["cells"].pop()
    report = l2.analyze(p, data)
    assert report["l2a"]["status"] == "descriptive"
    assert primary(report, "l2a")["overall"]["sources"] == 8
    assert "p" not in primary(report, "l2a")["overall"]
    assert report["l2b"]["missing_or_unmatched"] == 1
    assert report["l2c"]["missing_or_unmatched"] == 72
    assert all("supported" not in report[name] for name in l2.PRIMARY)
    assert "comparisons" not in report["l2b"]


def test_budget_and_matching_are_checked_before_reporting():
    p = plan()
    data = list(rows(p))
    next(r for r in data if r["arm"] == "after")["steps"][0]["gpu_s"]["train"] += 1
    next(r for r in data if r["arm"] == "matched")["steps"][0]["difficulty"]["easy"][
        1
    ] -= 1
    random = next(r for r in data if r["arm"] == "random" and r["depth"] == 3)
    random["steps"][1]["gpu_s"].update(search=0, rollout=19000)
    random["steps"][2]["sources"] = "swapped"
    report = l2.analyze(p, data)
    assert all(report[name]["status"] == "incomplete" for name in l2.PRIMARY)
    assert len(report["issues"]) == 3


def test_unmatched_records_and_duplicate_results_rejected():
    p = plan()
    data = list(rows(p))
    first = data[0]
    with pytest.raises(ValueError, match="duplicate trial"):
        l2.analyze(p, [first, first])
    with pytest.raises(ValueError, match="wrong plan"):
        l2.analyze(p, [dict(first, plan="not registered")])
    with pytest.raises(ValueError, match="duplicate cell"):
        l2.analyze(p, [dict(first, cells=first["cells"] * 2)])
    with pytest.raises(ValueError, match="unpaired"):
        l2.analyze(p, [dict(first, cells=[dict(first["cells"][0], seed=11)])])
    with pytest.raises(ValueError, match="amount"):
        l2.analyze(
            p, [dict(first, cells=[dict(first["cells"][0], score=float("nan"))])]
        )
    data[-1]["steps"][0]["model"] = "restarted"
    with pytest.raises(ValueError, match="conflicting branch"):
        l2.analyze(p, data)


def test_holm_preserves_family_and_monotonicity():
    assert l2.holm({"a": 0.012, "b": 0.015, "c": 1}) == pytest.approx(
        {"a": 0.036, "b": 0.036, "c": 1}
    )
    assert l2.holm({"a": 0.04, "b": 0.01, "c": 0.09}) == pytest.approx(
        {"a": 0.08, "b": 0.03, "c": 0.09}
    )


def test_cli_frozen_plan_and_empty_observations(tmp_path, capsys):
    cfg, dst, source = (
        tmp_path / name for name in ("spec.json", "l2/plan.json", "results.jsonl")
    )
    p = plan()
    cfg.write_text(json.dumps(p["spec"]))
    l2.main(["register", str(cfg), str(dst)])
    assert capsys.readouterr().out.strip() == p["sha256"]
    with pytest.raises(SystemExit):
        l2.main(["register", str(cfg), str(dst)])
    l2.main(["inventory", str(dst)])
    inventory = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert inventory == [l2.header(p, k) for k in l2.trials(p["spec"])]
    source.write_text("")
    l2.main(["analyze", str(dst), str(source)])
    assert len(json.loads(capsys.readouterr().out)["issues"]) == len(inventory)
    p["spec"]["budget_gpu_s"] *= 2
    dst.write_text(json.dumps(p))
    with pytest.raises(SystemExit):
        l2.main(["analyze", str(dst), str(source)])
    assert "digest mismatch" in capsys.readouterr().err
