"""Development branch scoring with synthetic, hash-checked inputs and a fake fleet."""

from collections import defaultdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.continuous.experiments import EVAL_SEEDS, spec
from rsi.medchem import branch_eval as be
from rsi.medchem.common import (
    MODEL_REV,
    VERSION,
    config,
    digest,
    dumps,
    read,
    sha,
    write,
)
from rsi.store.schemas import derive_seed


@pytest.fixture
def run(tmp_path, monkeypatch):
    for name in ("INPUT", "STATE", "SERVE", "CKPT", "QUEUE"):
        monkeypatch.setattr(be.live, name, tmp_path / name)
    cfg = config()
    records = [
        {
            "group": f"source-{i}",
            "split": "train_dev",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * n + "C1CCCCC1", "value": n} for n in range(4)
            ],
        }
        for i in range(64)
    ]
    panel = be.live.INPUT / "train_dev.jsonl"
    panel.parent.mkdir()
    panel.write_text("\n".join(dumps(r) for r in records))
    write(
        panel.parent / "manifest.json",
        {
            "benchmark": VERSION,
            "config": digest(cfg),
            "files": {"train_dev": sha(panel)},
        },
    )
    tip = digest("new")
    branch = spec("E1", 0, "M0", 8, 417)
    write(be.live.STATE / "branch.json", branch)
    write(be.live.SERVE / "development.json", branch)
    write(
        be.live.STATE / "current.json",
        {
            "latest": tip,
            "identity": "training-assets",
            "step": 8,
            "experiment": branch["experiment"],
            "experiment_seed": 417,
        },
    )
    root = be.live.CKPT / tip
    write(root / "vllm/adapter_config.json", {})
    write(root / "vllm/adapter_model.safetensors", {"mock": True})
    write(
        root / "binding.json",
        {
            "key": tip,
            "model_revision": MODEL_REV,
            "step": 8,
            "served_config": sha(root / "vllm/adapter_config.json"),
            "served": sha(root / "vllm/adapter_model.safetensors"),
        },
    )
    draws = defaultdict(list)

    def check(fleet):
        assert fleet.urls == ["http://vllm2:8000/v1"]
        assert not fleet.evaluation and fleet.limit == cfg["concurrency"]

    def simulate(self, key, queries, deadline, *, fresh, on_reply):
        check(self)
        assert fresh and deadline() is None
        for i, query in reversed(list(enumerate(queries))):
            task, seed, extra = query
            assert extra == "" and task.group_id.startswith("source-")
            assert seed in {
                derive_seed("medchem-inference", task.task_id, s) for s in EVAL_SEEDS
            }
            assert (task.task_id, seed) not in draws[key]
            draws[key].append((task.task_id, seed))
            valid = key == tip
            on_reply(
                i,
                query,
                {
                    "answer": dumps(task.verifier_spec["expected"])
                    if valid
                    else "mock-failure",
                    "reasoning": "raw-thought",
                    "tokens": 80,
                    "reasoning_tokens": 50 if valid else None,
                    "seconds": 1.25,
                    "gpu_seconds": 1.3,
                    "truncated": False,
                    "calls": 1,
                },
            )
            if valid and len(draws[key]) == 7:
                raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(be, "wait_for_servers", check)
    monkeypatch.setattr(be.Fleet, "ask", simulate)
    return tip, draws, be.live.QUEUE / "branch-eval"


def test_only_unscored_cells_resume_and_arms_share_questions_and_draws(run):
    tip, draws, output = run
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        be.evaluate()
    assert len(draws["M0"]) == 128 and len(draws[tip]) == 7
    assert not (output / "summary.json").exists()
    report = be.evaluate()
    assert set(draws["M0"]) == set(draws[tip]) and len(draws[tip]) == 128
    assert read(output / "summary.json") == report
    assert report["stats"]["clusters"] == 64 and report["stats"]["responses"] == 128
    assert report["stats"]["reasoning_tokens"] == 50
    assert report["baseline"]["reasoning_tokens"] is None
    assert report["delta"]["delta"] == 1
    assert report["split"] == "train_dev" and report["blind_forecast"]["sources"] == 16
    rows = read(output / "rows.json")
    assert digest(rows) == report["rows_digest"]
    assert [r["seed"] for r in rows["parent"]] == list(EVAL_SEEDS) * 64
    assert [r["t"] for r in rows["parent"]] == [r["t"] for r in rows["latest"]]
    assert not any(s in dumps(rows) for s in ("mock-failure", "raw-thought"))
    cell = output / "cells/latest-000.json"
    damaged = read(cell)
    assert damaged["scorer"] == report["scorer"] == be._scorer()
    assert damaged["original"]["reply"]["reasoning"] == "raw-thought"
    assert damaged["original"]["receipt"]["checkpoint"] == tip
    damaged["original"]["reply"]["reasoning"] = "edited"
    write(cell, damaged)
    with pytest.raises(ValueError, match="cell provenance"):
        be.evaluate()
    damaged["original"]["reply"]["reasoning"] = "raw-thought"
    damaged["row"]["score"] = 0
    write(cell, damaged)
    with pytest.raises(ValueError, match="cell provenance"):
        be.evaluate()


def test_scoring_code_change_refuses_to_mix_partial_cells(run, monkeypatch):
    _, draws, _ = run
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        be.evaluate()
    original = be.sha
    monkeypatch.setattr(
        be,
        "sha",
        lambda path: digest("changed") if path == be.__file__ else original(path),
    )
    with pytest.raises(ValueError, match="scorer changed"):
        be.evaluate()
    assert sum(map(len, draws.values())) == 135


@pytest.mark.parametrize("case", ["step", "experiment", "split", "binding"])
def test_invalid_branch_never_requests_inference(run, case):
    tip, draws, _ = run
    current = be.live.STATE / "current.json"
    if case in ("step", "experiment"):
        write(current, {**read(current), case: 7})
    elif case == "split":
        path = be.live.STATE / "branch.json"
        write(path, dict(read(path), split="sealed"))
    else:
        write(be.live.CKPT / tip / "vllm/adapter_config.json", {"changed": True})
    with pytest.raises(ValueError):
        be.evaluate()
    assert not draws


def test_tip_branch_uses_exported_parent_instead_of_m0(run):
    tip, draws, output = run
    parent = digest("parent")
    branch = spec("E4", 13, parent, 16, 733, state_digest=digest("state"))
    write(be.live.STATE / "branch.json", branch)
    write(be.live.SERVE / "development.json", branch)
    write(
        be.live.STATE / "current.json",
        {
            "latest": tip,
            "step": 29,
            "experiment": branch["experiment"],
            "experiment_seed": 733,
        },
    )
    for key, step in ((parent, 13), (tip, 29)):
        folder = be.live.CKPT / key
        write(folder / "vllm/adapter_config.json", {})
        write(folder / "vllm/adapter_model.safetensors", {"key": key})
        write(
            folder / "binding.json",
            {
                "key": key,
                "model_revision": MODEL_REV,
                "step": step,
                "served_config": sha(folder / "vllm/adapter_config.json"),
                "served": sha(folder / "vllm/adapter_model.safetensors"),
            },
        )
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        be.evaluate()
    report = be.evaluate()
    assert report["parent"] == parent and report["step"] == 29
    assert set(draws) == {parent, tip}
    assert read(output / "summary.json") == report


def test_contrast_requires_matching_source_and_training_seeds(run, tmp_path):
    from scripts.medchem_compare import compare

    _, _, output = run
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        be.evaluate()
    be.evaluate()
    report = read(output / "summary.json")
    rows = read(output / "rows.json")

    def branch(arm, seed, steps=8):
        root = tmp_path / f"{arm}-{seed}-{steps}"
        policy = spec(arm, 0, "M0", steps, seed)
        cells = dict(rows, latest=rows["parent"]) if arm == "E0" else rows
        write(root / "state/branch.json", policy)
        write(
            root / "state/current.json",
            {
                "step": steps,
                "experiment": policy["experiment"],
                "experiment_code": "fixed-code",
                "identity": "training-assets",
                "latest": report["latest"],
                "gpu_seconds": 10,
            },
        )
        out = root / "incoming/branch-eval"
        write(
            out / "summary.json",
            dict(
                report,
                step=steps,
                branch=policy,
                experiment=policy["experiment"],
                rows_digest=digest(cells),
            ),
        )
        write(out / "rows.json", cells)
        return root

    controls = [branch("E0", s) for s in (417, 733)]
    arms = [branch("E10", s) for s in (733, 417)]
    result = compare(controls, arms)
    assert (
        result["mean_delta"] == 1
        and result["both_positive"]
        and not result["auto_promote"]
    )
    assert result["seeds"]["417"]["paired"]["unknown"]["sources"] == 16
    with pytest.raises(ValueError):
        compare(controls, [arms[0], branch("E10", 417, 24)])
    with pytest.raises(ValueError):
        compare(controls, [arms[0], arms[0]])
    report_path = arms[0] / "incoming/branch-eval/summary.json"
    write(report_path, dict(read(report_path), scorer=digest("different scorer")))
    with pytest.raises(ValueError, match="scorer"):
        compare(controls, arms)

    strategies = [branch("E8", s) for s in (417, 733)]
    result = compare(controls, strategies)
    assert result["status"] == "strategy_not_applied"
    assert result["both_positive"] is result["mean_delta"] is None
    assert all(x["paired"] is None for x in result["seeds"].values())
    # A legacy last-step switch on BOTH seeds used to manufacture a measured
    # result, even with identical 16 reference examples in both batches.
    for path in strategies:
        p = path / "state/current.json"
        state = read(p)
        decision = {
            "trial_id": "a" * 32,
            "steps": 128,
            "status": "adopted",
            "strategy_experiment": state["experiment"],
            "winner": {"self_slots": 8},
            "parent": "M0",
            "parent_recipe": digest({"self_slots": 4}),
        }
        write(path / "meta/decision.json", decision)
        receipt = {
            "trial_id": decision["trial_id"],
            "decision": digest(decision),
            "field": "self_slots",
        }
        state.update(
            recipe=decision["winner"], strategy_applied=dict(receipt, first_step=8)
        )
        write(p, state)
    assert compare(controls, strategies)["status"] == "strategy_not_applied"
    for path in strategies:
        p = path / "state/current.json"
        state = read(p)
        winner = {"field_loss": False}
        decision = {
            "trial_id": "a" * 32,
            "steps": 128,
            "status": "adopted",
            "strategy_experiment": state["experiment"],
            "winner": winner,
            "parent": "M0",
            "parent_recipe": digest({"field_loss": True}),
        }
        write(path / "meta/decision.json", decision)
        config = {
            "trial_id": decision["trial_id"],
            "decision": digest(decision),
            "field": "field_loss",
            "previous": True,
            "limit": False,
            "configured_step": 3,
        }
        state.update(
            recipe=winner,
            strategy_configured=config,
            strategy_applied=dict(config, first_step=4, observed=True),
        )
        write(p, state)
        result = compare(controls, strategies)
        if path == strategies[0]:
            assert result["mean_delta"] is None
    assert result["status"] == "measured" and result["both_positive"]
    assert result["seeds"]["417"]["candidate_cost"]["strategy"]["updates"] == 5
    write(path / "meta/decision.json", dict(decision, winner={}))
    with pytest.raises(ValueError, match="committed E8"):
        compare(controls, strategies)


def test_skills_panel_resume_uses_only_reserved_sources(run):
    tip, draws, output = run
    panel = be.live.INPUT / "train.jsonl"
    data = [
        {
            "group": f"source-{i}",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {
                    "smiles": "C" * j + "C1CCCCC1",
                    "value": j,
                    "identity": f"{i}-{j}",
                    "series": f"family-{i}",
                }
                for j in range(4)
            ],
        }
        for i in range(556)
    ]
    panel.write_text("\n".join(dumps(r) for r in data))
    manifest = read(panel.parent / "manifest.json")
    manifest["files"]["train"] = sha(panel)
    write(panel.parent / "manifest.json", manifest)
    train, held, confirmation = be.development_split.partition(data)
    write(
        be.live.STATE / "skills-dev.json",
        be.development_split.manifest(train, held, confirmation),
    )
    branch = spec("joint", 0, "M0", 32, 417)
    write(be.live.STATE / "branch.json", branch)
    write(be.live.SERVE / "development.json", branch)
    current = be.live.STATE / "current.json"
    write(current, dict(read(current), step=32, experiment=branch["experiment"]))
    binding = be.live.CKPT / tip / "binding.json"
    write(binding, dict(read(binding), step=32))
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        be.evaluate()
    report = be.evaluate()
    assert report["stats"]["clusters"] == 256
    assert report["diagnostics"]["latest"]["observed"] == 512
    assert report["diagnostics"]["latest"]["objectives"]["joint"] == 1
    assert report["diagnostics"]["parent"]["objectives"]["joint"] == 0
    assert len(draws[tip]) == 512 and set(draws[tip]) == set(draws["M0"])
    assert {r["group"] for r in read(output / "rows.json")["latest"]} == {
        r["group"] for r in held
    }
    assert not {r["group"] for r in read(output / "rows.json")["latest"]} & {
        r["group"] for r in confirmation
    }
    assert "raw-thought" not in dumps(report)
    # Identical held questions cannot make branches with different training
    # measurements comparable, even if each asset root is valid in isolation.
    train[0]["compounds"][0]["value"] = 99
    panel.write_text("\n".join(dumps(r) for r in data))
    manifest["files"]["train"] = sha(panel)
    write(panel.parent / "manifest.json", manifest)
    with pytest.raises(ValueError, match="reservation"):
        be._skills_cohort(config(), EVAL_SEEDS, report["scorer"])
    write(
        be.live.STATE / "skills-dev.json",
        be.development_split.manifest(train, held, confirmation),
    )
    changed, _ = be._skills_cohort(config(), EVAL_SEEDS, report["scorer"])
    assert changed != report["suite"]


def test_four_way_comparison_rejects_different_training_identity(tmp_path):
    from scripts.medchem_compare import compare

    # Keep all controls identical apart from one branch's training assets.
    samples = [{"group": str(i), "seed": s} for i in range(256) for s in EVAL_SEEDS]
    rows = {"parent": samples, "latest": samples}
    diagnostics = {key: {"objectives": {"joint": 0.5}} for key in rows}

    def save(arm, seed, identity):
        path = tmp_path / f"{arm}-{seed}"
        policy = spec(arm, 0, "M0", 32, seed)
        common = {"step": 32, "latest": "a" * 64, "experiment": policy["experiment"]}
        write(path / "state/branch.json", policy)
        write(
            path / "state/current.json",
            dict(common, experiment_code="code", gpu_seconds=10, identity=identity),
        )
        report = path / "incoming/branch-eval"
        write(report / "rows.json", rows)
        write(
            report / "summary.json",
            dict(
                common,
                branch=policy,
                scorer="fixed",
                split=policy["split"],
                suite="fixed",
                parent="M0",
                rows_digest=digest(rows),
                diagnostics=diagnostics,
                training_identity=identity,
            ),
        )
        return path

    controls = [save("joint", s, "original") for s in (417, 733)]
    arms = [save("no_graph", 417, "original"), save("no_graph", 733, "other")]
    with pytest.raises(ValueError, match="match parent"):
        compare(controls, arms)
    save("no_graph", 733, None)
    with pytest.raises(ValueError, match="training identity"):
        compare(controls, arms)
