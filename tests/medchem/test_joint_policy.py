"""New M0 launch, development isolation, crossed trials and private diagnostics."""

import sqlite3
from dataclasses import asdict, replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_live import run  # noqa: F401
from test_stream import records

from rsi.continuous.experiments import V3_ARMS, spec, validate
from rsi.medchem import (
    dev_diagnostics,
    development_split,
    live,
    prepare,
    session,
    shadow,
)
from rsi.medchem.common import dumps, read, write
from rsi.medchem.diagnostic_report import GenerationDiagnostics, classify
from rsi.medchem.evaluation import task_set
from rsi.medchem.strategy_experiment import PairedTrial, compare_strategies, objectives
from rsi.medchem.tasks import messages
from scripts import continuous_progress, continuous_telemetry


def pool(n=592):
    data = records(n)
    for i, r in enumerate(data):
        for j, c in enumerate(r["compounds"]):
            c.update(identity=f"id-{i}-{j}", series=f"series-{i}")
    return data


def test_dev_sources_locked_before_first_update(run, monkeypatch):  # noqa: F811
    rows = pool()
    train, dev, confirmation = development_split.partition(rows)
    assert len(dev) == len(confirmation) == 256 and len(train) == 80
    assert development_split.partition(rows[::-1])[1:] == (dev, confirmation)
    assert len({r["group"] for r in train + dev + confirmation}) == len(rows)
    with pytest.raises(ValueError, match="not enough"):
        development_split.partition(rows[:527])
    monkeypatch.setattr(prepare, "stage_cache", lambda *args: None)
    monkeypatch.setattr(live, "TrainerSession", lambda *args: run.trainer)
    monkeypatch.setattr(live, "load", lambda *args: rows)
    original = run.trainer.train_step

    def step(examples, lr, **kwargs):
        assert kwargs["metadata"]["recipe"]["learning_v3"] and len(examples) == 16
        for example in examples:
            assert example.task.group_id in run.trainer.numeric_objective.series
            assert session._target(example, keep_turn=True)
        return original(examples, lr, **kwargs)

    monkeypatch.setattr(run.trainer, "train_step", step)
    write(
        live.STATE / "command.json",
        {"epoch": "start", "count": 1, "resume": False, "learning_v3": True},
    )
    live.mainline()
    state = read(live.STATE / "current.json")
    assert state["step"] == 8 and state["completed"] == 1
    assert read(live.STATE / "skills-dev.json") == development_split.manifest(
        train, dev, confirmation
    )
    assert live.rollout_training(rows) == train
    assert "exposure" in state["trial_cursor"] and "steer_best" in state
    assert len(run.trainer.updates) == 8
    write(
        live.STATE / "command.json",
        {"epoch": "resume", "count": None, "resume": True, "learning_v3": True},
    )
    live.mainline()
    assert len(run.trainer.updates) == 8
    with pytest.raises(ValueError):
        development_split.partition([*rows, dict(rows[0], group="other")])
    with pytest.raises(ValueError):
        development_split.partition([*dev, *train, *confirmation])


def test_new_experiments_cannot_reuse_old_scores_or_ancestry():
    for name in V3_ARMS:
        branch = validate(spec(name, 0, "M0", 32, 417))
        assert branch["split"] == development_split.VERSION
        policy = live.branch_recipe(live.Recipe(), branch)
        assert policy.learning_v3 and policy.field_loss and policy.gradient_audit
        assert live.Recipe.parse(dumps(asdict(policy))) == policy
        assert all(getattr(policy, k) == v for k, v in V3_ARMS[name].items())
        with pytest.raises(ValueError):
            spec(name, 8, "a" * 64, 32, 417)
    recipe = live.Recipe().v3_policy()
    old = {
        k: v
        for k, v in asdict(live.Recipe().main_policy()).items()
        if k not in live.V3_FIELDS
    }
    assert not live.Recipe.parse(dumps(old)).learning_v3
    opts = shadow.alternatives(recipe, [])
    assert not set(opts) & {
        "learning_v3",
        "gradient_audit",
        "balanced_mix",
        "forecast_steps",
        "recover_forecasts",
    }
    assert {
        replace(recipe, effective_lr=v).actual_lr() for v in opts["effective_lr"]
    } == {1e-5, 2e-5}
    original = asdict(recipe)
    current = {"recipe": original}
    decision = {}
    for horizon in [32, 64, 128]:
        plan = continuous_telemetry.trial_plan(
            current, decision, "strategy", {"min_gpu_hours": 1}
        )
        assert plan["steps"] == horizon and "control" not in plan
        decision = {
            "steps": horizon,
            "status": "shortlisted",
            "shortlist": dict(original, effective_lr="one"),
            "arms": {"incumbent": original},
            "generation": 3,
        }


def sample(shift_s, shift_f):
    rows = []
    for i, (family, topic) in enumerate(
        [
            ("structure", "transcription"),
            ("structure", "reassembly"),
            ("analogue", "identity"),
            ("analogue", "local_pairs"),
            ("prediction", "estimation"),
            ("prediction", "classification"),
            ("ranking", "ordering"),
            ("ranking", "subset"),
            ("rationale", "observation"),
        ]
    ):
        for seed in (53, 97):
            primary = 0.5 + (shift_s if i < 4 else shift_f if i < 8 else 0)
            parts = {"structure": 0.5 + shift_s} if i <= 4 else {}
            rows.append(
                {
                    "t": str(i),
                    "group": str(i),
                    "family": family,
                    "topic": topic,
                    "primary": primary,
                    "components": parts,
                    "seed": seed,
                }
            )
    return rows


def test_crossing_and_no_compensation_for_lost_skill():
    trial = PairedTrial((417, 733), (53, 97))
    initial = {s: sample(0, 0) for s in trial.train_seeds}
    both = {s: sample(0.05, 0.1) for s in trial.train_seeds}
    result = compare_strategies(initial, both, trial)
    assert result["pareto_gain"] and result["replicated"]
    assert result["paired"]["delta"] == pytest.approx(0.075)
    trade = {s: sample(-0.01, 0.1) for s in trial.train_seeds}
    assert not compare_strategies(initial, trade, trial)["pareto_gain"]
    assert objectives(trade[417])["joint"] > 0.5
    with pytest.raises(ValueError):
        trial.validate(both | {733: both[733][1:]})


def test_diagnostic_error_causes_are_disjoint_and_private():
    t = task_set(records(), "gate", 42)[19]
    assert t.verifier_spec["topic"] == "estimation"
    ref = t.verifier_spec["expected"]
    assert classify(t, {"answer": "{"}) == {"format": "json"}
    assert classify(t, {"answer": "{}"}) == {"format": "missing_key"}
    with sqlite3.connect(":memory:") as db:
        d = GenerationDiagnostics(db)
        d.record("model", t, 1, {"answer": '{"value":1}'})
        d.record("model", t, 2, {"answer": dumps(dict(ref, unit="bogus"))})
        rows = [
            {
                "t": t.task_id,
                "seed": i,
                "topic": "estimation",
                "family": "prediction",
                "score": 0,
                "primary": 0,
                "components": {},
                "invalid": i == 1,
            }
            for i in (1, 2, 3)
        ]
        out = d.collect(["model"], rows)
        assert out["observed"] == 2
        assert out["numeric"]["invalid"] == out["numeric"]["unit_mismatch"] == 1
        assert "bogus" not in dumps(out) and t.task_id not in dumps(out)
        assert all(
            "bogus" not in detail
            for (detail,) in db.execute("select detail from response_diagnostic")
        )


def test_development_queries_keep_the_original_prompt_and_images():
    for task in task_set(records(), "train_dev", 33):
        content = messages(task)[0]["content"]
        assert content[0] == {"type": "text", "text": task.prompt}
        assert "Reference drawing identities" not in task.prompt
        assert task.image_refs and len(content) == 1 + len(task.image_refs)
        assert all(part["type"] == "image_url" for part in content[1:])


def test_multiple_partial_forecasts_remain_distinct(tmp_path):
    d = tmp_path / "reports/forecast-v1"
    gates = [
        {"generation": g, "training": {"key": key}, "evaluation": {"status": "scored"}}
        for g, key in enumerate(["M0", "a" * 64, "b" * 64])
    ]
    for g in (1, 2):
        record = {
            "role": "forecast-v1",
            "generation": g,
            "key": gates[g]["training"]["key"],
            "model_id": str(g),
            "suite_id": "suite",
            "completed": 30 * g,
            "total": 128,
            "status": "measuring",
        }
        write(d / "progress" / f"{g:09}.json", record)
    write(d / "status.json", record)
    snapshot = continuous_progress._forecasts(tmp_path, gates)
    assert (
        snapshot["partial"]["1"]["completed"] == 30
        and snapshot["progress"]["completed"] == 60
    )
    assert "1" not in snapshot["missing"]


def test_structure_diagnostic_detects_bond_order():
    spec = {
        "family": "structure",
        "topic": "transcription",
        "expected": {"smiles": "CC"},
    }
    assert (
        dev_diagnostics.structure_breakdown(spec, dumps({"smiles": "C=C"}))["error"]
        == "bond_order"
    )


def test_numeric_ranges_need_all_valid_replicates():
    t = task_set(records(), "gate", 42)[19]
    ref = t.verifier_spec["expected"]
    rows = [
        {
            "t": t.task_id,
            "seed": i,
            "topic": "estimation",
            "family": "prediction",
            "score": 0,
            "primary": 0,
            "components": {},
            "invalid": False,
        }
        for i in (1, 2, 3)
    ]
    with sqlite3.connect(":memory:") as db:
        d = GenerationDiagnostics(db)
        for i in [1, 2, 3]:
            d.record(
                "model", t, i, {"answer": dumps(dict(ref, value=ref["value"] + i - 2))}
            )
            num = d.collect(["model"], rows)["numeric"]
            if i < 3:
                assert num["replicate_bracket_rate"] is None
        assert num["replicate_bracket_rate"] == 1
        assert num["replicate_ranges"] == 1


def test_adaptive_counts_real_changes_not_just_adoptions(run):  # noqa: F811
    from rsi.medchem.common import digest

    ctrl = run.connect()
    ledger = ctrl.ledger
    live.initialize_policy(ledger, ledger.state(), spec("adaptive", 0, "M0", 32, 417))
    ctrl.tick(lambda: False)
    ctrl.tick(lambda: False)
    for i, (field, value) in enumerate(
        [("trace_mass", 0.6), ("effective_lr", "one"), ("effective_lr", "two")], 1
    ):
        before = ledger.state()
        assert before["completed"] == i
        write(
            live.META / "decision.json",
            {
                "status": "adopted",
                "role": "strategy",
                "generation": i,
                "parent_recipe": digest(before["recipe"]),
                "steps": 128,
                "evaluation_split": "meta-confirm-v1",
                "evaluation_sources": 256,
                "train_seeds": [417, 733],
                "eval_seeds": [53, 97],
                "arms": {
                    "incumbent": before["recipe"],
                    "proposed": dict(before["recipe"], **{field: value}),
                },
                "comparison": {
                    "joint_objectives": {
                        "replicated": True,
                        "pareto_gain": True,
                        "paired": {"lower": 0.01},
                    }
                },
                "intervention": field,
                "trial_id": str(i),
                "winner": dict(before["recipe"], **{field: value}),
            },
        )
        ctrl.tick(lambda: False)
        ctrl.tick(lambda: False)
        after = ledger.state()
        assert after["strategy_decisions"] == i
        # No reasoning in this fixture. Trace mass alone affects no token.
        assert after.get("strategy_changes", 0) == i - 1
        if i > 1:
            assert after["strategy_applied"]["trial_id"] == str(i)
            assert after["strategy_applied"]["first_step"] == before["step"] + 1


def test_m0_rejects_orphaned_scores_and_preserves_stopped_tip(tmp_path):
    from scripts import continuous_host as host

    host.setup(tmp_path)
    host.validate_start(tmp_path)
    write(tmp_path / "reports/steer/steer-000000001.json", {"key": "M0"})
    with pytest.raises(ValueError, match="without a ledger"):
        host.validate_start(tmp_path)
    (tmp_path / "state/ledger.db").touch()
    (tmp_path / "state/stop").touch()
    write(tmp_path / "state/current.json", {"target": None, "completed": 5})
    with pytest.raises(ValueError, match="resume"):
        host.validate_start(tmp_path)
    assert (tmp_path / "state/stop").is_file()
    write(tmp_path / "state/current.json", {"target": 5, "completed": 5})
    host.validate_start(tmp_path)


def test_no_v3_policy_leaks_from_an_inherited_tip():
    from rsi.continuous.experiments import ARMS

    initial = live.Recipe()
    inherited = replace(initial.v3_policy(), trace_mass=0.60, targets="attention")
    for arm in ARMS:
        branch = spec(arm, 5, "a" * 64, 128, 417, state_digest="b" * 64)
        policy = live.branch_recipe(inherited, branch)
        assert policy == live.branch_recipe(initial, branch)
        assert not any(getattr(policy, k) for k in live.V3_FIELDS)


def test_diagnostic_denominators_and_types():
    from types import SimpleNamespace

    from rsi.medchem.diagnostic_report import aggregate_failures

    def diagnostic(family, topic, expected, answer):
        spec = {
            "family": family,
            "topic": topic,
            "expected": expected,
            "labels": ["A", "B"],
            "log": False,
        }
        return classify(SimpleNamespace(verifier_spec=spec), {"answer": dumps(answer)})

    def row(i, family, topic, **parts):
        return {
            "t": str(i),
            "seed": 1,
            "family": family,
            "topic": topic,
            "score": 0,
            "primary": 0,
            "components": parts,
            "invalid": False,
        }

    rows = [row(i, "ranking", "ordering") for i in range(6)]
    data = {}
    for i, order in enumerate(
        ([["A", "A"]], ["A"], ["A", "C"], ["A", "B", []], ["A", "B"], [["A", "B"]])
    ):
        d = diagnostic("ranking", "ordering", {"order": ["A", "B"]}, {"order": order})
        data[str(i), 1] = d
        assert ("tie" in d) == (i >= 4)
        assert d["format"] == ("valid" if i >= 4 else "candidate_set")
    rows.extend(
        [row(6, "prediction", "estimation"), row(7, "prediction", "estimation")]
    )
    data["6", 1] = diagnostic(
        "prediction",
        "estimation",
        {"value": 1, "unit": "nM"},
        {"value": "bad", "unit": "nM"},
    )
    for i, (family, topic) in enumerate(
        (
            ("structure", "transcription"),
            ("prediction", "classification"),
            ("analogue", "identity"),
        ),
        8,
    ):
        rows.append(row(i, family, topic, structure=0))
        if i == 10:
            data[str(i), 1] = {"format": "missing_key"}
        else:
            data[str(i), 1] = diagnostic(
                family, topic, {"smiles": "CC"}, {"smiles": "C=C"}
            )
    report = aggregate_failures(rows, data)
    assert report["ordering_tie_rate"] == 0.5 and report["ordering_checked"] == 2
    num = report["numeric"]
    assert (
        num["responses"],
        num["format_checked"],
        num["invalid"],
        num["parse_errors"],
    ) == (2, 1, 1, 0)
    kinds = report["structure_by_kind"]
    assert kinds["direct"]["kinds"] == {"transcription": 1}
    assert kinds["secondary"]["errors"] == {"bond_order": 1}
    assert kinds["matching"]["errors"] == {"missing_key": 1}
    assert all(k["responses"] == k["observed"] == 1 for k in kinds.values())
