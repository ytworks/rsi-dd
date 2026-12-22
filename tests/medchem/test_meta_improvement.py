from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
from test_all_failed_exploration import collection
from test_inference import query

from rsi.medchem import live, native_meta, online, shadow
from rsi.medchem.common import digest, write
from rsi.medchem.gradient_audit import GradientAudit
from rsi.medchem.strategy_experiment import PairedTrial
from rsi.medchem.train import Example
from scripts import continuous_host as host
from scripts import continuous_telemetry as telemetry


def test_learning_value_uses_only_matched_development_effects():
    t, _, _ = query(13)
    example = Example(t, "{}")
    example2 = Example(t.model_copy(update={"est_difficulty": 9.0}), "{}")
    trial = PairedTrial((417, 733), (53, 97))
    train = [{"group": t.group_id, "endpoint": "LogD"}]
    sets, scores = {}, {}
    for arm, ex, credit in [("incumbent", example, 0.2), ("proposed", example2, 0.6)]:
        scores[arm] = {}
        for seed in trial.train_seeds:
            sets[arm, seed] = [[ex]]
            scores[arm][seed] = [
                {
                    "group": "dev",
                    "t": "t",
                    "topic": t.verifier_spec["topic"],
                    "seed": s,
                    "primary": credit,
                }
                for s in trial.eval_seeds
            ]

    def estimate(split):
        return native_meta.effects(
            "M0", 64, train, sets, "proposed", scores, trial, split=split
        )

    result = estimate("meta_dev")
    assert sorted(result["effects"].values()) == pytest.approx([-0.4, 0.4])
    with pytest.raises(ValueError):
        estimate("meta-confirm-v1")
    scores["proposed"][417][0]["group"] = "other"
    with pytest.raises(ValueError):
        estimate("meta_dev")


def test_only_completed_crossed_trial_can_change_native_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "META", tmp_path)
    policy = live.Recipe().v4_policy()
    state = {"recipe": asdict(policy), "within": 0, "completed": 5, "last_trial": 0}
    candidate = replace(policy, effective_lr="one")
    decision = {
        "generation": 5,
        "role": "strategy",
        "status": "adopted",
        "steps": 128,
        "evaluation_split": "meta-confirm-v1",
        "evaluation_sources": 256,
        "intervention": "effective_lr",
        "train_seeds": [417, 733],
        "eval_seeds": [53, 97],
        "winner": asdict(candidate),
        "parent_recipe": digest(state["recipe"]),
        "arms": {"incumbent": state["recipe"], "proposed": asdict(candidate)},
        "comparison": {
            "joint_objectives": {
                "paired": {"lower": 0.01},
                "pareto_gain": True,
                "replicated": True,
            }
        },
    }
    for bad in [
        {"steps": 64},
        {"evaluation_split": "skills-dev-v1"},
        {"evaluation_sources": 64},
        {"comparison": {}},
        {"train_seeds": [417, 417]},
        {"intervention": "primary_first"},
    ]:
        write(tmp_path / "decision.json", decision | bad)
        assert live.recipe_for(state)[0] == policy
    write(tmp_path / "decision.json", decision)
    assert live.recipe_for(state)[0] == candidate
    assert live.recipe_for(dict(state, within=1))[0] == policy
    _, _, row, _ = collection(0)
    native = row["recipe"]["native"]
    native["teacher"] = native["trials"][1]["checkpoint"]
    native["trials"][1]["confirmed"] = True
    assert "pair_share" not in shadow.alternatives(policy, [row])
    verified = {
        row["id"]: {
            "digest": digest(row),
            "pair": True,
            "teacher": native["teacher"],
            "weights": digest("teacher"),
        }
    }
    opts = shadow.alternatives(policy, [row], verified=verified, current_key="M0")
    assert set(opts["pair_share"]) == {0.25, 0.75} and set(opts["exploration"]) == {
        1,
        3,
    }


def test_pcgrad_requires_observed_opposition_and_reports_per_loss_norm():
    torch = pytest.importorskip("torch")
    w = torch.nn.Parameter(torch.zeros(2))
    audit = GradientAudit({"layer": w}, "all")
    w.grad = torch.tensor([1.0, 0.0])
    audit.mark_phase("answer")
    audit.observe("structure")
    w.grad.add_(torch.tensor([-1.0, 1.0]))
    audit.mark_phase("reasoning")
    audit.observe("prediction")
    assert w.grad.tolist() == [0.0, 1.0]
    assert audit.project_conflicts() == 2
    assert w.grad.tolist() == pytest.approx([0.5, 1.5])
    report = audit.finish([torch.ones(2)])
    assert report["reasoning_answer_cosine"] < 0
    assert report["layer_delta_l2"]["layer"] == pytest.approx(2**0.5)
    aligned = GradientAudit({"layer": w}, "all")
    aligned.observe("structure")
    w.grad.mul_(2)
    aligned.observe("prediction")
    assert aligned.project_conflicts() == 0


def test_active_meta_returns_gpus_to_rollout_on_supply_shortage(tmp_path, monkeypatch):
    host.setup(tmp_path)
    current = {"step": 10, "recipe": asdict(live.Recipe().v4_policy())}
    write(tmp_path / "state/current.json", current)
    write(tmp_path / "meta/active.json", {"start": 10})
    monkeypatch.setattr(live, "META", tmp_path / "meta")
    monkeypatch.setattr(live, "STATE", tmp_path / "state")
    monkeypatch.setattr(host, "_observe_shadow", lambda *_: None)
    assert host.shadow_step(tmp_path, {"shadow"})
    assert (live.META / "yield.json").is_file()
    budget = shadow.Budget({"budget": 900, "generation": 1}, live.settings()["meta"])
    with pytest.raises(TimeoutError):
        budget.check()
    assert telemetry.supply(tmp_path, current, host.read, host.write)["shortage"]

    def role(replica):
        return online.Worker.dispatch_role(
            SimpleNamespace(replica=replica, native_schedule=True)
        )

    assert [role(i) for i in range(5)] == [
        "student",
        "student",
        "teacher",
        "planner",
        "selection",
    ]
    write(live.META / "drain.json", {"id": "x"})
    assert role(1) == "planner"
