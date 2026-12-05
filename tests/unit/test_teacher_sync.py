"""TRAIN: the OPSD teacher refreshed every `train.params.teacher_sync_steps` updates (PLAN §8 E4), and
E4's arms differing in that interval only (same updates, same rollout refresh, no early stop)."""
import importlib.util
from pathlib import Path

import pytest

from rsi.orchestrator.config import StrategySpec, load_config, load_experiment
from rsi.orchestrator.stages import StageFailure
from rsi.pipeline import train as tr
from rsi.pipeline.runconfig import derive

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("_pipeline_train_world", Path(__file__).with_name("test_pipeline_train.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
World = _mod.World


def spec(train=None, stop=None):
    return StrategySpec.model_validate({
        "curriculum": {"n_tasks": 10, "difficulty": 0.5, "fallback_difficulty": 0.3},
        "teacher": {"b_max_tokens": 1000}, "select": {"min_experiences": 1},
        "train": {"learning_rate": 1e-4, "params": train or {}}, "stop": {"params": stop or {}}})


def test_the_knob_defaults_to_the_frozen_teacher_and_is_checked():
    assert tr.TrainSettings.from_spec(spec({"loss": "opsd"})).teacher_sync_steps is None
    assert tr.TrainSettings.from_spec(spec({"loss": "opsd", "teacher_sync_steps": None})).teacher_sync_steps is None
    cfg = tr.TrainSettings.from_spec(spec({"loss": "sft_then_opsd", "steps_per_round": 100, "teacher_sync_steps": 300}))
    assert cfg.teacher_sync_steps == 300
    for train, match in (({"loss": "opsd", "steps_per_round": 200, "teacher_sync_steps": 100}, "multiple of steps_per_round"),
                         ({"loss": "grpo", "teacher_sync_steps": 200}, "only OPSD rounds have a teacher"),
                         ({"loss": "sft", "teacher_sync_steps": 200}, "only OPSD rounds have a teacher"),
                         ({"loss": "opsd", "teacher_sync_steps": 0}, "expected an integer >= 1"),
                         ({"loss": "opsd", "teacher_sync_steps": "200"}, "expected an integer")):
        with pytest.raises(StageFailure, match=match):
            tr.TrainSettings.from_spec(spec(train))


OPSD = ("strategy.train.params={loss: opsd, rounds: 4, steps_per_round: 7, probe_items_per_template: 1, "
        "opsd: {max_output_tokens: 512}%s}")


def teachers(w, out):
    rec = w.record(out)
    peft = {p["adapter_hash"]: w.rt.adapter_dir(p["adapter_hash"]) / "peft" for p in rec["phases"]}
    return rec, [c["teacher_adapter"] for c in w.rounds.calls], peft


def test_the_teacher_follows_the_student_every_sync_interval(tmp_path, monkeypatch):
    w = World(tmp_path, OPSD % ", teacher_sync_steps: 14", "strategy.stop.params={patience: 4}", monkeypatch=monkeypatch)
    out, _ = w.drive()
    rec, used, peft = teachers(w, out)
    shas = [r["adapter_hash"] for r in rec["rounds"]["rounds"]]
    assert len(shas) == 4 and [c["steps"] for c in w.rounds.calls] == [7] * 4  # no early stop: every round ran
    # rounds 1-2 against the starting weights (the base model here), after 14 updates the student of round 2
    assert used == [None, None, peft[shas[1]], peft[shas[1]]]
    assert [r["teacher_adapter"] for r in rec["rounds"]["rounds"]] == [None, None, shas[1], shas[1]]
    assert rec["rounds"]["teacher_sync_steps"] == 14

    # resumed from the recorded sub-steps, the same teachers are reconstructed and nothing is trained again
    again, _ = w.drive(start="dev")
    assert again == out and len(w.rounds.calls) == 4


def test_without_the_knob_the_teacher_stays_the_generations_start(tmp_path, monkeypatch):
    w = World(tmp_path, OPSD % "", "strategy.stop.params={patience: 4}", monkeypatch=monkeypatch)
    out, _ = w.drive()
    rec, used, _ = teachers(w, out)
    assert used == [None] * 4 and "teacher_sync_steps" not in rec["rounds"]
    assert [r["teacher_adapter"] for r in rec["rounds"]["rounds"]] == [None] * 4


def test_sync_every_round_after_an_sft_phase_starts_from_its_result(tmp_path, monkeypatch):
    w = World(tmp_path, "strategy.train.params={loss: sft_then_opsd, rounds: 2, steps_per_round: 5, "
                        "teacher_sync_steps: 5, probe_items_per_template: 1}", "strategy.stop.params={patience: 4}",
              monkeypatch=monkeypatch)
    out, _ = w.drive()
    rec, used, peft = teachers(w, out)
    sft_sha, r1_sha = rec["phases"][0]["adapter_hash"], rec["rounds"]["rounds"][0]["adapter_hash"]
    assert used == [peft[sft_sha], peft[r1_sha]]


def test_e4_sync_arms_differ_in_the_interval_only(tmp_path):
    e4 = load_experiment("E4")
    settings, strategies = {}, {}
    for name in e4.all_arms():
        _, strategy = load_config(derive(REPO / "configs" / "base.yaml", tmp_path / name, list(e4.arm_overrides(name))))
        strategies[name], settings[name] = strategy, tr.TrainSettings.from_spec(strategy)
    rounds = {n: s for n, s in settings.items() if s.loss in tr.ROUND_TRAINER}
    assert set(rounds) == {"opsd", "two-phase", "opsd-sync100", "opsd-sync200", "opsd-sync400", "grpo"}
    # the same updates and rollout refresh for every arm with rounds, and no early stop
    assert {(s.rounds * s.steps_per_round, s.steps_per_round, s.patience >= s.rounds) for s in rounds.values()} \
        == {(800, 100, True)}
    assert {n: s.teacher_sync_steps for n, s in settings.items() if s.loss == "opsd"} == {
        "opsd": None, "opsd-sync100": 100, "opsd-sync200": 200, "opsd-sync400": 400}
    control = strategies["opsd"].train.params
    for n in ("opsd-sync100", "opsd-sync200", "opsd-sync400"):
        params = dict(strategies[n].train.params)
        assert params.pop("teacher_sync_steps") and params == control
    variable = next(v for v in e4.independent_variables if v.key == "strategy.train.params.teacher_sync_steps")
    assert list(variable.values) == [None, 100, 200, 400]
