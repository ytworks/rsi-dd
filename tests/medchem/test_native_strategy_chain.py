"""Synthetic training and scoring boundaries around the full host/worker handoff."""

import sys
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_joint_policy import pool

from rsi.medchem import (
    development_split,
    live,
    native_meta,
    shadow,
    train,
    trial_resume,
)
from rsi.medchem.common import digest, write
from scripts import continuous_host as host


def test_strategy_chain_keeps_one_parent_and_separates_all_panels(
    tmp_path, monkeypatch
):
    host.setup(tmp_path)
    for name, path in (
        ("META", "meta"),
        ("QUEUE", "incoming"),
        ("STATE", "state"),
        ("CKPT", "ckpt"),
        ("STEER", "reports/steer"),
    ):
        monkeypatch.setattr(live, name, tmp_path / path)
    monkeypatch.setattr(shadow, "TRIALS", tmp_path / "trials")
    # Both services see the same immutable training image throughout.
    build = digest("training image")
    monkeypatch.setattr(live, "version", lambda: build)
    monkeypatch.setattr(trial_resume, "version", lambda: build)
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace())
    monkeypatch.setattr(train, "load_processor", lambda: object())
    monkeypatch.setattr(shadow, "stage_cache", lambda *args: None)
    monkeypatch.setattr(shadow, "export_adapter", lambda *args: None)
    monkeypatch.setattr(shadow, "Fleet", lambda *args: SimpleNamespace())
    monkeypatch.setattr(shadow, "wait_for_servers", lambda *a, **kw: None)
    policy = live.Recipe().v4_policy()
    candidate = replace(policy, effective_lr="one")
    parent = digest("G1")
    settings = live.settings()
    write(live.STATE / "policy.json", settings)
    current = {
        "gpu_seconds": 100_000,
        "within": 0,
        "last_trial": 0,
        "recipe": asdict(policy),
        "code": live.version(),
        "history": [{"block": 1}],
    }
    data = pool(1280)
    screen = pool(64)
    for row in screen:
        row["group"] = "screen-" + row["group"]
        for compound in row["compounds"]:
            for field in ("identity", "series"):
                compound[field] = "screen-" + compound[field]
    assets = {"train": data, "meta_dev": screen}
    monkeypatch.setattr(shadow, "load", lambda root, name, cfg: assets[name])
    training, external, confirmation = development_split.partition(data)
    write(
        live.STATE / "skills-dev.json",
        development_split.manifest(training, external, confirmation),
    )
    groups = {r["group"] for r in training}
    for role in ("teaching", "curriculum"):
        _, left, right, _ = shadow._panels({"seed": 219}, policy, role, 4)
        assert {t.group_id for t in left + right} == {r["group"] for r in screen}

    class Stream:
        def __init__(self, cfg, records):
            self.sources = [r["group"] for r in records]

        def reserve_batch(self, gen, step, cursor, items, recipe, *, weak, history):
            assert gen == 2 and history == [{"block": 1}] and weak == {"initial": 1}
            assert set(self.sources) <= groups
            return (
                [
                    SimpleNamespace(
                        task=SimpleNamespace(group_id=g, kind="medchem_plan"),
                        native=None,
                        key=lambda g=g: g,
                    )
                    for g in self.sources
                ],
                cursor,
                [],
            )

    owners, seeded = {}, []

    class Session:
        def __init__(self, *args, **kwargs):
            self.key = None

        def start(self, key):
            assert key == parent and set(self.numeric_objective.series) == groups
            self.key = key

        def train_step(self, examples, lr, *, key, parent, metadata):
            assert self.key == parent and len(examples) == 16
            self.key = key
            owners[key] = metadata["arm"]
            return {}

    def propose(*args):
        args[-1]["experiment_index"] = 4
        return {"incumbent": policy, "proposed": candidate}

    panels = []

    def measure(fleet, key, tasks, seeds, check, *, fresh):
        assert fresh and seeds == [53, 97]
        panels.append({task.group_id for task in tasks})
        value = float(owners.get(key) == "proposed")
        return [
            {
                "group": t.group_id,
                "t": t.task_id,
                "seed": s,
                "score": value,
                "tokens": 1,
                "primary": value,
                "topic": t.verifier_spec["topic"],
                "family": t.verifier_spec["family"],
                "components": {"structure": value},
            }
            for t in tasks
            for s in seeds
        ]

    monkeypatch.setattr(shadow, "TrainStream", Stream)
    monkeypatch.setattr(shadow, "TrainerSession", Session)
    monkeypatch.setattr(shadow, "train_runtime_seed", seeded.append)
    monkeypatch.setattr(shadow, "measure", measure)
    monkeypatch.setattr(shadow, "propose", propose)
    monkeypatch.setattr(live, "latest_weak", lambda: {"initial": 1})
    stages = []
    for generation, horizon in enumerate((32, 64, 128), 1):
        key = digest(f"G{generation}")
        current.update(
            completed=generation, step=generation * 8, history=[{"block": generation}]
        )
        write(live.STATE / "current.json", current)
        source = {
            "generation": generation,
            "key": key,
            "recipe": current["recipe"],
            "step": current["step"],
            "trial_cursor": {"exposure": {"count": generation}},
        }
        write(live.STATE / "generations" / f"{generation:09}.json", source)
        write(live.CKPT / key / "binding.json", source)
        job = host.trial_request(tmp_path)
        assert job["key"] == parent and job["generation"] == 1
        assert job["steps"] == horizon and job["applied_steps"] == 8
        assert job["exposure"] == {"count": 1}
        assert not stages or job["strategy_id"] == stages[0]["trial_id"]
        stages.append(job)
        write(live.META / "request.json", job)
        active = {
            "start": time.time(),
            "prior": host.read(live.META / "cost.json").get("spent", 0),
        }
        write(live.META / "active.json", active)
        panels.clear()
        if horizon == 64:
            with monkeypatch.context() as pause:

                def interrupt(*args, **kwargs):
                    raise TimeoutError("synthetic pause")

                pause.setattr(shadow, "measure", interrupt)
                assert shadow.compare()["status"] == "paused"
                host.finish_trial(live.META, active)
            resumed = host.trial_request(tmp_path)
            assert resumed["trial_id"] == job["trial_id"]
            assert resumed["slice_id"] != job["slice_id"]
            assert resumed["key"] == parent and resumed["steps"] == 64
            write(live.META / "request.json", resumed)
            active["prior"] = host.read(live.META / "cost.json")["spent"]
            active["start"] = time.time()
            write(live.META / "active.json", active)
        result = shadow.compare()
        host.finish_trial(live.META, active)
        expected = "shortlisted" if horizon < 128 else "adopted"
        assert result["status"] == expected, result.get("reason")
        assert "learning_effects" not in result
        assert ("screening_effects" in result) == (horizon == 64)
        assert ("screening_utility" in result) == (horizon < 128)
        panel = screen if horizon < 128 else confirmation
        assert panels == [{r["group"] for r in panel}] * 5
        assert {t["stage"] for t in result["trials"]} == (
            {"A"} if horizon < 128 else {"B"}
        )
        assert (live.META / f"trial-strategy-{horizon}-000000001.json").exists()
        if horizon < 128:
            assert live.recipe_for(current) == (policy, 0)
            monkeypatch.setattr(
                live, "latest_weak", lambda: pytest.fail("weaknesses re-read")
            )
            monkeypatch.setattr(
                shadow, "_ready", lambda *_: pytest.fail("queue re-read")
            )
            monkeypatch.setattr(
                shadow, "propose", lambda *_: pytest.fail("proposal changed")
            )
            write(live.CKPT / parent / "binding.json", {"key": key + "-wrong"})
            assert host.trial_request(tmp_path) is None
            write(live.CKPT / parent / "binding.json", {"key": parent})
            for field in ("train_seeds", "eval_seeds"):
                altered = dict(settings["meta"], **{field: [12, 34]})
                write(live.STATE / "policy.json", {"meta": altered})
                assert host.trial_request(tmp_path) is None
            write(live.STATE / "policy.json", settings)
        else:
            assert live.recipe_for(current) == (candidate, 1)
            screening = host.read(live.META / "trial-strategy-64-000000001.json")
            decision = host.read(live.META / "decision.json")
            assert native_meta.transfer({}, decision, screening) == {
                "effect_split": "meta_dev",
                **screening["screening_effects"],
            }
            assert native_meta.transfer({}, decision, dict(screening, steps=32)) == {}
            assert host.trial_request(tmp_path) is None
    assert len({j["trial_id"] for j in stages}) == 3
    assert seeded == [417, 417, 733, 733] * 3
    assert not list(shadow.TRIALS.iterdir())


def test_strategy_reuses_training_replies_only_and_never_rebuilds_lost_inputs(tmp_path):
    task = shadow.MedChemFamily().make(pool(1)[0], "structure", 1)
    opts = live.settings()["meta"]
    first = {"trial_id": "a" * 32, "strategy_id": "a" * 32}
    second = dict(first, trial_id="b" * 32)
    start = shadow.Journal(tmp_path, first, dict(opts, steps=32))
    advance = shadow.Journal(tmp_path, second, dict(opts, steps=64))
    calls = []

    def ask(key, queries, check, *, fresh, on_reply):
        calls.append(key)
        on_reply(0, queries[0], {"answer": str(len(calls))})

    def sample(journal, *, material):
        fleet = shadow.ReplayFleet(SimpleNamespace(ask=ask), journal, material=material)
        return fleet.ask("M0", [(task, 45, "")], lambda: None, fresh=True)

    assert sample(start, material=True) == sample(advance, material=True)
    assert sample(start, material=False) != sample(advance, material=False)
    assert len(calls) == 3
    with pytest.raises(shadow.IncompatibleTrial, match="missing strategy"):
        advance.once("ready", list)
