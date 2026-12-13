"""Offline assessment protocol and promotion decisions on synthetic inputs."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest

from rsi.medchem.common import SKILLS, VERSION, config, digest, dumps, read, write

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
ev = import_module("rsi.medchem.evaluation")

CANDIDATE = "a" * 64
OTHER = "b" * 64
GATE = {"M0": "M0", "best": "M0", "candidate": CANDIDATE}
SEALED = {"M0": "M0", "best": OTHER, "G6": CANDIDATE}
HOLDOUT = {"M0": "M0", "fixed": OTHER, "evolved": CANDIDATE}


@pytest.fixture
def cfg():
    return dict(config(), min_clusters=8, gate_seeds=2, final_seeds=3)


@pytest.fixture
def records():
    compounds = [{"smiles": "C" * i + "C1CCCCC1", "value": i} for i in range(4)]
    return [
        {
            "group": f"private-group-{i}",
            "compounds": compounds,
            "endpoint": "LogD",
            "unit": "log10",
        }
        for i in range(8)
    ]


class Fleet:
    def __init__(self, correct=lambda key, task: key == CANDIDATE):
        self.correct = correct
        self.calls = []
        self.truncate = False
        self.error = None

    def ask(self, key, queries, check, *, fresh=False):
        check()
        self.calls.append((key, [(t.task_id, s) for t, s, _ in queries], fresh))
        if self.error:
            raise self.error
        results = []
        for i, (task, _, extra) in enumerate(queries):
            assert extra == ""
            correct = self.correct(key, task)
            answer = dumps(task.verifier_spec["expected"]) if correct else "bad json"
            truncated = self.truncate and key == CANDIDATE and i == 0
            results.append(
                {
                    "answer": "" if truncated else answer,
                    "tokens": 8,
                    "seconds": i + 1,
                    "calls": 2,
                    "gpu_seconds": 0.25,
                    "truncated": truncated,
                }
            )
        return results


def check():
    return 1000.0


def test_measure_and_summary_keep_each_cell_and_charge_actual_requests(cfg, records):
    tasks = ev.task_set(records, "train_dev", cfg["seed"])[:2]
    fleet = Fleet(lambda key, task: task == tasks[0])
    rows = ev.measure(fleet, CANDIDATE, tasks, [7, 1], check, fresh=True)
    cells = [(t.task_id, s) for t in tasks for s in [7, 1]]
    assert fleet.calls == [(CANDIDATE, cells, True)]
    assert [(row["t"], row["seed"]) for row in rows] == cells
    assert ev.summary(rows) == {
        "credit": 0.5,
        "components": {"structure": 1.0, "rationale": 0.0},
        "items": 2,
        "clusters": 2,
        "responses": 4,
        "exact": 0.5,
        "invalid": 0.5,
        "truncated": 0,
        "tokens": 8,
        "calls": 2,
        "median_s": 2.5,
        "gpu_seconds": 1.0,
    }
    with pytest.raises(ValueError, match="empty evaluation"):
        ev.summary([])
    with pytest.raises(ValueError):
        ev.measure(
            SimpleNamespace(ask=lambda *a, **kw: []), CANDIDATE, tasks, [1], check
        )


def test_paired_is_order_independent_and_demands_matching_item_group_and_seed(
    cfg, records
):
    tasks = ev.task_set(records, "meta_dev", cfg["seed"])[:2]
    a, b = [ev.measure(Fleet(), key, tasks, [1, 3], check) for key in (CANDIDATE, "M0")]
    assert ev.paired(a, list(reversed(b))) == {"delta": 1, "lower": 1, "alpha": 0.05}
    assert ev.paired(b, a, skill="structure", alpha=0.02) == {
        "delta": -1,
        "lower": -1,
        "alpha": 0.02,
    }
    assert ev.paired(a, a)["lower"] == 0
    altered = [
        b[:-1],
        [],
        *[
            [*b[:-1], {**b[-1], key: val}]
            for key, val in [("seed", 9), ("t", "other"), ("group", "other")]
        ],
    ]
    for invalid in altered:
        with pytest.raises(ValueError, match="incomplete"):
            ev.paired(a, invalid)
    with pytest.raises(ValueError, match="duplicate"):
        ev.paired([*a, a[-1]], b)
    with pytest.raises(ValueError, match="incomplete"):
        ev.paired(a, b, skill="missing")


def test_gate_reuses_aliases_and_pairs_identical_inputs_with_adjusted_alpha(
    records, cfg
):
    fleet = Fleet()
    result = ev.evaluate(fleet, records, "gate", GATE, cfg, check)
    assert len(fleet.calls) == 2 and fleet.calls[0][1] == fleet.calls[1][1]
    assert len(fleet.calls[0][1]) == len(records) * cfg["gate_seeds"]
    assert result["suite"] == VERSION and result["decision"] == "promote"
    assert result["vs_best"]["candidate"] == {
        "delta": 1,
        "lower": 1,
        "alpha": 0.05 / cfg["generations"],
    }
    assert set(result["skill_deltas"]) == set(SKILLS)
    assert result["stats"]["best"] == result["stats"]["M0"]
    assert result["stats"]["candidate"]["clusters"] == len(records)
    assert "private-group" not in dumps(result) and "smiles" not in dumps(result)


@pytest.mark.parametrize("mode", ["tie", "skill_loss", "few_clusters", "truncated"])
def test_gate_cannot_promote_on_sparse_or_degraded_measurements(mode, records, cfg):
    fleet = Fleet()
    if mode == "tie":
        fleet.correct = lambda key, task: True
    if mode == "skill_loss":
        fleet.correct = lambda key, task: (
            ("structure" in task.verifier_spec["skills"]) != (key == CANDIDATE)
        )
    if mode == "few_clusters":
        records[0]["group"] = records[1]["group"]
    if mode == "truncated":
        fleet.truncate = True
    result = ev.evaluate(fleet, records, "gate", GATE, cfg, check)
    assert result["decision"] == (
        "insufficient_evidence" if mode == "few_clusters" else "retain"
    )
    if mode == "skill_loss":
        assert result["vs_best"]["candidate"]["delta"] > 0
        assert result["skill_deltas"]["structure"]["lower"] < -0.05
    if mode == "truncated":
        assert result["stats"]["candidate"]["truncated"] > 0.01


@pytest.mark.parametrize(
    "role,models",
    [("steer", {"current": "M0"}), ("sealed", SEALED), ("l2_holdout", HOLDOUT)],
)
def test_reporting_uses_the_intended_cohort_and_seed_budget(role, models, records, cfg):
    fleet = Fleet()
    result = ev.evaluate(fleet, records, role, models, cfg, check)
    n = (1 if role == "steer" else cfg["final_seeds"]) * len(records)
    assert set(result["stats"]) == set(models) and all(
        v["responses"] == n for v in result["stats"].values()
    )
    assert "decision" not in result
    if role == "steer":
        assert "conclusion" not in result and "vs_M0" not in result
    else:
        assert result["conclusion"] == "improvement_confirmed"
        fleet.correct = lambda key, task: key == OTHER
        result = ev.evaluate(fleet, records, role, models, cfg, check)
        assert result["conclusion"] == "not_confirmed"
        if role == "sealed":
            assert (
                result["vs_M0"]["best"]["lower"] > 0
                and result["vs_M0"]["G6"]["delta"] == 0
            )
        else:
            assert result["evolved_vs_fixed"]["delta"] == -1


@pytest.fixture
def service(tmp_path, monkeypatch, cfg, records):
    """Poll on the worker's sleep, with real filesystem locks and a controlled wall clock."""
    folders = {k: tmp_path / k for k in ("requests", "reports", "state", "private")}
    for path in folders.values():
        path.mkdir()
    env = SimpleNamespace(
        **folders, now=100.0, deadline=120.0, fleet=Fleet(), loaded=[]
    )
    env.active = env.requests / "active.json"
    env.poll = lambda: ev.process_request(env.fleet, cfg, "dataset", **folders)

    def load(private, role, settings):
        assert private == env.private and settings == cfg
        env.loaded.append(role)
        return records

    def submit(role="steer", models=None, gen=1, run="main"):
        client = ev.RemoteEvaluation(run, "dataset", env.requests, env.reports)
        return client(role, models or {"current": "M0"}, gen, lambda: env.deadline)

    def tick(seconds):
        env.now += seconds
        env.poll()

    env.submit = submit
    monkeypatch.setattr(ev, "time", SimpleNamespace(time=lambda: env.now, sleep=tick))
    monkeypatch.setattr(ev, "load", load)
    monkeypatch.setattr(ev, "version", lambda: "code")
    return env


def test_live_job_owns_its_deadline_and_abandoned_requests_do_not_run(service):
    s = service
    write(s.requests / "deadline", {"deadline": 0})  # old global sentinel
    write(s.requests / "old.json", {"run": "other"})
    result = s.submit()
    assert result["role"] == "steer" and s.loaded == ["steer"]
    previous = read(s.active)
    assert previous["deadline"] == s.deadline
    # A dead client leaves a valid request without a reply and without a lock.
    (s.reports / (digest(previous) + ".json")).unlink()
    s.poll()
    assert s.loaded == ["steer"]
    s.deadline += 10
    assert s.submit() == result and s.loaded == ["steer", "steer"]
    assert read(s.active)["attempt"] != previous["attempt"]
    s.deadline = s.now
    with pytest.raises(TimeoutError):
        s.submit()


def test_expiry_before_dispatch_and_during_inference_is_not_a_completed_result(service):
    s = service
    s.deadline = s.now + 0.25
    with pytest.raises(TimeoutError):
        s.submit()
    assert not s.loaded and not s.fleet.calls
    s.deadline = s.now + 10
    old_ask = s.fleet.ask

    def expired(*args, **kwargs):
        rows = old_ask(*args, **kwargs)
        s.now = s.deadline
        return rows

    s.fleet.ask = expired
    with pytest.raises(TimeoutError):
        s.submit()
    assert all("result" not in read(p) for p in s.reports.glob("*.json"))
    s.fleet.ask = old_ask
    s.deadline += 20
    assert s.submit()["role"] == "steer"


def test_superseded_job_cannot_publish_a_score_for_its_replacement(service):
    s = service
    old_ask = s.fleet.ask

    def superseded(*args, **kwargs):
        rows = old_ask(*args, **kwargs)
        write(s.active, {"attempt": "replacement"})
        return rows

    s.fleet.ask = superseded
    with pytest.raises(RuntimeError, match="evaluation failed"):
        s.submit()
    s.fleet.ask = old_ask
    assert all("result" not in read(p) for p in s.reports.glob("*.json"))
    assert s.submit()["stats"]["current"]["clusters"] == 8


@pytest.mark.parametrize(
    "role,models,g,run",
    [
        ("sealed", SEALED, 5, "main"),
        ("sealed", SEALED, 6, "control"),
        ("l2_holdout", HOLDOUT, 5, "control"),
        ("l2_holdout", HOLDOUT, 6, "main"),
        ("train", {"current": "M0"}, 1, "main"),
        ("gate", SEALED, 6, "main"),
        ("gate", {**GATE, "candidate": "../bad"}, 1, "main"),
        ("gate", {**GATE, "M0": OTHER}, 1, "main"),
    ],
)
def test_invalid_cohorts_are_rejected_before_any_private_access(
    service, role, models, g, run
):
    s = service
    with pytest.raises(RuntimeError, match="evaluation failed"):
        s.submit(role, models, g, run)
    assert (
        not s.loaded and not s.fleet.calls and not (s.state / (role + ".json")).exists()
    )
    assert s.submit()["role"] == "steer"


@pytest.mark.parametrize(
    "role,models,run", [("sealed", SEALED, "main"), ("l2_holdout", HOLDOUT, "control")]
)
def test_private_cohort_can_only_resume_the_identical_comparison(
    service, role, models, run
):
    s = service
    s.fleet.error = TimeoutError("private-record-must-stay-inside")
    with pytest.raises(RuntimeError, match="evaluation failed"):
        s.submit(role, models, 6, run)
    claim = read(s.state / (role + ".json"))
    assert claim["models"] == models and "deadline" not in claim
    assert all("private-record" not in p.read_text() for p in s.reports.glob("*.json"))
    assert any(
        "private-record" in p.read_text() for p in (s.state / "errors").glob("*.json")
    )
    s.fleet.error = None
    s.deadline += 20
    assert s.submit(role, models, 6, run)["conclusion"] == "improvement_confirmed"
    n = len(s.fleet.calls)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        s.submit(
            role,
            {**models, "M0": "M0", "G6" if role == "sealed" else "evolved": OTHER},
            6,
            run,
        )
    assert len(s.fleet.calls) == n and read(s.state / (role + ".json")) == claim


@pytest.mark.parametrize("cutoff", [None, float("nan"), float("inf"), True])
def test_unbounded_jobs_are_rejected_before_dispatch(service, cutoff):
    s = service
    s.deadline = cutoff
    with pytest.raises(ValueError, match="finite evaluation deadline"):
        s.submit()
    assert not s.active.exists() and not s.loaded


def test_a_reply_from_another_attempt_is_never_accepted(service, monkeypatch):
    s = service

    def stale_reply(seconds):
        path = s.reports / (digest(read(s.active)) + ".json")
        write(path, {"request": "other", "result": {"decision": "promote"}})

    monkeypatch.setattr(ev.time, "sleep", stale_reply)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        s.submit()
    assert not s.loaded


def test_a_lost_reply_cannot_block_a_new_job(service, monkeypatch):
    s = service

    def replace_active(seconds):
        write(s.active, {"attempt": "next"})

    with monkeypatch.context() as m:
        m.setattr(ev.time, "sleep", replace_active)
        with pytest.raises(RuntimeError, match="superseded"):
            s.submit()
    assert s.submit()["role"] == "steer"
