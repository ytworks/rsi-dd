"""Exercise checkpoint and lease handling with synthetic files and no device."""

import json
import sqlite3
import struct
from dataclasses import asdict

import pytest

from rsi.continuous.experiments import ARMS, spec, validate
from rsi.continuous.ledger import Ledger
from rsi.medchem import live
from rsi.medchem.common import config, digest, read, write
from rsi.medchem.forecast import _Interleave
from rsi.train._runtime import tensors_sha256
from scripts import continuous_cache as cache
from scripts import continuous_host as host
from scripts.continuous_progress import render, snapshot
from scripts.medchem_branch import create


def committed_run(assets):
    source = assets / "continuous/main"
    host.setup(source)
    recipe = {
        k: v
        for k, v in asdict(live.Recipe().upgraded()).items()
        if k not in live.V2_FIELDS
    }
    state = source / "state"
    db = Ledger(state / "ledger.db", "fixed-identity", recipe)
    run = db.begin("test", None)
    for step in range(1, 4):
        parent = run["latest"]
        b = {
            "step": step,
            "generation": run["completed"] + 1,
            "parent": parent,
            "cursor": {"offset": 16 * step},
            "recipe": recipe,
            "used": [str(step)],
            "identity": run["identity"],
        }
        key = digest(b)
        b.update(key=key, examples=[])
        folder = source / "ckpt" / key
        adapter = folder / "adapter"
        adapter.mkdir(parents=True)
        write(adapter / cache.CONFIG, {})
        (adapter / cache.WEIGHTS).write_bytes(
            struct.pack("<Q", 2) + b"{}example" + bytes([step])
        )
        (folder / "optimizer.pt").write_bytes(b"cpu-only-test")
        body = {
            "step": step,
            "parent": parent,
            "key": key,
            "peft": tensors_sha256(adapter),
            "peft_config": cache.sha(adapter / cache.CONFIG),
            "optimizer": cache.sha(folder / "optimizer.pt"),
        }
        write(folder / "train_binding.json", dict(body, manifest_hash=digest(body)))
        db.reserve(b)
        db.commit(b, {"step": step, "peft": body["peft"], "loss": 1, "train_s": 5}, 2)
        run = db.state()
    db.db.close()
    write(state / "current.json", dict(run, cursor=None))
    write(state / "stop", {})
    write(state / "command.json", {"epoch": "test"})
    write(source / "supervisor.json", {"epoch": "test", "stopped": True})
    write(source / "reports/continuous/gate-000000000.json", {"private_result": True})
    return source, run


def test_isolated_copy_keeps_real_cursor_and_optimizer(tmp_path, monkeypatch):
    source, run = committed_run(tmp_path)
    origin = source / "state/ledger.db"
    entries = {p.name for p in origin.parent.iterdir()}
    before = cache.sha(origin)
    branch = create(tmp_path, "trial", "E10", 417, 16, from_step=3)
    root = source.parent / "trial"
    assert (
        read(root / "state/branch.json")
        == read(root / "serve/development.json")
        == validate(branch)
    )
    ledger = Ledger(root / "state/ledger.db", run["identity"], {})
    state = ledger.begin("comparison", None)
    live.initialize_policy(ledger, state, branch)
    assert state["step"] == 3 and state["within"] == 1 and ledger.used("3")
    assert (
        state["cursor"] == run["cursor"] and ledger.last_batch()["key"] == run["latest"]
    )
    assert (
        state["recipe"]["numeric_curriculum"] and state["recipe"]["thought_slots"] == 8
    )
    assert state["gpu_seconds"] == 0 and not list((root / "reports").rglob("*.json"))
    assert read(root / "state/published.json")["step"] == 3
    assert len(list((root / "ckpt").iterdir())) == 2
    assert len(list((root / "state/jobs").glob("*.json"))) == 1
    assert cache.sha(origin) == before
    assert {p.name for p in origin.parent.iterdir()} == entries
    assert cache._forecast(root, state)["forecast_pending"] == []
    ledger.db.close()
    for f in (root / "ckpt").glob("*/optimizer.pt"):
        assert not f.samefile(source / f.relative_to(root))
    monkeypatch.setattr(host, "available", lambda: dict.fromkeys(range(8), 95000))
    started = []
    monkeypatch.setattr(host, "up", lambda *services, **kw: started.extend(services))
    host.required(root, set(), False)
    assert "train" in started and not set(started) & {"vllm5", "vllm6", "assessment"}
    with pytest.raises(ValueError):
        create(tmp_path, "trial", "E0", 417, 16, from_step=3)


def test_branch_preserves_committed_wal_without_opening_original(tmp_path):
    source, _ = committed_run(tmp_path)
    state = source / "state"
    db = sqlite3.connect(state / "ledger.db")
    try:
        db.execute("PRAGMA wal_autocheckpoint=0")
        with db:
            db.execute("INSERT INTO consumed VALUES('wal-only',3)")
        before = {p.name: cache.sha(p) for p in state.glob("ledger.db*")}
        assert "ledger.db-wal" in before
        create(tmp_path, "wal-test", "E8", 417, 512, from_step=3)
        assert before == {p.name: cache.sha(p) for p in state.glob("ledger.db*")}
        copied = Ledger(
            source.parent / "wal-test/state/ledger.db", "fixed-identity", {}
        )
        assert copied.used("wal-only")
        copied.db.close()
    finally:
        db.close()


def test_branch_never_follows_a_ledger_link(tmp_path):
    source, _ = committed_run(tmp_path)
    state = source / "state"
    (state / "ledger.db-wal").symlink_to(state / "ledger.db")
    with pytest.raises(ValueError, match="unsafe ledger"):
        create(tmp_path, "linked", "E8", 417, 16, from_step=3)


@pytest.mark.parametrize("mode", ["active", "pending", "damaged", "stale", "cursor"])
def test_incomplete_source_is_never_published(tmp_path, mode):
    source, run = committed_run(tmp_path)
    if mode == "active":
        (source / "state/stop").unlink()
    elif mode == "damaged":
        (source / "ckpt" / run["latest"] / "optimizer.pt").write_bytes(b"bad")
    elif mode == "pending":
        with sqlite3.connect(source / "state/ledger.db") as db:
            db.execute("INSERT INTO pending VALUES(1,'{}')")
    elif mode == "cursor":
        with sqlite3.connect(source / "state/ledger.db") as db:
            db.execute("UPDATE run SET body=?", (json.dumps(dict(run, cursor={})),))
    with pytest.raises(ValueError):
        create(tmp_path, "trial", "E0", 417, 16, from_step=4 if mode == "stale" else 3)
    assert not (source.parent / "trial").exists()


def test_clean_m0_arms_and_protocol_identity(tmp_path, monkeypatch):
    (tmp_path / "continuous").mkdir()
    initial = live.Recipe()
    for arm in ARMS:
        branch = create(tmp_path, arm.lower(), arm, 733, 248, from_step=0)
        assert not (tmp_path / "continuous" / arm.lower() / "state/ledger.db").exists()
        policy = live.branch_recipe(initial, branch)
        assert policy.enhanced and policy.learning_v2 and policy.upgraded() == policy
        assert policy.retain_student_turns == (arm in ("E1", "E10"))
        assert policy.numeric_curriculum == (arm in ("E2", "E10"))
        assert policy.retain_revision_context == (arm in ("E4", "E10"))
        with pytest.raises(ValueError):
            validate(dict(branch, updates=24))
    with pytest.raises(ValueError):
        spec("E9", 0, "M0", 8, 417)
    monkeypatch.setattr(live, "INPUT", tmp_path)
    write(tmp_path / "manifest.json", {})
    cfg = config()
    legacy = {
        "generations": None,
        "batch_size": 16,
        "initial_examples": 128,
        "max_examples": 2048,
        "queue_per_replica": 64,
        "meta": {
            "interval": 3,
            "min_gpu_hours": 2,
            "fraction": 0.10,
            "max_gpu_hours_per_seed": 2,
            "train_seeds": [417, 733],
            "eval_seeds": [53, 97],
            "steps": 2,
        },
    }
    assert live.identity(cfg) == digest(
        [
            "continuous-v1",
            live.MODEL_REV,
            live.TRAIN_REV,
            {},
            cfg["seed"],
            cfg["rank"],
            cfg["max_seq_len"],
            legacy,
        ]
    )
    assert live.identity(dict(cfg, rank=cfg["rank"] + 1)) != live.identity(cfg)
    assert [
        live.Recipe(effective_lr=lr).actual_lr() for lr in ("low", "standard", "high")
    ] == [1.5e-5, 3e-5, 5e-5]


def test_fair_scheduling_preserves_indexes_with_out_of_order_replies():
    class Fleet:
        def ask(self, key, queries, check, *, fresh, on_reply):
            for i in reversed(range(len(queries))):
                on_reply(i, queries[i], queries[i])

    seen = {}
    interleaved = []
    service = _Interleave(Fleet(), 128, lambda: interleaved.append(len(seen)))
    service.ask(
        "M0",
        list(range(576)),
        lambda: None,
        fresh=True,
        on_reply=lambda i, q, r: seen.update({i: q}),
    )
    assert interleaved == [128, 256, 384, 512]
    assert seen == dict(enumerate(range(576)))


def test_stopped_measurement_and_assessment_lease(tmp_path):
    root = tmp_path / "continuous/main"
    host.setup(root)
    write(root / "state/current.json", {"step": 3, "completed": 0})
    write(root / "state/status.json", {"stage": "stopped", "manual": True})
    progress = {
        "status": "measuring",
        "generation": 0,
        "key": "M0",
        "completed": 204,
        "total": 576,
    }
    write(root / "reports/continuous/gate-000000000.progress", progress)
    write(
        root / "reports/forecast-v1/status.json",
        dict(progress, total=128, completed=32),
    )
    stopped = snapshot(root, now=250)
    assert stopped["gates"][0]["evaluation"]["status"] == "interrupted"
    assert stopped["forecast"]["progress"]["status"] == "interrupted"
    assert "中断  204/576" in render(stopped)
    write(root / "state/assessing.json", {"step": 3, "time": 249})
    assert snapshot(root, now=250)["gates"][0]["evaluation"]["status"] == "measuring"
    assert not snapshot(root, now=314)["assessing"]


def test_drain_waits_for_supplemental_without_starting_trainer(tmp_path, monkeypatch):
    root = tmp_path / "continuous/main"
    host.setup(root)
    (tmp_path / "private/forecast-v1").mkdir(parents=True)
    write(root / "state/current.json", {"step": 254, "identity": "test"})
    for folder in ("requests", "reports"):
        write(root / f"{folder}/continuous/gate-000000000.json", {"generation": 0})
    events = []
    monkeypatch.setattr(host, "up", lambda *services, **kw: events.extend(services))
    monkeypatch.setattr(host, "compose", lambda *args: events.append(args[0]))
    monkeypatch.setattr(host.time, "sleep", lambda secs: events.append("wait"))
    pending = iter([[0], []])

    def check(target, state):
        assert target == root and state["step"] == 254
        assert read(root / "state/assessing.json")["step"] == 254
        return {"forecast_pending": next(pending), "forecast_errors": 0}

    monkeypatch.setattr(cache, "_forecast", check)
    host.drain(root)
    assert events == ["dispatcher", "vllm5", "vllm6", "assessment", "wait", "down"]
    assert not (root / "state/assessing.json").exists()
