"""Interrupt real host transitions at command, SQLite, evaluator and META boundaries."""

import sqlite3
from dataclasses import asdict

import pytest
from test_continuous_host import host  # noqa: F401
from test_native_operations import cli, lineage

from rsi.continuous.ledger import Ledger
from rsi.medchem import live
from rsi.medchem.common import VERSION, config, digest
from scripts import continuous_cache, medchem_final_plan


def interrupted(module, assets, name="native-v4"):
    root = assets / "continuous" / name
    module.bind_native_lineage(root, resume=False)
    module.setup(root)
    module.write(
        root / "state/command.json",
        {
            "epoch": "1" * 32,
            "resume": False,
            "count": 3,
            "fixed": name == "control",
            "native_learning": True,
            "learning_v3": True,
            "requested": 1,
        },
    )
    return root


def mock_launch(module, monkeypatch):
    epochs = []
    monkeypatch.setattr(module, "lease", lambda _: None)
    monkeypatch.setattr(module, "build", lambda _: None)
    monkeypatch.setattr(module, "running", set)
    monkeypatch.setattr(module, "writer_containers", list)
    monkeypatch.setattr(
        module, "launch_supervisor", lambda *args: epochs.append(args[3])
    )
    return epochs


def test_unacknowledged_epoch_starts_only_trainer_and_warmup(
    host,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    root = interrupted(host, tmp_path)
    services = []
    monkeypatch.setattr(host, "up", lambda *args: services.extend(args))
    monkeypatch.setattr(host, "available", dict)
    host.required(root, set(), False)
    assert not services
    monkeypatch.setattr(host, "available", lambda: dict.fromkeys(range(8), 97000))
    host.write(root / "state/current.json", {"epoch": "previous"})
    host.required(root, set(), False)
    assert services[0] == "train"
    assert all(s.startswith("vllm") for s in services[1:])
    host.write(root / "state/current.json", {"epoch": "1" * 32})
    host.required(root, set(services), False)
    assert {"dispatcher", "generate2", "assessment"} <= set(services)


@pytest.mark.parametrize(
    "boundary", ["dispatcher", "schema", "before_begin", "after_begin"]
)
@pytest.mark.parametrize("action", ["resume", "start"])
def test_crashes_around_first_begin(host, tmp_path, monkeypatch, boundary, action):  # noqa: F811
    root = interrupted(host, tmp_path)
    epochs = mock_launch(host, monkeypatch)
    state = root / "state"
    path = state / "ledger.db"
    initial = asdict(live.Recipe().v4_policy())

    # Reproduce the first iteration of a pre-fix dispatcher with GPU7 still busy.
    class ExitPoll(Exception):
        pass

    with monkeypatch.context() as m:
        for field, folder in (
            ("REQUESTS", "requests/continuous"),
            ("SERVE", "serve"),
            ("STATE", "state"),
        ):
            m.setattr(live, field, root / folder)
        m.setattr(live, "config", dict)
        m.setattr(live.time, "sleep", lambda _: (_ for _ in ()).throw(ExitPoll()))
        with pytest.raises(ExitPoll):
            live.dispatch()
    assert host.read(root / "requests/continuous/gate-000000000.json")["key"] == "M0"
    if boundary == "schema":
        db = sqlite3.connect(path)
        db.execute(
            "CREATE TABLE run(id INTEGER PRIMARY KEY CHECK(id=1),body TEXT NOT NULL)"
        )
        db.close()
    elif boundary in ("before_begin", "after_begin"):
        ledger = Ledger(path, "assets", initial)
        if boundary == "after_begin":
            ledger.begin("1" * 32, 3)
        ledger.db.close()
    if boundary == "after_begin" and action == "start":
        # Once begun, only resume may extend this lineage.
        with pytest.raises(SystemExit):
            cli(host, monkeypatch, tmp_path, action)
        assert not epochs
        return
    cli(host, monkeypatch, tmp_path, action)
    command = host.read(state / "command.json")
    assert epochs == [command["epoch"]]
    assert command["resume"] is (boundary == "after_begin")
    ledger = Ledger(path, "assets", initial)
    result = ledger.begin(command["epoch"], command["count"], resume=command["resume"])
    assert result["epoch"] == command["epoch"]
    assert result["target"] == (3 if action == "resume" else None)
    assert result["latest"] == "M0" and result["step"] == 0
    ledger.db.close()


@pytest.mark.parametrize(
    "foreign", ["request", "report", "worker", "step", "pending", "legacy"]
)
def test_recovery_never_accepts_previous_work(host, tmp_path, monkeypatch, foreign):  # noqa: F811
    root = interrupted(host, tmp_path)
    epochs = mock_launch(host, monkeypatch)
    state = root / "state"
    db = Ledger(
        state / "ledger.db",
        "assets",
        asdict(live.Recipe() if foreign == "legacy" else live.Recipe().v4_policy()),
    )
    if foreign == "step":
        with db.db:
            db.db.execute("INSERT INTO steps VALUES(1,'other','M0',1,0,'{}')")
    elif foreign == "pending":
        db.reserve({"parent": "M0", "step": 1, "generation": 1})
    elif foreign == "request":
        host.write(
            root / "requests/continuous/gate-000000000.json",
            {"key": "old", "role": "gate", "generation": 0},
        )
    elif foreign == "report":
        host.write(root / "reports/continuous/gate-000000000.json", {"role": "gate"})
    elif foreign == "worker":
        host.write(root / "incoming/2/ready/replay.json", {"trial": "old"})
    db.db.close()
    command = host.read(state / "command.json")
    for action in ("start", "resume"):
        with pytest.raises(SystemExit):
            cli(host, monkeypatch, tmp_path, action)
    assert not epochs
    assert host.read(state / "command.json") == command


@pytest.mark.parametrize("role", ["sealed", "l2_holdout"])
@pytest.mark.parametrize(
    "evidence", ["claim", "report", "progress", "finite", "finite_report"]
)
def test_global_claim_survives_legacy_request_loss(
    host,  # noqa: F811
    tmp_path,
    monkeypatch,
    role,
    evidence,
):
    root = tmp_path / "continuous/native-v4"
    lineage(host, root)
    if role == "l2_holdout":
        lineage(host, root.parent / "control", fixed=True)
    host.write(
        tmp_path / "public/manifest.json",
        {"config": digest(config()), "benchmark": VERSION},
    )
    old = root.with_name("main")
    host.setup(old)
    stamp = f"{role}-000000001"
    path = {
        "claim": old / "evalstate" / (role + ".json"),
        "report": old / "reports/continuous" / (stamp + ".json"),
        "progress": old / "reports/continuous" / (stamp + ".progress"),
        "finite": tmp_path / "evalstate" / (role + ".json"),
        "finite_report": tmp_path / "reports" / ("c" * 64 + ".json"),
    }[evidence]
    receipt = {"role": role, "generation": 1, "key": "f" * 64}
    host.write(path, {"result": receipt} if evidence == "finite_report" else receipt)
    prior = path.read_bytes()
    with pytest.raises(SystemExit):
        cli(
            host,
            monkeypatch,
            tmp_path,
            "final" if role == "sealed" else "l2",
            "--gen",
            "2",
        )
    # Even registration must not promise a second use.
    for name in (root.name, "control"):
        file = root.parent / name / "state/current.json"
        host.write(file, dict(host.read(file), completed=2, created=12, step=64))
    with pytest.raises(ValueError, match="already requested"):
        medchem_final_plan.register(tmp_path, role, 3, name=root.name)
    assert path.read_bytes() == prior
    assert not list((root / "requests/continuous").iterdir())
    assert not (root / "ckpt" / ("d" * 64)).exists()


@pytest.mark.parametrize("role", ["sealed", "l2_holdout"])
def test_same_claim_allows_only_identical_retry(host, tmp_path, monkeypatch, role):  # noqa: F811
    root = tmp_path / "continuous/native-v4"
    lineage(host, root)
    job = {"role": role, "key": "e" * 64, "generation": 2}
    if role == "l2_holdout":
        lineage(host, root.parent / "control", fixed=True)
        job["fixed"] = "d" * 64
    action = "final" if role == "sealed" else "l2"
    claim = root / "evalstate" / (role + ".json")
    host.write(claim, dict(job, suite_id="protocol", identities={}))
    cli(host, monkeypatch, tmp_path, action, "--gen", "2")
    path = root / "requests/continuous" / f"{role}-000000002.json"
    assert host.read(path) == job
    host.write(claim, dict(job, key="c" * 64))
    with pytest.raises(SystemExit):
        cli(host, monkeypatch, tmp_path, action, "--gen", "2")


@pytest.mark.parametrize("phase", ["between", "paused", "draining", "interrupted"])
def test_expired_shortlist_releases_parent_and_starts_fresh_on_same_budget(
    host,  # noqa: F811
    tmp_path,
    phase,
):
    root = interrupted(host, tmp_path)
    meta = root / "meta"
    state = root / "state"
    recipe = asdict(live.Recipe().v4_policy())
    current = digest("G4")
    old = digest("G1")
    chain = "b" * 32
    next_arm = dict(recipe, effective_lr="one")
    done = {
        "generation": 1,
        "role": "strategy",
        "status": "shortlisted",
        "strategy_id": chain,
        "code": "old",
        "parent": old,
        "steps": 32,
        "arms": {"incumbent": recipe, "proposed": next_arm},
        "shortlist": next_arm,
        "train_seeds": [417, 733],
        "eval_seeds": [53, 97],
        "history": [],
    }
    cost = {"spent": 1000, "by_role": {"strategy": 1}, "generation": 1}
    request = {
        "generation": 1,
        "key": old,
        "trial_id": "3" * 32,
        "strategy_id": chain,
        "steps": 32 if phase == "between" else 64,
        "recipe": recipe,
        "code": "old",
    }
    host.write(meta / "decision.json", done)
    host.write(meta / "cost.json", cost)
    host.write(meta / "request.json", request)
    if phase == "paused":
        host.write(meta / "paused.json", request)
    if phase == "draining":
        host.write(meta / "drain.json", {"generation": 1})
    if phase == "interrupted":
        # Crash after archiving all records and clearing the live decision,
        # before removing the paused allocation and releasing its parent.
        host.write(meta / "paused.json", request)
        host.write(meta / "incompatible" / "old.json", request)
        host.write(
            meta / "retired" / chain / "receipt.json",
            {"decision": done, "request": request, "paused": request, "cost": cost},
        )
        (meta / "decision.json").unlink()
    host.write(state / "policy.json", live.settings())
    host.write(
        state / "current.json",
        {
            "recipe": recipe,
            "history": [],
            "gpu_seconds": 100000,
            "latest": current,
            "code": "new",
            "completed": 4,
            "step": 64,
        },
    )
    host.write(root / "serve/latest.json", {"key": current, "step": 64})
    for gen, key in ((1, old), (4, current)):
        host.write(
            state / "generations" / f"{gen:09}.json",
            {"generation": gen, "recipe": recipe, "step": 16 * gen, "key": key},
        )
        host.write(root / "ckpt" / key / "binding.json", {"key": key})
    pins = set()
    continuous_cache.protected(root, pins)
    assert old in pins
    # The cleanup also runs during a queue shortage, before issuing new work.
    assert not host.shadow_step(root, set())
    record = host.read(meta / "retired" / chain / "receipt.json")
    assert record["decision"] == done and record["request"] == request
    assert record["cost"] == host.read(meta / "cost.json") == cost
    assert not any(
        (meta / f"{name}.json").exists()
        for name in ("drain", "paused", "request", "decision")
    )
    pins = set()
    continuous_cache.protected(root, pins)
    assert old not in pins
    assert current in pins
    fresh = host.trial_request(root)
    assert fresh["steps"] == 32 and fresh["strategy_id"] != chain
    assert fresh["generation"] == 4 and fresh["key"] == current
    assert fresh["budget"] == pytest.approx(100000 / 4 - 1000)
    assert "shortlist" not in fresh and "prior_decision" not in fresh
    host.write(root / "incoming/champions/registry.json", {"general": "M0"})
    teacher = host.trial_request(root)
    assert teacher["role"] == "teaching"
    assert teacher["generation"] == 4 and teacher["key"] == current


@pytest.mark.parametrize("role", ["teaching", "curriculum"])
@pytest.mark.parametrize(
    "phase", ["paused", "draining", "compatible", "active", "branch"]
)
def test_educator_recovery_uses_trial_id_without_crossing_builds(
    host,  # noqa: F811
    tmp_path,
    role,
    phase,
):
    root = interrupted(host, tmp_path)
    meta, state = root / "meta", root / "state"
    recipe = asdict(live.Recipe().v4_policy())
    host.write(state / "policy.json", live.settings())
    host.write(root / "incoming/champions/registry.json", {"general": "M0"})

    def generation(gen, code):
        key = digest(f"G{gen}")
        record = {"generation": gen, "recipe": recipe, "step": 16 * gen, "key": key}
        host.write(state / "generations" / f"{gen:09}.json", record)
        host.write(root / "ckpt" / key / "binding.json", record)
        host.write(
            state / "current.json",
            dict(
                record,
                history=[],
                gpu_seconds=100000,
                latest=key,
                code=code,
                completed=gen,
            ),
        )
        host.write(root / "serve/latest.json", {"key": key, "step": 16 * gen})
        return key

    origin = generation(1, "before")
    other = "curriculum" if role == "teaching" else "teaching"
    cost = {"spent": 1000, "by_role": {other: 1}, "generation": 1}
    host.write(meta / "cost.json", cost)
    job = host.trial_request(root)
    assert job["role"] == role and "strategy_id" not in job
    host.write(meta / "request.json", job)
    if phase == "active":
        host.write(meta / "active.json", {"start": 1, "prior": 1000})
    elif phase == "draining":
        host.write(meta / "drain.json", {"generation": 1})
    else:
        host.write(meta / "paused.json", job)
    if phase == "branch":
        host.write(
            state / "branch.json",
            {"meta_trials": True, "arm": "adaptive", "parent": "M0"},
        )

    current = generation(2, "before" if phase == "compatible" else "after")
    if phase == "active":
        assert host.shadow_step(root, {"shadow"})
    ask = host.trial_request(root)
    pins = set()
    continuous_cache.protected(root, pins)
    if phase in ("compatible", "active", "branch"):
        assert not (meta / "retired").exists()
        assert host.read(meta / "request.json") == job
        assert origin in pins
        if phase == "compatible":
            assert ask["trial_id"] == job["trial_id"]
            assert ask["slice_id"] != job["slice_id"] and ask["key"] == origin
        else:
            assert ask is None
        return
    assert ask and ask["trial_id"] != job["trial_id"]
    assert ask["key"] == current and ask["generation"] == 2
    assert ask["code"] == "after" and ask["role"] == role
    assert origin not in pins and current in pins
    assert host.read(meta / "cost.json") == cost
    receipt = host.read(meta / "retired" / job["trial_id"] / "receipt.json")
    assert receipt["request"] == job
    assert not any(
        (meta / f"{name}.json").exists() for name in ("request", "drain", "paused")
    )
