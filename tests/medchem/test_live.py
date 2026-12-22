"""Run the persistent MedChem control path, replacing only GPU operations."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.continuous.controller import RunController, steps_for
from rsi.continuous.ledger import Ledger
from rsi.medchem import live
from rsi.medchem.common import config, digest, dumps, read, write
from rsi.medchem.stream import TrainStream, rollout
from rsi.medchem.tasks import MedChemScorer


class FakeTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.key = "M0"
        self.updates = []

    def start(self, key):
        self.key = key

    def train_step(self, examples, lr, *, key, parent, metadata):
        assert parent == self.key
        assert key == metadata["batch"]
        assert len(examples) == len({e.task.group_id for e in examples}) == 16
        for ex in examples:
            assert ex.task.domain == "medchem" and ex.task.group_id.startswith("train-")
            assert ex.task.image_refs and ex.reasoning is None
            if ex.task.verifier_spec.get("stage_aux"):
                from rsi.medchem.session import _target

                assert _target(ex, keep_turn=True).answer == ex.answer
            else:
                assert MedChemScorer().score(ex.task.verifier_spec, ex.answer).passed
        prev = (
            0
            if parent == "M0"
            else read(live.CKPT / parent / "snapshot.json")["metrics"]["step"]
        )
        metrics = {"loss": 1.0, "step": prev + 1, "tokens": 123, "train_s": 1.5}
        record = {
            "key": key,
            "parent": parent,
            "ordered_ids": [x.key() for x in examples],
            "metadata": metadata,
            "metrics": metrics,
        }
        path = live.CKPT / key / "snapshot.json"
        assert not path.exists(), "duplicate optimizer update"
        write(path, record)
        self.key = key
        self.updates.append(key)
        return metrics


class Solved:
    def ask(self, key, queries, check):
        check()
        return [
            {"answer": dumps(task.verifier_spec["expected"]), "tokens": 1}
            for task, _, _ in queries
        ]


@pytest.fixture
def run(tmp_path, monkeypatch):
    for name in (
        "CKPT",
        "QUEUE",
        "STATE",
        "INPUT",
        "STEER",
        "META",
        "SERVE",
        "REQUESTS",
    ):
        root = tmp_path / name
        root.mkdir()
        monkeypatch.setattr(live, name, root)
    monkeypatch.setattr(
        live,
        "verify_checkpoint",
        lambda path, key, cfg: read(path / key / "snapshot.json"),
    )
    cfg = config()
    sources = [
        {
            "group": f"train-{i}",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * n + "c1ccccc1", "value": n} for n in range(1, 6)
            ],
        }
        for i in range(64)
    ]
    write(live.INPUT / "manifest.json", {"data": digest(sources)})
    trainer = FakeTrainer(cfg)

    def connect(*, epoch="run", count=None, resume=False, real_size=False):
        ledger = Ledger(
            live.STATE / "run.db", live.identity(cfg), asdict(live.Recipe())
        )
        ledger.begin(epoch, count, resume=resume)
        provider = live.MedChemProvider(
            ledger, trainer, TrainStream(cfg, sources), "test-code"
        )
        opts = live.settings()
        if not real_size:
            opts.update(initial_examples=32, max_examples=32)
        return RunController(ledger, provider, opts)

    def generate():
        def publish(item):
            write(live.QUEUE / "1/ready" / (item["id"] + ".json"), item)

        stats = rollout(
            cfg, sources, Solved(), "M0", 1, 0, live.Recipe(), publish, lambda: None
        )
        write(live.QUEUE / "1/last.json", dict(stats, time=1, block=0))

    return SimpleNamespace(
        connect=connect, trainer=trainer, generate=generate, sources=sources
    )


def active():
    return False


def test_first_commit_before_any_assessment_followed_by_real_rollout_ingest(run):
    ctrl = run.connect(real_size=True)
    assert [steps_for(g, ctrl.cfg) for g in range(1, 8)] == [
        8,
        16,
        32,
        64,
        128,
        128,
        128,
    ]
    one = ctrl.tick(active)
    assert one["step"] == 1 and one["parent"] == "M0"
    assert one["counts"] == {"reference": 16} and not one["ended"]
    assert not list(live.REQUESTS.iterdir())
    run.generate()
    two = ctrl.tick(active)
    assert len(two["used"]) == 4
    assert two["counts"] == {"reference": 28, "self": 4}
    assert all(ctrl.ledger.used(rid) for rid in two["used"])
    for _ in range(6):
        end = ctrl.tick(active)
    assert end["ended"] and end["step"] == 8 and end["generation"] == 1
    assert sum(end["counts"].values()) == 128
    live.publish_step(end)
    report = read(live.STATE / "generations/000000001.json")
    assert report["metrics"] == end["metrics"]
    assert report["counts"] == end["counts"]
    assert "examples" not in report
    assert ctrl.tick(active)["parent"] == end["key"]


def test_nine_generations_without_assessment_or_rollback(run):
    ctrl = run.connect()
    parent = "M0"
    for step in range(1, 19):
        row = ctrl.tick(active)
        assert row["step"] == step and row["parent"] == parent
        assert row["generation"] == (step + 1) // 2
        assert row["ended"] is (step % 2 == 0)
        assert len(row["ordered_ids"]) == 16
        parent = row["key"]
        live.publish_step(row)
    state = ctrl.ledger.state()
    assert state["target"] is None and state["completed"] == 9
    assert state["gpu_seconds"] == 27.0 and state["totals"] == {"reference": 288}
    assert len(list((live.STATE / "generations").glob("*.json"))) == 9
    assert not list(live.REQUESTS.iterdir())
    assert ctrl.tick(active)["generation"] == 10


def test_explicit_target_survives_stop_reopen_and_new_interval(run):
    ctrl = run.connect(count=2)
    assert ctrl.tick(active)["step"] == 1
    assert ctrl.tick(lambda: True) is None
    assert ctrl.ledger.pending() is None
    ctrl.ledger.db.close()
    ctrl = run.connect(epoch="resume", resume=True)
    assert ctrl.ledger.state()["target"] == 2
    for step in range(2, 5):
        assert ctrl.tick(active)["step"] == step
    assert ctrl.tick(active) is None
    ctrl.ledger.db.close()
    continued = run.connect(epoch="new", count=1)
    assert continued.ledger.state()["target"] == 3
    assert continued.tick(active)["step"] == 5
    assert continued.tick(active)["step"] == 6
    assert continued.tick(active) is None


@pytest.mark.parametrize("snapshot_written", [False, True])
def test_restart_between_reservation_snapshot_and_sql_commit(run, snapshot_written):
    ctrl = run.connect()
    ctrl.tick(active)
    run.generate()
    batch = ctrl.provider.reserve(ctrl.ledger.state(), set())
    ctrl.ledger.reserve(batch)
    assert batch["used"]
    if snapshot_written:
        ctrl.provider.update(batch)
    ctrl.ledger.db.close()
    run.trainer.key = "M0"
    reopened = run.connect(epoch="resume", resume=True)
    row = reopened.tick(active)
    assert row["key"] == batch["key"] == run.trainer.key
    assert reopened.ledger.pending() is None
    assert len(run.trainer.updates) == 2
    assert all(reopened.ledger.used(rid) for rid in row["used"])
    assert reopened.tick(active)["parent"] == row["key"]


def test_same_size_changes_do_not_pass_the_reservation_check(run):
    ctrl = run.connect()
    state = ctrl.ledger.state()
    batch = ctrl.provider.reserve(state, set())
    before = batch["examples"][0]["answer"]
    batch["examples"][0]["answer"] = before[:-1] + "!"
    with pytest.raises(ValueError, match="checksum"):
        ctrl.provider.update(batch)
    assert not run.trainer.updates
    next_batch = ctrl.provider.reserve(state, {batch["ordered_ids"][0]})
    assert len(next_batch["ordered_ids"]) == len(batch["ordered_ids"])
    assert next_batch["key"] != batch["key"]
    assert batch["ordered_ids"][0] not in next_batch["ordered_ids"]


def test_recipe_can_only_change_one_permitted_field_at_next_generation(run):
    ctrl = run.connect()
    first = ctrl.tick(active)
    decision = {
        "winner": dict(first["recipe"], self_slots=0),
        "parent_recipe": digest(first["recipe"]),
        "generation": 1,
        "status": "adopted",
    }
    write(live.META / "decision.json", decision)
    second = ctrl.tick(active)
    assert second["recipe"] == first["recipe"]
    run.generate()
    third = ctrl.tick(active)
    assert third["recipe"]["self_slots"] == 0
    assert third["counts"] == {"reference": 16}
    assert len(ctrl.ledger.state()["cursor"]["last"]["retired_ids"]) == 16
    assert third["parent"] == second["key"]
    ctrl.tick(active)
    for winner in (
        dict(third["recipe"], lr=3e-5, self_slots=2),
        dict(third["recipe"], opsd=True),
        dict(third["recipe"], allowed_to_stop=True),
    ):
        write(
            live.META / "decision.json",
            dict(
                decision,
                winner=winner,
                generation=2,
                parent_recipe=digest(third["recipe"]),
            ),
        )
        assert asdict(live.recipe_for(ctrl.ledger.state())[0]) == third["recipe"]


def test_mainline_persists_inflight_update_then_resumes_remaining_work(
    run, monkeypatch
):
    from rsi.medchem import prepare

    monkeypatch.setattr(prepare, "stage_cache", lambda *args: None)
    monkeypatch.setattr(live, "TrainerSession", lambda *args: run.trainer)

    def train_data(path, split, cfg):
        assert split == "train"
        return run.sources

    def never_wait(*args, **kwargs):
        pytest.fail("direct training must not require any inference service")

    monkeypatch.setattr(live, "load", train_data)
    monkeypatch.setattr(live, "wait_for_servers", never_wait)
    update = run.trainer.train_step

    def request_stop_during_update(*args, **kwargs):
        if len(run.trainer.updates) == 2:
            (live.STATE / "stop").touch()
        return update(*args, **kwargs)

    monkeypatch.setattr(run.trainer, "train_step", request_stop_during_update)
    command = live.STATE / "command.json"
    write(command, {"epoch": "start", "count": 1, "resume": False})
    live.mainline()
    assert read(live.STATE / "status.json")["stage"] == "stopped"
    state = read(live.STATE / "current.json")
    assert state["step"] == state["within"] == 3
    assert not state["completed"]
    assert len(list((live.STATE / "jobs").glob("*.json"))) == 3
    assert not list((live.STATE / "generations").glob("*.json"))
    write(command, {"epoch": "resume", "count": None, "resume": True})
    (live.STATE / "stop").unlink()
    live.mainline()
    final = read(live.STATE / "current.json")
    assert final["step"] == len(run.trainer.updates) == 8
    assert final["completed"] == final["target"] == 1
    assert final["totals"] == {"reference": 128}
    assert len(list((live.STATE / "generations").glob("*.json"))) == 1


@pytest.mark.parametrize("legacy", [True, False])
def test_pending_objective_is_durable_on_upgrade(run, monkeypatch, legacy):
    ctrl = run.connect()
    b = ctrl.provider.reserve(ctrl.ledger.state(), set())
    assert b["loss_profile"] == live.reasoning.PROFILE
    assert b["dedicated_queues"] is True
    if legacy:
        b.pop("loss_profile")
        b.pop("dedicated_queues")
        b["key"] = digest({k: v for k, v in b.items() if k not in ("key", "examples")})
    ctrl.ledger.reserve(b)
    if legacy:
        with pytest.raises(ValueError, match="loss profile"):
            ctrl.tick(active)
        assert ctrl.ledger.pending() == b and not run.trainer.updates
        return
    update = run.trainer.train_step

    def check(examples, lr, **kwargs):
        assert lr == pytest.approx(b["recipe"]["lr"] * (1 if legacy else 0.3))
        assert kwargs["metadata"].get("loss_profile") == b.get("loss_profile")
        assert bool(kwargs["metadata"]["mix"].get("dedicated_queues")) != legacy
        return update(examples, lr, **kwargs)

    monkeypatch.setattr(run.trainer, "train_step", check)
    assert ctrl.tick(active)["key"] == b["key"]


def test_base_anchor_does_not_change_student_weaknesses(run):
    for replica, key in enumerate(("M0", digest(123))):
        write(
            live.QUEUE / str(replica) / "last.json",
            {"time": replica, "by_topic": {}, "key": key},
        )
    assert [r["key"] for r in live.observations()] == [digest(123)]


@pytest.mark.parametrize("arm", ["E0", "E10"])
def test_development_budget_is_independent_of_generation_and_survives_resume(
    run, monkeypatch, arm
):
    from rsi.continuous.experiments import spec
    from rsi.medchem import prepare

    monkeypatch.setattr(prepare, "stage_cache", lambda *args: None)
    monkeypatch.setattr(live, "TrainerSession", lambda *args: run.trainer)
    monkeypatch.setattr(live, "load", lambda *args: run.sources)
    branch = spec(arm, 0, "M0", 8, 417)
    write(live.STATE / "branch.json", branch)
    write(live.STATE / "command.json", {"epoch": "dev", "count": None, "resume": False})
    live.mainline()
    current = read(live.STATE / "current.json")
    assert current["step"] == len(run.trainer.updates) == 8
    assert current["experiment"] == branch["experiment"]
    assert current["recipe"]["retain_student_turns"] == (arm == "E10")
    assert not (live.STATE / "stop").exists()
    write(
        live.STATE / "command.json", {"epoch": "resume", "count": None, "resume": True}
    )
    live.mainline()
    assert len(run.trainer.updates) == 8
    assert not list(live.REQUESTS.glob("*.json"))


@pytest.mark.parametrize("start,completed,within", [(254, 5, 6), (0, 0, 0)])
def test_e8_follows_confirmed_strategy_before_next_generation(
    run, tmp_path, monkeypatch, start, completed, within
):
    from rsi.continuous.experiments import spec
    from scripts import continuous_host as host
    from scripts.medchem_compare import _strategy_exposure

    root = tmp_path / "branch"
    host.setup(root)
    for key in ("META", "STATE", "CKPT"):
        monkeypatch.setattr(live, key, root / key.lower())
    ctrl = run.connect(real_size=True)
    parent = digest("tip") if start else "M0"
    if start:
        folder = live.CKPT / parent
        write(folder / "binding.json", {"key": parent})
        write(folder / "snapshot.json", {"metrics": {"step": start}})
    state = ctrl.ledger.state()
    state.update(
        latest=parent,
        step=start,
        completed=completed,
        within=within,
        cursor={"curriculum_steps": {"numeric_curriculum": 7}} if start else {},
    )
    branch = spec("E8", start, parent, 512, 417)
    live.initialize_policy(ctrl.ledger, state, branch)
    write(live.STATE / "branch.json", branch)
    write(live.STATE / "policy.json", ctrl.cfg)
    current = dict(state, cursor=None, trial_cursor=live._trial_cursor(state))
    write(live.STATE / "current.json", current)
    assert host.trial_request(root) is None  # no budget earned yet
    write(root / "incoming/1/counter.json", {"gpu_seconds": 20000})
    recipe = state["recipe"]
    winner = dict(recipe, effective_lr="low")
    previous = set()
    # Reserve one batch before the decision. An in-flight batch must never change.
    pending = ctrl.provider.reserve(state, set())
    ctrl.ledger.reserve(pending)
    for horizon in (16, 32, 128):
        job = host.trial_request(root)
        assert job["steps"] == horizon and "control" not in job
        assert job["key"] == parent and job["generation"] == completed
        assert job["trial_id"] not in previous
        previous.add(job["trial_id"])
        assert job["applied_steps"] == start
        assert job["curriculum_steps"] == state["cursor"].get("curriculum_steps", {})
        if horizon > 16:
            assert job["shortlist"] == winner
        write(live.META / "request.json", job)
        decision = {
            "parent": parent,
            "parent_recipe": digest(recipe),
            "generation": completed,
            "strategy_experiment": branch["experiment"],
            "role": "strategy",
            "trial_id": job["trial_id"],
            "slice_id": job["slice_id"],
            "steps": horizon,
            "gpu_seconds": 50,
            "arms": {"incumbent": recipe, "proposed": winner},
            "winner": winner if horizon == 128 else recipe,
            "status": "adopted" if horizon == 128 else "shortlisted",
            "shortlist": winner,
        }
        write(live.META / "slice-result.json", decision)
        active_slice = {
            "start": host.time.time(),
            "prior": host.read(live.META / "cost.json").get("spent", 0),
        }
        write(live.META / "active.json", active_slice)
        host.finish_trial(live.META, active_slice)
        assert (live.META / f"trial-e8-{horizon}-{completed:09}.json").is_file()
        assert not ctrl.ledger.state().get("strategy_applied")
    assert host.trial_request(root) is None
    assert ctrl.tick(active)["recipe"] == recipe
    assert not ctrl.ledger.state().get("strategy_applied")
    changed = ctrl.tick(active)
    assert changed["recipe"] == winner
    assert changed["strategy_applied"]["first_step"] == start + 2
    assert not changed["ended"]
    # The committed change survives restart and isn't double counted.
    ctrl.ledger.db.close()
    resumed = run.connect(epoch="resumed", resume=True, real_size=True)
    again = resumed.tick(active)
    assert again["recipe"] == winner and "strategy_applied" not in again
    assert _strategy_exposure(root, branch, resumed.ledger.state())["updates"] == 2


def _confirm_e8(root, branch, state, **change):
    decision = {
        "status": "adopted",
        "steps": 128,
        "role": "strategy",
        "parent": "M0",
        "generation": 0,
        "trial_id": "c" * 32,
        "strategy_experiment": branch["experiment"],
        "parent_recipe": digest(state["recipe"]),
        "winner": dict(state["recipe"], **change),
    }
    write(live.META / "decision.json", decision)
    write(root / "meta/decision.json", decision)


@pytest.mark.parametrize("seed", [417, 733])
def test_e8_empty_last_update_is_not_exposure(run, tmp_path, seed):
    from rsi.continuous.experiments import spec
    from scripts.medchem_compare import _strategy_exposure

    ctrl = run.connect(real_size=True)
    root = tmp_path / "run"
    branch = spec("E8", 0, "M0", 8, seed)
    live.initialize_policy(ctrl.ledger, ctrl.ledger.state(), branch)
    for _ in range(7):
        ctrl.tick(active)
    state = ctrl.ledger.state()
    control = ctrl.provider.reserve(ctrl.ledger.state(), set())
    _confirm_e8(root, branch, state, self_slots=8)
    row = ctrl.tick(active)
    assert row["ended"] and row["ordered_ids"] == control["ordered_ids"]
    assert row["used"] == [] and row["strategy_configured"]["previous"] == 4
    assert row["recipe"]["self_slots"] == 8 and "strategy_applied" not in row
    assert _strategy_exposure(root, branch, ctrl.ledger.state())["updates"] == 0


def test_e8_waits_for_distinct_training_examples_even_after_resume(run, tmp_path):
    from rsi.continuous.experiments import spec
    from scripts.medchem_compare import _strategy_exposure

    ctrl = run.connect(real_size=True)
    root = tmp_path / "run"
    branch = spec("E8", 0, "M0", 8, 417)
    state = ctrl.ledger.state()
    live.initialize_policy(ctrl.ledger, state, branch)
    _confirm_e8(root, branch, state, self_slots=8)
    ctrl.tick(active)
    run.generate()
    rows = list(live.ingest(ctrl.ledger))
    for item in rows[1:]:
        (live.QUEUE / "1/ready" / (item["id"] + ".json")).unlink()
    unchanged = ctrl.tick(active)
    assert len(unchanged["used"]) == 1 and "strategy_applied" not in unchanged
    ctrl.ledger.db.close()
    ctrl = run.connect(epoch="resumed", resume=True, real_size=True)
    for item in rows[1:]:
        write(live.QUEUE / "1/ready" / (item["id"] + ".json"), item)
    pending = ctrl.provider.reserve(ctrl.ledger.state(), set())
    ctrl.ledger.reserve(pending)
    assert _strategy_exposure(root, branch, ctrl.ledger.state())["updates"] == 0
    assert not any(ctrl.ledger.used(i) for i in pending["used"])
    row = ctrl.tick(active)
    assert len(row["used"]) > 4
    receipt = row["strategy_applied"]
    assert receipt["configured_step"] == 1
    assert receipt["control_ids"] != receipt["batch_ids"] == digest(row["ordered_ids"])
    exposure = _strategy_exposure(root, branch, ctrl.ledger.state())
    assert exposure["updates"] == 1 and exposure["first_step"] == 3


@pytest.mark.parametrize(
    "field,limit,metric,ineffective,effective",
    [
        ("trace_mass", 0.6, "thinking_examples", 0, 1),
        ("max_grad_norm", 0.5, "grad_norm", 0.3, 0.9),
        ("numeric_weighting", "value", "strategy_weight_changes", 0, 1),
    ],
)
def test_e8_requires_observed_objective_change(
    run, tmp_path, field, limit, metric, ineffective, effective
):
    from rsi.continuous.experiments import spec
    from scripts.medchem_compare import _strategy_exposure

    ctrl = run.connect(real_size=True)
    root = tmp_path / "run"
    branch = spec("E8", 0, "M0", 8, 417)
    state = ctrl.ledger.state()
    live.initialize_policy(ctrl.ledger, state, branch)
    _confirm_e8(root, branch, state, **{field: limit})
    for value in (ineffective, effective):
        b = ctrl.provider.reserve(ctrl.ledger.state(), set())
        ctrl.ledger.reserve(b)
        result = ctrl.provider.update(b)
        result[metric] = value
        ctrl.ledger.commit(b, result, 8)
        # The replay request must have the same checksum as before commit.
        assert ctrl.ledger.last_batch() == b
        exposure = _strategy_exposure(root, branch, ctrl.ledger.state())
        assert exposure["updates"] == int(value == effective)


def test_shadow_replays_absolute_freshness_and_curriculum_separately(run, monkeypatch):
    from rsi.medchem import shadow

    recorded = []
    original = TrainStream.reserve_batch

    def observe(self, gen, step, cursor, *args, **kwargs):
        recorded.append(
            (cursor["applied_steps"], cursor["curriculum_steps"]["numeric_curriculum"])
        )
        return original(self, gen, step, cursor, *args, **kwargs)

    monkeypatch.setattr(TrainStream, "reserve_batch", observe)
    policy = live.Recipe().upgraded()
    shadow.training_sets(
        {
            "generation": 5,
            "applied_steps": 254,
            "curriculum_steps": {"numeric_curriculum": 7},
        },
        run.trainer.cfg,
        {"train_seeds": [417], "steps": 2},
        run.sources,
        [],
        {},
        {"incumbent": policy, "candidate": policy},
    )
    assert recorded == [(254, 7), (255, 8)] * 2


@pytest.mark.parametrize(
    "previous,limit,success,exposed",
    [
        (4, 8, 1, False),
        (4, 8, 5, True),
        (8, 4, 5, False),
    ],
)
def test_e8_teacher_requires_verified_material_in_committed_batch(
    run, tmp_path, previous, limit, success, exposed
):
    from rsi.continuous.experiments import spec
    from rsi.medchem import online, teacher
    from scripts.medchem_compare import _strategy_exposure

    root = tmp_path / "run"
    ctrl = run.connect(real_size=True)
    branch = spec("E8", 0, "M0", 8, 417)
    state = ctrl.ledger.state()
    state["recipe"]["teacher"] = previous
    live.initialize_policy(ctrl.ledger, state, branch)
    decision = {
        "status": "adopted",
        "steps": 128,
        "role": "strategy",
        "parent": "M0",
        "generation": 0,
        "trial_id": "b" * 32,
        "strategy_experiment": branch["experiment"],
        "parent_recipe": digest(state["recipe"]),
        "winner": dict(state["recipe"], teacher=limit),
    }
    write(live.META / "decision.json", decision)
    write(root / "meta/decision.json", decision)
    ctrl.tick(active)
    after = ctrl.ledger.state()
    assert after["recipe"]["teacher"] == limit
    assert after["strategy_configured"]["configured_step"] == 1
    assert "strategy_applied" not in after
    assert not _strategy_exposure(root, branch, after)["updates"]
    legacy = dict(after, strategy_applied={"field": "teacher", "first_step": 1})
    assert not _strategy_exposure(root, branch, legacy)["updates"]

    write(live.STATE / "current.json", after)
    cfg = config()
    recipe = live.Recipe(**after["recipe"])
    jobs = teacher.assignments(run.sources, cfg, after, recipe, live.latest_weak(), 1)
    job = next(j for j in jobs if j["slot"]["family"] == "rationale")
    job.update(student="M0", failed="{}")
    case = next(c for c in run.sources if c["group"] == job["source"])
    expected = teacher.build(job, case, "M0").verifier_spec["expected"]
    count = 0

    def ask_one(selector, query, *, follow_latest):
        nonlocal count
        count += 1
        answer = expected if count == success else {"miss": count}
        return "M0", {"answer": dumps(answer), "tokens": 10}

    worker = online.Worker(
        1, cfg, SimpleNamespace(ask_one=ask_one), None, run.sources, None
    )
    result = worker.solve("rescue", job)
    if success > limit:
        assert result["unresolved"] and count == limit
        assert not list(live.ingest(ctrl.ledger))
        assert "strategy_applied" not in ctrl.ledger.state()
        return
    assert result["recovered"]
    (row,) = list(live.ingest(ctrl.ledger))
    assert ("retry_exposure" in row["recipe"]) == exposed
    pending = ctrl.provider.reserve(after, set())
    assert row["id"] in pending["used"]
    ctrl.ledger.reserve(pending)
    assert not _strategy_exposure(root, branch, ctrl.ledger.state())["updates"]
    ctrl.ledger.db.close()
    resumed = run.connect(epoch="resumed", resume=True, real_size=True)
    resumed.tick(active)
    current = resumed.ledger.state()
    exposure = _strategy_exposure(root, branch, current)
    assert exposure["updates"] == int(exposed)
    if exposed:
        assert exposure["first_step"] == 2
        assert current["strategy_applied"]["row_ids"] == [row["id"]]


@pytest.mark.parametrize("pending", [False, True])
def test_unbounded_main_resumes_legacy_tip_with_full_learning(run, pending):
    """A migrated main never imports a development cursor or requires its scores."""
    from rsi.continuous.experiments import spec

    ctrl = run.connect(real_size=True)
    parent = digest("production-254")
    write(live.CKPT / parent / "snapshot.json", {"metrics": {"step": 254}})
    s = ctrl.ledger.state()
    base = live.Recipe(enhanced=True, **dict.fromkeys(live.AUDIT_SWITCHES, True))
    old = {k: v for k, v in asdict(base).items() if k not in live.V2_FIELDS}
    s.update(latest=parent, step=254, completed=5, within=6, recipe=old)
    with ctrl.ledger.db:
        ctrl.ledger._set(s)
    if pending:
        reservation = ctrl.provider.reserve(s, set())
        ctrl.ledger.reserve(reservation)
    ctrl.ledger.db.close()

    ctrl = run.connect(epoch="restart", resume=True, real_size=True)
    ctrl.provider.enhanced = True
    live.initialize_policy(ctrl.ledger, ctrl.ledger.state(), None)
    if pending:
        assert ctrl.ledger.pending() == reservation
        assert ctrl.tick(active)["key"] == reservation["key"]
    else:
        assert ctrl.ledger.state()["latest"] == parent
    updated = ctrl.tick(active)
    expected = live.branch_recipe(base, spec("E10", 254, parent, 16, 417))
    assert updated["recipe"] == asdict(expected)
    assert expected.self_slots == expected.thought_slots == 8
    assert expected.numeric_weighting == "value"
    assert all(updated["recipe"][flag] for flag in live.LEARNING_SWITCHES)
    assert updated["step"] == 255 + int(pending) and updated["generation"] == 6
    assert "experiment" not in updated and ctrl.ledger.state()["target"] is None
    # A later validated strategy must survive the next host restart.
    later = ctrl.ledger.state()
    later["recipe"].update(self_slots=6, numeric_weighting="auxiliary")
    live.initialize_policy(ctrl.ledger, later, None)
    assert ctrl.ledger.state()["recipe"]["self_slots"] == 6
    assert ctrl.ledger.state()["recipe"]["numeric_weighting"] == "auxiliary"


def test_short_full_policy_check_stops_after_two_updates_without_restarting_main(
    run, monkeypatch
):
    from rsi.continuous.experiments import spec
    from rsi.medchem import prepare

    parent = digest("isolated-254")
    write(live.CKPT / parent / "snapshot.json", {"metrics": {"step": 254}})
    ctrl = run.connect(real_size=True)
    state = ctrl.ledger.state()
    state.update(latest=parent, step=254, within=6, completed=5)
    with ctrl.ledger.db:
        ctrl.ledger._set(state)
    ctrl.ledger.db.close()
    (live.STATE / "run.db").rename(live.STATE / "ledger.db")
    write(live.STATE / "published.json", {"key": parent, "step": 254})
    monkeypatch.setattr(prepare, "stage_cache", lambda *args: None)
    monkeypatch.setattr(live, "TrainerSession", lambda *args: run.trainer)
    monkeypatch.setattr(live, "load", lambda *args: run.sources)
    with pytest.raises(ValueError):
        spec("E0", 254, parent, 2, 417)
    write(live.STATE / "branch.json", spec("E10", 254, parent, 2, 417))
    for epoch in ("check", "resume"):
        write(
            live.STATE / "command.json",
            {"epoch": epoch, "count": None, "resume": epoch == "resume"},
        )
        live.mainline()
        s = read(live.STATE / "current.json")
        assert s["step"] == 256 and len(run.trainer.updates) == 2
        assert s["recipe"] == asdict(live.Recipe().main_policy())
        assert read(live.STATE / "status.json")["stage"] == "stopped"
        assert not list(live.REQUESTS.glob("*.json"))
