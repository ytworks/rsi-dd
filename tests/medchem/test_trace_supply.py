"""The supervisor cannot take generation workers for empty traces."""

from contextlib import closing
from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_all_failed_exploration import CASES, CFG, POLICY, collection
from test_native_answer_ce import StrictProcessor, sampled
from test_online import system  # noqa: F401
from test_online_teacher import job

from rsi.continuous.ledger import Ledger
from rsi.medchem import (
    live,
    outcome_learning,
    shadow,
    stream,
    teacher,
    trace_candidates,
)
from rsi.medchem.common import digest, dumps, write
from scripts import continuous_host as host
from scripts import continuous_telemetry as telemetry


def publish(tmp_path, state, rows):
    state.update(code="test", identity="test", epoch="session")
    receipt = trace_candidates.inventory(
        state,
        {"code": "test", "step": 9, "key": "child"},
        {row["id"]: (row, True, None) for row in rows},
        lambda _: None,
    )
    write(tmp_path / "state/current.json", state)
    write(tmp_path / "state" / trace_candidates.RECEIPT, receipt)
    return receipt["rows"]


@pytest.mark.parametrize(
    "case", ["whitespace", "parsed_empty", "same", "one_side", "usable"]
)
def test_queue_eligibility_agrees_with_original_training_draws(tmp_path, case):
    host.setup(tmp_path)
    state = {"step": 8, "latest": "M0", "recipe": asdict(POLICY)}
    write(tmp_path / "state/current.json", state)
    proc = StrictProcessor()
    ready = []
    for i in range(8):

        def generate(index, truth):
            thought = "  \t\n"
            if case == "usable" or (case == "one_side" and not index):
                thought = f"raw trial {index}"
            if case == "same":
                thought = "unchanged"
            reply = sampled(
                dumps(truth if index else dict(truth, value=999)), thought=thought
            )
            if case == "parsed_empty":
                reply["reasoning"] = ""
            return reply

        _, _, row, _ = collection(i, score=0.1, generate=generate)
        ex = stream._restore(CASES[i], row, proc=proc)
        plan = outcome_learning.plan(proc, ex)
        assert not plan.teacher and bool(plan.winner) == (case == "usable")
        assert trace_candidates.potential(row, state["recipe"]) == (
            bool(plan.winner),
            False,
        )
        write(tmp_path / "incoming/1/ready" / (row["id"] + ".json"), row)
        ready.append(row)
    # A pre-upgrade supply snapshot must not hide the corrected count.
    verified = publish(tmp_path, state, ready if case == "usable" else [])
    write(tmp_path / "meta/supply.json", {"time": host.time.time(), "shortage": False})
    stats = telemetry.supply(tmp_path, state, host.read, host.write)
    assert stats["ready"] == 8
    assert (
        stats["potential_reasoning"]
        == stats["unique_sources"]
        == (8 if case == "usable" else 0)
    )
    assert stats["shortage"] == (case != "usable")
    assert ("trace_mass" in shadow.alternatives(POLICY, ready, verified=verified)) == (
        case == "usable"
    )
    if case != "usable":
        write(tmp_path / "meta/drain.json", {"generation": 1})
        assert not host.shadow_step(
            tmp_path, {"vllm3", "generate3", "vllm4", "generate4"}
        )
        assert not (tmp_path / "meta/drain.json").exists()


def test_confirmation_alone_or_a_plan_never_creates_a_pair():
    _, _, row, _ = collection(1)
    native = row["recipe"]["native"]
    teacher_draw = native["trials"][1]
    key = teacher_draw["checkpoint"]
    native["teacher"] = key
    teacher_draw["confirmed"] = True
    assert trace_candidates.potential(row, {}) == (True, True)
    assert trace_candidates.potential(row, {}, key) == (True, False)
    assert trace_candidates.potential(row, {"pair_learning": False}, key) == (
        False,
        False,
    )
    assert trace_candidates.potential(row, {"kd_learning": False}) == (True, False)
    assert trace_candidates.potential(dict(row, origin="proposal"), {}) == (
        False,
        False,
    )
    native["trials"][0]["reasoning"] = " "
    assert trace_candidates.potential(row, {}) == (False, True)
    assert "pair_share" not in shadow.alternatives(POLICY, [row])
    teacher_draw["reasoning"] = " "
    assert trace_candidates.potential(row, {}) == (False, False)


@pytest.mark.parametrize("draining", [False, True])
def test_spent_traces_cannot_start_meta_from_a_cached_surplus(
    tmp_path, monkeypatch, draining
):
    host.setup(tmp_path)
    state = {"step": 8, "latest": "M0", "recipe": asdict(POLICY), "code": "test"}
    write(tmp_path / "state/current.json", state)
    directory = tmp_path / "incoming/1/ready"
    rows = []
    for i in range(8):
        _, _, row, _ = collection(i)
        write(directory / (row["id"] + ".json"), row)
        rows.append(row)
    publish(tmp_path, state, rows)
    assert not telemetry.supply(tmp_path, state, host.read, host.write)["shortage"]
    (directory / (row["id"] + ".json")).unlink()
    job = {"code": "test", "generation": 1}
    monkeypatch.setattr(host, "trial_request", lambda *_: job)
    monkeypatch.setattr(host, "compose", lambda *_: pytest.fail("drained generators"))
    if draining:
        write(tmp_path / "meta/request.json", job)
        for path in ("meta/drain", "incoming/3/drained", "incoming/4/drained"):
            write(tmp_path / (path + ".json"), {"generation": 1, "id": "drain"})
    assert not host.shadow_step(tmp_path, {"vllm3", "generate3", "vllm4", "generate4"})
    assert not (tmp_path / "meta/drain.json").exists()
    assert not (tmp_path / "meta/active.json").exists()


@pytest.mark.parametrize("blank", [False, True])
def test_worker_counts_only_potential_native_objectives(system, monkeypatch, blank):  # noqa: F811
    student = system.workers[2]
    write(
        live.STATE / "current.json",
        {"recipe": asdict(POLICY), "latest": digest("student")},
    )
    spec = dict(
        job("prediction"), native_learning=True, learning_v3=True, exploration=1
    )
    task = teacher.build(spec, system.records[0], "M0")
    truth = task.verifier_spec["expected"]

    def ask(select, query, *, follow_latest):
        label = dict(truth, value=999) if follow_latest else truth
        return select(), sampled(
            dumps(label), thought="  \n" if blank else str(follow_latest)
        )

    monkeypatch.setattr(system.pool, "ask_one", ask)
    monkeypatch.setattr(student.work, "put", lambda *_: False)
    stats = student.solve("question", spec)
    assert stats["published"] == 1
    assert stats["reasoning_published"] == int(not blank)


@pytest.mark.parametrize("mode", ["reserved", "consumed", "valid"])
def test_real_eligibility_and_switching(tmp_path, monkeypatch, mode):
    host.setup(tmp_path)
    for key, path in (
        ("STATE", "state"),
        ("META", "meta"),
        ("QUEUE", "incoming"),
        ("STEER", "steer"),
    ):
        monkeypatch.setattr(live, key, tmp_path / path)
    state = {
        "step": 8,
        "completed": 1,
        "within": 0,
        "last_trial": 0,
        "cursor": {},
        "history": [],
        "latest": digest("parent"),
        "epoch": "session",
        "identity": "asset",
        "code": "build",
        "recipe": asdict(POLICY),
    }
    rows = []
    directory = live.QUEUE / "1/ready"

    def generate(index, truth):
        turn = sampled(
            dumps(truth if index else dict(truth, value=999)), thought=f"raw {index}"
        )
        if mode == "reserved" and not index:
            turn["ids"].insert(3, 262)
            turn["tokens"] += 1
        return turn

    for i in range(16 if mode == "valid" else 8):
        _, _, row, _ = collection(i, generate=generate)
        assert trace_candidates.potential(row, state["recipe"]) == (True, False)
        write(directory / (row["id"] + ".json"), row)
        rows.append(row)
    if mode == "consumed":
        state["cursor"]["recent"] = [row["semantic_id"] for row in rows]
    write(live.STATE / "current.json", state)
    receipt = live.STATE / trace_candidates.RECEIPT
    ledger = Ledger(live.STATE / "ledger.db", "asset", asdict(POLICY))
    with closing(ledger.db):
        provider = live.MedChemProvider(
            ledger,
            SimpleNamespace(proc=StrictProcessor()),
            stream.TrainStream(CFG, CASES),
            "build",
            enhanced=True,
            supply_path=receipt,
        )
        batch = provider.reserve(state, set())
        provider._validate_batch(batch)
    verified = host.read(receipt)["rows"]
    assert not set(batch["used"]).intersection(verified)
    assert bool(verified) == (mode == "valid")
    assert ("trace_mass" in shadow.alternatives(POLICY, rows, verified=verified)) == (
        mode == "valid"
    )
    stats = telemetry.supply(tmp_path, state, host.read, host.write)
    assert stats["potential_reasoning"] == len(verified)
    assert stats["shortage"] == (mode != "valid")
    services = {"vllm3", "generate3", "vllm4", "generate4"}
    monkeypatch.setattr(
        host, "trial_request", lambda _: {"generation": 2, "code": "build"}
    )
    started = []
    monkeypatch.setattr(host, "compose", lambda *args: started.append(args))
    monkeypatch.setattr(host, "available", lambda: {4: 100000})
    monkeypatch.setattr(host, "up", lambda *a: started.append(a))
    assert not host.shadow_step(tmp_path, services)
    if mode != "valid":
        assert not started and not (live.META / "drain.json").exists()
        if mode == "consumed":
            assert batch["cursor"]["last"]["queue_reasons"] == {"duplicate": 8}
        return
    drain = host.read(live.META / "drain.json")
    for i in (3, 4):
        write(live.QUEUE / str(i) / "drained.json", drain)
    assert host.shadow_step(tmp_path, services)
    assert started[-1] == ("shadow",)
    assert host.shadow_step(tmp_path, {"shadow"})
    assert not (live.META / "yield.json").exists()
    # Rows replaced under a verified name cannot retain the generation GPUs.
    for rid in verified:
        path = directory / (rid + ".json")
        write(path, dict(host.read(path), answer="changed"))
    assert host.shadow_step(tmp_path, {"shadow"})
    assert (live.META / "yield.json").exists()
    assert host.read(live.META / "supply.json")["unique_sources"] == 0


@pytest.mark.parametrize(
    "change", ["epoch", "code", "identity", "step", "latest", "missing"]
)
def test_supply_receipt_is_bound_to_run_and_training_position(tmp_path, change):
    host.setup(tmp_path)
    state = {"step": 8, "latest": "M0", "recipe": dict(asdict(POLICY), thought_slots=1)}
    _, _, row, _ = collection(0)
    for worker in ("0", "2"):
        write(tmp_path / "incoming" / worker / "ready" / (row["id"] + ".json"), row)
    publish(tmp_path, state, [row])

    def pressure(current):
        return telemetry.supply(tmp_path, current, host.read, host.write)

    assert pressure(state)["potential_reasoning"] == 1
    assert not pressure(dict(state, step=9, latest="child"))["shortage"]
    if change == "missing":
        (tmp_path / "state" / trace_candidates.RECEIPT).unlink()
    else:
        state[change] = "other"
    assert pressure(state)["shortage"]


def test_kd_only_requires_distinct_verifiable_weights(tmp_path, monkeypatch):
    from rsi.medchem.native_distillation import FrozenAdapters

    host.setup(tmp_path)
    state = {
        "step": 8,
        "latest": digest("student"),
        "epoch": "live",
        "code": "build",
        "identity": "asset",
        "recipe": dict(asdict(POLICY), thought_slots=1),
    }
    _, _, row, _ = collection(0)
    rid = row["id"]
    write(tmp_path / "incoming/0/ready" / (rid + ".json"), row)
    provider = live.MedChemProvider(
        None,
        None,
        None,
        "build",
        supply_path=tmp_path / "state" / trace_candidates.RECEIPT,
    )
    teacher_key = digest("teacher")
    weight = digest("weight")

    def check(pair=False):
        provider._publish_inventory(
            state,
            {"key": "child", "code": "build", "step": 9},
            {rid: (row, pair, teacher_key)},
        )
        return telemetry.supply(tmp_path, state, host.read, host.write)["shortage"]

    def verified(self, key):
        self.verified[key] = ("adapter", weight)
        return True

    def retired(self, key):
        raise FileNotFoundError(key)

    monkeypatch.setattr(FrozenAdapters, "distinct", retired)
    assert check()
    assert not check(pair=True)
    monkeypatch.setattr(FrozenAdapters, "distinct", verified)
    assert not check()
    state["metrics"] = {"peft": weight}
    assert check()
    state["metrics"] = {"peft": digest("other")}
    assert not check()
