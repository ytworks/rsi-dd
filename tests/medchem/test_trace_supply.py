"""The supervisor cannot take generation workers for empty traces."""

from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_all_failed_exploration import CASES, POLICY, collection
from test_native_answer_ce import StrictProcessor, sampled
from test_online import system  # noqa: F401
from test_online_teacher import job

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
    write(tmp_path / "meta/supply.json", {"time": host.time.time(), "shortage": False})
    stats = telemetry.supply(tmp_path, state, host.read, host.write)
    assert stats["ready"] == 8
    assert (
        stats["potential_reasoning"]
        == stats["unique_sources"]
        == (8 if case == "usable" else 0)
    )
    assert stats["shortage"] == (case != "usable")
    assert ("trace_mass" in shadow.alternatives(POLICY, ready)) == (case == "usable")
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
    for i in range(8):
        _, _, row, _ = collection(i)
        write(directory / (row["id"] + ".json"), row)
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
