"""End-to-end, no-server native collection tests with a deterministic byte codec."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
from test_stream_mix import CASES, CFG
from test_turns import PROC
from test_verified_experience import reply

from rsi.medchem import (
    blind,
    curriculum_controller,
    live,
    outcome_learning,
    session,
    stream,
    syllabus,
    teacher,
)
from rsi.medchem.common import digest, dumps

POLICY = live.Recipe().v4_policy()


def collection(
    index,
    family="prediction",
    *,
    form=0,
    score=0.5,
    exploration=1,
    historical=False,
    generate=None,
    queue=True,
    case=None,
    policy=None,
):
    case = case or CASES[index]
    native_opts = {}
    if policy is not None:
        if getattr(policy, "early_stop_draws", False):
            native_opts["early_stop_draws"] = True
        if getattr(policy, "estimation_pass_threshold", 1.0) != 1.0:
            native_opts["estimation_pass_threshold"] = policy.estimation_pass_threshold
        if getattr(policy, "pair_min_credit", 0.0) > 0.0:
            native_opts["pair_min_credit"] = policy.pair_min_credit
        if getattr(policy, "pair_min_gap", 0.0) > 0.0:
            native_opts["pair_min_gap"] = policy.pair_min_gap
        if getattr(policy, "structure_shaping", False):
            native_opts["structure_shaping"] = True
    spec = {
        **native_opts,
        "source": case["group"],
        "seed": 101 + index,
        "gen": 1,
        "mode": "anchor",
        "level": 1 + form // 2,
        "planned": False,
        "score": score,
        "block": 0,
        "native_learning": True,
        "learning_v3": True,
        "exploration": exploration,
        "slot": asdict(
            syllabus.Slot(family, form, "anchor", syllabus.FORMS[family][form])
        ),
        "blind_specialist": "historical" if historical else "specialist",
    }
    task = teacher.build(spec, case, "M0")
    truth = task.verifier_spec["expected"]
    pending, rows, calls = [], [], []

    def ask(role, skill, query):
        question, seed, extra = query
        assert not extra and question == blind.view(task)
        assert set(question.verifier_spec) == {"draw", "style"}
        calls.append((question, seed))
        i = len(calls) - 1
        if generate is not None:
            result = generate(i, truth)
        else:
            answer = json.dumps(truth) if i else dumps(dict(truth, value=999))
            result = reply(answer, "原文\n  C=O" if i else "OK! OK.")
        key = digest(role) if role != "student" else "M0"
        return key, result

    def enqueue(kind, job):
        if queue:
            pending.append((kind, json.loads(dumps(job))))
        return queue

    stats = teacher.student(spec, case, CFG, ask, rows.append, enqueue)
    if pending:
        assert not rows
        ((kind, job),) = pending
        stats.update(teacher.assist(kind, job, case, CFG, ask, rows.append, POLICY))
    assert len(calls) == len({s for _, s in calls})
    return stats, task, json.loads(dumps(rows))[0], calls


@pytest.mark.parametrize(
    "score,exploration,n",
    [(0.95, 2, 1), (0.6, 1, 2), (0.6, 3, 4), (0.15, 1, 4), (0.15, 3, 8)],
)
@pytest.mark.parametrize("queue", [True, False])
def test_budget_is_fixed_before_grading_even_when_all_fail(
    score, exploration, n, queue
):
    def fail(i, truth):
        return reply(dumps(dict(truth, value=i + 20)), "検証用" + str(i))

    stats, task, row, calls = collection(
        0, score=score, exploration=exploration, generate=fail, queue=queue
    )
    assert len(calls) == n == curriculum_controller.budget(score, exploration)
    assert stats["all_failed"] and row["origin"] == "reference"
    example = stream._restore(CASES[0], row, strategy=POLICY)
    assert example.answer == dumps(task.verifier_spec["expected"])
    assert all(t["answer"] != example.answer for t in example.native["trials"])
    assert not example.sampled_ids and not example.reasoning
    assert bool(outcome_learning.plan(PROC, example).winner) == (n > 1)


def test_holdout_value_change_does_not_change_any_request():
    _, task, _, first = collection(0)
    truth = task.verifier_spec["expected"]["value"]
    changed = dict(
        CASES[0],
        compounds=[
            dict(c, value=12345 if c["value"] == truth else c["value"])
            for c in CASES[0]["compounds"]
        ],
    )
    _, _, row, second = collection(0, case=changed)
    assert first == second
    with pytest.raises(ValueError):
        stream._restore(CASES[0], row, strategy=POLICY)


def test_failure_creates_an_independent_foundation_exercise_while_direct_learning_continues():
    stats, task, row, _ = collection(0, generate=lambda i, y: reply("{}", "無効"))
    trainer = stream.TrainStream(CFG, CASES, proc=PROC)
    initial, cursor, used = trainer.reserve_batch(1, 0, {}, [row], POLICY)
    assert len(initial) == 16 and not used and all(not e.native for e in initial)
    batch, cursor, used = trainer.reserve_batch(1, 1, cursor, [row], POLICY)
    assert used == [row["id"]]
    assert stats["independent_invalid"] == 2
    assert cursor["last"]["reasoning_examples"] == 0
    [practice] = [
        r
        for r in cursor["last"]["admissions"]
        if r.get("foundation_for") == "estimation"
    ]
    assert (
        practice["source_id"] != task.group_id
        and practice["topic"] == "classification"
        and practice.get("stage") is None
    )
    for ex in batch:
        assert session._target(ex).answer == ex.answer


@pytest.mark.parametrize("family", syllabus.FAMILIES)
def test_all_eight_forms_generate_unassisted_original_samples_and_roundtrip(family):
    def solve(i, t):
        return reply("  " + json.dumps(t) + "\n", "予測  . $x$ " + str(i))

    _, task, row, calls = collection(0, family, generate=solve)
    restore = stream._restore(CASES[0], row, strategy=POLICY)
    assert all(q == blind.view(task) for q, _ in calls)
    assert restore.answer.startswith("  {") and restore.answer.endswith("\n")
    assert restore.native["trials"][0]["answer"] == restore.answer
    assert restore == live.load_example(json.loads(dumps(live.dump_example(restore))))
    assert session._target(restore).answer == restore.answer


def test_nonstop_outputs_are_archived_as_failed_and_never_rewritten_as_targets():
    def stopped(i, t):
        return dict(
            reply(json.dumps(t), "未完了"), finish_reason="length", truncated=True
        )

    stats, _, row, _ = collection(0, generate=stopped)
    assert stats["all_failed"] == 1
    assert row["origin"] == "reference" and not stats["blind_passed"]
    assert all(
        not t["valid"] and t["answer"].startswith("{")
        for t in row["recipe"]["native"]["trials"]
    )
    assert not outcome_learning.plan(PROC, stream._restore(CASES[0], row)).winner
