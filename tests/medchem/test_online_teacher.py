"""Role routing with real MedChem tasks and mock inference only."""

import json
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import stream, syllabus, teacher
from rsi.medchem.common import SKILLS, config, digest, dumps
from rsi.medchem.curriculum import Strategy
from rsi.store.schemas import derive_seed

CFG = config()
WEAK = dict.fromkeys(SKILLS, 0.5)
POLICY = Strategy()
BASE = {"completed": 5, "history": []}
CASES = [
    {
        "group": f"train-{i}",
        "endpoint": "LogD",
        "unit": "log10",
        "compounds": [
            {"smiles": "C" * j + "c1ccccc1", "value": j} for j in range(1, 7)
        ],
    }
    for i in range(48)
]


def job(family="rationale", seed=101, *, level=1, mode="anchor", planned=False):
    form = 0
    slot = syllabus.Slot(
        family, form, "planner" if planned else "anchor", syllabus.FORMS[family][form]
    )
    return {
        "source": CASES[0]["group"],
        "slot": asdict(slot),
        "seed": seed,
        "level": level,
        "gen": 6,
        "score": 0.5,
        "planned": planned,
        "mode": mode,
        "block": 0,
    }


def solved(task):
    return {
        "answer": dumps(task.verifier_spec["expected"]),
        "tokens": 27,
        "reasoning": "one reasoning block",
        "ids": [11, 17],
    }


def fail(*args):
    pytest.fail("unexpected call")


def restore(row):
    row = json.loads(dumps(row))
    assert row["id"] == digest({k: row[k] for k in stream._FIELDS})
    return stream._restore(CASES[0], row)


def test_assignments_cover_anchors_and_replay_adaptive_levels():
    args = (CASES, CFG, BASE, POLICY, WEAK, 7)
    rows = list(teacher.assignments(*args))
    assert rows == list(teacher.assignments(*args))
    assert len({r["source"] for r in rows}) == 16
    assert [x["slot"]["family"] for x in rows[:8]] == list(syllabus.FAMILIES)
    assert sum(x["planned"] for x in rows) == 4
    assert all(x["gen"] == 6 and x["level"] in (0, 1, 2) for x in rows)
    assert all(
        x["mode"] in {"frontier", "weak", "transfer", "review", "explore"}
        for x in rows[8:]
    )


@pytest.mark.parametrize("mode", ["frontier", "weak", "transfer", "review", "explore"])
def test_student_discovery_keeps_new_key_and_rebuilds_override(mode):
    spec = job(mode=mode, level=2)
    published = []

    def ask(role, skill, query):
        assert role == "student" and skill == "rationale"
        task, seed, extra = query
        assert not extra and seed == derive_seed(spec["seed"], "draw", 0)
        assert task.est_difficulty == 2
        assert set(task.verifier_spec) == {"draw", "style"}
        return digest("fresh"), solved(teacher.build(spec, CASES[0], "M0"))

    stats = teacher.student(spec, CASES[0], CFG, ask, published.append, fail)
    assert stats["first_correct"] == 1
    (row,) = published
    assert row["recipe"]["role"] == "student" and row["recipe"]["mode"] == mode
    ex = restore(row)
    assert ex.task.est_difficulty == 2 and ex.task.proposer_ckpt == digest("fresh")
    assert ex.reasoning == "one reasoning block"


def test_new_key_per_student_attempt_and_separate_teacher_rescue():
    calls = []
    queue = []
    published = []

    def ask(role, skill, query):
        task, seed, extra = query
        assert skill == "rationale" and extra == ""
        calls.append((role, seed, task.prompt))
        if len(calls) == 1:
            return digest("initial"), {"answer": "{}", "tokens": 3}
        if role == "student":
            return digest("new"), solved(teacher.build(original, CASES[0], "M0"))
        assert role == "specialist"
        return digest("specialist"), solved(teacher.build(original, CASES[0], "M0"))

    def enqueue(kind, spec):
        queue.append((kind, spec))
        return True

    original = job()
    stats = teacher.student(original, CASES[0], CFG, ask, published.append, enqueue)
    assert stats["first_correct"] == 0 and stats["recovered"] == 1
    assert stats["teacher_requested"] == 1 and stats["retries"] == 1
    ((kind, work),) = queue
    assert kind == "rescue" and work["student"] == digest("initial")
    res = teacher.assist(kind, work, CASES[0], CFG, ask, published.append, POLICY)
    assert res["recovered"] == 1 and res["teacher_attempted"] == 1
    assert len({x[1] for x in calls}) == 3 and len({x[2] for x in calls}) == 1
    student, teacher_row = published
    for row, name in ((student, "new"), (teacher_row, "specialist")):
        assert row["recipe"]["student"] == digest("initial")
        assert row["teacher_key"] == digest(name)
        assert restore(row).reasoning
    assert student["semantic_id"] == teacher_row["semantic_id"]


def test_failed_answers_never_enter_independent_attempts():
    work = dict(job(), student=digest("student"), failed="{}")
    calls, rows = [], []

    def ask(role, skill, query):
        task, seed, extra = query
        calls.append((role, seed, task))
        assert not extra and set(task.verifier_spec) == {"draw", "style"}
        return digest(role), {"answer": "{}", "tokens": 10}

    result = teacher.assist("rescue", work, CASES[0], CFG, ask, rows.append, POLICY)
    assert result["revisions"] == 0 and not rows
    assert len(calls) == len({s for r, s, q in calls}) == POLICY.teacher
    assert all(q == calls[0][2] for _, _, q in calls)


def test_planner_draws_and_solver_are_separate_identities():
    original = job(planned=True, mode="transfer", level=2)
    plan = {"target": 1, "difficulty": 0, "variant": 1}
    rows = []

    def ask(role, skill, query):
        task, _, extra = query
        assert skill == "rationale" and not extra
        if role == "curriculum":
            assert task.kind == "medchem_plan"
            return digest(role), {"answer": dumps(plan)}
        assert role == "specialist" and task.est_difficulty == 0
        return digest(role), solved(teacher.build(spec, CASES[0], "M0"))

    spec = teacher.prepare(original, CASES[0], ask)
    assert spec["planner"] == digest("curriculum") and "plan" not in original
    work = dict(spec, student=digest("student"), failed="{}")
    teacher.assist("rescue", work, CASES[0], CFG, ask, rows.append, POLICY)
    answer, proposal = rows
    assert answer["origin"] == "self" and proposal["origin"] == "proposal"
    assert answer["recipe"]["planner"] == digest("curriculum")
    assert restore(answer).task.proposer_ckpt == digest("specialist")
    assert restore(answer).task.est_difficulty == 0
    assert restore(proposal).task.kind == "medchem_plan"
    assert (
        json.loads(restore(proposal).answer) == plan
        and "turn" not in proposal["recipe"]
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"answer": '{"target":-1,"difficulty":1,"variant":0}'},
        {"answer": '{"target":0,"difficulty":1,"variant":0}', "truncated": True},
        {"answer": '{"target":0,"difficulty":1,"variant":0,"score":1}'},
    ],
)
def test_bad_plan_falls_back_to_domain_task(invalid):
    original = job(planned=True)
    assert teacher.prepare(original, CASES[0], lambda *_: ("M0", invalid)) == original


def test_review_does_not_receive_student_discovery():
    spec = job(seed=100)
    rows = []

    def ask(role, skill, query):
        assert role == "student" and not query[2]
        return digest(role), solved(teacher.build(spec, CASES[0], "M0"))

    stats = teacher.student(spec, CASES[0], CFG, ask, rows.append, fail)
    assert stats["first_correct"] and "review" not in rows[0]["recipe"]
    assert restore(rows[0]).reasoning


def test_model_cannot_approve_a_wrong_answer():
    spec = job()
    task = teacher.build(spec, CASES[0], "M0")
    reply = {"answer": "{}", "tokens": 8}
    first = stream._SCORER.score(task.verifier_spec, reply["answer"])
    with pytest.raises(ValueError):
        teacher.publish_answer(
            spec,
            CASES[0],
            "M0",
            reply,
            first,
            1,
            8,
            "low",
            fail,
            review={"key": "M0", "supported": True},
        )


@pytest.mark.parametrize("family", ["prediction", "ranking"])
@pytest.mark.parametrize("passed", [True, False])
def test_hidden_value_no_retry_and_never_learn_guessed_trace(family, passed):
    rows = []
    spec = job(family, seed=100)
    calls = []

    def ask(role, skill, query):
        calls.append(role)
        assert role == "student"
        return digest("student"), solved(
            teacher.build(spec, CASES[0], "M0")
        ) if passed else {
            "answer": "{}",
            "tokens": 5,
        }

    stats = teacher.student(spec, CASES[0], CFG, ask, rows.append, fail)
    assert calls == ["student"] and stats["first_correct"] == int(passed)
    if passed:
        (row,) = rows
        assert "turn" not in row["recipe"]
        ex = restore(row)
        assert ex.answer == dumps(ex.task.verifier_spec["expected"])
        assert ex.sampled_ids is ex.reasoning is None
    else:
        assert not rows and stats["unresolved"] == 1
    with pytest.raises(ValueError):
        teacher.assist(
            "rescue",
            dict(spec, student="M0", failed="{}"),
            CASES[0],
            CFG,
            fail,
            fail,
            POLICY,
        )


def test_review_cannot_affect_verified_result_order():
    rows = []
    for case, rating in zip(CASES[:2], [False, True], strict=True):
        spec = dict(
            job(), source=case["group"], student=digest("student"), role="student"
        )
        task = teacher.build(spec, case, spec["student"])
        reply = solved(task)
        first = stream._SCORER.score(task.verifier_spec, reply["answer"])
        teacher.publish_answer(
            spec,
            case,
            spec["student"],
            reply,
            first,
            1,
            reply["tokens"],
            "low",
            rows.append,
            review={"key": "M0", "supported": rating},
        )
    _, _, used = stream.TrainStream(CFG, CASES).reserve_batch(
        6,
        1,
        {"gen": 6, "block": 1},
        rows,
        Strategy(schedule="uniform", select="balanced"),
    )
    assert used == [rows[0]["id"], rows[1]["id"]]


def test_specialist_miss_and_general_success_keep_general_as_source():
    calls = []
    rows = []
    work = dict(job(), student=digest("student"), failed="{}")

    def ask(role, skill, query):
        calls.append(role)
        assert not query[2]
        return digest(role), solved(
            teacher.build(work, CASES[0], "M0")
        ) if role == "general" else {
            "answer": '{"unknown":1}',
            "tokens": 6,
        }

    result = teacher.assist("rescue", work, CASES[0], CFG, ask, rows.append, POLICY)
    assert result["recovered"] and calls == ["specialist", "general"]
    (row,) = rows
    assert row["recipe"]["role"] == "general"
    assert restore(row).task.proposer_ckpt == digest("general")
    assert restore(row).reasoning


def test_review_queue_full_does_not_drop_a_discovery():
    rows = []
    stats = teacher.student(
        job(seed=100),
        CASES[0],
        CFG,
        lambda role, skill, q: (
            "M0",
            solved(teacher.build(job(seed=100), CASES[0], "M0")),
        ),
        rows.append,
        lambda *_: False,
    )
    assert stats["first_correct"] == 1
    (row,) = rows
    assert "review" not in row["recipe"] and restore(row).reasoning


def test_unavailable_critic_cannot_drop_verified_turn():
    task = job(seed=100)
    x = teacher.build(task, CASES[0], "M0")
    work = dict(task, student="M0", role="student", reply=solved(x))
    published = []

    def unavailable(*args):
        raise TimeoutError

    with pytest.raises(ValueError, match="retired"):
        teacher.assist(
            "review", work, CASES[0], CFG, unavailable, published.append, POLICY
        )
    assert not published


def test_teaching_winner_can_supply_unassisted_training_turns():
    work = dict(job(seed=100), student=digest(1), failed="{}")
    rows = []

    def ask(role, skill, query):
        assert role == "teaching" and not query[2]
        return digest("winner"), solved(teacher.build(work, CASES[0], "M0"))

    result = teacher.assist("rescue", work, CASES[0], CFG, ask, rows.append, POLICY)
    assert result["recovered"] == 1 and restore(rows[0]).reasoning
    assert rows[0]["teacher_key"] == digest("winner")
