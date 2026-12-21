"""CPU verification of prompt isolation, teacher attribution, and ledger replay."""

import json
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job
from test_online_teacher import CASES, solved
from test_online_teacher import job as visible_job
from test_verified_experience import reply

from rsi.medchem import (
    blind,
    champion,
    live,
    stream,
    syllabus,
    teacher,
    teaching_effect,
)
from rsi.medchem.common import SKILLS, digest, dumps
from rsi.medchem.partial_evidence import (
    extract_verified_steps,
    project_steps,
    verify_steps,
)
from rsi.medchem.session import _target
from rsi.medchem.teacher_effect import estimate_recovery_gain, observations_since
from rsi.medchem.turns import forecast_evidence


def policy():
    return replace(
        live.Recipe().main_policy(),
        learning_v3=True,
        partial_evidence=True,
        component_recovery=True,
    )


def make_pair():
    spec = dict(
        job("prediction"),
        learning_v3=True,
        retain_student_turns=True,
        retain_teacher_turns=True,
        component_recovery=True,
        partial_evidence=True,
    )
    rows, pending = [], []

    def ask(role, skill, query):
        assert set(query[0].verifier_spec) == {"draw", "style"}
        trace = "B = 2; A = 999; guess 12345" if role == "student" else "B = 999"
        return digest(role), reply('{"value":999,"unit":"log10"}', trace)

    def enqueue(kind, item):
        pending.append(item)
        return True

    teacher.student(spec, CASE, CFG, ask, rows.append, enqueue)
    stats = teacher.assist("blind", pending[0], CASE, CFG, ask, rows.append, policy())
    assert stats["blind_visible_steps"] == 1
    assert stats["blind_reference"] and stats["blind_neither"]
    return json.loads(dumps(rows))


def test_projected_partial_answer_never_learns_the_failed_prediction():
    original, projected = make_pair()
    assert original["origin"] == projected["origin"] == "reference"
    assert original["semantic_id"] != projected["semantic_id"]
    assert "guess" not in dumps(projected)
    ex = stream._restore(CASE, projected, strategy=policy())
    assert ex.answer == '{"observations":{"reading.B":2}}'
    assert not ex.reasoning and not ex.sampled_ids
    assert "12345" not in ex.task.prompt and "999" not in ex.task.prompt
    assert '"value"' not in ex.task.prompt
    assert verify_steps(ex.task, ex.answer)
    assert _target(ex) == ex
    assert not verify_steps(ex.task, '{"observations":{"reading.B":999}}')
    assert not verify_steps(ex.task, '{"observations":{"reading.A":3}}')
    tampered = json.loads(dumps(projected))
    tampered["recipe"]["step_keys"] = ["reading.A"]
    tampered["id"] = digest({k: tampered[k] for k in stream._FIELDS})
    with pytest.raises((KeyError, ValueError)):
        stream._restore(CASE, tampered, strategy=policy())
    source = [CASE, *CASES[1:]]
    recipe = replace(policy(), balanced_mix=True)
    _, cur, used = stream.TrainStream(CFG, source).reserve_batch(
        9, 1, {"offset": 1}, [projected], recipe
    )
    assert used == [projected["id"]]
    old = json.loads(dumps(projected))
    del old["recipe"]["step_verifier"]
    old["id"] = digest({k: old[k] for k in stream._FIELDS})
    _, _, legacy_used = stream.TrainStream(CFG, source).reserve_batch(
        9, 1, {"offset": 1}, [old, original], recipe
    )
    assert legacy_used == [original["id"]]
    report = cur["last"]
    assert report["visible_steps"] == 1
    assert report["blind_references"] == 0
    assert any(r["category"] == "visible_steps" for r in report["admissions"])
    _, _, used = stream.TrainStream(CFG, source).reserve_batch(
        9, 1, {"offset": 1}, [projected], replace(recipe, partial_evidence=False)
    )
    assert not used


def test_only_verified_visible_claims_can_be_projected():
    full = teacher.build(job("prediction"), CASE, "M0")
    spec = full.verifier_spec
    visible = [k for k in spec["values"] if k not in spec["labels"]]
    a, b = sorted(visible, key=spec["values"].get)[:2]
    x, y = spec["values"][a], spec["values"][b]
    text = f"{a} = {x}; {b} = {y}; {a} < {b}; {b} - {a} = {y - x}; A = 999"
    steps = sorted(s.key for s in extract_verified_steps(full, text))
    assert "reading.A" not in steps
    assert f"difference.{b}.{a}" in steps
    assert any(k.startswith("higher.") for k in steps)
    assert not extract_verified_steps(full, "B = 2; B = 4")
    assert not extract_verified_steps(full, "B = 2 x 10")
    changed = full.model_copy(
        update={
            "verifier_spec": dict(
                spec,
                values=dict(spec["values"], A=4000),
                expected={"value": 4000, "unit": "log10"},
            )
        }
    )
    projected = project_steps(full, steps)
    altered = project_steps(changed, steps)
    assert (
        altered.prompt == projected.prompt
        and altered.verifier_spec["expected"] == projected.verifier_spec["expected"]
    )
    assert verify_steps(altered, dumps(projected.verifier_spec["expected"]))


def test_contradictory_hidden_candidates_reject_turn_even_if_final_would_pass():
    task = teacher.build(job("ranking", form=2, level=2), CASE, "M0")
    assert forecast_evidence(task, "B = 2; A = 3; A = 5") == -1
    assert forecast_evidence(task, "B = 2; F = 6; D = 4") == -1
    assert forecast_evidence(task, "B = 2; D = 6; F = 4") == 1
    task = teacher.build(job("ranking", form=3, level=2), CASE, "M0")
    assert forecast_evidence(task, "B = 2; A = 1; A = 2") == -1
    task = teacher.build(job("prediction", form=3, level=2), CASE, "M0")
    assert forecast_evidence(task, "B = 2; A = 1; A = 2") == -1


def test_verified_unit_and_size_condition_never_use_hidden_measurements():
    from rsi.medchem.tasks import feature_counts
    from rsi.medchem.turns import forecast_drawings

    task = teacher.build(job("ranking", form=3, level=2), CASE, "M0")
    candidate = task.verifier_spec["labels"][0]
    atoms = feature_counts(forecast_drawings(task)[candidate])["heavy_atoms"]
    text = f"unit = log10; {candidate} has {atoms} heavy atoms"
    keys = sorted(s.key for s in extract_verified_steps(task, text))
    assert keys == [f"heavy_atoms.{candidate}", "unit", f"within_limit.{candidate}"]
    item = project_steps(task, keys)
    assert verify_steps(item, dumps(item.verifier_spec["expected"]))
    assert "selected" not in item.prompt


def test_panel_plan_preserves_independent_drawings_through_replay():
    spec = dict(visible_job("structure", planned=True), learning_v3=True)
    queries = []

    def ask(role, skill, query):
        q = query[0]
        if role == "curriculum":
            queries.append(q)
            assert set(q.verifier_spec) == {"draw", "style"} and len(q.image_refs) == 6
            return "M0", {"answer": dumps({"target": 4, "difficulty": 1, "variant": 0})}
        return "M0", solved(q)

    spec = teacher.prepare(spec, CASES[0], ask)
    q = teacher.build(spec, CASES[0], "M0")
    assert q.image_refs == (queries[0].image_refs[4],)
    rows = []
    teacher.student(spec, CASES[0], CFG, ask, rows.append, lambda *_: False)
    assert stream._restore(CASES[0], rows[0]).task.image_refs == q.image_refs
    invalid = dict(CASES[0], split="gate")
    with pytest.raises(ValueError):
        teacher.planning_panel(q, invalid)


def event(op, when, seed=1, **stats):
    return {
        "source": "s",
        "seed": seed,
        "op": op,
        "time": when,
        "actual": "estimation",
        "stats": {"tokens": 10, "calls": 1, **stats},
        "calls": [
            {"role": "student" if op == "question" else "specialist", "key": "M0"}
        ],
    }


def test_late_pair_recovery_and_exact_cost_survive_overwritten_last_json(tmp_path):
    first = event("question", 1, blind_requested=1, credit=0.1)
    second = event("blind", 3, blind_recovered=1, blind_primary_gain=0.75)
    (tmp_path / "1").mkdir()
    path = tmp_path / "1" / "attempts-000000003.jsonl"
    path.write_text(dumps(first) + "\n")
    assert observations_since(tmp_path, [], 3) == []
    (tmp_path / "2").mkdir()
    (tmp_path / "2" / path.name).write_text(
        dumps(second) + "\n" + dumps(second) + "\n" + "partial"
    )
    (obs,) = observations_since(tmp_path, [], 4)
    row = obs["by_topic"]["estimation"]
    assert row["first_primary"] == 0.1 and row["paired_gain"] == 0.75
    assert row["tokens"] == 20 and row["calls"] == 2
    assert (
        row["recovered"] == 1
        and row["teacher_recovered"] == 1
        and row["blind_recovered"] == 1
    )
    assert {r["role"] for r in row["routing"]} == {"student", "specialist"}
    assert not observations_since(tmp_path, [obs], 4)
    history = [
        {
            "weak": dict.fromkeys(SKILLS, 0.5),
            "collection": {"by_topic": obs["by_topic"], "trained_topics": {}},
        }
    ]
    est = syllabus.signals(history[0]["weak"], history, strategy=policy())["estimation"]
    assert est["paired_gain"] == 0.25 and est["teacher_recovery"] == pytest.approx(
        1 / 3
    )
    q = event("question", 2, teacher_requested=1, credit=0.2, recovered=1)
    res = estimate_recovery_gain(q, [event("rescue", 3, recovered=1)])
    assert res["recovered"] == 1 and res["teacher_recovered"] == 0


def test_teaching_draws_only_change_material_owned_by_the_teaching_route():
    recipe = policy()
    req = {"generation": 3, "role": "teaching", "key": digest(9)}
    drafts = teaching_effect.matched_drafts(
        CASES[:16], req, 417, 0, recipe, dict.fromkeys(SKILLS, 0.5)
    )
    visible = [row for row in drafts if not stream._hidden(row[0].task)]
    hidden = [row for row in drafts if stream._hidden(row[0].task)]
    assert visible and len(hidden) >= 2
    assert all(row[-1] is None for row in hidden)
    # Even stale drafts with a planning view attached cannot supply a
    # hidden teaching turn or a partial exercise for this route.
    drafts = [
        (*row[:-1], blind.view(row[0].task)) if row[-1] is None else row
        for row in drafts
    ]

    class Fleet:
        def ask(self, key, queries, check, *, fresh):
            out = []
            for (q, _, _), (base, *_) in zip(queries, visible, strict=True):
                assert q == base.task
                out.append(reply("{}", "guess"))
            return out

    costs = Counter()
    examples, _ = teaching_effect.materialize(
        drafts,
        "M0",
        "teaching",
        Fleet(),
        SimpleNamespace(check=lambda: None),
        SimpleNamespace(
            tokenizer=SimpleNamespace(encode=lambda text, **kw: text.encode())
        ),
        10**6,
        costs,
        recipe=recipe,
    )
    assert costs["requests"] == len(visible) and not costs["applied"]
    assert examples == [row[0] for row in drafts]


def test_single_evidence_gain_does_not_displace_both_teacher_objectives():
    key = digest(2)

    def rows(old):
        return {
            str(i): [
                0.5 if old else 1,
                0.5 if old else float(i % 8 == 5),
                0,
                0,
                0,
                5,
                0,
                {"topic": syllabus.FORMS[syllabus.FAMILIES[i % 8]][0]},
                {SKILLS[i % 4]: 0.5 if old else float(i % 8 == 5)},
            ]
            for i in range(128)
        }

    s = champion._new("dev")
    s.update(
        learning_v3=True,
        candidate=key,
        candidate_step=1,
        scores={"M0": rows(True), key: rows(False)},
    )
    _, decision = champion._contest(s)
    assert (
        s["general"] == "M0"
        and decision["comparisons"]["general"]["status"] == "retained_objectives"
    )


def test_teacher_trial_budget_accounts_for_numeric_auxiliary_targets():
    task = teacher.build(job("prediction"), CASE, "M0")
    ex = stream._verified(task, dumps(task.verifier_spec["expected"]))
    metrics = {"tokens": 51, "examples": 1, "numeric_distance_examples": 1}
    teaching_effect._check_tokens(metrics, [ex], 50, 51)
    teaching_effect._check_tokens({"tokens": 50, "examples": 1}, [ex], 50, 51)
    with pytest.raises(ValueError):
        teaching_effect._check_tokens(metrics, [ex], 50, 50)
    with pytest.raises(ValueError):
        teaching_effect._check_tokens(
            dict(metrics, numeric_distance_examples=2), [ex], 49, 51
        )


def test_online_planner_receives_seeded_best_without_full_trainer_cursor(monkeypatch):
    captured = []
    original = syllabus.signals

    def observe(*args, **kwargs):
        captured.append(kwargs["best"])
        return original(*args, **kwargs)

    monkeypatch.setattr(syllabus, "signals", observe)
    state = {
        "completed": 7,
        "cursor": None,
        "history": [],
        "steer_best": {"structure": 0.88},
    }
    first = next(
        teacher.assignments(CASES, CFG, state, policy(), dict.fromkeys(SKILLS, 0.5), 0)
    )
    assert first["learning_v3"] and first["partial_evidence"]
    assert captured == [{"structure": 0.88}]


def test_sampling_under_material_shortage_yields_student_capacity_temporarily(
    tmp_path, monkeypatch
):
    import time

    from rsi.medchem import online

    monkeypatch.setattr(live, "STATE", tmp_path)
    monkeypatch.setattr(live, "QUEUE", tmp_path)
    monkeypatch.setattr(live, "META", tmp_path)
    (tmp_path / "current.json").write_text(dumps({"recipe": {"learning_v3": True}}))
    worker = SimpleNamespace(
        replica=4,
        work=SimpleNamespace(size=lambda name: 1),
        last_selection=time.monotonic(),
    )
    assert not online.Worker.selecting(worker)
    worker.last_selection -= 31
    assert online.Worker.selecting(worker)


def test_late_plan_and_history_are_cost_only_even_after_replay(tmp_path):
    path = tmp_path / "0/attempts-000000001.jsonl"
    path.parent.mkdir()
    question = event("question", 1, credit=0.5)
    plan = event("plan", 2)
    historical = event("historical", 3)
    historical["calls"] = [{"role": "historical", "key": "old"}]
    path.write_text(dumps(question) + "\n")
    (first,) = observations_since(tmp_path, [], 1)
    with path.open("a") as f:
        for e in (plan, historical, question, plan, historical):
            print(dumps(e), file=f)
    (late,) = observations_since(tmp_path, [first], 10)
    item = late["by_topic"]["estimation"]
    assert item["first_primary"] is None and item["n"] == 0 and not item["sources"]
    assert item["tokens"] == item["late_tokens"] == 20 and item["calls"] == 2
    assert {"role": "historical", "key": "old", "requests": 1} in item["routing"]
    assert not observations_since(tmp_path, [first, late], 11)
    history = [
        {"weak": {}, "collection": {"by_topic": r["by_topic"], "trained_topics": {}}}
        for r in (first, late)
    ]
    assert (
        syllabus.signals(dict.fromkeys(SKILLS, 0.5), history, strategy=policy())[
            "estimation"
        ]["seen"]
        == 1
    )


def test_attempt_receipts_advance_only_at_commit_and_survive_restart(tmp_path):
    from rsi.continuous.ledger import Ledger

    path = tmp_path / "1/attempts-000000001.jsonl"
    path.parent.mkdir()
    q = event("question", 10, blind_requested=1, credit=0.1)
    path.write_text(dumps(q) + "\n")
    db = tmp_path / "ledger.db"
    ledger = Ledger(db, "id", {})

    def read(gen):
        changes = {}
        windows = observations_since(tmp_path, [], gen, ledger=ledger, updates=changes)
        return windows, changes

    def reserve(delta):
        state = ledger.state()
        step = state["step"] + 1
        b = {
            "step": step,
            "generation": state["completed"] + 1,
            "key": str(step),
            "parent": state["latest"],
            "cursor": {},
            "recipe": {},
            "used": [],
            "observation_delta": delta,
        }
        ledger.reserve(b)
        return b

    windows, delta = read(1)
    assert not windows and delta
    reserve(delta)
    ledger.abandon("retry")
    assert read(1) == (windows, delta)
    b = reserve(delta)
    ledger.commit(b, {"step": 1, "loss": 1}, 1)
    ledger.db.close()
    ledger = Ledger(db, "id", {})
    # Simulate an archived question log. The missing assistant log arrives
    # many generations later, even with an earlier worker timestamp.
    path.unlink()
    other = tmp_path / "2" / path.name
    other.parent.mkdir()
    other.write_text(dumps(event("blind", 2, blind_recovered=1)) + "\n")
    windows, delta = read(14)
    item = windows[0]["by_topic"]["estimation"]
    assert (item["n"], item["teacher_recovered"], item["tokens"]) == (1, 1, 20)
    b = reserve(delta)
    ledger.commit(b, {"step": 2, "loss": 1}, 1)
    path.write_text(dumps(q) + "\n" + dumps(event("plan", 99)) + "\n")
    windows, delta = read(15)
    assert windows[0]["by_topic"]["estimation"]["n"] == 0
    b = reserve(delta)
    ledger.commit(b, {"step": 3, "loss": 1}, 1)
    assert read(20) == ([], {})
    ledger.db.close()


def test_v1_import_checks_old_membership_and_waits_for_busy_logs(tmp_path):
    import fcntl

    from rsi.continuous.ledger import Ledger

    worker = tmp_path / "1"
    worker.mkdir()
    legacy = worker / "attempts-000000005.jsonl"
    legacy.write_text(dumps(event("question", 40, credit=0.8)) + "\n")
    old = worker / "attempts-000000001.jsonl"
    old.write_text(
        dumps(event("question", 1, credit=0.2, blind_requested=1))
        + "\n"
        + dumps(event("blind", 30, blind_recovered=1))
        + "\n"
    )
    expected = digest([digest([5, "s", 1])])
    history = [
        {
            "block": {
                "version": "paired-training-observations-v1",
                "from": 40,
                "through": 40,
                "draws_hash": expected,
            }
        }
    ]
    delta = {}
    ledger = Ledger(tmp_path / "old.db", "id", {})
    with legacy.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert not observations_since(
            tmp_path, history, 6, ledger=ledger, updates=delta
        )
        assert not delta
        print(dumps(event("plan", 45)), file=handle)
    (obs,) = observations_since(tmp_path, history, 6, ledger=ledger, updates=delta)
    item = obs["by_topic"]["estimation"]
    assert (item["n"], item["first_primary"], item["teacher_recovered"]) == (1, 0.2, 1)
    assert (item["tokens"], item["late_tokens"], item["calls"]) == (30, 10, 3)
    assert delta["indexed"]["matched"] == [digest(history[0]["block"])]
    ledger.db.close()


def test_v1_unmatched_window_replaced_without_losing_exposure_counts(tmp_path):
    from rsi.medchem.teacher_effect import migrated_history

    path = tmp_path / "0/attempts-000000001.jsonl"
    path.parent.mkdir()
    path.write_text(dumps(event("question", 5, credit=0.5)) + "\n")
    history = [
        {
            "block": {
                "version": "paired-training-observations-v1",
                "from": 5,
                "through": 5,
                "draws_hash": digest("missing"),
            },
            "collection": {
                "by_topic": {"estimation": {"n": 1}},
                "trained_topics": {"estimation": 7},
            },
        }
    ]
    delta = {}
    (obs,) = observations_since(tmp_path, history, 6, updates=delta)
    clean = migrated_history(history, delta)
    assert clean[0]["collection"] == {
        "by_topic": {},
        "trained_topics": {"estimation": 7},
    }
    assert obs["by_topic"]["estimation"]["n"] == 1


def test_legacy_double_count_already_in_history_keeps_only_first_score(tmp_path):
    from rsi.medchem.teacher_effect import migrated_history

    path = tmp_path / "0/attempts-000000001.jsonl"
    path.parent.mkdir()
    path.write_text(
        dumps(event("question", 5, credit=0.5)) + "\n" + dumps(event("plan", 7)) + "\n"
    )
    history = [
        {
            "block": {
                "version": "paired-training-observations-v1",
                "from": t,
                "through": t,
                "draws_hash": digest([digest([1, "s", 1])]),
            },
            "collection": {"by_topic": {"estimation": {"n": 1}}, "trained_topics": {}},
        }
        for t in (5, 7)
    ]
    delta = {}
    (obs,) = observations_since(tmp_path, history, 6, updates=delta)
    clean = migrated_history(history, delta)
    assert clean[0] == history[0] and not clean[1]["collection"]["by_topic"]
    item = obs["by_topic"]["estimation"]
    assert (item["n"], item["tokens"], item["calls"]) == (0, 10, 1)
