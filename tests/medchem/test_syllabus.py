"""Curriculum tests on a known-response model. No hidden benchmark data."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from graphlib import TopologicalSorter
from importlib import import_module

import pytest

from rsi.medchem import syllabus as sy
from rsi.medchem.common import SKILLS, config, dumps

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
curriculum = import_module("rsi.medchem.curriculum")
Strategy = curriculum.Strategy


def weak(score=0.5):
    return {
        **dict.fromkeys(SKILLS, score),
        "families": dict.fromkeys(sy.FAMILIES, score),
        "support": dict.fromkeys(sy.FAMILIES, 4),
    }


def row(built="G1", parent="M0", credit=0.8, trained=True):
    return {
        "parent": parent,
        "built": built,
        "weak": weak(credit),
        "collection": {
            "trained_topics": {"ionization": 1} if trained else {},
            "by_topic": {
                "ionization": {
                    "n": 2,
                    "first_primary": credit,
                    "recovered": 1,
                    "tokens": 42,
                }
            },
        },
        # Neither trial scores nor gate responses are authorised inputs.
        "meta": {"trials": {"decoy": "ignore"}},
        "gate": {"stats": "ignore"},
    }


def test_prerequisites_are_complete_and_acyclic():
    assert len(sy.FAMILY) == 20
    assert set(sy.FAMILY) == set(sy.PREREQUISITES) == set(sy.REMINDERS)
    assert set(TopologicalSorter(sy.PREREQUISITES).static_order()) == set(sy.FAMILY)
    assert sy.PREREQUISITES["log_distribution"] == ("ionization", "log_fold")


def test_ancestry_follows_checkpoint_edges_after_rollback():
    earlier = row()
    bad = row("G2", "G1", 0.0)
    restored = row("G3", "G1", 0.75, trained=False)
    lineage = sy.ancestry([earlier, bad, restored], "G3")
    assert lineage == [earlier, restored]
    assert sy.ancestry([bad], "M0") == []
    with pytest.raises(ValueError):
        sy.ancestry([bad], "G2")
    with pytest.raises(ValueError):
        sy.ancestry([row("G1", "G1")], "G1")
    metrics = sy.signals(weak(), lineage)
    assert metrics["ionization"]["seen"] == 4
    assert metrics["ionization"]["last_trained"] == 2
    assert metrics["ionization"]["review"] >= 0.5


def test_sparse_signal_shrinks_and_distinguishes_improvement_from_decline():
    low = sy.signals(weak(0), [row(credit=1)])
    high = sy.signals(weak(1), [row(credit=0)])
    assert low["ionization"]["estimate"] == pytest.approx(3 / 8)
    assert high["ionization"]["estimate"] == pytest.approx(5 / 8)
    assert low["ionization"]["change"] == -0.5 and high["ionization"]["change"] == 0.5
    assert low["ionization"]["priority"] > high["ionization"]["priority"]
    assert low["log_fold"]["support"] > high["log_fold"]["support"]
    zero = weak(0)
    zero["support"]["analogue"] = 0
    assert sy.signals(zero, [])["identity"]["estimate"] == 0.5


@pytest.mark.parametrize("n", [8, 16, 19, 31, 32, 128, 2048])
def test_schedule_bounds_and_uniform_comparison(n):
    st = Strategy()
    estimates = sy.signals(weak(), [])
    slots = sy.schedule(n, 3, st, estimates, 17, panels=False)
    assert slots == sy.schedule(n, 3, st, estimates, 17, panels=False)
    assert len(slots) == n
    assert sum(s.purpose == "anchor" for s in slots) == (n + 1) // 2
    assert sum(s.purpose == "planner" for s in slots) == n // 4
    uniform = sy.schedule(
        n, 3, replace(st, schedule="uniform"), estimates, 17, panels=False
    )
    assert sum(s.purpose == "planner" for s in slots) == sum(
        s.purpose == "planner" for s in uniform
    )
    for i in range(n // 16):
        assert Counter(
            s.family for s in uniform[16 * i : 16 * i + 16]
        ) == dict.fromkeys(sy.FAMILIES, 2)
        assert slots[16 * i : 16 * i + 8] == uniform[16 * i : 16 * i + 8]
    if n >= 64:
        assert all(
            {s.form for s in slots if s.family == f and s.purpose == "anchor"}
            == set(range(4))
            for f in sy.FAMILIES
        )


def test_declining_format_gets_a_targeted_review():
    current = weak()
    current["families"]["evidence"] = 0
    m = sy.signals(current, [row(credit=0.5)])
    plan = sy.schedule(16, 2, Strategy(), m, 17, panels=False)
    assert (plan[12].purpose, plan[12].family) == ("review", "evidence")
    assert sy.schedule(
        16, 2, Strategy(schedule="uniform"), m, 17, panels=False
    ) == sy.schedule(
        16, 2, Strategy(schedule="uniform"), sy.signals(weak(), []), 17, panels=False
    )


def test_panel_assignment_never_uses_values_and_does_not_drop_sources():
    records = [{"group": i} for i in range(48)]
    slots = sy.schedule(32, 2, Strategy(), sy.signals(weak(), []), 42, panels=True)
    for i in [1, 3]:
        records[i]["panel"] = {"values": object()}
    out = sy.assign(records[:32], slots)
    assert all(
        c.get("panel")
        for c, s in zip(out, slots, strict=True)
        if s.topic == "paired_endpoints" and s.purpose == "anchor"
    )
    assert sorted(c["group"] for c in out) == list(range(32))


def test_only_panel_prioritises_paired_review_but_rotates_to_other_skills():
    records = [
        {"group": "1", "panel": {"values": object()}},
        {"group": "2"},
        {"group": "3"},
    ]
    slots = [
        sy.Slot("tradeoff", 0, "anchor", "measured_vs_size"),
        sy.Slot("tradeoff", 2, "review", "paired_endpoints"),
        sy.Slot("structure", 0, "anchor", "transcription"),
    ]
    roles = [
        next(
            s.topic
            for c, s in zip(sy.assign(records, slots, g), slots, strict=True)
            if c.get("panel")
        )
        for g in range(1, 7)
    ]
    assert roles.count("paired_endpoints") == 5
    assert roles.count("transcription") == 1


class Simulated:
    def __init__(self):
        self.correct = None
        self.prompts = []
        self.reject_revision = False

    def ask(self, key, queries, check):
        results = []
        for task, _, extra in queries:
            self.prompts.append((task.task_id, extra))
            if task.kind == "medchem_plan":
                a = dumps({"target": 0, "difficulty": 1, "variant": 0})
            elif (
                self.correct is None
                or task.task_id in self.correct
                or (extra and not self.reject_revision)
            ):
                a = dumps(task.verifier_spec["expected"])
            else:
                a = "invalid"
            results.append({"answer": a, "tokens": 10})
        return results


def create(n=128):
    series = [
        {
            "group": str(i),
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * k + "c1ccccc1", "value": k} for k in range(1, 6)
            ],
        }
        for i in range(n)
    ]
    return curriculum.MedChemCurriculum(config(), series, Simulated())


def test_rotating_full_source_pool_and_stable_selection():
    curr = create()
    assignments = defaultdict(set)
    requested = 0
    for g in range(1, 7):
        tasks = curr.propose(
            "M0", g, Strategy(), weak(), 128, lambda: None, offset=(g - 1) * 128
        )
        for task in tasks:
            assignments[task.group_id].add(task.verifier_spec["family"])
        pool, col = curr.collect("M0", tasks, Strategy(), lambda: None)
        batch = curr.select(pool, Strategy(), 102)
        again = curr.select(pool, Strategy(), 102)
        assert [x.key() for x in batch] == [x.key() for x in again]
        requested += col["planning"]["calls"]
        assert len(batch) == 102
        assert sum(curr.selection["selected_topics"].values()) == 102
        assert col["coverage_tasks"] == 64
    assert len(assignments) == 128 and min(map(len, assignments.values())) > 1
    assert requested == 192


@pytest.mark.parametrize("focus", SKILLS)
def test_auxiliaries_cannot_displace_retention_or_focus(focus):
    curr = create()
    st = Strategy(focus=focus)
    tasks = curr.propose("M0", 1, st, weak(), 16, lambda: None, trial=True)
    curr.fleet.correct = {x.task_id for x in tasks[8:12]}
    pool, stats = curr.collect("M0", tasks, st, lambda: None)
    batch = curr.select(pool, st, 12)
    assert len(batch) == 12 and stats["corrected"] == 12
    assert sum(x.task.task_id in curr.fleet.correct for x in batch) == 2
    assert curr.selection["retained"] == 2
    assert (
        sum(
            x.task.kind == "medchem" and x.task.verifier_spec["skills"][0] == focus
            for x in batch
        )
        > 2
    )
    assert {x.task.task_id for x in batch} >= curr.coverage


@pytest.mark.parametrize("gen,reminder_index", [(1, 2), (3, 3), (6, None)])
def test_only_training_revisions_get_fading_hints(gen, reminder_index):
    curr = create()
    tasks = curr.propose("M0", gen, Strategy(), weak(), 16, lambda: None)
    curr.fleet.prompts.clear()
    curr.fleet.correct = set()
    curr.fleet.reject_revision = True
    pool, col = curr.collect("M0", tasks, Strategy(), lambda: None)
    assert col["verified"] == 0 and col["reference_labels"] == 16
    assert all(
        v["first_primary"] == 0 and not v["recovered"] for v in col["by_topic"].values()
    )
    assert col["reminders"] == (16 if gen < 5 else 0)
    assert all("Method reminder" not in x.task.prompt for x, _ in pool)
    for task in tasks:
        prompts = [p for k, p in curr.fleet.prompts if k == task.task_id]
        assert len(prompts) == 4
        assert [i for i, p in enumerate(prompts) if "Method reminder" in p] == (
            [] if reminder_index is None else [reminder_index]
        )
        if reminder_index is not None:
            assert prompts[reminder_index].endswith(
                sy.REMINDERS[task.verifier_spec["topic"]]
            )


def test_budget_includes_planning_and_distillation_generations():
    assert (
        curriculum.generation_tokens(
            {"tokens": 110, "planning": {"tokens": 20}, "distillation": {"tokens": 35}}
        )
        == 165
    )


def test_meta_prior_is_identical_after_state_serialization():
    curr = create()
    trial = {
        "strategy": asdict(Strategy()),
        "score": {"credit": 0.25},
        "collection": {"tokens": 10, "planning": {"tokens": 5}},
    }
    meta = {
        "trials": {"revision": trial, "incumbent": trial | {"score": {"credit": 0.75}}}
    }
    for previous in (meta, json.loads(dumps(meta))):
        curr.strategies("M0", 2, Strategy(), weak(), lambda: None, previous=previous)
    assert len(curr.fleet.prompts) == 2
    assert curr.fleet.prompts[0] == curr.fleet.prompts[1]


def test_training_label_permutations_preserve_rows_and_leave_assessment_alone():
    curr = create()
    case = curr.records[0]
    measurements = {c["smiles"]: c["value"] for c in case["compounds"]}
    shuffled = 0
    for seed in range(30):
        early, late = (
            curr.family.make(case, "prediction", seed, gen=g) for g in (1, 6)
        )
        spec = late.verifier_spec
        assert spec["draw"] == early.verifier_spec["draw"]
        labels = late.prompt.split(".")[0].removeprefix("Images in order: ").split(", ")
        shuffled += labels != sorted(labels)
        for k, s in zip(labels, spec["draw"], strict=True):
            assert spec["values"][k] == measurements[s]
        assert spec["expected"] == early.verifier_spec["expected"]
        for role in ("meta_dev", "gate", "sealed"):
            assert (
                curr.family.make(case, "prediction", seed, gen=6, role=role).task_id
                == curr.family.make(case, "prediction", seed, gen=1, role=role).task_id
            )
    assert 0 < shuffled < 30


def test_transfer_revisits_applications_missing_from_the_sft_batch():
    metrics = sy.signals(weak(), [])
    for topic in metrics:
        if topic != "cross_check":
            metrics[topic]["last_trained"] = 1
    slots = sy.schedule(16, 3, Strategy(), metrics, 7, panels=False)
    assert slots[14].purpose == "transfer" and slots[14].topic == "cross_check"
    forms = defaultdict(set)
    for g in range(1, 5):
        uniform = sy.schedule(
            16, g, Strategy(schedule="uniform"), metrics, 7, panels=True
        )
        for slot in uniform[8:]:
            forms[slot.family].add(slot.form)
    assert len(forms) == 8 and all(len(v) == 4 for v in forms.values())


def test_truncated_predictions_are_not_counted_as_success(monkeypatch):
    curr = create()
    ask = curr.fleet.ask

    def truncate(*args):
        return [r | {"truncated": True} for r in ask(*args)]

    monkeypatch.setattr(curr.fleet, "ask", truncate)
    tasks = curr.propose("M0", 2, Strategy(), weak(), 16, lambda: None)
    pool, col = curr.collect("M0", tasks, Strategy(), lambda: None)
    assert col["proposal_valid"] == col["first_pass"] == col["verified"] == 0
    assert col["reference_labels"] == len(pool)
    assert not curr.recovered and not curr.revisions


@pytest.mark.parametrize("adaptive", [True, False])
def test_only_a_cut_off_first_answer_changes_the_second_draw(monkeypatch, adaptive):
    curr = create()
    curr.cfg["sampling"] = "adaptive" if adaptive else "fixed"
    tasks = curr.propose("M0", 1, Strategy(), weak(), 16, lambda: None)
    fail_once = {tasks[0].task_id, tasks[1].task_id}
    seen = defaultdict(list)

    def reply(key, queries, check):
        out = []
        for task, _, extra in queries:
            key = task.task_id
            fail = not seen[key] and key in fail_once
            seen[key].append(task.kind)
            out.append(
                {
                    "answer": "" if fail else dumps(task.verifier_spec["expected"]),
                    "tokens": 10,
                    "reasoning": "trace",
                    "truncated": fail and key == tasks[0].task_id,
                }
            )
        return out

    monkeypatch.setattr(curr.fleet, "ask", reply)
    pool, stats = curr.collect("M0", tasks, Strategy(), lambda: None)
    assert stats["first_truncated"] == 1
    assert stats["truncation_retries"] == {
        "effort": "minimal",
        "requests": int(adaptive),
        "verified": int(adaptive),
        "tokens": 10 * int(adaptive),
    }
    assert seen[tasks[0].task_id][:2] == [
        "medchem",
        "medchem_retry" if adaptive else "medchem",
    ]
    assert seen[tasks[1].task_id][:2] == ["medchem", "medchem"]
    assert pool[0][0].task.kind == "medchem"
    assert pool[0][0].reasoning == (None if adaptive else "trace")
    assert pool[1][0].reasoning == "trace"
