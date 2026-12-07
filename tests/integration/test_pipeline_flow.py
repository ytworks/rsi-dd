"""The real stages driven by the state machine against a scripted fake model and trainer."""
import json
from pathlib import Path

import pytest

from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import State
from rsi.orchestrator.state_machine import GenerationRunner, GenStatus, read_envelope
from rsi.pipeline import build_stages
from rsi.pipeline import evaluate as ev
from rsi.pipeline.build import manifest_path, next_phase, phase_modules
from rsi.pipeline.report import summarize
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, adapter_name
from rsi.pipeline.testing import (
    N_FIRST,
    FakeTrainer,
    ModelPool,
    proposal_text,
    scripted,
    task_kind,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Experience, Role, Task, Verdict
from rsi.train.data import load_examples

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = [
    "inference.standard.max_tokens=1000", "gate.items_per_domain=6", "gate.seeds_per_item=2",
    "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
    "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 1}", "strategy.select.min_experiences=4",
]


class Crash(BaseException):
    """The process dying in the middle of a stage."""


class World:
    def __init__(self, tmp_path, name="data"):
        self.root = tmp_path / name
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / f"conf-{name}", OVERRIDES)
        self.config, strategy = load_config(conf, str(self.root))
        self.reg, self.art = Registry(self.root), ArtifactStore(self.root)
        sv = Services(self.config, self.reg, self.art, StrategyStore(self.root), Lineage(self.reg))
        self.gate_answers: dict[str, int] = {}
        self.crash_at: int | None = None
        self.pool = ModelPool(self.answer)
        self.trainer = FakeTrainer()
        self.served = {self.config.base_model}  # models the fake replica lists
        self.runtime_lora = True  # False: a replica without VLLM_ALLOW_RUNTIME_LORA_UPDATING
        self.loads: list[tuple[str, str]] = []

        def load(url, name, path):
            if not self.runtime_lora:
                raise RuntimeError("HTTP 404 Not Found")
            self.loads.append((name, path))
            self.served.add(name)

        self.rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(self.served), load_adapter=load,
                                        unload_adapter=lambda url, name: self.served.discard(name),
                                        train_fn=self.trainer)
        self.runner = GenerationRunner(config=self.config, strategy=strategy, stages=build_stages(self.rt),
                                       registry=self.reg, artifacts=self.art, version="itest")
        self.base = self.runner.bootstrap_base()

    def answer(self, call):
        """Pure in the request: deduction is always solved, abduction never by the student, induction
        on even seeds; the teacher solves on seeds divisible by 3. On the gate, an adapter is always
        right and the base model is wrong on about half of the tasks."""
        if self.crash_at is not None and len(self.pool.calls) > self.crash_at:
            raise Crash()
        if call["task_id"] in self.gate_answers:
            a = self.gate_answers[call["task_id"]]
            wrong = not call["model"].startswith("rsi-") and int(call["task_id"][-1], 16) % 2 == 0
            return f"so the result is\n{a + 1 if wrong else a}"

        def correct(c):
            kind = task_kind(c["prompt"])
            if c["role"] == Role.student:
                return kind == "deduction" or (kind == "induction" and c["seed"] % 2 == 0)
            return c["seed"] % 3 == 0

        # generation g proposes its own batch of programs: earlier ones are in the buffer by then
        g = int(call["task_id"].split("-")[1][1:]) if call["task_id"].startswith("propose-") else 0
        return scripted([proposal_text(N_FIRST * g + i) for i in range(N_FIRST)], correct=correct)(call)

    def out(self, res, label):
        return read_envelope(self.art, res.outputs[label])["output"]


@pytest.fixture(autouse=True)
def gate_recorder(monkeypatch):
    """Let the fake servers know the answers of whatever gate EVAL generates."""
    worlds: list[World] = []
    real = ev.gate_tasks

    def recording(seed, n):
        tasks = real(seed, n)
        for w in worlds:
            w.gate_answers.update({t.task_id: t.verifier_spec["answer"] for t in tasks})
        return tasks

    monkeypatch.setattr(ev, "gate_tasks", recording)
    return worlds


def test_propose_to_select_end_to_end(tmp_path):
    w = World(tmp_path)
    assert next_phase(w.rt, 0) == "pre"
    res = w.runner.run(0, until=State.SELECT)
    assert res.status == GenStatus.paused, res.detail
    assert next_phase(w.rt, 0) == "train"
    assert [e.label for e in res.executions] == [
        "ANALYZE", "PROPOSE[round=0]", "STUDENT[round=0]", "TEACH[round=0]", "VERIFY[round=0]", "SELECT[round=0]"]

    prop, stu, tea = (w.out(res, k) for k in ("PROPOSE[round=0]", "STUDENT[round=0]", "TEACH[round=0]"))
    ver, sel = w.out(res, "VERIFY[round=0]"), w.out(res, "SELECT[round=0]")
    assert (prop["n_proposed"], prop["n_valid"]) == (6, 4)
    assert (stu["n_tasks"], stu["n_attempts"]) == (12, 48)
    assert tea["n_attempted"] == 8 and 0 < tea["n_solved"] <= 8

    tasks = {t.task_id: t for t in w.reg.iter_records(Task, 0)}
    atts = list(w.reg.iter_records(Attempt, 0))
    verdicts = w.rt.verdict_index(0)
    assert len(tasks) == 12
    assert sum(a.role == Role.student for a in atts) == 48
    assert all(a.attempt_id in verdicts for a in atts if a.task_id in tasks)  # every answer has a verdict
    assert len(list(w.reg.iter_records(Verdict, 0))) == ver["n_verdicts"]

    # every example is a verified answer to a task the student did not always solve
    p_s = w.rt.get_json(stu["attempt_set_ref"])["p_s"]
    examples = load_examples(w.art.get_path(sel["selected_set_ref"]))
    exps = {x.exp_id: x for x in w.reg.iter_records(Experience, 0)}
    assert len(examples) == sel["n_selected"] >= 4
    for ex in examples:
        x = exps[ex.id]
        task = tasks[x.task_id]
        assert p_s[x.task_id] < 1.0 and task.kind != "deduction"
        assert ex.messages[0]["content"] == task.prompt and w.rt.verify(task, ex.answer).passed
        assert ex.reasoning and ex.reasoning_effort == "medium"

    # budget: tokens and GPU seconds were charged per stage
    spent = w.runner.run(0, until=State.SELECT)  # second run: everything is skipped
    assert not any(e.ran for e in spent.executions) and spent.outputs == res.outputs
    usage = {e["state"]: e for e in map(json.loads, (w.root / "orchestrator/gen_0000/budget.jsonl").read_text().splitlines())}
    assert {"PROPOSE", "STUDENT", "TEACH"} <= set(usage)

    summary = summarize(w.rt, 0)
    rows = {r["label"]: r for r in summary["executions"]}
    assert rows["PROPOSE[round=0]"]["valid_rate"] == round(4 / 6, 4)
    assert rows["STUDENT[round=0]"]["p_s_one"] == 4 and rows["SELECT[round=0]"]["n_selected"] == sel["n_selected"]


def test_crash_inside_a_stage_then_resume_matches_an_uninterrupted_run(tmp_path):
    clean = World(tmp_path, "clean")
    want = clean.runner.run(0, until=State.SELECT)

    w = World(tmp_path, "crashy")
    w.crash_at = 30  # dies in the middle of STUDENT
    with pytest.raises(BaseException) as err:
        w.runner.run(0, until=State.SELECT)
    assert isinstance(err.value, Crash) or any(isinstance(x, Crash) for x in getattr(err.value, "exceptions", ()))
    done = {s for s, _, _ in w.reg.done_states(0)}
    assert "PROPOSE" in done and "STUDENT" not in done
    stored = sum(a.role == Role.student for a in w.reg.iter_records(Attempt, 0))
    assert 0 < stored < 48

    w.crash_at = None
    n = len(w.pool.calls)
    got = w.runner.run(0, until=State.SELECT)
    assert got.status == GenStatus.paused
    student_again = [c for c in w.pool.calls[n:] if c["role"] == Role.student]
    assert len(student_again) == 48 - stored  # finished requests were reused from the registry
    # same records and the same training set as the uninterrupted run (envelope refs differ: they
    # include the usage, and reused requests are not charged twice)
    for label in ("PROPOSE[round=0]", "STUDENT[round=0]", "TEACH[round=0]"):
        assert w.out(got, label) == clean.out(want, label)

    def training_set(world, res):
        sel = world.out(res, "SELECT[round=0]")
        return [(e.messages, e.answer, e.reasoning) for e in load_examples(world.art.get_path(sel["selected_set_ref"]))]

    assert training_set(w, got) == training_set(clean, want) and len(training_set(w, got)) >= 4


def test_two_generations_with_fake_trainer_and_servers(tmp_path, gate_recorder):
    w = World(tmp_path)
    gate_recorder.append(w)

    # generation 0: up to TRAIN; BUILD then loads the adapter into the running replica. A replica
    # that cannot load at run time fails BUILD cleanly, and the run continues once it serves the
    # manifest's modules (here: after "restarting" it with runtime loading enabled).
    res = w.runner.run(0, until=State.TRAIN)
    assert res.status == GenStatus.paused and w.trainer.calls[0]["init_adapter"] is None
    assert phase_modules(w.rt, 0, "pre") == [] and next_phase(w.rt, 0) == "eval"
    w.runtime_lora = False
    res = w.runner.run(0)
    assert res.status == GenStatus.failed and "could not load adapter" in res.detail
    man = json.loads(manifest_path(w.root, 0).read_text())
    mods = phase_modules(w.rt, 0, "eval")  # what the static-serving fallback starts vLLM with
    assert [m["name"] for m in mods] == [man["candidate"]] and mods[0]["path"].startswith("/ckpt/adapters/")
    w.runtime_lora = True
    res = w.runner.run(0)
    assert res.status == GenStatus.promoted, res.detail
    assert w.loads == [(man["candidate"], mods[0]["path"])] and next_phase(w.rt, 0) == "done"
    g0 = res.candidate_ckpt
    assert res.current_ckpt == g0 and w.rt.model_name(g0) == man["candidate"]
    assert [e.label for e in res.executions if e.ran] == ["BUILD", "EVAL", "PROMOTE", "META"]
    report = w.rt.get_json(w.out(res, "EVAL")["report_ref"])
    assert report["models"]["cand"]["accuracy"] == 1.0 and report["models"]["parent"]["accuracy"] < 0.8
    ck = w.rt.lineage.checkpoint(g0)
    assert ck.adapter_hash == w.out(res, "TRAIN[lr_scale=1]")["adapter_hash"] and ck.train_budget_gpu_s > 0
    assert w.out(res, "META")["next_strategy_id"] == ck.strategy_id

    # generation 1: the student and the proposer are now the gen-0 adapter; training continues from it
    assert [m["name"] for m in phase_modules(w.rt, 1, "pre")] == [man["candidate"]]
    n = len(w.pool.calls)
    res1 = w.runner.run(1, until=State.TRAIN)
    assert res1.status == GenStatus.paused, res1.detail
    assert {c["model"] for c in w.pool.calls[n:]} == {man["candidate"]}
    assert w.trainer.calls[1]["init_adapter"] == w.rt.adapter_dir(ck.adapter_hash) / "peft"
    profile = w.rt.get_json(w.out(res1, "ANALYZE")["profile_ref"])
    assert profile["source_gen"] == 0 and profile["default"] is False
    prop1 = w.rt.get_json(w.out(res1, "PROPOSE[round=0]")["task_set_ref"])
    assert "solver's pass rate" in next(c["prompt"] for c in w.pool.calls[n:] if c["task_id"].startswith("propose-"))
    assert prop1["buffer_size"] >= 9  # starters + generation 0's programs carried over

    mods1 = phase_modules(w.rt, 1, "eval")
    assert [m["role"] for m in mods1] == ["candidate", "parent"] and mods1[1]["name"] == man["candidate"]
    res1 = w.runner.run(1)
    assert w.served == {w.config.base_model, man["candidate"], mods1[0]["name"]}  # parent + candidate
    # the gen-1 adapter is as good as its parent on the gate, not better: rejected - a verdict; the lineage
    # trains on from it (review of 2026-12-07), and the last confirmed improvement stays generation 0's
    assert res1.status == GenStatus.rejected, res1.detail
    assert res1.current_ckpt == res1.candidate_ckpt and w.rt.lineage.confirmed(w.config.track) == g0
    assert adapter_name(w.rt.lineage.checkpoint(res1.candidate_ckpt).adapter_hash) == mods1[0]["name"]
