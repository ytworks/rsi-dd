"""A whole generation of the real stages with the owner's benchmarks configured (docs/BENCHMARKS.md):
the steer role and the diagnostic set shape ANALYZE's hint, PROPOSE shows that hint (and the opt-in
style references) to the proposer, the gate role takes part in PROMOTE by `use`, and no benchmark
item becomes training data. Scripted fake model and trainer; nothing talks to a real model."""
import json
from pathlib import Path

import pytest

from rsi.eval.benchmarks import plugins
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.state_machine import GenerationRunner, GenStatus, read_envelope
from rsi.pipeline import analyze as an
from rsi.pipeline import build_stages
from rsi.pipeline import evaluate as ev
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime
from rsi.pipeline.testing import (
    N_FIRST,
    FakeTrainer,
    ModelPool,
    benchmarks_override,
    proposal_text,
    scripted,
    task_kind,
    write_benchmark,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Role
from rsi.train.data import load_examples

REPO = Path(__file__).resolve().parents[2]
TARGET_HINT = "On held-out tasks of the kind the solver is meant to get better at"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    yield
    plugins.reset()


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path / "data"
        self.answers: dict[str, str] = {}
        entries = []
        for name, use, style in (("mine", "main", True), ("vet", "veto", False)):
            spec, a = write_benchmark(tmp_path, name, n=150, allow_style_references=style)
            entries.append({"name": name, "spec": spec, "use": use})
            self.answers |= a
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [
            "inference.standard.max_tokens=1000", "gate.items_per_domain=6", "gate.seeds_per_item=2",
            "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
            "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 1}", "strategy.select.min_experiences=4",
            benchmarks_override(*entries), "benchmark_eval.steer.items=30", "benchmark_eval.style_references=2",
            "diagnostic.enabled=true", "diagnostic.items_per_template=1"])
        self.config, strategy = load_config(conf, str(self.root))
        self.reg, self.art = Registry(self.root), ArtifactStore(self.root)
        sv = Services(self.config, self.reg, self.art, StrategyStore(self.root), Lineage(self.reg))
        self.pool = ModelPool(self.answer)
        self.served = {self.config.base_model}
        self.rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(self.served),
                                        load_adapter=lambda url, name, path: self.served.add(name),
                                        unload_adapter=lambda url, name: self.served.discard(name),
                                        train_fn=FakeTrainer())
        self.runner = GenerationRunner(config=self.config, strategy=strategy, stages=build_stages(self.rt),
                                       registry=self.reg, artifacts=self.art, version="itest")
        self.base = self.runner.bootstrap_base()
        for t in an.diagnostic_tasks(self.rt, 0):
            self.answers[t.task_id] = f"so\n{t.verifier_spec['answer']}"
        real = ev.gate_tasks

        def recording(seed, n):
            tasks = real(seed, n)
            self.answers.update({t.task_id: f"so the result is\n{t.verifier_spec['answer']}" for t in tasks})
            return tasks

        monkeypatch.setattr(ev, "gate_tasks", recording)

    def answer(self, call):
        """Benchmark, diagnostic and gate items: an adapter is always right; the base model misses half of
        `mine` and every second gate task. The rest is the scripted curriculum of test_pipeline_flow."""
        tid = call["task_id"]
        if tid in self.answers:
            adapter = call["model"].startswith("rsi-")
            if not adapter and ((tid.startswith("mine/") and int(tid.split("q")[1]) % 2 == 0)
                                or (tid.startswith("gate-") and int(tid[-1], 16) % 2 == 0)):
                return "no idea"
            return self.answers[tid]

        def correct(c):
            kind = task_kind(c["prompt"])
            if c["role"] == Role.student:
                return kind == "deduction" or (kind == "induction" and c["seed"] % 2 == 0)
            return c["seed"] % 3 == 0

        return scripted([proposal_text(i) for i in range(N_FIRST)], correct=correct)(call)

    def out(self, res, label):
        return read_envelope(self.art, res.outputs[label])["output"]


def test_a_generation_steered_and_gated_by_the_owners_benchmarks(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    res = w.runner.run(0)
    assert res.status == GenStatus.promoted, res.detail

    profile = w.rt.get_json(w.out(res, "ANALYZE")["profile_ref"])
    assert profile["target"]["sample"]["items"] == {"mine": 30, "vet": 30}
    assert TARGET_HINT in profile["hint"] and "diagnostic problems" in profile["hint"]
    roles = {n: {it.item_id: it.role for it in plugins.load_items(n)} for n in ("mine", "vet")}
    asked = [c for c in w.pool.calls if "/" in c["task_id"]]
    by_model = {(c["model"].startswith("rsi-"), roles[c["task_id"].split("/")[0]][c["task_id"]]) for c in asked}
    assert by_model == {(False, "steer"), (False, "gate"), (True, "gate")}  # sealed never; steer: the parent only

    proposals = [c for c in w.pool.calls if c["task_id"].startswith("propose-")]
    assert proposals and all(TARGET_HINT in c["prompt"] and "Style example 2:" in c["prompt"] for c in proposals)
    assert not any("[vet]" in c["prompt"] for c in proposals)  # vet did not opt in
    task_set = w.rt.get_json(w.out(res, "PROPOSE[round=0]")["task_set_ref"])
    assert task_set["style_references"] == {"mine": 2}

    report = w.rt.get_json(w.out(res, "EVAL")["report_ref"])
    decision = w.rt.get_json(w.out(res, "PROMOTE")["decision_ref"])
    checks = {c["name"]: c for c in decision["checks"]}
    assert report["benchmarks"]["use"] == {"main": ["mine"], "veto": ["vet"], "report": []}
    assert checks["domain.target:mine"]["passed"] and checks["public_veto"]["note"] != "not provided"

    # nothing of the benchmarks became training material
    assert not any("/" in a.task_id or a.task_id.startswith("diag-") for a in w.reg.iter_records(Attempt, 0))
    examples = load_examples(w.art.get_path(w.out(res, "SELECT[round=0]")["selected_set_ref"]))
    text = json.dumps([e if isinstance(e, dict) else getattr(e, "__dict__", str(e)) for e in examples], default=str)
    assert "[mine]" not in text and "[vet]" not in text and "quarry" not in text
    assert (ev.gate_ledger_dir(w.root) / "gen_0000.json").is_file()
