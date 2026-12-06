"""The owner's benchmarks with the evaluation isolated (rsi/pipeline/evaluate.py box_run) and in the
sealed evaluation (rsi/eval/sealed.py): gate role inside the box, gate uniqueness across a lineage's
gates in the protected store, and one usage ledger for the sealed role. Fake model, invented
benchmark; nothing here talks to a real model."""
import json
import re
from pathlib import Path

import pytest

from rsi.eval import isolation as iso
from rsi.eval import sealed
from rsi.eval.adapter_check import admit
from rsi.eval.benchmarks import plugins, target
from rsi.orchestrator.config import load_config
from rsi.orchestrator.stages import State
from rsi.orchestrator.state_machine import GenStatus, read_envelope
from rsi.pipeline import evaluate as ev
from rsi.pipeline.runconfig import derive
from rsi.pipeline.testing import (
    BoxHarness,
    FakeModel,
    FakeReplica,
    benchmarks_override,
    write_benchmark,
)
from rsi.store.schemas import InferenceConfig, Task

REPO = Path(__file__).resolve().parents[2]
LINEAGE = "data"  # the harness's data root is <tmp>/data


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    yield
    plugins.reset()


def roles_of(name: str) -> dict[str, str]:
    return {it.item_id: it.role for it in plugins.load_items(name)}


def base_is_weak(call):
    """The base model misses every second gate task and every second benchmark item; the box's adapters
    solve everything."""
    if call["model"].startswith(iso.BOX_ADAPTER_PREFIX):
        return False
    tid = call["task_id"]
    return int(tid.split("q")[1]) % 2 == 0 if "/" in tid else int(tid[-1], 16) % 2 == 0


def isolated(tmp_path, entries, answers, **kw) -> BoxHarness:
    h = BoxHarness(tmp_path, overrides=(benchmarks_override(*entries),), **kw)
    h.answers.update(answers)
    return h


def three(tmp_path):
    entries, answers = [], {}
    for name, use in (("mine", "main"), ("vet", "veto"), ("rep", "report")):
        spec, a = write_benchmark(tmp_path, name, n=100)
        entries.append({"name": name, "spec": spec, "use": use})
        answers |= a
    return entries, answers


# ------------------------------------------------------------------- the gate role in the box

def test_the_box_evaluates_the_gate_role_by_use_and_only_aggregates_leave_it(tmp_path):
    entries, answers = three(tmp_path)
    h = isolated(tmp_path, entries, answers, wrong=base_is_weak)
    built = h.runner.run(0, until=State.BUILD)
    req = json.loads(ev.write_request(h.rt, 0).read_text())
    assert [e["name"] for e in req["config"]["benchmarks"]] == ["mine", "vet", "rep"]
    rep = h.box(req)
    bench = rep["benchmarks"]
    roles = {n: roles_of(n) for n in ("mine", "vet", "rep")}
    asked = {c["task_id"] for c in h.pool.calls if "/" in c["task_id"]}
    assert asked == {i for n in roles for i, r in roles[n].items() if r == "gate"}
    assert bench["use"] == {"main": ["mine"], "veto": ["vet"], "report": ["rep"]} and bench["veto"]["upper"] > 0
    checks = {c["name"]: c for c in rep["decision"]["checks"]}
    assert checks["domain.target:mine"]["passed"] and checks["public_veto"]["bound"] == bench["public_bench"]["upper"]
    assert rep["decision"]["promote"] is True
    gdir = next((h.store.root / "gates" / LINEAGE).glob("gen_0000-*"))
    assert sorted(p.name for p in (gdir / "benchmarks").iterdir()) == [
        "attempts-cand.jsonl", "attempts-parent.jsonl", "cand.jsonl", "manifest.json", "parent.jsonl"]
    manifest = json.loads((gdir / "benchmarks" / "manifest.json").read_text())  # the digest each set was scored under
    assert manifest == {"digest": bench["digest"], "labels": {"cand": bench["digest"], "parent": bench["digest"]}}
    assert (h.store.root / "pins" / "benchmark_code" / f"{LINEAGE}.json").is_file()
    out = json.dumps(rep)
    plain = re.sub(r"[0-9a-f]{12,}", "", out)  # digests and commitments may hold any digits
    assert not any(i in out for i in asked) and "quarry" not in out and "900" not in plain.replace("0.900", "")
    # the dev side takes the box's veto bound and decision
    res = ev.apply(h.rt, h.strategy, 0, version="test")
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0)}
    assert h.rt.get_json(envs["EVAL"]["output"]["public_bench_ref"]) == bench["public_bench"]
    assert res.status == GenStatus.paused and h.sv.lineage.current(h.config.track) == built.candidate_ckpt
    # nothing of the benchmarks was written outside the store by the box
    for top in (h.root, h.store.outbox):
        for p in top.rglob("*"):
            if p.is_file():
                data = p.read_text(errors="ignore")
                assert "quarry" not in data and not any(f'"{i}"' in data for i in list(asked)[:20]), p


def test_a_changed_benchmark_needs_the_operator_like_changed_evaluator_code(tmp_path):
    entries, answers = three(tmp_path)
    h = isolated(tmp_path, entries, answers, wrong=base_is_weak)
    h.runner.run(0, until=State.BUILD)
    req = ev.build_request(h.rt, 0)
    h.box(req)
    data = (tmp_path / "src_rep" / "items.jsonl")
    data.write_text(data.read_text() + json.dumps({"id": "extra", "prompt": "an added item", "answer": 1}) + "\n")
    with pytest.raises(iso.PinMismatch, match="benchmark_code"):
        h.box(req)
    assert h.box(req, accept_code=True)["gen"] == 0


def test_a_user_benchmark_without_data_stops_the_box_with_the_reason(tmp_path):
    entries, answers = three(tmp_path)
    h = isolated(tmp_path, entries, answers)
    h.runner.run(0, until=State.BUILD)
    req = ev.build_request(h.rt, 0)
    (tmp_path / "src_vet" / "items.jsonl").unlink()
    with pytest.raises(iso.IsolationError, match="vet"):
        h.box(req)


# ------------------------------------------------------------- gate uniqueness in the box

def test_the_box_leaves_out_the_problems_of_the_lineages_earlier_gates(tmp_path):
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    cand = h.served_adapter(1.0)
    sha = admit(cand, tmp_path / "peek", h.spec, h.config.base_model).sha256
    seed1 = iso.derive_gate_seed(h.store.secret(), adapter_sha256=sha, lineage="run.trackA", gen=1).seed
    upcoming = ev.gate_tasks(seed1, 4)
    earlier = h.store.dir("gates", "run.trackA", "gen_0000-0123456789abcdef")  # an earlier gate that shares 5
    h.store.write_bytes(earlier / "items.jsonl", "".join(t.model_dump_json() + "\n" for t in upcoming[:5]).encode())
    req = {"v": 1, "lineage": "run.trackA", "gen": 1,
           "candidate": {"ckpt": "cand-1", "adapter_hash": "n/a", "path": str(cand), "served_hash": sha},
           "parent": {"ckpt": "parent-base", "adapter_hash": None, "path": None, "served_hash": None},
           "ancestor": None, "config": iso.result_config(h.config), "budget": {"tokens": None, "gpu_s": None},
           "replica_urls": ["http://fake/v1"]}
    rep = h.box(req)
    gdir = next((h.store.root / "gates" / "run.trackA").glob("gen_0001-*"))
    drawn = [Task.model_validate_json(x) for x in (gdir / "items.jsonl").read_text().splitlines()]
    assert rep["gate_overlap"] == {"excluded": 5, "replaced": 5, "kept": 0} and rep["n_tasks"] == len(upcoming)
    assert not {t.task_id for t in drawn} & {t.task_id for t in upcoming[:5]}
    assert [t.task_id for t in drawn[5:]] == [t.task_id for t in upcoming[5:]]
    n = len(h.pool.calls)
    assert h.box(req)["gate_overlap"] == rep["gate_overlap"] and len(h.pool.calls) == n  # resumed: same gate


# ---------------------------------------------------------------- sealed: one ledger

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=100)
SEALED_LINEAGE = "run.trackA"


class SealedBox:
    """Fake servers and a model that knows the sealed procedural answers and the benchmark's answers."""

    def __init__(self, store, tmp_path, answers):
        self.store, self.answers = store, dict(answers)
        self.replica = FakeReplica("base")
        self.serving = iso.BoxServing(("http://x/v1",), tmp_path / "serve", "/ckpt/evalbox",
                                      list_models=self.replica.list_models, load_adapter=self.replica.load,
                                      unload_adapter=self.replica.unload)
        self.model = FakeModel(self.answer, model="base")
        for t in sealed.sealed_tasks(sealed.sealed_seed(store, SEALED_LINEAGE), 4):
            self.answers[t.task_id] = f"so\n{t.verifier_spec['answer']}"

    def answer(self, call):
        return self.answers[call["task_id"]]

    def run(self, milestone, **kw):
        kw.setdefault("public", False)
        return sealed.run_sealed(self.store, lineage=SEALED_LINEAGE, milestone=milestone, ckpt="base",
                                 base_model="base", adapter=None, inference=CFG, seeds=[0], items_per_domain=4,
                                 serving=self.serving, client_factory=lambda name: self.model, limit=3, **kw)


def test_the_sealed_role_joins_the_sealed_set_under_one_ledger(tmp_path):
    root = tmp_path / "bench"
    root.mkdir()
    spec, answers = write_benchmark(tmp_path, "mine", n=100)
    plugins.register_spec(spec)
    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    box = SealedBox(store, tmp_path, answers)
    rep = box.run("G0", benchmarks=["mine"], bench_root=str(root))
    roles = roles_of("mine")
    asked = {c["task_id"] for c in box.model.calls if c["task_id"].startswith("mine/")}
    assert asked == {i for i, r in roles.items() if r == "sealed"} and rep["benchmarks"]["items"] == {"mine": len(asked)}
    assert rep["benchmarks"]["results"]["mine"]["accuracy"] == 1.0 and rep["report_only"] is True
    assert rep["benchmarks"]["ledger"] == {"written": [str(root)], "not_writable": {}}
    # the plug-in side's ledger sees the box's use ...
    assert target.sealed_milestones("mine", root) == [f"evalbox:{SEALED_LINEAGE}:G0"]
    # ... and the box counts every look the plug-in side took
    target.sealed_items("mine", root, milestone="peek-1")
    target.sealed_items("mine", root, milestone="peek-2")
    g3 = box.run("G3", benchmarks=["mine"], bench_root=str(root))
    assert (g3["use"], g3["uses_consumed"], g3["uses_left"], g3["benchmarks"]["outside_uses"]) == (2, 4, 0, 2)
    n = len(box.model.calls)
    with pytest.raises(sealed.SealedExhausted, match="2 outside the box"):
        box.run("G6", benchmarks=["mine"], bench_root=str(root))
    assert len(box.model.calls) == n  # refused before anything was sent
    with pytest.raises(target.SealedExhausted):  # and the plug-in side cannot take a fifth look either
        target.sealed_items("mine", root, milestone="peek-3")
    assert box.run("G3", benchmarks=["mine"], bench_root=str(root))["use"] == 2  # continuing a use is not a new one


def test_the_public_part_of_the_sealed_set_leaves_user_benchmarks_to_their_own_part(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=60)
    plugins.register_spec(spec)
    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    rep = SealedBox(store, tmp_path, answers).run("G0", public=True, bench_root=str(tmp_path / "empty"),
                                                  sandbox_ok=True)
    assert "mine" not in rep["public"]["items"] and "mine" not in rep["public"]["skipped"]
    assert "benchmarks" not in rep  # not asked for: the sealed role of `mine` is not part of this use
    assert sealed.mirror_use(["mine"], [str(tmp_path / "missing")], lineage="L", milestone="M", n=1)[
        "not_writable"]


def test_the_sealed_command_line_takes_the_benchmarks_from_the_pinned_configuration(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    root.mkdir()
    spec, _ = write_benchmark(tmp_path, "mine", n=40)
    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf",
                  ["gate.items_per_domain=4", "eval.adapter.rank=2", benchmarks_override({"name": "mine", "spec": spec})])
    assert load_config(conf)[0].benchmarks[0].name == "mine"
    monkeypatch.setenv("RSI_EVAL_SERVE_DIR", str(tmp_path / "serve"))
    args = ["--home", str(store.home), "--lineage", SEALED_LINEAGE, "--config", str(conf), "--urls",
            "http://127.0.0.1:9/v1", "--no-public", "--limit", "2", "--milestone", "G0", "--base"]
    assert sealed.main(args) == 1  # no server; the use is consumed and entered in both ledgers all the same
    assert sealed.uses(store, SEALED_LINEAGE)[1] == 1 and plugins.is_user("mine")
    assert target.sealed_milestones("mine", root) == [f"evalbox:{SEALED_LINEAGE}:G0"]
    pinned = json.loads((store.root / "pins" / "config" / f"{SEALED_LINEAGE}.json").read_text())
    assert pinned["benchmarks"] == [{"name": "mine", "spec": str(spec)}]
