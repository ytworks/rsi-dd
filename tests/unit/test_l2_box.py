"""Level 2 of a formal experiment in the eval box (review 4810811457): in an isolated run nothing of a
measure is drawn or scored on the training side; once every sub-run is trained and every hash fixed, the
box scores the same private items for every model, computes the calibrated scale and the paired bounds
itself, and returns aggregates, counts and the commitments only - stating missing seeds and a scale that
is unavailable. Also: each strategy's improvement over the branch point's own model and the GPU time each
arm actually consumed (instruction 1/2, step 5)."""
import hashlib
import json
from pathlib import Path

import pytest

from rsi.eval import l2
from rsi.eval.adapter_check import AdapterSpec, synthesize
from rsi.eval.compare import standard_inference
from rsi.eval.isolation import (
    BoxServing,
    IsolationError,
    ProtectedStore,
    read_outbox,
    result_config,
)
from rsi.orchestrator.budget import BudgetLedger, Usage
from rsi.pipeline.runconfig import derive
from rsi.store.schemas import Attempt, Role, Task

REPO = Path(__file__).resolve().parents[2]
SPEC = AdapterSpec(rank=2, layers=2, modules=(("wk_dv", 4, 2), ("wq_du", 4, 6)))
COND = {"split": "gate", "n_per_template": 2, "inference_seeds": 2}
P = {"evolved": 0.8, "gen0": 0.5, "random": 0.45, "start": 0.3}  # how often each model solves an item


def u(task_id: str, seed: int) -> float:
    return int(hashlib.sha256(f"{task_id}:{seed}".encode()).hexdigest()[:8], 16) / 2 ** 32


class Box:
    """A protected store, the box's serving of admitted copies, and models whose accuracy is known: a
    model solves (task, seed) iff u(task, seed) < its p, so the better model solves a superset."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.store = ProtectedStore(tmp / "evalbox", create=True)
        self.cfg = standard_inference()[1]
        self.served = {self.cfg.base_model}
        self.serving = BoxServing(("http://eval/v1",), tmp / "ckpt" / "evalbox", "/ckpt/evalbox",
                                  list_models=lambda url: sorted(self.served),
                                  load_adapter=lambda url, n, p: self.served.add(n),
                                  unload_adapter=lambda url, n: self.served.discard(n))
        self.p: dict[str, float] = {self.cfg.base_model: P["start"]}
        self.requests: list[tuple[str, str, int]] = []
        self.n = 0

    def adapter(self, run: str, p: float) -> tuple[str, str]:
        self.n += 1
        d = self.tmp / "ckpt" / "pipeline" / run / "adapters" / f"{self.n:016x}" / "vllm"
        synthesize(d, SPEC, fill=0.01 * self.n)
        sha = hashlib.sha256((d / "adapter_model.safetensors").read_bytes()).hexdigest()
        self.p[f"rsieval-{sha[:16]}"] = p
        return str(d), sha

    def answers(self) -> dict[str, object]:
        """The items exist only in the store; the fake models read them there to know the answers."""
        out = {}
        for f in self.store.root.rglob("items.jsonl"):
            for line in f.read_text().splitlines():
                t = Task.model_validate_json(line)
                out[t.task_id] = t.verifier_spec["answer"]
        return out

    def factory(self, model: str):
        box = self

        class Solver:
            async def complete_full(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                                    messages=None, tools=None):
                from rsi.serve.client import Completion

                box.requests.append((model, task_id, seed))
                ok = u(task_id, seed) < box.p[model]
                text = f"work\n{box.answers()[task_id] if ok else 'no idea'}"
                return Completion(Attempt(attempt_id=f"{model}:{task_id}:{seed}", task_id=task_id, ckpt=ckpt,
                                          role=role, config=config, level=level, text=text, n_api_calls=1,
                                          out_tokens=10, wall_s=0.1, gpu_s=0.05, seed=seed), finish_reason="stop")

            async def aclose(self):
                pass

        return Solver()

    def run(self, request, **kw):
        return l2.box_measure(self.store, request, serving=self.serving, client_factory=self.factory, spec=SPEC,
                              n_boot=200, **kw)


def l2c_request(box: Box, *, seeds=2, drop=(), start_base=True, plan_seeds=2) -> dict:
    models = []
    for s in range(seeds):
        for arm in ("evolved", "gen0", "random"):
            if (arm, s) in drop:
                continue
            run = f"L.l2c-g1-s{s}-{arm}"
            path, sha = box.adapter(run, P[arm])
            models.append({"g": 1, "seed": s, "arm": arm, "run": run, "ckpt": f"g0000-{arm}{s}", "served_hash": sha,
                           "path": path, "gpu_s": 1000.0 + 100 * s + (50 if arm == "evolved" else 0),
                           "trained_here": True})
    if start_base:
        models.append({"g": 1, "seed": None, "arm": "start", "run": "L.l2c-g1-s0-gen0", "ckpt": "base", "served_hash": None,
                       "path": None, "gpu_s": None, "trained_here": False})
    else:
        path, sha = box.adapter("L", P["start"])
        models.append({"g": 1, "seed": None, "arm": "start", "run": "L.l2c-g1-s0-gen0", "ckpt": "m1", "served_hash": sha,
                       "path": path, "gpu_s": None, "trained_here": False})
    return {"v": 1, "kind": "l2", "lineage": "L", "measure": "l2c", "run_root": str(box.tmp / "data" / "pipeline" / "L"),
            "config": result_config(box.cfg), "plan": {"measure": "l2c", "gens": [1], "seeds": plan_seeds, "controls": []},
            "conditions": dict(COND), "models": models, "strategy_costs": {"1": 360.0},
            "replica_urls": ["http://eval/v1"]}


def test_the_box_scores_every_model_on_private_items_and_only_aggregates_leave(tmp_path):
    box = Box(tmp_path)
    req = l2c_request(box)
    rep = box.run(req)
    out = read_outbox(box.store.home, l2.outbox_name("L", "l2c"))
    assert out == json.loads(json.dumps(rep)) and out["per_item"] == "kept in the eval box"
    # the items: drawn with a seed under the box secret over every served hash - not the dev side's known seed
    items = {t for _, t, _ in box.requests}
    from rsi.eval.holdout_gen import generate
    known = {t.task_id for t in generate("gate", 20261205 + 1, 2)}
    assert items and items != known and len(items & known) < len(items) / 2  # a template may repeat a problem
    assert set(out["commitments"]) == {"1"} and out["n_tasks"]["1"] == 80 and out["draws"] == 1
    # every model answered exactly the same (item, seed) cells, the base model (start) once
    cells = {}
    for model, t, s in box.requests:
        cells.setdefault(model, set()).add((t, s))
    assert len(cells) == 7 and len({frozenset(c) for c in cells.values()}) == 1
    # nothing per item leaves the box
    dumped = json.dumps(out)
    assert not any(t in dumped for t in items)
    kept = list(box.store.root.glob("l2/L/l2c/*/g1/results/*.jsonl"))
    assert len(kept) == 7
    # the measures, judged in the box: complete, evolved above both baselines
    c = out["l2c"]
    assert out["complete"] and out["missing"] == [] and c["complete"] and c["status"] == "supported"
    assert c["vs_gen0"]["1"]["lower"] > 0 and c["pooled_vs_random"]["lower"] > 0
    # each strategy's improvement over M_g (the same starting model, the same budget) and the GPU time it took
    imp, gpu = c["improvement_over_start"]["1"], c["gpu"]["1"]
    assert imp["evolved"]["estimate"] > imp["gen0"]["estimate"] > 0
    assert gpu["evolved"]["gpu_s_per_seed"] == {"0": 1050.0, "1": 1150.0} and gpu["evolved"]["strategy_gpu_s"] == 360.0
    assert gpu["evolved"]["mean_total_gpu_s"] == 1100.0 + 360.0 and gpu["gen0"]["mean_total_gpu_s"] == 1050.0
    assert imp["evolved"]["per_gpu_h"] == pytest.approx(imp["evolved"]["estimate"] / ((1100 + 360) / 3600), rel=1e-4)
    if imp["evolved"].get("efficiency"):  # rsi.orchestrator.ledger.efficiency: percentage points per GPU-hour
        assert imp["evolved"]["efficiency"]["gain_pp_per_gpu_h"] == pytest.approx(100 * imp["evolved"]["per_gpu_h"],
                                                                                   rel=1e-3)
    # the calibrated scale, fitted in the box on the base model's results
    assert out["scale"]["status"] == "ok" and "base model" in out["scale"]["origin"]
    assert out["ability"]["l2c"]["vs_gen0"]["1"]["scale"] == "ability"
    assert {m["evaluated_as"] for m in out["models"] if m["arm"] == "start"} == {box.cfg.base_model}
    # a rerun reuses the drawn items and the finished chunks: nothing is asked again
    n = len(box.requests)
    assert box.run(req)["commitments"] == out["commitments"] and len(box.requests) == n


def test_entry_limit_stops_the_l2_box_and_bills_partial_work(tmp_path, monkeypatch):
    from rsi.eval.isolation import BoxBudgetExceeded
    from rsi.orchestrator.ledger import window_spent

    box = Box(tmp_path)
    req = l2c_request(box, seeds=1)
    monkeypatch.setenv("RSI_ENTRY_GPU_S", "0.01")
    with pytest.raises(BoxBudgetExceeded):
        box.run(req, concurrency=1)
    assert len(box.requests) == 1
    assert window_spent(tmp_path, [(0, float("inf"))]).gpu_s == pytest.approx(0.05)


def test_the_box_judges_branch_lines_at_their_planned_depth(tmp_path):
    """L2c with --depth 2: the models after one generation of every line (<arm>_d1) are evaluated on the
    same items; the judgement is made at depth 2 and depth 1 is reported apart as the immediate effect."""
    box = Box(tmp_path)
    req = l2c_request(box)
    req["plan"] = {**req["plan"], "depth": 2}
    for s in range(2):
        for arm, p in (("evolved", 0.5), ("gen0", 0.5), ("random", 0.45)):  # no immediate effect
            run = f"L.l2c-g1-s{s}-{arm}"
            path, sha = box.adapter(run, p)
            req["models"].append({"g": 1, "seed": s, "arm": l2.depth_arm(arm, 1), "run": run, "ckpt": f"d1-{arm}{s}",
                                  "served_hash": sha, "path": path, "gpu_s": 500.0, "trained_here": True})
    rep = box.run(req)
    c = rep["l2c"]
    assert rep["plan"]["depth"] == 2 and c["depth"] == 2 and c["status"] == "supported"
    assert c["immediate"] == c["by_depth"]["1"] and c["immediate"]["complete"]
    assert c["immediate"]["status"] == "not_supported" and c["immediate"]["n_positive_vs_gen0"] == 0
    cells = {}
    for model, t, s in box.requests:
        cells.setdefault(model, set()).add((t, s))
    assert len(cells) == 13 and len({frozenset(c) for c in cells.values()}) == 1  # one item set for every depth
    with pytest.raises(IsolationError, match="depth"):  # the box keeps the depth it recorded
        box.run({**req, "plan": {**req["plan"], "depth": 3}})
    with pytest.raises(IsolationError, match="no arm"):  # a depth the plan does not have
        box.run({**req, "models": [{**req["models"][-1], "arm": l2.depth_arm("evolved", 2)}]})


def test_missing_seeds_and_an_unavailable_scale_are_stated(tmp_path):
    box = Box(tmp_path)
    rep = box.run(l2c_request(box, drop={("random", 1)}, start_base=False))
    assert not rep["complete"] and rep["missing"] == ["g1: 1 of 2 seeds"]
    assert rep["l2c"]["status"] == "incomplete" and rep["l2c"]["missing"] == ["g1: 1 of 2 seeds"]
    # no gate table of the lineage in the box and no base model among the models: said so, not left out silently
    assert rep["scale"]["status"] == "unavailable" and "no difficulty table" in rep["scale"]["reason"]
    assert rep["ability"] is None
    # the box keeps its own plan: a later request cannot lower what was planned
    rep = box.run(l2c_request(box, seeds=1, plan_seeds=1))
    assert rep["plan"]["seeds"] == 2 and rep["missing"] == ["g1: 1 of 2 seeds"] and rep["draws"] == 2


def test_a_scale_that_cannot_be_applied_is_a_failure_not_a_silent_fallback(tmp_path):
    box = Box(tmp_path)
    table = {"version": "rasch-v1", "base_ckpt": "b", "cells": [{"template": "nowhere", "level": 0, "b": 0.0, "n": 4,
                                                                 "k": 2}]}
    box.store.write_json(box.store.path("ability", "L", "gate-difficulty.json"), table)
    rep = box.run(l2c_request(box))
    assert rep["scale"]["status"] == "failed" and "could not be applied" in rep["scale"]["reason"]
    assert rep["l2c"]["status"] == "supported"  # the accuracy scale still stands


def test_the_box_refuses_what_it_must_not_evaluate(tmp_path):
    box = Box(tmp_path)
    req = l2c_request(box)
    bad = json.loads(json.dumps(req))
    bad["models"][0]["served_hash"] = "0" * 64
    with pytest.raises(IsolationError, match="changed after BUILD"):
        box.run(bad)
    with pytest.raises(IsolationError, match="not a Level 2 request"):
        box.run({**req, "kind": "gate"})
    with pytest.raises(IsolationError, match="no arm"):
        box.run({**req, "models": [{**req["models"][0], "arm": "control"}]})
    other = {**req, "conditions": {**COND, "n_per_template": 3}}  # another item design for the same measure
    with pytest.raises(IsolationError, match="pinned"):
        box.run(other)
    assert not box.requests


# ------------------------------------------------------------------ the dev side: request, fetch, report

def isolated_run(tmp_path: Path, name="L") -> Path:
    root = tmp_path / "data" / "pipeline" / name
    derive(REPO / "configs" / "base.yaml", root / "config",
           ["eval.isolation.enabled=true", 'eval.isolation.replica_urls=["http://eval/v1"]'])
    return root


def test_the_dev_side_hands_over_entered_models_and_takes_back_the_aggregates(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RSI_EVAL_REPLICA_URLS", raising=False)
    box = Box(tmp_path)
    root = isolated_run(tmp_path)
    l2.record_plan(root / "l2", "l2c", [1], 2)
    for m in l2c_request(box)["models"]:  # what rsi.pipeline.meta.evaluate_ckpts enters under isolation
        d = root / "l2" / "l2c" / "g1" / ("" if m["seed"] is None else f"s{m['seed']}")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{m['arm']}.model.json").write_text(json.dumps({**m, "conditions": COND, "label": m["arm"]}))
    # what META of generation 0 spent on its trials is the price of the evolved strategy of branch point 1
    BudgetLedger(root / "orchestrator" / "gen_0000" / "budget.jsonl").append("META", "h", Usage(360.0, 0))
    assert l2.main(["request", "--run-root", str(root), "--measure", "l2c"]) == l2.EXIT_BOXED
    path = l2.request_path(root, "l2c")
    assert capsys.readouterr().out.strip() == f"request {path}"
    req = json.loads(path.read_text())
    assert req["replica_urls"] == ["http://eval/v1"] and req["strategy_costs"] == {"1": 360.0}
    assert len(req["models"]) == 7 and "seed" not in req["conditions"]
    rep = box.run(req)
    assert l2.main(["fetch", "--request", str(path), "--home", str(box.store.home)]) == 0
    assert json.loads(l2.box_report_path(root / "l2", "l2c").read_text()) == json.loads(json.dumps(rep))
    # `report` takes the box's measures into summary.json, which `rsi status` prints
    assert l2.main(["report", "--run-root", str(root), "--n-boot", "50"]) == 0
    summary = json.loads((root / "l2" / "summary.json").read_text())
    assert summary["l2c"]["status"] == "supported" and summary["box"]["l2c"]["scale"]["status"] == "ok"
    assert summary["box"]["l2c"]["commitments"] == rep["commitments"] and summary["ability"]["l2c"]
    from rsi.cli import _l2_lines
    assert "  L2c branch-point judgement: supported" in _l2_lines(summary)
    # a run that evaluates on the training side has nothing for the box
    plain = tmp_path / "data" / "pipeline" / "P"
    derive(REPO / "configs" / "base.yaml", plain / "config", [])
    assert l2.main(["request", "--run-root", str(plain), "--measure", "l2c"]) == 0
    with pytest.raises(l2.NotIsolated):
        l2.build_request(plain, "l2c")
    # models entered under other conditions are not one measure
    (root / "l2" / "l2c" / "g1" / "s0" / "gen0.model.json").write_text(json.dumps(
        {"conditions": {**COND, "n_per_template": 9}, "run": "x", "ckpt": "c"}))
    with pytest.raises(ValueError, match="different conditions"):
        l2.build_request(root, "l2c")


def test_run_gpu_seconds_sums_every_generation_of_a_run(tmp_path):
    for g, rows in ((0, [("STUDENT", 10.0, 5), ("TRAIN", 100.0, 0)]), (1, [("TRAIN", 50.5, 0), ("META", 7.0, 3)])):
        led = BudgetLedger(tmp_path / "orchestrator" / f"gen_{g:04d}" / "budget.jsonl")
        for state, gpu, tok in rows:
            led.append(state, "h", Usage(gpu, tok))
    got = l2.run_gpu_seconds(tmp_path)
    assert got["gpu_s"] == 167.5 and got["tokens"] == 8 and got["by_state"]["TRAIN"] == 150.5
    assert got["generations"] == {"gen_0000": 110.0, "gen_0001": 57.5}
    assert l2.strategy_costs(tmp_path, [1, 2]) == {1: 0.0, 2: 7.0}
    assert l2.run_gpu_seconds(tmp_path / "nothing")["gpu_s"] == 0.0


def test_the_dev_report_has_the_start_model_and_the_cost_of_every_arm(tmp_path):
    import dataclasses

    from rsi.eval.harness import ItemResult

    def res(p, seed_off=0):
        return [ItemResult(task_id=f"t{i}", domain=f"d{i % 3}", cluster=f"c{i % 12}", difficulty=0, ckpt="m",
                           seed=s, correct=u(f"t{i}", s) < p, out_tokens=10, wall_s=1.0)
                for i in range(240) for s in (0, 1)]

    d = tmp_path / "l2"
    for s in range(2):
        for arm in ("evolved", "gen0", "random"):
            f = d / "l2c" / "g1" / f"s{s}" / f"{arm}.jsonl"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in res(P[arm])))
            (f.parent / f"{arm}.model.json").write_text(json.dumps({"gpu_s": 1000.0 + s, "conditions": COND}))
    (d / "l2c" / "g1" / "start.jsonl").write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in res(0.3)))
    l2.record_plan(d, "l2c", [1], 2)
    rep = l2.report(d, n_boot=100)
    c = rep["l2c"]
    assert c["improvement_over_start"]["1"]["evolved"]["estimate"] == pytest.approx(0.5, abs=0.06)
    assert c["gpu"]["1"]["gen0"]["mean_gpu_s"] == 1000.5 and c["start_missing"] == []


def test_in_the_data_root_layout_a_run_costs_what_the_experiment_ledger_says(tmp_path):
    pytest.importorskip("rsi.orchestrator.ledger")
    root = tmp_path / "pipeline" / "R"
    BudgetLedger(root / "orchestrator" / "gen_0000" / "budget.jsonl").append("TRAIN", "h", Usage(100.0, 0))
    trial = tmp_path / "pipeline" / "R.meta-g0000-t1" / "orchestrator" / "gen_0000" / "budget.jsonl"
    BudgetLedger(trial).append("TRAIN", "h", Usage(30.0, 0))  # a META trial's own ledger counts too
    got = l2.run_gpu_seconds(root)
    assert got["gpu_s"] == 130.0 and "run_spent" in got["source"] and got["by_state"] == {"TRAIN": 100.0}


@pytest.fixture
def domain_box(tmp_path, holdout_profile):
    from rsi.domain import bench, data
    from rsi.eval import isolation as iso
    from rsi.eval.compare import domain_holdout

    profile = holdout_profile

    class Sink:
        location = "box"

        def put(self, pid, dv, files):
            self.files = dict(files)

    sink = Sink()
    box = Box(tmp_path)
    box.cfg = box.cfg.model_copy(update={"domain": str(profile.path)})
    req = l2c_request(box)
    req["config"] = result_config(box.cfg)
    box.domain_calls = []
    box.failing = set()
    box.fail_once = False

    def import_data():
        manifest = data.import_domain(profile, tmp_path / "data", eval_sink=sink)
        iso.import_domain_package(box.store, sink.files)
        req["domain"] = {**profile.identity(), "data_version": manifest.data_version}

    import_data()

    def cite(spec):
        if not spec["answerable"]:
            return "回答: 保留"
        ref = spec["reference"]
        return (f"回答: {ref['value']} | 出典: {ref['source_id']} 第{ref['source_version']}版 | "
                f"根拠: 「{spec['document'][slice(*ref['span'])]}」")

    base_factory = box.factory

    def factory(model):
        inner = base_factory(model)

        class Solver:
            async def complete_full(self, *, task_id, prompt, config, seed, **kw):
                name = bench.bench_name("ja_procedures")
                items = {it.prompt: it for it in domain_holdout(name)} if bench.registered(name) else {}
                if prompt not in items:
                    return await inner.complete_full(task_id=task_id, prompt=prompt, config=config, seed=seed, **kw)
                from rsi.serve.client import Completion

                box.domain_calls.append((model, task_id, seed))
                if model in box.failing:
                    if box.fail_once:
                        box.failing.remove(model)
                    raise TimeoutError("domain outage")
                ok = box.p[model] == P["gen0"]  # Opposite conclusions for general and domain L2c.
                text = cite(items[prompt].payload.verifier_spec) if ok else "回答: 不明 | 出典: x 第1版 | 根拠: 「x」"
                return Completion(Attempt(attempt_id=f"{model}:{task_id}:{seed}", task_id=task_id, ckpt="", role=Role.student,
                                          config=config, level=0, text=text, n_api_calls=1, out_tokens=10, wall_s=0.1,
                                          gpu_s=0.05, seed=seed), finish_reason="stop")

            async def complete(self, **kw):
                return (await self.complete_full(**kw)).attempt

            async def aclose(self):
                pass

        return Solver()

    box.factory = factory
    return box, req, import_data


def test_with_a_target_domain_the_box_also_measures_the_specialised_accuracy(domain_box, tmp_path):
    from rsi.cli import _l2_lines

    box, req, _ = domain_box
    rep = box.run(req)
    dom = rep["domain"]
    assert dom["benchmark"] == "domain-ja_procedures" and dom["n_items"] == 2
    general = {k: v for k, v in rep.items() if k in dom and k not in ("benchmark", "n_items")}
    assert general and set(general) == set(dom) - {"benchmark", "n_items"}  # the same measures, on the domain items
    files = sorted(p.name for p in (box.store.root / "l2" / "L" / "l2c").rglob("domain/*.jsonl"))
    assert len(files) == len({m["served_hash"] for m in req["models"]})  # one per model (base included), in the box
    assert "per_item" in rep and rep["per_item"] == "kept in the eval box"
    request = tmp_path / "request.json"
    request.write_text(json.dumps(req))
    l2.fetch(request, str(box.store.home))
    directory = Path(req["run_root"]) / "l2"
    assert l2.main(["report", "--dir", str(directory)]) == 0
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["l2c"]["status"] == "supported"
    assert summary["domain"]["l2c"]["status"] == "not_supported"
    assert summary["domain"]["l2c"]["pooled_vs_gen0"] == dom["l2c"]["pooled_vs_gen0"]
    lines = "\n".join(_l2_lines(summary))
    assert "domain-ja_procedures (2 holdout items)" in lines and "not_supported" in lines


@pytest.mark.parametrize("only_control", [False, True])
def test_domain_outage_never_decides_l2_and_only_failed_cells_are_retried(domain_box, only_control):
    box, req, _ = domain_box
    box.failing = {m for m, p in box.p.items() if not only_control or p == P["gen0"]}
    rep = box.run(req)
    assert not rep["complete"] and rep["domain"]["l2c"]["status"] == "incomplete"
    assert not rep["domain"]["l2c"]["supported"]
    failed = [call for call in box.domain_calls if call[0] in box.failing]
    assert rep["domain"]["failed"] == len(failed) > 0
    n = len(box.requests)
    box.domain_calls.clear()
    box.failing.clear()
    assert box.run(req)["complete"]
    assert box.domain_calls == failed and len(box.requests) == n
    box.domain_calls.clear()
    assert box.run(req)["complete"] and not box.domain_calls


def test_a_single_failed_domain_cell_does_not_invalidate_its_siblings(domain_box):
    box, req, _ = domain_box
    box.failing = {next(m for m, p in box.p.items() if p == P["gen0"])}
    control, = box.failing
    box.fail_once = True
    partial = box.run(req)
    assert not partial["complete"] and partial["domain"]["failed"] == 1
    first = next(call for call in box.domain_calls if call[0] == control)
    box.domain_calls.clear()
    assert box.run(req)["complete"] and box.domain_calls == [first]


def test_domain_draw_is_scoped_to_the_data_and_scorer_and_checks_the_cached_cells(
        domain_box, holdout_profile, monkeypatch):
    from rsi.pipeline import evaluate

    box, req, import_data = domain_box
    first = box.run(req)
    path = holdout_profile.dir / "data" / "faq_eval.jsonl"
    path.write_text(path.read_text().replace('"id": "q', '"id": "new-q'))
    import_data()
    box.domain_calls.clear()
    second = box.run(req)
    assert second["domain_pin"] != first["domain_pin"] and first["draw_key"] != second["draw_key"]
    assert box.domain_calls and all("new-q" in tid for _, tid, _ in box.domain_calls)
    old = evaluate.benchmark_code
    monkeypatch.setattr(evaluate, "benchmark_code", lambda names: {**old(names), "changed": "digest"})
    box.domain_calls.clear()
    third = box.run(req)
    assert third["draw_key"] != second["draw_key"] and box.domain_calls
    cached = box.store.root / "l2" / "L" / "l2c" / third["draw_key"] / "domain" / "base.jsonl"
    rows = box.store.read_jsonl(cached)
    rows[0]["seed"] += 1
    cached.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(IsolationError, match="planned domain items"):
        box.run(req)
