"""Four measures on the same items (rsi.eval.compare), the multi-turn suites (rsi.eval.multiturn), the
common evaluation of an experiment's arms, and one source of inference settings for evaluation."""
import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from rsi import cli
from rsi.curriculum.families.tool_use import ToolUseFamily
from rsi.eval import compare as cmp
from rsi.eval import multiturn as mt
from rsi.eval.harness import ItemResult, cost_pairs, evaluate, pair
from rsi.eval.isolation import commitment_of
from rsi.orchestrator.config import ExperimentSpec, load_experiment
from rsi.orchestrator.fakes import FakeScript
from rsi.pipeline.evaluate import prompt_hash
from rsi.pipeline.runtime import adapter_name
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task
from rsi.verify import toolsim

REPO = Path(__file__).resolve().parents[2]
STD = InferenceConfig(reasoning_effort=0.7, max_tokens=100)


class Solver:
    """A fake model: `reply(call) -> text | (text, tool_calls)`; every call is recorded."""

    def __init__(self, reply, tokens=10, wall=0.5, model="m"):
        self.reply, self.tokens, self.wall, self.model, self.calls = reply, tokens, wall, model, []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None):
        call = {"model": self.model, "task_id": task_id, "prompt": prompt, "config": config, "seed": seed,
                "messages": messages, "tools": tools}
        self.calls.append(call)
        out = self.reply(call)
        if isinstance(out, Exception):
            raise out
        text, calls = out if isinstance(out, tuple) else (out, ())
        return Attempt(attempt_id=f"{self.model}:{task_id}:{seed}", task_id=task_id, ckpt=ckpt, role=role,
                       config=config, level=level, text=text, tool_calls=tuple(calls), n_api_calls=1,
                       out_tokens=self.tokens, wall_s=self.wall, gpu_s=self.wall, seed=seed)

    async def aclose(self):
        pass


def holdout(n=4):
    return [Task(task_id=f"t{i}", gen=0, domain="arith" if i % 2 else "count", kind="k", prompt=f"what is {i}?",
                 verifier_spec={"type": "exact", "answer": i, "template": f"tpl{i % 2}", "difficulty": 0},
                 proposer_ckpt="x", seed=0) for i in range(n)]


# ------------------------------------------------------------------ ItemResult and the harness

def test_item_results_written_before_the_new_fields_still_load_as_one_call():
    old = {"task_id": "t", "domain": "d", "cluster": "c", "difficulty": 0, "ckpt": "k", "seed": 0, "correct": True,
           "out_tokens": 5, "wall_s": 1.0, "truncated": False, "failed": False, "format_violation": False, "error": ""}
    r = ItemResult(**old)
    assert r.n_api_calls == 1 and r.n_tool_calls == 0 and r.flags == ()
    assert set(dataclasses.asdict(r)) == set(old) | {"n_api_calls", "n_tool_calls", "flags", "credit", "component_scores"}
    assert r.credit == 1.0


async def test_the_standard_harness_counts_one_call_per_item_and_a_failed_one_too():
    solver = Solver(lambda c: RuntimeError("down") if c["task_id"] == "t1" else str(int(c["prompt"][8])))
    res = await evaluate(solver, holdout(), STD, [0, 1], "m")
    assert all(r.n_api_calls == 1 for r in res)
    assert [r.failed for r in res if r.task_id == "t1"] == [True, True] and sum(r.correct for r in res) == 6


def test_cost_pairs_put_any_cost_side_by_side_on_jointly_solved_cells():
    def rs(model, calls, ok):
        return [ItemResult(task_id=f"t{i}", domain="d", cluster="c", difficulty=0, ckpt=model, seed=0, correct=o,
                           out_tokens=10 * n, wall_s=float(n), n_api_calls=n) for i, (n, o) in enumerate(zip(calls, ok))]

    cand, parent = rs("c", [1, 2, 3], [True, True, False]), rs("p", [2, 2, 1], [True, False, True])
    assert [(p.cand_tokens, p.parent_tokens) for p in cost_pairs(cand, parent, "n_api_calls")] == [(1.0, 2.0)]
    assert [(p.cand_tokens, p.parent_tokens) for p in cost_pairs(cand, parent, "wall_s")] == [(1.0, 2.0)]
    with pytest.raises(ValueError, match="unknown cost"):
        cost_pairs(cand, parent, "correct")


# ------------------------------------------------------------------ self-revision episodes

async def test_revision_stops_at_the_first_right_answer_and_counts_every_turn():
    def reply(c):  # wrong first, right after the verifier's verdict
        return "7" if c["messages"] is None else str(int(c["messages"][0]["content"][8]))

    solver = Solver(reply)
    res = await mt.evaluate_suite(solver, "revision", holdout(2), STD, [5], "m", max_turns=3)
    assert [(r.correct, r.n_api_calls, r.out_tokens, r.wall_s) for r in res] == [(True, 2, 20, 1.0)] * 2
    first = next(c for c in solver.calls if c["task_id"] == "t0")
    second = next(c for c in solver.calls if c["task_id"] == "t0/revision1")
    assert first["task_id"] == "t0" and first["seed"] == 5 and first["messages"] is None  # the gate's own request
    turn = second["messages"]
    assert [m["role"] for m in turn] == ["user", "assistant", "user"] and turn[1]["content"] == "7"
    assert "did not pass" in turn[2]["content"] and "0" not in turn[2]["content"]  # flags only, never the answer


async def test_revision_that_never_succeeds_spends_the_budget_and_says_why():
    res = await mt.evaluate_suite(Solver(lambda c: "no idea at all"), "revision", holdout(1), STD, [0], "m",
                                  max_turns=3)
    assert [(r.correct, r.n_api_calls, r.format_violation) for r in res] == [(False, 3, True)]
    trunc = await mt.evaluate_suite(Solver(lambda c: "0", tokens=100), "revision", holdout(1), STD, [0], "m",
                                    max_turns=2)
    assert [(r.correct, r.truncated, r.n_api_calls, r.out_tokens) for r in trunc] == [(False, True, 2, 200)]
    fail = await mt.evaluate_suite(Solver(lambda c: RuntimeError("x") if c["messages"] else "9"), "revision",
                                   holdout(1), STD, [0], "m")
    assert [(r.failed, r.n_api_calls, r.out_tokens) for r in fail] == [(True, 2, 10)]


# ------------------------------------------------------------------ tool-use items and episodes

def test_tool_items_are_frozen_procedural_questions_with_answers_from_the_world():
    a = mt.tool_tasks("gate", 7, 6)
    assert a == mt.tool_tasks("gate", 7, 6) and a != mt.tool_tasks("gate", 8, 6)
    assert len(a) == 6 * len(mt.TOOL_TEMPLATES) and len({t.task_id for t in a}) == len(a)
    assert {(t.kind, t.verifier_spec["difficulty"]) for t in a} == {
        (k, d) for k in mt.TOOL_TEMPLATES for d in range(3)}
    fam = ToolUseFamily()
    for t in a:
        spec = t.verifier_spec
        assert t.domain == "tool_use" and spec["generator"] == mt.TOOL_EVAL_VERSION
        answer = json.dumps(spec["expected"]) if spec["answer_type"] == "list" else str(spec["expected"])
        assert fam.verify(t, f"so\nAnswer: {answer}").passed  # the family's own verifier reads the item
        assert not fam.verify(t, "Answer: something else entirely").passed
    # spot checks against the tools themselves
    for t in a:
        sim = toolsim.ToolSim(toolsim.World(t.verifier_spec["world"]["seed"]))
        q = t.prompt
        if t.kind == "tool.lookup" and t.verifier_spec["difficulty"] == 0:
            w = q.split("Question: In which city is the ")[1].split(" warehouse")[0]
            assert sim.call("kv_get", {"key": f"warehouse:{w}:city"}).value == t.verifier_spec["expected"]
        if t.kind == "tool.stock" and t.verifier_spec["difficulty"] == 0:
            item, w = q.split("How many units of ")[1].split(" does the ")
            w = w.split(" warehouse")[0]
            rows = sim.call("read_file", {"path": f"/inventory/{w}.csv"}).value.splitlines()[1:]
            assert {r.split(",")[0]: int(r.split(",")[1]) for r in rows}[item] == t.verifier_spec["expected"]


async def test_a_tool_episode_counts_every_turn_and_tool_call():
    (task,) = [t for t in mt.tool_tasks("dev", 1, 1) if t.kind == "tool.staff"][:1]

    def reply(c):
        if not any(m["role"] == "tool" for m in c["messages"]):
            return "", [{"id": "c1", "type": "function", "function": {"name": "read_file",
                                                                      "arguments": json.dumps({"path": "/README.txt"})}}]
        return f"Answer: {task.verifier_spec['expected']}"

    solver = Solver(reply, tokens=7, wall=0.25)
    (r,) = await mt.evaluate_suite(solver, "tool_use", [task], STD, [3], "m", max_tool_calls=4)
    assert (r.correct, r.n_api_calls, r.n_tool_calls, r.out_tokens, r.wall_s) == (True, 2, 1, 14, 0.5)
    assert all(c["config"].max_tool_calls == 4 and c["tools"] for c in solver.calls)
    with pytest.raises(ValueError, match="max_tool_calls"):
        mt.suite_config("tool_use", STD, 0)
    assert mt.budget("tool_use", STD, max_tool_calls=4)["max_api_calls"] == 5
    assert mt.budget("revision", STD, max_turns=3)["max_tokens_per_episode"] == 300


# ------------------------------------------------------------------ measures and paired comparisons

def results(model, correct, calls, tokens=None, n_seeds=1, domains=("a", "b")):
    out = []
    for i, (ok, n) in enumerate(zip(correct, calls)):
        for s in range(n_seeds):
            out.append(ItemResult(task_id=f"t{i}", domain=domains[i % len(domains)], cluster=f"c{i % 4}",
                                  difficulty=0, ckpt=model, seed=s, correct=ok, out_tokens=(tokens or 100) * n,
                                  wall_s=1.0 * n, n_api_calls=n))
    return out


def test_measures_and_compare_sets_report_the_four_measures_on_the_same_cells():
    cand = results("c", [True] * 30 + [False] * 10, [1] * 40)
    parent = results("p", [True] * 20 + [False] * 20, [2] * 40)
    m = cmp.measures(cand)
    assert m["accuracy"] == 0.75 and m["n_api_calls"] == {"mean": 1.0, "mean_solved": 1.0, "per_solved": 1.333333}
    assert m["out_tokens"]["per_solved"] == pytest.approx(4000 / 30, abs=1e-5)
    row = cmp.compare_sets([cand], [parent], alpha=0.05, n_boot=200)
    assert row["accuracy"]["estimate"] == pytest.approx(0.25) and row["accuracy"]["lower"] > 0
    for metric in ("n_api_calls", "out_tokens", "wall_s"):
        block = row[f"{metric}_on_jointly_solved"]
        assert block["jointly_solved_tasks"] == 20 and block["reduction"]["estimate"] == pytest.approx(0.5)
    # several training seeds on the candidate side, one reference for all
    two = cmp.compare_sets([cand, cand], [parent], n_boot=200)
    assert two["n_train_seeds"] == 2 and two["accuracy"]["estimate"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        cmp.compare_sets([cand], [parent[:-1]])


# ------------------------------------------------------------------ the common seed and items

def test_the_common_seed_exists_only_with_every_candidate_hash_and_commits():
    a = cmp.common_seed({"experiment": "E3", "served": ["aa", "bb"]})
    assert a == cmp.common_seed({"experiment": "E3", "served": ["aa", "bb"]})
    assert a.seed != cmp.common_seed({"experiment": "E3", "served": ["aa", "bc"]}).seed
    assert a.commitment == commitment_of(a.seed, bytes.fromhex(a.salt)) and str(a.seed) not in repr(a)
    boxed = cmp.common_seed({"experiment": "E3", "served": ["aa", "bb"]}, secret=b"s" * 32)
    assert boxed.seed != a.seed  # in the box nobody without the secret can compute it
    assert len(set(cmp.inference_seeds(a.seed, 3))) == 3


def test_items_avoid_every_earlier_gate_and_the_revision_subset_covers_the_templates():
    sizes = cmp.Sizes(items_per_domain=6, inference_seeds=1, revision_items_per_domain=4, tool_per_template=1)
    items, info = cmp.build_items(11, sizes)
    std = items["standard"]
    exclude = {prompt_hash(t.prompt) for t in std[::2]}
    again, info2 = cmp.build_items(11, sizes, exclude)
    assert not {prompt_hash(t.prompt) for t in again["standard"]} & exclude or info2["standard_draw"]["kept"]
    assert info2["standard_draw"]["excluded"] == len(exclude)
    rev = items["revision"]
    assert {t.task_id for t in rev} <= {t.task_id for t in std}
    for d in {t.domain for t in std}:
        mine = [t for t in rev if t.domain == d]
        tpl = {t.kind for t in std if t.domain == d}
        assert len(mine) == min(4, sum(t.domain == d for t in std)) and len({t.kind for t in mine}) == min(4, len(tpl))
    assert info["n_items"]["tool_use"] == len(mt.TOOL_TEMPLATES)


# ------------------------------------------------------------------ serving

def test_serving_loads_a_group_and_unloads_what_is_not_ours_to_keep():
    served = {"http://r/v1": {"base", "rsi-old"}}
    log = []
    sv = cmp.Serving(("http://r/v1",), "base", max_loras=2, list_models=lambda u: sorted(served[u]),
                     load=lambda u, n, p: (log.append(("load", n, p)), served[u].add(n)),
                     unload=lambda u, n: (log.append(("unload", n)), served[u].discard(n)))
    models = [cmp.Model("base", "base", "base", None), cmp.Model("a", "rsi-a", "ka", "/ckpt/a")]
    sv.ensure(models)
    assert log == [("unload", "rsi-old"), ("load", "rsi-a", "/ckpt/a")] and served["http://r/v1"] == {"base", "rsi-a"}
    with pytest.raises(ValueError, match="adapters wanted at once"):
        sv.ensure([cmp.Model(x, f"rsi-{x}", x, f"/{x}") for x in "xyz"])
    assert [[m.label for m in g] for g in cmp.groups([*models, cmp.Model("b", "rsi-b", "kb", "/b"),
                                                      cmp.Model("c", "rsi-c", "kc", "/c")], 2)] == \
        [["base", "a", "b"], ["c"]]


# ------------------------------------------------------------------ the common evaluation of an experiment

def make_run(root, name, script=None):
    """A finished arm run made by the fake stages (generation 0)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_orch", REPO / "tests" / "unit" / "test_orchestrator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner, _ = mod.make(root / "pipeline" / name, script)
    res = runner.run(0)
    runner.registry.close()
    return res


EXPERIMENT = {
    "id": "X1", "title": "t", "phase": 3, "hypothesis": "h", "control": "c", "metrics": ["m"],
    "independent_variables": [{"name": "v", "values": [1, 2]}], "budget_gpu_hours": 1, "seeds": 1,
    "success": "s", "stop": ["budget spent"], "driver": "generation",
    "arms": {"a": {"control": True}, "b": {"overrides": ["strategy.curriculum.n_tasks=10"]},
             "probe": {"driver": "dev", "args": ["python", "x.py"]}},
    "common_eval": {"items_per_domain": 3, "inference_seeds": 2, "revision_items_per_domain": 2, "revision_turns": 2,
                    "tool_per_template": 1},
}


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    root = tmp_path / "data"
    a = make_run(root, "X1-a-s0")
    b = make_run(root, "X1-b-s0", FakeScript(selected_per_round=(0,)))  # never gets enough experiences
    assert a.candidate_ckpt and b.status.value == "insufficient_experiences"
    path = tmp_path / "X1.yaml"
    path.write_text(yaml.safe_dump(EXPERIMENT))
    calls, ensured = [], []
    from rsi.orchestrator.generation import Lineage
    from rsi.store.registry import Registry

    reg = Registry(root / "pipeline" / "X1-a-s0")
    ck = Lineage(reg).checkpoint(a.candidate_ckpt)
    reg.close()
    served = root / "ckpt" / "pipeline" / "X1-a-s0" / "adapters" / ck.adapter_hash[:16] / "vllm"
    served.mkdir(parents=True)
    (served / "adapter_model.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(cmp, "_sha256", lambda p: ck.served_hash if p.read_bytes() == b"weights" else "x")

    def factory(urls, concurrency):
        def make(model):
            def reply(c):
                calls.append((model, c["task_id"], c["seed"], c["config"]))
                return "Answer: 1"
            return Solver(reply, model=model)
        return make

    monkeypatch.setattr(cmp, "_client_factory", factory)
    monkeypatch.setattr(cmp.Serving, "ensure", lambda self, models: ensured.append([m.label for m in models]))
    return {"root": root, "path": path, "calls": calls, "ensured": ensured, "cand": ck, "run_a": a}


def test_every_arm_and_the_base_model_answer_the_same_items_at_the_same_conditions(experiment, capsys):
    root, calls = experiment["root"], experiment["calls"]
    assert cmp.main(["experiment", str(experiment["path"]), "--data-root", str(root)]) == 0
    top = root / "experiments" / "X1" / "common_eval"
    latest = json.loads((top / "latest.json").read_text())
    out = Path(latest["dir"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert latest["complete"] and manifest["commitment"] == latest["commitment"] and out.name == latest["commitment"][:16]
    models = {m["label"]: m for m in manifest["models"]}
    assert set(models) == {"base", "X1-a-s0", "X1-b-s0"}  # the dev arm builds no candidate and is not compared
    assert models["X1-a-s0"]["status"] == "candidate" and models["X1-a-s0"]["served_hash"] == experiment["cand"].served_hash
    assert models["X1-b-s0"]["status"] == "no_candidate" and models["X1-b-s0"]["name"] == models["base"]["name"]
    # the seed comes from the candidates' served hashes only, the problems of the runs' gates are left out
    assert manifest["n_excluded_prompts"] > 0
    expect = cmp.common_seed({"experiment": "X1", "base_model": models["base"]["name"],
                              "served": [experiment["cand"].served_hash]})
    assert manifest["commitment"] == expect.commitment
    # inference: inference.standard of the run configuration, for every request of every model
    std = cmp.standard_inference()[0]
    assert manifest["inference"] == std.model_dump(mode="json")
    names = {models["base"]["name"], adapter_name(experiment["cand"].adapter_hash)}
    assert {c[0] for c in calls} == names
    by_model = {n: {(t, s) for m, t, s, _ in calls if m == n} for n in names}
    assert len({frozenset(v) for v in by_model.values()}) == 1  # the same (item, seed) requests for both models
    assert {cfg.max_tokens for *_, cfg in calls} == {std.max_tokens}
    assert {cfg.reasoning_effort for *_, cfg in calls} == {std.reasoning_effort}
    # the base model's results stand for the arm without a candidate (evaluated once)
    std_a = cmp.load_results(out / "standard" / "X1-b-s0.jsonl")
    std_base = cmp.load_results(out / "standard" / "base.jsonl")
    assert [dataclasses.replace(r, ckpt="") for r in std_a] == [dataclasses.replace(r, ckpt="") for r in std_base]
    pair(cmp.load_results(out / "tool_use" / "X1-a-s0.jsonl"), cmp.load_results(out / "tool_use" / "base.jsonl"))
    report = json.loads((out / "report.json").read_text())
    assert set(report["suites"]) == {"standard", "revision", "tool_use"}
    comps = report["suites"]["revision"]["comparisons"]
    assert set(comps) == {"b vs a", "a vs base", "b vs base"}
    for suite in report["suites"].values():
        for m in suite["measures"].values():
            assert {"accuracy", "n_api_calls", "out_tokens", "wall_s"} <= set(m)
    # a rerun evaluates nothing again and reproduces the report
    n = len(calls)
    assert cmp.main(["experiment", str(experiment["path"]), "--data-root", str(root)]) == 0
    assert len(calls) == n
    assert cmp.main(["report", str(top)]) == 0 and json.loads((out / "report.json").read_text()) == report


def test_an_unfinished_arm_stops_the_step(experiment, capsys, tmp_path):
    root = experiment["root"]
    data = dict(EXPERIMENT, arms={**EXPERIMENT["arms"], "c": {}})
    path = tmp_path / "X1.yaml"
    path.write_text(yaml.safe_dump(data))
    assert cmp.main(["experiment", str(path), "--data-root", str(root)]) == 2
    assert "X1-c-s0: missing - the run was never started" in capsys.readouterr().err
    assert not experiment["calls"]
    assert cmp.main(["experiment", str(path), "--data-root", str(root), "--allow-incomplete"]) == 0
    latest = json.loads((root / "experiments" / "X1" / "common_eval" / "latest.json").read_text())
    assert latest["complete"] is False
    assert json.loads((Path(latest["dir"]) / "manifest.json").read_text())["missing"] == ["X1-c-s0"]


def test_a_formal_experiment_only_writes_the_request_for_the_eval_box(experiment, capsys, tmp_path, monkeypatch):
    root, path = experiment["root"], tmp_path / "X1.yaml"
    path.write_text(yaml.safe_dump(dict(EXPERIMENT, formal=True)))
    monkeypatch.delenv("RSI_EVAL_REPLICA_URLS", raising=False)
    assert cmp.main(["experiment", str(path), "--data-root", str(root)]) == 1
    assert "evaluation replicas of their own" in capsys.readouterr().err
    monkeypatch.setenv("RSI_EVAL_REPLICA_URLS", "http://e:9/v1")
    assert cmp.main(["experiment", str(path), "--data-root", str(root)]) == cmp.EXIT_BOXED
    out = capsys.readouterr().out
    req_path = root / "experiments" / "X1" / "common_eval" / "request.json"
    assert out.strip().splitlines()[-1] == f"request {req_path}" and not experiment["calls"]  # nothing evaluated here
    req = json.loads(req_path.read_text())
    assert req["v"] == cmp.REQUEST_VERSION and req["replica_urls"] == ["http://e:9/v1"] and "seed" not in req
    by = {m["run"]: m for m in req["models"]}
    cand = experiment["cand"]
    assert by["X1-a-s0"]["served_hash"] == cand.served_hash and by["X1-a-s0"]["path"].endswith(
        f"/ckpt/pipeline/X1-a-s0/adapters/{cand.adapter_hash[:16]}/vllm")
    assert by["X1-b-s0"]["status"] == "no_candidate" and by["X1-b-s0"]["path"] is None
    assert req["config"]["inference"]["standard"] == json.loads(json.dumps(
        cmp.standard_inference()[1].inference.standard.model_dump(mode="json")))
    assert not (root / "experiments" / "X1" / "common_eval" / "latest.json").exists()


def test_the_common_evaluation_runs_in_the_box_and_only_aggregates_leave_it(tmp_path):
    from rsi.eval.adapter_check import AdapterSpec, synthesize
    from rsi.eval.isolation import (
        BoxServing,
        IsolationError,
        ProtectedStore,
        read_outbox,
        result_config,
    )
    from rsi.pipeline.evaluate import gate_tasks

    store = ProtectedStore(tmp_path / "evalbox", create=True)
    spec = AdapterSpec(rank=2, layers=2, modules=(("wk_dv", 4, 2), ("wq_du", 4, 6)))
    src = tmp_path / "ckpt" / "pipeline" / "X1-a-s0" / "adapters" / "a" / "vllm"
    synthesize(src, spec, fill=0.5)
    sha = hashlib.sha256((src / "adapter_model.safetensors").read_bytes()).hexdigest()
    cfg = cmp.standard_inference()[1]
    served, requests = {cfg.base_model}, []
    serving = BoxServing(("http://fake/v1",), tmp_path / "ckpt" / "evalbox", "/ckpt/evalbox",
                         list_models=lambda url: sorted(served), load_adapter=lambda url, n, p: served.add(n),
                         unload_adapter=lambda url, n: served.discard(n))

    def factory(model):
        def reply(c):
            requests.append((model, c["task_id"], c["seed"]))
            return "Answer: 3"
        return Solver(reply, model=model)

    # a gate that arm run drew in the box: its problems do not come back
    gate = gate_tasks(123, 2)
    gdir = store.dir("gates", "X1-a-s0", "gen_0000-0123456789abcdef")
    store.write_bytes(gdir / "items.jsonl", "".join(t.model_dump_json() + "\n" for t in gate).encode())
    models = [{"label": "X1-a-s0", "arm": "a", "train_seed": 0, "run": "X1-a-s0", "gen": 0, "status": "candidate",
               "ckpt": "g0000-a", "served_hash": sha, "path": str(src)},
              {"label": "X1-b-s0", "arm": "b", "train_seed": 0, "run": "X1-b-s0", "gen": 0, "status": "no_candidate",
               "ckpt": None, "served_hash": None, "path": None}]
    request = {"v": 1, "experiment": "X1", "config": result_config(cfg), "models": models,
               "sizes": {"items_per_domain": 3, "inference_seeds": 2, "suites": ["standard", "revision", "tool_use"],
                         "revision_items_per_domain": 2, "revision_turns": 2, "tool_per_template": 1},
               "arms": {"a": {"control": True}, "b": {"control": False}}, "complete": True, "missing": [],
               "arms_trained_at_another_inference": [], "replica_urls": ["http://fake/v1"]}
    report, name = cmp.box_common(store, request, serving=serving, client_factory=factory, spec=spec)
    out = read_outbox(store.home, name)
    assert out == json.loads(json.dumps(report)) and out["seed_kind"] == "box" and "seed" not in out
    assert out["per_item"] == "kept in the eval box" and set(out["suites"]) == {"standard", "revision", "tool_use"}
    assert out["commitment"] != cmp.common_seed({"experiment": "X1", "base_model": cfg.base_model,
                                                 "served": [sha]}).commitment  # keyed with the box secret
    assert {m for m, _, _ in requests} == {cfg.base_model, f"rsieval-{sha[:16]}"}  # the box's own copy
    assert "b vs a" in out["suites"]["standard"]["comparisons"] and out["n_excluded_prompts"] == len(gate)
    # what the outbox carries has no item of the set
    dumped = json.dumps(out)
    kept = store.root / "common_eval" / "X1" / out["commitment"][:16]
    items = [json.loads(x)["task_id"] for x in (kept / "standard" / "X1-a-s0.jsonl").read_text().splitlines()]
    assert items and not any(t in dumped for t in items)
    assert not {t.task_id for t in gate} & set(items)
    # the dev side takes the report into the experiment's directory
    req_path = tmp_path / "data" / "experiments" / "X1" / "common_eval" / "request.json"
    req_path.parent.mkdir(parents=True)
    req_path.write_text(json.dumps(request))
    assert cmp.main(["fetch", "--request", str(req_path), "--home", str(store.home)]) == 0
    latest = json.loads((req_path.parent / "latest.json").read_text())
    assert latest["in_box"] and json.loads((Path(latest["dir"]) / "report.json").read_text()) == out
    assert cmp.main(["report", str(req_path.parent)]) == 0
    # an adapter that is not the one its run built is refused
    bad = dict(request, models=[dict(models[0], served_hash="0" * 64)])
    with pytest.raises(IsolationError, match="changed after BUILD"):
        cmp.box_common(store, bad, serving=serving, client_factory=factory, spec=spec)


def test_an_adapter_that_changed_after_build_is_not_evaluated(tmp_path):
    run = cmp.ArmRun("a", 0, "E9-a-s0", 0, "candidate", ckpt="g0000-x", adapter_hash="ab" * 32,
                     served_hash=hashlib.sha256(b"built").hexdigest())
    d = tmp_path / "ckpt" / "pipeline" / "E9-a-s0" / "adapters" / ("ab" * 8) / "vllm"
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(b"built")
    (m,) = [x for x in cmp.experiment_models([run], "base", tmp_path) if x.label == "E9-a-s0"]
    assert m.serve_path == f"/ckpt/pipeline/E9-a-s0/adapters/{'ab' * 8}/vllm" and m.name == adapter_name("ab" * 32)
    (d / "adapter_model.safetensors").write_bytes(b"swapped")
    with pytest.raises(cmp.CompareError, match="changed after BUILD"):
        cmp.experiment_models([run], "base", tmp_path)


# ------------------------------------------------------------------ wiring and one source of inference settings

ARM_VS_ARM = ("E2", "E3", "E4", "E6", "E7", "ablation")


def test_arm_vs_arm_experiments_are_formal_and_end_with_the_common_evaluation(monkeypatch):
    monkeypatch.setenv("RSI_REPLICA_URLS", "http://h:1/v1")
    monkeypatch.setenv("RSI_EVAL_REPLICA_URLS", "http://e:9/v1")
    for exp_id in ARM_VS_ARM:
        spec = load_experiment(exp_id)
        assert spec.common_eval is not None and spec.formal, exp_id
        for name in spec.all_arms():  # every arm's gate runs in the eval box
            assert "eval.isolation.enabled=true" in spec.arm_overrides(name), (exp_id, name)
        cmds = cli.experiment_commands(spec, seeds=1)
        assert cmds[0] == cli.FORMAL_PREFLIGHT and cmds[1][:3] == cli.REPLICA_PREFLIGHT
        assert cmds[-1] == ["host", "scripts/experiments/common_eval.sh", exp_id, "--seeds", "1"]
        assert cli.experiment_commands(spec)[-1] == ["host", "scripts/experiments/common_eval.sh", exp_id]
        one = next(iter(spec.all_arms()))
        assert not any("common_eval.sh" in c[1] for c in cli.experiment_commands(spec, one, seeds=1))
    assert load_experiment("E0").common_eval is None
    # E9 ends with the final models of its evolving and fixed-strategy lineages (review 4819754618)
    e9 = load_experiment("E9")
    assert e9.common_eval.arms == ("evolving", "fixed") and e9.all_arms()["fixed"].control
    assert cli.experiment_commands(e9)[-1] == ["host", "scripts/experiments/common_eval.sh", "E9"]
    # E8 ends with the common evaluation of its lineage's final model and the single-generation control
    e8 = load_experiment("E8")
    assert e8.common_eval.arms == ("lineage", "single-generation") and e8.common_eval.retention
    assert cli.experiment_commands(e8)[-1] == ["host", "scripts/experiments/common_eval.sh", "E8"]
    with pytest.raises(ValueError, match="common_eval names arms"):
        ExperimentSpec.model_validate(dict(EXPERIMENT, common_eval={"arms": ["zzz"]}))


def test_rsi_experiment_prints_the_common_evaluation_alone(capsys):
    assert cli.main(["experiment", "E3", "--common-eval", "--seeds", "2"]) == 0
    assert capsys.readouterr().out.strip() == "host scripts/experiments/common_eval.sh E3 --seeds 2"


def test_e0_reads_the_standard_inference_of_the_gate():
    std, cfg = cmp.standard_inference()
    assert std == cfg.inference.standard.to_inference_config()
    e0 = load_experiment("E0")
    for name, arm in e0.all_arms().items():
        assert "--max-tokens" not in arm.args, name
        assert "--effort" not in arm.args or name.startswith("effort-") and not arm.control, name
    assert cmp.standard_inference(effort=0.2)[0] == std.model_copy(update={"reasoning_effort": 0.2})
    with pytest.raises(ValueError):
        cmp.standard_inference(effort=1.5)


def test_compare_runs_refuses_files_of_different_conditions(tmp_path, capsys, monkeypatch):
    import importlib.util
    import sys

    monkeypatch.syspath_prepend(str(REPO / "scripts" / "experiments"))
    spec = importlib.util.spec_from_file_location("compare_runs", REPO / "scripts" / "experiments" / "compare_runs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cand = tmp_path / "c.jsonl"
    parent = tmp_path / "p.jsonl"
    rows = results("c", [True, False, True, True], [1, 1, 2, 1], n_seeds=2)
    cand.write_text("".join(json.dumps(dataclasses.asdict(r)) + "\n" for r in rows))
    parent.write_text("".join(json.dumps(dataclasses.asdict(dataclasses.replace(r, ckpt="p", n_api_calls=3))) + "\n"
                              for r in rows))
    meta = {"suite": "standard", "split": "dev", "seed": 0, "n_per_template": 1, "inference_seeds": [0, 1],
            "inference": STD.model_dump(mode="json"), "budget": {}}
    (tmp_path / "c.jsonl.meta.json").write_text(json.dumps(meta))
    (tmp_path / "p.jsonl.meta.json").write_text(json.dumps(dict(meta, inference=dict(meta["inference"], max_tokens=16000))))
    monkeypatch.setattr(sys, "argv", ["compare_runs.py", str(cand), str(parent), "--n-boot", "50"])
    assert mod.main() == 2 and "inference" in capsys.readouterr().err
    (tmp_path / "p.jsonl.meta.json").write_text(json.dumps(meta))
    assert mod.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["all"]["n_api_calls_on_jointly_solved"]["reduction"]["estimate"] > 0
    assert out["all"]["cand"]["n_api_calls"]["mean"] < out["all"]["parent"]["n_api_calls"]["mean"]


def test_a_generation_pairs_parent_and_candidate_on_the_multi_turn_suites(tmp_path, monkeypatch):
    from rsi.pipeline.runconfig import derive
    from rsi.pipeline.runtime import Runtime

    run_root = tmp_path / "data" / "pipeline" / "R1"
    res = make_run(tmp_path / "data", "R1")
    conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [])
    calls = []

    def factory(model):
        def reply(c):
            calls.append((model, c["task_id"], c["seed"]))
            return "Answer: 2"
        return Solver(reply, model=model)

    real = Runtime.from_services.__func__
    monkeypatch.setattr(Runtime, "from_services", classmethod(lambda cls, sv, **kw: real(cls, sv, client_factory=factory, **kw)))
    monkeypatch.setattr(cmp.Serving, "ensure", lambda self, models: None)
    args = ["generation", "--gen", "0", "--config", str(conf), "--data-root", str(run_root), "--items-per-domain", "2",
            "--inference-seeds", "1"]
    assert cmp.main(args) == 0
    (out,) = list((run_root / "pipeline" / "compare" / "gen_0000").iterdir())
    report = json.loads((out / "report.json").read_text())
    assert set(report["suites"]) == {"revision", "tool_use"} and report["gen"] == 0 and report["run"] == "R1"
    for suite in report["suites"].values():
        assert set(suite["measures"]) == {"parent", "cand"} and "cand vs parent" in suite["comparisons"]
    by_model = {}
    for model, task, seed in calls:
        by_model.setdefault(model, set()).add((task, seed))
    assert len(by_model) == 2 and len({frozenset(v) for v in by_model.values()}) == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["models"][1]["ckpt"] == res.candidate_ckpt and manifest["kind"] == "generation"


# ------------------------------------------------------------------ E8's end point and comparisons in the eval box
# (review 4810811482: a lineage's final model, the single-generation control and the base model on one common
# isolated set; the generation comparison of an isolated run goes through the box instead of exiting 1)

LINEAGE_EXPERIMENT = {
    "id": "X8", "title": "t", "phase": 5, "hypothesis": "h", "control": "c", "metrics": ["m"],
    "independent_variables": [{"name": "generations", "values": [1, 2]}], "budget_gpu_hours": 1, "seeds": 1,
    "success": "s", "stop": ["budget spent"], "driver": "lineage", "formal": True,
    "arms": {"lineage": {"args": ["--gens", "2"]}, "single-generation": {"driver": "generation", "control": True},
             "self-gain": {"driver": "host", "args": ["scripts/experiments/l2_self_gain.sh"]}},
    "common_eval": {"arms": ["lineage", "single-generation"], "items_per_domain": 3, "inference_seeds": 2,
                    "revision_items_per_domain": 2, "revision_turns": 2, "tool_per_template": 1, "retention": True},
}


def make_lineage(root, name, gens, script=None):
    import importlib.util

    spec = importlib.util.spec_from_file_location("_orch", REPO / "tests" / "unit" / "test_orchestrator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runner, _ = mod.make(root / "pipeline" / name, script)
    out = [runner.run(g) for g in range(gens)]
    runner.registry.close()
    return out


class FakeBenchItem:
    def __init__(self, item_id):
        self.item_id, self.n_attempts = item_id, 1


def fake_retention(monkeypatch, calls):
    """Two public benchmarks' gate halves stand in for the fetched ones (rsi.eval.public_veto.plan); each
    model is scored by a stub of the benchmark runner that records who answered what."""
    from rsi.eval import public_veto
    from rsi.eval.benchmarks import runner

    def plan(root=None, *, names=None, seeds_per_item=1, max_requests, half="gate", sandbox_ok=None, n_models=2):
        items = {"aime_2024": [FakeBenchItem(f"aime-{i}") for i in range(3)], "arc_agi_2": [FakeBenchItem("arc-0")]}
        return public_veto.VetoPlan(items, {"gpqa_diamond": "not fetched"}, seeds_per_item, 8, 8)

    async def evaluate_bench(solver, items, config, seeds, ckpt, *, concurrency=32, sandbox_workers=8):
        out = []
        for it in items:
            for s in seeds:
                att = await solver.complete(task_id=it.item_id, prompt="bench", config=config, seed=s, ckpt=ckpt)
                calls.append((ckpt, it.item_id, s))
                out.append(ItemResult(task_id=it.item_id, domain=it.item_id.split("-")[0], cluster=it.item_id,
                                      difficulty=None, ckpt=ckpt, seed=s, correct=att.text.endswith("1"),
                                      out_tokens=att.out_tokens, wall_s=att.wall_s))
        return out

    monkeypatch.setattr(public_veto, "plan", plan)
    monkeypatch.setattr(runner, "evaluate_bench", evaluate_bench)


def test_e8_end_point_compares_the_lineage_and_the_control_on_one_isolated_set(tmp_path, monkeypatch, capsys):
    from rsi.eval import l2
    from rsi.eval.adapter_check import AdapterSpec, synthesize
    from rsi.eval.isolation import BoxServing, ProtectedStore, read_outbox

    root = tmp_path / "data"
    lin = make_lineage(root, "X8-lineage", 2, FakeScript(usage={"TRAIN": [100.0, 0]}))
    single = make_run(root, "X8-single-generation-s0", FakeScript(usage={"TRAIN": [600.0, 0]}))
    path = tmp_path / "X8.yaml"
    path.write_text(yaml.safe_dump(LINEAGE_EXPERIMENT))
    monkeypatch.setenv("RSI_EVAL_REPLICA_URLS", "http://eval/v1")
    # the formal path: `rsi experiment` ends with the common evaluation, which writes the box request
    spec = ExperimentSpec.model_validate(LINEAGE_EXPERIMENT)
    assert cli.common_eval_command(spec)[:2] == ["host", "scripts/experiments/common_eval.sh"]
    assert cmp.main(["experiment", str(path), "--data-root", str(root)]) == cmp.EXIT_BOXED
    req = json.loads((root / "experiments" / "X8" / "common_eval" / "request.json").read_text())
    by = {m["run"]: m for m in req["models"]}
    assert set(by) == {"X8-lineage", "X8-single-generation-s0"}  # the host arm builds no model
    final = by["X8-lineage"]
    assert final["driver"] == "lineage" and final["gen"] == 1 and final["ckpt"] == lin[-1].current_ckpt
    assert by["X8-single-generation-s0"]["ckpt"] == single.candidate_ckpt and req["arms"]["single-generation"]["control"]
    spent = l2.run_gpu_seconds(root / "pipeline" / "X8-lineage")["gpu_s"]
    assert final["gpu_s"] == spent >= 200.0  # every generation of the lineage, as its ledgers have it
    assert by["X8-single-generation-s0"]["gpu_s"] >= 600.0 and req["sizes"]["retention"] is True
    # a lineage whose generations are not all over has no final model yet: the step waits for both hashes
    path.write_text(yaml.safe_dump({**LINEAGE_EXPERIMENT, "arms": {**LINEAGE_EXPERIMENT["arms"],
                                                                   "lineage": {"args": ["--gens", "3"]}}}))
    assert cmp.main(["experiment", str(path), "--data-root", str(root)]) == 2
    assert "X8-lineage: missing - 2 of 3 generations are over" in capsys.readouterr().err

    # the box: M0, the control and G_N on the same items, seeds and inference; general retention too
    store = ProtectedStore(tmp_path / "evalbox", create=True)
    aspec = AdapterSpec(rank=2, layers=2, modules=(("wk_dv", 4, 2), ("wq_du", 4, 6)))
    cfg = cmp.standard_inference()[1]
    for i, run in enumerate(by):
        src = tmp_path / "ckpt" / "pipeline" / run / "adapters" / "x" / "vllm"
        synthesize(src, aspec, fill=0.1 * (i + 1))
        by[run].update(path=str(src), served_hash=hashlib.sha256((src / "adapter_model.safetensors").read_bytes())
                       .hexdigest())
    served, asked, bench = {cfg.base_model}, [], []
    serving = BoxServing(("http://eval/v1",), tmp_path / "ckpt" / "evalbox", "/ckpt/evalbox",
                         list_models=lambda url: sorted(served), load_adapter=lambda url, n, p: served.add(n),
                         unload_adapter=lambda url, n: served.discard(n))

    def factory(model):
        def reply(c):
            asked.append((model, c["task_id"], c["seed"]))
            return "Answer: 1" if model != cfg.base_model else "Answer: 0"
        return Solver(reply, model=model)

    fake_retention(monkeypatch, bench)
    _, name = cmp.box_common(store, req, serving=serving, client_factory=factory, spec=aspec)
    out = read_outbox(store.home, name)
    assert out["seed_kind"] == "box" and set(out["suites"]) == {"standard", "revision", "tool_use", "retention"}
    assert "lineage vs single-generation" in out["suites"]["standard"]["comparisons"]
    assert {"lineage vs base", "single-generation vs base"} <= set(out["suites"]["retention"]["comparisons"])
    table = out["table"]
    assert table["target_suite"] == "standard" and table["retention"] == "measured"
    rows = table["rows"]
    assert set(rows) == {"base", "X8-lineage", "X8-single-generation-s0"}
    for row in rows.values():  # one row per model, every number under the same conditions
        assert row["target_accuracy"] is not None and row["retention_accuracy"] is not None
        assert set(row["n_api_calls"]) == set(row["out_tokens"]) == set(row["wall_s"]) == set(out["suites"])
    assert rows["base"]["gpu_s"] == 0.0 and rows["X8-lineage"]["gpu_s"] == spent and rows["X8-lineage"]["driver"] == "lineage"
    assert rows["X8-lineage"]["gpu_h"] == round(spent / 3600, 4)
    assert out["retention_items"]["skipped"] == {"gpqa_diamond": "not fetched"}
    # every model answered the same cells of every suite, the public items included (a revision turn
    # follows a wrong first answer only, so which models get one depends on their answers: first turns here;
    # the box draws the items with its own seed, and an item whose answer the adapters give is revised by M0 only)
    cells = {}
    for model, t, s in asked:
        if "/revision" not in t:
            cells.setdefault(model, set()).add((t, s))
    assert len(cells) == 3 and len({frozenset(v) for v in cells.values()}) == 1
    assert {t for _, t, _ in bench} == {"aime-0", "aime-1", "aime-2", "arc-0"}
    req_path = root / "experiments" / "X8" / "common_eval" / "request.json"
    req_path.write_text(json.dumps(req))
    assert cmp.main(["fetch", "--request", str(req_path), "--home", str(store.home)]) == 0
    head = json.loads(capsys.readouterr().out)
    assert head["per_model"]["retention"] == "measured" and head["per_model"]["X8-lineage"]["gpu_h"] is not None


def test_a_lineage_arm_is_its_training_tip_and_only_once_every_generation_is_over(tmp_path):
    """Review 4819754618: the final model of a lineage is what its last generation trained, whatever the
    gates decided; a lineage that did not reach its last generation has no final model."""
    root = tmp_path / "data"
    lin = make_lineage(root, "X8-lineage", 3, FakeScript(promote=False))
    run, _ = cmp.inspect_lineage(root, "lineage", "X8-lineage", 3)
    assert run.status == "candidate" and run.gen == 2 and run.ckpt == lin[-1].candidate_ckpt == lin[-1].current_ckpt
    assert run.detail == "the training tip after generation 2"
    # a run a former rule stopped after its generation 1 (four rejections then): not its final generation
    end = root / "pipeline" / "X8-lineage" / "orchestrator" / "gen_0002"
    import shutil
    shutil.rmtree(end)
    log = root / "pipeline" / "X8-lineage" / "orchestrator" / "gen_0001" / "run_log.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps({"event": "generation_end", "gen": 1, "status": "stopped",
                            "detail": "4 consecutive rejected generations"}) + "\n")
    run, _ = cmp.inspect_lineage(root, "lineage", "X8-lineage", 3)
    assert run.status == "missing" and run.ckpt is None and "2 of 3 generations are over (stopped there" in run.detail


def test_without_public_benchmarks_retention_says_it_was_not_measured(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "no-bench"))
    items, info = cmp.build_items(5, cmp.Sizes(items_per_domain=1, inference_seeds=1, suites=("standard",),
                                                retention=True))
    assert cmp.RETENTION not in items and info["retention"]["not_measured"]
    table = cmp.model_table({"models": [{"label": "base", "status": "base"}], "items": info},
                            {"standard": {"measures": {"base": cmp.measures([])}}})
    assert table["retention"].startswith("not measured") and table["rows"]["base"]["retention_accuracy"] is None
    # manifests of evaluations without the suite keep their old form
    assert "retention" not in cmp.sizes_json(cmp.Sizes(items_per_domain=1, inference_seeds=1))


def test_a_generation_of_an_isolated_run_is_compared_in_the_box(tmp_path, monkeypatch, capsys):
    from rsi.eval.adapter_check import AdapterSpec, synthesize
    from rsi.eval.isolation import BoxServing, ProtectedStore
    from rsi.pipeline.runconfig import derive

    run_root = tmp_path / "data" / "pipeline" / "R1"
    res = make_run(tmp_path / "data", "R1")
    conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf",
                  ["eval.isolation.enabled=true", 'eval.isolation.replica_urls=["http://eval/v1"]'])
    monkeypatch.delenv("RSI_EVAL_REPLICA_URLS", raising=False)
    args = ["generation", "--gen", "0", "--config", str(conf), "--data-root", str(run_root), "--items-per-domain", "2",
            "--inference-seeds", "1"]
    assert cmp.main(args) == cmp.EXIT_BOXED  # it exited 1 under isolation before
    req_path = cmp.generation_request_path(run_root, 0)
    assert capsys.readouterr().out.strip() == f"request {req_path}"
    req = json.loads(req_path.read_text())
    assert req["kind"] == "generation" and req["lineage"] == "R1" and req["replica_urls"] == ["http://eval/v1"]
    by = {m["label"]: m for m in req["models"]}
    assert by["cand"]["ckpt"] == res.candidate_ckpt and by["parent"]["path"] is None  # the parent is the base model
    assert not (run_root / "pipeline" / "compare").exists()  # nothing was evaluated on the dev side
    # the box (its own adapter copy; the fake run's served file is replaced by a well-formed one)
    store = ProtectedStore(tmp_path / "evalbox", create=True)
    aspec = AdapterSpec(rank=2, layers=2, modules=(("wk_dv", 4, 2), ("wq_du", 4, 6)))
    src = tmp_path / "ckpt" / "cand" / "vllm"
    synthesize(src, aspec, fill=0.3)
    by["cand"].update(path=str(src), served_hash=hashlib.sha256((src / "adapter_model.safetensors").read_bytes()).hexdigest())
    cfg = cmp.standard_inference()[1]
    served, asked = {cfg.base_model}, []
    serving = BoxServing(("http://eval/v1",), tmp_path / "ckpt" / "evalbox", "/ckpt/evalbox",
                         list_models=lambda url: sorted(served), load_adapter=lambda url, n, p: served.add(n),
                         unload_adapter=lambda url, n: served.discard(n))

    def factory(model):
        return Solver(lambda c: asked.append((model, c["task_id"], c["seed"])) or "Answer: 2", model=model)

    report, name = cmp.box_generation(store, req, serving=serving, client_factory=factory, spec=aspec)
    assert name == "compare/R1/gen_0000.json" and report["kind"] == "generation" and report["seed_kind"] == "box"
    assert set(report["suites"]) == {"revision", "tool_use"} and "cand vs parent" in report["suites"]["revision"]["comparisons"]
    assert {m for m, _, _ in asked} == {cfg.base_model, f"rsieval-{by['cand']['served_hash'][:16]}"}
    assert report["per_item"] == "kept in the eval box"
    req_path.write_text(json.dumps(req))
    assert cmp.main(["fetch", "--request", str(req_path), "--home", str(store.home)]) == 0
    latest = json.loads((run_root / "pipeline" / "compare" / "gen_0000" / "latest.json").read_text())
    assert latest["in_box"] and json.loads((Path(latest["dir"]) / "report.json").read_text())["gen"] == 0
    # the host command that does the three steps
    import subprocess
    r = subprocess.run(["bash", "scripts/eval_isolation.sh", "compare", "--run", "R1", "--gen", "0", "--suites",
                        "revision", "--dry-run"], check=False, cwd=REPO, capture_output=True, text=True, timeout=60,
                       env={"PATH": "/usr/bin:/bin", "RSI_EVAL_UID": "64020", "HOME": "/tmp"})
    dry = [x for x in r.stderr.splitlines() if x.startswith("DRY:")]
    assert r.returncode == 0 and len(dry) == 3, r.stderr
    assert "python -m rsi.eval.compare generation --gen 0 --config /data/pipeline/R1/config/base.yaml" in dry[0]
    assert "evalbox python -m rsi.eval.compare box --request /data/pipeline/R1/evalbox/requests/compare_gen_0000.json" \
        in dry[1]
    assert "python -m rsi.eval.compare fetch --request /data/pipeline/R1/evalbox/requests/compare_gen_0000.json" in dry[2]


async def test_the_revision_suites_first_answers_are_the_standard_suites():
    """Dev instruction 2/2 item 2: a revision episode's first turn is the standard request; it is answered once."""
    tasks = holdout(4)
    inner = Solver(lambda call: "Answer: 0")
    shared = cmp.SharedResponses(inner)
    std = await cmp.evaluate_suite(shared, "standard", tasks, STD, [1, 2], "ck")
    rev = await cmp.evaluate_suite(shared, "revision", tasks, STD, [1, 2], "ck", max_turns=2)
    first = [c for c in inner.calls if "/revision" not in c["task_id"]]
    assert len(first) == len(tasks) * 2  # the standard requests only: the revision first turns were reused
    assert shared.usage()["shared_responses"] == len(tasks) * 2
    assert all(r.n_api_calls == 2 for r in rev if not r.correct) and any(r.correct for r in std)
    assert [r.correct for r in rev if r.n_api_calls == 1] == [r.correct for r in std if r.correct]
