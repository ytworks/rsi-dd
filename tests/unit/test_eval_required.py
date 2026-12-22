"""The designated target of a specialised model in EVAL / PROMOTE (rsi/pipeline/evaluate.py,
rsi/eval/benchmarks/target.py, rsi/eval/promote.py): the minimum of the required suites is reserved
from the request budget before anything else, an unmet minimum ends in insufficient_evidence and keeps
the current checkpoint, results are pinned to the data and scorer digest they were scored under, M0
(Level 1) is reported apart from the candidate-vs-parent decision, and the cost means of a comparison
are per jointly solved (item, seed) cell. Fake model, invented benchmarks; nothing here calls a model."""
import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from rsi.eval import compare
from rsi.eval.benchmarks import plugins, target
from rsi.eval.harness import ItemResult
from rsi.eval.promote import INSUFFICIENT, PromotionConfig, decide
from rsi.orchestrator.stages import EvalInput, State
from rsi.orchestrator.state_machine import GenStatus, read_envelope
from rsi.pipeline import evaluate as ev
from rsi.pipeline.testing import (
    BoxHarness,
    benchmarks_override,
    make_ctx,
    write_benchmark,
)
from rsi.store.schemas import derive_seed

FLOORS = (2, 2)  # PromotionConfig's default evidence floors


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    yield
    plugins.reset()


def rows(n, *, clusters=None, category=None, start=0):
    return [{"id": f"q{i}", "prompt": f"How much is {i} plus one?", "answer": i + 1,
             **({"cluster": f"c{i % clusters}"} if clusters else {}),
             **({"category": category(i)} if category else {})} for i in range(start, start + n)]


def bench(tmp_path, name, data, *, use, roles=None) -> Path:
    """A spec-file benchmark whose items are all in the gate role (unless `roles` says otherwise)."""
    d = tmp_path / f"src_{name}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in data))
    spec = d / f"{name}.yaml"
    spec.write_text(yaml.safe_dump({"name": name, "format": "exact", "data": "items.jsonl", "use": use,
                                    "roles": roles or {"steer": 0.0, "gate": 1.0, "sealed": 0.0}}))
    return spec


def register(tmp_path, name, data, *, use, roles=None) -> str:
    plugins.register_spec(bench(tmp_path, name, data, use=use, roles=roles))
    return name


def plan(names, cap, **kw):
    return ev.bench_gate_plan(names, gen=0, seeds_per_item=1, max_requests=cap, n_models=2, floors=FLOORS, **kw)


def general(correct: bool, n=40):
    return [ItemResult(f"g-{i}", "sequences", f"t{i % 8}", 0, "m", 1, correct if i % 2 else True, 100, 1.0)
            for i in range(n)]


# ------------------------------------------------------------ review 4810811436: the budget


def test_the_reviewers_case_ends_in_insufficient_evidence_instead_of_dropping_the_target(tmp_path):
    """`main` 1 item, `report` 99 items, 2 models, 1 seed, 40 requests: the proportional cut used to drop
    `main` and keep 19 `report` items. One item cannot meet the minimum (2 items in 2 clusters)."""
    register(tmp_path, "main1", rows(1), use="main")
    register(tmp_path, "rep", rows(99), use="report")
    p = plan(["main1", "rep"], 40)
    assert p.insufficient == [("required suite 'main1' has 1 gate item(s) in 1 cluster(s); at least 2 item(s) in "
                               "2 cluster(s) are required")]
    assert p.items == {} and p.all_items == []  # nothing is evaluated: it could not change the outcome
    assert set(p.skipped) == {"main1", "rep"} and "insufficient evidence" in p.skipped["main1"]
    spec = p.target_spec()
    d = decide(general(True), general(False), target=spec, config=PromotionConfig(n_boot=200))
    assert d.branch == INSUFFICIENT and not d.promote and not d.check("evidence.plan").passed


@pytest.mark.parametrize("case", ["zero items", "one cluster"])
def test_too_little_target_data_is_insufficient_whatever_the_budget(tmp_path, case):
    if case == "zero items":  # every item of the target is in the steer role
        register(tmp_path, "tgt", rows(30), use="main", roles={"steer": 1.0, "gate": 0.0, "sealed": 0.0})
        words = "has 0 gate item(s) in 0 cluster(s)"
    else:
        register(tmp_path, "tgt", rows(30, clusters=1), use="main")
        words = "has 30 gate item(s) in 1 cluster(s)"
    register(tmp_path, "rep", rows(99), use="report")
    p = plan(["tgt", "rep"], 100_000)
    assert len(p.insufficient) == 1 and words in p.insufficient[0] and p.items == {}
    d = decide(general(True), general(False), target=p.target_spec(), config=PromotionConfig(n_boot=200))
    assert d.status == INSUFFICIENT


def test_the_minimum_is_reserved_first_and_the_rest_is_shared_out(tmp_path):
    register(tmp_path, "tgt", rows(2, clusters=2), use="main")
    register(tmp_path, "rep", rows(99), use="report")
    p = plan(["tgt", "rep"], 40)
    assert not p.insufficient and len(p.items["tgt"]) == 2 and len(p.items["rep"]) == 18
    assert p.n_requests(["cand", "parent"]) == 40 and p.reserved["tgt"]["met"]
    exact = plan(["tgt", "rep"], 4)  # exactly the minimum: 2 items x 1 seed x 2 models
    assert not exact.insufficient and len(exact.items["tgt"]) == 2 and "rep" not in exact.items
    assert exact.skipped["rep"] == "the request budget leaves no item for it"
    short = plan(["tgt", "rep"], 3)
    assert short.items == {} and "does not cover the minimum" in short.insufficient[0]
    assert "4 requests for 2 item(s) x 1 seed(s) x 2 model(s)" in short.insufficient[0]
    # the same subset every generation
    assert {it.item_id for it in plan(["tgt", "rep"], 40).all_items} == {it.item_id for it in ev.bench_gate_plan(
        ["tgt", "rep"], gen=7, seeds_per_item=1, max_requests=40, n_models=2, floors=FLOORS).all_items}


def test_required_skills_get_their_minimum_before_the_suite_and_the_rest(tmp_path):
    cats = ("algebra", "geometry", "counting", "algebra", "algebra", "algebra")
    register(tmp_path, "tgt", rows(120, clusters=60, category=lambda i: cats[i % 6]), use="main")
    register(tmp_path, "rep", rows(200), use="report")
    suite = {"name": "core", "benchmarks": ["tgt"], "min_items": 10, "min_clusters": 6,
             "skills": [{"name": "geometry", "min_items": 6, "min_clusters": 6}, "counting"]}
    p = plan(["tgt", "rep"], 2 * 14, required=[suite])
    kept = p.items["tgt"]
    assert sum(it.meta["category"] == "geometry" for it in kept) >= 6 and any(
        it.meta["category"] == "counting" for it in kept)
    assert len({it.cluster for it in kept if it.meta["category"] == "geometry"}) >= 6
    assert p.reserved["core"]["skills"]["geometry"]["met"] and p.reserved["core"]["met"]
    spec = p.target_spec()
    assert [s.name for s in spec.suites] == ["core"] and spec.suites[0].skills[0].min_items == 6
    assert {spec.skill_of[it.item_id] for it in kept} <= {"algebra", "geometry", "counting"}
    tight = plan(["tgt", "rep"], 2 * 9, required=[suite])  # the suite needs 10 items: 20 requests
    assert tight.items == {} and "does not cover the minimum" in tight.insufficient[0]
    with pytest.raises(ev.BenchGateError, match="use: report"):
        plan(["tgt", "rep"], 1000, required=[{"name": "bad", "benchmarks": ["rep"]}])
    with pytest.raises(ev.BenchGateError, match="not configured"):
        plan(["tgt"], 1000, required=[{"name": "bad", "benchmarks": ["rep"]}])


# --------------------------------------- end to end: insufficient evidence keeps the current checkpoint

def gate_answers(h, gen, built):
    served = h.sv.lineage.checkpoint(built.candidate_ckpt).served_hash
    tasks, _ = ev.fresh_gate(derive_seed(gen, "EVAL", "gate", served), 4, ev.earlier_gate_prompts(h.rt, gen, write=False))
    for t in tasks:
        h.answers[t.task_id] = t.verifier_spec["answer"]


def base_is_weak(call):
    """The base model misses every second gate task and every second benchmark item; adapters miss nothing."""
    if call["model"].startswith("rsi-"):
        return False
    tid = call["task_id"]
    return int(tid.split("q")[1]) % 2 == 0 if "/" in tid else int(tid[-1], 16) % 2 == 0


def harness(tmp_path, *entries, overrides=(), **kw):
    return BoxHarness(tmp_path, isolated=False, overrides=(benchmarks_override(*entries), *overrides), **kw)


def test_an_unmet_minimum_rejects_as_insufficient_evidence_and_keeps_the_parent(tmp_path):
    spec = bench(tmp_path, "tiny", rows(1), use="main")
    h = harness(tmp_path, {"name": "tiny", "spec": spec}, wrong=base_is_weak)
    built = h.runner.run(0, until=State.BUILD)
    gate_answers(h, 0, built)
    res = h.runner.run(0)
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0)}
    report = h.rt.get_json(envs["EVAL"]["output"]["report_ref"])
    out = envs["PROMOTE"]["output"]
    assert out["branch"] == INSUFFICIENT and not out["promote"] and out["reasons"][-1] == "INSUFFICIENT_EVIDENCE"
    # insufficient evidence is a verdict: the lineage trains on from the candidate, nothing is confirmed
    assert res.status == GenStatus.rejected and h.sv.lineage.current(h.config.track) == res.candidate_ckpt
    assert h.sv.lineage.confirmed(h.config.track) == h.base
    assert report["benchmarks"]["required"]["insufficient"] and report["benchmarks"]["items"] == {}
    assert not any("/" in c["task_id"] for c in h.pool.calls)  # no benchmark item was asked
    assert report["benchmarks"]["target_spec"]["insufficient"] == report["benchmarks"]["required"]["insufficient"]


def test_a_target_win_is_promoted_and_a_promoter_without_the_plan_fails_closed(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=120)
    over = (('benchmark_eval.gate.required=[{name: core, benchmarks: [mine], min_items: 10, '
             'skills: [{name: geometry, min_items: 5}]}]'),)
    h = harness(tmp_path, {"name": "mine", "spec": spec, "use": "main"}, overrides=over, wrong=base_is_weak)
    h.answers.update(answers)
    built = h.runner.run(0, until=State.BUILD)
    gate_answers(h, 0, built)
    assert h.runner.run(0).status == GenStatus.promoted
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0)}
    decision = h.rt.get_json(envs["PROMOTE"]["output"]["decision_ref"])
    checks = {c["name"]: c for c in decision["checks"]}
    assert checks["main"]["passed"] and "designated target" in checks["main"]["note"]
    assert checks["evidence.core"]["passed"] and checks["skill.core:geometry"]["passed"] and checks["general"]["passed"]
    report = h.rt.get_json(envs["EVAL"]["output"]["report_ref"])["benchmarks"]
    side = report["target"]["models"]
    assert side["cand"]["solve_rate"] == 1.0 and side["parent"]["solve_rate"] < 0.6
    assert set(side["cand"]) >= {"n_api_calls", "out_tokens", "wall_s", "timeout_rate", "truncated_rate"}
    # generation 0: the parent is the base model, so Level 1 is the candidate-vs-parent comparison itself
    assert report["target"]["level1"]["evaluated"] and report["target"]["level1_vs_base"]["estimate"] > 0.4
    # a PROMOTE that cannot find EVAL's plan of the target refuses rather than decide without it
    from rsi.orchestrator.promoter import DecidePromoter
    from rsi.orchestrator.stages import PromoteInput, StageFailure

    inp = PromoteInput(ckpt_id=built.candidate_ckpt, parent_ckpt=h.base, cand_results_ref="0" * 64,
                       parent_results_ref="1" * 64, ancestor_results_ref=None, public_bench_ref=None,
                       promotion_config=h.config.promotion.config)
    with pytest.raises(StageFailure, match="target_spec"):
        DecidePromoter(h.rt.artifacts, registry=h.rt.registry, require_target=True).target_spec(
            make_ctx(h.root, State.PROMOTE, parent=h.base, strategy_id="s"), inp)


def test_level_1_against_the_base_model_is_reported_apart_from_the_parent(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=120)
    h = harness(tmp_path, {"name": "mine", "spec": spec, "use": "main"}, wrong=base_is_weak)
    h.answers.update(answers)
    for gen in (0, 1):
        built = h.runner.run(gen, until=State.BUILD)
        gate_answers(h, gen, built)
        for m in h.pool.models.values():
            m.calls.clear()
        res = h.runner.run(gen)
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(1)}
    report = h.rt.get_json(envs["EVAL"]["output"]["report_ref"])
    trep = report["benchmarks"]["target"]
    # the parent (generation 0's adapter) solves the target as the candidate does: no decision gain ...
    assert trep["vs_parent"]["estimate"] == 0 and res.status == GenStatus.rejected
    # ... while the candidate beats the base model M0, which answered the target items and nothing else
    assert trep["level1"] == {"base_ckpt": h.base, "evaluated": True, "note": ""}
    assert trep["level1_vs_base"]["estimate"] > 0.4 and trep["models"]["base"]["solve_rate"] < 0.6
    base_calls = {c["task_id"] for c in h.pool.calls if not c["model"].startswith("rsi-")}
    gate_role = {it.item_id for it in target.gate_items("mine")}
    assert base_calls and base_calls <= gate_role
    assert "base" not in report["models"]  # M0 is not part of the decision's gate


# ------------------------------------------- review 4810811453: one answer key per comparison

def test_a_changed_answer_key_is_never_mixed_into_a_resumed_eval(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=60)
    h = harness(tmp_path, {"name": "mine", "spec": spec, "use": "main"})
    h.answers.update(answers)
    built = h.runner.run(0, until=State.BUILD)
    gate_answers(h, 0, built)
    ck = h.sv.lineage.checkpoint(built.candidate_ckpt)
    inp = EvalInput(ckpt_id=built.candidate_ckpt, served_hash=ck.served_hash, served_path="x", parent_ckpt=h.base,
                    best_ancestor_ckpt=None, gate_seed=derive_seed(0, "EVAL", "gate", ck.served_hash),
                    inference_seeds=(1, 2), items_per_domain=4, inference=h.rt.standard)
    ctx = make_ctx(h.root, State.EVAL, parent=h.base, strategy_id=h.sv.strategies.put(h.strategy), input_hash="dg")

    def bench_calls():
        """Benchmark requests per model (the pool lists calls grouped by model)."""
        out: dict[str, int] = {}
        for c in h.pool.calls:
            if c["task_id"].startswith("mine/"):
                out[c["model"]] = out.get(c["model"], 0) + 1
        return out

    first = h.rt.get_json(ev.Evaluate(h.rt)(ctx, inp).report_ref)["benchmarks"]
    n = bench_calls()
    models = {h.rt.model_name(built.candidate_ckpt), h.rt.model_name(h.base)}
    assert set(n) == models and first["aggregates"]["candidate"]["mine"]["accuracy"] == 1.0
    ev.Evaluate(h.rt)(ctx, inp)
    assert bench_calls() == n  # resumed under the same digest: nothing is asked again
    manifest = ctx.work_dir / "eval" / "bench-manifest.json"
    assert json.loads(manifest.read_text())["labels"] == {"cand": first["digest"], "parent": first["digest"]}
    # The owner changes the answers only (same ids, seeds and checkpoints), and the parent's results are lost
    # (an interruption between the two models): the candidate's old judgements must not be reused.
    (ctx.work_dir / "eval" / "bench-parent.jsonl").unlink()
    data = spec.parent / "items.jsonl"
    data.write_text("".join(json.dumps({**r, "answer": r["answer"] + 1}) + "\n"
                            for r in map(json.loads, data.read_text().splitlines())))
    again = h.rt.get_json(ev.Evaluate(h.rt)(ctx, inp).report_ref)["benchmarks"]
    assert again["digest"] != first["digest"] and again["data_digests"] != first["data_digests"]
    assert bench_calls() == {m: 2 * n[m] for m in models}  # both models, all items again, under the new key
    agg = again["aggregates"]
    assert agg["candidate"]["mine"]["accuracy"] == 0.0 == agg["parent"]["mine"]["accuracy"]  # the fake knows the old key
    assert json.loads(manifest.read_text())["labels"] == {"cand": again["digest"], "parent": again["digest"]}


def test_digested_results_are_reused_only_under_their_digest(tmp_path):
    r = [ItemResult("b/q1", "b", "c", None, "m", 1, True, 3, 0.1)]
    a = ev.DigestedResults(tmp_path, "A")
    a.save("cand", r)
    assert a.load("cand") == r and a.load("parent") is None
    b = ev.DigestedResults(tmp_path, "B")
    assert b.load("cand") is None  # scored under another manifest
    b.save("parent", r)
    assert json.loads((tmp_path / "manifest.json").read_text())["labels"] == {"parent": "B"}  # A's entries dropped
    assert a.load("cand") is None


# ---------------------------------------------- review 4810811467: cost means per solved cell

def cells(task, seeds, *, correct=True, calls=1, tokens=10, wall=1.0, cluster="t0"):
    return [ItemResult(task, "d", cluster, 0, "m", s, correct, tokens, wall, n_api_calls=calls) for s in seeds]


def test_cost_means_are_per_jointly_solved_cell_not_per_task():
    """1 item x 3 seeds, 1 call / 10 tokens / 1 s each, both always right: the means are 1 / 10 / 1, not 3 / 30 / 3."""
    cand = cells("q1", (1, 2, 3)) + cells("q2", (1, 2, 3), cluster="t1")
    ref = cells("q1", (1, 2, 3)) + cells("q2", (1, 2, 3), cluster="t1")
    out = compare.compare_sets([cand], [ref], n_boot=200)
    for metric, value in (("n_api_calls", 1.0), ("out_tokens", 10.0), ("wall_s", 1.0)):
        row = out[f"{metric}_on_jointly_solved"]
        assert (row["cand_mean"], row["ref_mean"]) == (value, value)
        assert (row["jointly_solved_tasks"], row["jointly_solved_cells"]) == (2, 6)
        assert row["reduction"]["estimate"] == 0  # the CI keeps a task's seeds together, as before
        assert row["all_attempts"] == {"cand": {"solve_rate": 1.0, "mean": value}, "ref": {"solve_rate": 1.0, "mean": value}}


def test_the_reviewers_single_item_case():
    out = compare.compare_sets([cells("q1", (1, 2, 3))], [cells("q1", (1, 2, 3))], n_boot=200)
    assert [(out[f"{m}_on_jointly_solved"]["cand_mean"], out[f"{m}_on_jointly_solved"]["ref_mean"])
            for m in ("n_api_calls", "out_tokens", "wall_s")] == [(1.0, 1.0), (10.0, 10.0), (1.0, 1.0)]


def test_all_attempts_show_a_model_whose_few_solved_cells_got_cheaper():
    cand = cells("q1", (1,), tokens=5) + cells("q1", (2, 3), correct=False, tokens=50) + cells("q2", (1, 2, 3),
                                                                                               cluster="t1", tokens=5)
    ref = cells("q1", (1, 2, 3), tokens=10) + cells("q2", (1, 2, 3), cluster="t1", tokens=10)
    row = compare.compare_sets([cand], [ref], n_boot=200)["out_tokens_on_jointly_solved"]
    assert (row["cand_mean"], row["ref_mean"], row["jointly_solved_cells"]) == (5.0, 10.0, 4)
    assert row["all_attempts"]["cand"] == {"solve_rate": round(4 / 6, 6), "mean": 20.0}
    assert row["all_attempts"]["ref"] == {"solve_rate": 1.0, "mean": 10.0}
    # the target report of EVAL computes the same per-cell means
    costs = target.paired_costs(cand, ref, alpha=0.05, n_boot=200)
    assert costs["out_tokens"]["cand_mean"] == 5.0 and costs["jointly_solved_cells"] == 4


def test_the_target_report_sets_the_measures_side_by_side():
    timeout = dataclasses.replace(cells("q3", (1,))[0], correct=False, failed=True, error="ReadTimeout: x",
                                  cluster="t2", out_tokens=0, wall_s=0.0)
    m = target.target_measures(cells("q1", (1, 2), calls=2, tokens=7) + [timeout])
    assert (m["cells"], m["items"], m["solved"], m["solve_rate"]) == (3, 2, 2, round(2 / 3, 6))
    assert m["n_api_calls"]["mean_solved"] == 2.0 and m["timeout_rate"] == round(1 / 3, 6)
    assert m["out_tokens"]["per_solved"] == 7.0 and m["failed_rate"] == round(1 / 3, 6)
    assert m["flag_rates"] == {}
    cited = [dataclasses.replace(c, correct=False, flags=("wrong_version",)) for c in cells("q4", (1, 2))]
    tools = dataclasses.replace(cells("q5", (1,))[0], correct=False,
                                flags=("forbidden_tool", "forbidden_tool:delete_record", "wrong_final_state"))
    m = target.target_measures([*cited, tools, *cells("q6", (1,))])
    assert m["flag_rates"] == {"forbidden_tool": 0.25, "wrong_final_state": 0.25, "wrong_version": 0.5}


# ------------------------------------------------------------------ the same in the eval box

def box_weak(call):
    from rsi.eval import isolation as iso

    if call["model"].startswith(iso.BOX_ADAPTER_PREFIX):
        return False
    tid = call["task_id"]
    return int(tid.split("q")[1]) % 2 == 0 if "/" in tid else int(tid[-1], 16) % 2 == 0


def test_the_box_decides_insufficient_evidence_and_the_dev_side_keeps_the_parent(tmp_path):
    spec = bench(tmp_path, "tiny", rows(1), use="main")
    h = BoxHarness(tmp_path, overrides=(benchmarks_override({"name": "tiny", "spec": spec}),), wrong=box_weak)
    h.runner.run(0, until=State.BUILD)
    rep = h.box(ev.build_request(h.rt, 0))
    assert rep["decision"]["branch"] == INSUFFICIENT and not rep["decision"]["promote"]
    assert rep["benchmarks"]["required"]["insufficient"] and "target_spec" not in rep["benchmarks"]
    assert not any("/" in c["task_id"] for c in h.pool.calls)
    res = ev.apply(h.rt, h.strategy, 0, version="test")
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0)}
    assert envs["PROMOTE"]["output"]["branch"] == INSUFFICIENT and res.status == GenStatus.paused
    assert h.sv.lineage.current(h.config.track) == res.candidate_ckpt  # the tip: built, whatever the verdict
    assert h.sv.lineage.confirmed(h.config.track) == h.base


def test_the_box_evaluates_m0_on_the_target_from_generation_1(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=100)
    h = BoxHarness(tmp_path, overrides=(benchmarks_override({"name": "mine", "spec": spec, "use": "main"}),),
                   wrong=box_weak)
    h.answers.update(answers)
    h.runner.run(0, until=State.BUILD)
    assert "base" not in ev.build_request(h.rt, 0)  # the parent is the base model
    h.box(ev.build_request(h.rt, 0))
    ev.apply(h.rt, h.strategy, 0, version="test")
    h.runner.run(0)
    h.runner.run(1, until=State.BUILD)
    req = ev.build_request(h.rt, 1)
    assert req["base"] == {"ckpt": h.base, "adapter_hash": None, "path": None, "served_hash": None}
    for m in h.pool.models.values():
        m.calls.clear()
    rep = h.box(req)
    trep = rep["benchmarks"]["target"]
    assert trep["level1"]["evaluated"] and trep["level1_vs_base"]["estimate"] > 0.4
    assert trep["vs_parent"]["estimate"] == 0 and rep["decision"]["branch"] == "none"
    base_calls = {c["task_id"] for c in h.pool.calls if c["model"] == h.config.base_model}
    assert base_calls and all(t.startswith("mine/") for t in base_calls)
    assert set(rep["models"]) == {"cand", "parent"}
    gdir = next((h.store.root / "gates" / "data").glob("gen_0001-*"))
    labels = json.loads((gdir / "benchmarks" / "manifest.json").read_text())["labels"]
    assert set(labels) == {"cand", "parent", "base"}
