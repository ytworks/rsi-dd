"""The owner's benchmarks in the generation loop (docs/BENCHMARKS.md): configuration and process
start, ANALYZE (steer role, diagnostic set), PROPOSE (hint to every family, opt-in style
references), STUDENT (tool-call cap), EVAL / PROMOTE in the default mode (gate role by `use`),
gate uniqueness across generations and the Track B call site. Fake model, invented benchmark;
nothing here talks to a real model."""
import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from rsi.eval.benchmarks import plugins, target
from rsi.eval.harness import ItemResult
from rsi.eval.isolation import result_config
from rsi.orchestrator.config import ConfigError, load_config
from rsi.orchestrator.stages import (
    AnalyzeInput,
    EvalInput,
    ProposeInput,
    State,
    StudentInput,
)
from rsi.orchestrator.state_machine import GenStatus, read_envelope
from rsi.pipeline import analyze as an
from rsi.pipeline import evaluate as ev
from rsi.pipeline import runtime as runtime_mod
from rsi.pipeline.propose import Propose
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import (
    DEFAULT_TOOL_CALLS,
    Runtime,
    tool_call_cap,
    with_tool_calls,
)
from rsi.pipeline.testing import (
    N_FIRST,
    BoxHarness,
    benchmarks_override,
    make_ctx,
    proposal_text,
    write_benchmark,
)
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Task,
    Track,
    content_hash,
    derive_seed,
)

REPO = Path(__file__).resolve().parents[2]
TARGET_HINT = "On held-out tasks of the kind the solver is meant to get better at"


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    yield
    plugins.reset()


def roles_of(name: str) -> dict[str, str]:
    return {it.item_id: it.role for it in plugins.load_items(name)}


def harness(tmp_path, *entries, overrides=(), **kw) -> BoxHarness:
    over = [benchmarks_override(*entries)] if entries else []
    return BoxHarness(tmp_path, isolated=False, overrides=(*over, *overrides), **kw)


# ------------------------------------------------------------------ configuration

def old_hash(cfg) -> str:
    """`RunConfig.result_hash` as it was before the benchmark settings existed."""
    d = cfg.model_dump(mode="json", include={"track", "base_model", "inference", "gate", "promotion"})
    if cfg.roles.overridden():
        d["roles"] = cfg.roles.overridden()
    return content_hash(d)


def test_without_benchmarks_the_pinned_hash_and_the_box_copy_are_what_they_were(tmp_path):
    cfg, _ = load_config(REPO / "configs" / "base.yaml")
    assert cfg.benchmarks == () and cfg.optional_result_fields() == {}
    assert cfg.result_hash() == old_hash(cfg)
    assert set(result_config(cfg)) == {"track", "base_model", "inference", "gate", "promotion", "eval"}


def test_benchmark_keys_are_strict_and_part_of_the_hash_only_when_set(tmp_path):
    spec, _ = write_benchmark(tmp_path, "mine", use="veto")
    base = REPO / "configs" / "base.yaml"
    entry = {"name": "mine", "spec": str(spec), "use": "main", "roles": {"steer": 0.4, "gate": 0.4, "sealed": 0.2}}
    cfg, _ = load_config(derive(base, tmp_path / "a", [benchmarks_override(entry)]))
    assert cfg.result_hash() != old_hash(cfg) and result_config(cfg)["benchmarks"] == [
        {**entry, "roles": {"steer": 0.4, "gate": 0.4, "sealed": 0.2, "after": None, "after_role": "sealed"}}]
    assert cfg.benchmark_entries()[0]["use"] == "main"
    # the evaluation settings alone (no benchmark) are part of the hash when they differ from the defaults
    tuned, _ = load_config(derive(base, tmp_path / "b", ["benchmark_eval.gate.max_requests=10"]))
    assert tuned.result_hash() != old_hash(tuned) and "benchmark_eval" in result_config(tuned)
    for bad, words in (([benchmarks_override({"name": "mine", "colour": "red"})], "colour"),
                       ([benchmarks_override({"name": "mine", "use": "sometimes"})], "use"),
                       ([benchmarks_override({"name": "Mine"})], "benchmark name"),
                       ([benchmarks_override({"name": "mine"}, {"name": "mine"})], "listed twice"),
                       ([benchmarks_override({"name": "mine", "roles": {"steer": 0.5, "gate": 0.6, "sealed": 0}})],
                        "must be 1"),
                       (["benchmark_eval.steer.max_requests=0"], "max_requests"),
                       (["diagnostic.size=3"], "size"), (["tool_use.max_tool_calls=0"], "max_tool_calls")):
        with pytest.raises((ConfigError, SystemExit), match=words):
            derive(base, tmp_path / "bad", bad)


def test_relative_paths_are_resolved_against_the_config_file(tmp_path):
    spec, _ = write_benchmark(tmp_path / "conf", "mine")
    conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [])
    data = yaml.safe_load(conf.read_text())
    data["benchmarks"] = [{"name": "mine", "spec": "src_mine/mine.yaml"}]
    data["benchmark_plugins"] = ["plugins/extra.py", "some.module"]
    conf.write_text(yaml.safe_dump(data))
    cfg, _ = load_config(conf)
    assert cfg.benchmarks[0].spec == str(spec)
    assert cfg.benchmark_plugins == (str(tmp_path / "conf" / "plugins" / "extra.py"), "some.module")


def test_the_runtime_registers_the_configured_benchmarks_once_per_process(tmp_path):
    spec, _ = write_benchmark(tmp_path, "mine", use="veto")
    h = harness(tmp_path, {"name": "mine", "spec": spec, "use": "main"})
    assert h.rt.benchmark_names == ("mine",) and plugins.is_user("mine") and plugins.policy("mine").use == "main"
    again = Runtime.from_services(h.sv, urls=("http://fake/v1",))  # a second stage process: nothing changes
    assert again.benchmark_names == ("mine",) and plugins.user_benchmarks() == ["mine"]
    plugins.reset()
    bad = load_config(derive(REPO / "configs" / "base.yaml", tmp_path / "bad", [
        benchmarks_override({"name": "never-installed"})]))[0]
    with pytest.raises(ConfigError, match="never-installed"):
        Runtime.from_services(h.sv.__class__(bad, h.sv.registry, h.sv.artifacts, h.sv.strategies, h.sv.lineage))


# ------------------------------------------------------------------------ ANALYZE

def answering(answers: dict[str, str], *, wrong=lambda call: False, record: list | None = None):
    """AZR proposals get the fake programs (accepted), other families' proposals a useless reply."""
    def answer(call):
        if record is not None:
            record.append(call)
        tid = call["task_id"]
        if tid.startswith("propose-g"):
            return proposal_text(int(tid.rsplit("-", 1)[1]) % N_FIRST)
        if tid.startswith("propose-"):
            return "no idea"
        if tid not in answers:
            raise AssertionError(f"unexpected request {tid}")
        return "no idea" if wrong(call) else answers[tid]
    return answer


def analyze_ctx(h, gen=0, key=""):
    return make_ctx(h.root, State.ANALYZE, gen=gen, key=key, parent=h.base, strategy_id=h.sv.strategies.put(h.strategy))


def test_analyze_steers_by_the_weak_areas_of_the_steer_role_and_asks_nothing_else(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=400)  # about 120 steer items
    h = harness(tmp_path, {"name": "mine", "spec": spec}, overrides=("benchmark_eval.steer.items=60",))
    calls: list = []
    h.pool.answer = answering(answers, record=calls, wrong=lambda c: int(c["task_id"].split("q")[1]) % 3 == 1)
    ctx = analyze_ctx(h)
    out = an.Analyze(h.rt)(ctx, AnalyzeInput(prev_gen=None))
    profile = h.rt.get_json(out.profile_ref)
    roles = roles_of("mine")
    asked = [c["task_id"] for c in calls]
    assert len(asked) == 60 and {roles[t] for t in asked} == {"steer"}  # never a gate or sealed item
    assert profile["target"]["weak"]["domains"] == ["geometry"] and TARGET_HINT in profile["hint"]
    assert profile["target"]["sample"] == {"ckpt": h.base, "items": {"mine": 60}, "seeds_per_item": 1, "skipped": {}}
    assert "geometry (0.00)" in profile["hint"] and not any(t.split("/")[1] in profile["hint"].split() for t in asked)
    assert not any(a.task_id.startswith("mine/") for a in h.rt.registry.iter_records(Attempt, 0))  # not stored
    assert all(c["config"] == h.rt.standard for c in calls)
    # a rerun of the stage asks nothing again; another generation draws another sample
    an.Analyze(h.rt)(ctx, AnalyzeInput(prev_gen=None))
    assert len(calls) == 60
    plan1 = an.steer_plan(h.rt, 1)
    assert {it.item_id for it in plan1.all_items} != set(asked) and len(plan1.all_items) == 60


def test_the_steer_sample_is_thinned_to_the_request_budget_and_bundled_benchmarks_are_skipped(tmp_path):
    a, _ = write_benchmark(tmp_path, "alpha", n=200)
    b, _ = write_benchmark(tmp_path, "beta", n=200)
    h = harness(tmp_path, {"name": "alpha", "spec": a}, {"name": "beta", "spec": b}, {"name": "aime_2025"},
                overrides=("benchmark_eval.steer.items=40", "benchmark_eval.steer.seeds_per_item=2",
                           "benchmark_eval.steer.max_requests=80"))
    plan = an.steer_plan(h.rt, 0)
    assert {n: len(v) for n, v in plan.items.items()} == {"alpha": 20, "beta": 20} and len(plan.seeds) == 2
    assert plan.skipped == {"aime_2025": "a bundled benchmark has no steer role"}


def test_the_diagnostic_set_is_evaluated_and_merged_when_enabled(tmp_path):
    h = harness(tmp_path, overrides=("diagnostic.enabled=true", "diagnostic.items_per_template=1"))
    tasks = an.diagnostic_tasks(h.rt, 0)
    answers = {t.task_id: f"so\n{t.verifier_spec['answer']}" for t in tasks}
    calls: list = []
    h.pool.answer = answering(answers, record=calls, wrong=lambda c: answers[c["task_id"]] and
                              next(t for t in tasks if t.task_id == c["task_id"]).domain == "number_theory")
    profile = h.rt.get_json(an.Analyze(h.rt)(analyze_ctx(h), AnalyzeInput(prev_gen=None)).profile_ref)
    diag = profile["diagnostic"]
    assert {c["task_id"] for c in calls} == {t.task_id for t in tasks} and all(t.startswith("diag-") for t in answers)
    assert diag["by_domain"]["number_theory"]["pass_rate"] == 0.0 and diag["overall"]["n_tasks"] == len(tasks)
    assert "diagnostic problems" in profile["hint"] and "target" not in profile
    assert an.diagnostic_tasks(h.rt, 1)[0].task_id != tasks[0].task_id  # drawn anew every generation


def test_without_benchmarks_or_diagnostics_analyze_asks_no_model(tmp_path):
    h = harness(tmp_path)
    h.pool.answer = answering({})
    profile = h.rt.get_json(an.Analyze(h.rt)(analyze_ctx(h), AnalyzeInput(prev_gen=None)).profile_ref)
    assert h.pool.calls == [] and "target" not in profile and "diagnostic" not in profile
    assert profile == {**an.build_profile(h.rt, 0, None, h.strategy)}


def test_a_benchmark_whose_data_cannot_be_read_stops_analyze_with_the_reason(tmp_path, monkeypatch):
    spec, _ = write_benchmark(tmp_path, "mine")
    h = harness(tmp_path, {"name": "mine", "spec": spec})
    monkeypatch.setattr(target, "steer_items", lambda name, root=None: (_ for _ in ()).throw(PermissionError(13, "x")))
    with pytest.raises(NotImplementedError, match="steer evaluation inside the eval box"):
        an.steer_plan(h.rt, 0)


# ------------------------------------------------------------------------ PROPOSE

FAMILIES = "strategy.curriculum.params={families: {azr: 1, math_sympy: 1, logic_z3: 1, bugfix: 1, tool_use: 1, " \
           "lean: 1}, n_proposals: 12}"


def propose_round(h, answers):
    calls: list = []
    h.pool.answer = answering(answers, record=calls)
    sid = h.sv.strategies.put(h.strategy)
    prof = an.Analyze(h.rt)(analyze_ctx(h), AnalyzeInput(prev_gen=None))
    ctx = make_ctx(h.root, State.PROPOSE, parent=h.base, strategy_id=sid, key="round=0")
    out = Propose(h.rt)(ctx, ProposeInput(profile_ref=prof.profile_ref, n_tasks=12, difficulty=0.5, relaxed=False,
                                          round=0))
    return [c for c in calls if c["task_id"].startswith("propose-")], h.rt.get_json(out.task_set_ref)


def test_the_target_hint_reaches_every_family_and_no_benchmark_text_by_default(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=120)
    h = harness(tmp_path, {"name": "mine", "spec": spec}, overrides=(FAMILIES, "benchmark_eval.steer.items=30"))
    proposals, task_set = propose_round(h, answers)
    families = {c["task_id"].split("-")[1] if not c["task_id"].startswith("propose-g") else "azr" for c in proposals}
    assert "azr" in families and len(families) >= 3  # families that cannot work here make no call
    assert all(TARGET_HINT in c["prompt"] for c in proposals)
    assert not any("Style example" in c["prompt"] or "[mine]" in c["prompt"] for c in proposals)
    assert "style_references" not in task_set


def test_style_references_are_opt_in_shown_to_every_family_and_never_kept_for_training(tmp_path):
    spec, answers = write_benchmark(tmp_path, "mine", n=120, allow_style_references=True)
    h = harness(tmp_path, {"name": "mine", "spec": spec},
                overrides=(FAMILIES, "benchmark_eval.steer.items=30", "benchmark_eval.style_references=2"))
    proposals, task_set = propose_round(h, answers)
    roles = roles_of("mine")
    shown = {line.split("[mine] ")[1].split(":")[0] for c in proposals for line in c["prompt"].splitlines()
             if "[mine] Exercise" in line}
    assert len(shown) == 2 and all(roles[f"mine/q{s.split()[1]}"] == "steer" for s in shown)
    assert all("Style example 2:" in c["prompt"] and "Answer: 9" not in c["prompt"] for c in proposals)
    assert task_set["style_references"] == {"mine": 2}
    kept = json.dumps(h.rt.get_json(task_set["prompts_ref"]))
    assert task_set["n_accepted"] > 0 and "You are writing practice problems" in kept  # AZR prompts are kept ...
    assert "[mine]" not in kept and "Style example" not in kept  # ... without the style block
    # switched off in the run configuration, the same benchmark shows nothing
    plugins.reset()
    h2 = harness(tmp_path / "off", {"name": "mine", "spec": spec, "allow_style_references": False},
                 overrides=(FAMILIES, "benchmark_eval.steer.items=30"))
    proposals2, _ = propose_round(h2, answers)
    assert not any("Style example" in c["prompt"] for c in proposals2)


# ------------------------------------------------------------------------ STUDENT

def test_tool_use_tasks_get_a_tool_call_cap_and_other_tasks_keep_the_standard_config(tmp_path, monkeypatch):
    h = harness(tmp_path)
    std = h.rt.standard
    assert std.max_tool_calls == 0 and tool_call_cap(h.config) == DEFAULT_TOOL_CALLS
    tool = Task(task_id="t-tool", gen=0, domain="tools", kind="tool_use", prompt="p", verifier_spec={"type": "x"},
                proposer_ckpt="c", seed=0)
    azr = tool.model_copy(update={"task_id": "t-azr", "kind": "deduction"})
    assert with_tool_calls(h.rt, tool, std).max_tool_calls == DEFAULT_TOOL_CALLS
    assert with_tool_calls(h.rt, azr, std) is std
    assert with_tool_calls(h.rt, tool, std.model_copy(update={"max_tool_calls": 3})).max_tool_calls == 3
    h5 = harness(tmp_path / "five", overrides=("tool_use.max_tool_calls=5",))
    assert with_tool_calls(h5.rt, tool, std).max_tool_calls == 5 and h5.config.result_hash() != h.config.result_hash()

    seen: dict[str, InferenceConfig] = {}

    async def fake_attempt(rt, ctx, client, task, *, config, seed, ckpt, role, level, messages=None):
        seen[task.task_id] = config
        raise RuntimeError("no server in this test")

    from rsi.pipeline import student as student_mod

    monkeypatch.setattr(student_mod, "family_attempt", fake_attempt)
    for t in (tool, azr):
        h.rt.registry.put(t)
    sid = h.sv.strategies.put(h.strategy)
    ts = h.rt.put_json(make_ctx(h.root, State.PROPOSE, parent=h.base, strategy_id=sid), "ts.json",
                       {"task_ids": ["t-tool", "t-azr"]})
    ctx = make_ctx(h.root, State.STUDENT, parent=h.base, strategy_id=sid)
    with pytest.raises(Exception, match="student requests failed"):
        student_mod.Student(h.rt)(ctx, StudentInput(task_set_ref=ts, n_attempts=1, inference=std))
    assert seen["t-tool"].max_tool_calls == DEFAULT_TOOL_CALLS and seen["t-azr"] == std


# ------------------------------------------------------------- EVAL, default mode

def gate_answers(h, built) -> None:
    served = h.sv.lineage.checkpoint(built.candidate_ckpt).served_hash
    for t in ev.gate_tasks(derive_seed(0, "EVAL", "gate", served), 4):
        h.answers[t.task_id] = t.verifier_spec["answer"]


def eval_outputs(h, gen=0):
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(gen)}
    return envs, h.rt.get_json(envs["EVAL"]["output"]["report_ref"])


def three_benchmarks(tmp_path):
    out, answers = [], {}
    for name, use in (("mine", "main"), ("vet", "veto"), ("rep", "report")):
        spec, a = write_benchmark(tmp_path, name, n=120)
        out.append({"name": name, "spec": spec, "use": use})
        answers |= a
    return out, answers


def test_the_gate_role_counts_by_use_main_evidence_veto_and_report(tmp_path):
    entries, answers = three_benchmarks(tmp_path)

    def wrong(call):  # the base model misses gate tasks and half of the benchmark items; adapters miss nothing
        if call["model"].startswith("rsi-"):
            return False
        tid = call["task_id"]
        return int(tid[-1], 16) % 2 == 0 if "/" not in tid else int(tid.split("q")[1]) % 2 == 0

    h = harness(tmp_path, *entries, wrong=wrong)
    h.answers.update(answers)
    built = h.runner.run(0, until=State.BUILD)
    gate_answers(h, built)
    res = h.runner.run(0)
    envs, report = eval_outputs(h)
    bench = report["benchmarks"]
    roles = {n: roles_of(n) for n in ("mine", "vet", "rep")}
    asked = {c["task_id"] for c in h.pool.calls if "/" in c["task_id"]}
    assert asked == {i for n in roles for i, r in roles[n].items() if r == "gate"}  # gate role only, all of it
    assert bench["items"] == {n: sum(r == "gate" for r in roles[n].values()) for n in roles}
    assert bench["use"] == {"main": ["mine"], "veto": ["vet"], "report": ["rep"]}
    assert bench["main"]["estimate"] > 0.4 and bench["veto"]["upper"] > 0 and set(bench["aggregates"]) == {
        "candidate", "parent"}
    cand = [ItemResult(**json.loads(x)) for x in h.rt.artifacts.get_bytes(
        envs["EVAL"]["output"]["cand_results_ref"]).decode().splitlines()]
    assert {r.domain for r in cand if r.domain.startswith("target:")} == {"target:mine"}  # main only
    assert len(cand) == report["models"]["cand"]["n"] + 2 * bench["items"]["mine"]
    decision = h.rt.get_json(envs["PROMOTE"]["output"]["decision_ref"])
    checks = {c["name"]: c for c in decision["checks"]}
    assert checks["domain.target:mine"]["passed"] and checks["public_veto"]["bound"] == bench["public_bench"]["upper"]
    assert h.rt.get_json(envs["EVAL"]["output"]["public_bench_ref"]) == bench["veto"]
    assert res.status == GenStatus.promoted
    assert not any(n in json.dumps(report) for n in ("[mine]", "900000", "quarry"))  # aggregates only


def test_a_configured_veto_benchmark_can_stop_a_candidate_that_wins_everything_else(tmp_path):
    entries, answers = three_benchmarks(tmp_path)

    def wrong(call):
        tid = call["task_id"]
        if call["model"].startswith("rsi-"):
            return tid.startswith("vet/")  # the candidate forgot the veto benchmark
        if tid.startswith("mine/"):  # and won the designated target
            return int(tid.split("q")[1]) % 2 == 0
        return "/" not in tid and int(tid[-1], 16) % 2 == 0

    h = harness(tmp_path, *entries, wrong=wrong)
    h.answers.update(answers)
    gate_answers(h, h.runner.run(0, until=State.BUILD))
    res = h.runner.run(0)
    envs, report = eval_outputs(h)
    decision = h.rt.get_json(envs["PROMOTE"]["output"]["decision_ref"])
    veto = next(c for c in decision["checks"] if c["name"] == "public_veto")
    assert report["benchmarks"]["veto"]["upper"] < 0 and not veto["passed"] and res.status == GenStatus.rejected
    assert decision["branch"] == "main"  # it won the gate; the veto alone stopped it


def test_the_bundled_veto_leaves_configured_benchmarks_to_their_gate_role(tmp_path, monkeypatch):
    assert ev.bundled_veto_names((), None) is None and ev.bundled_veto_names((), ["aime_2025"]) == ["aime_2025"]
    spec, _ = write_benchmark(tmp_path, "mine")
    h = harness(tmp_path, {"name": "mine", "spec": spec}, {"name": "aime_2025", "use": "report"},
                {"name": "gpqa_diamond", "use": "veto"})
    names = ev.bundled_veto_names(h.rt.benchmark_names, None)
    assert "aime_2025" not in names and "gpqa_diamond" not in names and "mine" not in names and "aime_2024" in names
    assert ev.bundled_veto_names(h.rt.benchmark_names, ["aime_2025"]) == []
    plan = ev.bench_gate_plan(h.rt.benchmark_names, gen=0, seeds_per_item=1, max_requests=10_000, n_models=2)
    assert plan.skipped == {"aime_2025": "not fetched", "gpqa_diamond": "not fetched"} and list(plan.items) == ["mine"]
    small = ev.bench_gate_plan(["mine"], gen=0, seeds_per_item=2, max_requests=40, n_models=2)
    assert 0 < len(small.all_items) <= 10 and small.available_requests > 40
    assert {it.item_id for it in small.all_items} == {it.item_id for it in ev.bench_gate_plan(
        ["mine"], gen=5, seeds_per_item=2, max_requests=40, n_models=2).all_items}  # the same subset every time
    plugins.unregister("mine")
    spec_missing, _ = write_benchmark(tmp_path / "gone", "gone")
    plugins.register_spec(spec_missing)
    (spec_missing.parent / "items.jsonl").unlink()
    with pytest.raises(ev.BenchGateError, match="data is missing"):
        ev.bench_gate_plan(["gone"], gen=0, seeds_per_item=1, max_requests=100, n_models=2)


# ------------------------------------------------------------------ gate uniqueness

def test_a_gate_leaves_out_earlier_gates_and_keeps_its_size_and_mix():
    seed = 123
    base = ev.gate_tasks(seed, 6)
    fresh, info = ev.fresh_gate(seed, 6)
    assert [t.task_id for t in fresh] == [t.task_id for t in base] and info["excluded"] == 0
    drop = {ev.prompt_hash(t.prompt) for t in base[::7]}
    fresh, info = ev.fresh_gate(seed, 6, drop)
    assert len(fresh) == len(base) and info == {"n_tasks": len(base), "excluded": len(drop),
                                                 "replaced": len(drop), "kept": 0}
    assert not {ev.prompt_hash(t.prompt) for t in fresh} & drop and len({t.task_id for t in fresh}) == len(fresh)
    for old, new in zip(base, fresh):  # same template and difficulty level in every place
        assert (new.kind, new.verifier_spec["difficulty"]) == (old.kind, old.verifier_spec["difficulty"])
        assert new.task_id == old.task_id or ev.prompt_hash(old.prompt) in drop


def test_the_default_mode_ledger_is_kept_per_generation_and_rebuilt_for_older_runs(tmp_path):
    h = harness(tmp_path)
    built = h.runner.run(0, until=State.BUILD)
    gate_answers(h, built)
    h.runner.run(0)
    ledger = ev.gate_ledger_dir(h.root) / "gen_0000.json"
    first = json.loads(ledger.read_text())["gates"]
    served = h.sv.lineage.checkpoint(built.candidate_ckpt).served_hash
    tasks0 = ev.gate_tasks(derive_seed(0, "EVAL", "gate", served), 4)
    assert len(first) == 1 and set(first[0]["prompt_hashes"]) == {ev.prompt_hash(t.prompt) for t in tasks0}
    ledger.unlink()  # a run from before the ledger existed: rebuilt from what its EVAL recorded
    assert ev.earlier_gate_prompts(h.rt, 1) == set(first[0]["prompt_hashes"]) and ledger.is_file()
    # generation 1's gate leaves those problems out (forced here: its gate is the same draw)
    seed1 = derive_seed(0, "EVAL", "gate", served)
    tasks1, info = ev.fresh_gate(seed1, 4, ev.earlier_gate_prompts(h.rt, 1))
    assert info["excluded"] == len(tasks0) and not {t.task_id for t in tasks1} & {t.task_id for t in tasks0}


def test_track_b_eval_leaves_the_teacher_pass_results_for_promote(tmp_path, monkeypatch):
    from rsi.pipeline import trackb

    h = harness(tmp_path)
    built = h.runner.run(0, until=State.BUILD)
    gate_answers(h, built)
    ck = h.sv.lineage.checkpoint(built.candidate_ckpt)
    seen = {}

    def fake(rt, ctx, inp, tasks, *, cand_results_ref):
        seen.update(n=len(tasks), ref=cand_results_ref, track=ctx.track)
        return {"passes": 3, "required": True}

    monkeypatch.setattr(trackb, "eval_teacher_passes", fake)
    sid = h.sv.strategies.put(h.strategy)
    inp = EvalInput(ckpt_id=built.candidate_ckpt, served_hash=ck.served_hash, served_path="x", parent_ckpt=h.base,
                    best_ancestor_ckpt=None, gate_seed=derive_seed(0, "EVAL", "gate", ck.served_hash),
                    inference_seeds=(1, 2), items_per_domain=4, inference=h.rt.standard)
    for track in (Track.a, Track.b):
        ctx = make_ctx(h.root, State.EVAL, parent=h.base, strategy_id=sid, input_hash=f"h-{track.value}")
        ctx = dataclasses.replace(ctx, track=track)
        out = ev.Evaluate(h.rt)(ctx, inp)
        report = h.rt.get_json(out.report_ref)
        if track == Track.a:
            assert "track_b" not in report and not seen
    assert report["track_b"] == {"passes": 3, "required": True}
    assert seen == {"n": out.n_items, "ref": out.cand_results_ref, "track": Track.b}


def test_runtime_does_not_import_benchmarks_without_configuration(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(plugins, "load_configured", lambda *a, **k: called.append(a) or [])
    h = harness(tmp_path)
    assert h.rt.benchmark_names == () and called == [] and runtime_mod.load_benchmarks(h.config) == ()
