"""A domain's evaluation package as the designated target benchmark (rsi.domain.bench; dev instruction
1/2 step 5): the operator's items become tasks of the profile's family, scored by its scorer, with the
scorer's flags on every result; the profile's required suite; the eval box's copy without the profile
file; registration from a run configuration."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml

from rsi.curriculum.families.testing import ScriptedClient, tool_call
from rsi.domain import bench, data
from rsi.domain.profile import load_profile
from rsi.eval.benchmarks import plugins, target
from rsi.eval.benchmarks.runner import run_bench
from rsi.store.schemas import InferenceConfig

REPO = Path(__file__).resolve().parents[2]
STD = InferenceConfig(reasoning_effort=0.7, max_tokens=4000)


def copy_profile(tmp_path: Path, pid: str) -> Path:
    src = tmp_path / "prof"
    shutil.copytree(REPO / "configs" / "domains" / pid, src / pid)
    shutil.copy(REPO / "configs" / "domains" / f"{pid}.yaml", src / f"{pid}.yaml")
    return src / f"{pid}.yaml"


def package(tmp_path: Path, pid: str, path: Path | None = None):
    profile = load_profile(path or pid)
    manifest = data.import_domain(profile, tmp_path / "data")
    return profile, bench.local_package_dir(tmp_path / "data", pid, manifest.data_version)


@pytest.fixture(autouse=True)
def clean():
    yield
    for b in bench.registered_all():
        bench.forget(b.name)


def cite(spec: dict) -> str:
    """The reference answer of a doc_qa evaluation task in the profile's answer contract."""
    if not spec["answerable"]:
        return "回答: 保留"
    ref = spec["reference"]
    quote = spec["document"][slice(*ref["span"])]
    return f"回答: {ref['value']} | 出典: {ref['source_id']} 第{ref['source_version']}版 | 根拠: 「{quote}」"


def test_every_operator_question_becomes_a_doc_qa_task_its_reference_answer_passes(tmp_path):
    profile, d = package(tmp_path, "ja_procedures")
    built = bench.build(profile, d)
    assert built.dropped == {} and len(built.items) == 6
    assert set(built.per_role()) <= {"gate", "sealed"}
    for it in built.items:
        spec = it.payload.verifier_spec
        assert spec["scorer"] == "doc_grounded" and spec["variant"] == "operator"
        assert it.cluster.startswith("faq_eval:") and it.meta["skill"] in {s.id for s in profile.skills}
        assert bench._score(it, [bench._Text(cite(spec))]).correct, it.item_id
    abstain = next(it for it in built.items if it.meta["skill"] == "abstain")
    assert abstain.payload.verifier_spec["answerable"] is False
    sc = bench._score(abstain, [bench._Text("回答: 14日以内 | 出典: proc-006 第1版 | 根拠: 「入館証」")])
    assert not sc.correct and sc.flags == ("should_abstain",)


def test_a_wrong_version_is_flagged_on_the_result(tmp_path):
    profile, d = package(tmp_path, "ja_procedures")
    name = bench.register(profile, d).name
    item = next(it for it in plugins.load_items(name) if it.meta["skill"] == "deadline"
                and it.payload.verifier_spec["reference"]["source_version"] == "2")
    spec = item.payload.verifier_spec
    wrong = cite(spec).replace("第2版", "第1版")
    import asyncio

    res = asyncio.run(run_bench(ScriptedClient(lambda call: wrong), [item], STD, [7], "ck"))
    assert not res[0].result.correct and res[0].result.flags == ("wrong_version",)
    ok = asyncio.run(run_bench(ScriptedClient(lambda call: cite(spec)), [item], STD, [7], "ck"))
    assert ok[0].result.correct and ok[0].result.flags == ()


def test_a_procedure_case_is_an_episode_with_tools_scored_on_its_trace_and_final_state(tmp_path):
    profile, d = package(tmp_path, "struct_convert")
    name = bench.register(profile, d).name
    items = {it.item_id.split("/", 1)[1]: it for it in plugins.load_items(name)}
    rows = {json.loads(line)["id"]: json.loads(line) for line in
            (REPO / "configs/domains/struct_convert/data/eval_cases.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()}
    item = items["eval_cases/e02"] if "eval_cases/e02" in items else next(
        it for k, it in items.items() if k.endswith("e02"))
    proc = item.payload.verifier_spec["procedure"]
    assert item.meta["tools"] and proc["min_calls"] == 6 and proc["forbidden"] == ["delete_record"]
    assert proc["required_sequence"] == ["lookup_code", "validate_record", "put_record", "commit"]
    history = rows["e02"]["tool_history"]
    answer = "```json\n" + json.dumps(rows["e02"]["answer"], ensure_ascii=False) + "\n```"

    def script(calls):
        return [{"tool_calls": [tool_call(c["name"], f"c{i}", **c["arguments"]) for i, c in enumerate(calls)]},
                answer]

    import asyncio

    good = ScriptedClient(script(history))
    res = asyncio.run(run_bench(good, [item], STD, [3], "ck"))  # STD allows no tool calls: the cap is raised
    assert good.calls[0]["tools"] and res[0].result.correct, res[0].result
    assert res[0].result.n_tool_calls == 6 and res[0].result.n_api_calls == 2
    skipped = [c for c in history if c["name"] != "validate_record"]
    bad = asyncio.run(run_bench(ScriptedClient(script(skipped)), [item], STD, [3], "ck"))
    assert not bad[0].result.correct and "missing_required_call" in bad[0].result.flags
    plain = next(it for it in items.values() if not it.meta["tools"])
    assert plain.payload.verifier_spec["procedure"] is None and "D001" in plain.prompt  # codes shown


def test_the_profile_gives_the_required_suite(tmp_path):
    profile, d = package(tmp_path, "ja_procedures")
    built = bench.register(profile, d)
    (suite,) = bench.required_suites(built)
    assert suite["benchmarks"] == [built.name] and suite["min_clusters"] == 20
    assert {s["name"]: s["min_items"] for s in suite["skills"]} == {"lookup_step": 50, "deadline": 50, "abstain": 30}
    req = target.required_suites([suite], [built.name])
    plan_items = {built.name: target.gate_items(built.name)}
    res = target.reserve(plan_items, req, floor_items=2, floor_clusters=2)
    assert res.insufficient  # the sample data is far below the profile's minimum: insufficient evidence


def test_tool_retention_is_evaluated_and_is_not_main_evidence(tmp_path):
    import asyncio

    from rsi.orchestrator.config import load_config
    from rsi.pipeline import evaluate as ev
    from rsi.pipeline.runconfig import derive

    profile, d = package(tmp_path, "struct_convert")
    name = bench.register(profile, d).name
    cfg, _ = load_config(derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [
        "domain=struct_convert", "gate.items_per_domain=1", "gate.seeds_per_item=1",
        "benchmark_eval.gate.required=[{name: small, benchmarks: [domain-struct_convert]}]"]),
        str(tmp_path / "data"))
    plan = ev.gate_bench_plan(cfg, [name], gen=0, n_models=2, base_extra=False, gate_seed=7)
    assert not plan.insufficient and plan.episodes["tool_use"]
    solvers = {label: ScriptedClient(lambda _: "wrong") for label in ("cand", "parent")}
    rows = asyncio.run(ev.bench_gate_run(solvers, {x: x for x in solvers}, plan, STD,
                                         load=lambda _: None, save=lambda *_: None))
    merged, _, _, spec = ev.bench_decision_inputs({x: [] for x in solvers}, rows, plan,
                                                  cfg.promotion.resolve(), main_by="benchmark")
    assert spec.retain["multiturn:tool_use"] == 2.0
    for rs in merged.values():
        assert sum(r.domain == "retain:multiturn:tool_use" for r in rs) == len(plan.episodes["tool_use"])
        assert sum(r.domain.startswith("target:") for r in rs) == len(plan.all_items)


def test_a_mirror_is_not_independent_evidence(tmp_path):
    profile = load_profile("ja_procedures")
    mirror = profile.source("faq_eval").model_copy(update={"id": "mirror"})
    for p in (profile, profile.model_copy(update={"sources": (*profile.sources, mirror)})):
        m = data.import_domain(p, tmp_path / "data")
        built = bench.register(p, bench.local_package_dir(tmp_path / "data", p.id, m.data_version))
        gate = [it for it in built.items if it.role == "gate"]
        assert m.data["gate_evidence"]["groups"] == len({it.cluster for it in gate})
        if p is profile:
            expected = (m.data["gate_evidence"], [(it.item_id, it.cluster) for it in built.items])
        else:
            assert (m.data["gate_evidence"], [(it.item_id, it.cluster) for it in built.items]) == expected


@pytest.mark.parametrize("protect", [False, True])
def test_only_steer_skills_reach_the_next_curriculum(tmp_path, monkeypatch, protect):
    import asyncio
    from types import SimpleNamespace

    from rsi.orchestrator.config import load_config
    from rsi.pipeline import analyze as an
    from rsi.pipeline import evaluate as ev
    from rsi.pipeline.runconfig import derive
    from rsi.pipeline.runtime import load_benchmarks

    path = copy_profile(tmp_path, "ja_procedures")
    definition = yaml.safe_load(path.read_text())
    definition["protect_steer"] = protect
    definition["sources"][1]["roles"] = ["steer"]
    definition["splits"].pop("time_cutoff")
    path.write_text(yaml.safe_dump(definition, allow_unicode=True))
    profile, directory = package(tmp_path, "ja_procedures", path)
    # The source files may only be mounted in the import environment.
    (profile.dir / "data").rename(tmp_path / "unmounted-sources")
    cfg, strategy = load_config(derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [
        f"domain={path}", f"data_root={tmp_path / 'data'}", "eval.isolation.enabled=true", "gate.items_per_domain=1",
        "strategy.curriculum.params.n_proposals=100"]), str(tmp_path / "data"))
    m = data.require_data(profile, tmp_path / "data")
    names = load_benchmarks(cfg)
    ctx = SimpleNamespace(gen=1, work_dir=tmp_path)
    rt = SimpleNamespace(config=cfg, domain=lambda: (profile, m), benchmark_names=names,
                         role_ckpt=lambda *_: "cand", strategy=lambda *_: strategy)
    table = {sk.id: {"p_s": 1, "selected": 30, "tasks": 40} for sk in profile.skills}
    result = {"state": {"source_gen": 0}, "domain_skills": table, "skill_quotas": {}}
    assert not an.skill_quotas(profile, table, strategy)
    if protect:
        assert not names
        with pytest.raises(data.RoleViolation):
            data.materials(profile, m, "steer")
        built = bench.register(bench.profile_from_package(directory), directory)
        assert len(target.steer_items(built.name)) == 6
        plan = ev.gate_bench_plan(cfg, [built.name], gen=0, n_models=2, base_extra=False, in_box=True)
        assert not plan.all_items and len(plan.steer) == 6
        solvers = {label: ScriptedClient(lambda _: "wrong") for label in ("cand", "parent")}
        rows = asyncio.run(ev.bench_gate_run(solvers, {x: x for x in solvers}, plan, STD,
                                             load=lambda _: None, save=lambda *_: None))
        merged, _, report, _ = ev.bench_decision_inputs({x: [] for x in solvers}, rows, plan,
                                                        cfg.promotion.resolve(), main_by="benchmark")
        assert merged == {"cand": [], "parent": []}
        assert not any(it.item_id in json.dumps(report) or it.prompt in str(report) for it in plan.steer)
        monkeypatch.setattr(an, "stage_runs", lambda *_: [({}, {"report_ref": "report"})])
        rt.get_json = lambda _: {"benchmarks": report}
        an.measure(rt, ctx, result)
        assert not (tmp_path / "analyze" / "steer.jsonl").exists()
    else:
        assert names and not target.gate_items(names[0])
        plan = an.steer_plan(rt, 1)
        assert len(plan.all_items) == 6
        rows = asyncio.run(run_bench(ScriptedClient(lambda _: "wrong"), plan.all_items, STD,
                                     plan.seeds, "cand"))
        an._domain_steer(rt, ctx, result, plan, rows)
    assert table["deadline"]["steer_p_s"] == 0
    assert result["skill_quotas"]["doc_qa"]["deadline"] > 0


def test_a_bad_item_is_dropped_and_counted(tmp_path):
    path = copy_profile(tmp_path, "ja_procedures")
    f = path.parent / "ja_procedures" / "data" / "faq_eval.jsonl"
    lines = f.read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    first["evidence"]["span"] = "この文はどの文書にも書かれていない。"
    f.write_text("\n".join([json.dumps(first, ensure_ascii=False), *lines[1:]]) + "\n", encoding="utf-8")
    profile, d = package(tmp_path, "ja_procedures", path)
    built = bench.build(profile, d)
    assert built.dropped == {"evidence_not_found": 1} and len(built.items) == 5


@pytest.mark.parametrize("pid", ["ja_procedures", "struct_convert"])
def test_the_box_rebuilds_the_same_items_from_the_package_alone(tmp_path, pid):
    profile, d = package(tmp_path, pid)
    with_file = bench.build(profile, d)
    alone = bench.profile_from_package(d)
    assert isinstance(alone, dict) and alone["profile_hash"] == profile.profile_hash
    in_box = bench.build(alone, d)
    assert [it.payload.task_id for it in in_box.items] == [it.payload.task_id for it in with_file.items]
    other = type(profile).model_validate({**profile.model_dump(mode="json"), "version": 2})
    with pytest.raises(data.DomainError, match="another version"):
        bench.profile_from_package(d, other)


def test_a_run_configuration_with_a_domain_registers_its_package_and_suite(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path / "shared"))  # not imported anywhere this run looks
    from rsi.orchestrator.config import load_config
    from rsi.pipeline.runconfig import derive
    from rsi.pipeline.runtime import load_benchmarks

    path = copy_profile(tmp_path, "struct_convert")
    conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [f"domain={path}"])
    cfg, _ = load_config(conf, str(tmp_path / "data"))
    assert load_benchmarks(cfg) == ()  # nothing imported yet
    data.import_domain(cfg.domain_profile(), tmp_path / "data")
    names = load_benchmarks(cfg)
    assert names == ("domain-struct_convert",) and plugins.policy(names[0]).use == "main"
    suites = target.configured_suites(cfg)
    assert [s["name"] for s in suites] == ["domain-struct_convert"]
    cfg2 = cfg.model_copy(update={"benchmark_eval": cfg.benchmark_eval.model_copy(update={
        "gate": cfg.benchmark_eval.gate.model_copy(update={"required": [
            yaml.safe_load("{name: own, benchmarks: [domain-struct_convert], min_items: 3}")]})})})
    assert [target.suite_from(s).name for s in target.configured_suites(cfg2)] == ["own"]


def test_the_common_evaluation_answers_the_domain_items_and_makes_them_the_target(tmp_path, holdout_profile):
    """Dev instruction 1/2 step 5: every arm and the base model on the same domain items, same seeds and
    conditions; the domain is the target column of the per-model table, the procedural suite general ability."""
    from rsi.eval import compare as cmp

    profile, d = package(tmp_path, "ja_procedures", holdout_profile.path)
    name = bench.register(profile, d).name
    items = cmp.domain_holdout(name)
    assert items and target.gate_items(name)
    assert {it.cluster for it in items}.isdisjoint(it.cluster for it in plugins.load_items(name) if it.role != "holdout")
    from rsi.pipeline.evaluate import prompt_hash

    seen = {prompt_hash(it.prompt) for it in target.gate_items(name)}
    right = {it.prompt: cite(it.payload.verifier_spec) for it in items}

    class Solver:
        def __init__(self, model):
            self.model, self.calls = model, []

        async def complete(self, *, task_id, prompt, config, seed, role=None, level=0, ckpt="", messages=None,
                           tools=None):
            from rsi.store.schemas import Attempt, Role

            self.calls.append(task_id)
            if prompt not in right:  # a procedural standard item
                text = "Answer: 0"
            else:
                text = right[prompt] if self.model == "rsi-cand" else "回答: わからない | 出典: x 第1版 | 根拠: 「x」"
            return Attempt(attempt_id=f"{self.model}:{task_id}:{seed}", task_id=task_id, ckpt=ckpt, role=Role.student,
                           config=config, level=level, text=text, n_api_calls=1, out_tokens=20, wall_s=0.1,
                           gpu_s=0.1, seed=seed)

        async def aclose(self):
            pass

    served = {"http://r/v1": {"base"}}
    serving = cmp.Serving(("http://r/v1",), "base", max_loras=2, list_models=lambda u: sorted(served[u]),
                          load=lambda u, n, p: served[u].add(n), unload=lambda u, n: served[u].discard(n))
    models = [cmp.Model(cmp.BASE_LABEL, "base", "base", None, {"status": "base"}),
              cmp.Model("a-s0", "rsi-cand", "cand", "/ckpt/cand", {"arm": "a", "train_seed": 0, "status": "candidate"})]
    sizes = cmp.Sizes(items_per_domain=1, inference_seeds=2, suites=("standard",))
    seed = cmp.common_seed({"experiment": "X", "served": ["h"]})
    clients = {}
    results = cmp.run_common(models, seed=seed, exclude=seen, sizes=sizes, standard=STD, out_dir=tmp_path / "ce",
                             serving=serving, client_factory=lambda m: clients.setdefault(m, Solver(m)),
                             manifest={"kind": "experiment", "experiment": "X", "arms": {"a": {"control": True}}},
                             domain_items=items)
    assert set(results) == {"standard", cmp.DOMAIN}
    dom = results[cmp.DOMAIN]
    assert len(dom["a-s0"]) == len(dom[cmp.BASE_LABEL]) == 2 * len(items)
    assert all(r.correct for r in dom["a-s0"]) and not any(r.correct for r in dom[cmp.BASE_LABEL])
    assert any("wrong_source" in r.flags or "should_abstain" in r.flags for r in dom[cmp.BASE_LABEL])
    manifest = json.loads((tmp_path / "ce" / "manifest.json").read_text())
    assert manifest["items"][cmp.DOMAIN]["items"] == len(items)
    report = cmp.build_report(manifest, results, n_boot=200)
    table = report["table"]
    assert table["target_suite"] == cmp.DOMAIN
    assert table["rows"]["a-s0"]["target_accuracy"] == 1.0 and table["rows"][cmp.BASE_LABEL]["target_accuracy"] == 0.0
    assert "general_accuracy" in table["rows"]["a-s0"]
    with pytest.raises(cmp.CompareError, match="already used"):
        cmp.build_items(seed.seed, sizes, {prompt_hash(items[0].prompt)}, domain_items=items)
    with pytest.raises(cmp.CompareError, match="complete fixed"):
        cmp.run_common(models, seed=seed, exclude=seen, sizes=sizes, standard=STD, out_dir=tmp_path / "ce2",
                       serving=serving, client_factory=Solver, manifest={"kind": "experiment"},
                       domain_items=target.gate_items(name))


def test_the_domain_holdout_cannot_be_replaced_by_gate_or_sealed(tmp_path):
    from rsi.eval import compare as cmp

    profile, directory = package(tmp_path, "ja_procedures")
    with pytest.raises(cmp.CompareError, match="no fixed holdout"):
        cmp.domain_holdout(bench.register(profile, directory).name)


def test_the_host_script_pipes_a_domain_package_and_a_private_benchmark_into_the_box():
    import subprocess

    env = {"PATH": "/usr/bin:/bin", "RSI_EVAL_UID": "64020", "HOME": "/tmp", "RSI_DATA_ROOT": "/srv/rsi"}
    r = subprocess.run(["bash", "scripts/eval_isolation.sh", "import-domain", "ja_procedures", "--dry-run"],
                       check=False, cwd=REPO, capture_output=True, text=True, timeout=60, env=env)
    dry = [x for x in r.stderr.splitlines() if x.startswith("DRY:")]
    assert r.returncode == 0 and len(dry) == 1, r.stderr
    assert "dev python -m rsi.cli domain import ja_procedures --to-box |" in dry[0]
    assert dry[0].endswith("evalbox python -m rsi.eval.isolation import-domain")
    r = subprocess.run(["bash", "scripts/eval_isolation.sh", "import-private", "mine", "--dry-run"],
                       check=False, cwd=REPO, capture_output=True, text=True, timeout=60, env=env)
    dry = [x for x in r.stderr.splitlines() if x.startswith("DRY:")]
    assert r.returncode == 0 and dry == [
        "DRY: tar -C /srv/rsi/bench/user/mine -cf - items.jsonl spec.json manifest.json | docker compose --env-file "
        + (".env" if (REPO / ".env").is_file() else ".env.example") + " -f docker/compose.yaml --profile evalbox run "
        "--rm -T evalbox python -m rsi.eval.isolation import-private --name mine"], r.stderr
    bad = subprocess.run(["bash", "scripts/eval_isolation.sh", "import-private", "../x", "--dry-run"], check=False,
                         cwd=REPO, capture_output=True, text=True, timeout=60, env=env)
    assert bad.returncode == 64
