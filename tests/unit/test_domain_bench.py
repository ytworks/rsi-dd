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


def test_a_run_configuration_with_a_domain_registers_its_package_and_suite(tmp_path):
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
