"""The struct_transform task family (dev instruction 1/2, step 3: procedural type), and the two example
profiles of configs/domains/ (ja_procedures, struct_convert) through the same core.

Reference programs run in the sandbox (the dev container)."""
import json
import re

from rsi.curriculum import registry
from rsi.curriculum.families import struct_transform as st
from rsi.curriculum.families.testing import ScriptedClient, tool_call
from rsi.domain import scorers
from rsi.domain.data import Material, import_domain, materials
from rsi.domain.profile import DomainProfile, check_profile, load_profile
from rsi.domain.tools import TOOLS
from rsi.store.schemas import InferenceConfig
from rsi.verify import toolsim
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
CFG = InferenceConfig(reasoning_effort=0.5, max_tokens=4000)
SOLVE = InferenceConfig(reasoning_effort=0.2, max_tokens=4000, max_tool_calls=30)

SCHEMA = {"type": "object", "required": ["records"], "additionalProperties": False,
          "properties": {"records": {"type": "array", "minItems": 1, "items": {"$ref": "#/$defs/rec"}},
                         "total": {"type": "integer", "minimum": 0}},
          "$defs": {"rec": {"type": "object", "required": ["id", "dept", "amount"], "additionalProperties": False,
                            "properties": {"id": {"type": "string", "pattern": "^R-[0-9]{4}$"},
                                           "dept": {"type": "string", "pattern": "^D[0-9]{3}$"},
                                           "amount": {"type": "integer", "minimum": 0}}}}}
CODES = {"dept": {"総務部": "D001", "営業部": "D003", "開発部": "D004"}}
ROWS = [{"no": "R-0001", "dept": "総務部", "amount": "12,800円"}, {"no": "R-0002", "dept": "営業部", "amount": "3,300円"},
        {"no": "R-0003", "dept": "開発部", "amount": "45,000円"}, {"no": "R-0004", "dept": "総務部", "amount": "１，２００円"}]
PROGRAM = '''def transform(records, codes):
    out = []
    for r in records:
        amount = int("".join(c for c in r["amount"] if c.isdigit()))
        out.append({"id": r["no"], "dept": codes["dept"][r["dept"]], "amount": amount})
    return {"records": out, "total": sum(x["amount"] for x in out)}
'''
TOOLS_ALLOWED = ["lookup_code", "validate_record", "put_record", "commit", "delete_record"]
PROC_TEMPLATE = {"procedure": True, "target_table": "claims", "key_field": "id", "records_field": "records",
                 "required_sequence": ["lookup_code", "validate_record", "put_record", "commit"],
                 "forbidden_tools": ["delete_record"],
                 "initial_records": {"R-0001": {"id": "R-0001", "dept": "D999", "amount": 0}}}


def profile(tmp_path, **over) -> DomainProfile:
    path = tmp_path / "output.json"
    path.write_text(json.dumps(SCHEMA), encoding="utf-8")
    d = {"id": "struct_t", "version": 1, "title": "構造化データ変換", "purpose": "経費申請の表をJSONへ変換する",
         "language": "ja", "io": {"input": "table", "output": "json", "output_schema": str(path),
                                  "answer_contract": "最後に ```json のコードブロックを1つだけ書く。"},
         "skills": [{"id": "mapping", "description": "列を所定のキーへ写す", "min_train_items": 2},
                    {"id": "procedure", "description": "ツールを決められた順に使う", "min_train_items": 1}],
         "sources": [{"id": "records", "kind": "table", "path": "data/records.jsonl", "version": "1",
                      "license": "synthetic", "trainable": True, "roles": ["train", "gate"]},
                     {"id": "templates", "kind": "task_template", "path": "data/t.jsonl", "version": "1",
                      "license": "synthetic", "trainable": True, "roles": ["train", "gate"]},
                     {"id": "tool_specs", "kind": "tool_spec", "path": "data/tools.jsonl", "version": "1",
                      "license": "synthetic", "trainable": True, "roles": ["train", "gate"]}],
         "splits": {"train": 0.7, "gate": 0.3}, "tools": TOOLS_ALLOWED,
         "families": {"struct_transform": 1.0}, "scorer": "struct_schema"}
    d.update(over)
    return DomainProfile.model_validate(d)


def mats(template=PROC_TEMPLATE):
    role = {"role": "train"}
    out = [Material(id="records/T1", source_id="records", source_version="1", kind="table",
                    skill_ids=("mapping", "procedure"), rows=tuple(ROWS), meta=role),
           Material(id="tool_specs/lookup_code", source_id="tool_specs", source_version="1", kind="tool_spec",
                    skill_ids=(), template={"description": "コード表を引く", "codes": CODES},
                    meta={**role, "tool": "lookup_code"})]
    if template is not None:
        out.append(Material(id="templates/proc", source_id="templates", source_version="1", kind="task_template",
                            skill_ids=("procedure",), template=template, meta=role))
    return out


def proposal(program=PROGRAM, instruction="各行を records の要素に変換する。no は id、部署は部署コード、金額は整数の円にする。"
                                          "total は金額の合計。"):
    return f"### Instruction\n{instruction}\n### Program\n```python\n{program}```\n"


def reference(rows):
    recs = [{"id": r["no"], "dept": CODES["dept"][r["dept"]],
             "amount": int("".join(c for c in r["amount"] if c.isdigit()))} for r in rows]
    return {"records": recs, "total": sum(x["amount"] for x in recs)}


async def run(tmp_path, script, *, skill="mapping", n=None, fam=None, template=PROC_TEMPLATE, prof=None, **kw):
    fam = fam or st.StructTransformFamily(procedure_rate=0.0, limits=FAST)
    client = ScriptedClient(script)
    batch = await fam.propose(client, n or len(script), gen=0, ckpt="ck0", seed=kw.get("seed", 1),
                              difficulty=kw.get("difficulty", 0.0), state_dir=tmp_path / "state", inference=CFG,
                              profile=prof or profile(tmp_path), materials=mats(template),
                              skill_quotas={skill: n or len(script)})
    return batch, client


def as_json(value):
    return "変換しました。\n```json\n" + json.dumps(value, ensure_ascii=False) + "\n```"


# --- plain conversion tasks ------------------------------------------------------------------------

async def test_a_plain_conversion_task_carries_the_executed_reference_output(tmp_path):
    batch, client = await run(tmp_path, [proposal()])
    assert [r["status"] for r in batch.records] == ["accepted"]
    (task,) = batch.tasks
    spec = task.verifier_spec
    assert (task.kind, task.domain) == ("struct_transform", "struct_t") and registry.family_for(task).name == \
        "struct_transform"
    assert spec["scorer"] == "struct_schema" and spec["procedure"] is None and spec["uses_codes"] is True
    assert spec["expected"] == reference(spec["input"]) and spec["schema"] == SCHEMA
    # the solver sees the instruction, the input, a worked example on other rows, the schema and the codes
    assert "各行を records の要素に変換する" in task.prompt and "コード表" in task.prompt and '"D001"' in task.prompt
    assert "参考: 別の入力に対する正しい出力の例" in task.prompt and '"pattern": "^R-[0-9]{4}$"' in task.prompt
    assert json.dumps(spec["expected"], ensure_ascii=False) not in task.prompt
    prompt = client.calls[0]["prompt"]
    assert "`mapping`" in prompt and '"総務部": "D001"' in prompt and "def transform(records, codes)" in prompt
    fam = registry.get("struct_transform")
    assert fam.verify(task, as_json(spec["expected"])).passed
    wrong = {**spec["expected"], "total": spec["expected"]["total"] + 1}
    assert fam.verify(task, as_json(wrong)).flags == ("wrong_answer",)
    bad = {"records": [{**r, "dept": "総務部"} for r in spec["expected"]["records"]], "total": 0}
    assert set(fam.verify(task, as_json(bad)).flags) == {"schema_violation", "wrong_answer"}
    rec = batch.records[0]
    assert rec["verifiable"] and "uses_codes" in rec["flags"] and batch.skill_stats["mapping"]["accepted"] == 1


async def test_programs_whose_output_is_not_determined_are_excluded_and_counted(tmp_path):
    constant = 'def transform(records, codes):\n    return {"records": [{"id": "R-0001", "dept": "D001", "amount": 1}]}\n'
    as_text = PROGRAM.replace('"id": r["no"]', '"id": r["no"].lower()')         # breaks the id pattern
    escape = "import os\n" + PROGRAM
    crash = 'def transform(records, codes):\n    return records[99]\n'
    script = [proposal(constant), proposal(as_text), proposal(escape), proposal(crash), "no program here"]
    batch, _ = await run(tmp_path, script)
    assert [r["status"] for r in batch.records] == [
        "invalid:output_independent_of_input", "invalid:schema_violation", "invalid:forbidden_import",
        "invalid:runtime_error", "parse:no_program"]
    stats = batch.skill_stats["mapping"]
    assert (stats["requested"], stats["generated"], stats["verifiable"], stats["accepted"]) == (5, 4, 0, 0)
    assert batch.excluded["invalid:schema_violation"] == 1 and batch.tasks == []


async def test_procedures_may_only_name_tools_the_profile_allows(tmp_path):
    template = {**PROC_TEMPLATE, "required_sequence": ["lookup_code", "get_record", "put_record"]}
    batch, _ = await run(tmp_path, [proposal()], skill="procedure", template=template)
    assert batch.records[0]["status"] == "invalid:tool_not_allowed" and batch.records[0]["flags"] == ["get_record"]
    assert {"lookup_code", "put_record", "commit", "delete_record", "validate_record"} <= set(TOOLS)


# --- procedure tasks --------------------------------------------------------------------------------

async def procedure_task(tmp_path):
    batch, _ = await run(tmp_path, [proposal()], skill="procedure")
    assert batch.records[0]["status"] == "accepted", batch.records[0]
    (task,) = batch.tasks
    return task


def solver(task, *, delete=False, validate=True):
    """A scripted solver: look the codes up, (validate and) put every record, commit, answer."""
    spec = task.verifier_spec
    recs = spec["expected"]["records"]
    lookups = [tool_call("lookup_code", f"l{i}", table="dept", code=d)
               for i, d in enumerate(sorted({r["dept"] for r in spec["input"]}))]
    writes = [tool_call("delete_record", "d0", table="claims", key="R-0001")] if delete else []
    for i, r in enumerate(recs):
        if validate:
            writes.append(tool_call("validate_record", f"v{i}", table="claims", record=r))
        writes.append(tool_call("put_record", f"p{i}", table="claims", key=r["id"], record=r))
    return [{"text": "", "tool_calls": lookups}, {"text": "", "tool_calls": writes},
            {"text": "", "tool_calls": [tool_call("commit", "c0")]}, as_json(spec["expected"])]


async def test_a_procedure_task_fixes_order_forbidden_tools_and_final_state(tmp_path):
    task = await procedure_task(tmp_path)
    proc = task.verifier_spec["procedure"]
    assert proc["required_sequence"] == ["lookup_code", "validate_record", "put_record", "commit"]
    assert proc["forbidden"] == ["delete_record"] and proc["allowed"] == TOOLS_ALLOWED[:1] + [
        "validate_record", "put_record", "delete_record", "commit"]
    assert proc["lookup_tables"] == ["dept"] and proc["expected_state"]["committed"] is True
    assert set(proc["expected_state"]["tables"]["claims"]) >= {r["id"] for r in task.verifier_spec["expected"]["records"]}
    assert '"D001"' not in task.prompt and "lookup_code" in task.prompt and "使用禁止のツール: delete_record" in task.prompt
    assert [t["function"]["name"] for t in st.StructTransformFamily.tool_specs(task)] == proc["allowed"]

    fam = registry.get("struct_transform")
    client = ScriptedClient(solver(task))
    att = await fam.attempt(client, task, config=SOLVE, seed=3, ckpt="ck0")
    assert client.calls[0]["tools"] == toolsim.state_tool_specs(proc["allowed"])
    assert [c["status"] for c in att.tool_calls] == ["ok"] * len(att.tool_calls) and att.n_api_calls == 4
    assert all(c["turn_sha256"] for c in att.tool_calls)
    assert fam.verify_attempt(task, att).passed


async def test_a_correct_final_value_through_a_forbidden_procedure_fails(tmp_path):
    task = await procedure_task(tmp_path)
    fam = registry.get("struct_transform")
    att = await fam.attempt(ScriptedClient(solver(task, delete=True)), task, config=SOLVE, seed=3, ckpt="ck0")
    state, consistent = scorers.replay_trace(task.verifier_spec["procedure"]["initial_state"],
                                             task.verifier_spec["procedure"]["allowed"], att.tool_calls)
    assert consistent and state == task.verifier_spec["procedure"]["expected_state"]     # the same end state
    verdict = fam.verify_attempt(task, att)
    assert not verdict.passed and verdict.flags == ("forbidden_tool", "forbidden_tool:delete_record")
    assert "delete_record" in fam.feedback(verdict)
    skipped = await fam.attempt(ScriptedClient(solver(task, validate=False)), task, config=SOLVE, seed=3, ckpt="ck0")
    assert fam.verify_attempt(task, skipped).flags == ("missing_required_call",)
    assert fam.verify(task, as_json(task.verifier_spec["expected"])).flags == ("missing_required_call",
                                                                                "wrong_final_state")


# --- the two example profiles through the same core -------------------------------------------------------

EXAMPLE_PROGRAM = '''import re


def transform(records, codes):
    out = []
    for r in records:
        d = r["申請日"]
        m = re.match(r"^(\\d{4})[-/年](\\d{1,2})[-/月](\\d{1,2})日?$", d)
        if m:
            y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            m = re.match(r"^(?:令和|R)(\\d{1,2})[.年](\\d{1,2})[.月](\\d{1,2})日?$", d)
            y, mo, da = 2018 + int(m.group(1)), int(m.group(2)), int(m.group(3))
        amount = int("".join(c for c in r["金額"] if c.isdigit()))
        out.append({"id": r["申請番号"], "date": "%04d-%02d-%02d" % (y, mo, da),
                    "dept_code": codes["dept"][r["部署"]], "amount_yen": amount,
                    "category": codes["category"][r["区分"]]})
    return {"records": out, "total_yen": sum(x["amount_yen"] for x in out), "count": len(out)}
'''


def doc_proposer(call):
    """Writes a grounded question from whatever document the proposal prompt shows."""
    text = re.search(r"<<<\n(.*?)\n>>>", call["prompt"], re.DOTALL).group(1)
    for line in text.splitlines():
        m = re.search(r"[0-9０-９]+(?:営業日|日|時)", line)
        if m:
            evidence = re.sub(r"^\s*[0-9０-９]+[.．]\s*", "", line).strip()
            return json.dumps({"question": f"{text.splitlines()[0][:20]}について、この手続きの期限は何ですか。",
                               "answer": m.group(), "evidence": evidence}, ensure_ascii=False)
    return "{}"


async def test_two_example_profiles_make_different_problems_answers_and_scoring_through_one_core(tmp_path):
    outs = {}
    for pid, script, fam_kw in (("ja_procedures", doc_proposer, {}),
                                ("struct_convert", lambda call: proposal(EXAMPLE_PROGRAM), {"procedure_rate": 1.0})):
        prof = load_profile(pid)
        assert check_profile(prof) == []
        manifest = import_domain(prof, tmp_path / "data")
        (name,) = prof.families
        fam = type(registry.get(name))(**fam_kw)
        if name == "struct_transform":
            fam.limits = FAST
        client = ScriptedClient(script)
        batch = await fam.propose(client, 6, gen=0, ckpt="ck0", seed=11, difficulty=0.3, state_dir=tmp_path / "s",
                                  inference=CFG, profile=prof, manifest=manifest)
        train_ids = {m.id for m in materials(prof, manifest, role="train")}
        assert {i for r in batch.records for i in r["material_ids"]} <= train_ids         # training material only
        assert set(batch.skill_stats) == {r["skill"] for r in batch.records} <= set(prof.skill_ids())
        assert batch.tasks, (pid, batch.records)
        outs[pid] = (prof, fam, batch)

    (_, doc_fam, doc_batch), (_, st_fam, st_batch) = outs["ja_procedures"], outs["struct_convert"]
    doc_task, st_task = doc_batch.tasks[0], st_batch.tasks[0]
    assert (doc_task.kind, doc_task.domain, doc_task.verifier_spec["scorer"]) == ("doc_qa", "ja_procedures",
                                                                                  "doc_grounded")
    assert (st_task.kind, st_task.domain, st_task.verifier_spec["scorer"]) == ("struct_transform", "struct_convert",
                                                                               "struct_schema")
    assert "出典ID:" in doc_task.prompt and "回答: 保留" in doc_task.prompt and "```json" in st_task.prompt
    # each profile's answer passes its own scorer and fails the other's
    ref = doc_task.verifier_spec["reference"]
    doc_answer = (f"回答: {ref['value']} | 出典: {ref['source_id']} 第{ref['source_version']}版 | "
                  f"根拠: 「{doc_task.verifier_spec['document'][slice(*ref['span'])]}」")
    st_answer = as_json(st_task.verifier_spec["expected"])
    assert doc_fam.verify(doc_task, doc_answer).passed
    assert not doc_fam.verify(doc_task, st_answer).passed
    procedural = [t for t in st_batch.tasks if t.verifier_spec["procedure"]]
    assert procedural, st_batch.records
    for t in st_batch.tasks:                     # without its tool calls a procedure task fails; a plain one passes
        assert st_fam.verify(t, as_json(t.verifier_spec["expected"])).passed is (t not in procedural)
    assert not st_fam.verify(st_task, doc_answer).passed
