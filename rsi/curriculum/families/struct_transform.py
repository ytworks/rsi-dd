"""Structured data conversion with a fixed output contract (procedural type; dev instruction 1/2, step 3).

Materials (``materials(profile, manifest, role="train")`` only): ``table`` materials give the input
records (``rows``: a list of objects); ``task_template`` materials may fix the procedure of a skill
(``instruction`` hint, ``target_table``, ``key_field``, ``records_field``, ``required_sequence``,
``forbidden_tools``, ``initial_records``, ``codes``, ``procedure: true``); code tables for the
``lookup_code`` tool come from ``codes`` of a template, of a ``tool_spec`` material's template, or of
a table's ``meta``.

Per call the family fixes the skill, the table, the input rows (more with difficulty), a second set
of rows (the demonstration and the dependence check), and whether the task fixes a tool procedure
(only with record-store tools the profile allows: ``rsi.verify.toolsim.STATE_TOOL_NAMES``). The same
local model writes an instruction and a reference program

    def transform(records, codes):
        ...
        return output        # plain JSON

A proposal becomes a task only if (everything deterministic; model code runs only in the sandbox):

- the program passes the static policy, runs, is deterministic (two runs, other hash seeds) and
  returns plain JSON of bounded size, not empty and not the input itself;
- its output satisfies the profile's JSON Schema (``io.output_schema``; ``rsi.domain.schema_check``);
- it also runs on the other rows, satisfies the schema there and gives another output
  (``invalid:output_independent_of_input`` otherwise); that pair is shown as a worked example;
- a float output with more than 6 decimals is excluded (``ambiguous:float_precision``);
- with a procedure: every tool it names is one the profile allows (``invalid:tool_not_allowed``),
  the output holds keyed records, and the fixed reference procedure (lookups of the codes the input
  holds, ``validate_record`` + ``put_record`` per record, ``commit``) reaches a final state while
  satisfying the required order and avoiding the forbidden tools;
- the reference answer (and reference trace) passes the profile's scorer (``struct_schema``).

Whether the program reads the code tables is measured (a run with altered code values); if it does,
a procedure task requires ``lookup_code`` and the code values are not shown, a plain task shows them.

``attempt`` is one completion for a plain task and the function-calling loop over a fresh
``RecordStore`` for a procedure task (tools: ``state_tool_specs(allowed)``; trace records as the
``tool_use`` family writes them, including ``turn_sha256``).
"""
from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from rsi.curriculum import azr_tasks
from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    Reject,
    difficulty_word,
    fenced_blocks,
    scale,
)
from rsi.curriculum.families.domain_common import (
    VALIDATED,
    CallPlan,
    DomainFamily,
    MaterialView,
    ProfileView,
)
from rsi.curriculum.families.tool_use import turn_digest, turn_message
from rsi.curriculum.proposer import normalized_source
from rsi.domain import schema_check, scorers
from rsi.domain.scorers import StructSchemaScorer, has_subsequence, json_equal
from rsi.domain.tools import TOOLS, ToolImpl, register_tool
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Role,
    Task,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.verify import toolsim
from rsi.verify.exec_check import DEFAULT_FORBIDDEN_MODULES, run_program_input
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits
from rsi.verify.static import SAFE_MODULES, StaticPolicy, static_check

KIND = "struct_transform"
TYPE = "domain.struct_transform"
VERSION = "1.0.0"
ENTRY_POINT = "transform"

MAX_INSTRUCTION_CHARS = 1_500
MIN_INSTRUCTION_CHARS = 10
MAX_OUTPUT_CHARS = 20_000
MAX_SHOWN_CHARS = 6_000
MAX_FLOAT_DECIMALS = 6
MIN_TURN_TOKENS = 16
MAX_TOOL_CONTENT_CHARS = 8_000

PROGRAM_POLICY = StaticPolicy(max_chars=6_000, max_lines=200, max_nodes=3_000, allowed_modules=SAFE_MODULES,
                              definitions_only=True, forbid_private_attrs=True, required_functions=(ENTRY_POINT,))

# The record-store tools are registered implementations a profile may allow (``tools: [put_record, ...]``).
for _spec in toolsim.state_tool_specs():
    if _spec["function"]["name"] not in TOOLS:
        register_tool(ToolImpl(_spec["function"]["name"], _spec["function"], None, toolsim.STATE_VERSION))


# --- JSON helpers ---------------------------------------------------------------------------

def is_json(value: Any, depth: int = 0) -> bool:
    """Plain JSON only: objects with string keys, lists, strings, finite numbers, booleans, null."""
    if depth > 30:
        return False
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(is_json(v, depth + 1) for v in value)
    if type(value) is dict:
        return all(type(k) is str and is_json(v, depth + 1) for k, v in value.items())
    return False


def _floats(value: Any) -> list[float]:
    if type(value) is float:
        return [value]
    if type(value) is list:
        return [f for v in value for f in _floats(v)]
    if type(value) is dict:
        return [f for v in value.values() for f in _floats(v)]
    return []


def _decimals(x: float) -> int:
    r = repr(x)
    if "e" in r or "E" in r:
        return 99
    return len(r.split(".")[1].rstrip("0")) if "." in r else 0


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, sort_keys=False)


def _deref(node: Any, root: Any) -> Any:
    """``node`` with local ``$ref`` (``#/...``) followed."""
    for _ in range(16):
        ref = node.get("$ref") if isinstance(node, dict) else None
        if not isinstance(ref, str) or not ref.startswith("#"):
            return node
        node = root
        for part in [p.replace("~1", "/").replace("~0", "~") for p in ref[1:].split("/") if p]:
            node = node.get(part) if isinstance(node, dict) else None
    return node


def _item_required(schema: Any, records_field: str | None) -> list[str]:
    """The required fields of one output record (what ``validate_record`` checks)."""
    node = _deref(schema if isinstance(schema, dict) else {}, schema)
    if records_field and isinstance(node, dict) and isinstance(node.get("properties"), dict):
        node = _deref(node["properties"].get(records_field) or {}, schema)
    items = _deref(node.get("items"), schema) if isinstance(node, dict) else None
    req = items.get("required") if isinstance(items, dict) else None
    return [str(r) for r in req] if isinstance(req, list) else []


# --- proposals ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedTransform:
    instruction: str
    program: str


_HEADER = re.compile(r"^\s{0,3}#{1,6}\s*\**\s*([^\n#*:：]+?)\s*\**\s*[:：]?\s*$")
_INLINE = re.compile(r"^[#*\s>-]*(?:instruction|task|指示|課題)[*\s]*[:：][*\s]*(.+)$", re.IGNORECASE)
_INSTRUCTION_NAMES = {"instruction", "task", "指示", "課題", "問題"}


def parse_proposal(text: str) -> ParsedTransform | str:
    program = next((code for _, code in fenced_blocks(text) if azr_tasks.defines_function(code, ENTRY_POINT)), None)
    if program is None:
        return "unclosed_code_block" if "```" in text and not fenced_blocks(text) else "no_program"
    lines = text.replace(program, "\n", 1).splitlines()
    out: list[str] = []
    capture = False
    for raw in lines:
        m = _INLINE.match(raw)
        if m:
            out, capture = [m.group(1).strip()], True
            continue
        h = _HEADER.match(raw)
        if h:
            capture = h.group(1).strip().casefold() in _INSTRUCTION_NAMES
            if capture:
                out = []
            continue
        if raw.strip().startswith("```"):
            capture = False
            continue
        if capture and raw.strip():
            out.append(raw.strip())
    instruction = "\n".join(out).strip()
    if len(instruction) < MIN_INSTRUCTION_CHARS:
        return "no_instruction"
    return ParsedTransform(instruction[:MAX_INSTRUCTION_CHARS], program.strip("\n") + "\n")


def proposal_prompt(pv: ProfileView, plan: CallPlan, *, difficulty: float, capability_hint: str,
                    examples: Sequence[Any]) -> str:
    x = plan.extra
    skill = pv.skill(plan.skill)
    lang = {"ja": "Japanese", "en": "English"}.get(pv.language, pv.language)
    parts = [
        f"You are writing data-conversion exercises for a specialised assistant: {pv.title}.",
        f"\nPurpose: {pv.purpose}" if pv.purpose else "",
        f"\nOut of scope: {'; '.join(pv.out_of_scope)}" if pv.out_of_scope else "",
        f"\n\nThe exercise must train the skill `{skill.id}`: {skill.description}",
        (f"\nTarget difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}): harder "
         "conversions combine more fields, conditions, code look-ups, grouping or aggregation."),
        f"\n\nInput records (JSON):\n```json\n{dumps(x['rows'])[:MAX_SHOWN_CHARS]}\n```",
        f"\n\nThe output must satisfy this JSON Schema:\n```json\n{dumps(pv.output_schema)[:MAX_SHOWN_CHARS]}\n```",
    ]
    if x["codes"]:
        parts.append(f"\n\nCode tables, passed to the program as `codes` (table -> code -> value):\n```json\n"
                     f"{dumps(x['codes'])[:MAX_SHOWN_CHARS]}\n```")
    tmpl = x.get("template") or {}
    if isinstance(tmpl.get("instruction"), str) and tmpl["instruction"].strip():
        parts.append(f"\n\nKind of conversion wanted: {tmpl['instruction'].strip()}")
    parts.append(
        "\n\nWrite an instruction (in " + lang + ") that tells a solver exactly how to convert such records, "
        f"and a reference program `{ENTRY_POINT}(records, codes)` that performs the conversion and returns the "
        "output. Rules:\n"
        "- The program must return plain JSON (dicts, lists, strings, integers, booleans, null; round any "
        "number with a fraction to at most 2 decimals), satisfy the schema, and be deterministic. Allowed "
        "imports: math, itertools, functools, collections, re, string, json, decimal, fractions.\n"
        "- It must work for any records of this table, not only the ones shown, and its output must depend on "
        "their values.\n"
        "- The instruction must determine the output completely (field names, formats, order of lists, "
        "rounding); it must not contain the output itself.\n"
        "- Differ in idea from the exercises that already exist.")
    if capability_hint.strip():
        parts.append(f"\n\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("instruction")]
    if shown:
        parts.append("\n\nExercises that already exist (do not repeat them):")
        parts += [f"\n- {e['instruction'][:300]}" for e in shown]
    parts.append("\n\nReply in exactly this format:\n### Instruction\nThe instruction.\n### Program\n"
                 f"```python\ndef {ENTRY_POINT}(records, codes):\n    ...\n    return output\n```")
    return "".join(parts)


_JA = {
    "input": "入力データ（JSON）:", "example": "参考: 別の入力に対する正しい出力の例", "in": "入力:", "out": "出力:",
    "schema": "出力が満たすべき JSON Schema:", "codes": "コード表（JSON、表 → コード → 値）:",
    "rules": "手順の決まり:", "tools": "使えるツール: {}", "order": "次のツールをこの順序で使うこと（間に他の呼び出しがあってもよい）: {}",
    "forbidden": "使用禁止のツール: {}", "store": "出力の各レコードを put_record でテーブル `{}` に、キーを項目 `{}` の値として保存すること。",
    "lookup": "コードの値は lookup_code で調べること（コード表: {}）。",
    "answer": "回答の形式: 最後に出力の JSON を ```json のコードブロックで1つだけ書いてください。",
    "contract": "回答の約束事: {}",
}
_EN = {
    "input": "Input records (JSON):", "example": "For reference: the correct output for another input",
    "in": "Input:", "out": "Output:", "schema": "The output must satisfy this JSON Schema:",
    "codes": "Code tables (JSON, table -> code -> value):", "rules": "Procedure rules:",
    "tools": "Tools you may call: {}", "order": "Call these tools in this order (other calls may come between): {}",
    "forbidden": "Forbidden tools: {}", "store": "Store every output record with put_record in table `{}`, keyed by "
                                                "the value of its field `{}`.",
    "lookup": "Look the code values up with lookup_code (code tables: {}).",
    "answer": "Answer format: end with the output JSON in exactly one ```json code block.",
    "contract": "Answer rules of this domain: {}",
}


def task_prompt(pv: ProfileView, instruction: str, rows: Any, example: tuple[Any, Any] | None, schema: Any,
                codes: Mapping[str, Any] | None, procedure: Mapping[str, Any] | None) -> str:
    """The solver's prompt. ``example``: (other input, its output) shown as a worked example, or None
    (an operator's evaluation item has none)."""
    t = _JA if pv.language == "ja" else _EN
    parts = [instruction.strip(), f"{t['input']}\n```json\n{dumps(rows)}\n```"]
    if example is not None:
        parts.append(f"{t['example']}\n{t['in']}\n```json\n{dumps(example[0])}\n```\n{t['out']}\n```json\n"
                     f"{dumps(example[1])}\n```")
    parts.append(f"{t['schema']}\n```json\n{dumps(schema)}\n```")
    if codes:
        parts.append(f"{t['codes']}\n```json\n{dumps(codes)}\n```")
    if procedure:
        rules = [t["tools"].format(", ".join(procedure["allowed"]))]
        if procedure["required_sequence"]:
            rules.append(t["order"].format(" → ".join(procedure["required_sequence"])))
        if procedure["forbidden"]:
            rules.append(t["forbidden"].format(", ".join(procedure["forbidden"])))
        rules.append(t["store"].format(procedure["target_table"], procedure["key_field"]))
        if procedure.get("lookup_tables"):
            rules.append(t["lookup"].format(", ".join(procedure["lookup_tables"])))
        parts.append(t["rules"] + "\n" + "\n".join(f"- {r}" for r in rules))
    parts.append(t["answer"])
    if pv.answer_contract.strip():
        parts.append(t["contract"].format(pv.answer_contract.strip()))
    return "\n\n".join(parts)


# --- the family ------------------------------------------------------------------------------------

def _perturb(codes: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    def alt(v: Any) -> Any:
        if type(v) is str:
            return v + "※"
        if type(v) in (int, float):
            return v + 7
        return [v]
    return {t: {k: alt(v) for k, v in tab.items()} for t, tab in codes.items()}


class StructTransformFamily(DomainFamily):
    name = "struct_transform"
    domain = "struct_transform"       # Task.domain is the profile id; this names the family's default
    kinds = (KIND,)
    scorer = "struct_schema"
    material_kinds = ("table",)
    flag_text: ClassVar[Mapping[str, str]] = scorers.FLAG_TEXT
    prefix_text: ClassVar[Mapping[str, str]] = scorers.PREFIX_TEXT

    def __init__(self, *, procedure_rate: float = 0.5, min_rows: int = 2, max_rows: int = 8,
                 limits: SandboxLimits = DEFAULT_LIMITS, float_tol: float = 1e-9,
                 stop_on_rejected_call: bool = True):
        self.procedure_rate = procedure_rate
        self.min_rows = min_rows
        self.max_rows = max_rows
        self.limits = limits
        self.float_tol = float_tol
        self.stop_on_rejected_call = stop_on_rejected_call

    def usable(self, m: MaterialView) -> bool:
        return m.kind == "table" and isinstance(m.rows, list) and len(m.rows) >= 2 \
            and all(isinstance(r, dict) for r in m.rows)

    def check_profile(self, pv: ProfileView) -> None:
        if pv.output_schema is None:
            raise ValueError(f"profile {pv.id}: struct_transform needs io.output_schema")
        problems = schema_check.check_schema(pv.output_schema)
        if problems:
            raise ValueError(f"profile {pv.id}: the output schema cannot be checked: {problems[:3]}")

    def allowed_tools(self) -> list[str]:
        return [n for n in toolsim.STATE_TOOL_NAMES if n in self.pv.tools]

    # -- planning -----------------------------------------------------------------------------
    def plan_call(self, index: int, call_seed: int, skill: str, difficulty: float,
                  candidates: list[MaterialView]) -> CallPlan | None:
        rng = random.Random(derive_seed(call_seed, "plan"))
        table = rng.choice(candidates)
        rows = list(table.rows)
        n = min(scale(difficulty, self.min_rows, self.max_rows), max(1, len(rows) - 1))
        main_idx = sorted(rng.sample(range(len(rows)), n))
        rest = [i for i in range(len(rows)) if i not in main_idx]
        sib_idx = sorted(rng.sample(rest, min(len(rest), n)))
        templates = [m for m in self._all_materials if m.kind == "task_template" and m.serves(skill)
                     and isinstance(m.template, Mapping)]
        tmpl = dict(rng.choice(templates).template) if templates else {}
        codes: dict[str, dict[str, Any]] = {}
        for m in self._all_materials:
            if m.kind == "tool_spec" and isinstance(m.template, Mapping) and isinstance(m.template.get("codes"), Mapping):
                codes.update({str(k): dict(v) for k, v in m.template["codes"].items()})
        if isinstance(table.meta.get("codes"), Mapping):
            codes.update({str(k): dict(v) for k, v in table.meta["codes"].items()})
        if isinstance(tmpl.get("codes"), Mapping):
            codes.update({str(k): dict(v) for k, v in tmpl["codes"].items()})
        allowed = self.allowed_tools()
        want = tmpl.get("procedure")
        procedure = "put_record" in allowed and (want is True or (want is None and rng.random() < self.procedure_rate))
        return CallPlan(index, skill, difficulty, (table,), "procedure" if procedure else "plain",
                        {"rows": [rows[i] for i in main_idx], "sibling_rows": [rows[i] for i in sib_idx],
                         "codes": codes, "template": tmpl, "allowed": allowed})

    # -- proposal hooks --------------------------------------------------------------------------
    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        return proposal_prompt(self.pv, self.plan_for(call_seed), difficulty=difficulty,
                               capability_hint=capability_hint, examples=examples)

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        norm = normalized_source(parsed.program)
        if norm is None:
            return "syntax_error"
        return Candidate(f"{self.plan_for(call_seed).materials[0].id}\n{norm}", parsed)

    def _run(self, program: str, rows: Any, codes: Any) -> tuple[bool, Any, tuple[str, ...]]:
        out = run_program_input("", program, [rows, codes], entry_point=ENTRY_POINT, limits=self.limits,
                                forbidden_modules=DEFAULT_FORBIDDEN_MODULES)
        return out.verdict.passed, out.output, out.verdict.flags

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedTransform = cand.payload
        pv, plan = self.pv, self.plan_for(ctx.seed)
        x = plan.extra
        schema = pv.output_schema
        flags = static_check(p.program, PROGRAM_POLICY)
        if flags:
            return Reject("invalid:" + flags[0].split(":")[0], flags)
        ok, out, run_flags = self._run(p.program, x["rows"], x["codes"])
        if not ok:
            return Reject("invalid:" + (run_flags[0].split(":")[0] if run_flags else "run_failed"), run_flags)
        problem = self._output_problem(out, x["rows"], schema)
        if problem:
            return problem
        ok, sib, run_flags = self._run(p.program, x["sibling_rows"], x["codes"])
        if not ok:
            return Reject("invalid:fails_on_other_input", run_flags)
        if not is_json(sib) or schema_check.validate(sib, schema):
            return Reject("invalid:schema_violation_on_other_input")
        if json_equal(sib, out):
            return Reject("invalid:output_independent_of_input")
        uses_codes = False
        if x["codes"]:
            ok, alt, _ = self._run(p.program, x["rows"], _perturb(x["codes"]))
            uses_codes = not ok or not json_equal(alt, out)

        procedure, trace = None, []
        if plan.variant == "procedure":
            res = self._procedure(out, x, uses_codes, schema)
            if isinstance(res, Reject):
                return res
            procedure, trace = res
        shown_codes = x["codes"] if uses_codes and procedure is None else None
        spec = {
            "type": TYPE, "version": VERSION, "scorer": self.scorer, "scorer_version": StructSchemaScorer.version,
            "profile": pv.lineage(), "skill": plan.skill, "language": pv.language, "schema": schema,
            "expected": out, "float_tol": self.float_tol, "procedure": procedure, "uses_codes": uses_codes,
            "input": x["rows"], "material_ids": plan.material_ids, "reference_program": p.program,
        }
        reference_answer = f"```json\n{json.dumps(out, ensure_ascii=False)}\n```"
        if not StructSchemaScorer().score(spec, reference_answer, tool_calls=trace).passed:
            return Reject("invalid:reference_fails_scorer")
        prompt = task_prompt(pv, p.instruction, x["rows"], (x["sibling_rows"], sib), schema, shown_codes, procedure)
        task = Task(task_id="struct-" + content_hash({"kind": KIND, "spec": spec, "prompt": prompt}), gen=ctx.gen,
                    domain=pv.id, kind=KIND, prompt=prompt, verifier_spec=spec, proposer_ckpt=ctx.ckpt,
                    seed=ctx.seed, novelty=ctx.novelty, est_difficulty=ctx.difficulty)
        extra = [VALIDATED, f"rows={len(x['rows'])}"] + (["uses_codes"] if uses_codes else [])
        if procedure:
            extra.append(f"calls={len(trace)}")
        return Built([task], {"instruction": p.instruction, "skill": plan.skill}, tuple(extra))

    def _output_problem(self, out: Any, rows: Any, schema: Any) -> Reject | None:
        if not is_json(out):
            return Reject("invalid:not_json")
        if len(json.dumps(out, ensure_ascii=False)) > MAX_OUTPUT_CHARS:
            return Reject("invalid:output_too_large")
        if out in (None, "", [], {}):
            return Reject("invalid:empty_output")
        if json_equal(out, rows):
            return Reject("invalid:identity")
        problems = schema_check.validate(out, schema)
        if problems:
            return Reject("invalid:schema_violation", tuple(p[:80] for p in problems[:3]))
        if any(_decimals(f) > MAX_FLOAT_DECIMALS for f in _floats(out)):
            return Reject("ambiguous:float_precision")
        return None

    def _procedure(self, out: Any, x: Mapping[str, Any], uses_codes: bool,
                   schema: Any) -> tuple[dict[str, Any], list[dict[str, Any]]] | Reject:
        tmpl, allowed = x["template"], list(x["allowed"])
        default_req = (["lookup_code"] if uses_codes else []) + ["validate_record", "put_record", "commit"]
        req = [str(n) for n in tmpl.get("required_sequence") or [n for n in default_req if n in allowed]]
        forb = [str(n) for n in tmpl.get("forbidden_tools") or [n for n in ("delete_record",) if n in allowed]]
        bad = sorted({n for n in req + forb if n not in allowed})
        if bad:
            return Reject("invalid:tool_not_allowed", tuple(bad))
        if set(req) & set(forb):
            return Reject("invalid:procedure_contradiction")
        field_ = tmpl.get("records_field")
        if field_ is None and isinstance(out, dict):     # default: the first field holding a list of objects
            field_ = next((k for k, v in out.items() if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)),
                          None)
        records = out if isinstance(out, list) else (out.get(field_) if isinstance(out, dict) and field_ else None)
        key_field = str(tmpl.get("key_field") or "id")
        if not isinstance(records, list) or not records or not all(
                isinstance(r, dict) and type(r.get(key_field)) in (str, int) for r in records):
            return Reject("invalid:output_not_keyed")
        keys = [str(r[key_field]) for r in records]
        if len(set(keys)) != len(keys):
            return Reject("invalid:output_not_keyed", ("duplicate_keys",))
        target = str(tmpl.get("target_table") or "output")
        initial = {"tables": {target: dict(tmpl.get("initial_records") or {})}, "codes": x["codes"],
                   "required_fields": {target: _item_required(schema, field_)}}
        store = toolsim.RecordStore(initial, allowed=allowed)
        trace: list[dict[str, Any]] = []

        def call(name: str, **arguments: Any) -> toolsim.ToolResult:
            res = store.call(name, arguments)
            trace.append({"name": name, "arguments": arguments, "status": res.status})
            return res

        lookup_tables: list[str] = []
        if uses_codes and "lookup_code" in allowed:
            values = {str(v) for r in x["rows"] for v in r.values() if type(v) in (str, int)}
            for table, entries in x["codes"].items():
                hits = [c for c in entries if c in values]
                if hits:
                    lookup_tables.append(table)
                for code in hits:
                    call("lookup_code", table=table, code=code)
        for key, rec in zip(keys, records):
            if "validate_record" in allowed:
                res = call("validate_record", table=target, record=rec)
                if res.status != "ok" or not res.value["valid"]:
                    return Reject("invalid:reference_record_invalid")
            call("put_record", table=target, key=key, record=rec)
        if "commit" in allowed:
            call("commit")
        if any(c["status"] != "ok" for c in trace):
            return Reject("invalid:reference_procedure_failed")
        names = [c["name"] for c in trace]
        if not has_subsequence(names, req) or set(forb) & set(names):
            return Reject("invalid:procedure_unsatisfiable")
        procedure = {"initial_state": initial, "allowed": allowed, "required_sequence": req, "forbidden": forb,
                     "expected_state": store.state(), "target_table": target, "key_field": key_field,
                     "lookup_tables": lookup_tables, "min_calls": len(trace), "simulator": toolsim.STATE_VERSION}
        return procedure, trace

    # -- the operator's evaluation items ---------------------------------------------------------------
    def eval_task(self, profile: Any, item: Any, context: Sequence[Any]) -> Task | str:
        """An operator's conversion case (``prompt``, ``input`` rows, ``answer`` = the expected output;
        with a procedure also ``tool_history`` and ``expected_state``) as a task. Code tables come from
        the package's tool specs. A procedure's rules: ``required_sequence`` / ``forbidden_tools`` of the
        item when it names them, else the tools of its ``tool_history`` in order of first use, and the
        allowed state tools it never uses that delete; its expected state is the operator's trace
        replayed on the record store, which must give the item's ``expected_state``. A plain case shows
        the code tables; a procedure case shows them only when its trace never calls ``lookup_code``."""
        pv = ProfileView.of(profile)
        m = MaterialView.of(item)
        meta, verifier = dict(m.meta), dict(m.meta.get("verifier") or {})
        expected = getattr(item, "answer", None) if not isinstance(item, Mapping) else item.get("answer")
        rows = meta.get("input")
        schema = pv.output_schema
        if schema is None:
            return "no_output_schema"
        if not isinstance(rows, list) or not rows:
            return "no_input_rows"
        if not is_json(expected) or schema_check.validate(expected, schema):
            return "answer_violates_schema"
        codes: dict[str, dict[str, Any]] = {}
        for c in map(MaterialView.of, context):
            if c.kind == "tool_spec" and isinstance(c.template, Mapping) and isinstance(c.template.get("codes"), Mapping):
                codes.update({str(k): dict(v) for k, v in c.template["codes"].items()})
        history = verifier.get("tool_history")
        procedure = None
        trace: list[dict[str, Any]] = []
        if history is not None or verifier.get("expected_state") is not None:
            res = self._eval_procedure(pv, meta, verifier, expected, codes, schema)
            if isinstance(res, str):
                return res
            procedure, trace = res
        uses_lookup = any(c["name"] == "lookup_code" for c in trace)
        shown_codes = codes if codes and not uses_lookup else None
        spec = {
            "type": TYPE, "version": VERSION, "scorer": self.scorer, "scorer_version": StructSchemaScorer.version,
            "profile": pv.lineage(), "skill": (m.skill_ids or ("",))[0], "language": pv.language, "schema": schema,
            "expected": expected, "float_tol": self.float_tol, "procedure": procedure, "uses_codes": uses_lookup,
            "input": rows, "material_ids": [m.id], "reference_program": None, "operator_item": m.id,
        }
        reference = f"```json\n{json.dumps(expected, ensure_ascii=False)}\n```"
        if not StructSchemaScorer().score(spec, reference, tool_calls=trace).passed:
            return "reference_fails_scorer"
        prompt = task_prompt(pv, m.text or "", rows, None, schema, shown_codes, procedure)
        return Task(task_id="struct-eval-" + content_hash({"kind": KIND, "spec": spec, "prompt": prompt}), gen=0,
                    domain=pv.id, kind=KIND, prompt=prompt, verifier_spec=spec, proposer_ckpt="", seed=0)

    def _eval_procedure(self, pv: ProfileView, meta: Mapping[str, Any], verifier: Mapping[str, Any], expected: Any,
                        codes: Mapping[str, Any], schema: Any) -> tuple[dict[str, Any], list[dict[str, Any]]] | str:
        allowed = [n for n in toolsim.STATE_TOOL_NAMES if n in pv.tools]
        history = verifier.get("tool_history") or []
        if not isinstance(history, list) or not all(isinstance(c, Mapping) and isinstance(c.get("name"), str)
                                                    and isinstance(c.get("arguments", {}), Mapping) for c in history):
            return "bad_tool_history"
        names = [str(c["name"]) for c in history]
        if any(n not in allowed for n in names):
            return "tool_not_allowed"
        order = list(dict.fromkeys(names))
        req = [str(n) for n in meta.get("required_sequence") or order]
        forb = [str(n) for n in meta.get("forbidden_tools")
                or [n for n in ("delete_record",) if n in allowed and n not in names]]
        if set(req) & set(forb) or any(n not in allowed for n in req + forb):
            return "procedure_contradiction"
        puts = [c for c in history if c["name"] == "put_record"]
        tables = list(dict.fromkeys(str((c.get("arguments") or {}).get("table") or "") for c in puts))
        target = str(meta.get("target_table") or (tables[0] if len(tables) == 1 else ""))
        if not target:
            return "no_target_table"
        field_ = meta.get("records_field")
        if field_ is None and isinstance(expected, dict):
            field_ = next((k for k, v in expected.items() if isinstance(v, list) and v
                           and all(isinstance(r, dict) for r in v)), None)
        key_field = str(meta.get("key_field") or "id")
        initial = {"tables": {target: dict(meta.get("initial_records") or {})}, "codes": dict(codes),
                   "required_fields": {target: _item_required(schema, field_)}}
        store = toolsim.RecordStore(initial, allowed=allowed)
        trace = []
        for c in history:
            res = store.call(c["name"], dict(c.get("arguments") or {}))
            trace.append({"name": c["name"], "arguments": dict(c.get("arguments") or {}), "status": res.status})
        if any(c["status"] != "ok" for c in trace):
            return "operator_trace_fails"
        state = store.state()
        want = verifier.get("expected_state")
        if want is not None:
            want_tables = want.get("tables", want) if isinstance(want, Mapping) else None
            if not isinstance(want_tables, Mapping) or not json_equal(state["tables"], {
                    t: {k: recs[k] for k in sorted(recs)} for t, recs in sorted(want_tables.items())}):
                return "expected_state_mismatch"
            if isinstance(want, Mapping) and "committed" in want and bool(want["committed"]) != state["committed"]:
                return "expected_state_mismatch"
        procedure = {"initial_state": initial, "allowed": allowed, "required_sequence": req, "forbidden": forb,
                     "expected_state": state, "target_table": target, "key_field": key_field,
                     "lookup_tables": sorted({str((c.get("arguments") or {}).get("table"))
                                              for c in history if c["name"] == "lookup_code"}),
                     "min_calls": len(trace), "simulator": toolsim.STATE_VERSION}
        return procedure, trace

    def eval_attempt_needs_tools(self, task: Task) -> bool:
        return bool(task.verifier_spec.get("procedure"))

    # -- attempts ----------------------------------------------------------------------------------
    @staticmethod
    def tool_specs(task: Task) -> list[dict] | None:
        """The tools a solver of ``task`` is offered (None for a plain task): what SELECT / TRAIN must
        declare when they render its episodes."""
        proc = task.verifier_spec.get("procedure")
        return toolsim.state_tool_specs(proc["allowed"]) if proc else None

    async def attempt(self, client: Any, task: Task, *, config: InferenceConfig, seed: int, ckpt: str,
                      role: Role = Role.student, level: int = 0,
                      messages: list[dict] | None = None) -> Attempt:
        """One completion for a plain task; for a procedure task one episode of the function-calling
        loop on a fresh ``RecordStore`` (at most ``config.max_tool_calls`` executed calls, the turns
        sharing ``config.max_tokens``), returned as one ``Attempt`` whose ``tool_calls`` hold
        ``{"turn", "attempt_id", "id", "name", "arguments", "status", "content", "turn_sha256"}``."""
        spec = self._spec(task, TYPE)
        proc = spec.get("procedure")
        if not proc:
            return await super().attempt(client, task, config=config, seed=seed, ckpt=ckpt, role=role, level=level,
                                         messages=messages)
        if proc.get("simulator") != toolsim.STATE_VERSION:
            raise ValueError(f"task {task.task_id} was made for record store {proc.get('simulator')!r}, "
                             f"this is {toolsim.STATE_VERSION!r}")
        store = toolsim.RecordStore(proc["initial_state"], allowed=proc["allowed"])
        offered = toolsim.state_tool_specs(proc["allowed"]) if config.max_tool_calls > 0 else None
        convo: list[dict] = [dict(m) for m in messages] if messages is not None \
            else [{"role": "user", "content": task.prompt}]
        trace: list[dict[str, Any]] = []
        used = n_api = 0
        wall = gpu = 0.0
        text = ""
        calls_left = config.max_tool_calls
        for turn in range(config.max_tool_calls + 1):
            remaining = config.max_tokens - used
            if remaining < min(MIN_TURN_TOKENS, config.max_tokens):
                break
            turn_cfg = config if remaining == config.max_tokens else \
                InferenceConfig(**{**config.model_dump(), "max_tokens": remaining})
            kw = {"task_id": f"{task.task_id}/turn{turn}", "prompt": task.prompt, "config": turn_cfg,
                  "seed": derive_seed(seed, task.task_id, "turn", turn), "role": role, "level": level,
                  "ckpt": ckpt, "messages": convo, "tools": offered}
            full = getattr(client, "complete_full", None)
            if full is None:
                att, reasoning = await client.complete(**kw), ""
            else:
                got = await full(**kw)
                att, reasoning = got.attempt, got.reasoning or ""
            n_api += att.n_api_calls
            used += att.out_tokens
            wall += att.wall_s
            gpu += att.gpu_s
            if not att.tool_calls:
                text = att.text
                break
            sent = turn_message(att.text, reasoning, att.tool_calls)
            digest = turn_digest(sent)
            convo = convo + [sent]
            stop = False
            for raw in att.tool_calls:
                call_id, name, arguments, problem = toolsim.parse_openai_call(raw)
                if calls_left <= 0:
                    result = toolsim.ToolResult("rejected", error="no tool calls left")
                elif problem:
                    result = toolsim.ToolResult("rejected", error=problem)
                else:
                    result = store.call(name, arguments)
                calls_left -= 1
                content = result.content()
                if len(content) > MAX_TOOL_CONTENT_CHARS:
                    content = json.dumps({"error": "the result is too long to show"})
                raw_args = raw.get("function", {}).get("arguments") if isinstance(raw, dict) \
                    and isinstance(raw.get("function"), dict) else None
                trace.append({"turn": turn, "attempt_id": att.attempt_id, "id": call_id, "name": name,
                              "arguments": raw_args if isinstance(raw_args, (str, dict)) else None,
                              "status": result.status, "content": content, "turn_sha256": digest})
                convo.append({"role": "tool", "tool_call_id": call_id, "content": content})
                stop = stop or result.status == "rejected"
            if stop and self.stop_on_rejected_call:
                break
        return Attempt(
            attempt_id=attempt_id_for(task_id=task.task_id, ckpt=ckpt, role=role, config=config, level=level,
                                      seed=seed),
            task_id=task.task_id, ckpt=ckpt, role=role, config=config, level=level, text=text,
            tool_calls=tuple(trace), n_api_calls=n_api, out_tokens=min(used, config.max_tokens), wall_s=wall,
            gpu_s=gpu, seed=seed,
        )

    # -- answers --------------------------------------------------------------------------------------
    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "",
               tool_calls: Sequence[Mapping[str, Any]] | None = None) -> Verdict:
        """Score with the profile's scorer. A procedure task without its trace fails the procedure checks."""
        self._spec(task, TYPE)
        return scorers.score_answer(task.verifier_spec, attempt_text, attempt_id=attempt_id,
                                    tool_calls=tool_calls or ())

    def verify_attempt(self, task: Task, attempt: Attempt) -> Verdict:
        return self.verify(task, attempt.text, attempt_id=attempt.attempt_id, tool_calls=attempt.tool_calls)
