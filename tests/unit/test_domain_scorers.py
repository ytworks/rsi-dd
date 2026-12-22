import json

import pytest

from rsi.domain import scorers as sc
from rsi.verify import toolsim

DOC = ("住所変更の手続き\n"
       "転居した職員は、転居日から5営業日以内に住所変更届を人事課へ提出する。\n"
       "提出が遅れる場合は、所属長の承認を得れば提出期限を7営業日まで延長できる。\n"
       "通勤手当の再計算は、届の受理後に経理課が行う。\n")
EVIDENCE = "転居日から5営業日以内に住所変更届を人事課へ提出する。"
OTHER = "所属長の承認を得れば提出期限を7営業日まで延長できる。"


def doc_spec(**over):
    start = DOC.index(EVIDENCE)
    spec = {"type": "domain.doc_qa", "scorer": "doc_grounded", "scorer_version": sc.DocGroundedScorer.version,
            "language": "ja", "abstain": ["保留", "不明"], "answerable": True,
            "reference": {"value": "5営業日", "source_id": "manual/addr", "source_version": "2026-11",
                          "span": [start, start + len(EVIDENCE)]},
            "document": DOC}
    spec.update(over)
    return spec


def answer(value, source="manual/addr", version="2026-11", evidence=EVIDENCE):
    obj = {"answer": value, "source_id": source, "version": version, "evidence": evidence}
    return "考えた結果です。\n" + json.dumps({k: v for k, v in obj.items() if v is not None}, ensure_ascii=False)


def score(spec, text, calls=()):
    return sc.score_answer(spec, text, attempt_id="a1", tool_calls=calls)


# --- normalisation and parsing ----------------------------------------------------------------

def test_values_are_normalised_language_aware():
    assert sc.normalize_value("「５営業日」です。", "ja") == "5営業日"
    assert sc.normalize_value("五 営業日", "ja") == "5営業日" and sc.normalize_value("十五日", "ja") == "15日"
    assert sc.normalize_value("１，２００円", "ja") == "1200円"
    assert sc.normalize_value("  Five  Business Days. ", "en") == "five business days"
    assert sc.values_match("5.0日", "５日", "ja") and not sc.values_match("6日", "5日", "ja")
    assert not sc.values_match("5", "5営業日", "ja") and not sc.values_match("", "x", "ja")
    assert sc.is_abstention("保留（根拠不足）", ["保留"], "ja") and not sc.is_abstention("保留中の申請", ["保留"], "ja")
    assert sc.abstain_tokens("ja")[0] == "保留" and sc.abstain_tokens("en", "n/a") == ("n/a",)


def test_quotes_are_found_in_the_original_offsets():
    spans = sc.find_spans(DOC, "転居日から ５営業日以内に")
    assert len(spans) == 1 and DOC[spans[0][0]:spans[0][1]] == "転居日から5営業日以内に"
    assert sc.find_spans(DOC, "提出期限を10営業日") == [] and sc.find_spans(DOC, "") == []
    assert len(sc.find_spans(DOC, "営業日")) == 2


def test_answers_are_parsed_from_json_or_labelled_lines():
    assert sc.parse_citation(answer("5営業日"))["source_id"] == "manual/addr"
    lines = "回答: 5営業日\n**出典**: manual/addr\n版：2026-11\n根拠: " + EVIDENCE
    assert sc.parse_citation(lines) == {"value": "5営業日", "source_id": "manual/addr", "version": "2026-11",
                                        "evidence": EVIDENCE}
    assert sc.parse_citation("no answer here") is None
    assert sc.parse_json_answer("x\n```json\n[1, {\"a\": 2}]\n```\n") == (True, [1, {"a": 2}])
    assert sc.parse_json_answer('the result is {"a": 1} and then [2]') == (True, [2])
    assert sc.parse_json_answer("nothing") == (False, None)
    assert sc.json_equal({"a": 1, "b": [1.0]}, {"b": [1], "a": 1}) and not sc.json_equal(True, 1)


# --- doc_grounded ----------------------------------------------------------------------------------

def test_a_grounded_answer_passes_in_any_notation():
    for value in ("5営業日", "５営業日", "五営業日です"):
        v = score(doc_spec(), answer(value))
        assert v.passed and v.flags == () and v.verifier_id == "domain.doc_grounded"
    assert score(doc_spec(), answer("5営業日", evidence="5営業日以内に住所変更届")).passed     # a shorter quote inside


def test_wrong_evidence_is_rejected():
    # the right value, but the quoted passage is another one / not in the document / from another version
    assert score(doc_spec(), answer("5営業日", evidence=OTHER)).flags == ("evidence_mismatch",)
    assert score(doc_spec(), answer("5営業日", evidence="転居日から3営業日以内に届を出す")).flags == ("evidence_not_found",)
    assert score(doc_spec(), answer("5営業日", version="2025-04")).flags == ("wrong_version",)
    assert score(doc_spec(), answer("5営業日", source="manual/pay")).flags == ("wrong_source",)
    assert score(doc_spec(), answer("5営業日", evidence=None)).flags == ("missing_citation",)
    assert score(doc_spec(), answer("5営業日", evidence="営業日")).flags == ("evidence_too_short",)
    assert score(doc_spec(), answer("5営業日", evidence=DOC)).flags == ("evidence_too_long",)


def test_a_plausible_wrong_answer_is_rejected():
    v = score(doc_spec(), answer("7営業日", evidence=OTHER))
    assert not v.passed and set(v.flags) == {"wrong_answer", "evidence_mismatch"}
    assert score(doc_spec(), answer("7営業日")).flags == ("wrong_answer",)        # well cited, wrong value


@pytest.mark.parametrize("quote", ["。\n提出が遅れる場合", "する。\n提出が遅れる場合", "住所変更届を人事課へ"])
def test_a_quote_must_support_the_answer(quote):
    assert score(doc_spec(), answer("5営業日", evidence=quote)).flags == ("evidence_mismatch",)


@pytest.mark.parametrize("number", ["1e400", "-1e400", "NaN", "Infinity", "-Infinity"])
def test_nonfinite_answer_is_not_a_match(number):
    spec = {**struct_spec(False), "expected": {"x": 17}, "schema": {"type": "object"}, "float_tol": 1e-9}
    assert score(spec, '{"x": 17.000000001}').passed
    assert score(spec, '{"x": ' + number + '}').flags == ("schema_violation", "wrong_answer")
    assert not sc.json_equal(10 ** 400, 17.0, 1e-9)


def test_asserting_on_insufficient_evidence_is_rejected_and_only_abstention_passes():
    spec = doc_spec(answerable=False, reference=None, document=None)
    assert score(spec, answer("5営業日")).flags == ("should_abstain",)
    assert score(spec, '{"answer": "保留"}').passed
    assert score(spec, "回答: 不明").passed
    assert score(doc_spec(), '{"answer": "保留"}').flags == ("unwarranted_abstention",)
    assert score(doc_spec(), "").flags == ("no_answer",)


def test_scoring_refuses_specs_of_another_scorer_version_or_an_unknown_scorer():
    with pytest.raises(sc.ScorerError, match="made for scorer doc_grounded"):
        score(doc_spec(scorer_version="0.1"), answer("5営業日"))
    with pytest.raises(sc.ScorerError, match="unknown scorer"):
        score(doc_spec(scorer="nope"), answer("5営業日"))
    assert {"doc_grounded", "struct_schema"} <= set(sc.SCORERS)


# --- struct_schema ------------------------------------------------------------------------------------

SCHEMA = {"type": "array", "items": {"type": "object", "required": ["id", "pref", "amount"],
                                     "additionalProperties": False,
                                     "properties": {"id": {"type": "string", "pattern": "^C[0-9]{3}$"},
                                                    "pref": {"type": "string"},
                                                    "amount": {"type": "integer", "minimum": 0}}}}
OUT = [{"id": "C001", "pref": "東京都", "amount": 1200}, {"id": "C002", "pref": "大阪府", "amount": 300}]
ALLOWED = list(toolsim.STATE_TOOL_NAMES)
INITIAL = {"tables": {"customers": {"C001": {"id": "C001", "pref": "?", "amount": 0}}},
           "codes": {"pref": {"13": "東京都", "27": "大阪府"}},
           "required_fields": {"customers": ["id", "pref", "amount"]}}


def expected_state():
    store = toolsim.RecordStore(INITIAL, allowed=ALLOWED)
    for rec in OUT:
        store.call("put_record", {"table": "customers", "key": rec["id"], "record": rec})
    store.call("commit", {})
    return store.state()


def struct_spec(procedure=True):
    proc = {"initial_state": INITIAL, "allowed": ALLOWED, "expected_state": expected_state(),
            "required_sequence": ["lookup_code", "validate_record", "put_record", "commit"],
            "forbidden": ["delete_record"]}
    return {"type": "domain.struct_transform", "scorer": "struct_schema",
            "scorer_version": sc.StructSchemaScorer.version, "schema": SCHEMA, "expected": OUT,
            "procedure": proc if procedure else None}


def call(name, status="ok", **arguments):
    return {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False), "status": status}


def good_trace():
    return [call("lookup_code", table="pref", code="13"), call("lookup_code", table="pref", code="27"),
            *[c for r in OUT for c in (call("validate_record", table="customers", record=r),
                                       call("put_record", table="customers", key=r["id"], record=r))],
            call("commit")]


def as_answer(value):
    return "変換結果:\n```json\n" + json.dumps(value, ensure_ascii=False) + "\n```"


def test_a_schema_valid_equal_output_passes_without_procedure():
    spec = struct_spec(procedure=False)
    assert score(spec, as_answer(list(reversed(OUT)))).flags == ("wrong_answer",)      # order matters
    assert score(spec, as_answer([{**r} for r in OUT])).passed
    bad = [{**OUT[0], "amount": -1}, OUT[1]]
    assert set(score(spec, as_answer(bad)).flags) == {"schema_violation", "wrong_answer"}
    assert score(spec, "no json").flags == ("parse_error",) and score(spec, "").flags == ("no_answer",)


def test_the_procedure_and_the_final_state_are_checked():
    spec = struct_spec()
    assert score(spec, as_answer(OUT), good_trace()).passed
    assert score(spec, as_answer(OUT)).flags == ("missing_required_call", "wrong_final_state")   # no trace


def test_a_correct_final_value_through_a_forbidden_procedure_is_rejected():
    # delete the stale record, then write: same final state and the same output, but delete is forbidden
    trace = good_trace()
    trace.insert(2, call("delete_record", table="customers", key="C001"))
    spec = struct_spec()
    state, consistent = sc.replay_trace(INITIAL, ALLOWED, trace)
    assert consistent and state == spec["procedure"]["expected_state"]
    v = score(spec, as_answer(OUT), trace)
    assert not v.passed and v.flags == ("forbidden_tool", "forbidden_tool:delete_record")


def test_order_allowed_tools_rejected_calls_and_tampered_traces_fail():
    spec = struct_spec()
    no_validate = [c for c in good_trace() if c["name"] != "validate_record"]
    assert score(spec, as_answer(OUT), no_validate).flags == ("missing_required_call",)
    no_commit = good_trace()[:-1]
    assert set(score(spec, as_answer(OUT), no_commit).flags) == {"missing_required_call", "wrong_final_state"}
    narrow = {**spec, "procedure": {**spec["procedure"], "allowed": [n for n in ALLOWED if n != "lookup_code"]}}
    assert "tool_not_allowed" in score(narrow, as_answer(OUT), good_trace()).flags
    rejected = good_trace() + [call("drop_table", status="rejected")]
    assert set(score(spec, as_answer(OUT), rejected).flags) == {"rejected_tool_call", "tool_not_allowed"}
    tampered = good_trace()
    tampered[0] = {**tampered[0], "status": "error"}                      # the store answers ok
    assert "trace_mismatch" in score(spec, as_answer(OUT), tampered).flags


def test_the_record_store_is_deterministic_and_rejects_bad_calls():
    store = toolsim.RecordStore(INITIAL, allowed=[n for n in ALLOWED if n != "delete_record"])
    assert store.call("delete_record", {"table": "customers", "key": "C001"}).status == "rejected"
    assert store.call("put_record", {"table": "customers", "key": "X", "record": "no"}).status == "rejected"
    assert store.call("lookup_code", {"table": "pref", "code": "99"}).status == "error"
    assert store.call("validate_record", {"table": "customers", "record": {"id": "C9"}}).value == {
        "valid": False, "missing": ["pref", "amount"]}
    assert store.call("commit", {}).status == "ok"
    assert store.call("put_record", {"table": "customers", "key": "X", "record": {}}).status == "error"
    assert store.state()["committed"] is True and INITIAL["tables"]["customers"]["C001"]["pref"] == "?"
    names = [s["function"]["name"] for s in toolsim.state_tool_specs(["commit", "lookup_code"])]
    assert names == ["lookup_code", "commit"]
