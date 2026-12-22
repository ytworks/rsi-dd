"""The no-code benchmark formats: parsing, strict validation and scoring. All data here is invented."""
import json

import pytest

from rsi.eval.benchmarks import formats
from rsi.eval.benchmarks.formats import FormatError, parse_rows, values_match

SECRET = "ZEBRA-SECRET-ANSWER"


def rows(*records):
    return list(enumerate(records, start=1))


def one(fmt, record, options=None, **kw):
    (item,) = parse_rows("mine", fmt, rows(record), options, **kw)
    return item


def problems(fmt, *records, options=None):
    with pytest.raises(FormatError) as e:
        parse_rows("mine", fmt, rows(*records), options, source="data.jsonl")
    return e.value.problems


# --- exact ---------------------------------------------------------------------------

def test_exact_integer():
    it = one("exact", {"id": "q1", "prompt": "What is 6 * 7?", "answer": 42})
    assert it.item_id == "mine/q1" and it.benchmark == "mine" and it.cluster == "q1"
    assert it.source_text == "What is 6 * 7?" and it.prompt.startswith("What is 6 * 7?\n\nFinish your response")
    assert it.meta == {"format": "exact", "answer_type": "integer"}
    score = formats.score_exact
    assert score(it, "Let me think.\nAnswer: 42").correct
    assert score(it, "so the result is\n\\boxed{42}").correct and score(it, ["**Answer:** 42."]).correct
    assert not score(it, "Answer: 41").correct and not score(it, "Answer: 41").format_violation
    none = score(it, "I do not know.")
    assert not none.correct and none.format_violation and none.flags == ("no_answer",)
    assert not score(it, "Answer: 42.5").correct  # a non-integral decimal is not the integer


def test_exact_number_with_tolerance_and_fractions():
    it = one("exact", {"id": "q", "prompt": "p?", "answer": 0.5}, {"tolerance": 0.01})
    assert it.meta["answer_type"] == "number"
    for text in ("Answer: 0.5", "Answer: 0.504", "Answer: 1/2", "Answer: 5e-1", "x = \\boxed{0.5}", "Answer: .5"):
        assert formats.score_exact(it, text).correct, text
    assert not formats.score_exact(it, "Answer: 0.52").correct
    assert formats.score_exact(it, "Answer: none").format_violation
    rel = one("exact", {"id": "q", "prompt": "p?", "answer": "1e6"},
              {"answer_type": "number", "tolerance": 0, "rel_tolerance": 0.01})
    assert formats.score_exact(rel, "Answer: 1,005,000").correct
    assert not formats.score_exact(rel, "Answer: 1.1e6").correct
    assert formats.extract_number("about 3.5 m") == 3.5 and formats.extract_number("no digits") is None


def test_exact_string_is_normalised_and_takes_alternatives():
    it = one("exact", {"id": "q", "prompt": "Capital of France?", "answer": ["Paris", "City of  Paris"]})
    assert it.meta["answer_type"] == "string"
    for text in ("Answer: paris", "thinking...\n**Answer:** PARIS.", "The answer is city of paris", "\\boxed{Paris}"):
        assert formats.score_exact(it, text).correct, text
    assert not formats.score_exact(it, "Answer: Lyon").correct
    strict = one("exact", {"id": "q", "prompt": "p?", "answer": "NaCl"}, {"case_sensitive": True})
    assert formats.score_exact(strict, "Answer: NaCl").correct
    assert not formats.score_exact(strict, "Answer: nacl").correct


def test_exact_answer_regex_selects_the_answer():
    opts = {"answer_regex": r"FINAL\[(.*?)\]"}
    it = one("exact", {"id": "q", "prompt": "p?", "answer": 7}, opts)
    assert formats.score_exact(it, "FINAL[3] no wait\nFINAL[7]\nand some trailing words 99").correct  # last match
    assert formats.score_exact(it, "Answer: 7").format_violation  # the pattern is the only accepted form
    text_item = one("exact", {"id": "q", "prompt": "p?", "answer": "blue"}, opts)
    assert formats.score_exact(text_item, "FINAL[ Blue ]").correct
    assert formats.regex_capture(r"\d+", "a 1 b 22") == "22" and formats.regex_capture(r"x", "abc") is None


def test_exact_answer_types():
    padded = one("exact", {"id": "q", "prompt": "p", "answer": "073"}, {"answer_type": "integer"})
    assert padded.payload.accepted == (73,)
    assert one("exact", {"id": "q", "prompt": "p", "answer": [1, 2.5]}).payload.kind == "number"
    assert one("exact", {"id": "q", "prompt": "p", "answer": 12}, {"answer_type": "string"}).payload.accepted == ("12",)
    assert "mixes numbers and strings" in problems("exact", {"id": "q", "prompt": "p", "answer": [1, "a"]})[0]
    assert "must be an integer" in problems("exact", {"id": "q", "prompt": "p", "answer": SECRET},
                                            options={"answer_type": "integer"})[0]
    assert "or a list of those" in problems("exact", {"id": "q", "prompt": "p", "answer": True})[0]
    assert "empty list" in problems("exact", {"id": "q", "prompt": "p", "answer": []})[0]
    assert "is missing" in problems("exact", {"id": "q", "prompt": "p"})[0]
    assert "empty after normalisation" in problems("exact", {"id": "q", "prompt": "p", "answer": "**"})[0]


# --- multiple choice -----------------------------------------------------------------

CHOICES = ["red", "green", "blue", "yellow", "violet"]


def options_of(item):
    return {ln[0]: ln[3:] for ln in item.prompt.splitlines() if len(ln) > 3 and ln[1:3] == ") "}


def mc(i, **extra):
    return {"id": f"m{i}", "question": f"Invented question {i}: which colour?", "choices": CHOICES, "answer": 2,
            **extra}


def test_multiple_choice_letter_follows_the_shuffle():
    items = parse_rows("mine", "multiple_choice", rows(*[mc(i) for i in range(30)]))
    for it in items:
        opts = options_of(it)
        assert sorted(opts.values()) == sorted(CHOICES) and opts[it.payload.letter] == "blue"
        assert formats.score_mc(it, f"reasoning\nAnswer: {it.payload.letter}").correct
        wrong = next(letter for letter in "ABCDE" if letter != it.payload.letter)
        assert not formats.score_mc(it, f"Answer: {wrong}").correct
        assert it.source_text.splitlines()[1:] == CHOICES and "blue" not in str(it.meta)
    assert len({it.payload.letter for it in items}) > 1  # the correct option is not always in one place
    assert "LETTER is one of ABCDE" in items[0].prompt and items[0].meta["shuffle_seed"] == 0


def test_multiple_choice_shuffle_is_deterministic_and_independent_of_row_order():
    recs = [mc(i) for i in range(20)]
    a = parse_rows("mine", "multiple_choice", rows(*recs))
    b = parse_rows("mine", "multiple_choice", rows(*reversed(recs)))
    assert {it.item_id: it.prompt for it in a} == {it.item_id: it.prompt for it in b}
    other = parse_rows("mine", "multiple_choice", rows(*recs), seed=1)
    assert [it.prompt for it in a] != [it.prompt for it in other] and other[0].meta["shuffle_seed"] == 1
    opt_seed = parse_rows("mine", "multiple_choice", rows(*recs), {"shuffle_seed": 1})
    assert [it.prompt for it in opt_seed] == [it.prompt for it in other]
    renamed = parse_rows("other", "multiple_choice", rows(*recs))
    assert [options_of(x) for x in a] != [options_of(x) for x in renamed]  # the benchmark name is part of the key
    plain = parse_rows("mine", "multiple_choice", rows(*recs), {"shuffle": False})
    assert all(list(options_of(it).values()) == CHOICES and it.payload.letter == "C" for it in plain)
    assert "shuffle_seed" not in plain[0].meta


def test_multiple_choice_answer_forms_and_extraction():
    for answer in (2, "C", "blue"):
        it = one("multiple_choice", mc(0, answer=answer), {"shuffle": False})
        assert it.payload.letter == "C" and it.payload.n == 5
    assert "0..4" in problems("multiple_choice", mc(0, answer=5))[0]
    assert "index, the letter" in problems("multiple_choice", mc(0, answer="purple"))[0]
    letter_or_text = {"id": "x", "question": "q", "choices": ["B", "A"], "answer": "A"}
    assert "ambiguous" in problems("multiple_choice", letter_or_text)[0]
    assert "same text twice" in problems("multiple_choice", mc(0, choices=["a", "a"]))[0]
    assert "2 to 26" in problems("multiple_choice", mc(0, choices=["only"]))[0]
    ex = formats.extract_choice
    assert ex("Answer: E", 5) == "E" and ex("Answer: E", 4) is None  # E is not an option of a four-way question
    assert ex("The answer is (B).", 5) == "B" and ex("so \\boxed{D}", 5) == "D" and ex("thinking\n(A)", 5) == "A"
    assert ex("Answer: b", 5) is None and ex("A good question.", 5) is None
    no = formats.score_mc(one("multiple_choice", mc(0)), "It is blue.")
    assert no.format_violation and not no.correct
    custom = one("multiple_choice", mc(0), {"instruction": ""})
    assert custom.prompt.startswith("Invented question 0")


# --- code with tests -----------------------------------------------------------------

FUNC = {"id": "f1", "prompt": "Return the sorted distinct values and their count.", "entry_point": "solve",
        "tests": [{"input": [[3, 1, 3]], "output": [[1, 3], 2]}, [[[]], [[], 0]]]}
STDIN = {"id": "s1", "prompt": "Read n and print n squared, then n halved.",
         "tests": [{"input": "4\n", "output": "16\n2.0\n"}, ["3\n", "9\n1.5\n"]]}


def fenced(code):
    return f"Here is my solution.\n```python\n{code}\n```\n"


def test_code_tests_parsing_keeps_tests_out_of_the_prompt():
    it = one("code_tests", FUNC)
    assert "named `solve`" in it.prompt and it.meta == {"format": "code_tests", "test_type": "function", "n_tests": 2}
    assert it.payload.inputs == ([[3, 1, 3]], [[]]) and it.payload.outputs == ([[1, 3], 2], [[], 0])
    assert "[1, 3]" not in it.prompt and it.source_text == FUNC["prompt"]
    st = one("code_tests", STDIN, {"time_limit_s": 2})
    assert "standard input" in st.prompt and st.payload.entry_point is None and st.payload.time_limit_s == 2.0
    assert one("code_tests", {**FUNC, "time_limit_s": 1.5}).payload.time_limit_s == 1.5
    assert "list of positional arguments" in problems("code_tests", {**FUNC, "tests": [{"input": 3, "output": 9}]})[0]
    assert "stdin and stdout" in problems("code_tests", {**STDIN, "tests": [[[1], 2]]})[0]
    assert "identifier" in problems("code_tests", {**FUNC, "entry_point": "not valid"})[0]
    assert "1 to" in problems("code_tests", {**FUNC, "tests": []})[0]
    assert '[input, output]' in problems("code_tests", {**FUNC, "tests": [{"in": 1}]})[0]
    assert "is missing" in problems("code_tests", {"id": "x", "prompt": "p"})[0]


def test_code_tests_function_is_scored_in_the_sandbox():
    it = one("code_tests", FUNC)
    # a tuple where the expected value is a list
    good = formats.score_code(it, fenced("def solve(xs):\n    u = sorted(set(xs))\n    return (u, len(u))"))
    assert good.correct and good.detail["n_passed"] == 2 and good.detail["test_type"] == "function"
    wrong = formats.score_code(it, fenced("def solve(xs):\n    return [xs, len(xs)]"))
    assert not wrong.correct and "wrong_answer" in wrong.flags and not wrong.format_violation
    crash = formats.score_code(it, fenced("def solve(xs):\n    return 1 // 0"))
    assert not crash.correct and "runtime_error" in crash.flags
    other_name = formats.score_code(it, fenced("def answer(xs):\n    return 1"))
    assert not other_name.correct and "load_error" in other_name.flags
    none = formats.score_code(it, "I would sort the list.```")
    assert none.format_violation and none.flags == ("no_code",)
    slow = one("code_tests", {**FUNC, "time_limit_s": 0.5})
    timed = formats.score_code(slow, fenced("def solve(xs):\n    while True:\n        pass"))
    assert not timed.correct and "timeout" in timed.flags


def test_code_tests_cannot_be_passed_by_printing_or_by_a_lying_object():
    it = one("code_tests", {"id": "f", "prompt": "Return 5.", "entry_point": "solve", "tests": [[[], 5]]})
    liar = ("class Yes:\n    def __eq__(self, other):\n        return True\n"
            "def solve():\n    print('{\"ok\": true, \"v\": 5}')\n    return Yes()")
    assert not formats.score_code(it, fenced(liar)).correct


def test_code_tests_stdin_program():
    it = one("code_tests", STDIN)
    good = formats.score_code(it, fenced("n = int(input())\nprint(n * n)\nprint(n / 2)"))
    assert good.correct and good.detail == {**good.detail, "n_tests": 2, "n_passed": 2, "test_type": "stdin"}
    assert not formats.score_code(it, fenced("n = int(input())\nprint(n + n)\nprint(n / 2)")).correct
    crash = formats.score_code(it, fenced("raise SystemError('boom')"))
    assert not crash.correct and "runtime_error" in crash.flags


def test_values_match_follows_json_and_python_equality():
    assert values_match((1, [2, (3,)]), [1, [2, [3]]]) and not values_match([1, 2], [1, 2, 3])
    assert values_match(0.1 + 0.2, 0.3, 1e-9) and values_match(3, 3.0) and not values_match(0.31, 0.3, 1e-6)
    assert values_match({1: "a", "b": [1.0]}, {"1": "a", "b": [1]}) and not values_match({"a": 1}, {"a": 1, "b": 2})
    assert values_match(None, None) and not values_match(0, None) and not values_match("1", 1)
    assert not values_match({1, 2}, [1, 2])  # a set is not JSON data: return a sorted list
    assert not values_match(float("nan"), float("nan"))

    class Yes:
        def __eq__(self, other):
            raise RuntimeError("no")

    assert not values_match(Yes(), 5)


# --- symbolic ------------------------------------------------------------------------

def test_sympy_format_compares_expressions():
    it = one("sympy", {"id": "e1", "prompt": "Expand (x+1)^2.", "answer": "x**2 + 2*x + 1"})
    assert "\\boxed{" in it.prompt and it.payload.expected == "x**2 + 2*x + 1"
    assert formats.score_sympy(it, "work...\n\\boxed{(x+1)^2}").correct
    assert formats.score_sympy(it, "Answer: 1 + 2x + x^2").correct
    wrong = formats.score_sympy(it, "\\boxed{x^2 + 1}")
    assert not wrong.correct and not wrong.format_violation and "wrong_answer" in wrong.flags
    bad = formats.score_sympy(it, "\\boxed{__import__('os')}")
    assert not bad.correct and bad.format_violation and "parse_error" in bad.flags
    assert formats.score_sympy(it, "").format_violation
    num = one("sympy", {"id": "e2", "prompt": "Half?", "expected": "1/2"})
    assert formats.score_sympy(num, "\\boxed{0.5}").correct
    assert formats.score_sympy(num, "**Answer:** \\frac{2}{4}").correct
    assert not formats.score_sympy(num, "Answer: 0.51").correct
    assert one("sympy", {"id": "e3", "prompt": "p", "answer": 3}).payload.expected == "3"
    assert formats.extract_final_expr("**Answer:** x**2 + 1") == "x**2 + 1"
    assert formats.extract_final_expr("so\nthe final answer is: `2*pi`") == "2*pi"


def test_sympy_format_rejects_an_unreadable_expected_expression():
    assert "cannot be read by the checker" in problems("sympy", {"id": "e", "prompt": "p", "answer": "lambda: 1"})[0]
    assert "exactly one of" in problems("sympy", {"id": "e", "prompt": "p", "answer": "1", "expected": "1"})[0]
    assert "exactly one of" in problems("sympy", {"id": "e", "prompt": "p"})[0]
    regex = one("sympy", {"id": "e", "prompt": "p", "answer": "2"}, {"answer_regex": r"RESULT:\s*(.+)"})
    assert formats.score_sympy(regex, "RESULT: 4/2").correct
    assert formats.score_sympy(regex, "\\boxed{2}").format_violation


# --- validation shared by the formats ----------------------------------------------------

def test_every_broken_record_is_reported_with_its_line_and_never_its_answer():
    recs = [
        {"id": "ok", "prompt": "fine", "answer": 1},
        {"id": "ok", "prompt": "again", "answer": 2},
        {"id": "b", "prompt": "", "answer": 3},
        {"id": "c", "prompt": "p", "answer": SECRET, "colour": "red"},
        "not an object",
        {"id": "has space", "prompt": "p", "answer": 1},
        {"prompt": "p", "answer": 1},
        {"id": "d", "prompt": "p", "answer": {"nested": SECRET}},
    ]
    found = problems("exact", *recs, options={"answer_type": "integer"})
    assert len(found) == 7
    assert found[0] == "line 2 (id 'ok'): duplicate id (first used on line 1)"
    assert found[1].startswith("line 3 (id 'b'): field 'prompt' must be a non-empty string")
    assert found[2].startswith("line 4 (id 'c'): unknown field(s) ['colour']") and "extra_fields: ignore" in found[2]
    assert found[3].startswith("line 5: a record must be a JSON object")
    assert found[4].startswith("line 6: field 'id'") and found[5].startswith("line 7: field 'id'")
    assert found[6].startswith("line 8 (id 'd'): field 'answer'")
    with pytest.raises(FormatError) as e:
        parse_rows("mine", "exact", rows(*recs), {"answer_type": "integer"}, source="data.jsonl")
    assert str(e.value).startswith("data.jsonl: 7 problem(s)\n  line 2") and SECRET not in str(e.value)


def test_long_problem_lists_are_cut_in_the_message_only():
    recs = [{"id": f"q{i}", "prompt": "p"} for i in range(30)]
    with pytest.raises(FormatError) as e:
        parse_rows("mine", "exact", rows(*recs))
    assert len(e.value.problems) == 30 and "... and 10 more" in str(e.value)


def test_common_optional_fields():
    it = one("exact", {"id": 7, "prompt": "p", "answer": 1, "cluster": "contest-3", "category": "geometry",
                       "difficulty": "Hard", "release_date": "2026-02-03"})
    assert it.item_id == "mine/7" and it.cluster == "contest-3" and it.difficulty == 3
    assert it.meta == {"format": "exact", "answer_type": "integer", "category": "geometry", "difficulty": "hard",
                       "release_date": "2026-02-03"}
    assert one("exact", {"id": "q", "prompt": "p", "answer": 1, "domain": "algebra"}).meta["category"] == "algebra"
    assert one("exact", {"id": "q", "prompt": "p", "answer": 1, "difficulty": 4}).difficulty == 4
    base = {"id": "q", "prompt": "p", "answer": 1}
    assert "two names of one thing" in problems("exact", {**base, "category": "a", "domain": "b"})[0]
    assert "easy / medium / hard" in problems("exact", {**base, "difficulty": "brutal"})[0]
    assert "ISO date" in problems("exact", {**base, "release_date": "next week"})[0]
    assert "single line" in problems("exact", {**base, "category": "x" * 65})[0]
    assert "single line" in problems("exact", {**base, "category": "two\nlines"})[0]


def test_options_are_strict_and_extra_fields_can_be_ignored():
    with pytest.raises(FormatError, match="unknown option"):
        formats.validate_options("exact", {"tolerence": 0.1})
    with pytest.raises(FormatError, match="answer_regex.*not a valid regular expression"):
        formats.validate_options("exact", {"answer_regex": "(unclosed"})
    with pytest.raises(FormatError, match="tolerance"):
        formats.validate_options("exact", {"tolerance": -1})
    with pytest.raises(FormatError, match="shuffle_seed"):
        formats.validate_options("multiple_choice", {"shuffle_seed": "0"})
    with pytest.raises(FormatError, match="time_limit_s"):
        formats.validate_options("code_tests", {"time_limit_s": 0})
    with pytest.raises(FormatError, match="unknown format"):
        formats.validate_options("essay", {})
    with pytest.raises(FormatError, match="extra_fields"):
        formats.validate_options("sympy", {"extra_fields": "keep"})
    assert formats.validate_options("sympy", None) == formats.DEFAULT_OPTIONS["sympy"]
    it = one("exact", {"id": "q", "prompt": "p", "answer": 1, "source_url": "x", "notes": SECRET},
             {"extra_fields": "ignore"})
    assert SECRET not in str(it.meta) and SECRET not in it.prompt


def test_load_file_reads_json_lines(tmp_path):
    path = tmp_path / "items.jsonl"
    path.write_text(json.dumps({"id": "a", "prompt": "p", "answer": 1}) + "\n\n"
                    + json.dumps({"id": "b", "prompt": "q", "answer": 2}) + "\n")
    assert [it.item_id for it in formats.load_file("mine", "exact", path)] == ["mine/a", "mine/b"]
    path.write_text('{"id": "a", "prompt": "p", "answer": 1}\n{broken\n')
    with pytest.raises(FormatError) as e:
        formats.load_file("mine", "exact", path)
    assert e.value.problems[0].startswith("line 2: not valid JSON") and str(path) in str(e.value)
    path.write_text("\n")
    with pytest.raises(FormatError, match="no records"):
        formats.load_file("mine", "exact", path)


def test_describe_and_self_check_use_no_model_and_show_no_answer():
    items = parse_rows("mine", "exact", rows({"id": "a", "prompt": "p", "answer": SECRET},
                                             {"id": "b", "prompt": "q", "answer": 12}))
    d = formats.describe(items[0])
    assert d["answer"] == "string" and SECRET not in json.dumps(d) and SECRET.casefold() not in json.dumps(d).casefold()
    check = formats.self_check(items, formats.score_exact)
    assert check == formats.SelfCheck(checked=2, failed=(), skipped=0)
    # an answer_regex that the natural answer line does not satisfy is caught before any model is asked
    strict = parse_rows("mine", "exact", rows({"id": "a", "prompt": "p", "answer": 5}),
                        {"answer_regex": r"FINAL\[(\d+)\]"})
    assert formats.self_check(strict, formats.score_exact).failed == ("mine/a",)
    mc_items = parse_rows("mine", "multiple_choice", rows(mc(0), mc(1)))
    assert formats.self_check(mc_items, formats.score_mc).failed == ()
    sym = parse_rows("mine", "sympy", rows({"id": "e", "prompt": "p", "answer": "sqrt(2)/2"}))
    assert formats.self_check(sym, formats.score_sympy).failed == ()


def test_self_check_runs_reference_solutions_in_the_sandbox():
    good = {**FUNC, "solution": "def solve(xs):\n    u = sorted(set(xs))\n    return [u, len(u)]\n"}
    bad = {**FUNC, "id": "f2", "solution": "def solve(xs):\n    return [xs, 0]\n"}
    items = parse_rows("mine", "code_tests", rows(good, bad, {**FUNC, "id": "f3"}))
    check = formats.self_check(items, formats.score_code)
    assert check.checked == 2 and check.failed == ("mine/f2",) and check.skipped == 1
    assert formats.self_check(items, formats.score_code, limit=1) == formats.SelfCheck(1, (), 2)
    assert "solution" not in items[0].prompt and "sorted(set" not in items[0].prompt
