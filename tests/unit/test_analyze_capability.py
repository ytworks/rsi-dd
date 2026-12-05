import itertools
from types import SimpleNamespace

from rsi.analyze import capability as cap
from rsi.analyze import failure_taxonomy as ft
from rsi.analyze.capability import LadderRun, Row, build_profile, difficulty_band

CAP = 1000


_ids = itertools.count()


def row(task, *, family="azr", kind="deduction", d=0.5, role="student", level=0, passed=True, tokens=100,
        flags=None, aid=None, wall=1.0):
    flags = () if passed else (("wrong_answer",) if flags is None else flags)
    failure = ft.classify(passed=passed, flags=flags, out_tokens=tokens, max_tokens=CAP)
    return Row(task_id=task, family=family, domain="code" if family == "azr" else family, kind=kind,
               est_difficulty=d, role=role, level=level, attempt_id=aid or f"auto{next(_ids)}", passed=passed,
               out_tokens=tokens, max_tokens=CAP, reasoning_effort=0.7, wall_s=wall, failure=failure)


def test_difficulty_bands():
    assert [difficulty_band(x) for x in (0.0, 0.19, 0.2, 0.5, 0.99, 1.0, 7, -1, None)] == [
        "0.0-0.2", "0.0-0.2", "0.2-0.4", "0.4-0.6", "0.8-1.0", "0.8-1.0", "0.8-1.0", "0.0-0.2", "na"]


def test_no_student_samples_gives_the_default_profile():
    p = build_profile([], gen=3, source_gen=2)
    assert p["default"] is True and p["hint"] == "" and p["hints"] == {} and p["source_gen"] == 2
    assert p["overall"]["n_attempts"] == 0 and p["self_correction"]["rate"] is None
    assert p["budget"] == {"student_cap_curve": [], "by_config": [], "cumulative": []}
    # teacher rows alone are not a profile
    assert build_profile([row("t", role="teacher", level=2)], gen=1, source_gen=0)["default"] is True


def test_groups_by_family_kind_and_difficulty():
    rows = []
    for i in range(4):  # azr deduction, d=0.5: always solved, short
        rows += [row(f"d{i}", tokens=50, wall=0.5) for _ in range(2)]
    for i in range(4):  # azr induction, d=0.9: never solved, half cut off at the cap
        rows += [row(f"i{i}", kind="induction", d=0.9, passed=False, tokens=CAP, flags=("truncated",)),
                 row(f"i{i}", kind="induction", d=0.9, passed=False, tokens=400)]
    for i in range(2):  # another family: solved on one of two samples
        rows += [row(f"m{i}", family="math_sympy", kind="math", d=0.3, tokens=200),
                 row(f"m{i}", family="math_sympy", kind="math", d=0.3, passed=False, tokens=300,
                     flags=("parse_error",))]
    p = build_profile(rows, gen=1, source_gen=0)
    o = p["overall"]
    assert (o["n_tasks"], o["n_attempts"]) == (10, 20) and o["pass_rate"] == 0.5 and o["truncation_rate"] == 0.2
    assert o["frac_always_solved"] == 0.4 and o["frac_never_solved"] == 0.4 and o["mean_p_s"] == 0.5
    assert o["mean_tokens_passed"] == 80.0 and o["mean_tokens_failed"] == 620.0
    assert set(p["by_family"]) == {"azr", "math_sympy"} and p["by_family"]["azr"]["pass_rate"] == 0.5
    assert p["by_family"]["math_sympy"]["mean_p_s"] == 0.5 and p["by_family"]["math_sympy"]["frac_never_solved"] == 0
    assert p["by_kind"]["induction"]["truncation_rate"] == 0.5 and p["by_kind"]["deduction"]["mean_wall_s"] == 0.5
    assert set(p["by_difficulty"]) == {"0.2-0.4", "0.4-0.6", "0.8-1.0"}
    assert p["by_domain"]["code"]["n_tasks"] == 8
    cells = {(c["family"], c["kind"], c["difficulty"]): c for c in p["cells"]}
    assert cells[("azr", "induction", "0.8-1.0")]["pass_rate"] == 0.0
    assert cells[("math_sympy", "math", "0.2-0.4")]["n_attempts"] == 4
    f = p["failures"]["student"]
    assert f["n_failed"] == 10 and f["classes"] == {"truncated": 4, "format_violation": 2, "wrong_answer": 4}
    assert f["by_family"] == {"azr": {"truncated": 4, "wrong_answer": 4}, "math_sympy": {"format_violation": 2}}
    assert f["by_kind"]["math"] == {"format_violation": 2} and f["details"] == {"format_violation": {"parse_error": 2}}
    # the hint is built from these numbers; one per family as well
    assert "0.50" in p["hint"] and "deduction 1.00" in p["hint"] and "40% were cut off" in p["hint"]
    assert "By difficulty setting: 0.2-0.4 0.50, 0.4-0.6 1.00, 0.8-1.0 0.00." in p["hint"]
    assert set(p["hints"]) == {"azr", "math_sympy"} and "math 0.50" in p["hints"]["math_sympy"]
    assert "induction" not in p["hints"]["math_sympy"] and "100% were not in the required answer format" in \
        p["hints"]["math_sympy"]


def test_teacher_ladder_and_self_correction():
    rows = [row("t1", passed=False, aid="s1"), row("t2", passed=False, aid="s2", flags=("runtime_error",))]
    # t1: two samples fail, the revision of the first passes; t2: revised twice, never solved
    rows += [row("t1", role="teacher", level=2, passed=False, aid="a", tokens=300),
             row("t1", role="teacher", level=2, passed=False, aid="b", tokens=300, flags=("parse_error",)),
             row("t1", role="teacher", level=3, passed=True, aid="c", tokens=200),
             row("t2", role="teacher", level=3, passed=False, aid="d", flags=("runtime_error",)),
             row("t2", role="teacher", level=3, passed=False, aid="e", flags=("runtime_error",)),
             row("t2", role="teacher", level=3, passed=False, aid="f", flags=("runtime_error",))]
    ladders = [LadderRun("t1", "azr", 0.5, 2, 3, True, 800, ("a", "b", "c"), (None, None, "a")),
               LadderRun("t2", "azr", 0.5, 3, 3, False, 300, ("d", "e", "f"), (None, "d", "e"))]
    p = build_profile(rows, ladders, gen=1, source_gen=0)
    assert p["teacher"] == {"n_tasks": 2, "n_solved": 1}
    lad = p["ladder"]
    assert (lad["n_runs"], lad["n_solved"], lad["tokens"], lad["tokens_per_solve"]) == (2, 1, 1100, 1100.0)
    assert lad["by_level"]["2"] == {"n_attempts": 2, "n_passed": 0, "pass_rate": 0.0, "mean_tokens": 300.0}
    assert lad["by_level"]["3"]["n_passed"] == 1
    assert lad["by_start_level"] == {"2": {"n_runs": 1, "n_solved": 1, "solve_rate": 1.0, "mean_tokens": 800.0},
                                     "3": {"n_runs": 1, "n_solved": 0, "solve_rate": 0.0, "mean_tokens": 300.0}}
    sc = p["self_correction"]
    assert (sc["n_rounds"], sc["n_fixed"]) == (3, 1) and sc["rate"] == round(1 / 3, 6)
    assert sc["by_failed_class"] == {"runtime_error": {"n_rounds": 2, "n_fixed": 0, "rate": 0.0},
                                     "wrong_answer": {"n_rounds": 1, "n_fixed": 1, "rate": 1.0}}
    assert sc["by_family"]["azr"]["n_rounds"] == 3
    assert "1 of 2 tasks the solver had missed were solved" in p["hint"] and "fixed 33%" in p["hint"]
    assert p["failures"]["teacher"]["classes"] == {"runtime_error": 3, "format_violation": 1, "wrong_answer": 1}
    # a ladder without revision links (or with attempts that were never verified) counts no rounds
    bare = [LadderRun("t1", "azr", 0.5, 2, 3, True, 800, ("a", "b", "c")),
            LadderRun("t9", "azr", 0.5, 2, 3, False, 0, ("x", "y"), (None, "x"))]
    assert build_profile(rows, bare, gen=1, source_gen=0)["self_correction"]["n_rounds"] == 0


def test_budget_points():
    rows = [row("t1", tokens=100), row("t1", tokens=600), row("t1", passed=False, tokens=CAP, flags=("truncated",)),
            row("t2", passed=False, tokens=500), row("t2", role="teacher", level=2, passed=False, tokens=700),
            row("t2", role="teacher", level=2, passed=True, tokens=900)]
    b = build_profile(rows, gen=1, source_gen=0)["budget"]
    # the student's pass rate under a lower cap: a sample that passed with n tokens passes under any cap >= n
    assert b["student_cap_curve"] == [
        {"max_tokens": 62, "pass_rate": 0.0}, {"max_tokens": 125, "pass_rate": 0.25},
        {"max_tokens": 250, "pass_rate": 0.25}, {"max_tokens": 500, "pass_rate": 0.25},
        {"max_tokens": 750, "pass_rate": 0.5}, {"max_tokens": 1000, "pass_rate": 0.5}]
    assert [(c["role"], c["level"], c["n_attempts"], c["pass_rate"]) for c in b["by_config"]] == [
        ("student", 0, 4, 0.5), ("teacher", 2, 2, 0.5)]
    # t1 is solved after 100 tokens, t2 after 500 + 700 + 900
    assert b["cumulative"] == [{"tokens": 1000, "solved_fraction": 0.5}, {"tokens": 2000, "solved_fraction": 0.5},
                               {"tokens": 4000, "solved_fraction": 1.0}]


def test_make_row_classifies_from_records():
    cfg = SimpleNamespace(max_tokens=CAP, max_tool_calls=0, reasoning_effort=0.7)
    task = SimpleNamespace(task_id="t", domain="code", kind="deduction", est_difficulty=0.5)
    att = SimpleNamespace(attempt_id="a", role=SimpleNamespace(value="student"), level=0, out_tokens=CAP,
                          config=cfg, text="x", tool_calls=(), wall_s=2.0)
    bad = SimpleNamespace(passed=False, flags=("truncated",))
    r = cap.make_row(task, att, bad, "azr", finish_reason="length", reasoning_loop=True)
    assert r.failure.classes == (ft.REPETITION_LOOP, ft.TRUNCATED) and r.role == "student" and r.family == "azr"
    assert cap.make_row(task, att, SimpleNamespace(passed=True, flags=()), "azr").failure is None
