import pytest

from rsi.verify.z3_check import VERIFIER_ID, SpecError, check_assignment

SPEC = {
    "vars": {"x": "int", "y": "int", "r": "real", "p": "bool"},
    "constraints": [
        ["==", ["+", "x", "y"], 10],
        ["<", "x", "y"],
        ["=>", "p", [">", "x", 3]],
        ["==", ["*", 2, "r"], {"real": "3/2"}],
        ["distinct", "x", "y", 5],
    ],
}
GOOD = {"x": 4, "y": 6, "r": "3/4", "p": True}


def test_pass():
    v = check_assignment("a1", SPEC, GOOD)
    assert v.passed and v.flags == ()
    assert v.verifier_id == VERIFIER_ID and v.attempt_id == "a1" and len(v.evidence_hash) == 16
    assert check_assignment("a1", SPEC, dict(GOOD, r="0.75")).passed
    assert check_assignment("a1", SPEC, dict(GOOD, x=3, y=7, p=False)).passed


@pytest.mark.parametrize(
    "change",
    [{"x": 5, "y": 5}, {"x": 6, "y": 4}, {"x": 3, "y": 7}, {"r": "1/2"}, {"x": 2, "y": 8, "p": True}],
)
def test_violation(change):
    v = check_assignment("a", SPEC, dict(GOOD, **change))
    assert not v.passed and "constraint_violated" in v.flags


def test_assignment_shape_and_types():
    def flags(assignment):
        v = check_assignment("a", SPEC, assignment)
        assert not v.passed
        return v.flags

    assert flags({k: v for k, v in GOOD.items() if k != "p"}) == ("missing_variable",)
    assert flags(dict(GOOD, z=1)) == ("unknown_variable",)
    assert flags(dict(GOOD, x=True)) == ("type_error",)      # bool is not an int
    assert flags(dict(GOOD, x=4.0)) == ("type_error",)
    assert flags(dict(GOOD, x="4")) == ("type_error",)
    assert flags(dict(GOOD, p=1)) == ("type_error",)
    assert flags(dict(GOOD, r=0.75)) == ("type_error",)
    assert flags(dict(GOOD, r="3/0")) == ("type_error",)
    assert flags(dict(GOOD, r="nan")) == ("type_error",)
    assert flags(dict(GOOD, x=10**2000)) == ("type_error",)
    assert flags("x=4") == ("malformed_assignment",)
    assert flags(None) == ("malformed_assignment",)


def test_operators():
    spec = {
        "vars": {"a": "int", "b": "int", "q": "bool"},
        "constraints": [
            ["==", ["div", "a", "b"], 3],
            ["==", ["mod", "a", "b"], 1],
            ["==", ["/", "a", "b"], {"real": "3.5"}],
            ["==", ["abs", ["-", "a"]], 7],
            ["==", ["-", "a", "b"], 5],
            ["xor", "q", ["<=", "a", "b"]],
            ["==", ["ite", "q", "a", "b"], 7],
            ["or", ["not", "q"], [">=", "a", 7]],
            ["and", ["!=", "a", "b"], True],
        ],
    }
    assert check_assignment("a", spec, {"a": 7, "b": 2, "q": True}).passed
    assert not check_assignment("a", spec, {"a": 7, "b": 2, "q": False}).passed


def test_division_by_zero_fails():
    spec = {"vars": {"a": "int", "b": "int"}, "constraints": [["==", ["div", "a", "b"], 0]]}
    v = check_assignment("a", spec, {"a": 1, "b": 0})
    assert not v.passed and "division_by_zero" in v.flags
    spec = {"vars": {"a": "real"}, "constraints": [["==", ["/", 1, "a"], ["/", 1, "a"]]]}
    assert not check_assignment("a", spec, {"a": 0}).passed


def test_nonlinear_is_evaluated_exactly():
    spec = {"vars": {"x": "int", "y": "int", "z": "int"},
            "constraints": [["==", ["+", ["*", "x", "x", "x"], ["*", "y", "y", "y"]], ["*", "z", "z", "z"]]]}
    assert not check_assignment("a", spec, {"x": 3, "y": 4, "z": 5}).passed
    assert check_assignment("a", spec, {"x": 0, "y": 5, "z": 5}).passed


def test_evidence_hash_deterministic():
    assert check_assignment("a", SPEC, GOOD) == check_assignment("a", SPEC, GOOD)
    assert check_assignment("a", SPEC, GOOD).evidence_hash != check_assignment("a", SPEC, dict(GOOD, p=False)).evidence_hash


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"vars": {"x": "int"}, "constraints": []},
        {"vars": {"x": "float"}, "constraints": [True]},
        {"vars": {"x; drop": "int"}, "constraints": [True]},
        {"vars": {"x": "int"}, "constraints": [["==", "y", 1]]},
        {"vars": {"x": "int"}, "constraints": [["pow", "x", 2]]},
        {"vars": {"x": "int"}, "constraints": [["+", "x", 1]]},          # not boolean
        {"vars": {"x": "int"}, "constraints": [["and", "x", True]]},
        {"vars": {"x": "int"}, "constraints": [["<", "x"]]},
        {"vars": {"x": "int"}, "constraints": [["==", "x", 1.5]]},
        {"vars": {"x": "int"}, "constraints": [["==", "x", {"real": "1e5"}]]},
        {"vars": {"x": "int", "p": "bool"}, "constraints": [["==", "x", "p"]]},
        {"vars": {"x": "real"}, "constraints": [["==", ["mod", "x", 2], 0]]},
    ],
)
def test_bad_spec_raises(spec):
    with pytest.raises(SpecError):
        check_assignment("a", spec, {"x": 1})


def test_deeply_nested_spec_is_rejected():
    e = ["==", "x", 0]
    for _ in range(500):
        e = ["not", e]
    with pytest.raises(SpecError):
        check_assignment("a", {"vars": {"x": "int"}, "constraints": [e]}, {"x": 0})
