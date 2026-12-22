"""Verify conclusions independently from the displayed cards."""

from __future__ import annotations

import json
import operator
import random
import re
from decimal import Decimal

import pytest

from rsi.medchem import evidence
from rsi.medchem.data import ENDPOINTS


def cards(values):
    return {
        chr(65 + i): {"value": x, "smiles": "C" * (i + 1)} for i, x in enumerate(values)
    }


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_audit_supports_all_source_endpoints_and_conditions(endpoint):
    rows = cards([1.5, 4, 1.1, 1.5, 2.9, 3])
    for seed in range(8):
        target = list(rows)[seed % len(rows)]
        for variant in (0, 1):
            text, expected, topic = evidence.build(
                rows, endpoint, "u", target, random.Random(seed), 2, variant
            )
            assert evidence.build(
                rows, endpoint, "u", target, random.Random(seed), 2, variant
            ) == (text, expected, topic)
            assert topic == ("censored_comparability" if variant else "comparability")
            assert endpoint in text and "hypothetical" in text
            assert len(expected["audit"]) == len(rows) - 1
            assert {"quantity", "condition", "missing"} <= set(
                expected["audit"].values()
            )
            assert ("unresolved" in expected["audit"].values()) == bool(variant)
            assert evidence.score(json.loads(json.dumps(expected)), expected) == 1.0


def test_logd_context_and_logp_are_distinct():
    text, expected, _ = evidence.build(
        cards(range(6)), "LogD", "log10", "C", random.Random(42), 2, 0
    )
    reference = re.search(r"Reference E\d C = 2 \(logD, (pH [\d.]+)\)", text)[1]
    counter = "pH 7.4" if reference == "pH 6.5" else "pH 6.5"
    for report, outcome in expected["audit"].items():
        row = re.search(rf"{report} [A-F] = \d \((.*?)\)", text)[1]
        if outcome == "quantity":
            assert "logP" in row
        elif outcome == "condition":
            assert counter in row
        elif outcome == "missing":
            assert "unspecified" in row
        else:
            assert reference in row and "logP" not in row


def test_visible_inequalities_support_exactly_the_scored_conclusion():
    rows = cards([-1.5, -1.5, -3, 1.25, 3])
    predicates = {
        "=": operator.eq,
        ">": operator.gt,
        "<": operator.lt,
        ">=": operator.ge,
        "<=": operator.le,
    }
    ops, outcomes = set(), set()
    for seed in range(50):
        text, expected, topic = evidence.build(
            rows, "LogS", "log10", "B", random.Random(seed), 1, 1
        )
        assert topic == "reporting_limits"
        visible = re.findall(r"(E\d) ([A-E]) ([<>=]+) (-?\d+(?:\.\d+)?)", text)
        assert len(visible) == len(rows)
        for report, label, op, value in visible:
            bound = float(value)
            assert predicates[op](rows[label]["value"], bound)
            if label == "B":
                assert report not in expected["audit"]
                continue
            ops.add(op)
            allowed = [x / 4 for x in range(-40, 41) if predicates[op](x / 4, bound)]
            signs = {
                "higher" if x > -1.5 else "lower" if x < -1.5 else "equal"
                for x in allowed
            }
            result = signs.pop() if len(signs) == 1 else "unresolved"
            assert result == expected["audit"][report]
            outcomes.add(result)
    assert ops == set(predicates)
    assert outcomes == {"higher", "lower", "equal", "unresolved"}


def test_closed_difference_bounds_from_displayed_intervals():
    rows = cards([-2.13, -1.73, 0.25, 0.9])
    outcomes = set()
    for seed in range(100):
        target = list(rows)[seed % 4]
        text, expected, topic = evidence.build(
            rows, "LogD", "log10", target, random.Random(seed), 1, 0
        )
        assert topic == "measurement_bounds"
        visible = re.findall(r"(E\d) ([A-D]) \[([^,]+), ([^\]]+)\]", text)
        assert len(visible) == 4
        bounds = {}
        for report, label, lo, hi in visible:
            bounds[report] = (Decimal(lo), Decimal(hi))
            assert Decimal(lo) <= Decimal(str(rows[label]["value"])) <= Decimal(hi)
        first, second = expected["evidence"]
        corners = [x - y for x in bounds[first] for y in bounds[second]]
        assert expected["lower"] == float(min(corners))
        assert expected["upper"] == float(max(corners))
        assert expected["order"] == (
            "higher"
            if min(corners) > 0
            else "lower"
            if max(corners) < 0
            else "unresolved"
        )
        assert evidence.score(expected, expected) == 1
        outcomes.add(expected["order"])
    assert outcomes == {"higher", "lower", "unresolved"}


def test_invalid_types_units_and_partial_credit():
    rows = cards([1, 1, 1, 1])
    _, ref, _ = evidence.build(rows, "Papp", "nm/s", "B", random.Random(0), 0, 0)
    assert ref["order"] == "equal"
    for value in (False, True, "0", -1e-100, float("nan"), 10**500):
        assert evidence.score(dict(ref, lower=value), ref) == 0.75
    assert evidence.score(dict(ref, evidence=ref["evidence"][::-1]), ref) == 0.75
    assert evidence.score(dict(ref, unit="m/s"), ref) == 0.0
    _, ref, _ = evidence.build(rows, "Papp", "nm/s", "B", random.Random(0), 0, 1)
    assert evidence.score(dict(ref, audit=[]), ref) == 0.0
    assert evidence.score(dict(ref, audit={}), ref) == 0.0
    assert evidence.score(dict(ref, audit=dict(ref["audit"], E10="equal")), ref) == 0.0
    audit = dict(ref["audit"])
    audit[next(iter(audit))] = "wrong"
    assert evidence.score(dict(ref, audit=audit), ref) == pytest.approx(2 / 3)
