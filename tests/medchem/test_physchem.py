"""Independent calculations use the information a respondent actually sees."""

import json
import math
import random
import re

import pytest

from rsi.medchem.data import ENDPOINTS, LOGS
from rsi.medchem.physchem import build, score


def rows(values):
    return {
        k: {"smiles": "C" * n, "value": v}
        for n, (k, v) in enumerate(zip("ABCD", values, strict=True), start=1)
    }


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_scale_interpretation_and_reproducibility(endpoint):
    logged = endpoint in LOGS
    cases = rows([0.1, -1.9, 0.1, 0.2] if logged else [10, 0.1, 10, 11])
    unit = "log10" if logged else "recorded units"
    decisions = set()
    for seed in range(32):
        args = (cases, endpoint, unit, "A")
        result = build(*args, random.Random(seed), 1, 0)
        assert build(*args, random.Random(seed), 1, 0) == result
        prompt, key, topic = result
        assert topic == "log_fold"
        assert score(json.loads(json.dumps(key, allow_nan=False)), key) == 1.0
        other = re.search(r"/ X\(([BCD])\)", prompt)[1]
        a, b = cases["A"]["value"], cases[other]["value"]
        ratio = 10**a / 10**b if logged else a / b
        assert key["log10_fold"] == pytest.approx(math.log10(ratio))
        if a == b:
            assert key["case"] == "A"
        else:
            assert (key["case"] == "A") == ((a > b) == ("the higher X" in prompt))
        factor = int(re.search(r"at most (\d+)", prompt)[1])
        assert key["within_factor"] is (max(ratio, 1 / ratio) <= factor)
        assert score(key | {"within_factor": int(key["within_factor"])}, key) < 1
        decisions.add(key["within_factor"])
    assert decisions == {True, False}


@pytest.mark.parametrize("difficulty,variant", [(0, 1), (1, 1), (2, 0)])
def test_recover_ionization_and_distribution_from_question(difficulty, variant):
    cases = rows([2.2, -0.5, 1.0, 0.2])
    directions = set()
    for seed in range(96):
        prompt, key, topic = build(
            cases, "LogP", "log10", "C", random.Random(seed), difficulty, variant
        )
        assert "fictional" in prompt and score(key, key) == 1
        letter = key["case"]
        acid = f"model {letter.lower()} is a monoprotic acid" in prompt.lower()
        params = re.search(
            r"protonated base is ([0-9.]+)\. .*?changes from ([0-9.]+) to ([0-9.]+)\.",
            prompt,
        )
        pka, ph1, ph2 = map(float, params.groups())
        directions.add((acid, ph1 < ph2))

        def fraction(ph, pka=pka, acid=acid):
            # Start from the protonated species. Only a neutral acid or an
            # unprotonated base contributes to the organic phase.
            protonated = 1.0 / (1 + 10 ** (ph - pka))
            return protonated if acid else 1 - protonated

        f1, f2 = fraction(ph1), fraction(ph2)
        if difficulty < 2:
            assert topic == "ionization"
            assert key["initial"] == pytest.approx(f1)
            assert key["final"] == pytest.approx(f2)
        else:
            assert topic == "log_distribution"
            d1 = 10 ** float(re.search(r"initial pH is ([-0-9.]+)\.", prompt)[1])
            assert 10 ** key["logP"] == pytest.approx(d1 / f1)
            assert 10 ** key["final_logD"] == pytest.approx(d1 * f2 / f1)
            if math.isclose(d1 * f2 / f1, 1.0):
                assert key["final_logD"] == 0
    assert len(directions) == 4


def test_pk_clearance_units_and_time():
    cases = rows([1, 2, 3, 4])
    for seed in range(32):
        prompt, key, topic = build(
            cases, "CLint", "uL/min/mg", "A", random.Random(seed), 2, 1
        )
        assert "fictional" in prompt and topic == "pk_decay"
        assert "uL/min/mg" in prompt and "total clearance" in prompt
        volume = int(re.search(rf"{key['case']} = (\d+) L", prompt)[1])
        cl = int(re.search(r"clearance (\d+) mL/min", prompt)[1])
        hours = int(re.search(r"after (\d+) h", prompt)[1])
        half_minutes = math.log(2) * (1000 * volume) / cl
        assert key["half_life_h"] == pytest.approx(half_minutes / 60)
        assert key["remaining"] == pytest.approx(2 ** (-hours * 60 / half_minutes))
        assert score(key | {"remaining": key["remaining"] * 0.991}, key) == 1
        assert score(key | {"remaining": key["remaining"] * 0.989}, key) == 0.75
        assert score(key | {"case": "Z"}, key) == 0.25


def test_strict_keys_signs_and_json_numeric_types():
    key = {"case": "A", "log10_fold": -0.001, "initial": 0.5, "final": 0.75}
    assert score(key | {"extra": 12}, key) == 0
    assert score({}, key) == 0
    assert score(key | {"log10_fold": -0.002}, key) == 1.0
    for wrong in [
        0,
        0.001,
        -0.01,
        True,
        "-0.001",
        [],
        None,
        math.nan,
        math.inf,
        10**500,
    ]:
        assert score(key | {"log10_fold": wrong}, key) == 0.75
    zero = key | {"log10_fold": 0.0}
    assert score(key, zero) == 0.75
