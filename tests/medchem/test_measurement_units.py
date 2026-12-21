"""Assay readings and differences must agree with the complete unit claim."""

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, job

from rsi.medchem import teacher
from rsi.medchem.partial_evidence import extract_verified_steps
from rsi.medchem.turns import forecast_evidence


def assay(unit):
    task = teacher.build(
        job("prediction"), dict(CASE, endpoint="IC50", unit=unit), "M0"
    )
    assert "E3 D = 5" in task.prompt
    assert "E1 E = 6" in task.prompt and "E2 C = 1" in task.prompt
    return task


@pytest.fixture(scope="module")
def nm():
    return assay("nM")


def steps(task, text):
    return {step.key for step in extract_verified_steps(task, text)}


def test_same_number_cannot_mask_a_conflicting_unit():
    case = dict(
        CASE,
        endpoint="IC50",
        unit="nM",
        compounds=[
            dict(c, value=5 if c["value"] == 6 else c["value"])
            for c in CASE["compounds"]
        ],
    )
    task = teacher.build(job("prediction"), case, "M0")
    assert "E1 E = 5" in task.prompt
    for suffix in (", the units are mg/kg", ", which is in mg/kg", " nM or mg/kg"):
        text = "E1 E = 5" + suffix
        assert not steps(task, text)
        assert forecast_evidence(task, text) == -1
    assert steps(task, "E1 E = 5 nM") == {"reading.E"}
    assert forecast_evidence(task, "E1 E = 5 nM") == 1


@pytest.mark.parametrize(
    "claim",
    [
        "5, the units are mg/kg",
        "5, which is in mg/kg",
        "5 nM or mg/kg",
        "5 nM or µM",
        "5 nM and mg/kg",
        "5 nM (mg/kg)",
        "5; units: nM or mL/min/kg",
        "5 nM, which is expressed in mg/kg",
        "5, measured in nM/kg",
        "5, the units are unknown",
        "5 nM and prediction in mg/kg",
        "5 nM. I will use D as a reference. Values are in mg/kg.",
        "5 nM. I expect A to be expressed in µM.",
        "5, given in arbitrary_units",
        "5, which is in mL/min/kg",
        "5. The units are mg/kg.",
        "5\nUnits are mg/kg",
        r"5, which is in \mathrm{mg/kg}",
        "5 nM or **mg/kg**",
        "5 nM/µM",
        "5 nM·kg⁻¹",
        "5 nm",
        "0.005 µM",
    ],
)
def test_mismatched_or_ambiguous_qualifier_invalidates_the_claim(nm, claim):
    reading = f"E3 D = {claim}"
    assert "reading.D" not in steps(nm, reading)
    assert "difference.E.C" not in steps(nm, f"E - C = {claim}")
    assert forecast_evidence(nm, reading) < 0


@pytest.mark.parametrize(
    "prefix",
    [
        "The units are mg/kg.\n",
        "Units: nM or µM. ",
        "In mg/kg, ",
        "Measured in mL/min/kg: ",
        "All values are in mg/kg.\n",
        "IC50 (mg/kg): ",
        "IC50 [mg/kg]:\n",
        "[mg/kg] ",
        "nM or mg/kg: ",
        "Measurement scale = mg/kg. ",
        "D (mg/kg) = 5; ",
        "In mg/kg ",
        "Given assays in mM, ",
        "Given assays in arbitrary_units, ",
    ],
)
def test_unit_declared_before_the_reading_is_binding(nm, prefix):
    reading = prefix + "E3 D = 5"
    assert "reading.D" not in steps(nm, reading)
    assert "difference.E.C" not in steps(nm, prefix + "E - C = 5")
    assert forecast_evidence(nm, reading) < 0


@pytest.mark.parametrize(
    "claim",
    [
        "5",
        "5nM",
        "5 nM",
        "5 (nM)",
        "5, the units are nM",
        "5, which is in nM",
        "5, measured in nM",
        "5, as recorded",
        "5 nM, the units are nM",
        "5 nM. The unit is nM.",
        r"5\,\mathrm{nM}",
    ],
)
def test_same_assay_literal_or_implicit_unit_is_valid(nm, claim):
    reading = f"E3 D = {claim}"
    assert "reading.D" in steps(nm, reading)
    assert "difference.E.C" in steps(nm, f"E - C = {claim}")
    assert forecast_evidence(nm, reading) == 1


@pytest.mark.parametrize("unit", ["mL/min/kg", "µg min-1", "%", "log10", "units/mL"])
def test_measured_compound_unit_is_a_single_literal(unit):
    task = assay(unit)
    good = f"E3 D = 5 {unit}"
    assert "reading.D" in steps(task, good)
    assert forecast_evidence(task, good) == 1
    bad = good + " or nM"
    assert "reading.D" not in steps(task, bad)
    assert forecast_evidence(task, bad) < 0


def test_no_extra_credit_for_declarations_and_no_swallowing_next_measurement(nm):
    text = "Unit: nM.\nE3 D = 5 nM;\nE2 C = 1 nM"
    assert steps(nm, text) == {"unit", "reading.D", "reading.C"}
    assert forecast_evidence(nm, text) == 2
    contradiction = text + "\nE3 D = 5, which is in mg/kg"
    assert "reading.D" not in steps(nm, contradiction)
    assert forecast_evidence(nm, contradiction) < 0


def test_unit_failure_keeps_independent_non_measurement_steps(nm):
    text = "E3 D = 5, the units are mg/kg.\nB has 3 heavy atoms. D > C."
    assert steps(nm, text) == {"heavy_atoms.B", "higher.C.D"}
    assert forecast_evidence(nm, text) < 0


@pytest.mark.parametrize(
    "text",
    [
        "First, E3 D = 5 nM. I will use D as a reference.",
        "In the given table, E3 D = 5. This suggests A is close to the middle.",
        "IC50 (nM): E3 D = 5 nM, which is consistent with the others.",
        "I will use the same endpoint in this series. E3 D = 5 nM. Thus A = 3 nM.",
        "E3 D = 5 nM. Therefore, the most suitable estimate is 3 nM.",
        "E3 D = 5 nM. Compare D to B. I expect A to have an intermediate value.",
        "The assay values are clear: E3 D = 5 nM. The structures vary slightly.",
        "The measured values (IC50) are these. E3 D = 5 nM.",
    ],
)
def test_independent_prose_preserves_supported_readings(nm, text):
    assert steps(nm, text) == {"reading.D"}
    assert forecast_evidence(nm, text) == 1


def test_long_context_cannot_hide_a_contradiction(nm):
    context = (
        "I will first compare the drawings, concentrating on the substituents. "
        "The other entries in the table may help reconcile the trend. "
        "Because the endpoint is a measured property, I should rely on the observed values. "
    ) * 64
    text = context + "E3 D = 5 nM. " + context
    assert steps(nm, text) == {"reading.D"}
    assert forecast_evidence(nm, text) == 1
    assert not steps(nm, text + "The units are mg/kg.")
    assert forecast_evidence(nm, text + "In mg/kg.") < 0


@pytest.mark.parametrize(
    "claim,step,total",
    [
        ("E - C = 5", "difference.E.C", 1),
        ("D > C in", "higher.C.D", 2),
        ("2 + 3 = 5", None, 1),
    ],
)
def test_separate_claims_are_verified_without_relabeling_readings(
    nm, claim, step, total
):
    text = f"E3 D = 5 nM; {claim}"
    assert steps(nm, text + " nM") == ({"reading.D", step} if step else {"reading.D"})
    assert forecast_evidence(nm, text + " nM") == total
    assert steps(nm, text + " mg/kg") == {"reading.D"}
    assert forecast_evidence(nm, text + " mg/kg") < 0


def test_difference_must_match_visible_readings_and_adds_no_extra_credit(nm):
    assert forecast_evidence(nm, "E - C = 5 nM") == 0
    assert forecast_evidence(nm, "E - C = 1 nM") < 0
    assert forecast_evidence(nm, "A - C = 2 nM") < 0
    assert not steps(nm, "A - C = 2 nM")
