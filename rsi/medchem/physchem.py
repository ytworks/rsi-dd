"""Quantitative interpretation of observed scales and explicitly idealized models.

Assay values select a row. Hypothetical numbers are confined to separate
teaching models, never asserted as measured properties of a drawn compound.
"""

import math

from .data import LOGS


def _scale(rows, endpoint, unit, target, other, rng):
    logged = endpoint in LOGS
    a, b = (rows[key]["value"] for key in (target, other))
    delta = float(a - b) if logged else math.log10(a) - math.log10(b)
    higher = rng.choice([True, False])
    selected = target if a == b or (a > b) == higher else other
    scale = "log10(X) on one common scale" if logged else "linear X"
    prompt = (
        f"Same assay, recorded {endpoint} ({unit}). {target} = {a}, {other} = {b}. "
        f"For this problem the entries are {scale}. "
        f'Give "log10_fold", the signed log10 of X({target}) / X({other}), '
        f'and "case", the letter with the {"higher" if higher else "lower"} X '
        f"(use {target} on a tie)."
    )
    return prompt, {"case": selected, "log10_fold": delta}


def _ionization(labels, selected, rng, distribution):
    # The model-to-label pairing is independent of the observations and images.
    acid = rng.choice([True, False])
    pka = rng.choice([4.5, 5.0, 6.5, 7.0, 7.5, 8.0])
    ph1, ph2 = rng.sample([pka + x for x in (-2, -1, -0.5, 0, 0.5, 1, 2)], 2)
    kinds = ("acid", "base") if acid else ("base", "acid")
    direction = 1 if (selected == labels[0]) == acid else -1

    def neutral(ph):
        return 1 / (1 + 10 ** (direction * (ph - pka)))

    prompt = (
        f"Use the model indexed by case. Model {labels[0]} is a monoprotic {kinds[0]}, "
        f"model {labels[1]} is a monoprotic {kinds[1]}. The pKa of the neutral acid "
        f"or the protonated base is {pka}. Assume ideal dilute acid-base equilibrium. "
        f"The pH changes from {ph1} to {ph2}. "
    )
    f1, f2 = neutral(ph1), neutral(ph2)
    if not distribution:
        return (
            prompt
            + 'Give the aqueous neutral fractions "initial" and "final" (0 to 1).',
            {"initial": f1, "final": f2},
            "ionization",
        )
    initial = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    logp = initial - math.log10(f1)
    return (
        prompt
        + "Only neutral species partition into octanol, with constant neutral P. "
        f"Total octanol/water log10 D at the initial pH is {initial}. "
        'Give "logP" for the neutral species and "final_logD" at the new pH, both base 10.',
        # Opposite pH offsets can cancel the initial logD exactly.
        {"logP": logp, "final_logD": round(logp + math.log10(f2), 12)},
        "log_distribution",
    )


def _pk(labels, selected, rng):
    volumes = dict(zip(labels, rng.sample([10, 15, 20, 25, 30, 40], 2), strict=True))
    clearance = rng.choice([25, 50, 75, 100, 125])
    hours = rng.choice([1, 2, 3, 4, 6])
    rate = clearance * 60 / 1000 / volumes[selected]
    text = (
        "Use the model indexed by case. Each model has one well-mixed compartment, "
        "constant apparent volume, no further input and first-order elimination. "
        f"The two volumes are {labels[0]} = {volumes[labels[0]]} L and "
        f"{labels[1]} = {volumes[labels[1]]} L. Both have total clearance "
        f'{clearance} mL/min. Give "half_life_h" in hours and "remaining", '
        f"the fraction of initial concentration remaining after {hours} h (0 to 1)."
    )
    return (
        text,
        {"half_life_h": math.log(2) / rate, "remaining": math.exp(-rate * hours)},
        "pk_decay",
    )


def build(rows, endpoint, unit, target, rng, difficulty, variant):
    """Return the question, answer key and non-sensitive topic for one record set."""
    other = rng.choice([k for k in rows if k != target])
    prompt, expected = _scale(rows, endpoint, unit, target, other, rng)
    selected = expected["case"]
    labels = (target, other)
    if difficulty < 2 and not variant:
        # Ratio test on unrounded values. Avoid a floating-point boundary when
        # two non-identical reported values have an exact small integer ratio.
        distance = abs(expected["log10_fold"])
        factor = rng.choice(
            [n for n in (2, 3, 5, 10) if abs(math.log10(n) - distance) > 1e-6]
        )
        prompt += (
            f' Give "within_factor" (boolean), whether larger X divided by smaller X '
            f"is at most {factor}. Use unrounded data."
        )
        expected["within_factor"] = distance <= math.log10(factor)
        topic = "log_fold"
    else:
        prompt += (
            "\nThe following teaching models are fictional. Letters only index the "
            "models. No parameters are attributed to the pictured compounds. "
        )
        if difficulty >= 2 and variant:
            text, result, topic = _pk(labels, selected, rng)
        else:
            text, result, topic = _ionization(labels, selected, rng, difficulty >= 2)
        prompt += text
        expected.update(result)
    prompt += (
        "\nUse JSON numbers for calculations. Allow 0.005 absolute error in logs "
        "(retain the sign, report exact zero as zero), 1% relative error otherwise."
    )
    return (
        prompt,
        {k: float(f"{v:.12g}") if type(v) is float else v for k, v in expected.items()},
        topic,
    )


def _correct(key, value, reference):
    if key in {"case", "within_factor"}:
        return type(value) is type(reference) and value == reference
    if type(value) not in (int, float):
        return False
    try:
        if not math.isfinite(value):
            return False
    except OverflowError:
        return False
    if key in {"log10_fold", "logP", "final_logD"}:
        return (
            (value > 0) == (reference > 0)
            and (value < 0) == (reference < 0)
            and abs(value - reference) <= 0.005
        )
    if key in {"initial", "final", "remaining"} and not 0 < value < 1:
        return False
    return abs(value - reference) <= 0.01 * abs(reference)


def score(answer, expected):
    """Equal field credit. A calculation using the wrong case is not supported."""
    if type(answer) is not dict or set(answer) != set(expected):
        return 0.0
    case_ok = _correct("case", answer["case"], expected["case"])
    return sum(
        (case_ok or k in {"log10_fold", "within_factor"}) and _correct(k, answer[k], v)
        for k, v in expected.items()
    ) / len(expected)
