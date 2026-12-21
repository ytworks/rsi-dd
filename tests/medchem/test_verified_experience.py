"""Replay verified one-sided, component and context-bound teaching on CPU."""

import json
import os
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_blind import CASE, CFG, job, pair
from test_stream_mix import CASES, sample
from test_turns import PROC

from rsi.medchem import blind, live, reasoning, stream, teacher, train
from rsi.medchem.common import digest, dumps
from rsi.medchem.live import Recipe
from rsi.medchem.partial_evidence import extract_verified_steps
from rsi.medchem.session import _target
from rsi.medchem.tasks import messages
from rsi.medchem.turns import EVIDENCE_VERSION, forecast_evidence


def reply(answer, thought):
    ids = [256, 257, *thought.encode(), 259, 256, 258, *answer.encode(), 259, 260]
    return {"ids": ids, "tokens": len(ids), "reasoning": thought, "answer": answer}


def generate(winner, *, thought=None, planned=False):
    spec = dict(
        job("prediction"),
        retain_student_turns=True,
        retain_teacher_turns=True,
        component_recovery=True,
        blind_specialist="historical" if winner == "historical" else "specialist",
        issued_step=120,
    )
    if planned:
        spec.update(
            plan=dumps({"target": 0, "difficulty": 1, "variant": 1}), planner="M0"
        )
    full = teacher.build(spec, CASE, "M0")
    rubric = full.verifier_spec
    label = next(k for k in rubric["values"] if k not in rubric["labels"])
    claim = f"{label} = {rubric['values'][label]}"
    pending, rows = [], []

    def ask(role, skill, query):
        task, seed, extra = query
        assert not extra and task == blind.view(full)
        assert seed == blind.seeds(spec["seed"])[int(role != "student")]
        answer = (
            dumps(rubric["expected"]) if role == winner or winner == "both" else "{}"
        )
        trace = (thought or claim).replace("CLAIM", claim)
        return digest(role), reply(answer, trace + f"; from {role}")

    def enqueue(kind, item):
        assert kind == "blind"
        pending.append(item)
        return True

    teacher.student(spec, CASE, CFG, ask, rows.append, enqueue)
    assert not rows
    stats = teacher.assist("blind", pending[0], CASE, CFG, ask, rows.append, Recipe())
    return stats, json.loads(dumps(rows))


@pytest.mark.parametrize("winner", ["student", "specialist", "historical"])
def test_single_success_uses_verified_original_context_and_selected_tokens(winner):
    stats, (row,) = generate(winner)
    assert stats["blind_trace_" + winner] == 1
    assert row["teacher_key"] == digest(winner)
    assert row["recipe"]["issued_step"] == 120
    assert row["recipe"]["turn"]["source"] == winner
    ex, count = reasoning.target(
        PROC, _target(stream._restore(CASE, row), keep_turn=True)
    )
    assert count and ex.reasoning.endswith(winner)
    assert stream._restore(CASE, row, effort="minimal").reasoning is None
    masked = stream._restore(CASE, row, strategy=Recipe(learning_v2=True))
    assert (
        masked.answer == ex.answer
        and masked.reasoning is None
        and masked.sampled_ids is None
    )
    assert (
        stream._restore(CASE, row, strategy=Recipe().upgraded()).reasoning
        == ex.reasoning
    )


@pytest.mark.parametrize(
    "text, reason",
    [
        ("pure guess", "unsupported"),
        ("CLAIM; 2 + 2 = 8", "contradiction"),
        ("CLAIM; unit: kg", "contradiction"),
        ("CLAIM; A has 999 heavy atoms", "contradiction"),
        ("CLAIM; therefore A = 999", "contradiction"),
        ('CLAIM; {"value": 999}', "contradiction"),
        ("CLAIM; final answer is 999", "contradiction"),
        ("CLAIM; 1e-11 + 1e-11 = 0", "contradiction"),
        ("CLAIM; 0 / 0 = 0", "contradiction"),
    ],
)
def test_missing_support_or_contradiction_keeps_only_final(text, reason):
    _, (row,) = generate("student", thought=text)
    assert row["recipe"]["trace_rejection"] == reason
    assert stream._restore(CASE, row).reasoning is None


def test_hidden_answer_is_not_itself_support():
    task = teacher.build(job("prediction"), CASE, "M0")
    spec = task.verifier_spec
    target = spec["labels"][0]
    assert forecast_evidence(task, f"{target} = {spec['values'][target]}") == 0
    visible = next(k for k in spec["values"] if k != target)
    assert forecast_evidence(task, f"{visible} = 900") == -1


@pytest.mark.parametrize(
    "observed,claim,count",
    [
        (1e-11, "0", -1),
        (1e-11, "1.0E-11", 1),
        (1e-11, "0.00000000001", 1),
        (3, "3,000", -1),
        (3, "3,00", -1),
        (3000, "3,000.0", 1),
        (3000, "3e+3", 1),
        (3000, r"$\text{3},000$", 1),
        (3000, r"$\text{3}e3$", 1),
        (3000, r"$3\mathrm{e}3$", 1),
        (3000, r"$3\text{e3}$", 1),
        (3000, r"$\mathbf{3}\textcolor{red}{,000}$", 1),
        (3, "3, as recorded", 1),
    ],
)
def test_forecast_evidence_uses_complete_decimal_literal(observed, claim, count):
    case = dict(CASE, compounds=[dict(c, value=observed) for c in CASE["compounds"]])
    task = teacher.build(job("prediction"), case, "M0")
    visible = task.prompt.partition("E1 ")[2][0]
    assert forecast_evidence(task, f"E1 {visible} = {claim}") == count


@pytest.mark.parametrize(
    "unit,claim,accepted",
    [
        ("nM", "", True),
        ("nM", "nM", True),
        ("nM", "(nM)", True),
        ("nM", "mg/kg", False),
        ("nM", "mL/min/kg", False),
        ("nM", "nM/kg", False),
        ("nM", '"mg/kg"', False),
        ("nM", "nM,000", False),
        ("nM", "nM / kg", False),
        ("nM", "nM × 100", False),
        ("nM", "nM min-1", False),
        ("nM", r"\text{mg/kg}", False),
        ("mg/kg", "mg/kg", True),
        ("mg/kg", "mg/kg/day", False),
        ("mL/min/kg", "mL/min/kg", True),
        ("mL/min/kg", "mL/min", False),
        ("%", "%", True),
        ("µg min-1", "µg min-1", True),
        ("µg min-1", "µg", False),
    ],
)
def test_partial_and_full_evidence_check_entire_visible_unit(unit, claim, accepted):
    case = dict(CASE, endpoint="IC50", unit=unit)
    task = teacher.build(job("prediction"), case, "M0")
    spec = task.verifier_spec
    a, b = sorted(spec["values"].keys() - set(spec["labels"]))[:2]
    x, y = (spec["values"][name] for name in (a, b))
    reading = f"{a} = {x} {claim}"
    difference = f"{a} - {b} = {x - y} {claim}"
    keys = {s.key for s in extract_verified_steps(task, reading + "; " + difference)}
    assert keys == ({f"reading.{a}", f"difference.{a}.{b}"} if accepted else set())
    assert forecast_evidence(task, reading) == (1 if accepted else -1)
    if claim and claim[0].isalpha():
        compact = f"{a} = {x}{claim}"
        assert bool(extract_verified_steps(task, compact)) is accepted
        assert forecast_evidence(task, compact) == (1 if accepted else -1)
    if claim and not claim.startswith("("):
        declaration = f"{a} = {x}; unit = {claim}"
        keys = {s.key for s in extract_verified_steps(task, declaration)}
        assert keys == ({f"reading.{a}", "unit"} if accepted else set())
        assert forecast_evidence(task, declaration) == (1 if accepted else -1)


def test_implicit_hidden_predicates_may_contradict_but_never_support_a_turn():
    task = teacher.build(job("prediction"), CASE, "M0")
    assert forecast_evidence(task, "A > B") == 0
    assert forecast_evidence(task, "B = 2; A < B") == -1
    task = teacher.build(job("prediction", form=3, level=2), CASE, "M0")
    assert forecast_evidence(task, 'B = 2; "above": true') == -1
    assert forecast_evidence(task, "B = 2; A = 6") == -1
    assert forecast_evidence(task, "B = 2; A = 4") == 1
    task = teacher.build(job("ranking", form=2, level=2), CASE, "M0")
    assert forecast_evidence(task, "D > F > A") == 0
    assert forecast_evidence(task, "B = 2; D > A > F") == -1
    assert forecast_evidence(task, 'B = 2; {"order": ["D", "F", "A"]}') == 1
    assert forecast_evidence(task, 'B = 2; {"order": ["D", "A", "F"]}') == -1
    task = teacher.build(job("ranking", form=3, level=2), CASE, "M0")
    assert forecast_evidence(task, 'B = 2; {"selected": []}') == 1
    assert forecast_evidence(task, 'B = 2; {"selected": ["A"]}') == -1


def test_contradictory_queued_trace_preserves_only_reverified_final():
    _, (row,) = generate("student")
    turn = row["recipe"]["turn"]
    turn.update(reply(turn["answer"], "B = 2; therefore A = 999"))
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    ex, n = reasoning.target(PROC, _target(stream._restore(CASE, row), keep_turn=True))
    assert n == 0 and ex.reasoning is None and ex.sampled_ids is None
    assert json.loads(ex.answer) == {"value": 3, "unit": "log10"}


@pytest.mark.parametrize(
    "text",
    [
        "A = 3 × 10^3",
        "A = 3 × 10³",
        "A = 3\n × 10³",
        "A = 3 × 10⁻³",
        "A = 3/0.01",
        "A = 3.e3",
        "A = 3, 000",
        "A = 3. × 10^3",
        "A ≈ 999",
        r"A \approx 999",
        "final answer should be 999",
        "final answer is **999**",
        "final answer is __999__",
        r"final answer is \boxed{999}",
        r"final answer is $\boxed{3} \times 10^{3}$",
        r"final answer is **\(\boxed{\frac{30}{0.01}}\)**",
        r"final answer is \mathbf{999}",
        r"final answer is **3** × 10³",
        r"A = 3**2",
        "A = 3 (log10) × 10",
        "A = 3 / 0",
        "A = 2 + 2 = 3",
        "A = 2 + 1 = 3 * 10",
        "A = 3 ** (10 ** 99)",
        "A = 3 + unknown",
        "A = 3 x 10",
        "A = 3 x10^3",
        "A = 3^",
        "A = 3 (2 + 1)",
        "A = 3 +" + "1+" * 80 + "1",
        'A = __import__("sys")',
        "final answer is 3 ÷ 2",
        'prediction: {"value":3 × 10^3}',
        "B = 2 * 10",
        "2 + 1 = 3/0.01",
    ],
)
def test_entire_calculation_is_required_before_accepting_a_trace(text):
    _, (row,) = generate("student", thought="B = 2; " + text)
    assert row["recipe"]["trace_rejection"] == "contradiction"
    ex = stream._restore(CASE, row)
    assert not ex.sampled_ids and not ex.reasoning
    assert json.loads(ex.answer) == {"value": 3, "unit": "log10"}


def test_single_visible_reading_with_trailing_decimal_and_exponent():
    _, (row,) = generate("student", thought="B = 2.e3")
    assert row["recipe"]["trace_rejection"] == "contradiction"
    assert stream._restore(CASE, row).reasoning is None


@pytest.mark.parametrize(
    "text",
    [
        "A = 2 + 1 = 3",
        "$A = 3$",
        "A = 3 (log10)",
        "A ≈ 3",
        "A = 3.e0",
        r"final answer is **3**",
        r"final answer is \boxed{3}",
        r"final answer is \(\boxed{\frac{9}{3}}\)",
        r"A = 3**1",
        "A = (2 + 1) × 10^0 = 3",
        "A = 1 + 4 ÷ 2 = 3",
        "A = 30 × 10⁻¹ = 3",
        "A = 0.3 * 10 = 3",
        "A = 4 + -1^2 = 3",
        "final answer is 2 + 1 = 3",
        '"value": 1.5 × (1 + 1)',
        "2 - 1 + 2 = 3",
    ],
)
def test_consistent_calculation_keeps_exact_sampled_tokens(text):
    _, (row,) = generate("student", thought="B = 2; " + text)
    turn = row["recipe"]["turn"]
    assert turn["evidence_version"] == EVIDENCE_VERSION
    assert turn["evidence_count"] == 1
    ex, n = reasoning.target(PROC, _target(stream._restore(CASE, row), keep_turn=True))
    assert n == len(turn["reasoning"].encode())
    assert ex.sampled_ids == turn["ids"]


def test_formatted_evidence_keeps_v3_queue_tally_without_hiding_contradictions():
    _, (row,) = generate("student", thought=r"B = 2; \mathbf{E} = 6; \text{D} > B")
    turn = row["recipe"]["turn"]
    assert turn["evidence_count"] == 3
    turn.update(evidence_version=3, evidence_count=1)
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    assert stream._restore(CASE, row).sampled_ids == turn["ids"]
    turn["evidence_count"] = 2
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError, match="unverified forecast reasoning"):
        stream._restore(CASE, row)
    turn.update(reply(turn["answer"], r"B = 2; \mathbf{E} = 8"))
    turn["evidence_count"] = 1
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    assert stream._restore(CASE, row).sampled_ids is None


@pytest.mark.parametrize("legacy_count", (2, 3))
def test_unversioned_order_chain_uses_its_original_evidence_tally(legacy_count):
    _, (row,) = generate("student", thought="B = 2; E > D > B")
    turn = row["recipe"]["turn"]
    assert turn["evidence_count"] == 3
    turn.pop("evidence_version")
    turn["evidence_count"] = legacy_count
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    before = dumps(row)
    restored = stream._restore(CASE, row)
    assert restored.sampled_ids == turn["ids"]
    assert dumps(row) == before
    # Neither a versioned record with the wrong tally nor an arbitrary old
    # count is permitted to borrow the legacy compatibility rule.
    for count, version in [(2, EVIDENCE_VERSION), (3, 999), (1, None)]:
        turn["evidence_count"] = count
        if version is None:
            turn.pop("evidence_version")
        else:
            turn["evidence_version"] = version
        row["id"] = digest({k: row[k] for k in stream._FIELDS})
        with pytest.raises(ValueError, match="unverified forecast reasoning"):
            stream._restore(CASE, row)


_FORECASTS = [
    ("therefore A = 999", False),
    ("therefore A = 3 × 10^3", False),
    ("therefore A = 2 + 1 = 3", True),
    ("2 +\n2 = 2", False),
    ("2 +\n2 = 4", True),
    ("2 +\n" + " " * 300 + "2 = 2", False),
    ("2 +\n" + " " * 300 + "2 = 4", True),
    ("2\r\n+\r\n2\n=\n4", True),
    ("1 + 1 = 2\n2 +\n2 = 2", False),
    ("1 + 1 = 2\n2 +\n2 = 4", True),
    (r"Final answer: $\text{999}$", False),
    (r"Final answer: $\text{3}$", True),
    (r"A = $\text{3},000$", False),
    (r"A = $\text{3}e3$", False),
    (r"A = $\text{3}e0$", True),
    (r"A = $\mathbf{3}.001$", False),
    (r"A = $\text{3.0}E-2$", False),
    (r"A = $\boxed{3} \,e3$", False),
    (r"A = $\boxed{3}\,\mathrm{e}\,3$", False),
    (r"A = $\text{3} ,000$", False),
    (r"A = $\text{3}0$", False),
    (r"A = $\text{3}.00$", True),
    (r"A = 3\mathrm{e}3", False),
    (r"A = 3\text{e3}", False),
    (r"A = 3\text{e0}", True),
    (r"A = 3 (estimated),000", False),
    (r"A = 3\text{ mg}", False),
    (r"A = 3\text{ mg/dL}", False),
    (r"A = 3\mathrm{mmol/L}", False),
    (r"A = 3\text{ µmol/L}", False),
    (r"A = 3\text{ log10}", True),
    (r"A = -\boxed{-3}^2 / 3", False),
    (r"A = \boxed{-3}^2 / 3", True),
    (r"A = \mathbf{\boxed{−3}}^{2} / 3", True),
    (r"A = -\boxed{-3e0}² / 3", False),
    (r"A = \boxed{-3e0}² / 3", True),
    (r"A = $\boxed{-3} ** 2 / 3$", True),
    (r"A = $3e\text{+0}$", True),
    (r"A = $3e\text{+1}$", False),
    (r"A = $\text{-3},000 / -1000$", True),
    (r"A = $\text{-3},000 / -1$", False),
    (r"A = $3\mathrm{e}\mathbf{-0}$", True),
    (r"A = $3\mathrm{e}\mathbf{-3}$", False),
    (r"A = $\text{-3}e0 \times -1$", True),
    (r"A = $\text{-3}e1 \times -1$", False),
    (r"A = -\boxed{-3}\textstyle^2 / 3", False),
    (r"A = \boxed{-3}\textstyle^2 / 3", True),
    (r"A = -\boxed{-3}\text{ }^2 / 3", False),
    (r"A = \boxed{-3}\text{ }^2 / 3", True),
    (r"A = \boxed{-3}\text{ }² / 3", True),
    (r"A = \boxed{-3}\quad² / 3", True),
    (r"A = $\text{-3},000^2 / 3000000$", True),
    (r"A = $3\mathrm{e}\mathbf{-0}^2 / 3$", True),
    (r"Final answer: $\textcolor{red}{999}$", False),
    (r"Final answer: $\textcolor{red}{\mathbf{3}}$", True),
    (r"\textcolor{blue}{A} = \textcolor{red}{3}e3", False),
    (r"\text{Final} \textbf{answer:} $\mathbf{999}$", False),
    (r"Final answer: $\displaystyle 999$", False),
    (r"Final answer: $\displaystyle 3$", True),
    (r"\(\mathbf{A} = 999\)", False),
    (r"\(\mathbf{A} = 3\)", True),
    (r"\(\text{A} = {\displaystyle \mathbf{3}}\)", True),
    (r"\textbf{Final answer:} $\displaystyle \text{3} \times 10^{3}$", False),
    (r"\boxed{\mathbf{A} = \frac{9}{3}}", True),
    (r"\boxed{\mathbf{A} = \frac{9}{3}} \times 1000", False),
    (r"\mathbf{A} < \text{B}", False),
    ("A = 3 (estimated)", True),
    ("A = 3 (estimated) × 10", False),
    ("A = 3 (estimated) / 0", False),
    ("A = 3 (2 + 1)", False),
]


@pytest.mark.parametrize("claim,keep", _FORECASTS)
def test_current_and_v3_queued_forecasts_recheck_the_whole_claim(claim, keep):
    trace = "B = 2; " + claim
    _, (current,) = generate("student", thought=trace)
    assert ("turn" in current["recipe"]) is keep
    _, (row,) = generate("student")
    turn = row["recipe"]["turn"]
    turn.update(reply(turn["answer"], trace), evidence_version=3)
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    before = dumps(row)
    ex, n = reasoning.target(PROC, _target(stream._restore(CASE, row), keep_turn=True))
    assert json.loads(ex.answer) == {"value": 3, "unit": "log10"}
    assert n == (len(trace.encode()) if keep else 0)
    assert ex.sampled_ids == (turn["ids"] if keep else None)
    assert ex.reasoning == (trace if keep else None)
    assert dumps(row) == before


@pytest.mark.parametrize("claim,keep", _FORECASTS)
def test_previously_reserved_forecasts_rechecked_before_training(claim, keep):
    task = teacher.build(job("prediction"), CASE, "M0")
    answer = dumps(task.verifier_spec["expected"])
    trace = "B = 2; " + claim
    ex = live.Example(
        task, answer, reasoning=trace, sampled_ids=reply(answer, trace)["ids"]
    )
    reservation = {
        "loss_profile": reasoning.PROFILE,
        "parent": "M0",
        "recipe": asdict(Recipe()),
        "generation": 1,
        "code": "older",
        "identity": "test",
        "ordered_ids": [ex.key()],
    }
    reservation["key"] = digest(reservation)
    reservation["examples"] = [live.dump_example(ex)]
    before = dumps(reservation)

    class Session:
        key = "M0"

        def train_step(self, examples, lr, *, key, parent, metadata):
            assert examples[0].key() == ex.key()
            target, n = reasoning.target(PROC, _target(examples[0], keep_turn=True))
            assert target.answer == answer
            assert target.reasoning == (trace if keep else None)
            assert target.sampled_ids == (ex.sampled_ids if keep else None)
            return n

    provider = live.MedChemProvider(None, Session(), None, "new")
    for _ in range(2):
        assert provider.update(reservation) == (len(trace.encode()) if keep else 0)
        assert dumps(reservation) == before


@pytest.mark.skipif(
    not os.environ.get("RSI_INKLING_PROCESSOR"),
    reason="local Inkling processor not configured",
)
def test_forecast_checks_reach_official_training_labels():
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(
        os.environ["RSI_INKLING_PROCESSOR"], local_files_only=True
    )
    task = teacher.build(job("prediction"), CASE, "M0")
    answer = dumps(task.verifier_spec["expected"])
    for claim, keep in _FORECASTS:
        trace = "B = 2; " + claim
        ids = proc.tokenizer.encode(
            train.render_target(answer, trace), add_special_tokens=False
        )
        ex = live.Example(task, answer, reasoning=trace, sampled_ids=ids)
        target, n = reasoning.target(proc, _target(ex, keep_turn=True))
        batch = train.encode(proc, target, {"effort": "low", "max_seq_len": 8192})
        expected = (
            ids
            if keep
            else proc.tokenizer.encode(
                train.render_target(answer), add_special_tokens=False
            )
        )
        assert bool(n) is keep
        assert batch["labels"].tolist() == expected


@pytest.mark.parametrize(
    "patch",
    [
        {"seed": 12},
        {"source": "specialist"},
        {"task_hash": "x"},
        {"reasoning": "guess"},
        {"answer": "{}"},
        {"evidence_count": 99},
    ],
)
def test_replay_rejects_rewritten_turn_even_if_row_hash_is_new(patch):
    _, (row,) = generate("student")
    row["recipe"]["turn"].update(patch)
    row["id"] = digest({k: row[k] for k in stream._FIELDS})
    with pytest.raises(ValueError):
        stream._restore(CASE, row)


@pytest.mark.parametrize("family", ["ranking", "prediction"])
@pytest.mark.parametrize("form", [2, 3])
def test_incomplete_composite_yields_two_separate_reverified_tasks(family, form):
    spec = dict(job(family, form=form, level=2), component_recovery=True)
    task = teacher.build(spec, CASE, "M0")
    primary = dict(task.verifier_spec["expected"])
    auxiliary = {"smiles": primary.pop("smiles")}
    stats, (main, aux), _ = pair(spec, dumps(primary), dumps(auxiliary))
    assert stats["blind_neither"] and stats["blind_structure_recovery"]
    assert main["origin"] == aux["origin"] == "reference"
    assert main["semantic_id"] != aux["semantic_id"]
    a, b = (stream._restore(CASE, row) for row in (main, aux))
    assert json.loads(a.answer) == primary and json.loads(b.answer) == auxiliary
    assert '"smiles"' not in a.task.prompt and "Recorded" not in b.task.prompt
    assert b.task.verifier_spec["family"] == "structure"
    assert not a.reasoning and not b.reasoning
    records = [dict(CASE, group=f"train-{i}") for i in range(32)]
    _, cursor, used = stream.TrainStream(CFG, records).reserve_batch(
        9, 0, {"offset": 1}, [aux], Recipe(recover_forecasts=True)
    )
    assert used == [aux["id"]]
    assert cursor["last"]["structure_recoveries"] == 1
    assert cursor["last"]["blind_examples"] == cursor["last"]["blind_references"] == 0


@pytest.mark.parametrize("family", ["ranking", "prediction"])
@pytest.mark.parametrize("producer", [True, False])
def test_frozen_pair_uses_consumers_component_policy_after_authentication(
    family, producer
):
    spec = dict(
        job(family, form=2, level=2),
        component_recovery=producer,
        recover_forecasts=True,
    )
    task = teacher.build(spec, CASE, "M0")
    primary = dict(task.verifier_spec["expected"])
    auxiliary = {"smiles": primary.pop("smiles")}
    _, rows, _ = pair(spec, dumps(primary), dumps(auxiliary))
    before = dumps(rows)
    provider = stream.TrainStream(
        CFG, [dict(CASE, group=f"train-{i}") for i in range(32)]
    )

    def reserve(enabled, block):
        policy = Recipe(
            learning_v2=True, recover_forecasts=True, component_recovery=enabled
        )
        batch, cursor, used = provider.reserve_batch(
            9, block, {"offset": 1, "gen": 9, "block": block}, rows, policy
        )
        return [
            (ex, info)
            for ex, info in zip(batch, cursor["last"]["admissions"], strict=True)
            if info["row_id"] in used
        ]

    # At the single-component anchor only the treatment can project the primary.
    assert not reserve(False, 0)
    (projected,) = reserve(True, 0)
    assert json.loads(projected[0].answer) == primary
    assert projected[1]["recovery"] == "primary_only"
    assert projected[1]["student_primary"]
    # At the multi-component anchor the control replays the original full target.
    (full,) = reserve(False, 2)
    assert json.loads(full[0].answer) == task.verifier_spec["expected"]
    assert full[1]["recovery"] == "reference_after_primary_miss"
    assert not full[1]["student_primary"]
    assert dumps(rows) == before

    rows[0]["recipe"]["forecast_result"]["student_primary"] = not producer
    with pytest.raises(ValueError, match="inconsistent forecast outcome"):
        stream._restore(
            CASE,
            rows[0],
            strategy=Recipe(learning_v2=True, component_recovery=not producer),
        )


def test_planner_learns_only_verified_frontier_not_answers():
    stats, (main, proposal) = generate("specialist", planned=True)
    assert stats["blind_proposal"]
    assert proposal["origin"] == "proposal"
    assert main["semantic_id"] != proposal["semantic_id"]
    ex = stream._restore(CASE, proposal)
    assert ex.task.kind == "medchem_plan" and not ex.reasoning
    assert "Recorded" not in ex.task.prompt and "above" not in ex.answer
    assert json.loads(ex.answer) == {"difficulty": 1, "target": 0, "variant": 1}
    for winner in ("both", "student", "neither"):
        _, rows = generate(winner, planned=True)
        assert all(r["origin"] != "proposal" for r in rows)


def test_revision_grades_prior_and_replays_exact_quoted_context_only_as_input():
    spec = dict(job("rationale"), retain_revision_context=True)
    prior = '{"previous":"<|message_model|>"}'
    prompts, rows = [], []

    def ask(role, skill, query):
        task, _seed, extra = query
        if not extra:
            return digest(role), reply(prior, "wrong turn")
        assert "<|" not in extra
        prompts.append(messages(task, extra))
        return digest(role), reply(dumps(task.verifier_spec["expected"]), "rechecked")

    stats = teacher.student(spec, CASE, CFG, ask, rows.append, lambda *_: True)
    assert stats["corrected"] == 1
    (row,) = json.loads(dumps(rows))
    ex, count = reasoning.target(
        PROC, _target(stream._restore(CASE, row), keep_turn=True)
    )
    assert ex.task.kind == "medchem_revision" and messages(ex.task) == prompts[0]
    assert count and ex.reasoning == "rechecked" and not ex.feedback
    assert "previous" not in ex.answer and ex.supervision == "sft"
    control = stream._restore(CASE, row, strategy=Recipe(learning_v2=True))
    assert (
        control.task.kind == "medchem"
        and control.reasoning is None
        and control.answer == ex.answer
    )
    row["recipe"]["revision_context"]["prior"] = ex.answer
    with pytest.raises(ValueError):
        stream._restore(CASE, row)


@pytest.mark.parametrize("size", [7, 8])
def test_expanded_turn_budget_always_keeps_all_anchors(size):
    policy = Recipe(self_slots=8, thought_slots=8)
    rows = [sample(i) for i in range(size)]
    batch, cursor, used = stream.TrainStream(CFG, CASES).reserve_batch(
        9, 1, {}, rows, policy
    )
    info = cursor["last"]
    assert len(batch) == len({ex.task.group_id for ex in batch}) == 16
    assert info["reference_slots"]["anchor"] == 8
    assert info["reasoning_examples"] == len(used) == size


@pytest.mark.parametrize(
    "intro",
    [" as ", ", measured in ", " in ", ", expressed in ", ", ", " (reported in "],
)
def test_explicit_measurement_after_intro(intro):
    task = teacher.build(
        job("prediction"), dict(CASE, endpoint="IC50", unit="nM"), "M0"
    )
    spec = task.verifier_spec
    name = next(iter(spec["values"].keys() - set(spec["labels"])))
    raw = f"{name} = {spec['values'][name]}{intro}mg/kg"
    assert not extract_verified_steps(task, raw)
    assert forecast_evidence(task, raw) == -1
    if "(" not in intro:
        correct = raw.replace("mg/kg", "nM")
        assert extract_verified_steps(task, correct)
        assert forecast_evidence(task, correct) == 1
