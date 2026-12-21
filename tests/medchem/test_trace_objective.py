"""CPU synthetic inputs through blind pairing, queue, reservation and loss."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_structured_supervision import (
    ASSAY,
    CFG,
    JOB,
    POLICY,
    TRACE,
    _collect,
    _reserve,
    _supervise,
    reply,
)
from test_turns import PROC

from rsi.continuous.experiments import observed_change
from rsi.medchem import (
    live,
    reasoning,
    session,
    shadow,
    teacher,
    trace_objective,
    train,
)
from rsi.medchem import structured_evidence as evidence
from rsi.medchem.common import digest, dumps

V2 = dict(JOB, evidence_format=evidence.CURRENT)
PAYLOAD = '{"unit":"nM","facts":{"reading.E4.B":2,"delta.heavy_atoms.A.B":1}}'
PROOF = evidence.CURRENT_PREFIX + PAYLOAD


def _pair(left, right):
    task = teacher.build(V2, ASSAY, "M0")
    answer = dumps(task.verifier_spec["expected"])
    pending, rows = [], []

    def ask(role, *_):
        return digest(role), reply(answer, left if role == "student" else right)

    def enqueue(_, item):
        pending.append(item)
        return True

    teacher.student(V2, ASSAY, CFG, ask, rows.append, enqueue)
    stats = teacher.assist("blind", pending[0], ASSAY, CFG, ask, rows.append, POLICY)
    assert stats["blind_passed"] == stats["blind_student_passed"] == 1
    return _supervise(_reserve(ASSAY, rows[0]))[0]


@pytest.mark.parametrize("flip", [True, False])
@pytest.mark.parametrize("bad", ["OK.", "x", "OK. OK. OK."])
def test_acknowledgement_never_beats_reasoning_on_identical_evidence(flip, bad):
    explanation = (
        "Compare B with A and account for the change in heavy atoms.\n" + PROOF
    )
    options = [bad + "\n" + PROOF, explanation]
    selected = _pair(*(options[::-1] if flip else options))
    assert selected.reasoning == explanation


def test_verified_transfer_beats_copying_and_length_does_not_break_ties():
    copy = (
        "These observations matter.\n"
        + evidence.CURRENT_PREFIX
        + ('{"unit":"nM","facts":{"reading.E4.B":2,"reading.E1.E":6,"reading.E3.D":5}}')
    )
    compare = "I checked the analogue.\n" + PROOF
    for pair in [(copy, compare), (compare, copy)]:
        assert _pair(*pair).reasoning == compare
    compact = "候補と実測化合物の重原子数の差を比較した。\n" + PROOF
    for pair in [(copy, compact), (compact, copy)]:
        assert _pair(*pair).reasoning == compact
    longer = "I considered the structures carefully. " * 15 + compare
    assert (
        _pair(compare, longer).task.proposer_ckpt
        == _pair(longer, compare).task.proposer_ckpt
    )


@pytest.mark.parametrize(
    "wrong",
    [
        '"delta.heavy_atoms.A.B":-1',
        '"delta.heavy_atoms.B.A":1',
        '"delta.heavy_atoms.A.C":2',
        '"delta.heavy_atoms.A.B":true',
    ],
)
def test_structure_transfer_requires_candidate_correct_signed_delta_and_measured_anchor(
    wrong,
):
    task = teacher.build(V2, ASSAY, "M0")
    with pytest.raises(ValueError):
        evidence.verify_payload(
            task, PAYLOAD.replace('"delta.heavy_atoms.A.B":1', wrong)
        )


def test_valid_transfer_survives_partial_replay():
    _, _, (_, row) = _collect(V2, ASSAY, "Incorrect forecast.\n" + PROOF, winner=None)
    partial, n = _supervise(_reserve(ASSAY, row))
    assert n == 0
    assert json.loads(partial.answer) == {
        "observations": {"reading.B": 2, "delta.heavy_atoms.A.B": 1}
    }
    assert "delta.FEATURE.X.Y" in partial.task.prompt


def _example(body):
    _, _, (row,) = _collect(V2, ASSAY, body + "\n" + PROOF)
    return _reserve(ASSAY, row)


@pytest.mark.parametrize(
    "body",
    [
        "The 2-pyridyl group can act as a hydrogen-bond acceptor.",
        "I compare the 5-membered ring.",
        "I compared the row E3. C has a different substituent.",
        "Compare sp2 and CF3. 水素結合の可能性を考える。",
        "E3 D = 5 nM. D had **9**.",
    ],
)
def test_native_ids_and_loss_budgets_across_chemical_notation(body):
    sample = _example(body)
    ex, n = _supervise(sample)
    assert ex.sampled_ids == sample.sampled_ids
    layout = trace_objective.layout(PROC, ex, n)
    assert layout.span == (2, 3 + len(body.encode()))
    assert layout.hint.endswith(PAYLOAD) and body not in layout.hint
    assert ex.answer not in layout.hint
    weights = reasoning.partition(len(ex.sampled_ids), n)
    for share in (0.0, 0.25, 0.5, 0.75):
        parts = layout.distribute(weights, share)
        assert parts.sum().item() == pytest.approx(1.0)
        assert torch.equal(parts[n + 3 :], weights[n + 3 :])
        assert torch.equal(parts[:2], weights[:2])
        values = layout.summary(parts.tolist(), parts.tolist(), 1.0)
        assert values["prose"]["weight"] == pytest.approx(0.4 * share)
        assert values["step"]["weight"] == pytest.approx(0.4 * (1 - share) * 0.9)
        assert values["protocol"]["weight"] == pytest.approx(0.4 * (1 - share) * 0.1)


def test_legacy_strategy_and_prose_trials_require_exposure():
    raw = asdict(POLICY)
    del raw["prose_share"]
    assert live.Recipe.parse(dumps(raw)) == POLICY
    alternate = replace(POLICY, prose_share=0.75)
    ex = _example("I compared the drawings.")
    _, _, (row,) = _collect(JOB, ASSAY, TRACE)
    assert "prose_share" in shadow.alternatives(POLICY, [row])
    assert "prose_share" not in shadow.alternatives(POLICY, [])
    assert "prose_share" not in shadow.alternatives(live.Recipe(), [row])
    for sample, diff in [(ex, True), (reasoning.final_only(ex), False)]:
        assert (
            shadow.trial_fingerprint([[sample]], POLICY)
            != shadow.trial_fingerprint([[sample]], alternate)
        ) is diff
    assert not observed_change({"field": "prose_share"}, {"thinking_examples": 3})


@pytest.mark.parametrize("fallback", ["none", "context", "oom"])
def test_real_session_objective_distills_narrative_but_never_clones_it(
    monkeypatch, fallback
):
    text = "E3 D = 5 nM. My estimate is **100**. D is lower than C."
    raw = _example(text)
    proc = PROC
    num = len(proc.tokenizer)

    def encode(proc, ex, cfg, teacher=False, **kw):
        if teacher:
            assert ex.feedback.endswith(PAYLOAD) and text not in ex.feedback
            if fallback == "context":
                raise train.TooLong
            prompt = [10, 11, 12]
        else:
            assert ex.feedback is None
            prompt = [10, 11]
        labels = torch.tensor(ex.sampled_ids)
        return {
            "ids": torch.tensor([prompt + ex.sampled_ids]),
            "labels": labels,
            "cols": torch.arange(len(labels)) + len(prompt) - 1,
        }

    monkeypatch.setattr(train, "encode", encode)
    monkeypatch.setattr(
        reasoning, "opening_policy", lambda *a: torch.full((2, num), 1 / num)
    )
    model = torch.nn.Linear(1, num, bias=False)

    def positions(m, b, fn, extra):
        # Identical logits under both contexts imply zero KL, unlike CE.
        logits = m(torch.ones((len(b["cols"]), 1)))
        return fn(logits, *extra)

    monkeypatch.setattr(train, "positions", positions)
    obj = SimpleNamespace(
        proc=proc, model=model, params={}, step=1, cfg={"max_seq_len": 48, "top_k": 16}
    )
    _, count, windows, stats = session.TrainerSession._backward(
        obj,
        [raw],
        "sft",
        profile=reasoning.PROFILE,
        recipe={"learning_v3": True, "field_loss": True, "prose_share": 0.5},
        prose_fallback={0} if fallback == "oom" else set(),
        strategy_probe={"field": "prose_share", "previous": 0.75},
    )
    assert windows == 1 and count == len(raw.sampled_ids)
    assert bool(stats.get("strategy_weight_changes")) == (fallback == "none")
    assert stats["trace_prose_loss"] == pytest.approx(0.0, abs=1e-6)
    assert stats["trace_step_loss"] > 0 and stats["trace_protocol_loss"] > 0
    assert stats["trace_prose_weight"] == pytest.approx(
        0.2 if fallback == "none" else 0.0
    )
    assert stats.get("narrative_teacher_positions", 0) == (
        len(text) + 1 if fallback == "none" else 0
    )
    assert sum(
        stats["trace_" + k + "_weight"] for k in ("prose", "step", "protocol")
    ) == pytest.approx(0.4)
    assert stats["per_example"][0]["fields"]["thinking"]["weight"] == pytest.approx(0.4)
    assert model.weight.grad.isfinite().all()


@pytest.mark.parametrize("mode", ["pending", "migrate", "adopted", "unconfirmed"])
def test_old_adaptive_recipe_migrates_without_fake_strategy_change(mode):
    from rsi.continuous.ledger import Ledger

    legacy = asdict(POLICY)
    del legacy["prose_share"]
    ledger = Ledger(":memory:", "fixture", legacy)
    initial = ledger.state()
    with ledger.db:
        ledger._set(dict(initial, adaptive_strategy=True))
    recipe = (
        dict(legacy) if mode == "pending" else asdict(live.Recipe.parse(dumps(legacy)))
    )
    b = {
        "key": "child",
        "parent": "M0",
        "step": 1,
        "generation": 1,
        "used": [],
        "cursor": {},
        "recipe": recipe,
    }
    if mode in ("adopted", "unconfirmed"):
        recipe["prose_share"] = 0.75
    if mode == "adopted":
        change = {"field": "prose_share", "trial_id": "t", "decision": "ok"}
        live._record_strategy(
            b, initial, change, [], replace(POLICY, prose_share=0.75), [], None
        )
    ledger.reserve(b)
    metrics = {"loss": 0.1, "step": 1, "strategy_weight_changes": 1}
    if mode == "unconfirmed":
        with pytest.raises(ValueError, match="missing adaptive trial provenance"):
            ledger.commit(b, metrics, 2)
        assert ledger.pending() == b
    else:
        ledger.commit(b, metrics, 2)
        assert ledger.state().get("strategy_changes", 0) == int(mode == "adopted")
        assert ledger.last_batch() == b
    assert "prose_share" not in legacy
    ledger.db.close()


def test_pre_migration_strategy_decision_and_receipt_stay_bound_to_same_recipe(
    tmp_path, monkeypatch
):
    from rsi.medchem.common import write
    from scripts.medchem_compare import _strategy_exposure

    monkeypatch.setattr(live, "META", tmp_path / "meta")
    legacy = asdict(POLICY)
    del legacy["prose_share"]
    winner = dict(legacy, effective_lr="two")
    decision = {
        "status": "adopted",
        "role": "strategy",
        "steps": 128,
        "parent": "M0",
        "generation": 0,
        "trial_id": "id",
        "strategy_experiment": "e8",
        "parent_recipe": digest(legacy),
        "winner": winner,
    }
    write(live.META / "decision.json", decision)
    state = {
        "strategy_origin": {"key": "M0", "generation": 0},
        "experiment": "e8",
        "recipe": asdict(POLICY),
    }
    policy = {"experiment": "e8", "parent": "M0", "start_step": 0}
    selected, change = live.branch_strategy(state, POLICY)
    assert change["field"] == "effective_lr"
    cfg = dict(change, configured_step=1, previous=POLICY.effective_lr, limit="two")
    current = {
        "step": 3,
        "recipe": asdict(selected),
        "strategy_configured": cfg,
        "strategy_applied": dict(cfg, first_step=1),
    }
    assert _strategy_exposure(tmp_path, policy, current)["updates"] == 3
    current["recipe"]["prose_share"] = 0.75
    with pytest.raises(ValueError):
        _strategy_exposure(tmp_path, policy, current)
    other = replace(POLICY, prose_share=0.75)
    assert live.branch_strategy(state, other) == (other, None)
