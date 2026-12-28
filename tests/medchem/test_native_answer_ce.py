"""Original final IDs must survive collection, admission, replay and loss."""

import json
from dataclasses import asdict, replace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("torch")
from test_all_failed_exploration import CASES, CFG, POLICY, collection
from test_live import active, run  # noqa: F401
from test_online_teacher import job
from test_trace_objective import Processor, trainer  # noqa: F401
from test_verified_experience import reply

from rsi.medchem import (
    field_loss,
    live,
    outcome_learning,
    reasoning,
    retention_control,
    session,
    stream,
    teacher,
    train,
)
from rsi.medchem.common import digest, dumps, write


class StrictProcessor(Processor):
    def encode(self, *args, **kwargs):
        pytest.fail("sampled target was re-tokenized")

    def __call__(self, text, images=None, **kwargs):
        assert images is not None, "sampled payload was re-tokenized"
        return super().__call__(text, images=images, **kwargs)


def sampled(answer, *, thought="Hypothesis β", eos=False):
    ids = [256, 258, *(" \n " + answer + "\t ").encode(), 259]
    if eos:
        ids.append(260)
    if thought:
        ids = [256, 257, *thought.encode(), 259, *ids]
    return {"answer": answer, "reasoning": thought, "ids": ids, "tokens": len(ids)}


def reserve(row, proc, *, data=CASES):
    return stream.TrainStream(CFG, data, proc=proc).reserve_batch(
        6, 1, {"applied_steps": 1}, [row], POLICY
    )


@pytest.mark.parametrize("thought", ["", "Hypothesis β", "\n  ", "strip", "empty"])
@pytest.mark.parametrize("eos", [False, True])
def test_answer_ids_and_field_weights_survive_windows_and_session(
    thought,
    eos,
    trainer,  # noqa: F811
):
    def generate(i, truth):
        answer = json.dumps(truth)
        if thought == "strip":
            return dict(sampled(answer, thought=" \n ", eos=eos), reasoning="")
        if thought == "empty":
            reply = sampled(answer, thought="", eos=eos)
            reply["ids"][:0] = [256, 257, 259]
            reply["tokens"] = len(reply["ids"])
            return reply
        return sampled(answer, thought=thought, eos=eos)

    _, task, row, _ = collection(0, generate=generate, score=0.95)
    raw = dumps(row)
    trainer.proc = proc = StrictProcessor()
    batch, cursor, used = reserve(row, proc)
    assert used == [row["id"]] and cursor["last"]["reasoning_examples"] == 0
    [ex] = [
        live.load_example(json.loads(dumps(live.dump_example(e))))
        for e in batch
        if e.native
    ]
    assert ex.task.prompt == task.prompt and ex.task.image_refs == task.image_refs
    assert ex.native["trials"] == row["recipe"]["native"]["trials"]
    if thought != "Hypothesis β":
        assert outcome_learning.validated_trials(proc, ex) == []
    assert ex.answer == row["answer"] and dumps(row) == raw
    expected = sampled(ex.answer, thought="", eos=eos)["ids"]
    encoded = train.encode(proc, session._target(ex), CFG)
    assert encoded["labels"].tolist() == expected
    tags = field_loss.target_spans(proc, ex, encoded["labels"], 0)
    assert "unmapped" not in tags and "value" in tags and "unit" in tags
    assert len(tags) == len(expected)
    pieces = train.training_windows(encoded, None, 16)
    assert [t for b, _ in pieces for t in b["labels"].tolist()] == expected
    metadata = {"loss_profile": reasoning.PROFILE, "recipe": asdict(POLICY)}
    metadata["recipe"]["numeric_distance"] = False
    stats = trainer.train_step(
        [ex], 3e-5, key=digest("test"), parent="M0", metadata=metadata
    )
    has_cot_prefix = bool(thought)
    assert stats["cot_conditioned_examples"] == int(has_cot_prefix)
    assert stats["tokens"] == len(expected) + (2 if has_cot_prefix else 0)
    assert stats["answer_tokens"] == len(expected) - 3 - int(eos)
    assert stats["thinking_tokens"] == 0
    assert stats["per_example"][0]["fields"]["opening"]["weight"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "bad", [None, [0], "bad_body", "missing_end", "missing_header"]
)
def test_unverifiable_exact_draw_never_becomes_a_rendered_self_label(bad):
    def generate(i, truth):
        raw = sampled(dumps(truth))
        if bad == "bad_body":
            raw["ids"][-4] = ord("X")
        elif bad == "missing_end":
            raw["ids"].pop()
        elif bad == "missing_header":
            raw["ids"].pop(0)
        else:
            raw["ids"] = bad
        return raw

    _, _, row, _ = collection(0, generate=generate)
    proc = StrictProcessor()
    batch, cursor, used = reserve(row, proc)
    assert not used and all(not ex.native for ex in batch)
    assert row["id"] in cursor["last"]["rejected_ids"]
    # An older reservation has original trials but no explicit selected hash.
    ex = stream._restore(CASES[0], row)
    for candidate in (ex, replace(ex, native=row["recipe"]["native"])):
        with pytest.raises(ValueError, match="sampled answer"):
            train.encode(proc, session._target(candidate), CFG)


def test_bad_first_draw_does_not_hide_later_verified_answer_or_pair():
    def generate(i, truth):
        target = dict(truth, value=999) if i == 2 else truth
        item = sampled(json.dumps(target, indent=i), thought=str(i))
        if not i:
            item["ids"] = None
        elif i == 1:
            item["confirmed_specialist"] = digest("specialist")
        return item

    _, _, row, _ = collection(0, score=0.1, generate=generate)
    proc = StrictProcessor()
    batch, cursor, used = reserve(row, proc)
    assert used == [row["id"]] and cursor["last"]["reasoning_examples"] == 1
    [ex] = [e for e in batch if e.native]
    trials = row["recipe"]["native"]["trials"]
    assert ex.answer == trials[1]["answer"] != row["answer"]
    assert ex.native["trials"] == trials
    assert ex.task.proposer_ckpt == trials[1]["checkpoint"]
    plan = outcome_learning.plan(proc, ex)
    assert plan.teacher and plan.winner and plan.loser
    assert plan.rollout["sampled_ids"] == trials[2]["sampled_ids"]
    assert (
        train.encode(proc, session._target(ex), CFG)["labels"].tolist()
        == trials[1]["sampled_ids"][4:]
    )
    ex.native["trials"][1]["sampled_ids"] = [0]
    with pytest.raises(ValueError, match="sampled answer"):
        train.encode(proc, session._target(ex), CFG)


def test_live_pending_reopen_revalidates_original_ids(run):  # noqa: F811
    run.trainer.proc = proc = StrictProcessor()
    ctrl = run.connect()
    with ctrl.ledger.db:
        ctrl.ledger._set(dict(ctrl.ledger.state(), recipe=asdict(POLICY)))
    ctrl.tick(active)
    _, _, row, _ = collection(
        0,
        case=run.sources[0],
        generate=lambda i, truth: sampled(dumps(truth)),
    )
    write(live.QUEUE / "1/ready" / (row["id"] + ".json"), row)
    batch = ctrl.provider.reserve(ctrl.ledger.state(), set())
    assert batch["used"] == [row["id"]]
    ctrl.ledger.reserve(batch)
    ctrl.ledger.db.close()
    resumed = run.connect(epoch="resume", resume=True)
    pending = resumed.ledger.pending()
    _, examples = resumed.provider._validate_batch(pending)
    [ex] = [e for e in examples if e.native]
    expected = sampled(ex.answer, thought="")["ids"]
    assert train.encode(proc, session._target(ex), CFG)["labels"].tolist() == expected
    assert resumed.tick(active)["used"] == [row["id"]]


@pytest.mark.parametrize("ids_ok", [True, False])
def test_proposal_uses_its_own_response_not_solver_or_rendered_ids(ids_ok):
    case = CASES[0]
    spec = dict(
        job("structure", planned=True),
        source=case["group"],
        native_learning=True,
        learning_v3=True,
        exploration=1,
    )
    proposal = sampled(dumps({"difficulty": 1, "target": 0, "variant": 0}))
    if not ids_ok:
        proposal["ids"] = None
    spec = teacher.prepare(
        spec, case, lambda *_: (digest("planner"), proposal), cfg=CFG
    )
    task = teacher.build(spec, case, "M0")
    rows = []

    def ask(role, *_):
        return "M0", reply(
            "{}" if role == "student" else dumps(task.verifier_spec["expected"]), role
        )

    teacher.student(spec, case, CFG, ask, rows.append, lambda *_: False)
    main, row = rows
    proc = StrictProcessor()
    assert reserve(main, proc)[2] == [main["id"]]
    batch, _, used = reserve(row, proc)
    if not ids_ok:
        assert not used
        return
    assert used == [row["id"]]
    [ex] = [e for e in batch if e.task.kind == "medchem_plan"]
    assert ex.task.proposer_ckpt == digest("planner")
    assert ex.native["trials"][0]["sampled_ids"] == proposal["ids"]
    assert ex.native["solver"]["trials"] == main["recipe"]["native"]["trials"]
    assert (
        train.encode(proc, session._target(ex), CFG)["labels"].tolist()
        == sampled(ex.answer, thought="")["ids"]
    )
    old = replace(ex, native=None)
    pending = {
        "recipe": asdict(POLICY),
        "loss_profile": reasoning.PROFILE,
        "reference_key": "M0",
        "ordered_ids": [old.key()],
    }
    pending.update(key=digest(pending), examples=[live.dump_example(old)])
    with pytest.raises(ValueError, match="planner response"):
        live.MedChemProvider._validate_batch(pending)


def test_rehearsal_uses_sampled_ids_for_both_arms():
    from test_retention_control import CASE

    _, _, row, _ = collection(0, case=CASE, generate=lambda i, y: sampled(dumps(y)))
    receipt = retention_control.capture(CASE, row)
    proc = StrictProcessor()
    original = stream._restore(CASE, row, proc=proc)
    for seed in range(50):
        task = retention_control._build(CASE, receipt, 10, "M0", seed)
        if stream._identity(task, "self") != row["semantic_id"]:
            break
    raw = sampled(dumps(task.verifier_spec["expected"]))

    def pair(reply, prior=original):
        return retention_control.paired(
            CASE,
            receipt,
            generation=10,
            teacher_key="M0",
            seed=seed,
            ask=lambda *_: reply,
            cfg=CFG,
            proc=proc,
            original=prior,
        )

    assert pair(dict(raw, ids=None)) is None
    assert pair(raw, prior=None) is None
    result = pair(raw)
    past = result["past_verified"]
    assert past == original
    assert (
        train.encode(proc, session._target(past), CFG)["labels"].tolist()
        == sampled(past.answer, thought="")["ids"]
    )
    fresh = result["historical_teacher"]
    assert (
        train.encode(proc, session._target(fresh), CFG)["labels"].tolist()
        == sampled(fresh.answer, thought="")["ids"]
    )


@pytest.mark.parametrize("bad_first", [False, True])
def test_review_comparison_loads_committed_draw_or_skips_the_pair(
    tmp_path, monkeypatch, bad_first
):
    from types import SimpleNamespace

    from test_retention_control import CASE

    from rsi.continuous.ledger import Ledger
    from rsi.medchem import blind, contrasts
    from rsi.store.schemas import derive_seed

    def generate(index, truth):
        raw = sampled(json.dumps(truth, indent=1))
        if not index and bad_first:
            raw["ids"] = None
        return raw

    _, _, row, _ = collection(0, case=CASE, generate=generate)
    proc = StrictProcessor()
    monkeypatch.setattr(train, "load_processor", lambda: proc)
    batch, cursor, used = reserve(row, proc, data=[CASE, *CASES])
    index = next(i for i, ex in enumerate(batch) if ex.native)
    old = batch[index]
    receipt = cursor["last"]["admissions"][index]["receipt"]
    assert "Hypothesis" not in dumps(receipt)
    assert old.answer != dumps(old.task.verifier_spec["expected"])
    assert receipt["role"] == ("specialist" if bad_first else "student")

    recipe = asdict(POLICY)
    ledger = Ledger(tmp_path / "ledger.db", "same-assets", recipe)
    committed = {
        "step": 1,
        "key": digest("parent"),
        "generation": 1,
        "parent": "M0",
        "reference_key": "M0",
        "recipe": recipe,
        "cursor": {"last": {"admissions": cursor["last"]["admissions"]}},
        "examples": [live.dump_example(ex) for ex in batch],
        "ordered_ids": [ex.key() for ex in batch],
        "used": used,
    }
    committed = json.loads(dumps(committed))
    ledger.reserve(committed)
    ledger.commit(committed, {"step": 1, "loss": 1}, 1)

    def ask(key, queries, _check, *, fresh):
        new = retention_control._build(
            CASE, receipt, 2, key, derive_seed(417, 0, index, "new-review")
        )
        [(view, _, extra)] = queries
        assert view == blind.view(new) and not extra and fresh
        return [sampled(dumps(new.verifier_spec["expected"]))]

    def compare():
        sets = {
            (arm, 417): [[replace(ex, native=None) for ex in batch]]
            for arm in contrasts.design(POLICY, "review")
        }
        result = {}
        contrasts.compare_review(
            {"generation": 1, "key": committed["key"]},
            [CASE],
            {"train_seeds": [417]},
            SimpleNamespace(ask=ask),
            SimpleNamespace(check=lambda: None),
            sets,
            tmp_path,
            result,
            native_cfg=CFG,
        )
        return sets["replay", 417][0][index], result["review_pairs"]

    replayed, stats = compare()
    assert stats["matched"] == 1 and replayed == old
    assert (
        train.encode(proc, replayed, CFG)["labels"].tolist()
        == sampled(old.answer, thought="")["ids"]
    )
    with ledger.db:
        ledger.db.execute("UPDATE training_history SET payload=x'1234'")
    unchanged, stats = compare()
    assert unchanged.native is None
    assert stats["skipped"] == 1 and stats["matched"] == stats["queried"] == 0
    ledger.db.close()
