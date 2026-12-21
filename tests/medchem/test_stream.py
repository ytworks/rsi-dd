"""CPU integration of the continuous MedChem input path, including real drawings."""

import asyncio
import json
from collections import Counter
from dataclasses import dataclass

import httpx
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import inference, syllabus
from rsi.medchem.common import BASE, SKILLS, config, digest, dumps
from rsi.medchem.curriculum import Strategy
from rsi.medchem.stream import _FIELDS, TrainStream, rollout
from rsi.medchem.tasks import MedChemScorer, images


def records(n=64):
    return [
        {
            "group": f"train-{i}",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * k + "c1ccccc1", "value": k} for k in range(1, 6)
            ],
        }
        for i in range(n)
    ]


class Simulated:
    def __init__(self, mode):
        self.mode = mode
        self.requests = []
        self.draws = Counter()

    def ask(self, key, queries, check):
        results = []
        for t, _, extra in queries:
            assert extra == ""
            self.draws[t.task_id] += 1
            self.requests.append((t, extra))
            if t.kind == "medchem_plan":
                answer = dumps({"target": 0, "difficulty": 1, "variant": 0})
            elif self.mode == "solve" or (
                self.mode == "recover" and self.draws[t.task_id] == 2
            ):
                answer = dumps(t.verifier_spec["expected"])
            else:
                answer = "invalid"
            results.append(
                {"answer": answer, "tokens": 7, "reasoning": "untrusted", "calls": 2}
            )
        return results


class WithTurns:
    """Token boundaries are checked separately using the trainer's processor."""

    def __init__(self, mode="solve"):
        self.mode = mode
        self.calls = Counter()

    def ask(self, key, queries, check):
        ((task, _, extra),) = queries
        assert extra == "" and task.kind in {"medchem_plan", "medchem"}
        self.calls[task.task_id] += 1
        answer = task.verifier_spec["expected"]
        truncated = False
        if task.kind == "medchem_plan":
            answer = {"target": 0, "difficulty": 1, "variant": 0}
        elif self.calls[task.task_id] == 1:
            if self.mode == "retry":
                truncated = True
            if self.mode == "second":
                answer = {}
        n = 9000 if self.mode == "long" else 7
        return [
            {
                "answer": " " + json.dumps(answer) + "\n",
                "reasoning": "think " * n,
                "ids": [45] * n,
                "tokens": n + 1,
                "truncated": truncated,
            }
        ]


def with_turns(mode="solve", key="M0"):
    ready = []
    stats = rollout(
        config(),
        records(),
        WithTurns(mode),
        key,
        1,
        0,
        Strategy(),
        ready.append,
        lambda: None,
    )
    assert stats["reasoning_published"] == sum("turn" in x["recipe"] for x in ready)
    return json.loads(dumps(ready))


@pytest.mark.parametrize("key", ["M0", "a" * 64])
def test_verified_turns_prioritized_intact_and_deferred(key):
    ready = with_turns("long", key)
    turns = [row for row in ready if "turn" in row["recipe"]]
    assert len(turns) >= 4
    assert all(
        "turn" not in row["recipe"]
        for row in ready
        if row["family"] in {"prediction", "ranking"}
    )
    # Equal priority uses arrival order even if the first turn cost more.
    turns[0]["tokens"] *= 3
    turns[0]["id"] = digest({k: turns[0][k] for k in _FIELDS})
    by_task = {row["task_id"]: row for row in turns}
    policy = Strategy(schedule="uniform", select="balanced")
    stream = TrainStream(config(), records())
    cursor = {"gen": 1, "block": 1}
    # Verified final-only answers are also available.
    ready.sort(key=lambda row: "turn" in row["recipe"])
    for step in (1, 2):
        examples, cursor, used = stream.reserve_batch(1, step, cursor, ready, policy)
        selected = [ex for ex in examples if ex.reasoning is not None]
        assert len(selected) == cursor["last"]["reasoning_examples"] == 2
        assert cursor["last"]["m0_reasoning_examples"] == (2 if key == "M0" else 0)
        assert used[:2] == [row["id"] for row in turns[2 * step - 2 : 2 * step]]
        assert not cursor["last"]["retired_ids"] and not cursor["last"]["rejected_ids"]
        for ex in selected:
            row = by_task[ex.task.task_id]
            turn = row["recipe"]["turn"]
            assert ex.task.proposer_ckpt == key
            assert ex.answer == turn["answer"] == row["answer"]
            assert ex.reasoning == turn["reasoning"] == "think " * 9000
            assert ex.sampled_ids == turn["ids"] == [45] * 9000
        ready = [r for r in ready if r["id"] not in used]


def test_trace_provenance_and_reverification():
    ready = with_turns("second")
    assert any(row["origin"] == "proposal" for row in ready)
    assert all(
        "turn" not in row["recipe"] for row in ready if row["origin"] == "proposal"
    )
    row = next(r for r in ready if "turn" in r["recipe"])
    assert row["attempts"] == 2
    stream = TrainStream(config(), records())
    for patch in (
        {},
        {"answer": "{}"},
        {"seed": -1},
        {"version": 2},
        {"reasoning": "<|end_message|>"},
        {"ids": [True]},
        {"finish_reason": "length"},
        {"task_hash": ""},
    ):
        item = json.loads(dumps(row))
        item["recipe"]["turn"].update(patch)
        item["id"] = digest({k: item[k] for k in _FIELDS})
        examples, _, used = stream.reserve_batch(1, 1, {"gen": 1}, [item], Strategy())
        assert used == [item["id"]]
        selected = next(x for x in examples if x.task.task_id == row["task_id"])
        if patch:
            assert selected.sampled_ids is selected.reasoning is None
            assert selected.answer == row["answer"]
        else:
            assert selected.reasoning and selected.sampled_ids
    changed = TrainStream(dict(config(), effort="medium"), records())
    examples, _, used = changed.reserve_batch(1, 1, {"gen": 1}, [row], Strategy())
    assert used == [row["id"]]
    assert all(ex.sampled_ids is ex.reasoning is None for ex in examples)


def test_retry_keeps_the_exact_sample_without_feedback():
    ready = with_turns("retry")
    turns = [row for row in ready if "turn" in row["recipe"]]
    assert turns and all(row["attempts"] == 2 for row in turns)
    assert all(row["origin"] == "self" for row in turns)
    for row in turns:
        assert row["answer"] == row["recipe"]["turn"]["answer"]
        assert row["recipe"]["turn"]["ids"] == [45] * 7


def test_hidden_hits_preserve_raw_model_text():
    ready = with_turns()
    hidden = [row for row in ready if row["family"] in {"prediction", "ranking"}]
    assert hidden
    for row in hidden:
        assert row["answer"].startswith(" ") and row["answer"].endswith("\n")
        assert row["answer_hash"] == digest(row["answer"])


def play(mode="solve", *, seq=0):
    fleet = Simulated(mode)
    queue = []
    progress = []
    stats = rollout(
        config(),
        records(),
        fleet,
        "M0",
        1,
        seq,
        Strategy(),
        queue.append,
        lambda: None,
        on_progress=progress.append,
    )
    assert progress[-1]["completed"] == 16
    assert stats["calls"] + stats["planning"]["calls"] == 2 * len(fleet.requests)
    assert stats["tokens"] + stats["planning"]["tokens"] == 7 * len(fleet.requests)
    assert stats["planning"]["requests"] == 4
    assert sum(t["n"] for t in stats["by_topic"].values()) == 16
    return json.loads(dumps(queue)), stats, fleet


def test_immediate_update_and_resumption_without_generation_or_evaluation():
    stream = TrainStream(config(), records())
    cursor = {}
    seen = set()
    topics = set()
    for step in range(4):
        examples, after, ids = stream.reserve_batch(1, step, cursor, [], Strategy())
        assert not ids
        assert after["last"]["origins"] == {"reference": 16}
        assert after["offset"] == 16 * (step + 1)
        assert after["block"] == step + 1
        restored = TrainStream(config(), records()).reserve_batch(
            1, step, json.loads(dumps(cursor)), [], Strategy()
        )
        assert (examples, after, ids) == restored
        counts = Counter(ex.task.verifier_spec["family"] for ex in examples)
        assert set(counts) == set(syllabus.FAMILIES)
        if step == 0:
            assert set(counts.values()) == {2}
        for ex in examples:
            spec = ex.task.verifier_spec
            topics.add(spec["topic"])
            assert ex.task.group_id not in seen
            seen.add(ex.task.group_id)
            assert ex.reasoning is None and ex.supervision == "sft"
            assert MedChemScorer().score(spec, ex.answer).passed
            assert images(ex.task)
        cursor = after
    assert len(seen) == 64
    assert {"estimation", "classification", "log_distribution", "pk_decay"} <= topics
    assert stream.reserve_batch(200, 1, cursor, [], Strategy())[1]["offset"] == 80


def test_verified_replies_mixed_on_next_batch_and_deduplicated():
    ready, stats, _ = play()
    assert stats["verified"] == stats["first_pass"] == 1
    assert len(ready) == 16
    stream = TrainStream(config(), records())
    examples, cursor, used = stream.reserve_batch(1, 1, {}, ready, Strategy())
    assert not used and len(examples) == 16
    examples, after, used = stream.reserve_batch(1, 2, cursor, ready, Strategy())
    assert len(used) == len(set(used)) == 4
    assert after["last"]["origins"] == {"reference": 12, "self": 4}
    assert len({ex.task.group_id for ex in examples}) == 16
    assert all(ex.reasoning is None for ex in examples)
    answers = {r["task_id"] for r in ready if r["id"] in used}
    assert len(answers & {ex.task.task_id for ex in examples}) == 4
    _, end, more = stream.reserve_batch(1, 3, after, ready, Strategy())
    assert set(more).isdisjoint(used)
    assert set(end["last"]["rejected_ids"]) >= set(used)


def test_blind_predictions_never_fished_for_matches_on_retry():
    ready, stats, fleet = play("recover")
    assert stats["first_correct"] == 0
    assert 0 < stats["verified_count"] < 16
    assert stats["revisions"] == stats["corrected"] == 0
    assert stats["recovered"] == stats["verified_count"]
    assert {r["origin"] for r in ready} == {"self", "proposal"}
    hidden = [
        t.task_id
        for t, _ in fleet.requests
        if t.kind == "medchem"
        and t.verifier_spec["family"] in {"prediction", "ranking"}
    ]
    assert len(hidden) == len(set(hidden))
    stream = TrainStream(config(), records())
    examples, after, _ = stream.reserve_batch(
        1, 1, {"gen": 1, "block": 1}, ready, Strategy()
    )
    assert after["last"]["origins"]["self"] > 0
    assert all(
        ex.reasoning is None and "Previous answer" not in ex.task.prompt
        for ex in examples
    )
    plans = [r for r in ready if r["origin"] == "proposal"]
    examples, after, ids = stream.reserve_batch(
        1, 2, {"gen": 1, "block": 1}, plans, Strategy()
    )
    assert len(ids) == 1
    assert [e.task.kind for e in examples].count("medchem_plan") == 1


def test_failed_draws_unknown_sources_tampering_and_exclusion():
    stream = TrainStream(config(), records())
    ready, stats, _ = play("fail")
    assert not ready and not stats["verified_count"]
    first, cursor, _ = stream.reserve_batch(1, 1, {}, [], Strategy())
    fallback, after, _ = stream.reserve_batch(
        1, 1, {}, [], Strategy(), exclude={first[0].key()}
    )
    assert first[0].key() not in {x.key() for x in fallback}
    assert len(after["last"]["errors"]) == 1
    ready, _, _ = play()
    for r in ready:
        r["answer"] = "{}"
        r["answer_hash"] = digest(r["answer"])
        r["id"] = digest({k: r[k] for k in _FIELDS})
    ready[0]["split"] = "gate"
    ready[1]["source_id"] = "unknown"
    examples, new, ids = stream.reserve_batch(1, 2, cursor, ready, Strategy())
    assert len(examples) == 16 and not ids
    assert len(new["last"]["rejected_ids"]) == 16
    invalid = records()
    invalid[0]["role"] = "sealed"
    with pytest.raises(ValueError, match="held-out"):
        TrainStream(config(), invalid)


def test_caps_and_review_of_declining_formats():
    ready, _, _ = play()
    previous = {
        "weak": {"families": dict.fromkeys(syllabus.FAMILIES, 1)},
        "collection": {"by_topic": {}, "trained_topics": {}},
    }
    weak = dict.fromkeys(SKILLS, 0.0)
    stream = TrainStream(config(), records())

    @dataclass(frozen=True)
    class Trial(Strategy):
        self_slots: int = 2
        repair_slots: int = 0

    _, new, ids = stream.reserve_batch(
        2, 1, {"gen": 1}, ready, Trial(), history=[previous], weak=weak
    )
    assert new["last"]["origins"] == {"review": 2, "self": 2, "reference": 12}
    assert len(ids) == 4


def test_independent_turns_can_publish_and_retry_while_peer_is_pending(
    monkeypatch, tmp_path
):
    cfg = config()
    fleet = inference.Fleet(cfg, tmp_path, tmp_path / "cache")
    fleet.urls = [fleet.urls[0]]
    answered = []
    repaired = asyncio.Event()
    http_client = httpx.AsyncClient

    async def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": BASE}]})
        seed = json.loads(request.content)["seed"]
        if seed == 1:
            await asyncio.wait_for(repaired.wait(), timeout=2)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": str(seed)},
                        "finish_reason": "stop",
                        "token_ids": [seed],
                    }
                ],
                "usage": {"completion_tokens": 1},
            },
        )

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return http_client(*args, **kwargs)

    def publish(i, q, r):
        answered.append((i, q[1], r["answer"]))
        if q[1] == 3:
            repaired.set()

    def follow(i, q, r):
        if q[1] == 2:
            return q[0], 3, ""
        return None

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    exs, _, _ = TrainStream(cfg, records()).reserve_batch(1, 0, {}, [], Strategy())
    queries = [(exs[0].task, 1, ""), (exs[1].task, 2, "")]
    got = fleet.ask(
        "M0", queries, lambda: None, fresh=True, on_reply=publish, follow_up=follow
    )
    assert [r["answer"] for r in got] == ["1", "3"]
    assert answered == [(1, 2, "2"), (1, 3, "3"), (0, 1, "1")]
    fleet.evaluation = True
    with pytest.raises(ValueError, match="follow-up"):
        fleet.ask("M0", queries, lambda: None, follow_up=follow)
