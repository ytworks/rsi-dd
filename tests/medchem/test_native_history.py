"""Private, durable evidence survives queue cleanup and evaluator restart."""

import json
import zlib
from contextlib import closing
from dataclasses import asdict

import pytest

pytest.importorskip("rdkit")
from test_all_failed_exploration import CASES, POLICY, collection
from test_assessment import CANDIDATE, env  # noqa: F401
from test_forecast_live import expose

from rsi.continuous.ledger import Ledger
from rsi.medchem import assessment, forecast, live, stream
from rsi.medchem.common import digest, dumps, read, write


@pytest.mark.parametrize(
    "service_type", [assessment.Assessment, forecast.ForecastAssessment]
)
def test_only_private_archive_keeps_original_completion(service_type, env, monkeypatch):  # noqa: F811
    def connect():
        return closing(
            service_type(
                env.fleet,
                env.cfg,
                **{
                    k: getattr(env, k)
                    for k in ("state", "reports", "private", "requests")
                },
            )
        )

    trace = "  原文\nΔlogD = −2 × 10⁻³\n "
    raw_ids = [114, 19, 10, 123, 392]
    original = env.fleet.ask

    def ask(key, queries, check, *, fresh, on_reply):
        def finish(i, query, reply):
            on_reply(
                i,
                query,
                dict(
                    reply,
                    answer=" \n" + reply["answer"] + "  ",
                    reasoning=trace,
                    ids=raw_ids,
                    finish_reason="stop",
                    tool_calls=[],
                ),
            )

        return original(key, queries, check, fresh=fresh, on_reply=finish)

    monkeypatch.setattr(env.fleet, "ask", ask)
    expose(env.fleet.root / CANDIDATE, 1)
    path = env.enqueue(1, CANDIDATE)
    with connect() as service:
        assert service.poll()
        report = read(path)
        assert "原文" not in path.read_text() and "ids" not in report
        model = report["model_id"]
        assert report["stats"]["exact"] == 1
        task_id, seed, payload = service.db.execute(
            "SELECT task,seed,payload FROM completion WHERE model=? LIMIT 1", (model,)
        ).fetchone()
        record = json.loads(zlib.decompress(payload))
        reply = record["original"]["reply"]
        assert reply["reasoning"] == trace and reply["ids"] == raw_ids
        assert reply["answer"].startswith(" \n{") and reply["answer"].endswith("}  ")
        assert record["original"]["receipt"]["response_hash"]
    with connect() as service:
        tasks, seeds, _ = service._cohort("gate")
        before = list(env.fleet.calls)
        assert (
            len(service._measure(CANDIDATE, model, tasks, seeds, lambda *_: None)) == 16
        )
        assert env.fleet.calls == before
        # A forged score checksum alone cannot authenticate a changed draw.
        row = json.loads(
            service.db.execute(
                "SELECT row FROM cell WHERE model=? AND task=? AND seed=?",
                (model, task_id, seed),
            ).fetchone()[0]
        )
        reply["reasoning"] = "edited"
        record["checksum"] = digest([model, row, record["original"]])
        with service.db:
            service.db.execute(
                "UPDATE completion SET payload=? WHERE model=? AND task=? AND seed=?",
                (zlib.compress(dumps(record).encode()), model, task_id, seed),
            )
        with pytest.raises(ValueError, match="completion changed"):
            service._measure(CANDIDATE, model, tasks, seeds, lambda *_: None)
        assert env.fleet.calls == before


def test_committed_training_draws_survive_replay_rotation_and_fork(
    tmp_path, monkeypatch
):
    path = tmp_path / "ledger.db"
    monkeypatch.setattr(live, "QUEUE", tmp_path / "incoming")
    recipe = asdict(POLICY)
    ledger = Ledger(path, "same-assets", recipe)
    expected = []
    for step in (1, 2, 3):
        _, _, row, _ = collection(step)
        source = live.QUEUE / "1/ready" / (row["id"] + ".json")
        write(source, row)
        example = stream._restore(CASES[step], row, strategy=POLICY)
        state = ledger.state()
        batch = {
            "step": step,
            "key": digest(step),
            "generation": step,
            "parent": state["latest"],
            "reference_key": state["latest"],
            "recipe": recipe,
            "cursor": {},
            "examples": [live.dump_example(example)],
            "ordered_ids": [example.key()],
            "used": [row["id"]],
        }
        batch = json.loads(dumps(batch))
        ledger.reserve(batch)
        with pytest.raises(ValueError, match="missing training history"):
            ledger.training_examples(step)
        ledger.commit(batch, {"step": step, "loss": 1}, 1)
        expected.append(batch["examples"])
        assert not list(live.ingest(ledger)) and not source.exists()
    ledger.db.close()
    ledger = Ledger(path, "same-assets", recipe)
    assert ledger.last_batch()["step"] == 3
    assert [ledger.training_examples(n) for n in (1, 2, 3)] == expected
    assert expected[0][0]["native"]["trials"][0]["reasoning"] == "OK! OK."
    assert all(
        "examples" not in r and "OK! OK." not in dumps(r) for r in ledger.since(0)
    )
    fork = Ledger(tmp_path / "fork.db", "same-assets", recipe)
    fork.branch(ledger, 2)
    assert fork.training_examples(1) == expected[0]
    with pytest.raises(ValueError, match="missing training history"):
        fork.training_examples(3)
    with ledger.db:
        ledger.db.execute(
            "UPDATE training_history SET payload=(SELECT payload FROM training_history WHERE step=2) WHERE step=1"
        )
    with pytest.raises(ValueError, match="checksum"):
        ledger.training_examples(1)
    fork.db.close()
    ledger.db.close()
