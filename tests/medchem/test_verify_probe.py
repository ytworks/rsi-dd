"""Public smoke evaluation through the real renderer, client and scorer, off GPU."""

import json

import httpx
import pytest

pytest.importorskip("rdkit")
from test_inference import intercept

from rsi.medchem import evaluation, inference, native_io, tasks
from rsi.medchem import verify_probe as probe
from rsi.medchem.common import VERSION, config, digest, dumps, read, sha, write
from rsi.store.schemas import derive_seed


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    cfg = config()
    public = tmp_path / "public"
    public.mkdir()
    data = public / "train_dev.jsonl"
    records = [
        {
            "group": f"dev-{i}",
            "compounds": [{"smiles": "C" * j, "value": j} for j in range(1, 6)],
            "endpoint": "LogD",
            "unit": "log10",
        }
        for i in range(10)
    ]
    data.write_text("".join(dumps(r) + "\n" for r in records))
    write(
        public / "manifest.json",
        {
            "benchmark": VERSION,
            "config": digest(cfg),
            "files": {"train_dev": sha(data)},
        },
    )
    monkeypatch.setattr(probe, "PUBLIC", public)
    monkeypatch.setattr(probe, "STATE", tmp_path / "evalstate")
    monkeypatch.setattr(evaluation, "wait_for_servers", lambda fleet: None)
    monkeypatch.setattr(inference.Fleet, "activate", lambda self, key: key)
    return evaluation.task_set(records, "train_dev", cfg["seed"])[:8]


def test_paired_fresh_public_requests(cohort, monkeypatch, capsys):
    by_seed = {derive_seed("medchem-inference", t.task_id, 53): t for t in cohort}
    seen = []

    async def handler(request):
        assert request.url.host in {"vllm5", "vllm6"}
        body = json.loads(request.content)
        task = by_seed[body["seed"]]
        assert body["messages"] == tasks.messages(task)
        assert body["return_token_ids"] and body["max_tokens"] is None
        seen.append(body)
        correct = body["model"] == "M0"
        message = {
            "content": dumps(task.verifier_spec["expected"]) if correct else "bad JSON",
            "reasoning": "secret" if correct else "",
        }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": message,
                        "token_ids": [5, 7],
                        "finish_reason": "length" if task is cohort[0] else "stop",
                    }
                ],
                "usage": {
                    "completion_tokens": 2,
                    "completion_tokens_details": {"reasoning_tokens": int(correct)},
                },
            },
        )

    intercept(monkeypatch, handler)
    candidate = "a" * 64
    for key in ("M0", candidate):
        probe.run(key)
        output = capsys.readouterr().out
        assert all(s not in output for s in ("secret", "bad JSON", "Images in order"))
        *progress, summary = [json.loads(line) for line in output.splitlines()]
        assert [r["done"] for r in progress] == list(range(1, 9))
        assert summary == read(probe.STATE / (key + ".json"))
        assert summary["key"] == key
        assert summary["seconds"] >= 0
        assert summary["n"] == summary["calls"] == 8
        assert summary["tokens"] == 16 and summary["trunc"] == 1
        assert (
            summary["thoughts"]
            == summary["reasoning_tokens"]
            == (8 if key == "M0" else 0)
        )
        assert summary["exact"] == (7 if key == "M0" else 0)
        assert summary["invalid"] == 8 - summary["exact"]
        assert summary["primary"] == summary["exact"] / 8
    assert read(probe.STATE / "M0.json")["inputs"] == summary["inputs"]
    assert not (probe.STATE / "probe").exists()
    assert [r.pop("model") for r in seen] == ["M0"] * 8 + [candidate] * 8
    assert seen[:8] == seen[8:]


@pytest.mark.parametrize(
    "failure,match",
    [("missing", "incomplete"), ("ids", "token IDs"), ("reasoning", "changed")],
)
def test_incomplete_or_corrupt_output_has_no_summary(
    cohort, monkeypatch, failure, match
):
    def ask(self, key, queries, check, *, fresh, on_reply):
        assert fresh and self.evaluation
        if failure == "missing":
            return []
        task, seed, extra = queries[0]
        assert extra == "" and set(task.verifier_spec) == {"draw", "style"}
        q = native_io.question(task, native_io.policy_hash(self.cfg, task.kind))
        row = {
            "answer": "{}",
            "reasoning": "",
            "ids": None if failure == "ids" else [5],
            "finish_reason": "stop",
            "truncated": False,
        }
        row.update(native_io.bind(q, key, seed, row))
        if failure == "reasoning":
            row["reasoning"] = "changed"
        on_reply(0, queries[0], row)

    monkeypatch.setattr(inference.Fleet, "ask", ask)
    with pytest.raises(ValueError, match=match):
        probe.run("M0")
    assert not (probe.STATE / "M0.json").exists()


def test_invalid_key_rejected_before_loading():
    with pytest.raises(ValueError, match="checkpoint key"):
        probe.run("../M0")


def test_privileged_view_rejected_before_dispatch(cohort, monkeypatch):
    monkeypatch.setattr(evaluation, "Fleet", lambda *a, **kw: pytest.fail("dispatch"))
    monkeypatch.setattr(probe.blind, "view", lambda task: task)
    with pytest.raises(ValueError, match="public question"):
        probe.run("M0")


def test_assets_are_matched_before_serving(monkeypatch, tmp_path):
    from rsi.medchem import prepare

    marker = tmp_path / "ready.json"
    write(
        marker,
        {"models": {r: v for r, v, *_ in prepare.SOURCE_PINS}, "files": "pinned"},
    )
    monkeypatch.setattr(prepare, "verify_models", lambda hf: "pinned")
    probe.check_assets(tmp_path, marker)
    monkeypatch.setattr(prepare, "verify_models", lambda hf: "modified")
    with pytest.raises(ValueError, match="changed"):
        probe.check_assets(tmp_path, marker)
    write(marker, {"models": {}, "files": "modified"})
    with pytest.raises(ValueError, match="revisions"):
        probe.check_assets(tmp_path, marker)
