"""Train-only channel diagnostic, with no model files, GPUs, or live network."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("rdkit")
from scripts import medchem_channel_probe as probe


def task(index):
    return SimpleNamespace(
        prompt=f"fixture-{index}",
        image_refs=(),
        verifier_spec={
            "draw": [],
            "family": "prediction",
            "skills": ["prediction"],
            "log": False,
            "expected": {"value": 2, "unit": "x"},
        },
    )


@pytest.mark.parametrize("full", [False, True])
def test_probe_reports_channel_counts_and_only_limits_branch_checks(
    monkeypatch, capsys, full
):
    records = list(range(64))

    def load(path, role, cfg):
        assert str(path) == "/public" and role == "train"
        return records

    def fixed_tasks(rows, role, seed):
        assert role == "train" and rows == records[: len(rows)]
        return [task(i) for i in rows]

    def handler(request):
        assert (
            request.url.host == "vllm2" and request.url.path == "/v1/chat/completions"
        )
        body = json.loads(request.content)
        assert body["model"] == probe.BASE and body["return_token_ids"]
        assert body["reasoning_effort"] in ("low", "medium")
        assert "thinking_token_budget" not in body
        index = int(body["messages"][0]["content"][0]["text"].split("-")[1]) % 4
        ids = ([200001, 200008], [200001, 200004], [200001, 200008], [8, 9])
        row = {"token_ids": ids[index]}
        if not full:
            assert body["max_tokens"] == 2 and body["temperature"] == 0
            return httpx.Response(200, json={"choices": [row]})
        assert (
            body.get("max_tokens") is None and body.get("max_completion_tokens") is None
        )
        # The third reply looks correct but ended at the context boundary.
        row["finish_reason"] = "length" if index == 2 else "stop"
        row["message"] = {
            "content": json.dumps({"value": [2, 1, 2, 0][index], "unit": "x"}),
        }
        return httpx.Response(
            200, json={"choices": [row], "usage": {"completion_tokens": 9000 + index}}
        )

    client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: client(transport=httpx.MockTransport(handler), **kw),
    )
    monkeypatch.setattr(probe, "load", load)
    monkeypatch.setattr(probe, "task_set", fixed_tasks)
    args = [
        "probe",
        "--replica",
        "2",
        "--count",
        "8",
        "--generations",
        "0",
        "--effort",
        "low",
        "medium",
    ]
    monkeypatch.setattr(sys, "argv", args + (["--full"] if full else []))
    probe.main()
    output = capsys.readouterr().out
    reports = [json.loads(line) for line in output.splitlines()]
    assert [r["effort"] for r in reports] == ["low", "medium"]
    assert "fixture-" not in output and "token_ids" not in output
    for report in reports:
        assert report["n"] == 8 and report["full"] is full
        assert report["generation"] == 0 and report["step"] == "M0"
        assert report["thinking"] == 4 and report["direct"] == 2
        if full:
            assert report["tokens"] == 9001.5
            assert report["credit"] == 0.375 and report["exact"] == 0.25
            assert report["truncated"] == 0.25
        else:
            assert {"credit", "exact", "tokens", "truncated"}.isdisjoint(report)


@pytest.mark.parametrize("generation,failed", [(3, False), (-1, True)])
def test_only_own_adapter_is_unloaded_even_on_failure(
    tmp_path, monkeypatch, generation, failed
):
    key = "a" * 64
    step = tmp_path / (
        "serve/latest.json" if generation == -1 else "state/generations/000000003.json"
    )
    step.parent.mkdir(parents=True)
    step.write_text(json.dumps({"key": key, "step": 56}))
    folder = tmp_path / "ckpt" / key
    (folder / "vllm").mkdir(parents=True)
    weights = folder / "vllm/adapter_model.safetensors"
    weights.write_bytes(b"fixture")
    (folder / "binding.json").write_text(json.dumps({"served": probe.sha(weights)}))
    monkeypatch.setattr(probe, "Path", lambda path: tmp_path / path.lstrip("/"))
    active = {"mc-running", "diag-concurrent"}
    changes = []

    def handler(request):
        payload = json.loads(request.content)
        name = payload["lora_name"]
        assert name not in {"mc-running", "diag-concurrent"}
        if request.url.path == "/v1/load_lora_adapter":
            assert name.startswith("diag-") and payload["lora_path"] == str(
                folder / "vllm"
            )
            active.add(name)
        else:
            assert request.url.path == "/v1/unload_lora_adapter"
            active.remove(name)
        changes.append(name)
        return httpx.Response(200)

    with httpx.Client(
        base_url="http://vllm0:8000/v1", transport=httpx.MockTransport(handler)
    ) as client:
        with probe.adapter(client, 0) as base:
            assert base == (probe.BASE, "M0")
        assert not changes
        expectation = pytest.raises(InterruptedError) if failed else nullcontext()
        with expectation, probe.adapter(client, generation) as (name, step_number):
            assert step_number == 56 and name in active
            if failed:
                raise InterruptedError
        assert changes == [name, name]
        assert active == {"mc-running", "diag-concurrent"}
        weights.write_bytes(b"mutated")
        with pytest.raises(ValueError), probe.adapter(client, generation):
            pytest.fail("unverified adapter entered the replica")
        assert changes == [name, name]


def test_decision_probability_only_when_reported_on_model_prefix():
    row = {
        "token_ids": [200001, 200004],
        "logprobs": {
            "content": [
                {},
                {
                    "top_logprobs": [
                        {"token": "<|content_thinking|>", "logprob": -0.69314718}
                    ]
                },
            ]
        },
    }
    assert probe.decision_probability(row) == pytest.approx(0.5)
    row["token_ids"][0] = 9
    assert probe.decision_probability(row) is None
    row["token_ids"][0] = 200001
    row["logprobs"]["content"][1]["top_logprobs"].clear()
    assert probe.decision_probability(row) is None
