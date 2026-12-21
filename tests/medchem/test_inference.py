"""Exercise the local replica scheduler with real httpx clients and no sockets."""

from __future__ import annotations

import asyncio
import json
import socket
import time
from types import SimpleNamespace

import httpx
import pytest

from rsi.medchem.common import BASE, config, write
from rsi.serve.client import RequestRejected

pytest.importorskip("rdkit")
from rsi.medchem import inference, tasks


@pytest.fixture
def fleet(tmp_path):
    cfg = dict(config(), concurrency=1, eval_concurrency=1)
    return inference.Fleet(cfg, tmp_path, tmp_path / "cache", evaluation=True)


def query(seed, kind="medchem"):
    task = tasks.MedChemFamily().make(
        {
            "group": "fixture",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [{"smiles": "C" * i, "value": i} for i in range(1, 5)],
        },
        "structure",
        1,
        role="gate",
    )
    return task.model_copy(update={"kind": kind}), seed, ""


def intercept(monkeypatch, handler):
    client = httpx.AsyncClient

    def unexpected_network(*args, **kwargs):
        pytest.fail("unexpected network access in mocked replica test")

    def mock_client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return client(*args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", unexpected_network)
    monkeypatch.setattr(socket.socket, "connect", unexpected_network)
    monkeypatch.setattr(httpx, "AsyncClient", mock_client)


def models(*names):
    return httpx.Response(200, json={"data": [{"id": n} for n in (BASE, *names)]})


def answer(seed):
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


def test_calibration_uses_two_public_replicas_then_restores_rollout(
    monkeypatch, tmp_path
):
    cfg = dict(config(), concurrency=2, eval_concurrency=1)
    fleet = inference.Fleet(cfg, tmp_path, tmp_path / "cache")
    activated, clients = set(), []
    client = inference.Client

    def watch(urls, **kwargs):
        clients.append((list(urls), kwargs["max_concurrency"]))
        return client(urls, **kwargs)

    async def handler(request):
        if request.url.path == "/v1/models":
            activated.add(request.url.host)
            return models()
        return answer(json.loads(request.content)["seed"])

    intercept(monkeypatch, handler)
    monkeypatch.setattr(inference, "Client", watch)
    with pytest.raises(InterruptedError), fleet.calibration_load():
        with pytest.raises(ValueError, match="unassisted"):
            fleet.ask("M0", [query(1, "medchem_plan")], lambda: None)
        fleet.ask("M0", [query(1)], lambda: None, fresh=True)
        raise InterruptedError
    fleet.ask("M0", [query(2)], lambda: None)
    assert activated == {f"vllm{i}" for i in range(5)}
    assert clients == [(fleet.urls[:2], 2), (fleet.urls, 10)]


def test_refills_without_waiting_for_slowest_and_keeps_input_order(monkeypatch, fleet):
    third = asyncio.Event()
    started = []
    live = 0

    async def handler(request):
        nonlocal live
        if request.url.path == "/v1/models":
            return models()
        seed = json.loads(request.content)["seed"]
        started.append(seed)
        live += 1
        assert live <= fleet.limit == 2
        if seed == 1:
            # A barrier between 1,2 and 3,4 would deadlock.
            await asyncio.wait_for(third.wait(), timeout=2)
        if seed == 3:
            assert live == 2
            third.set()
        await asyncio.sleep(0)
        live -= 1
        return answer(seed)

    intercept(monkeypatch, handler)
    queries = [query(seed) for seed in range(1, 10)]
    got = fleet.ask("M0", queries, lambda: time.time() + 5)
    assert [r["answer"] for r in got] == [str(i) for i in range(1, 10)]
    assert fleet.ask("M0", queries, lambda: None) == got
    assert started == list(range(1, 10))


@pytest.mark.parametrize("rejected", [True, False])
def test_error_cancels_peers_and_reuses_only_successes(monkeypatch, fleet, rejected):
    started, cancelled = [], []
    retry = False

    async def handler(request):
        if request.url.path == "/v1/models":
            return models()
        seed = json.loads(request.content)["seed"]
        started.append(seed)
        if retry or seed == 2:
            return answer(seed)
        if seed == 3 and rejected:
            return httpx.Response(400, text="rejected")
        try:
            await asyncio.sleep(5)
        finally:
            cancelled.append(seed)

    intercept(monkeypatch, handler)
    queries = [query(i) for i in range(1, 5)]
    with pytest.raises(RequestRejected if rejected else TimeoutError):
        fleet.ask("M0", queries, lambda: time.time() + 0.25)
    assert fleet.active is None
    assert sorted(cancelled) == ([1] if rejected else [1, 3])
    assert started == [1, 2, 3]
    retry = True
    answers = fleet.ask("M0", queries, lambda: None)
    assert started[3:] == [1, 3, 4]
    assert [a["ids"] for a in answers] == [[1], [2], [3], [4]]


def test_planning_uses_separate_effort_in_cache(monkeypatch, fleet):
    fleet.evaluation = False
    calls = []

    async def handler(request):
        if request.url.path == "/v1/models":
            return models()
        body = json.loads(request.content)
        assert body["return_token_ids"] is True
        calls.append((body["reasoning_effort"], body["max_tokens"]))
        return answer(body["seed"])

    intercept(monkeypatch, handler)
    plan = query(7, "medchem_plan")
    got = fleet.ask("M0", [plan, query(7)], lambda: None)
    assert [r["ids"] for r in got] == [[7], [7]]
    assert calls == [("low", None), (fleet.cfg["effort"], None)]
    fleet.ask("M0", [plan], lambda: None)
    assert len(calls) == 2
    fleet.cfg["plan_effort"] = "minimal"
    fleet.ask("M0", [plan], lambda: None)
    assert calls[2:] == [("minimal", None)]


@pytest.mark.parametrize("evaluation", [False, True])
def test_all_roles_can_use_remaining_context_and_save_complete_replies(
    monkeypatch, fleet, evaluation
):
    fleet.evaluation = evaluation
    calls = []

    async def handler(request):
        if request.url.path == "/v1/models":
            return models()
        body = json.loads(request.content)
        assert body["max_tokens"] is None
        assert "thinking_token_budget" not in body
        calls.append(body["seed"])
        result = answer(body["seed"]).json()
        result["usage"] = {
            "completion_tokens": 9273,
            "completion_tokens_details": {"reasoning_tokens": 9222},
        }
        if body["seed"] == 3:
            result["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=result)

    intercept(monkeypatch, handler)
    kinds = ("medchem", "medchem" if evaluation else "medchem_plan", "medchem")
    requests = [query(i, kind) for i, kind in enumerate(kinds, 1)]
    first = fleet.ask("M0", requests, lambda: None)
    assert first == fleet.ask("M0", requests, lambda: None)
    assert len(calls) == len(kinds)
    assert all(r["reasoning_tokens"] == 9222 and r["tokens"] == 9273 for r in first)
    assert first[0]["answer"] == "1" and first[0]["calls"] == 1
    assert first[-1]["answer"] == "3" and first[-1]["truncated"]
    assert first[-1]["response_hash"]


def test_deadline_applies_to_replica_switch_before_first_completion(monkeypatch, fleet):
    cancelled = []

    async def handler(request):
        assert request.url.path == "/v1/models"
        try:
            await asyncio.sleep(5)
        finally:
            cancelled.append(request.url.host)

    intercept(monkeypatch, handler)
    with pytest.raises(TimeoutError):
        fleet.ask("M0", [query(1)], lambda: time.time() + 0.25)
    assert fleet.active is None and sorted(cancelled) == ["vllm5", "vllm6"]


@pytest.mark.parametrize("evaluation", [True, False])
def test_only_fully_verified_active_adapter_skips_recheck(
    monkeypatch, fleet, evaluation
):
    fleet = inference.Fleet(fleet.cfg, fleet.root, fleet.cache, evaluation=evaluation)
    key, fingerprint = "a" * 64, "c" * 64
    write(fleet.root / key / "binding.json", {"served": fingerprint})
    loaded, checks = {}, []
    fail = False

    def verify(path, *args):
        checks.append(path)
        if evaluation:
            return SimpleNamespace(sha256=fingerprint, dir="/admitted/ok")
        return fingerprint

    async def handler(request):
        host = request.url.host
        if request.url.path == "/v1/models":
            return models(*loaded.get(host, []))
        data = json.loads(request.content)
        if request.url.path == "/v1/unload_lora_adapter":
            assert loaded.pop(host) == [data["lora_name"]]
        else:
            assert request.url.path == "/v1/load_lora_adapter"
            if fail and host in ("vllm1", "vllm6"):
                return httpx.Response(500)
            loaded[host] = [data["lora_name"]]
        return httpx.Response(200)

    intercept(monkeypatch, handler)
    monkeypatch.setattr(inference, "admit" if evaluation else "sha", verify)
    name = fleet.activate(key)
    assert fleet.activate(key) == name and len(checks) == 1
    assert len(loaded) == len(fleet.urls)
    fail = True
    with pytest.raises(httpx.HTTPStatusError):
        fleet.activate(key, reload=True)
    assert fleet.active is None and len(checks) == 2
    fail = False
    assert fleet.activate(key) == name and len(checks) == 3
    assert len(loaded) == len(fleet.urls)
    write(fleet.root / key / "binding.json", {"served": "tampered"})
    with pytest.raises(ValueError, match="changed"):
        fleet.activate(key, reload=True)
    assert fleet.active is None


@pytest.mark.parametrize("evaluation", [False, True])
def test_assistance_rejected_before_activation(monkeypatch, fleet, evaluation):
    fleet.evaluation = evaluation
    monkeypatch.setattr(fleet, "activate", lambda *_: pytest.fail("unexpected load"))
    task, seed, _ = query(3)
    evidence = dict(task.verifier_spec, evidence_format="assay-json-v2")
    refused = [
        query(1, "medchem_retry"),
        query(2, "medchem_revision"),
        (task.model_copy(update={"verifier_spec": evidence}), seed, ""),
        (task, seed, "\nReview your prior answer."),
    ]
    if evaluation:
        refused.extend(
            [
                query(4, "medchem_plan"),
                (task.model_copy(update={"prompt": task.prompt + "!"}), seed, ""),
                (task.model_copy(update={"image_refs": ()}), seed, ""),
            ]
        )
    for bad in refused:
        with pytest.raises(ValueError, match="MedChem"):
            fleet.ask("M0", [query(0), bad], lambda: None)


def test_follow_up_cannot_append_text_or_retry(monkeypatch, fleet):
    fleet.evaluation = False
    calls = []

    async def handler(request):
        if request.url.path == "/v1/models":
            return models()
        calls.append(json.loads(request.content)["seed"])
        return answer(1)

    intercept(monkeypatch, handler)
    for bad in (query(2, "medchem_retry"), (query(2)[0], 2, "hint")):
        with pytest.raises(ValueError, match="MedChem"):
            fleet.ask(
                "M0",
                [query(1)],
                lambda: None,
                fresh=True,
                follow_up=lambda *_, q=bad: q,
            )
    assert calls == [1, 1]


def test_missing_final_never_uses_reasoning_or_repeats(monkeypatch, fleet):
    task, seed, extra = query(8)
    reasoning = json.dumps(task.verifier_spec["expected"])
    calls = []

    async def handler(request):
        if request.url.path == "/v1/models":
            return models()
        calls.append(request)
        data = answer(seed).json()
        data["choices"][0]["message"] = {"content": None, "reasoning": reasoning}
        return httpx.Response(200, json=data)

    intercept(monkeypatch, handler)
    (reply,) = fleet.ask("M0", [(task, seed, extra)], lambda: None)
    assert len(calls) == 1
    assert reply["reasoning"] == reasoning and reply["answer"] == ""


@pytest.mark.parametrize(
    "reason,tools",
    [("stop", False), ("content_filter", False), ("tool_calls", True), ("stop", True)],
)
def test_only_original_input_and_native_final_are_eligible(
    monkeypatch, fleet, reason, tools
):
    q = query(7)
    task, seed, _ = q
    correct = json.dumps(task.verifier_spec["expected"])
    # A complete fenced answer must remain invalid. A syntactically perfect
    # answer in a filtered response or tool call must also earn zero.
    complete = reason == "stop" and not tools
    raw = f"  \n```json\n{correct}\n```\n" if complete else correct
    tool_calls = [{"id": "unexpected"}] if tools else []
    seen = []

    async def handler(request):
        if request.url.path == "/v1/models":
            return models()
        body = json.loads(request.content)
        seen.append(body)
        data = answer(seed).json()
        data["choices"][0].update(
            finish_reason=reason,
            message={"content": raw, "reasoning": correct, "tool_calls": tool_calls},
        )
        return httpx.Response(200, json=data)

    intercept(monkeypatch, handler)
    (reply,) = fleet.ask("M0", [q], lambda: None)
    assert fleet.ask("M0", [q], lambda: None) == [reply]
    assert seen == [
        {
            "model": BASE,
            "messages": tasks.messages(task),
            "seed": seed,
            "reasoning_effort": fleet.cfg["effort"],
            "return_token_ids": True,
            "max_tokens": None,
        }
    ]
    assert reply["finish_reason"] == reason
    assert reply["tool_calls"] == tool_calls
    assert reply["reasoning"] == correct
    assert reply["answer"] == raw
    assert not inference.native_io.score(task.verifier_spec, reply).exact
