"""Exercise the two-slot scheduler and real MedChem HTTP path without sockets."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event, Lock
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("rdkit")

from rsi.medchem.adapter_pool import AdapterPool
from rsi.medchem.common import BASE, VERSION, config, digest, sha, write
from rsi.serve.client import RequestRejected
from rsi.store.schemas import Task

A, B, C, D, E = (c * 64 for c in "abcde")


def question(seed=1, kind="medchem"):
    task = Task(
        task_id=digest([VERSION, None, "fixture", [], 1]),
        gen=0,
        domain="medchem",
        kind=kind,
        prompt="fixture",
        verifier_spec={"draw": []},
        proposer_ckpt="M0",
        seed=1,
    )
    return task, seed, ""


@pytest.fixture
def server(tmp_path, monkeypatch):
    names = {}
    for key in (A, B, C, D, E):
        folder = tmp_path / key
        (folder / "vllm").mkdir(parents=True)
        weights = folder / "vllm/adapter_model.safetensors"
        weights.write_text(A if key == E else key)
        fp = sha(weights)
        write(folder / "binding.json", {"served": fp})
        names[key] = "mc-" + fp[:32]
    loaded, pins, live = set(), Counter(), Counter()
    lock = Lock()
    events, bodies = [], []
    fixture = SimpleNamespace(
        names=names,
        loaded=loaded,
        pins=pins,
        events=events,
        bodies=bodies,
        block={},
        fail_load=False,
    )

    @contextmanager
    def pin(keys):
        with lock:
            pins.update(keys)
        try:
            yield
        finally:
            with lock:
                pins.subtract(keys)

    def control(request):
        assert request.url.host == "vllm3"
        if request.url.path == "/v1/models":
            return httpx.Response(
                200, json={"data": [{"id": n} for n in [BASE, *loaded]]}
            )
        body = json.loads(request.content)
        name = body["lora_name"]
        if request.url.path == "/v1/load_lora_adapter":
            key = next(
                k for k in names if str(tmp_path / k / "vllm") == body["lora_path"]
            )
            assert name == names[key] and pins[key] > 0
            assert len(loaded) < 2 and name not in loaded
            if not fixture.fail_load:
                loaded.add(name)
            events.append(("load", name))
        else:
            assert request.url.path == "/v1/unload_lora_adapter"
            with lock:
                assert not live[name], "in-flight adapter was evicted"
            loaded.remove(name)
            events.append(("unload", name))
        return httpx.Response(200)

    async def complete(request):
        assert request.url.host == "vllm3"
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["return_token_ids"] and body.get("max_tokens") is None
        assert "thinking_token_budget" not in body
        model, seed = body["model"], body["seed"]
        assert model == BASE or model in loaded
        with lock:
            live[model] += 1
            bodies.append(body)
        try:
            if seed in fixture.block:
                entered, release = fixture.block[seed]
                entered.set()
                assert release.wait(10)
            if seed == 404:
                return httpx.Response(400, text="rejected")
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": str(seed), "reasoning": "fixture"},
                            "finish_reason": "stop",
                            "token_ids": [seed],
                        }
                    ],
                    "usage": {
                        "completion_tokens": 7000,
                        "completion_tokens_details": {"reasoning_tokens": 6900},
                    },
                },
            )
        finally:
            with lock:
                live[model] -= 1

    sync, asynchronous = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: sync(transport=httpx.MockTransport(control), **kw)
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: asynchronous(**{**kw, "transport": httpx.MockTransport(complete)}),
    )
    fixture.pool = AdapterPool(config(), tmp_path, "http://vllm3:8000/v1", pin)
    try:
        yield fixture
    finally:
        fixture.pool.close()
        assert not any(pins.values())
        assert not any(live.values())
        assert not fixture.pool.snapshot()["active"]


def test_two_busy_adapters_hold_old_turns_and_coalesce_intermediate_steps(server):
    pool, names = server.pool, server.names
    latest, looked_up = [C], Event()
    server.block = {seed: (Event(), Event()) for seed in (1, 2)}

    def current():
        looked_up.set()
        return latest[0]

    with ThreadPoolExecutor(3) as workers:
        try:
            first = workers.submit(pool.ask_one, A, question(1))
            assert server.block[1][0].wait(3)
            second = workers.submit(pool.ask_one, B, question(2))
            assert server.block[2][0].wait(3)
            newest = workers.submit(pool.ask_one, current, question(3))
            assert looked_up.wait(3)
            assert pool.snapshot()["waiting"] == 1 and not newest.done()
            assert pool.snapshot()["active"] == {A: 1, B: 1}
            assert +server.pins == {A: 1, B: 1}
            # The frozen base and already resident adapter remain usable.
            assert pool.ask_one("M0", question(4))[0] == "M0"
            assert pool.ask_one(B, question(5))[0] == B
            latest[0] = D
            server.block[2][1].set()
            assert second.result(3)[0] == B
            assert newest.result(3)[0] == D
            assert not first.done()
            assert pool.snapshot()["active"] == {A: 1}
            assert server.loaded == {names[A], names[D]}
            assert ("load", names[C]) not in server.events
        finally:
            for _, release in server.block.values():
                release.set()
        assert first.result(3)[0] == A
    stats = pool.snapshot()
    assert stats["requests"] == stats["completed"] == 5
    assert stats["failed"] == stats["waiting"] == 0
    assert stats["loads"] == 3 and stats["unloads"] == 1


def test_preserve_active_alias_and_never_evict_unmanaged_adapter(server):
    pool, names = server.pool, server.names
    server.loaded.update({names[A], "diag-external"})
    server.block[1] = (Event(), Event())
    with ThreadPoolExecutor(1) as workers:
        try:
            original = workers.submit(pool.ask_one, A, question(1))
            assert server.block[1][0].wait(3)
            assert pool.ask_one(E, question(2))[0] == E  # identical weights
            assert not server.events
            assert names[A] == names[E]
        finally:
            server.block[1][1].set()
        assert original.result(3)[0] == A
    assert pool.ask_one(B, question(3))[0] == B
    assert server.loaded == {"diag-external", names[B]}
    assert server.events == [("unload", names[A]), ("load", names[B])]


def test_restart_stale_single_writer_and_failure_release(server, tmp_path):
    pool, names = server.pool, server.names
    server.loaded.update({names[A], names[B]})
    assert pool.ask_one(A, question())[0] == A
    assert not server.events
    with pytest.raises(RequestRejected):
        pool.ask_one(C, question(404))
    assert server.loaded == {names[A], names[C]}
    assert pool.snapshot()["active"] == {} and not any(server.pins.values())
    server.loaded.clear()  # vLLM restarted independently
    server.fail_load = True
    with pytest.raises(RuntimeError, match="did not load"):
        pool.ask_one(C, question())
    server.fail_load = False
    assert pool.ask_one(C, question())[0] == C
    assert server.loaded == {names[C]}
    (tmp_path / C / "vllm/adapter_model.safetensors").write_text("corrupt")
    with pytest.raises(ValueError, match="changed"):
        pool.ask_one(C, question())
    assert pool.snapshot()["failed"] == 3


def test_selector_retries_reclaimed_snapshot_and_fixed_key_fails_closed(server):
    missing = "f" * 64
    current = iter([missing, A, A])
    assert server.pool.ask_one(lambda: next(current), question())[0] == A
    with pytest.raises(FileNotFoundError):
        server.pool.ask_one(missing, question())
    with pytest.raises(ValueError):
        server.pool.ask_one("../adapter", question())
    assert len(server.bodies) == 1


def test_ordered_batch_keeps_effort_and_reasoning(server):
    tasks = [question(5), question(12, "medchem_plan"), question(3)]
    replies = server.pool.ask(A, tasks)
    assert [r["answer"] for r in replies] == ["5", "12", "3"]
    assert all(
        r["reasoning"] == "fixture" and r["reasoning_tokens"] == 6900 for r in replies
    )
    assert [r["ids"] for r in replies] == [[5], [12], [3]]
    assert len(server.events) == 1
    cfg = config()
    assert {b["seed"]: b["reasoning_effort"] for b in server.bodies} == {
        5: cfg["effort"],
        12: cfg["plan_effort"],
        3: cfg["effort"],
    }


@pytest.mark.parametrize("kind", ["medchem_retry", "medchem_revision"])
def test_adapter_pool_cannot_retry_or_revise_answers(server, kind):
    with pytest.raises(ValueError, match="unassisted"):
        server.pool.ask_one("M0", question(kind=kind))
    assert server.bodies == []


def test_student_refills_newer_slot_until_older_tail_drains(server):
    pool, names = server.pool, server.names
    server.block = {seed: (Event(), Event()) for seed in (1, 2)}
    latest = [A]

    def student(seed):
        return pool.ask_one(lambda: latest[0], question(seed), follow_latest=True)[0]

    with ThreadPoolExecutor(2) as workers:
        try:
            tail = workers.submit(student, 1)
            assert server.block[1][0].wait(3)
            latest[0] = B
            new = workers.submit(student, 2)
            assert server.block[2][0].wait(3)
            latest[0] = C
            assert student(3) == B
            latest[0] = D
            assert student(4) == B
            server.block[1][1].set()
            assert tail.result(timeout=3) == A
            assert student(5) == D
            assert server.loaded == {names[B], names[D]}
        finally:
            for _, release in server.block.values():
                release.set()
        assert new.result(3) == B
    assert pool.snapshot()["coalesced"] == 2
