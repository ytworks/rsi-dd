"""GPU time of a replica shared out among its requests (rsi/serve/meter.py, rsi/serve/client.py).

Review 4810811476: `wall_s / requests in flight at completion` summed over 8 near-simultaneous
~50 ms requests on one replica came to about 2.7 times the replica's busy interval, and two clients
of the same replica did not share the denominator. The costs must add up to the busy time - the
union of the requests' intervals - whatever the overlap and whichever client or process sent them."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from rsi.serve import meter as M
from rsi.serve.client import Client, ServerUnavailable
from rsi.store.schemas import InferenceConfig

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=64)
REPO = Path(__file__).resolve().parents[2]


class Clock:
    def __init__(self, t=1_000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(M.time, "time", c)
    return c


def run(meter_like, clock, plan):
    """`plan`: (name, start, end) per request, all on the meters given by name prefix. Returns name -> cost."""
    events = sorted([(s, 1, n) for n, s, _ in plan] + [(e, 0, n) for n, _, e in plan])  # ends before starts at a tie
    tickets, cost = {}, {}
    for t, kind, name in events:
        clock.t = 1_000.0 + t
        m = meter_like(name)
        if kind == 1:
            tickets[name] = m.start(60)
        else:
            cost[name] = m.end(tickets.pop(name))
    return cost


def union(plan):
    return M.union_s([(s, e) for _, s, e in plan])


CASES = {
    "single": [("a", 0, 5)],
    "partial overlap": [("a", 0, 4), ("b", 2, 6)],
    "simultaneous end": [(f"r{i}", 0.001 * i, 0.05) for i in range(8)],
    "gap between": [("a", 0, 1), ("b", 3, 4), ("c", 3.5, 6)],
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("shared", [True, False])
def test_costs_add_up_to_the_busy_time(case, shared, clock, tmp_path):
    plan = CASES[case]
    m = M.ReplicaMeter(f"k-{case}-{shared}".replace(" ", "_"), tmp_path if shared else None)
    cost = run(lambda name: m, clock, plan)
    snap = m.snapshot()
    assert sum(cost.values()) == pytest.approx(union(plan), abs=1e-9)
    assert snap["busy_s"] == pytest.approx(union(plan), abs=1e-9) and snap["n_in_flight"] == 0
    assert snap["charged_s"] == pytest.approx(snap["busy_s"], abs=1e-9)
    if case == "single":
        assert cost["a"] == pytest.approx(5.0)
    if case == "partial overlap":  # alone 2 s, shared 2 s (half each), alone 2 s
        assert cost == pytest.approx({"a": 3.0, "b": 3.0})
    if case == "simultaneous end":
        # the old estimate: wall / in flight at completion, with all eight ending together
        old = sum((0.05 - s) / (8 - k) for k, (_, s, _) in enumerate(plan))
        assert old > 2 * union(plan)  # about 2.7 x what the replica was busy
    if shared:  # every request is logged, the log adds up as well
        logged = M.read_intervals(tmp_path, m.key)
        assert len(logged) == len(plan) and sum(x["gpu_s"] for x in logged) == pytest.approx(union(plan), abs=1e-9)
        assert M.union_s([(x["t0"], x["t1"]) for x in logged]) == pytest.approx(union(plan), abs=1e-9)


def test_two_clients_of_one_replica_share_its_clock(clock, tmp_path):
    # two meters (two clients, here also distinct names of the same loopback server) on one directory
    key = M.replica_key("http", "localhost", 8000)
    assert key == M.replica_key("http", "127.0.0.1", 8000)
    a, b = M.ReplicaMeter(key, tmp_path, client="A"), M.ReplicaMeter(key, tmp_path, client="B")
    plan = [("A1", 0, 4), ("B1", 1, 3), ("A2", 2, 5), ("B2", 6, 7)]
    cost = run(lambda name: a if name.startswith("A") else b, clock, plan)
    assert sum(cost.values()) == pytest.approx(union(plan), abs=1e-9)  # 6 s busy, not 9.5
    assert cost["B1"] == pytest.approx(1 / 2 + 1 / 3)  # [1,2): 2 in flight, [2,3): 3 in flight


def test_another_process_on_the_same_replica_is_counted(tmp_path):
    """A request held open by another process makes this one's share smaller, and the two add up."""
    code = (
        "import sys, time, json; sys.path.insert(0, sys.argv[1]);"
        "from rsi.serve import meter as M;"
        "m = M.ReplicaMeter('http_loopback_9', sys.argv[2], client='other');"
        "t = m.start(60); print('started', flush=True); sys.stdin.readline();"
        "print(json.dumps({'cost': m.end(t), 'wall': t.wall_s}), flush=True)")
    p = subprocess.Popen([sys.executable, "-c", code, str(REPO), str(tmp_path)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout.readline().strip() == "started"
        mine = M.ReplicaMeter("http_loopback_9", tmp_path, client="mine")
        t = mine.start(60)
        import time
        time.sleep(0.2)
        my_cost = mine.end(t)
        p.stdin.write("\n")
        p.stdin.flush()
        other = json.loads(p.stdout.readline())
    finally:
        p.wait(timeout=30)
    assert my_cost == pytest.approx(t.wall_s / 2, rel=0.2)  # it shared the replica the whole time
    snap = mine.snapshot()
    assert my_cost + other["cost"] == pytest.approx(snap["busy_s"], rel=1e-9)
    assert snap["busy_s"] == pytest.approx(other["wall"], rel=1e-6)  # the other request covered mine


def test_a_dead_process_does_not_dilute_the_clock_forever(clock, tmp_path):
    m = M.ReplicaMeter("k-dead", tmp_path)
    t = m.start(10)  # a request whose process dies: never ended
    clock.t += 100  # past its deadline (10 s timeout + grace)
    u = m.start(10)
    clock.t += 2
    assert m.end(u) == pytest.approx(2.0)  # alone again
    snap = m.snapshot()
    assert snap["busy_s"] == pytest.approx(102.0) and snap["orphan_s"] == pytest.approx(100.0)
    assert snap["charged_s"] + snap["orphan_s"] == pytest.approx(snap["busy_s"])
    assert t.token not in json.loads((tmp_path / "k-dead" / "state.json").read_text())["inflight"]


def test_an_unwritable_directory_falls_back_to_the_process(tmp_path):
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        m = M.ReplicaMeter("k-ro", ro)
        assert m.source in ("process", "shared")  # root may write anyway
    finally:
        ro.chmod(0o700)


# ------------------------------------------------------------------ through the client

def _server(delay_s=0.05, fail_first=0):
    calls = {"n": 0}

    async def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        calls["n"] += 1
        await asyncio.sleep(delay_s)
        if calls["n"] <= fail_first:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
                                         "usage": {"completion_tokens": 3}})

    return httpx.MockTransport(handler)


async def test_eight_requests_ending_together_cost_the_busy_interval(tmp_path):
    c = Client(["http://replica:8000/v1"], transport=_server(0.05), meter_dir=tmp_path, backoff_s=0)
    atts = await asyncio.gather(*[c.complete(task_id="t", prompt="p", config=CFG, seed=i) for i in range(8)])
    await c.aclose()
    logged = M.read_intervals(tmp_path)
    busy = M.union_s([(x["t0"], x["t1"]) for x in logged])
    assert sum(a.gpu_s for a in atts) == pytest.approx(busy, rel=1e-6)
    assert busy < 0.2  # one overlapped interval of about 50 ms, not 8 x 50 ms


async def test_two_clients_in_one_process_share_a_replica(tmp_path):
    t = _server(0.05)
    c1 = Client(["http://replica:8000/v1"], transport=t, meter_dir=tmp_path)
    c2 = Client(["http://replica:8000/v1/"], transport=t, meter_dir=tmp_path)
    a = await asyncio.gather(*[c.complete(task_id="t", prompt="p", config=CFG, seed=i)
                               for i, c in enumerate([c1, c2, c1, c2])])
    await c1.aclose()
    await c2.aclose()
    busy = M.union_s([(x["t0"], x["t1"]) for x in M.read_intervals(tmp_path)])
    assert sum(x.gpu_s for x in a) == pytest.approx(busy, rel=1e-6)
    assert c1.usage()["gpu_s"] + c2.usage()["gpu_s"] == pytest.approx(busy, rel=1e-6)


async def test_failed_tries_and_failures_are_costed(tmp_path):
    c = Client(["http://replica:8000/v1"], transport=_server(0.02, fail_first=2), meter_dir=tmp_path, backoff_s=0)
    full = await c.complete_full(task_id="t", prompt="p", config=CFG, seed=0)
    assert full.n_http_tries == 3 and 0 < full.gpu_s_failed < full.attempt.gpu_s
    statuses = [x["status"] for x in M.read_intervals(tmp_path)]
    assert statuses == ["retry", "retry", "ok"]
    await c.aclose()
    c = Client(["http://replica:8000/v1"], transport=_server(0.01, fail_first=99), meter_dir=tmp_path / "b",
               backoff_s=0, max_retries=1)
    with pytest.raises(ServerUnavailable) as ei:
        await c.complete(task_id="t", prompt="p", config=CFG, seed=0)
    await c.aclose()
    u = c.usage()
    assert ei.value.gpu_s > 0 and u["n_failed"] == 1 and u["gpu_s"] == pytest.approx(ei.value.gpu_s)
    assert u["gpu_s_failed"] == pytest.approx(u["gpu_s"]) and u["n_tries"] == 2
