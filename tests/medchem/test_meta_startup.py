"""Trial-parent identity and cooperative startup with local, synthetic data."""

import asyncio
import json
import struct
import time
from dataclasses import asdict
from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from test_shadow import records, sandbox  # noqa: F401

from rsi.medchem import common, inference, live, session, shadow, trace_candidates
from rsi.medchem.common import config, digest, dumps, read, write
from rsi.train._runtime import tensors_sha256


def _checkpoint(key, data):
    path = live.CKPT / key
    adapter = path / "adapter"
    write(adapter / "adapter_config.json", {})
    (adapter / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", 2) + b"{}" + data
    )
    binding = {
        "key": key,
        "format": 1,
        "model_revision": common.MODEL_REV,
        "train_revision": common.TRAIN_REV,
        "training_config": session._training_config(config()),
        "peft_config": common.sha(adapter / "adapter_config.json"),
        "peft": tensors_sha256(adapter),
    }
    write(path / "train_binding.json", dict(binding, manifest_hash=digest(binding)))
    return binding["peft"]


@pytest.mark.parametrize("branch", [True, False])
@pytest.mark.parametrize(
    "parent_kind", ["different", "alias", "same_key", "missing", "base"]
)
def test_meta_only_offers_kd_mix_for_distinct_trial_parent(
    sandbox,  # noqa: F811
    branch,
    parent_kind,
):
    policy = live.Recipe().v4_policy()
    alias = digest("teacher")
    weights = _checkpoint(alias, b"teacher")
    parent = sandbox["key"]
    if parent_kind == "base":
        parent = "M0"
    elif parent_kind == "same_key":
        parent = alias
    elif parent_kind != "missing":
        _checkpoint(parent, b"teacher" if parent_kind == "alias" else b"other")
    state = {
        "step": 77,
        "latest": digest("unrelated-live-tip"),
        "identity": "lineage",
        "epoch": "current",
        "code": sandbox["code"],
        "metrics": {"peft": digest("tip-weights")},
    }
    row = {"id": digest("row"), "origin": "self", "source_id": "training"}
    receipt = trace_candidates.inventory(
        state,
        dict(sandbox, step=78),
        {row["id"]: (row, True, alias)},
        lambda _: weights,
    )
    write(live.STATE / "current.json", state)
    write(live.STATE / trace_candidates.RECEIPT, receipt)
    request = dict(sandbox, key=parent, recipe=asdict(policy))
    if branch:
        request["strategy_experiment"] = "development"
    else:
        # The next rotation should test pair_share, or skip it if inactive.
        write(
            live.META / "decision.json", {"experiment_index": len(live.V3_SWITCHES) + 1}
        )

    def ask(key, queries, check, *, fresh):
        [(task, _, extra)] = queries
        assert fresh and key == parent and not extra
        choices = json.loads(task.prompt.split(". Alternatives: ")[-1])
        assert ("pair_share" in choices) == (parent_kind in ("different", "base"))
        field = "pair_share" if "pair_share" in choices else "exploration"
        return [{"answer": dumps({field: choices[field][0]})}]

    shadow.propose(
        SimpleNamespace(ask=ask),
        request,
        policy,
        records("train"),
        [row],
        dict.fromkeys(common.SKILLS, 0.5),
        shadow.Budget(request, live.settings()["meta"]),
        {},
    )


@pytest.mark.parametrize("phase", ["health", "retry", "activation"])
@pytest.mark.parametrize("reason", ["yield", "stop"])
def test_shadow_pauses_during_startup(sandbox, monkeypatch, phase, reason):  # noqa: F811
    # No network or actual worker. Block the response until the budget
    # cancels it, including an already-started base adapter switch.
    request = dict(
        sandbox,
        trial_id="a" * 32,
        slice_id="b" * 32,
        strategy_id="a" * 32,
        steps=32,
        recipe=asdict(live.Recipe().v4_policy()),
    )
    write(live.META / "request.json", request)
    monkeypatch.setattr(shadow, "_panels", lambda *a: ([], [], [], "A"))
    monkeypatch.setattr(
        shadow, "propose", lambda *a: pytest.fail("proposed after interruption")
    )
    urls, cancelled = [], []

    async def reply(req):
        path = req.url.path
        urls.append(path)
        if phase == "activation" and path == "/health":
            return httpx.Response(200)
        write(
            live.META / "yield.json" if reason == "yield" else live.STATE / "stop", {}
        )
        if phase == "retry":
            return httpx.Response(503)
        try:
            await asyncio.sleep(8)
        finally:
            cancelled.append(path)
        pytest.fail("startup RPC was never cancelled")

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        inference.httpx,
        "AsyncClient",
        lambda **kw: async_client(transport=httpx.MockTransport(reply), **kw),
    )
    before = time.monotonic()
    decision = shadow.compare()
    assert time.monotonic() - before < 5
    assert decision["status"] == "paused" and decision["reason"] == "TimeoutError"
    assert decision["winner"] == request["recipe"]
    assert (
        decision["gpu_seconds"] >= 0
        and read(live.META / "slice-result.json") == decision
    )
    assert urls == (["/health", "/v1/models"] if phase == "activation" else ["/health"])
    assert cancelled == ([] if phase == "retry" else [urls[-1]])


def test_resume_revalidates_parent_even_after_the_live_tip_changes(sandbox):  # noqa: F811
    frozen = {}
    budget = SimpleNamespace(freeze=lambda k, f: frozen.setdefault(k, f()))
    parent = sandbox["key"]
    row = {"id": "row"}
    receipt = {
        "row": {
            "digest": digest(row),
            "pair": False,
            "teacher": digest("teacher"),
            "weights": digest("weights"),
        }
    }
    first = _checkpoint(parent, b"first")
    assert shadow._trial_weights(parent, [row], receipt, budget) == first
    _checkpoint(parent, b"replaced")
    with pytest.raises(shadow.IncompatibleTrial, match="parent weights"):
        shadow._trial_weights(parent, [row], receipt, budget)


@pytest.mark.parametrize("healthy", [True, False])
def test_cooperative_startup_success_or_health_timeout(tmp_path, monkeypatch, healthy):
    fleet = inference.Fleet(config(), tmp_path, tmp_path / "cache")
    fleet.urls = ["http://mock.invalid/v1"]
    calls = []

    async def reply(request):
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200 if healthy else 503)
        return httpx.Response(200, json={"data": [{"id": common.BASE}]})

    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        inference.httpx,
        "AsyncClient",
        lambda **kw: async_client(transport=httpx.MockTransport(reply), **kw),
    )
    if healthy:
        inference.wait_for_servers(fleet, timeout=5, check=lambda: None)
        assert calls == ["/health", "/v1/models"] and fleet.active == common.BASE
    else:
        with pytest.raises(RuntimeError, match="unhealthy replicas"):
            inference.wait_for_servers(fleet, timeout=0.1, check=lambda: None)
        assert calls == ["/health"] and fleet.active is None


@pytest.mark.parametrize("reason", ["yield", "stop"])
@pytest.mark.parametrize("phase", ["load", "verify_load", "inference"])
def test_comparison_can_return_replica_after_startup(
    sandbox,  # noqa: F811
    monkeypatch,
    phase,
    reason,
):
    from test_inference import intercept, models

    request = dict(
        sandbox,
        trial_id="a" * 32,
        slice_id="b" * 32,
        strategy_id="a" * 32,
        steps=32,
        recipe=asdict(live.Recipe().v4_policy()),
    )
    write(live.META / "request.json", request)
    monkeypatch.setattr(shadow, "_panels", lambda *a: (records("train"), [], [], "A"))
    monkeypatch.setattr(live, "latest_weak", lambda: dict.fromkeys(common.SKILLS, 0.5))
    folder = live.CKPT / request["key"]
    adapter = folder / "vllm" / "adapter_model.safetensors"
    adapter.parent.mkdir(parents=True)
    adapter.write_bytes(b"local mock")
    write(folder / "binding.json", {"served": common.sha(adapter)})
    loaded, cancelled = [], []

    async def respond(req):
        path = req.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/v1/models":
            if not loaded or phase != "verify_load":
                return models(*loaded)
        elif path == "/v1/load_lora_adapter":
            loaded.append(json.loads(req.content)["lora_name"])
            if phase != "load":
                return httpx.Response(200)
        else:
            assert path == "/v1/chat/completions" and phase == "inference"
        write(
            live.META / "yield.json" if reason == "yield" else live.STATE / "stop", {}
        )
        try:
            await asyncio.sleep(8)
        except asyncio.CancelledError:
            cancelled.append(path)
            raise
        pytest.fail("comparison did not release the replica")

    intercept(monkeypatch, respond)
    decision = shadow.compare()
    assert decision["status"] == "paused" and decision["reason"] == "TimeoutError"
    assert read(live.META / "slice-result.json") == decision
    assert decision["winner"] == request["recipe"]
    assert cancelled == [
        {
            "load": "/v1/load_lora_adapter",
            "verify_load": "/v1/models",
            "inference": "/v1/chat/completions",
        }[phase]
    ]
    assert not list(shadow.TRIALS.glob("**/replies/*.json"))


def test_comparison_resume_reuses_only_completed_replies(tmp_path, monkeypatch):
    from test_inference import answer, intercept, models, query

    fleet = inference.Fleet(config(), tmp_path, tmp_path / "cache")
    fleet.urls = ["http://mock.invalid/v1"]
    fleet.limit = 1
    stop = False
    seeds = []

    def check():
        if stop:
            raise TimeoutError("return allocation")

    async def respond(req):
        nonlocal stop
        if req.url.path == "/health":
            return httpx.Response(200)
        if req.url.path == "/v1/models":
            return models()
        seed = json.loads(req.content)["seed"]
        seeds.append(seed)
        if seeds == [1, 2]:
            stop = True
            await asyncio.sleep(8)
            pytest.fail("comparison did not cancel second request")
        return answer(seed)

    intercept(monkeypatch, respond)
    journal = SimpleNamespace(path=tmp_path)
    queries = [query(1), query(2)]
    inference.wait_for_servers(fleet, check=check)
    with pytest.raises(TimeoutError, match="return allocation"):
        shadow.ReplayFleet(fleet, journal).ask("M0", queries, check, fresh=True)
    assert (
        fleet.active is None and len(list((tmp_path / "replies").glob("*.json"))) == 1
    )
    stop = False
    inference.wait_for_servers(fleet, check=check)
    replies = shadow.ReplayFleet(fleet, journal).ask("M0", queries, check, fresh=True)
    assert [row["answer"] for row in replies] == ["1", "2"]
    assert seeds == [1, 2, 2]


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("valid_kd", [False, True])
def test_corrupt_receipts_are_isolated_during_proposal(
    sandbox,  # noqa: F811
    monkeypatch,
    frozen,
    valid_kd,
):
    policy = live.Recipe().v4_policy()
    state = {
        "step": 9,
        "latest": digest("tip"),
        "identity": "run",
        "epoch": "live",
        "code": sandbox["code"],
    }
    teacher = digest("teacher")
    valid = {"id": digest("valid"), "origin": "self", "source_id": "train-0"}
    receipt = trace_candidates.inventory(
        state,
        dict(sandbox, step=10),
        {valid["id"]: (valid, True, teacher if valid_kd else None)},
        lambda _: digest("weights"),
    )
    ready = []
    for i, bad in enumerate(
        [
            None,
            False,
            [],
            "missing",
            {},
            {"teacher": []},
            {"weights": float("nan")},
            {"teacher": "wrong"},
            {"pair": 1},
            {"digest": digest("stale")},
        ]
    ):
        row = dict(valid, id=digest(i))
        ready.append(row)
        if isinstance(bad, dict) and bad:
            bad = dict(
                {
                    "digest": digest(row),
                    "teacher": teacher,
                    "pair": True,
                    "weights": digest("weights"),
                },
                **bad,
            )
        receipt["rows"][row["id"]] = bad
    ready.append(valid)
    write(live.STATE / "current.json", state)
    # Simulate a damaged JSON file, including an otherwise unserializable NaN.
    (live.STATE / trace_candidates.RECEIPT).write_text(json.dumps(receipt))
    verified = trace_candidates.checked(live.STATE, state, read)
    assert set(verified) == {valid["id"], digest(9)}  # stale is checked against the row
    for row in ready[:-1]:
        assert trace_candidates.confirmed(
            row, receipt["rows"], asdict(policy), sandbox["key"]
        ) == (False, False)
    request = dict(sandbox, recipe=asdict(policy), strategy_experiment="synthetic")
    budget = shadow.Budget(request, live.settings()["meta"])
    parent_reads = []

    def verify(root, key, cfg, *, optimizer):
        parent_reads.append(key)
        return {"peft": digest("parent")}

    monkeypatch.setattr(live, "verify_checkpoint", verify)

    def freeze(field, producer):
        if frozen and field == "trace-supply":
            return receipt["rows"]
        return json.loads(dumps(producer()))

    monkeypatch.setattr(budget, "freeze", freeze)

    def ask(key, queries, check, *, fresh):
        [(task, _, extra)] = queries
        assert fresh and key == request["key"] and not extra
        opts = json.loads(task.prompt.split(". Alternatives: ")[-1])
        assert "trace_mass" in opts and ("pair_share" in opts) == valid_kd
        return [{"answer": dumps({"trace_mass": opts["trace_mass"][0]})}]

    arms = shadow.propose(
        SimpleNamespace(ask=ask),
        request,
        policy,
        records("train"),
        ready,
        dict.fromkeys(common.SKILLS, 0.5),
        budget,
        {},
    )
    assert arms["proposed"].trace_mass != policy.trace_mass
    assert parent_reads == ([request["key"]] if valid_kd else [])
