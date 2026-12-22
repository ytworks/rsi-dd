"""Sealed evaluation: report-only, counted, at most four uses per lineage (rsi/eval/sealed.py)."""
import asyncio
import inspect
import json
import pickle
from pathlib import Path

import pytest

from rsi.eval import isolation as iso
from rsi.eval import sealed
from rsi.eval.adapter_check import AdapterSpec, admit, synthesize
from rsi.pipeline.testing import FakeModel, FakeReplica
from rsi.store.schemas import InferenceConfig

CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=100)
SPEC = AdapterSpec(rank=2, layers=1, modules=(("wq_du", 4, 6),))
LINEAGE = "run.trackA"


@pytest.fixture
def store(tmp_path):
    return iso.ProtectedStore(tmp_path / "evalbox", create=True)


class Box:
    """Fake servers and a model that knows the sealed answers of `store` (the test's oracle)."""

    def __init__(self, store, tmp_path, wrong=lambda call: False):
        self.store, self.wrong = store, wrong
        self.replica = FakeReplica("base")
        self.serving = iso.BoxServing(("http://x/v1",), tmp_path / "serve", "/ckpt/evalbox",
                                      list_models=self.replica.list_models, load_adapter=self.replica.load,
                                      unload_adapter=self.replica.unload)
        self.models = {}
        self.answers = {}

    def client(self, name):
        if name not in self.models:
            self.models[name] = FakeModel(self.answer, model=name)
        return self.models[name]

    def answer(self, call):
        tid = call["task_id"]
        if tid.startswith("aime"):
            return f"\\boxed{{{100 + int(tid.split('-')[-1])}}}"
        if not self.answers:
            for t in sealed.sealed_tasks(sealed.sealed_seed(self.store, LINEAGE), 4):
                self.answers[t.task_id] = t.verifier_spec["answer"]
        return f"so\n{self.answers[tid] + (1 if self.wrong(call) else 0)}"

    @property
    def calls(self):
        return [c for m in self.models.values() for c in m.calls]

    def run(self, milestone, adapter=None, **kw):
        kw.setdefault("public", False)
        kw.setdefault("ckpt", "base" if adapter is None else "g1")
        kw.setdefault("inference", CFG)
        kw.setdefault("seeds", [0, 1])
        return sealed.run_sealed(self.store, lineage=LINEAGE, milestone=milestone, base_model="base", adapter=adapter,
                                 items_per_domain=4, serving=self.serving, client_factory=self.client, **kw)


# ------------------------------------------------------------------- counter

def test_four_uses_then_refused_also_after_a_restart(store):
    for i, m in enumerate(("G0", "G3", "G6", "final")):
        row = sealed.claim_use(store, LINEAGE, milestone=m, model_id=f"model-{i}")
        assert row["n"] == i + 1 and row["milestone"] == m
    with pytest.raises(sealed.SealedExhausted, match="no way to raise it"):
        sealed.claim_use(store, LINEAGE, milestone="extra", model_id="model-9")
    fresh = iso.ProtectedStore(store.home)  # a new process sees the same ledger
    with pytest.raises(sealed.SealedExhausted):
        sealed.claim_use(fresh, LINEAGE, milestone="extra", model_id="model-9")
    assert sealed.uses(fresh, LINEAGE)[1] == 4 == sealed.MAX_SEALED_USES
    # a use that was entered can still be continued; another lineage has its own four
    assert sealed.claim_use(fresh, LINEAGE, milestone="G3", model_id="model-1")["n"] == 2
    assert sealed.claim_use(fresh, "other.trackA", milestone="G0", model_id="m")["n"] == 1


def test_the_same_milestone_and_model_is_one_use(store):
    a = sealed.claim_use(store, LINEAGE, milestone="G0", model_id="base:m")
    assert sealed.claim_use(store, LINEAGE, milestone="G0", model_id="base:m") == a
    assert sealed.uses(store, LINEAGE)[1] == 1
    assert sealed.claim_use(store, LINEAGE, milestone="G0", model_id="another")["n"] == 2  # a different model
    assert sealed.claim_use(store, LINEAGE, milestone="G0b", model_id="base:m")["n"] == 3
    with pytest.raises(iso.IsolationError, match="invalid milestone"):
        sealed.claim_use(store, LINEAGE, milestone="../x", model_id="m")


def test_the_count_survives_a_lost_ledger_and_a_damaged_one_is_refused(store):
    for i in range(4):
        sealed.claim_use(store, LINEAGE, milestone=f"M{i}", model_id="m")
    ledger = store.root / "sealed" / LINEAGE / "usage.jsonl"
    ledger.unlink()
    assert sealed.uses(store, LINEAGE) == ([], 4)
    with pytest.raises(sealed.SealedExhausted):
        sealed.claim_use(store, LINEAGE, milestone="M0", model_id="m")  # even a former use cannot be re-entered
    ledger.write_text('{"n": 1, "key": \n')
    with pytest.raises(iso.IsolationError, match="damaged"):
        sealed.claim_use(store, LINEAGE, milestone="new", model_id="m")
    ledger.unlink()
    (ledger.parent / "usage.count").write_text("many")
    with pytest.raises(iso.IsolationError, match="counter is damaged"):
        sealed.uses(store, LINEAGE)


# ----------------------------------------------------------------------- run

def test_a_sealed_run_reports_aggregates_and_keeps_everything_else_in_the_store(store, tmp_path):
    box = Box(store, tmp_path, wrong=lambda call: call["seed"] == 1 and int(call["task_id"][-1], 16) % 2 == 0)
    rep = box.run("G0")
    tasks = sealed.sealed_tasks(sealed.sealed_seed(store, LINEAGE), 4)
    assert rep["report_only"] is True and rep["kind"] == "sealed" and rep["use"] == 1 and rep["uses_left"] == 3
    assert rep["n_tasks"] == len(tasks) and rep["procedural"]["n"] == 2 * len(tasks)
    assert 0.5 < rep["procedural"]["accuracy"] < 1.0 and rep["public"] is None
    assert rep["model"] == {"ckpt": "base", "served_as": "base", "adapter_sha256": None}
    assert all(t.task_id.startswith("sealed-") for t in tasks)
    # the outbox copy is the report; no item id, prompt or answer is in it
    out = (store.outbox / LINEAGE / "sealed-use1.json").read_text()
    assert json.loads(out) == json.loads(json.dumps(rep))
    assert not any(t.task_id in out or t.prompt[:60] in out for t in tasks)
    assert str(sealed.sealed_seed(store, LINEAGE)) not in out
    use_dir = next((store.root / "sealed" / LINEAGE).glob("use1-*"))
    assert sorted(p.name for p in use_dir.iterdir()) == ["attempts", "definition.json", "items.jsonl", "report.json",
                                                         "results", "usage.json"]
    assert tasks[0].task_id in (use_dir / "items.jsonl").read_text()
    # rerunning the same milestone for the same model sends nothing and uses nothing
    n = len(box.calls)
    assert box.run("G0")["use"] == 1 and len(box.calls) == n and sealed.uses(store, LINEAGE)[1] == 1


def test_the_fifth_run_is_refused_before_anything_is_sent(store, tmp_path):
    box = Box(store, tmp_path)
    for m in ("G0", "G3", "G6", "final"):
        box.run(m, limit=3)
    n = len(box.calls)
    with pytest.raises(sealed.SealedExhausted):
        Box(iso.ProtectedStore(store.home), tmp_path).run("once-more", limit=3)
    assert len(box.calls) == n and box.run("G6", limit=3)["uses_left"] == 0


def test_a_use_is_one_evaluation_and_a_changed_rerun_is_refused_without_using_another(store, tmp_path):
    """Review 4810501664: G0 with 2 items x 2 seeds, then without the limit, reported 40 items from the 4 results."""
    box = Box(store, tmp_path)
    first = box.run("G0", limit=2)
    assert first["n_tasks"] == 2 and first["procedural"]["n"] == 4 and first["uses_left"] == 3
    n, outbox = len(box.calls), (store.outbox / LINEAGE / "sealed-use1.json").read_text()
    changes = {"limit, n_items, items": dict(limit=None), "seeds": dict(limit=2, seeds=[0, 2]),
               "inference": dict(limit=2, inference=CFG.model_copy(update={"max_tokens": 50})),
               "ckpt": dict(limit=2, ckpt="g0-relabelled"),
               "public": dict(limit=2, public=True, bench_root=str(tmp_path / "no-bench"), sandbox_ok=False)}
    for what, kw in changes.items():
        with pytest.raises(sealed.SealedChanged, match=f"differs in: {what}.*consumes no use"):
            box.run("G0", **kw)
    # nothing was sent, nothing reported, and the refusals used nothing: it is still the first use
    assert len(box.calls) == n and (store.outbox / LINEAGE / "sealed-use1.json").read_text() == outbox
    assert sealed.uses(store, LINEAGE)[1] == 1
    assert box.run("G0", limit=2) == first and len(box.calls) == n  # the use continues as it was started
    full = box.run("G0-full")  # another evaluation is another use
    assert full["use"] == 2 and full["procedural"]["n"] == 2 * full["n_tasks"] > 4 and full["uses_left"] == 2


def test_a_use_from_before_definitions_is_checked_against_what_it_holds(store, tmp_path):
    box = Box(store, tmp_path)
    box.run("G0", limit=2)
    use_dir = next((store.root / "sealed" / LINEAGE).glob("use1-*"))
    (use_dir / "definition.json").unlink()  # as written by the code before this check
    with pytest.raises(sealed.SealedChanged, match=r"differs in: items \(2 held, \d+ asked for\), limit"):
        box.run("G0")
    with pytest.raises(sealed.SealedChanged, match="differs in: seeds"):
        box.run("G0", limit=2, seeds=[0, 2])
    (use_dir / "report.json").unlink()  # an interrupted run: its stored outputs still tell
    with pytest.raises(sealed.SealedChanged, match=r"differs in: inference \(attempts/model-00000.jsonl\)"):
        box.run("G0", limit=2, inference=CFG.model_copy(update={"max_tokens": 50}))
    n = len(box.calls)
    assert box.run("G0", limit=2)["procedural"]["n"] == 4 and len(box.calls) == n
    assert (use_dir / "definition.json").is_file()
    # finished chunks are reused only when they hold exactly the chunk's tasks and seeds for this label
    tasks = sealed._thin(sealed.sealed_tasks(sealed.sealed_seed(store, LINEAGE), 4), 3)
    with pytest.raises(iso.IsolationError, match="does not hold the results of this chunk"):
        asyncio.run(iso.run_chunks(store, use_dir, {"model": iso.RecordingSolver(box.client("base"))},
                                   {"model": "base"}, tasks, CFG, [0, 1]))
    assert len(box.calls) == n


def test_a_use_is_consumed_even_if_the_run_fails(store, tmp_path):
    box = Box(store, tmp_path)
    box.answer = lambda call: ConnectionError("server gone")
    with pytest.raises(iso.GateIncomplete):
        box.run("G0")
    assert sealed.uses(store, LINEAGE)[1] == 1
    assert not list(store.outbox.rglob("*.json"))  # no report for a run that did not finish


def test_the_sealed_set_is_fixed_per_lineage_and_secret(store, tmp_path):
    seed = sealed.sealed_seed(store, LINEAGE)
    assert seed == sealed.sealed_seed(iso.ProtectedStore(store.home), LINEAGE) and seed > 2 ** 100
    assert seed != sealed.sealed_seed(store, "other.trackA")
    assert seed != sealed.sealed_seed(iso.ProtectedStore(tmp_path / "another-box", create=True), LINEAGE)
    a = [t.task_id for t in sealed.sealed_tasks(seed, 4)]
    assert a == [t.task_id for t in sealed.sealed_tasks(seed, 4)] and a != [t.task_id for t in
                                                                           sealed.sealed_tasks(seed + 1, 4)]


def test_milestones_share_one_ability_scale_fitted_on_the_base_model(store, tmp_path):
    box = Box(store, tmp_path, wrong=lambda call: int(call["task_id"][-1], 16) % 3 == 0)
    g0 = box.run("G0")
    assert g0["ability"]["origin"].startswith("the base model") and abs(g0["ability"]["theta"]) < 1e-6
    adapter = admit(synthesize(tmp_path / "cand", SPEC, fill=1.0), tmp_path / "serve", SPEC, "base")
    box.wrong = lambda call: False  # the adapter solves everything
    g3 = box.run("G3", adapter=adapter)
    assert g3["model"]["served_as"] == iso.box_adapter_name(adapter.sha256) and g3["use"] == 2
    assert g3["ability"]["theta"] > 1.0 and g3["procedural"]["accuracy"] == 1.0
    assert ("load", iso.box_adapter_name(adapter.sha256), f"/ckpt/evalbox/{adapter.sha256[:16]}") in box.replica.calls
    assert box.replica.served == {"base"}  # the box unloads its adapters when it is done


def test_public_sealed_halves_are_part_of_the_report(store, tmp_path):
    bench = tmp_path / "bench"
    (bench / "aime_2025").mkdir(parents=True)
    (bench / "aime_2025" / "aime2025-I.jsonl").write_text(
        "".join(json.dumps({"question": f"Toy question {k}: what is {k} + 100?", "answer": str(100 + k)}) + "\n"
                for k in range(1, 41)))
    box = Box(store, tmp_path)
    rep = box.run("G0", public=True, bench_root=str(bench), sandbox_ok=True, limit=2, max_public_requests=1000)
    pub = rep["public"]
    assert pub["half"] == "sealed" and 0 < pub["items"]["aime_2025"] < 40 and pub["skipped"]["gpqa_diamond"]
    assert pub["benchmarks"]["aime_2025"]["accuracy"] == 1.0 and rep["limited_to"] == 2 and rep["ability"] is None
    asked = {c["task_id"] for c in box.calls if c["task_id"].startswith("aime")}
    from rsi.eval.benchmarks import aime
    assert asked == {it.item_id for it in aime.load_2025(str(bench)) if it.half == "sealed"}


def test_command_line_enters_the_use_before_it_contacts_a_server(tmp_path, capsys, monkeypatch):
    from rsi.pipeline.runconfig import derive

    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    conf = derive(Path("configs/base.yaml"), tmp_path / "conf", ["gate.items_per_domain=4", "eval.adapter.rank=2"])
    monkeypatch.setenv("RSI_EVAL_SERVE_DIR", str(tmp_path / "serve"))
    args = ["--home", str(store.home), "--lineage", LINEAGE, "--config", str(conf), "--urls", "http://127.0.0.1:9/v1",
            "--no-public", "--limit", "2"]
    assert sealed.main([*args, "--milestone", "G0", "--base"]) == 1
    assert "GET http://127.0.0.1:9/v1/models failed" in capsys.readouterr().err
    assert sealed.uses(store, LINEAGE)[1] == 1  # the use is gone although nothing was evaluated
    assert json.loads((store.root / "pins" / "config" / f"{LINEAGE}.json").read_text())["gate"]["items_per_domain"] == 4
    # a file that is not an adapter is refused before a use is entered
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "adapter_model.safetensors").write_bytes(pickle.dumps({"weights": [1.0]}))
    assert sealed.main([*args, "--milestone", "G3", "--adapter", str(cand)]) == 1
    assert "pickle" in capsys.readouterr().err and sealed.uses(store, LINEAGE)[1] == 1
    # the evaluator keeps its pinned configuration
    other = derive(Path("configs/base.yaml"), tmp_path / "conf2", ["gate.items_per_domain=8", "eval.adapter.rank=2"])
    assert sealed.main([*args[:4], "--config", str(other), *args[6:], "--milestone", "G3", "--base"]) == 1
    assert "pinned copy in: gate" in capsys.readouterr().err and sealed.uses(store, LINEAGE)[1] == 1


def test_sealed_is_report_only_by_construction():
    src = inspect.getsource(sealed)
    assert "decide" not in src.replace("decides", "") and "promote import" not in src and "PromoteInput" not in src
    assert sealed.MAX_SEALED_USES == 4
    assert "max_uses" not in inspect.signature(sealed.claim_use).parameters  # the limit is not an argument


def test_domain_only_config_loads_the_same_protected_sealed_package_at_every_milestone(
        tmp_path, store, holdout_profile, monkeypatch, capsys):
    from rsi.domain import bench, data
    from rsi.pipeline.runconfig import derive
    from rsi.serve import client

    class Sink:
        location = "box"

        def put(self, pid, dv, files):
            iso.import_domain_package(store, dict(files))

    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path / "data"))
    manifest = data.import_domain(holdout_profile, tmp_path / "data", eval_sink=Sink())
    conf = derive(Path("configs/base.yaml"), tmp_path / "conf", [
        f"domain={holdout_profile.path}", "base_model=base", "gate.items_per_domain=4", "gate.seeds_per_item=2"])
    box = Box(store, tmp_path)
    original = box.answer
    box.answer = lambda call: "回答: 保留" if call["task_id"].startswith("domain-") else original(call)
    monkeypatch.setattr(sealed, "BoxServing", lambda *a, **kw: box.serving)
    monkeypatch.setattr(client, "Client", lambda *args, model, **kw: box.client(model))
    for milestone in ("G0", "G3", "G6"):
        assert sealed.main(["--home", str(store.home), "--lineage", LINEAGE, "--config", str(conf),
                            "--milestone", milestone, "--base", "--no-public", "--limit", "2"]) == 0
        domain = json.loads(capsys.readouterr().out)["domain"]
        assert domain["n_items"] == 3 and domain["data_version"] == manifest.data_version
        assert domain["results"]["n"] == 6 and not domain["results"]["failed"]
        if milestone == "G0":
            # After a re-import, the G0 data pin is still used, even though CURRENT has changed.
            path = holdout_profile.dir / "data" / "faq_eval.jsonl"
            path.write_text(path.read_text().replace('"id": "q', '"id": "new-q'))
            assert data.import_domain(holdout_profile, tmp_path / "data", eval_sink=Sink()).data_version != manifest.data_version
    registered = bench.registered(domain["benchmark"])
    assert {c["task_id"] for c in box.calls if c["task_id"].startswith("domain-")} == {
        it.item_id for it in registered.items if it.role == "sealed"}


def test_sealed_runs_prefer_evaluation_servers_over_the_stages_replicas():
    from rsi.eval.sealed import sealed_urls

    stage_env = {"RSI_REPLICA_URLS": "http://s:1/v1,http://s:2/v1"}
    # the config's evaluation replicas win over the stages' replicas exported by the GPU layout
    assert sealed_urls(None, stage_env, ["http://e:1/v1"], ["http://c:1/v1"]) == ("http://e:1/v1",)
    assert sealed_urls(None, {**stage_env, "RSI_EVAL_REPLICA_URLS": "http://x:1/v1"}, ["http://e:1/v1"], []) \
        == ("http://x:1/v1",)
    assert sealed_urls("http://y:1/v1", stage_env, ["http://e:1/v1"], []) == ("http://y:1/v1",)
    # without evaluation servers the stages' replicas are the fallback
    assert sealed_urls(None, stage_env, None, ["http://c:1/v1"]) == ("http://s:1/v1", "http://s:2/v1")
    assert sealed_urls(None, {}, [], ["http://c:1/v1"]) == ("http://c:1/v1",)
