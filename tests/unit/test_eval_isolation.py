"""Protected store, gate seed discipline, box serving / chunk runner, silent training filter."""
import asyncio
import json
import logging
import os
import stat

import pytest

from rsi.eval import isolation as iso
from rsi.eval.adapter_check import AdapterSpec, admit, synthesize
from rsi.eval.benchmarks.dedup import GPQA_CANARY, PublicIndex
from rsi.eval.holdout_gen import generate
from rsi.orchestrator.config import load_config
from rsi.pipeline.testing import FakeModel, FakeReplica
from rsi.store.schemas import InferenceConfig

SPEC = AdapterSpec(rank=2, layers=1, modules=(("wq_du", 4, 6),))
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=100)


@pytest.fixture
def store(tmp_path):
    return iso.ProtectedStore(tmp_path / "evalbox", create=True)


def mode(p):
    return stat.S_IMODE(os.stat(p).st_mode)


def admitted(tmp_path, fill=1.0):
    return admit(synthesize(tmp_path / f"cand-{fill}", SPEC, fill=fill), tmp_path / "serve", SPEC, "base")


# ------------------------------------------------------------------- store

def test_layout_and_modes(store):
    assert mode(store.root) == 0o700 and mode(store.outbox) == 0o755 and mode(store.drop) == 0o1733
    p = store.path("gates", "run.trackA", "x.json")
    store.write_json(p, {"a": 1})
    assert mode(p) == 0o600 and mode(p.parent) == 0o700 and json.loads(p.read_text()) == {"a": 1}
    store.append_jsonl(store.path("log.jsonl"), {"n": 1})
    store.append_jsonl(store.path("log.jsonl"), {"n": 2})
    assert store.read_jsonl(store.root / "log.jsonl") == [{"n": 1}, {"n": 2}] and mode(store.root / "log.jsonl") == 0o600
    assert store.read_jsonl(store.root / "absent.jsonl") == []
    (store.root / "log.jsonl").write_text('{"n": 1}\n{"n": \n')
    with pytest.raises(iso.IsolationError, match="damaged"):
        store.read_jsonl(store.root / "log.jsonl")


def test_the_store_must_be_private_and_ours(tmp_path, store):
    os.chmod(store.root, 0o750)
    with pytest.raises(iso.IsolationError, match="must be 700"):
        iso.ProtectedStore(store.home)
    os.chmod(store.root, 0o700)
    iso.ProtectedStore(store.home)
    with pytest.raises(iso.IsolationError, match="eval_isolation.sh init"):
        iso.ProtectedStore(tmp_path / "nowhere")
    real = os.lstat

    def foreign(path, *a, **kw):
        st = real(path, *a, **kw)
        if str(path) == str(store.root):
            fields = list(st)
            fields[4] = st.st_uid + 1
            return os.stat_result(fields)
        return st

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(iso.os, "lstat", foreign)
        with pytest.raises(iso.IsolationError, match="used only by the eval uid"):
            iso.ProtectedStore(store.home)


def test_secret_is_created_once_and_private(store):
    key = store.secret()
    assert len(key) == 32 and store.secret() == key and iso.ProtectedStore(store.home).secret() == key
    assert mode(store.root / "secret.key") == 0o600
    assert [p.name for p in store.root.iterdir()] == ["secret.key"]  # no temporary file is left
    os.chmod(store.root / "secret.key", 0o644)
    with pytest.raises(iso.IsolationError, match="readable by others"):
        store.secret()


def test_posix_access_logic():
    # owner class wins even when it grants less than "other"
    assert not iso.may_access(0o077, 10, 20, uid=10, gids=[20], want=4)
    assert iso.may_access(0o700, 10, 20, uid=10, want=7)
    assert not iso.may_access(0o700, 10, 20, uid=11, gids=[20], want=1)  # the protected store, from the dev uid
    assert not iso.may_access(0o700, 10, 20, uid=11, gids=[20, 30], want=4)
    assert iso.may_access(0o750, 10, 20, uid=11, gids=[20], want=5)
    assert not iso.may_access(0o750, 10, 20, uid=11, gids=[30], want=4)
    assert iso.may_access(0o755, 10, 20, uid=11, want=5) and not iso.may_access(0o755, 10, 20, uid=11, want=2)
    # the drop directory: others may put files in and pass through, not list
    assert iso.may_access(0o1733, 10, 20, uid=11, want=3) and not iso.may_access(0o1733, 10, 20, uid=11, want=4)
    assert iso.may_access(0o000, 10, 20, uid=0, want=7)  # root is not stopped by modes


def test_readable_by_on_a_real_store(store):
    me, other, home = os.geteuid(), os.geteuid() + 1, store.home
    store.secret()
    assert iso.readable_by(store.root, me) and iso.readable_by(store.root / "secret.key", me)
    assert not iso.readable_by(store.root, other, below=home)
    assert not iso.readable_by(store.root / "secret.key", other, below=home)  # no search permission on private/
    assert not iso.readable_by(store.drop, other, below=home)
    path = store.export("run.trackA/gen_0000.json", {"ok": True})
    assert iso.readable_by(path, other, below=home) and mode(path) == 0o644 and mode(path.parent) == 0o755
    os.chmod(home, 0o700)
    assert not iso.readable_by(path, other, below=home)  # an ancestor without search permission is enough


def test_outbox_is_the_only_exit_and_rejects_odd_names(store):
    for bad in ("../private/x.json", "a/../../x", "/abs.json", ""):
        with pytest.raises(iso.IsolationError):
            store.export(bad, {})
    store.export("run.trackA/gen_0001.json", {"n": 1})
    assert iso.read_outbox(store.home, "run.trackA/gen_0001.json") == {"n": 1}
    with pytest.raises(FileNotFoundError):
        iso.read_outbox(store.home, "run.trackA/gen_0002.json")


def test_read_outbox_refuses_a_report_the_eval_uid_did_not_write(store, monkeypatch):
    path = store.export("run.trackA/gen_0000.json", {"decision": {"promote": True}})
    real = os.stat

    def forged(p, *a, **kw):
        st = real(p, *a, **kw)
        if str(p) == str(path):
            fields = list(st)
            fields[4] = st.st_uid + 1
            return os.stat_result(fields)
        return st

    monkeypatch.setattr(iso.os, "stat", forged)
    with pytest.raises(iso.IsolationError, match="not by the eval uid"):
        iso.read_outbox(store.home, "run.trackA/gen_0000.json")


def test_pins_are_trust_on_first_use(store):
    assert store.pin("config/run.trackA", {"gate": {"items": 4}, "track": "A"}) == {"gate": {"items": 4}, "track": "A"}
    assert store.pin("config/run.trackA", {"track": "A", "gate": {"items": 4}})["gate"] == {"items": 4}
    with pytest.raises(iso.PinMismatch, match="differs from the evaluator's pinned copy in: gate"):
        store.pin("config/run.trackA", {"gate": {"items": 9}, "track": "A"})
    assert store.pin("config/run.trackA", {"gate": {"items": 4}, "track": "A"})["gate"] == {"items": 4}  # still pinned
    assert store.pin("config/run.trackA", {"gate": {"items": 9}, "track": "A"}, accept_change=True)["gate"] == {
        "items": 9}
    hist = store.read_jsonl(store.root / "pins" / "config" / "run.trackA.history.jsonl")
    assert hist[0]["changed"] == ["gate"] and hist[0]["replaced"]["gate"] == {"items": 4}


def test_result_config_roundtrip_and_evaluator_code(tmp_path):
    cfg, _ = load_config("configs/base.yaml", str(tmp_path))
    pinned = iso.result_config(cfg)
    assert set(pinned) == {"track", "base_model", "inference", "gate", "promotion", "eval"}
    assert "isolation" not in pinned["eval"] and pinned["eval"]["adapter"]["rank"] == 16
    back = iso.config_from_pin(pinned)
    assert back.gate == cfg.gate and back.inference == cfg.inference and back.eval.public_veto == cfg.eval.public_veto
    code = iso.evaluator_code()
    assert set(code) == {"generator_version", *iso.EVALUATOR_MODULES} and len(code["rsi.eval.holdout_gen"]) == 64


# -------------------------------------------------------------- gate seed

def test_gate_seed_is_a_keyed_function_of_the_adapter_hash():
    k1, k2, sha = b"\x01" * 32, b"\x02" * 32, "ab" * 32
    a = iso.derive_gate_seed(k1, adapter_sha256=sha, lineage="run.trackA", gen=3)
    assert a == iso.derive_gate_seed(k1, adapter_sha256=sha, lineage="run.trackA", gen=3)
    assert 2 ** 100 < a.seed < 2 ** 128 and "seed" not in repr(a) and str(a.seed) not in repr(a)
    others = [iso.derive_gate_seed(k2, adapter_sha256=sha, lineage="run.trackA", gen=3),
              iso.derive_gate_seed(k1, adapter_sha256="cd" * 32, lineage="run.trackA", gen=3),
              iso.derive_gate_seed(k1, adapter_sha256=sha, lineage="other.trackA", gen=3),
              iso.derive_gate_seed(k1, adapter_sha256=sha, lineage="run.trackA", gen=4)]
    assert len({a.seed, *[o.seed for o in others]}) == 5 and len({a.commitment, *[o.commitment for o in others]}) == 5
    assert iso.commitment_of(a.seed, bytes.fromhex(a.salt)) == a.commitment  # opens with seed and salt
    assert iso.commitment_of(a.seed, b"") != a.commitment and iso.commitment_of(a.seed + 1, bytes.fromhex(a.salt)) \
        != a.commitment
    for bad in ("served-hash", "AB" * 32, "ab" * 31):
        with pytest.raises(ValueError):
            iso.derive_gate_seed(k1, adapter_sha256=bad, lineage="run.trackA", gen=0)


def test_claim_gate_needs_an_admitted_adapter_and_allows_one_gate_per_generation(store, tmp_path):
    a, b = admitted(tmp_path, 1.0), admitted(tmp_path, 2.0)
    with pytest.raises(TypeError, match="admitted adapter"):
        iso.claim_gate(store, lineage="run.trackA", gen=0, adapter=a.sha256)
    g = iso.claim_gate(store, lineage="run.trackA", gen=0, adapter=a)
    assert iso.claim_gate(store, lineage="run.trackA", gen=0, adapter=a) == g  # a resumed EVAL: same gate
    with pytest.raises(iso.IsolationError, match="passes the gate once"):
        iso.claim_gate(store, lineage="run.trackA", gen=0, adapter=b)
    assert iso.claim_gate(store, lineage="run.trackA", gen=1, adapter=b).seed != g.seed
    assert iso.claim_gate(store, lineage="other.trackA", gen=0, adapter=b)
    forced = iso.claim_gate(store, lineage="run.trackA", gen=0, adapter=b, allow_new_candidate=True)
    rows = store.read_jsonl(store.root / "gates" / "run.trackA" / "ledger.jsonl")
    assert [(r["gen"], r["override"]) for r in rows] == [(0, False), (1, False), (0, True)]
    assert all("seed" not in r and "salt" not in r for r in rows)
    audit = iso.audit_gate(store, "run.trackA", 0)
    assert [r["commitment_verified"] for r in audit] == [True, True] and "seed" not in audit[0]
    opened = iso.audit_gate(store, "run.trackA", 0, reveal=True)[1]
    assert opened["seed"] == forced.seed and iso.commitment_of(opened["seed"], bytes.fromhex(opened["salt"])) \
        == opened["commitment"]


# ------------------------------------------------------ serving / chunk runner

def test_box_serving_loads_its_copies_and_touches_only_its_own_names(tmp_path):
    a, b, c = admitted(tmp_path, 1.0), admitted(tmp_path, 2.0), admitted(tmp_path, 3.0)
    rep = FakeReplica("base")
    rep.served |= {"rsi-0123456789abcdef", iso.box_adapter_name("f" * 64)}
    sv = iso.BoxServing(("http://x/v1",), tmp_path / "serve", "/ckpt/evalbox", list_models=rep.list_models,
                        load_adapter=rep.load, unload_adapter=rep.unload)
    sv.ensure([a, b], "base")
    assert ("unload", iso.box_adapter_name("f" * 64)) in rep.calls and "rsi-0123456789abcdef" in rep.served
    assert ("load", iso.box_adapter_name(a.sha256), f"/ckpt/evalbox/{a.sha256[:16]}") in rep.calls
    n = len(rep.calls)
    sv.ensure([a, b], "base")
    assert len(rep.calls) == n  # nothing to do
    with pytest.raises(ValueError, match="adapters wanted at once"):
        sv.ensure([a, b, c])
    sv.release()
    assert rep.served == {"base", "rsi-0123456789abcdef"}
    with pytest.raises(iso.IsolationError, match="does not serve"):
        sv.ensure([], "another-base")


def run(coro):
    return asyncio.run(coro)


def gate_model(tasks, wrong=lambda call: False, fail=lambda call: False):
    answers = {t.task_id: t.verifier_spec["answer"] for t in tasks}

    def answer(call):
        if fail(call):
            return ConnectionError("server gone")
        return f"so\n{answers[call['task_id']] + (1 if wrong(call) else 0)}"

    return FakeModel(answer, model="m")


def test_run_chunks_stores_results_and_attempts_privately_and_resumes(store):
    tasks = generate("gate", 5, 1, ["number_theory"])[:5]
    out_dir = store.dir("gates", "run.trackA", "gen_0000-x")
    model = gate_model(tasks, wrong=lambda call: call["task_id"] == tasks[0].task_id)
    budget = iso.BoxBudget()
    solvers = {"cand": iso.RecordingSolver(model, budget)}
    res = run(iso.run_chunks(store, out_dir, solvers, {"cand": "c1"}, tasks, CFG, [1, 2], chunk_tasks=2))
    assert len(res["cand"]) == 10 and sum(r.correct for r in res["cand"]) == 8
    files = sorted(p.name for p in (out_dir / "results").iterdir())
    assert files == ["cand-00000.jsonl", "cand-00001.jsonl", "cand-00002.jsonl"]
    att = [json.loads(x) for x in (out_dir / "attempts" / "cand-00000.jsonl").read_text().splitlines()]
    assert len(att) == 4 and att[0]["text"].startswith("so\n") and att[0]["reasoning"] and att[0]["finish_reason"]
    assert all(mode(p) == 0o600 for d in ("results", "attempts") for p in (out_dir / d).iterdir())
    assert budget.usage() == {"tokens": 400, "gpu_s": 2.5, "requests": 10}
    assert iso.chunks_done(out_dir, ["cand"], 5, 2) and not iso.chunks_done(out_dir, ["cand", "parent"], 5, 2)
    n = len(model.calls)
    again = run(iso.run_chunks(store, out_dir, solvers, {"cand": "c1"}, tasks, CFG, [1, 2], chunk_tasks=2))
    assert again == res and len(model.calls) == n
    r = iso.rates(res["cand"])
    assert r["accuracy"] == 0.8 and r["request_failure_rate"] == 0.0 and r["truncation_rate"] == 0.0
    assert r["median_wall_s_solved"] == 0.5 and r["accuracy_by_domain"] == {"number_theory": 0.8}


def test_run_chunks_keeps_no_chunk_with_too_many_failures_and_enforces_the_budget(store):
    tasks = generate("gate", 5, 1, ["number_theory"])[:4]
    out_dir = store.dir("g")
    model = gate_model(tasks, fail=lambda call: call["index"] >= 2)
    with pytest.raises(iso.GateIncomplete, match="rerun to continue"):
        run(iso.run_chunks(store, out_dir, {"cand": iso.RecordingSolver(model)}, {"cand": "c"}, tasks, CFG, [1],
                           chunk_tasks=2))
    assert [p.name for p in (out_dir / "results").iterdir()] == ["cand-00000.jsonl"]
    out2 = store.dir("g2")
    solver = iso.RecordingSolver(gate_model(tasks), iso.BoxBudget(requests=3))
    with pytest.raises(iso.BoxBudgetExceeded, match="requests limit 3"):
        run(iso.run_chunks(store, out2, {"cand": solver}, {"cand": "c"}, tasks, CFG, [1], chunk_tasks=4))
    assert not list((out2 / "results").iterdir())
    with pytest.raises(iso.BoxBudgetExceeded, match="tokens limit"):
        iso.BoxBudget(tokens=50).check(100)


# ------------------------------------------------------------ training filter

DOCS = [("aime/1", "Find the number of ordered pairs of positive integers m and n such that m squared times n "
                   "equals twenty to the power of twenty and explain the reasoning in detail please"),
        ("lcb/7", "You are given a string s consisting of lowercase letters and an integer k. Return the lexicographically "
                  "smallest string obtainable after removing exactly k characters from s while keeping order")]


def tasks_for_filter():
    gen = generate("diag", 1, 1, ["number_theory"])[:3]
    near = gen[0].model_copy(update={"task_id": "near", "prompt": "Solve this. " + DOCS[0][1]})
    canary = gen[1].model_copy(update={"task_id": "canary", "prompt": gen[1].prompt + f"\n{GPQA_CANARY}"})
    return gen, near, canary


def test_filter_drops_near_duplicates_and_canaries_without_a_trace(store, capsys, caplog):
    gen, near, canary = tasks_for_filter()
    index = PublicIndex.build(DOCS)
    with caplog.at_level(logging.DEBUG):
        kept = iso.filter_training_tasks([gen[0], near, gen[1], canary, gen[2]], index=index, home=store.home)
    assert kept == [gen[0], gen[1], gen[2]]  # order kept, nothing but the kept tasks comes back
    out = capsys.readouterr()
    assert out.out == "" and out.err == "" and not caplog.records
    rows = store.read_jsonl(store.root / "filter" / "counts.jsonl")
    assert [(r["n_in"], r["n_dropped"]) for r in rows] == [(5, 2)] and set(rows[0]) == {"at", "n_in", "n_dropped", "uid"}
    # dicts, strings and a custom text getter are filtered alike
    assert iso.filter_training_tasks([{"prompt": DOCS[1][1]}, "what is 2 + 2?"], index=index, home=store.home) == [
        "what is 2 + 2?"]
    assert iso.filter_training_tasks([gen[0]], index=index, home=store.home,
                                     text_of=lambda t: t.prompt + " " + DOCS[1][1]) == []


def test_filter_count_goes_through_the_drop_directory_from_another_uid(store, tmp_path, monkeypatch):
    gen, near, _ = tasks_for_filter()
    index = PublicIndex.build(DOCS)
    # From outside the box the store is someone else's: simulate by answering "not mine" for private/.
    monkeypatch.setattr(iso.os, "geteuid", lambda: os.getuid() + 1)
    assert iso.filter_training_tasks([gen[0], near], index=index, home=store.home) == [gen[0]]
    monkeypatch.undo()
    dropped = list(store.drop.iterdir())
    assert len(dropped) == 1 and not (store.root / "filter").exists()
    assert set(json.loads(dropped[0].read_text())) == {"at", "n_in", "n_dropped"}  # a count, no task
    (store.drop / "junk").write_text("not a count record")
    assert store.ingest_drop() == 1 and not list(store.drop.iterdir())
    assert [(r["n_in"], r["n_dropped"]) for r in store.read_jsonl(store.root / "filter" / "counts.jsonl")] == [(2, 1)]


def test_filter_never_fails_or_speaks_when_there_is_no_store(tmp_path, monkeypatch, capsys):
    gen, near, _ = tasks_for_filter()
    monkeypatch.delenv("RSI_EVAL_HOME", raising=False)
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path))
    assert iso.filter_training_tasks([near, gen[0]], index=PublicIndex.build(DOCS)) == [gen[0]]
    assert iso.filter_training_tasks([near], index=PublicIndex.build(DOCS), home=tmp_path / "missing") == []
    assert capsys.readouterr() == ("", "")


def test_eval_home_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv("RSI_EVAL_HOME", raising=False)
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path))
    assert iso.eval_home() is None
    (tmp_path / "evalbox").mkdir()
    assert iso.eval_home() == tmp_path / "evalbox"
    monkeypatch.setenv("RSI_EVAL_HOME", "/somewhere/else")
    assert str(iso.eval_home()) == "/somewhere/else" and str(iso.eval_home("/explicit")) == "/explicit"


def test_import_bench_and_probe(store, tmp_path):
    src = tmp_path / "bench"
    (src / "aime_2025" / ".cache").mkdir(parents=True)
    (src / "aime_2025" / "a.jsonl").write_text("{}\n")
    (src / "aime_2025" / ".cache" / "blob").write_text("x")
    (src / "near_public.idx").write_text("idx")
    (src / "near_filter.key").write_text("k")  # owner-only on a real host: the box could not even read it
    (src / "user_index").mkdir()
    (src / "user_index" / "x.idx").write_text("idx")
    assert iso.bench_root_for_box(store) is None
    assert iso.import_bench(store, src) == 1  # the training side's keyed filter stays out of the box
    assert not any((store.root / "bench" / n).exists() for n in ("near_public.idx", "near_filter.key", "user_index"))
    assert iso.bench_root_for_box(store) == str(store.root / "bench")
    assert (store.root / "bench" / "aime_2025" / "a.jsonl").is_file() and not (store.root / "bench" / "aime_2025"
                                                                               / ".cache").exists()
    p = iso.probe(store.home)  # this process owns the store, so it is NOT locked out
    assert p["list"] == "ALLOWED" and p["mode"] == "700" and p["owner"] == os.geteuid()
    assert iso.main(["--home", str(store.home), "probe"]) == 1
    assert iso.main(["--home", str(tmp_path / "none"), "probe"]) == 2
    assert iso.main(["--home", str(store.home), "status"]) == 0
