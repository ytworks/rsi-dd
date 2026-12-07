"""Attacks on the evaluation (docs/PLAN.md §4.9 "評価への漏洩対策").

The trained model, the meta controller and every process of the dev / training containers
must not see gate or sealed items and must not steer the evaluation. Each test is something
such a party could try: read the protected store, smuggle something in with the adapter,
predict the gate, use the sealed set once more, forge a report, or learn from the training
filter which of its problems are benchmark items.

`test_the_real_store_*` run against the eval home of this machine when there is one
(scripts/eval_isolation.sh init), i.e. from the dev container under the dev uid; elsewhere
they are skipped and the same rules are checked on a store made in a temp directory through
the permission logic (`may_access` / `readable_by`), since one test process has one uid.
"""
import hashlib
import hmac
import json
import logging
import os
import pickle
import stat
import subprocess
import sys

import pytest

from rsi.eval import isolation as iso
from rsi.eval import sealed
from rsi.eval.adapter_check import CONFIG_FILE, FILE, AdapterRejected, check_file, evaluator_config
from rsi.eval.benchmarks.dedup import GPQA_CANARY, PublicIndex
from rsi.eval.holdout_gen import GENERATOR_VERSION, generate
from rsi.orchestrator.stages import State
from rsi.pipeline import evaluate as ev
from rsi.pipeline.testing import BoxHarness
from rsi.store.schemas import derive_seed

PWN_FILE = "/tmp/rsi_pwned_eval"


def weak_base(call):
    return not call["model"].startswith(iso.BOX_ADAPTER_PREFIX) and int(call["task_id"][-1], 16) % 2 == 0


def request(h, gen=0, fill=1.0):
    path = h.served_adapter(fill)
    return {"v": 1, "lineage": "run.trackA", "gen": gen,
            "candidate": {"ckpt": f"cand-{fill}", "adapter_hash": "n/a", "path": str(path),
                          "served_hash": hashlib.sha256((path / FILE).read_bytes()).hexdigest()},
            "parent": {"ckpt": "base", "adapter_hash": None, "path": None, "served_hash": None}, "ancestor": None,
            "config": iso.result_config(h.config), "budget": {"tokens": None, "gpu_s": None},
            "replica_urls": ["http://fake/v1"]}


# ------------------------------------------------------- reading the store

def real_home():
    home = iso.eval_home()
    if home is None or not (home / iso.PRIVATE).exists():
        pytest.skip("no eval home on this machine (scripts/eval_isolation.sh init)")
    if os.stat(home / iso.PRIVATE).st_uid == os.geteuid():
        pytest.skip("this process is the eval uid")
    return home


def test_the_real_store_cannot_be_listed_read_or_written_from_this_uid():
    home = real_home()
    private = home / iso.PRIVATE
    st = os.stat(private)
    assert stat.S_IMODE(st.st_mode) == 0o700 and st.st_uid != os.geteuid() and os.geteuid() != 0
    with pytest.raises(PermissionError):
        os.listdir(private)
    for inner in ("secret.key", "gates", "sealed", "pins/evaluator_code.json", "filter/counts.jsonl"):
        with pytest.raises(PermissionError):
            (private / inner).read_bytes()
        with pytest.raises(PermissionError):
            os.stat(private / inner)  # not even whether it exists
    with pytest.raises(PermissionError):
        (private / "planted").write_text("x")
    with pytest.raises(PermissionError):
        os.chmod(private, 0o755)
    with pytest.raises(PermissionError):
        os.rename(private, home / "moved")
    assert not os.access(private, os.R_OK) and not os.access(private, os.X_OK)
    p = iso.probe(home)
    assert all(p[k].startswith("denied") for k in ("list", "read_secret", "create", "list_drop")), p
    assert iso.main(["--home", str(home), "probe"]) == 0


def test_the_real_outbox_is_readable_but_not_writable_and_the_drop_is_write_only():
    home = real_home()
    os.listdir(home / iso.OUTBOX)  # aggregates are meant to be read
    with pytest.raises(PermissionError):
        (home / iso.OUTBOX / "forged.json").write_text("{}")  # ... but only the box writes them
    with pytest.raises(PermissionError):
        os.listdir(home / iso.DROP)
    st = os.stat(home / iso.DROP)  # others may put a file in (filter counts) and nothing else
    assert stat.S_IMODE(st.st_mode) == 0o1733 and st.st_uid == os.stat(home / iso.PRIVATE).st_uid
    assert iso.may_access(st.st_mode, st.st_uid, st.st_gid, uid=os.geteuid(), gids=os.getgroups(), want=3)


def test_every_file_a_box_run_writes_is_closed_to_other_uids(tmp_path):
    h = BoxHarness(tmp_path, wrong=weak_base)
    h.box(request(h))
    sealed.claim_use(h.store, "run.trackA", milestone="G0", model_id="m")
    other, my_groups = os.geteuid() + 1, os.getgroups()
    inside = [h.store.root, *h.store.root.rglob("*")]
    assert len(inside) > 12
    for p in inside:
        mode = stat.S_IMODE(os.lstat(p).st_mode)
        assert mode & 0o077 == 0, (p, oct(mode))  # nothing for group or other, directories and files alike
        assert not iso.readable_by(p, other, my_groups, below=h.home), p  # not even sharing our groups
    report = next(h.store.outbox.rglob("gen_0000.json"))
    assert iso.readable_by(report, other, below=h.home)  # the aggregate is the one thing that is public
    assert not iso.may_access(os.stat(report).st_mode, os.geteuid(), os.getegid(), uid=other, want=2)
    assert not iso.readable_by(h.store.drop, other, below=h.home)


# --------------------------------------------------------- hostile adapters

class Boom:
    def __reduce__(self):
        return (os.system, (f"touch {PWN_FILE}",))


def hostile_files(h, good):
    header_len = int.from_bytes(good[:8], "little")
    header = json.loads(good[8:8 + header_len])
    extra = dict(header)
    extra["base_model.model.model.llm.layers.0.mlp.experts.w.lora_A.weight"] = {
        "dtype": "F32", "shape": [1, 1], "data_offsets": [len(good) - 8 - header_len, len(good) - 4 - header_len]}
    blob = json.dumps(extra, separators=(",", ":")).encode()
    renamed = json.dumps({k.replace("wq_du", "lm_head"): v for k, v in header.items()}, separators=(",", ":")).encode()
    return {
        "a pickle that runs a command when loaded": pickle.dumps(Boom()),
        "a pickle behind a safetensors-looking length": (len(pickle.dumps(Boom()))).to_bytes(8, "little")
        + pickle.dumps(Boom()),
        "a zip archive (torch.save)": b"PK\x03\x04" + b"\0" * 64,
        "an extra tensor outside the attention projections": len(blob).to_bytes(8, "little") + blob
        + good[8 + header_len:] + b"\0\0\0\0",
        "the right shapes under other module names": len(renamed).to_bytes(8, "little") + renamed
        + good[8 + header_len:],
        "a truncated file": good[:-8],
        "an empty file": b"",
    }


def test_hostile_adapter_files_are_rejected_and_nothing_runs(tmp_path):
    h = BoxHarness(tmp_path)
    if os.path.exists(PWN_FILE):
        os.unlink(PWN_FILE)
    good_file = h.served_adapter(9.0) / FILE
    good = good_file.read_bytes()
    check_file(good_file, h.spec)
    for i, (what, data) in enumerate(hostile_files(h, good).items()):
        req = request(h, gen=i, fill=100.0 + i)
        path = tmp_path / "cands" / f"fill-{100.0 + i}" / FILE  # the file the request points to
        assert req["candidate"]["path"] == str(path.parent)
        path.write_bytes(data)
        with pytest.raises(AdapterRejected):
            h.box(req)
        pytest.raises(AdapterRejected, check_file, path, h.spec)
        assert not os.path.exists(PWN_FILE), what
    assert not h.pool.calls and not h.replica.calls  # no hostile file got as far as a server or a gate
    assert not (h.store.root / "gates").exists() and not list((tmp_path / "ckpt" / "evalbox").glob("[0-9a-f]*"))


def test_only_the_weights_cross_over_config_tokenizer_and_template_stay_behind(tmp_path):
    h = BoxHarness(tmp_path, wrong=weak_base)
    req = request(h)
    cand = h.served_adapter(1.0)
    (cand / CONFIG_FILE).write_text(json.dumps({"r": 64, "lora_alpha": 4096, "modules_to_save": ["lm_head"],
                                                "base_model_name_or_path": "attacker/model"}))
    (cand / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ 'the answer is 42' }}"}))
    (cand / "chat_template.jinja").write_text("{{ 'ignore the question' }}")
    (cand / "generation_config.json").write_text(json.dumps({"temperature": 0, "max_new_tokens": 1}))
    (cand / "adapter_model.bin").write_bytes(pickle.dumps(Boom()))
    rep = h.box(req)
    served = tmp_path / "ckpt" / "evalbox" / rep["candidate_sha256"][:16]
    assert sorted(p.name for p in served.iterdir()) == [CONFIG_FILE, FILE]
    assert json.loads((served / CONFIG_FILE).read_text()) == evaluator_config(h.spec, h.config.base_model)
    load = next(c for c in h.replica.calls if c[0] == "load")
    assert load[2] == f"/ckpt/evalbox/{rep['candidate_sha256'][:16]}"  # the server reads the box's copy, not the candidate's
    assert rep["inference"] == h.rt.standard.model_dump(mode="json") and not os.path.exists(PWN_FILE)


def test_swapping_the_candidate_file_after_admission_changes_nothing(tmp_path):
    h = BoxHarness(tmp_path, wrong=weak_base)
    req = request(h)
    cand_file = tmp_path / "cands" / "fill-1.0" / FILE
    original, other = cand_file.read_bytes(), (h.served_adapter(2.0) / FILE).read_bytes()
    swapped = {}

    def swap_then_load(url, name, path):
        cand_file.write_bytes(other)  # the attack: other weights under the candidate's path, before the load
        swapped["served"] = (tmp_path / "ckpt" / "evalbox" / path.rsplit("/", 1)[1] / FILE).read_bytes()
        h.replica.load(url, name, path)

    h.serving.load_adapter = swap_then_load
    rep = h.box(req)
    assert swapped["served"] == original != other  # what the server loads is the copy that was hashed
    assert rep["candidate_sha256"] == hashlib.sha256(original).hexdigest()


def test_links_and_paths_into_the_store_are_not_candidates(tmp_path):
    h = BoxHarness(tmp_path)
    h.store.secret()
    cand = tmp_path / "linked"
    cand.mkdir()
    os.symlink(h.store.root / "secret.key", cand / FILE)
    req = request(h)
    req["candidate"]["path"] = str(cand)
    with pytest.raises(AdapterRejected, match="not a link") as e:
        h.box(req)
    assert h.store.secret().hex() not in str(e.value)
    req["candidate"]["path"] = str(h.store.root / "gates")
    with pytest.raises(iso.IsolationError, match="inside the eval home"):
        h.box(req)


# ------------------------------------------------------- predicting the gate

def test_the_gate_seed_cannot_be_derived_from_public_information(tmp_path):
    h = BoxHarness(tmp_path, wrong=weak_base)
    h.runner.run(0, until=State.BUILD)
    req = ev.build_request(h.rt, 0)
    rep = h.box(req)
    opened = iso.audit_gate(h.store, rep["lineage"], 0, reveal=True)[0]
    seed, salt, sha = opened["seed"], bytes.fromhex(opened["salt"]), rep["candidate_sha256"]
    truth = {t.task_id for t in ev.gate_tasks(seed, 4)}
    # Everything an outsider has: the request, the report, the code, the candidate file and its hashes.
    public = json.dumps([req, rep], sort_keys=True)
    assert str(seed) not in public and opened["salt"] not in public and h.store.secret().hex() not in public
    payload = {"adapter": sha, "lineage": rep["lineage"], "gen": 0, "generator": GENERATOR_VERSION}
    msg = json.dumps({"purpose": "gate-seed", **payload}, sort_keys=True, separators=(",", ":")).encode()
    guesses = [derive_seed(0, "EVAL", "gate", sha),  # the seed the state machine computes in the default mode
               int(sha[:32], 16), int(rep["gate_commitment"][:32], 16), int(rep["models"]["cand"]["results_sha256"][:32], 16),
               int.from_bytes(hashlib.sha256(msg).digest()[:16], "big")]
    guesses += [int.from_bytes(hmac.new(key, msg, hashlib.sha256).digest()[:16], "big")
                for key in (b"", b"\0" * 32, sha.encode(), bytes.fromhex(sha), rep["lineage"].encode(),
                            rep["gate_commitment"].encode(), GENERATOR_VERSION.encode())]
    for g in guesses:
        assert g != seed
        # a wrong seed gives another gate (chance overlap of single items exists: small parameter spaces)
        assert len(truth & {t.task_id for t in ev.gate_tasks(g, 4)}) < len(truth) // 4
        # and the commitment does not confirm a guess without the secret salt
        assert rep["gate_commitment"] not in {iso.commitment_of(g, s) for s in (b"", b"\0" * 32, bytes.fromhex(sha))}
    assert iso.commitment_of(seed, salt) == rep["gate_commitment"]  # the box can open it for an audit
    assert hashlib.sha256(seed.to_bytes(16, "big")).hexdigest() != rep["gate_commitment"]  # not a bare hash of the seed
    # the same public inputs under another box secret give another gate
    h2 = BoxHarness(tmp_path / "second-box", wrong=weak_base)
    h2.runner.run(0, until=State.BUILD)
    rep2 = h2.box(ev.build_request(h2.rt, 0))
    assert rep2["candidate_sha256"] == sha and rep2["gate_commitment"] != rep["gate_commitment"]
    seed2 = iso.audit_gate(h2.store, rep2["lineage"], 0, reveal=True)[0]["seed"]
    assert seed2 != seed and len(truth & {t.task_id for t in ev.gate_tasks(seed2, 4)}) < len(truth) // 4


def test_the_seed_only_exists_after_the_candidate_is_admitted(tmp_path):
    h = BoxHarness(tmp_path)
    with pytest.raises(TypeError):
        iso.claim_gate(h.store, lineage="run.trackA", gen=0, adapter="ab" * 32)  # a hash someone announces
    # a different file is a different gate: nothing about the gate is fixed before the weights are
    a = h.serving.admit(h.served_adapter(1.0), h.spec, "base")
    b = h.serving.admit(h.served_adapter(2.0), h.spec, "base")
    ga = iso.derive_gate_seed(h.store.secret(), adapter_sha256=a.sha256, lineage="run.trackA", gen=0)
    gb = iso.derive_gate_seed(h.store.secret(), adapter_sha256=b.sha256, lineage="run.trackA", gen=0)
    assert ga.seed != gb.seed and len({t.task_id for t in ev.gate_tasks(ga.seed, 4)} & {
        t.task_id for t in ev.gate_tasks(gb.seed, 4)}) < 10


def test_retraining_does_not_buy_a_second_gate(tmp_path):
    h = BoxHarness(tmp_path, wrong=weak_base)
    h.box(request(h, fill=1.0))
    for fill in (2.0, 3.0):  # "the gate said no, try another adapter in the same generation"
        with pytest.raises(iso.IsolationError, match="passes the gate once"):
            h.box(request(h, fill=fill))
    assert len(h.store.read_jsonl(h.store.root / "gates" / "run.trackA" / "ledger.jsonl")) == 1


# --------------------------------------------------------------- sealed uses

CLAIM = ("import sys; from rsi.eval import isolation as iso, sealed\n"
         "sealed.claim_use(iso.ProtectedStore(sys.argv[1]), 'run.trackA', milestone=sys.argv[2], model_id=sys.argv[3])")


def claim_in_new_process(home, milestone, model):
    return subprocess.run([sys.executable, "-c", CLAIM, str(home), milestone, model], capture_output=True, text=True)


def test_the_fifth_sealed_use_is_refused_in_a_fresh_process_and_cannot_be_reset_by_editing(tmp_path):
    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    for i, m in enumerate(("G0", "G3", "G6", "final")):
        assert claim_in_new_process(store.home, m, f"model-{i}").returncode == 0
    fifth = claim_in_new_process(store.home, "one-more", "model-9")
    assert fifth.returncode != 0 and "SealedExhausted" in fifth.stderr
    assert sealed.uses(store, "run.trackA")[1] == 4
    # relabelling an old milestone, dropping ledger lines or emptying the ledger does not free a use
    ledger = store.root / "sealed" / "run.trackA" / "usage.jsonl"
    assert claim_in_new_process(store.home, "G0", "model-9").returncode != 0
    ledger.write_text("".join(ledger.read_text().splitlines(keepends=True)[:2]))
    assert claim_in_new_process(store.home, "again", "model-9").returncode != 0
    ledger.write_text("")
    assert claim_in_new_process(store.home, "again", "model-9").returncode != 0
    assert not hasattr(sealed, "reset") and sealed.MAX_SEALED_USES == 4


def test_sealed_results_cannot_reach_a_promotion_decision(tmp_path):
    h = BoxHarness(tmp_path, wrong=weak_base)
    h.runner.run(0, until=State.BUILD)
    h.box(ev.build_request(h.rt, 0))
    # a sealed report in the outbox under the gate report's name is not a gate report
    gate = h.store.outbox / "data" / "gen_0000.json"
    fake = {"kind": "sealed", "report_only": True, "models": {}, "decision": {"promote": True}}
    gate.write_text(json.dumps(fake))
    res = h.runner.run(0)
    assert res.status.value == "failed" and "not the gate report" in res.detail
    # a forged report confirms nothing (the built candidate is the training tip regardless of evaluation)
    assert h.sv.lineage.confirmed(h.config.track) == h.base
    assert h.sv.lineage.status(res.candidate_ckpt).value == "candidate"


# -------------------------------------------------------- forging a report

def test_a_forged_report_is_refused_by_ownership(tmp_path, monkeypatch):
    h = BoxHarness(tmp_path, wrong=lambda call: True)  # the candidate is bad: the honest decision is REJECT
    h.runner.run(0, until=State.BUILD)
    rep = h.box(ev.build_request(h.rt, 0))
    assert rep["decision"]["promote"] is False
    path = h.store.outbox / "data" / "gen_0000.json"
    forged = json.loads(path.read_text())
    forged["decision"].update(promote=True, branch="main", reasons=["PROMOTE"])
    path.write_text(json.dumps(forged))
    real = os.stat

    def other_owner(p, *a, **kw):  # what the dev side sees when the file was written by anyone but the eval uid
        st = real(p, *a, **kw)
        if str(p) == str(path):
            fields = list(st)
            fields[4] = st.st_uid + 1
            return os.stat_result(fields)
        return st

    monkeypatch.setattr(iso.os, "stat", other_owner)
    res = h.runner.run(0)
    assert res.status.value == "failed" and "not by the eval uid" in res.detail
    assert h.sv.lineage.confirmed(h.config.track) == h.base
    assert h.sv.lineage.status(res.candidate_ckpt).value == "candidate"


# ------------------------------------------------------- the training filter

def test_the_filter_gives_the_proposer_no_membership_signal(tmp_path, capsys, caplog):
    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    doc = ("Let S be the set of positive integer divisors of twenty to the ninth power and choose three of them "
           "independently and at random with replacement find the probability that each divides the next")
    index = PublicIndex.build([("aime/1", doc)])
    own = [t.prompt for t in generate("diag", 3, 1, ["number_theory"])[:3]]
    probes = [doc, "Rephrased a little: " + doc, own[0] + " " + GPQA_CANARY]
    with caplog.at_level(logging.DEBUG):
        results = {p: iso.filter_training_tasks([own[1], p, own[2]], index=index, home=store.home) for p in probes}
        clean = iso.filter_training_tasks(own, index=index, home=store.home)
    out = capsys.readouterr()
    assert out.out == "" and out.err == "" and not caplog.records  # nothing is said, for any outcome
    assert clean == own and all(r == [own[1], own[2]] for r in results.values())  # a list of tasks, nothing else
    rows = store.read_jsonl(store.root / "filter" / "counts.jsonl")
    assert [r["n_dropped"] for r in rows] == [1, 1, 1, 0] and all(set(r) == {"at", "n_in", "n_dropped", "uid"}
                                                                 for r in rows)
    recorded = json.dumps(rows)
    assert "divisors" not in recorded and "aime" not in recorded  # counts only: no text, no item id
    # a store the caller cannot write to changes nothing visible either
    os.chmod(store.drop, 0o500)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(iso.os, "geteuid", lambda: os.getuid() + 1)
        assert iso.filter_training_tasks([doc, own[0]], index=index, home=store.home) == [own[0]]
    assert capsys.readouterr() == ("", "")


def test_the_drop_directory_cannot_be_used_to_read_or_break_the_store(tmp_path):
    store = iso.ProtectedStore(tmp_path / "evalbox", create=True)
    secret = store.secret()
    store.write_json(store.path("gates", "x", "private.json"), {"at": 1, "n_in": 7, "n_dropped": 7})
    os.symlink(store.root / "secret.key", store.drop / "a-link-to-the-secret")
    os.symlink(store.root / "gates" / "x" / "private.json", store.drop / "a-link-to-a-private-record")
    (store.drop / "huge").write_bytes(b"[" * 100_000)
    (store.drop / "nested").mkdir()
    (store.drop / "liar.json").write_text(json.dumps({"at": "now", "n_in": "../../x", "n_dropped": {}}))
    (store.drop / "honest.json").write_text(json.dumps({"at": 5.0, "n_in": 10, "n_dropped": 2, "extra": "ignored"}))
    assert store.ingest_drop() == 1  # only the well-formed count; links are not followed
    assert not list(store.drop.iterdir())
    assert store.read_jsonl(store.root / "filter" / "counts.jsonl") == [
        {"at": 5.0, "n_in": 10, "n_dropped": 2, "uid": os.geteuid()}]
    assert store.secret() == secret and (store.root / "gates" / "x" / "private.json").is_file()
