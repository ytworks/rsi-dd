"""EVAL / PROMOTE through the eval box, and the public veto wiring (rsi/pipeline/evaluate.py)."""
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from rsi.eval import isolation as iso
from rsi.eval.adapter_check import AdapterRejected, AdapterSpec, synthesize
from rsi.orchestrator.promoter import DecidePromoter, load_results
from rsi.orchestrator.stages import EvalInput, PromoteInput, StageFailure, State
from rsi.orchestrator.state_machine import GenStatus, read_envelope
from rsi.pipeline import evaluate as ev
from rsi.pipeline.testing import BoxHarness, make_ctx
from rsi.store.schemas import derive_seed

LINEAGE = "data"  # the lineage is the run name: the harness's data root is <tmp>/data


def base_is_weak(call):
    """The base model misses every second task; adapters served by the box solve everything."""
    return not call["model"].startswith(iso.BOX_ADAPTER_PREFIX) and int(call["task_id"][-1], 16) % 2 == 0


def file_sha(adapter_dir):
    return hashlib.sha256((Path(adapter_dir) / "adapter_model.safetensors").read_bytes()).hexdigest()


def hand_request(h, gen=0, cand=1.0, parent=None, ancestor=None, **over):
    def entry(label, fill):
        if fill is None:
            return {"ckpt": f"{label}-base", "adapter_hash": None, "path": None, "served_hash": None}
        path = h.served_adapter(fill)
        return {"ckpt": f"{label}-{fill}", "adapter_hash": "n/a", "path": str(path), "served_hash": file_sha(path)}

    return {"v": 1, "lineage": "run.trackA", "gen": gen, "candidate": entry("cand", cand),
            "parent": entry("parent", parent), "ancestor": None if ancestor is None else entry("ancestor", ancestor),
            "config": iso.result_config(h.config), "budget": {"tokens": None, "gpu_s": None},
            "replica_urls": ["http://fake/v1"]} | over


def store_items(h, lineage=LINEAGE):
    return [json.loads(line) for p in (h.store.root / "gates" / lineage).glob("gen_*/items.jsonl")
            for line in p.read_text().splitlines()]


def files_outside_the_store(h):
    for top in (h.root, h.store.outbox, h.store.drop, h.tmp / "conf", h.tmp / "ckpt"):
        for p in top.rglob("*"):
            if p.is_file():
                yield p


# ------------------------------------------------------------- end to end

def test_a_generation_is_evaluated_in_the_box_and_applied_by_the_state_machine(tmp_path):
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    built = h.runner.run(0, until=State.BUILD)
    assert built.status == GenStatus.paused and built.candidate_ckpt
    req = json.loads(ev.write_request(h.rt, 0).read_text())
    assert req["lineage"] == LINEAGE and req["candidate"]["ckpt"] == built.candidate_ckpt
    assert req["parent"] == {"ckpt": h.base, "adapter_hash": None, "path": None, "served_hash": None}
    gate = req["config"]["gate"]
    assert req["ancestor"] is None and (gate["items_per_domain"], gate["seeds_per_item"]) == (4, 2)
    assert gate["power"]["mde_pp"] == 2.0  # the base config's design travels with the pin (rsi.eval.sizing)

    rep = h.box(req)
    assert rep["models"]["cand"]["accuracy"] == 1.0 and 0 < rep["models"]["parent"]["accuracy"] < 1.0
    assert rep["decision"]["promote"] is True and rep["decision"]["branch"] == "main"
    assert rep["candidate_sha256"] == h.sv.lineage.checkpoint(built.candidate_ckpt).served_hash
    assert rep["usage"]["requests"] == 2 * 2 * rep["n_tasks"] and rep["usage"]["tokens"] == 40 * 4 * rep["n_tasks"]
    # the box unloaded its own copy and left the pipeline's adapter (loaded by BUILD) alone
    assert {n for n in h.replica.served if n != h.config.base_model} == {
        "rsi-" + h.sv.lineage.checkpoint(built.candidate_ckpt).adapter_hash[:16]}
    names = {c[1] for c in h.replica.calls if c[0] == "load"}
    assert iso.box_adapter_name(rep["candidate_sha256"]) in names
    for label in ("cand", "parent"):  # wall time and output quality are part of every model's aggregates
        assert {"truncation_rate", "format_violation_rate", "request_failure_rate", "median_wall_s_solved"} \
            <= set(rep["models"][label])
    checks = {c["name"] for c in rep["decision"]["checks"]}
    assert {"wall_time", "quality.truncated", "quality.format_violation", "quality.failed", "ancestor"} <= checks
    assert rep["ability"]["models"]["parent"]["theta"] == 0.0 and rep["ability"]["gain_over_parent"]["estimate"] > 0

    res = ev.apply(h.rt, h.strategy, 0, version="test")
    assert [e.label for e in res.executions if e.ran] == ["EVAL", "PROMOTE"] and res.status == GenStatus.paused
    assert h.sv.lineage.current(h.config.track) == built.candidate_ckpt
    done = h.runner.run(0)  # the ordinary run continues with META only
    assert done.status == GenStatus.promoted and [e.label for e in done.executions if e.ran] == ["META"]

    # What the dev side holds: the aggregate report, commitments instead of results, the decision.
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0)}
    out = envs["EVAL"]["output"]
    assert h.rt.get_json(out["report_ref"]) == json.loads(json.dumps(rep))
    ptr = h.rt.get_json(out["cand_results_ref"])
    assert ptr["sealed_in"] == "evalbox" and ptr["results_sha256"] == rep["models"]["cand"]["results_sha256"]
    assert ptr["gate_commitment"] == rep["gate_commitment"] and out["public_bench_ref"] is None
    assert envs["EVAL"]["usage"]["tokens"] == rep["usage"]["tokens"]  # the box's spending is in the ledger
    assert h.rt.get_json(envs["PROMOTE"]["output"]["decision_ref"]) == rep["decision"]
    with pytest.raises(TypeError):  # the per-item promoter cannot be pointed at a commitment by mistake
        DecidePromoter(h.rt.artifacts)(make_ctx(h.root, State.PROMOTE, parent=h.base, strategy_id="s"), PromoteInput(
            ckpt_id=built.candidate_ckpt, parent_ckpt=h.base, cand_results_ref=out["cand_results_ref"],
            parent_results_ref=out["parent_results_ref"], ancestor_results_ref=None, public_bench_ref=None,
            promotion_config="rsi.eval.promote:DEFAULT_CONFIG"))

    # Nothing per item left the box.
    items = store_items(h)
    assert len(items) == rep["n_tasks"] and all(t["task_id"].startswith("gate-") for t in items)
    opened = iso.audit_gate(h.store, LINEAGE, 0, reveal=True)[0]
    needles = [t["task_id"].encode() for t in items] + [items[0]["prompt"][:80].encode(), str(opened["seed"]).encode(),
                                                        opened["salt"].encode(), h.store.secret()]
    for p in files_outside_the_store(h):
        data = p.read_bytes()
        assert not any(n in data for n in needles), p
    # ... and the gate was not drawn from the seed the state machine computed (which anyone can compute).
    public_seed = envs["EVAL"]["input"]["gate_seed"]
    assert public_seed == derive_seed(0, "EVAL", "gate", rep["candidate_sha256"]) != opened["seed"]
    assert len({t.task_id for t in ev.gate_tasks(public_seed, 4)} & {t["task_id"] for t in items}) < len(items) // 4
    gdir = next((h.store.root / "gates" / LINEAGE).glob("gen_0000-*"))
    assert sorted(p.name for p in gdir.iterdir()) == ["attempts", "items.jsonl", "record.json", "results",
                                                      "usage.json"]
    att = json.loads((gdir / "attempts" / "cand-00000.jsonl").read_text().splitlines()[0])
    assert att["text"].startswith("work...") and att["ckpt"] == built.candidate_ckpt
    assert len(load_results((gdir / "results" / "cand-00000.jsonl").read_bytes())) == 2 * rep["n_tasks"]


def test_with_isolation_on_the_dev_side_never_draws_a_gate(tmp_path, monkeypatch):
    h = BoxHarness(tmp_path)
    h.runner.run(0, until=State.BUILD)
    monkeypatch.setattr(ev, "gate_tasks", lambda *a: pytest.fail("a gate was drawn outside the box"))
    for stages_eval in (h.stages.eval, ev.Evaluate(h.rt)):  # the box stage and the ordinary wiring alike
        inp = EvalInput(ckpt_id="c", served_hash="s", served_path="/x", parent_ckpt=h.base, best_ancestor_ckpt=None,
                        gate_seed=1, inference_seeds=(1, 2), items_per_domain=4, inference=h.rt.standard)
        with pytest.raises(StageFailure, match="eval box has not reported generation 0.*eval_isolation.sh run"):
            stages_eval(make_ctx(h.root, State.EVAL, parent=h.base, strategy_id="s"), inp)
    res = h.runner.run(0)
    assert res.status == GenStatus.failed and "never drawn in this container" in res.detail
    # the only requests on the dev side after BUILD are BUILD's reference answers on procedural dev-split tasks
    # (rsi.serve.reproduce), never a gate item
    assert all(c["task_id"].startswith("dev-") for c in h.pool.calls) and not (h.store.root / "gates").exists()
    assert ev.isolation_enabled(h.config) and isinstance(ev.promoter_for(h.rt), ev.BoxPromoter)


def test_a_report_for_something_else_is_not_accepted(tmp_path):
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    built = h.runner.run(0, until=State.BUILD)
    rep = h.box(ev.build_request(h.rt, 0))
    good = EvalInput(ckpt_id=built.candidate_ckpt, served_hash=rep["candidate_sha256"], served_path="/x",
                     parent_ckpt=h.base, best_ancestor_ckpt=None, gate_seed=7,
                     inference_seeds=tuple(rep["inference_seeds"]), items_per_domain=4, inference=h.rt.standard)
    ctx = lambda: make_ctx(h.root, State.EVAL, parent=h.base, strategy_id="s")
    assert ev.BoxEvaluate(h.rt)(ctx(), good).n_items == rep["n_tasks"]  # the public gate seed plays no role
    for change in ({"items_per_domain": 400}, {"ckpt_id": "g0000-other"}, {"served_hash": "0" * 64},
                   {"inference_seeds": (1, 2)}, {"best_ancestor_ckpt": "g0000-anc"},
                   {"inference": h.rt.standard.model_copy(update={"max_tokens": 5})}):
        with pytest.raises(StageFailure, match="evaluated something else"):
            ev.BoxEvaluate(h.rt)(ctx(), good.model_copy(update=change))
    with pytest.raises(StageFailure, match="needs the report of an EVAL that came from the eval box"):
        ev.BoxPromoter(h.rt)(make_ctx(h.root, State.PROMOTE, parent=h.base, strategy_id="s"), PromoteInput(
            ckpt_id=built.candidate_ckpt, parent_ckpt=h.base, cand_results_ref="0" * 64, parent_results_ref="1" * 64,
            ancestor_results_ref=None, public_bench_ref=None, promotion_config="rsi.eval.promote:DEFAULT_CONFIG"))


def test_what_the_box_spent_is_entered_once_even_past_the_budget(tmp_path):
    from rsi.orchestrator.budget import Allotment, BudgetExceeded, BudgetLedger

    h = BoxHarness(tmp_path, wrong=base_is_weak)
    built = h.runner.run(0, until=State.BUILD)
    rep = h.box(ev.build_request(h.rt, 0))
    inp = EvalInput(ckpt_id=built.candidate_ckpt, served_hash=rep["candidate_sha256"], served_path="/x",
                    parent_ckpt=h.base, best_ancestor_ckpt=None, gate_seed=7,
                    inference_seeds=tuple(rep["inference_seeds"]), items_per_domain=4, inference=h.rt.standard)
    ctx = lambda tokens: make_ctx(h.root, State.EVAL, parent=h.base, strategy_id="s", input_hash="box",
                                  stage=Allotment(tokens=tokens))
    with pytest.raises(BudgetExceeded, match="stage EVAL"):
        ev.BoxEvaluate(h.rt)(ctx(10), inp)
    ledger = BudgetLedger(h.root / "orchestrator" / "gen_0000" / "budget.jsonl")
    spent = [e for e in ledger.entries() if e["state"] == "EVAL"]
    assert [e["tokens"] for e in spent] == [rep["usage"]["tokens"]] and spent[0]["key"].startswith("evalbox:")
    with pytest.raises(BudgetExceeded, match="stage EVAL"):
        ctx(10)  # the same budget again: not started
    assert ev.BoxEvaluate(h.rt)(ctx(10 ** 9), inp).n_items == rep["n_tasks"]  # a larger one: not charged twice
    assert [e["tokens"] for e in ledger.entries() if e["state"] == "EVAL"] == [rep["usage"]["tokens"]]


def test_request_needs_a_built_candidate_and_apply_only_runs_eval_and_promote(tmp_path):
    h = BoxHarness(tmp_path)
    with pytest.raises(StageFailure, match="never started"):
        ev.build_request(h.rt, 0)
    h.runner.run(0, until=State.TRAIN)
    with pytest.raises(StageFailure, match="no completed BUILD"):
        ev.build_request(h.rt, 0)
    res = ev.apply(h.rt, h.strategy, 0, version="test")
    assert res.status == GenStatus.failed and "BUILD is not done" in res.detail


# ------------------------------------------------------------ the box alone

def test_box_run_resumes_after_failures_and_repeats_nothing(tmp_path):
    h = BoxHarness(tmp_path, wrong=base_is_weak, overrides=("gate.items_per_domain=40",))
    req = hand_request(h)
    good, left = h.pool.answer, {"n": 250}

    def flaky(call):
        left["n"] -= 1
        return good(call) if left["n"] >= 0 else ConnectionError("server gone")

    h.pool.answer = flaky
    with pytest.raises(iso.GateIncomplete, match="rerun to continue"):
        h.box(req)
    assert not list(h.store.outbox.rglob("*.json")) and h.replica.served == {h.config.base_model}
    h.pool.answer = good
    n = len(h.pool.calls)
    rep = h.box(req)
    assert len(h.pool.calls) - n == 2 * 2 * rep["n_tasks"]  # 250 requests had not completed a 200-task chunk
    assert rep["usage"]["requests"] > 2 * 2 * rep["n_tasks"]  # the interrupted run's spending is counted too
    n = len(h.pool.calls)
    assert h.box(req) == rep and len(h.pool.calls) == n  # same gate, same report, no request
    assert len(store_items(h, "run.trackA")) == rep["n_tasks"] > 200


def test_one_gate_per_generation_and_the_named_candidate_only(tmp_path):
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    first = h.box(hand_request(h, cand=1.0))
    with pytest.raises(iso.IsolationError, match="passes the gate once"):
        h.box(hand_request(h, cand=2.0))
    second = h.box(hand_request(h, cand=2.0), allow_new_candidate=True)
    assert second["gate_commitment"] != first["gate_commitment"]
    assert h.box(hand_request(h, cand=3.0, gen=1))["gen"] == 1
    req = hand_request(h, cand=4.0, gen=2)
    req["candidate"]["served_hash"] = "f" * 64
    with pytest.raises(iso.IsolationError, match="changed after BUILD"):
        h.box(req)
    with pytest.raises(iso.IsolationError, match="base model is not a candidate"):
        h.box(hand_request(h, cand=None, gen=3))
    inside = hand_request(h, gen=4)
    inside["candidate"]["path"] = str(h.store.root)
    with pytest.raises(iso.IsolationError, match="inside the eval home"):
        h.box(inside)
    with pytest.raises(iso.IsolationError, match="unsupported request version"):
        h.box(hand_request(h, gen=5, v=2))
    with pytest.raises(iso.IsolationError, match="invalid lineage"):
        h.box(hand_request(h, gen=5, lineage="../escape"))


def test_the_box_checks_every_adapter_against_its_served_hash_before_anything_is_scored(tmp_path):
    """Review 4810501705: only the candidate's file was compared with its recorded served hash."""
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    req = hand_request(h, cand=1.0, parent=2.0, ancestor=3.0)
    for label, who in (("parent", "parent"), ("ancestor", "best ancestor"), ("candidate", "candidate")):
        served = Path(req[label]["path"]) / "adapter_model.safetensors"
        good = served.read_bytes()
        shutil.copyfile(h.served_adapter(9.0) / "adapter_model.safetensors", served)  # an older version put back
        with pytest.raises(iso.IsolationError, match=f"the {who}'s adapter file .* changed after BUILD"):
            h.box(req)
        served.write_bytes(good)
    missing = json.loads(json.dumps(req))
    missing["ancestor"]["served_hash"] = None
    with pytest.raises(iso.IsolationError, match="names no served hash for the best ancestor's adapter"):
        h.box(missing)
    # refused before the gate was drawn or a model was asked
    assert not h.pool.calls and not (h.store.root / "gates" / "run.trackA").exists()
    rep = h.box(req)
    assert {label: m["adapter_sha256"] for label, m in rep["models"].items()} == {
        "cand": req["candidate"]["served_hash"], "parent": req["parent"]["served_hash"],
        "ancestor": req["ancestor"]["served_hash"]}


def test_the_default_mode_checks_every_served_file_before_a_gate_is_drawn(tmp_path):
    from rsi.pipeline.build import checkpoint_hashes, convert_adapter
    from rsi.store.schemas import Checkpoint

    h = BoxHarness(tmp_path, isolated=False)
    h.pool.answer = lambda call: "work...\n0"
    ck = {}
    for label, fill in (("parent", 2.0), ("ancestor", 3.0), ("cand", 4.0)):
        out = h.install_adapter(fill)
        master, served = checkpoint_hashes(h.config.base_model, out.adapter_hash,
                                           convert_adapter(h.rt.ckpt_dir / out.adapter_path))
        ck[label] = Checkpoint(ckpt_id=f"g0000-{label}", parent_id=h.base, track=h.config.track,
                               adapter_hash=out.adapter_hash, master_hash=master, served_hash=served,
                               strategy_id="s", train_budget_gpu_s=0.0, distill_kind="self")
        h.sv.lineage.register_candidate(ck[label], 0)
    inp = EvalInput(ckpt_id=ck["cand"].ckpt_id, served_hash=ck["cand"].served_hash, served_path="/x",
                    parent_ckpt=ck["parent"].ckpt_id, best_ancestor_ckpt=ck["ancestor"].ckpt_id, gate_seed=5,
                    inference_seeds=(1, 2), items_per_domain=4, inference=h.rt.standard)
    files = {label: h.rt.adapter_dir(c.adapter_hash) / "vllm" / "adapter_model.safetensors" for label, c in ck.items()}
    for label, other, who in (("parent", "ancestor", "parent"), ("ancestor", "parent", "best ancestor"),
                              ("cand", "parent", "candidate")):
        good = files[label].read_bytes()
        files[label].write_bytes(files[other].read_bytes())  # the served file replaced after its BUILD
        with pytest.raises(StageFailure, match=f"the {who}'s served adapter file .* changed after its BUILD"):
            ev.Evaluate(h.rt)(make_ctx(h.root, State.EVAL, parent=inp.parent_ckpt, strategy_id="s",
                                       input_hash=f"e-{label}"), inp)
        files[label].write_bytes(good)
    assert not h.pool.calls and not ev.gate_ledger_dir(h.root).exists()  # no gate was drawn, nothing was asked
    out = ev.Evaluate(h.rt)(make_ctx(h.root, State.EVAL, parent=inp.parent_ckpt, strategy_id="s"), inp)
    assert out.ancestor_results_ref is not None and len(h.pool.calls) == 3 * 2 * out.n_items


def test_the_box_uses_its_pinned_configuration_and_code(tmp_path, monkeypatch):
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    rep = h.box(hand_request(h))
    bigger = iso.result_config(h.config)
    bigger["gate"]["items_per_domain"] = 9
    lenient = hand_request(h, gen=1, config=bigger)
    with pytest.raises(iso.PinMismatch, match="pinned copy in: gate"):
        h.box(lenient)
    assert h.box(lenient, accept_config=True)["items_per_domain"] == 9
    assert h.box(hand_request(h, gen=2, config=bigger))["pins"]["config"] != rep["pins"]["config"]
    monkeypatch.setattr(iso, "evaluator_code", lambda: {"generator_version": "edited"})
    with pytest.raises(iso.PinMismatch, match="evaluator_code differs"):
        h.box(hand_request(h, gen=3, config=bigger))


def test_a_hostile_candidate_file_never_reaches_the_gate(tmp_path):
    h = BoxHarness(tmp_path)
    req = hand_request(h)
    cand = h.served_adapter(1.0)
    (cand / "adapter_model.safetensors").write_bytes(b"\x80\x04" + b"0" * 64)
    with pytest.raises(AdapterRejected, match="pickle"):
        h.box(req)
    assert not (h.store.root / "gates").exists() and not h.pool.calls and not h.replica.calls


def test_three_adapters_are_evaluated_in_two_passes_on_the_same_items(tmp_path):
    h = BoxHarness(tmp_path, wrong=lambda c: "parent" in c["ckpt"] and int(c["task_id"][-1], 16) % 2 == 0)
    rep = h.box(hand_request(h, cand=1.0, parent=2.0, ancestor=3.0))
    loads = [c[1] for c in h.replica.calls if c[0] == "load"]
    name = {k: iso.box_adapter_name(rep["models"][k]["adapter_sha256"]) for k in ("cand", "parent", "ancestor")}
    assert loads == sorted([name["cand"], name["parent"]]) + [name["ancestor"]]
    assert h.replica.calls[2:4] == [("unload", n) for n in sorted([name["cand"], name["parent"]])]
    assert rep["models"]["ancestor"]["accuracy"] == 1.0 and rep["models"]["parent"]["accuracy"] < 1.0
    assert len({rep["models"][k]["n"] for k in name}) == 1 and rep["ability"] is None  # no base model: no scale yet
    anc = next(c for c in rep["decision"]["checks"] if c["name"] == "ancestor")
    assert anc["note"] == "" and anc["estimate"] == 0.0  # compared with the ancestor's own results
    gdir = next((h.store.root / "gates" / "run.trackA").glob("gen_0000-*"))
    ids = [{r.task_id for r in load_results((gdir / "results" / f"{k}-00000.jsonl").read_bytes())} for k in name]
    assert ids[0] == ids[1] == ids[2]


def test_the_requests_budget_is_enforced_in_the_box(tmp_path):
    h = BoxHarness(tmp_path)
    with pytest.raises(iso.BoxBudgetExceeded, match="tokens limit 5000"):
        h.box(hand_request(h, budget={"tokens": 5000, "gpu_s": None}))
    assert not list(h.store.outbox.rglob("*.json"))


# ---------------------------------------------------------------- public veto

@pytest.fixture
def bench(tmp_path):
    root = tmp_path / "bench"
    (root / "aime_2025").mkdir(parents=True)
    (root / "aime_2025" / "aime2025-I.jsonl").write_text(
        "".join(json.dumps({"question": f"Toy question {k}: what is {k} + 100?", "answer": str(100 + k)}) + "\n"
                for k in range(1, 41)))
    return root


VETO = ("eval.public_veto.enabled=true", "eval.public_veto.benchmarks=[aime_2025]", "eval.public_veto.max_requests=24")


def test_public_veto_in_the_box_can_stop_a_candidate_that_wins_the_gate(tmp_path, bench):
    def wrong(call):
        if call["task_id"].startswith("aime"):
            return call["model"].startswith(iso.BOX_ADAPTER_PREFIX)  # the candidate forgot AIME
        return base_is_weak(call)

    h = BoxHarness(tmp_path, wrong=wrong, overrides=VETO)
    h.answers.update({f"aime_2025/I-{k}": f"\\boxed{{{100 + k}}}" for k in range(1, 41)})
    built = h.runner.run(0, until=State.BUILD)
    rep = h.box(ev.build_request(h.rt, 0), bench_root=str(bench), sandbox_ok=True)
    pub = rep["public_bench"]
    assert pub["n_requests"] <= 24 and pub["items"] == {"aime_2025": 12} and pub["bound"]["upper"] < 0
    assert pub["candidate"]["aime_2025"]["accuracy"] == 0 and pub["ancestor"]["aime_2025"]["accuracy"] == 1
    checks = {c["name"]: c for c in rep["decision"]["checks"]}
    assert checks["main"]["passed"] and not checks["public_veto"]["passed"] and rep["decision"]["promote"] is False
    gdir = next((h.store.root / "gates" / LINEAGE).glob("gen_0000-*"))
    assert sorted(p.name for p in (gdir / "public").iterdir()) == ["ancestor.jsonl", "cand.jsonl"]
    n = len(h.pool.calls)
    assert h.box(ev.build_request(h.rt, 0), bench_root=str(bench), sandbox_ok=True) == rep and len(h.pool.calls) == n
    res = h.runner.run(0)  # the harness wires the box stages: EVAL, PROMOTE, META
    assert res.status == GenStatus.rejected and h.sv.lineage.confirmed(h.config.track) == h.base
    assert h.sv.lineage.current(h.config.track) == res.candidate_ckpt  # vetoed, not confirmed; still the tip
    out = next(read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0) if s == "EVAL")
    assert h.rt.get_json(out["output"]["public_bench_ref"]) == pub["bound"]
    assert built.candidate_ckpt and "aime_2025/I-" not in json.dumps(rep)


def test_public_veto_in_the_default_mode_feeds_the_promoter(tmp_path, bench, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(bench))
    h = BoxHarness(tmp_path, isolated=False, overrides=VETO,
                   wrong=lambda c: c["model"].startswith("rsi-") and c["task_id"].startswith("aime"))
    built = h.runner.run(0, until=State.BUILD)
    served = h.sv.lineage.checkpoint(built.candidate_ckpt).served_hash
    for t in ev.gate_tasks(derive_seed(0, "EVAL", "gate", served), 4):
        h.answers[t.task_id] = t.verifier_spec["answer"]
    h.answers.update({f"aime_2025/I-{k}": f"\\boxed{{{100 + k}}}" for k in range(1, 41)})
    res = h.runner.run(0)
    envs = {s: read_envelope(h.rt.artifacts, ref) for s, _, ref in h.rt.registry.done_states(0)}
    report = h.rt.get_json(envs["EVAL"]["output"]["report_ref"])
    bound = h.rt.get_json(envs["EVAL"]["output"]["public_bench_ref"])
    assert report["public_bench"]["bound"] == bound and bound["upper"] < 0 and set(bound) == {"estimate", "upper"}
    assert report["public_bench"]["items"] == {"aime_2025": 12} and report["gate_seed"] is not None
    decision = h.rt.get_json(envs["PROMOTE"]["output"]["decision_ref"])
    veto = next(c for c in decision["checks"] if c["name"] == "public_veto")
    assert veto["passed"] is False and veto["bound"] == bound["upper"] and res.status == GenStatus.rejected
    # with the veto off (the default) nothing public is asked and the check is "not provided"
    h2 = BoxHarness(tmp_path / "plain", isolated=False)
    built2 = h2.runner.run(0, until=State.BUILD)
    for t in ev.gate_tasks(derive_seed(0, "EVAL", "gate", h2.sv.lineage.checkpoint(built2.candidate_ckpt).served_hash),
                           4):
        h2.answers[t.task_id] = t.verifier_spec["answer"]
    h2.runner.run(0)
    env2 = next(read_envelope(h2.rt.artifacts, ref) for s, _, ref in h2.rt.registry.done_states(0) if s == "EVAL")
    assert env2["output"]["public_bench_ref"] is None and not any(c["task_id"].startswith("aime") for c in h2.pool.calls)


# ------------------------------------------------------------------------ CLI

def test_command_line_request_apply_and_enabled(tmp_path, monkeypatch, capsys):
    h = BoxHarness(tmp_path, wrong=base_is_weak)
    conf = str(tmp_path / "conf" / "base.yaml")
    monkeypatch.setenv("RSI_CKPT_DIR", str(tmp_path / "ckpt"))
    monkeypatch.setenv("RSI_CODE_VERSION", "test")
    args = ["--config", conf, "--data-root", str(h.root)]
    assert ev.main([*args, "enabled"]) == 0 and ev.main(["--config", "configs/base.yaml", "enabled"]) == 1
    assert ev.main(["--config", "configs/base.yaml", "--data-root", str(tmp_path / "x"), "request", "--gen", "0"]) == 1
    assert "eval.isolation.enabled is off" in capsys.readouterr().err
    h.runner.run(0, until=State.BUILD)
    h.rt.registry.close()
    assert ev.main([*args, "request", "--gen", "0"]) == 0
    path = capsys.readouterr().out.strip()
    assert path == str(ev.request_path(h.root, 0))
    assert ev.main([*args, "apply", "--gen", "0"]) == 2 and "eval box has not reported" in capsys.readouterr().out
    h.box(json.loads(ev.request_path(h.root, 0).read_text()))
    assert ev.main([*args, "apply", "--gen", "0"]) == 0 and "stopped after PROMOTE" in capsys.readouterr().out
    # the box entry point refuses before it touches a server
    monkeypatch.setenv("RSI_EVAL_HOME", str(h.home))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"v": 99, "replica_urls": ["http://127.0.0.1:9/v1"]}))
    assert ev.main(["box", "--request", str(bad)]) == 2 and "unsupported request version" in capsys.readouterr().err
    # a well-formed request (Inkling 2 Mini's layout at the configured rank) is admitted and gets its gate;
    # then no server answers
    req = hand_request(h, gen=7, replica_urls=["http://127.0.0.1:9/v1"])
    req["candidate"]["path"] = str(synthesize(tmp_path / "real-layout", AdapterSpec(rank=2)))
    req["candidate"]["served_hash"] = file_sha(req["candidate"]["path"])
    monkeypatch.setenv("RSI_EVAL_SERVE_DIR", str(tmp_path / "ckpt" / "evalbox"))
    monkeypatch.delenv("RSI_EVAL_REPLICA_URLS", raising=False)
    good = tmp_path / "good.json"
    good.write_text(json.dumps(req))
    assert ev.main(["box", "--request", str(good)]) == 2
    assert "GET http://127.0.0.1:9/v1/models failed" in capsys.readouterr().err
    assert [r["gen"] for r in h.store.read_jsonl(h.store.root / "gates" / "run.trackA" / "ledger.jsonl")] == [7]
    assert os.umask(0o022) == 0o022  # the entry point restored the process umask
