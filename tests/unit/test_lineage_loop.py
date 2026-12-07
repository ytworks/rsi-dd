"""The multi-generation loop: `rsi next`, `rsi status`, checkpoint import, and the host scripts' dry runs."""
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from rsi import cli
from rsi.orchestrator import factories
from rsi.orchestrator.config import ConfigError, StrategyStore, load_config
from rsi.orchestrator.fakes import FakeScript, FakeStages
from rsi.orchestrator.generation import Lineage, LineageError
from rsi.orchestrator.state_machine import read_manifest
from rsi.pipeline import meta as pm
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime
from rsi.pipeline.testing import META_PROPOSAL, ModelPool, finish_meta_trials
from rsi.store.registry import Registry
from rsi.store.schemas import Checkpoint, Track

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "configs" / "base.yaml"
SCRIPTS = ["scripts/run_lineage.sh", "scripts/run_meta_trials.sh", "scripts/run_experiment.sh",
           "scripts/experiments/l2_self_gain.sh", "scripts/experiments/l2_improver.sh",
           "scripts/experiments/l2_branch.sh", "scripts/experiments/l2_common.sh"]


@pytest.fixture
def rsi(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RSI_CODE_VERSION", "test")
    monkeypatch.delenv("RSI_FAKE_SCRIPT", raising=False)
    made = {}

    def call(*argv, overrides=("budgets.generation.gpu_s=null", "budgets.stages={}"), stages="fake"):
        key = tuple(overrides)
        if key not in made:
            made[key] = derive(BASE, tmp_path / f"conf{len(made)}", list(overrides))
        code = cli.main(["--config", str(made[key]), "--data-root", str(tmp_path / "data"), "--stages", stages, *argv])
        out = capsys.readouterr()
        return code, out.out, out.err

    call.root = tmp_path / "data"
    return call


def nxt(rsi, **kw):
    code, out, _ = rsi("next", **kw)
    assert code == 0
    return out.strip()


def test_next_follows_promotions_pauses_and_rollback(rsi):
    assert nxt(rsi) == "run 0 0"
    assert rsi("run", "--gen", "0", "--until", "VERIFY")[0] == 0 and nxt(rsi) == "run 0 0"
    assert rsi("run", "--gen", "0")[0] == 0 and nxt(rsi) == "run 1 1"
    assert rsi("run", "--gen", "1")[0] == 0 and nxt(rsi) == "run 2 2"
    code, out, _ = rsi("next", "--json")
    assert json.loads(out) == {"action": "run", "gen": 2, "completed": 2, "detail": "generation 1 is finished"}
    code, out, _ = rsi("status", "--json")
    st = json.loads(out)
    first = st["promoted_history"][1]
    assert st["next"]["action"] == "run" and st["l2"] is None
    assert st["generations"][0]["decisions"]["promote"] == {"promote": True, "branch": "main",
                                                             "reasons": ["fake gate: PROMOTE"]}
    assert st["generations"][0]["decisions"]["meta"]["state"] == "decided"
    # after a rollback the loop goes on with the next generation number, from the restored checkpoint
    assert rsi("rollback", "--reason", "drill")[0] == 0 and nxt(rsi) == "run 2 2"
    assert rsi("run", "--gen", "2")[0] == 0 and read_manifest(rsi.root, 2).parent_ckpt == first
    code, out, _ = rsi("status")
    assert "decision: PROMOTED (main)" in out and "next: run generation 3" in out and "META decided: strategy kept" in out


def test_next_goes_on_through_rejected_generations(rsi, monkeypatch):
    """Review of 2026-12-07: no stop and no forced META for generations the gate did not confirm better;
    every generation trains from the one before."""
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"promote": False}))
    for g in range(6):
        assert rsi("run", "--gen", str(g))[0] == 0 and nxt(rsi) == f"run {g + 1} {g + 1}"
        assert read_manifest(rsi.root, g).strategy_source in ("config", f"meta:gen{g - 1}")
    parents = [read_manifest(rsi.root, g).parent_ckpt for g in range(6)]
    assert len(set(parents)) == 6  # base, c0, ..., c4: a new parent every generation
    code, out, _ = rsi("status")
    assert "next: run generation 6" in out and "decision: REJECTED" in out and "training tip" in out
    # a generation a former rule stopped (consecutive rejections) is finished when run again
    assert rsi("run", "--gen", "6", "--until", "PROMOTE")[0] == 0
    log = rsi.root / "orchestrator" / "gen_0006" / "run_log.jsonl"
    with open(log, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": "2026-12-01T00:00:00+00:00", "event": "generation_end", "gen": 6,
                            "status": "stopped", "detail": "4 consecutive rejected generations"}) + "\n")
    assert nxt(rsi) == "run 6 6"
    assert rsi("run", "--gen", "6")[0] == 0 and nxt(rsi) == "run 7 7"


def test_next_moves_on_after_a_generation_without_candidate_but_not_forever(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"selected_per_round": [0]}))
    assert rsi("run", "--gen", "0")[0] == 2 and nxt(rsi) == "run 1 1"
    code, out, err = rsi("run", "--gen", "1")
    assert code == 2
    code, out, err = rsi("next")
    assert out.strip() == "attention 1 2" and "2 generations in a row ended without a candidate" in err
    assert nxt(rsi, overrides=("budgets.generation.gpu_s=null", "budgets.stages={}",
                               "lineage.max_no_candidate=3")) == "run 2 2"
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"build_fails": True}))
    assert rsi("run", "--gen", "2")[0] == 2
    code, out, err = rsi("next")
    assert out.strip() == "attention 2 2" and "BUILD failed" in err  # a failed stage is not skipped


def test_generation_with_meta_trials_through_the_cli(rsi, monkeypatch, tmp_path):
    """exit status 3 -> trials -> the same command again: what scripts/run_lineage.sh sequences."""
    pool = ModelPool(lambda call: META_PROPOSAL)
    served = set()

    def fake_with_meta(sv):
        stages = FakeStages(sv.artifacts, sv.strategies, FakeScript.from_env())
        rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=pool,
                                   list_models=lambda url: sorted(served | {sv.config.base_model}),
                                   load_adapter=lambda url, name, path: served.add(name),
                                   unload_adapter=lambda url, name: served.discard(name))
        import dataclasses
        return dataclasses.replace(stages.bundle(), meta=pm.Meta(rt))

    monkeypatch.setitem(factories.STAGE_SETS, "fake+meta", fake_with_meta)
    kw = dict(overrides=("strategy.meta.enabled=true", "budgets.generation.gpu_s=36000", "budgets.stages={}"),
              stages="fake+meta")
    code, out, _ = rsi("run", "--gen", "0", **kw)
    assert code == cli.EXIT_META_PENDING and "generation 0: failed" in out and pm.PENDING_MARK in out
    assert "scripts/run_meta_trials.sh --run data --gen 0" in out
    assert nxt(rsi, **kw) == "meta-trials 0 0"
    code, out, _ = rsi("status", **kw)
    assert "META pending: strategy trials (trials ok 0, failed 0, pending 4)" in out
    assert rsi("run", "--gen", "0", **kw)[0] == cli.EXIT_META_PENDING  # still pending: nothing changes

    plan = finish_meta_trials(rsi.root, 0, lambda t: 0.9 if t["source"] == "model" else 0.5)
    assert nxt(rsi, **kw) == "run 0 0"
    code, out, _ = rsi("run", "--gen", "0", **kw)
    assert code == 0 and "generation 0: promoted" in out and "executed 1 (META)" in out
    assert nxt(rsi, **kw) == "run 1 1"
    code, out, _ = rsi("status", "--json", **kw)
    meta = json.loads(out)["generations"][0]["decisions"]["meta"]
    assert meta["state"] == "decided" and meta["adopted"] and meta["adopted_source"] == "model"
    assert meta["trials"] == {"pending": 0, "ok": 4, "failed": 0} and meta["n_candidates_tried"] == 3
    # the adopted strategy is what generation 1 runs with
    assert rsi("run", "--gen", "1", "--until", "ANALYZE", **kw)[0] == 0
    m = read_manifest(rsi.root, 1)
    assert m.strategy_id == meta["next_strategy_id"] != plan["incumbent_spec_id"] and m.strategy_source == "meta:gen0"
    code, out, _ = rsi("status", **kw)
    assert "META decided: adopted a model proposal" in out


def _meta_runtime(rsi):
    """rsi.pipeline.meta's view of the run the `rsi` fixture drives (its first configuration)."""
    conf = derive(BASE, rsi.root.parent / "conf0", ["budgets.generation.gpu_s=null", "budgets.stages={}"])
    return pm._open(str(conf), str(rsi.root))


def test_the_generation_after_the_last_resolves_from_the_lineage_when_it_was_rejected(rsi, monkeypatch):
    """Review 4810501648: after `run_lineage.sh --gens 6` (generations 0 .. 5) the L2 drivers ask for
    `gen:6` - M_6 for I(6) and the sixth branch point of L2c - and generation 6 was never started."""
    # 0 .. 2 promoted, 3 .. 5 rejected: the lineage trains on from the rejected candidates all the same
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"promote": {"3": False, "4": False, "5": False, "default": True}}))
    for g in range(5):
        assert rsi("run", "--gen", str(g))[0] == 0
    assert rsi("run", "--gen", "5", "--until", "VERIFY")[0] == 0
    rt, strategy = _meta_runtime(rsi)
    try:
        with pytest.raises(LookupError, match="generation 5 is not over"):
            pm.resolve_ckpt(rt, "gen:6")
        with pytest.raises(LookupError, match="not over"):
            pm.resolve_strategy(rt, "gen:6", strategy)
    finally:
        rt.registry.close()
    assert rsi("run", "--gen", "5")[0] == 0 and nxt(rsi) == "run 6 6"
    rt, strategy = _meta_runtime(rsi)
    try:
        m5 = read_manifest(rsi.root, 5)
        assert rt.lineage.status(pm.resolve_ckpt(rt, "cand:5")).value == "rejected"
        m6 = pm.resolve_ckpt(rt, "gen:6")  # the rejected candidate of generation 5 is the training tip
        assert m6 == pm.resolve_ckpt(rt, "cand:5") == pm.resolve_ckpt(rt, "after:5") != m5.parent_ckpt
        assert pm.resolve_ckpt(rt, "after:4") == pm.resolve_ckpt(rt, "cand:4") == m5.parent_ckpt
        s6 = pm.resolve_strategy(rt, "gen:6", strategy)
        assert s6.strategy_id == m5.strategy_id  # META (disabled here) carried the strategy forward, none forced
        for bad in ("gen:7", "after:6"):
            with pytest.raises(LookupError, match="never started"):
                pm.resolve_ckpt(rt, bad)
    finally:
        rt.registry.close()
    # what generation 6 really starts from is what was resolved before it existed
    assert rsi("run", "--gen", "6", "--until", "ANALYZE")[0] == 0
    m = read_manifest(rsi.root, 6)
    assert (m.parent_ckpt, m.strategy_id) == (m6, s6.strategy_id)
    rt, strategy = _meta_runtime(rsi)
    try:
        assert pm.resolve_ckpt(rt, "gen:6") == pm.resolve_ckpt(rt, "after:5") == m6
    finally:
        rt.registry.close()


def test_the_generation_after_the_last_resolves_from_the_lineage_when_it_was_promoted(rsi):
    for g in range(6):
        assert rsi("run", "--gen", str(g))[0] == 0
    rt, strategy = _meta_runtime(rsi)
    try:
        cand5 = pm.resolve_ckpt(rt, "cand:5")
        assert rt.lineage.status(cand5).value == "promoted"
        assert pm.resolve_ckpt(rt, "gen:6") == pm.resolve_ckpt(rt, "after:5") == cand5 == rt.lineage.current(Track.a)
        assert pm.resolve_ckpt(rt, "after:4") == read_manifest(rsi.root, 5).parent_ckpt != cand5
        assert pm.resolve_strategy(rt, "gen:6", strategy).strategy_id == read_manifest(rsi.root, 5).strategy_id
    finally:
        rt.registry.close()
    # a rollback of generation 5's promotion: generation 6 would start from M_5 again
    assert rsi("rollback", "--reason", "drill")[0] == 0
    rt, _ = _meta_runtime(rsi)
    try:
        assert pm.resolve_ckpt(rt, "gen:6") == read_manifest(rsi.root, 5).parent_ckpt
    finally:
        rt.registry.close()
    assert rsi("run", "--gen", "6", "--until", "ANALYZE")[0] == 0
    assert read_manifest(rsi.root, 6).parent_ckpt == read_manifest(rsi.root, 5).parent_ckpt


# Review 6214265087 (2026-12-07): M_0 at 50%, then 50, 49, 49, 48, 50 and 60% - the improvement shows
# only after six generations that each train on the previous generation's weights. The fake trainer
# makes its adapter one stage on from the adapter it was given (FakeScript.stage_accuracy), so only a
# chain that really loads the previous generation's candidate gets to the last stage.
DELAYED = [0.50, 0.50, 0.49, 0.49, 0.48, 0.50, 0.60]


def drive(rsi, gens: int, **kw) -> list[int]:
    """What scripts/run_lineage.sh --gens N does: ask `rsi next`, run what it names, until N
    generations are over. Returns the exit status of every `rsi run`."""
    codes = []
    for _ in range(3 * gens + 3):
        action, gen, completed = nxt(rsi, **kw).split()
        assert action == "run", f"the lineage asks for {action} {gen}"
        if int(completed) >= gens:
            return codes
        codes.append(rsi("run", "--gen", gen, **kw)[0])
        assert codes[-1] in (0, 2), f"rsi run --gen {gen} ended with {codes[-1]}"
    raise AssertionError("the lineage does not move on")


def stage_record(rsi, ckpt_id: str | None) -> dict:
    """The fake trainer's record of a checkpoint's adapter: its stage and the adapter it loaded."""
    if ckpt_id is None:
        return {"stage": 0}
    reg = Registry(rsi.root)
    try:
        adapter = reg.get(Checkpoint, ckpt_id).adapter_hash
    finally:
        reg.close()
    return json.loads((rsi.root / "artifacts" / "fake_stages" / f"{adapter}.json").read_text())


def adapter_of(rsi, ckpt_id: str) -> str | None:
    reg = Registry(rsi.root)
    try:
        return reg.get(Checkpoint, ckpt_id).adapter_hash
    finally:
        reg.close()


def lineage_view(rsi):
    reg = Registry(rsi.root)
    return reg, Lineage(reg)


def test_a_delayed_improvement_is_reached_by_training_on_from_every_candidate(rsi, monkeypatch):
    """The completion test of the policy change: `--gens 6` reaches the sixth stage (60%) through five
    generations the gate did not confirm better, and every generation loaded the one before."""
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"stage_accuracy": DELAYED}))
    assert drive(rsi, 6) == [0] * 6
    root = read_manifest(rsi.root, 0).parent_ckpt
    rt, strategy = _meta_runtime(rsi)
    try:
        cands = [pm.resolve_ckpt(rt, f"cand:{g}") for g in range(6)]
        statuses = [rt.lineage.status(c).value for c in cands]
        m6 = pm.resolve_ckpt(rt, "gen:6")
    finally:
        rt.registry.close()
    # the parents the generations started from: M_0 -> G1 -> ... -> G5, and the adapters they loaded
    parents = [read_manifest(rsi.root, g).parent_ckpt for g in range(6)]
    assert parents == [root, *cands[:5]]
    loaded = [stage_record(rsi, c)["loaded_parent_adapter"] for c in cands]
    assert loaded == [adapter_of(rsi, root)] + [adapter_of(rsi, c) for c in cands[:5]]
    assert loaded[0] is None and len(set(loaded[1:])) == 5  # M_0 has no adapter; G1 .. G5 are all different
    assert [stage_record(rsi, c)["stage"] for c in cands] == [1, 2, 3, 4, 5, 6]
    # against the parent: 50 = 50, 49 < 50, 49 = 49, 48 < 49, then 50 > 48 and 60 > 50
    assert statuses == ["rejected"] * 4 + ["promoted"] * 2
    assert m6 == cands[5]  # sealed G6 and the L2 drivers' gen:6 resolve to what generation 5 trained
    code, out, _ = rsi("status", "--json")
    st = json.loads(out)
    assert st["current"] == st["confirmed"] == cands[5]
    assert st["verdict"] == {"status": "improvement_confirmed", "confirmed_generations": [4, 5], "n_decided": 6,
                             "detail": "an improvement was confirmed in generation(s) [4, 5]"}
    assert st["generations"][5]["decisions"]["promote"]["reasons"] == ["fake gate: candidate 0.60, parent 0.50"]
    code, out, _ = rsi("status")
    assert "verdict over the lineage: an improvement was confirmed in generation(s) [4, 5]" in out


def test_a_plateau_reaches_the_last_generation_and_reports_no_improvement(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"stage_accuracy": [0.5] * 7}))
    assert drive(rsi, 6) == [0] * 6 and nxt(rsi) == "run 6 6"
    code, out, _ = rsi("status", "--json")
    st = json.loads(out)
    assert st["verdict"]["status"] == "no_improvement_confirmed" and st["confirmed"] == st["promoted_history"][0]
    assert stage_record(rsi, st["current"])["stage"] == 6  # trained on all the same
    code, out, _ = rsi("status")
    assert "verdict over the lineage: no improvement confirmed in 6 generation(s)" in out


def test_insufficient_evidence_trains_on_and_is_reported_as_not_judged(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"stage_accuracy": DELAYED, "insufficient_evidence": True}))
    assert drive(rsi, 6) == [0] * 6
    code, out, _ = rsi("status", "--json")
    st = json.loads(out)
    assert st["verdict"]["status"] == "undecidable" and stage_record(rsi, st["current"])["stage"] == 6
    assert st["generations"][3]["decisions"]["promote"]["branch"] == "insufficient_evidence"
    reg, lin = lineage_view(rsi)
    try:
        rejected = [e for e in lin.events(Track.a) if e.kind.value == "rejected"]
        assert [e.detail["branch"] for e in rejected] == ["insufficient_evidence"] * 6
    finally:
        reg.close()


def test_a_diverged_generation_leaves_the_tip_where_it_was(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"stage_accuracy": DELAYED, "diverge_gens": [2]}))
    assert drive(rsi, 6) == [0, 0, 2, 0, 0, 0]
    rt, _ = _meta_runtime(rsi)
    try:
        cand1 = pm.resolve_ckpt(rt, "cand:1")
        with pytest.raises(LookupError):
            pm.resolve_ckpt(rt, "cand:2")
        assert pm.resolve_ckpt(rt, "after:2") == cand1
    finally:
        rt.registry.close()
    assert read_manifest(rsi.root, 3).parent_ckpt == cand1  # generation 3 trains from generation 1's candidate
    code, out, _ = rsi("status", "--json")
    assert stage_record(rsi, json.loads(out)["current"])["stage"] == 5  # one generation without a candidate


def test_a_resume_after_build_inherits_once(rsi, monkeypatch):
    """Interrupted after generation 3's BUILD, once as asked (--until BUILD) and once by a crash between
    the BUILD marker and the lineage event: the candidate becomes the training tip exactly once."""
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"stage_accuracy": DELAYED}))
    assert drive(rsi, 3) == [0] * 3
    assert rsi("run", "--gen", "3", "--until", "BUILD")[0] == 0
    original, calls = Lineage.inherit, []

    def crash_once(self, *a, **kw):
        calls.append(a)
        if len(calls) == 1:
            raise RuntimeError("killed after BUILD")
        return original(self, *a, **kw)

    monkeypatch.setattr(Lineage, "inherit", crash_once)
    with pytest.raises(RuntimeError, match="killed after BUILD"):  # the process dies
        rsi("run", "--gen", "3")
    assert rsi("run", "--gen", "3")[0] == 0 and len(calls) == 2
    monkeypatch.setattr(Lineage, "inherit", original)
    assert drive(rsi, 6) == [0, 0]
    reg, lin = lineage_view(rsi)
    try:
        inherited = [e.ckpt_id for e in lin.events(Track.a) if e.kind.value == "inherited"]
    finally:
        reg.close()
    assert len(inherited) == len(set(inherited)) == 6
    code, out, _ = rsi("status", "--json")
    assert stage_record(rsi, json.loads(out)["current"])["stage"] == 6


def test_an_explicit_rollback_is_what_the_next_generation_trains_from(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"stage_accuracy": DELAYED}))
    assert drive(rsi, 3) == [0] * 3
    rt, _ = _meta_runtime(rsi)
    try:
        cand1, cand2 = pm.resolve_ckpt(rt, "cand:1"), pm.resolve_ckpt(rt, "cand:2")
    finally:
        rt.registry.close()
    assert rsi("rollback", "--reason", "drill")[0] == 0
    code, out, _ = rsi("status", "--json")
    assert json.loads(out)["current"] == cand1 != cand2
    assert drive(rsi, 4) == [0]
    m3 = read_manifest(rsi.root, 3)
    assert m3.parent_ckpt == cand1
    rt, _ = _meta_runtime(rsi)
    try:
        assert stage_record(rsi, pm.resolve_ckpt(rt, "cand:3"))["loaded_parent_adapter"] == adapter_of(rsi, cand1)
    finally:
        rt.registry.close()
    # and `adopt` puts the rolled-back candidate back as the tip
    assert rsi("adopt", "--ckpt", cand2, "--reason", "drill")[0] == 0
    code, out, _ = rsi("status", "--json")
    assert json.loads(out)["current"] == cand2


def test_import_chain_copies_a_checkpoint_and_its_ancestors(tmp_path):
    def ck(i, parent):
        return Checkpoint(ckpt_id=f"c{i}", parent_id=parent, track=Track.a, adapter_hash=None if i == 0 else f"{i:064x}",
                          master_hash="m", served_hash="s", strategy_id="x", train_budget_gpu_s=0.0,
                          distill_kind="self")

    a, b = Registry(tmp_path / "a"), Registry(tmp_path / "b")
    src, dst = Lineage(a), Lineage(b)
    src.bootstrap(ck(0, None))
    for i in (1, 2):
        src.register_candidate(ck(i, f"c{i - 1}"), i)
        src.promote(f"c{i}", i, "ok")
    assert dst.import_chain(src, "c1", make_current=True, reason="branched") == ["c0", "c1"]
    assert dst.current(Track.a) == "c1" and dst.best_ancestor("c1") == "c1" and dst.ancestors("c1") == ["c0"]
    assert dst.checkpoint("c1") == src.checkpoint("c1")
    n = len(dst.events())
    assert dst.import_chain(src, "c1", make_current=True) == ["c0", "c1"] and len(dst.events()) == n  # idempotent
    assert dst.import_chain(src, "c2") == ["c0", "c1", "c2"] and dst.current(Track.a) == "c1"
    with pytest.raises(LineageError):
        dst.import_chain(src, "c9")


def test_lineage_config_is_validated(tmp_path):
    cfg, _ = load_config(derive(BASE, tmp_path / "c", ["lineage.sealed_generations=[0, 3, 6]"]))
    assert cfg.lineage.sealed_generations == (0, 3, 6) and cfg.lineage.max_no_candidate == 2
    for bad in ("lineage.sealed_generations=[3, 0]", "lineage.sealed_generations=[0, 1, 2, 3, 4]",
                "lineage.sealed_generations=[-1]", "lineage.max_no_candidate=0", "lineage.pace=fast"):
        with pytest.raises(ConfigError):
            derive(BASE, tmp_path / "bad", [bad])
    # today's shipped files still load to the same result hash and strategy id
    base, strategy = load_config(BASE)
    assert not strategy.meta.enabled and not base.roles.overridden() and base.lineage.sealed_generations == ()
    assert StrategyStore(tmp_path).put(strategy) == strategy.strategy_id


# ----------------------------------------------------------------- host scripts (dry runs)

def sh(*argv, env=None):
    import os
    r = subprocess.run(["bash", *argv], cwd=REPO, capture_output=True, text=True, timeout=120,
                       env={**os.environ, **(env or {})})
    return r.returncode, r.stdout, r.stderr


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse(script):
    assert sh("-n", script)[0] == 0
    if not script.endswith("l2_common.sh"):
        code, out, err = sh(script, "--help")
        assert code == 0 and "Usage:" in out + err


def test_run_lineage_dry_run_sequences_the_driver():
    code, out, err = sh("scripts/run_lineage.sh", "--run", "t1", "--gens", "2", "--urls", "http://h:1/v1",
                        "--train-gpu", "5", "--set", "strategy.meta.enabled=true", "--n-proposals", "300", "--dry-run")
    assert code == 0 and out == ""
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY")]
    gen = "scripts/run_generation.sh --run t1 --urls http://h:1/v1 --train-gpu 5 --set strategy.meta.enabled=true --n-proposals 300"
    assert lines[0] == f"DRY(if the run does not exist yet): {gen} --gen 0 --until ANALYZE"
    want = [f"DRY: {gen} --gen 0", "DRY(if it exits with 3: META planned trials): scripts/run_meta_trials.sh --run t1 "
            "--urls http://h:1/v1 --train-gpu 5 --gen 0", f"DRY(then): {gen} --gen 0", f"DRY: {gen} --gen 1"]
    pos = [lines.index(w) for w in want]
    assert pos == sorted(pos) and not any("--gen 2" in ln for ln in lines)
    sealed = [ln for ln in lines if "rsi.eval.sealed" in ln or "eval_isolation.sh sealed" in ln]
    assert len(sealed) == 3 and all(f"--lineage t1 --milestone G{k}" in ln for k, ln in enumerate(sealed))
    assert all(f"adapter\\ directory\\ of\\ gen:{k}\\,\\ what\\ {k}\\ generations\\ trained" in ln
               for k, ln in enumerate(sealed))  # M_K: what K generations trained (shell-quoted in the dry run)
    assert sum("rsi.cli" in ln and ln.endswith(" next") for ln in lines) == 2
    code, _, err = sh("scripts/run_lineage.sh", "--run", "t1", "--gens", "2", "--no-sealed", "--dry-run")
    assert code == 0 and "sealed" not in err
    for bad in (["--run", "t1"], ["--run", "a/b", "--gens", "1"], ["--run", "t", "--gens", "1", "--gen", "3"],
                ["--run", "t", "--gens", "0"]):
        assert sh("scripts/run_lineage.sh", *bad, "--dry-run")[0] == 64


def test_run_meta_trials_dry_run():
    code, out, err = sh("scripts/run_meta_trials.sh", "--run", "t1", "--gen", "3", "--urls", "http://h:1/v1", "--dry-run")
    assert code == 0
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert [("rsi.pipeline.meta" in ln, ln.split(" --gen 3")[0].rsplit(" ", 1)[-1]) for ln in lines if "meta " in ln + " "][0][0]
    assert " trials --gen 3" in lines[0] and " prepare --gen 3 --trial " in lines[1] and " collect --gen 3 --trial " in lines[3]
    assert "scripts/run_generation.sh --gen 0 --until BUILD --train-gpu 0 --urls http://h:1/v1 --run t1.meta-g0003-" in lines[2]
    assert "--config /data/pipeline/t1/meta/gen_0003/trials/" in lines[2] and "RSI_CKPT_DIR=/data/ckpt/pipeline/t1 " in lines[0]
    assert sh("scripts/run_meta_trials.sh", "--run", "t1", "--dry-run")[0] == 64


def test_l2_drivers_dry_run():
    code, _, err = sh("scripts/experiments/l2_self_gain.sh", "--run", "t1", "--gens", "0 2", "--budget-gpu-s", "100", "--dry-run")
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and len(lines) == 1 + 2 * 3 + 4
    # the plan is recorded before any sub-run starts
    assert "rsi.eval.l2 plan --dir /data/pipeline/t1/l2 --measure l2a --gens 0\\ 2 --seeds 1 --controls '' --depth 1" in lines[0]
    assert "branch --to-run t1.l2a-g2-s0 --current gen:2 --strategy gen:2 --budget-gpu-s 100" in lines[4]
    assert "scripts/run_generation.sh --gen 0 --run t1.l2a-g2-s0 --config /data/pipeline/t1.l2a-g2-s0/branch/base.yaml --until BUILD" in lines[5]
    # what the sub-run's generation started from, and its candidate (the training tip once it is built)
    assert "eval --model before=gen:0 --model after=cand:0 --split gate --seed 20261207" in lines[6]
    assert "--out-dir /data/pipeline/t1/l2/l2a/g2/s0" in lines[6]
    # once every sub-run is trained: an isolated run's eval box evaluates every model (request, box, fetch;
    # `request` exits 0 and nothing more happens for a run that evaluates on the training side), then the report
    assert "rsi.eval.l2 request --run-root /data/pipeline/t1 --measure l2a" in lines[7]
    assert "--profile evalbox run" in lines[8]
    assert "evalbox python -m rsi.eval.l2 box --request /data/pipeline/t1/l2/box/request-l2a.json" in lines[8]
    assert "rsi.eval.l2 fetch --request /data/pipeline/t1/l2/box/request-l2a.json" in lines[9]
    assert "rsi.eval.l2 report --run-root /data/pipeline/t1" in lines[10]
    code, _, err = sh("scripts/experiments/l2_self_gain.sh", "--run", "t1", "--gens", "0", "--dry-run", "--accept-config")
    assert code == 0 and "box --request /data/pipeline/t1/l2/box/request-l2a.json --accept-config" in err

    code, _, err = sh("scripts/experiments/l2_improver.sh", "--run", "t1", "--gens", "3", "--seeds", "2", "--max-mult", "1", "--dry-run")
    text = "\n".join(ln for ln in err.splitlines() if ln.startswith("DRY:"))
    assert code == 0
    assert "branch --to-run t1.l2b-g3-s1-imp --current base --role proposer=gen:3 --role teacher=gen:3 --strategy gen:0" in text
    assert "scripts/run_generation.sh --gen 1 --run t1.l2b-g3-s1-imp" in text  # training seed 1 = generation 1 of a fresh sub-run
    assert "branch --to-run t1.l2b-g3-s1-ctl1 --current base --strategy gen:0 --search-mult 1" in text
    assert "--run t1.l2b-g3-s1-ctl1 --config /data/pipeline/t1.l2b-g3-s1-ctl1/branch/base.yaml --until SELECT" in text
    assert "match --target-root /data/pipeline/t1.l2b-g3-s1-imp --pool-root /data/pipeline/t1.l2b-g3-s1-ctl1 --gen 1" in text
    assert "train python -m rsi.pipeline.meta" in text and "train-fixed --examples /data/pipeline/t1.l2b-g3-s1-ctl1/fixed/matched.jsonl --gen 1" in text
    assert "build-fixed --gen 1" in text and "eval --model control=cand:1" in text and "--model base=gen:1 --model improver=cand:1" in text
    assert "rsi.eval.l2 plan --dir /data/pipeline/t1/l2 --measure l2b --gens 3 --seeds 2" in text
    # I(6): generation 6 of a six-generation lineage is resolved from the lineage (rsi.pipeline.meta.resolve_ckpt)
    code, _, err = sh("scripts/experiments/l2_improver.sh", "--run", "t1", "--seeds", "1", "--max-mult", "1", "--dry-run")
    assert code == 0 and "--role proposer=gen:6 --role teacher=gen:6" in err

    code, _, err = sh("scripts/experiments/l2_branch.sh", "--run", "t1", "--gens", "0 4", "--seeds", "1", "--dry-run")
    text = "\n".join(ln for ln in err.splitlines() if ln.startswith("DRY:"))
    assert code == 0 and text.count("scripts/run_generation.sh") == 6
    # branch point 0 is recorded as a same-condition control, 4 as a judged branch point
    assert "rsi.eval.l2 plan --dir /data/pipeline/t1/l2 --measure l2c --gens 4 --seeds 1 --controls 0" in text
    assert "branch --to-run t1.l2c-g4-s0-evolved --current gen:4 --strategy gen:4 --charge-meta-of 3 --charge-over 1 --budget-gpu-s 90000" in text
    assert "branch --to-run t1.l2c-g0-s0-evolved --current gen:0 --strategy gen:0 --budget-gpu-s 90000" in text
    assert "branch --to-run t1.l2c-g4-s0-random --current gen:4 --strategy random:4" in text
    assert "eval --model gen0=current" in text and "--out-dir /data/pipeline/t1/l2/l2c/g4/s0" in text
    # M_g itself on the same items (what the sub-run's generation 0 started from): each strategy's improvement
    (start,) = [ln for ln in text.splitlines() if "eval --model start=gen:0" in ln and "/l2c/g4" in ln]
    assert "--split gate --seed 20261209" in start and start.endswith("--out-dir /data/pipeline/t1/l2/l2c/g4")
    assert "-e RSI_CKPT_DIR=/data/ckpt/pipeline/t1.l2c-g4-s0-gen0 " in start
    assert "rsi.eval.l2 box --request /data/pipeline/t1/l2/box/request-l2c.json" in text
    assert "same-condition control" in err
    assert sh("scripts/experiments/l2_branch.sh", "--run", "t1", "--gens", "x", "--dry-run")[0] == 64
    # by default the six branch points after a strategy update, g = 1 .. 6, two seeds; the evolved arm of
    # g is the strategy META of g-1 chose, and META of g-1 is charged to it
    code, _, err = sh("scripts/experiments/l2_branch.sh", "--run", "t1", "--dry-run")
    text = "\n".join(ln for ln in err.splitlines() if ln.startswith("DRY:"))
    assert code == 0 and text.count("scripts/run_generation.sh") == 6 * 2 * 3
    assert "--measure l2c --gens 1\\ 2\\ 3\\ 4\\ 5\\ 6 --seeds 2 --controls ''" in text and "l2c-g0-" not in text
    assert "branch --to-run t1.l2c-g6-s1-evolved --current gen:6 --strategy gen:6 --charge-meta-of 5" in text
    assert "branch --to-run t1.l2c-g1-s0-evolved --current gen:1 --strategy gen:1 --charge-meta-of 0" in text
    # --depth 3: every arm a line of three generations from M_g with its strategy kept, seed s on generations
    # 3s .. 3s+2 of its sub-run; the models of depth 1 and 2 are stored apart, the arm itself is depth 3
    code, _, err = sh("scripts/experiments/l2_branch.sh", "--run", "t1", "--gens", "2", "--seeds", "2", "--depth", "3",
                      "--dry-run")
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    text = "\n".join(lines)
    assert code == 0 and text.count("scripts/run_generation.sh") == 2 * 3 * 3
    assert "--measure l2c --gens 2 --seeds 2 --controls '' --depth 3" in text
    assert "--strategy gen:2 --charge-meta-of 1 --charge-over 3" in text
    sub = [ln for ln in lines if "t1.l2c-g2-s1-evolved" in ln]
    assert [ln.split("--gen ")[1].split()[0] for ln in sub if "run_generation.sh" in ln] == ["3", "4", "5"]
    assert [ln.split("--model ")[1].split()[0] for ln in sub if " eval --model" in ln] == \
        ["evolved_d1=current", "evolved_d2=current", "evolved=current"]
    for bad in (["--depth", "0"], ["--depth", "x"]):
        assert sh("scripts/experiments/l2_branch.sh", "--run", "t1", *bad, "--dry-run")[0] == 64
    assert sh("scripts/experiments/l2_self_gain.sh", "--run", "t1", "--gens", "0", "--depth", "2", "--dry-run")[0] == 64


def test_run_experiment_dry_run():
    # E9 is formal: without evaluation replicas of its own it is refused before anything is printed or run
    code, out, err = sh("scripts/run_experiment.sh", "E9", "--dry-run",
                        env={"RSI_REPLICA_URLS": "", "RSI_EVAL_REPLICA_URLS": ""})
    assert code != 0 and "is formal" in err and "no evaluation replicas" in err and "DRY" not in err
    code, out, err = sh("scripts/run_experiment.sh", "E9", "--dry-run",
                        env={"RSI_REPLICA_URLS": "", "RSI_EVAL_REPLICA_URLS": "http://e:9/v1"})
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and len(lines) == 6
    assert lines[0] == "DRY: scripts/eval_isolation.sh probe"  # the eval box is locked, or nothing starts
    # and the evaluation servers are other server instances than the training side's (rsi.serve.identity)
    assert lines[1].startswith("DRY: scripts/eval_isolation.sh replicas --eval http://e:9/v1 --train ")
    assert lines[2].startswith("DRY: scripts/run_lineage.sh --run E9-evolving --gens 6 --set eval.isolation.enabled=true "
                               "--set strategy.meta.enabled=true")
    assert "eval.isolation.replica_urls=" in lines[2] and "http://e:9/v1" in lines[2] and "http://e:9/v1" in lines[3]
    assert lines[4].startswith("DRY: scripts/experiments/l2_branch.sh --run E9-evolving --gens 1\\ 2\\ 3\\ 4\\ 5\\ 6")
    assert "replica_urls" not in lines[4]  # the host arm runs no gate
    # last: the final models of both lineages and M0 on one common item set (the multi-generation effect)
    assert lines[5] == "DRY: scripts/experiments/common_eval.sh E9"
    # E2 is formal as well (its conclusion is the common evaluation of its arms): lock check, arms in the box
    code, out, err = sh("scripts/run_experiment.sh", "E2", "--arm", "n1000", "--seeds", "2", "--dry-run",
                        env={"RSI_REPLICA_URLS": "", "RSI_EVAL_REPLICA_URLS": "http://e:9/v1"})
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and len(lines) == 4 and lines[0] == "DRY: scripts/eval_isolation.sh probe"
    assert lines[1].startswith("DRY: scripts/eval_isolation.sh replicas --eval http://e:9/v1")
    for s, line in zip((0, 1), lines[2:]):
        assert line.startswith(f"DRY: scripts/run_generation.sh --gen {s} --run E2-n1000-s{s} --set "
                               "eval.isolation.enabled=true --set strategy.curriculum.n_tasks=1000 "
                               "--set strategy.select.min_experiences=125 --set eval.isolation.replica_urls=")
    code, out, err = sh("scripts/run_experiment.sh", "E2", "--dry-run",
                        env={"RSI_REPLICA_URLS": "", "RSI_EVAL_REPLICA_URLS": "http://e:9/v1"})
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and lines[-1] == "DRY: scripts/experiments/common_eval.sh E2"  # last: the common evaluation
    # E8 ends with its end point: the lineage's final model, the single-generation control and the base model
    code, out, err = sh("scripts/run_experiment.sh", "E8", "--dry-run",
                        env={"RSI_REPLICA_URLS": "", "RSI_EVAL_REPLICA_URLS": "http://e:9/v1"})
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and lines[-1] == "DRY: scripts/experiments/common_eval.sh E8"
    assert lines[1].startswith("DRY: scripts/eval_isolation.sh replicas --eval http://e:9/v1")
    code, out, err = sh("scripts/run_experiment.sh", "E0", "--arm", "effort-0.7", "--seeds", "1", "--dry-run",
                        env={"RSI_REPLICA_URLS": "http://h:1/v1"})
    assert code == 0 and "run --rm -T -e RSI_REPLICA_URLS=http://h:1/v1 dev python scripts/run_eval.py --base http://h:1/v1" in err
    code, out, err = sh("scripts/run_experiment.sh", "E3", "--arm", "opsd-jsd", "--dry-run",
                        env={"RSI_REPLICA_URLS": "", "RSI_EVAL_REPLICA_URLS": "http://e:9/v1"})
    assert code == 0 and "strategy.train.params.opsd" in err
    code, out, err = sh("scripts/run_experiment.sh", "E3", "--list")
    assert code == 0 and "hypothesis:" in out and "NOT RUNNABLE YET" not in out
    assert sh("scripts/run_experiment.sh", "--dry-run")[0] == 64
    assert yaml.safe_load((REPO / "configs" / "experiments" / "E9.yaml").read_text())["driver"] == "lineage"
