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


def test_next_stops_after_four_consecutive_rejections(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"promote": False}))
    for g in range(3):
        assert rsi("run", "--gen", str(g))[0] == 0 and nxt(rsi) == f"run {g + 1} {g + 1}"
    # the third rejection forced META, which came back with another strategy
    assert read_manifest(rsi.root, 3) is None
    code, out, _ = rsi("run", "--gen", "3")
    assert code == 2 and "stopped" in out and read_manifest(rsi.root, 3).strategy_source == "meta:gen2"
    assert nxt(rsi) == "stopped 3 4"
    code, out, _ = rsi("status")
    assert "next: stopped generation 3" in out and "decision: REJECTED" in out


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
    assert code == 0 and len(lines) == 2 * 3 + 1
    assert "branch --to-run t1.l2a-g2-s0 --current gen:2 --strategy gen:2 --budget-gpu-s 100" in lines[3]
    assert "scripts/run_generation.sh --gen 0 --run t1.l2a-g2-s0 --config /data/pipeline/t1.l2a-g2-s0/branch/base.yaml --until BUILD" in lines[4]
    assert "eval --model before=current --model after=candidate --split gate --seed 20261207" in lines[5]
    assert "--out-dir /data/pipeline/t1/l2/l2a/g2/s0" in lines[5] and "rsi.eval.l2 report --run-root /data/pipeline/t1" in lines[6]

    code, _, err = sh("scripts/experiments/l2_improver.sh", "--run", "t1", "--gens", "3", "--seeds", "2", "--max-mult", "1", "--dry-run")
    text = "\n".join(ln for ln in err.splitlines() if ln.startswith("DRY:"))
    assert code == 0
    assert "branch --to-run t1.l2b-g3-s1-imp --current base --role proposer=gen:3 --role teacher=gen:3 --strategy gen:0" in text
    assert "scripts/run_generation.sh --gen 1 --run t1.l2b-g3-s1-imp" in text  # training seed 1 = generation 1 of a fresh sub-run
    assert "branch --to-run t1.l2b-g3-s1-ctl1 --current base --strategy gen:0 --search-mult 1" in text
    assert "--run t1.l2b-g3-s1-ctl1 --config /data/pipeline/t1.l2b-g3-s1-ctl1/branch/base.yaml --until SELECT" in text
    assert "match --target-root /data/pipeline/t1.l2b-g3-s1-imp --pool-root /data/pipeline/t1.l2b-g3-s1-ctl1 --gen 1" in text
    assert "train python -m rsi.pipeline.meta" in text and "train-fixed --examples /data/pipeline/t1.l2b-g3-s1-ctl1/fixed/matched.jsonl --gen 1" in text
    assert "build-fixed --gen 1" in text and "eval --model control=cand:1" in text and "--model base=current --model improver=candidate" in text

    code, _, err = sh("scripts/experiments/l2_branch.sh", "--run", "t1", "--gens", "0 4", "--seeds", "1", "--dry-run")
    text = "\n".join(ln for ln in err.splitlines() if ln.startswith("DRY:"))
    assert code == 0 and text.count("scripts/run_generation.sh") == 6
    assert "branch --to-run t1.l2c-g4-s0-evolved --current gen:4 --strategy gen:4 --charge-meta-of 3 --budget-gpu-s 90000" in text
    assert "branch --to-run t1.l2c-g0-s0-evolved --current gen:0 --strategy gen:0 --budget-gpu-s 90000" in text
    assert "branch --to-run t1.l2c-g4-s0-random --current gen:4 --strategy random:4" in text
    assert "eval --model gen0=candidate" in text and "--out-dir /data/pipeline/t1/l2/l2c/g4/s0" in text
    assert sh("scripts/experiments/l2_branch.sh", "--run", "t1", "--gens", "x", "--dry-run")[0] == 64


def test_run_experiment_dry_run():
    code, out, err = sh("scripts/run_experiment.sh", "E9", "--dry-run", env={"RSI_REPLICA_URLS": ""})
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and len(lines) == 3
    assert lines[0].startswith("DRY: scripts/run_lineage.sh --run E9-evolving --gens 6 --set strategy.meta.enabled=true")
    assert lines[2].startswith("DRY: scripts/experiments/l2_branch.sh --run E9-evolving")
    code, out, err = sh("scripts/run_experiment.sh", "E2", "--arm", "n1000", "--seeds", "2", "--dry-run")
    lines = [ln for ln in err.splitlines() if ln.startswith("DRY:")]
    assert code == 0 and lines == [
        f"DRY: scripts/run_generation.sh --gen {s} --run E2-n1000-s{s} --set strategy.curriculum.n_tasks=1000 "
        "--set strategy.select.min_experiences=125" for s in (0, 1)]
    code, out, err = sh("scripts/run_experiment.sh", "E0", "--arm", "effort-0.7", "--seeds", "1", "--dry-run",
                        env={"RSI_REPLICA_URLS": "http://h:1/v1"})
    assert code == 0 and "run --rm -T -e RSI_REPLICA_URLS=http://h:1/v1 dev python scripts/run_eval.py --base http://h:1/v1" in err
    code, out, err = sh("scripts/run_experiment.sh", "E3", "--arm", "opsd-jsd", "--dry-run")
    assert code == 0 and "strategy.train.params.opsd" in err
    code, out, err = sh("scripts/run_experiment.sh", "E3", "--list")
    assert code == 0 and "hypothesis:" in out and "NOT RUNNABLE YET" not in out
    assert sh("scripts/run_experiment.sh", "--dry-run")[0] == 64
    assert yaml.safe_load((REPO / "configs" / "experiments" / "E9.yaml").read_text())["driver"] == "lineage"
