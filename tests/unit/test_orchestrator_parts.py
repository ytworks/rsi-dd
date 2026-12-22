"""Lineage, budget accounting, configuration and the CLI."""
import json
from pathlib import Path

import pytest

from rsi import cli
from rsi.orchestrator.budget import Allotment, BudgetExceeded, BudgetLedger, GenerationBudget, Usage
from rsi.orchestrator.config import ConfigError, StrategyStore, load_config, load_strategy
from rsi.orchestrator.generation import Lineage, LineageError, LineageEvent
from rsi.store.registry import Registry
from rsi.store.schemas import Checkpoint, CkptStatus, Track

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------- lineage

def ckpt(i, parent=None, track=Track.a):
    return Checkpoint(ckpt_id=f"ck{i}", parent_id=parent, track=track, adapter_hash=f"a{i}", master_hash=f"m{i}",
                      served_hash=f"s{i}", strategy_id="st", train_budget_gpu_s=1.0, distill_kind="self")


@pytest.fixture
def lin(tmp_path):
    with Registry(tmp_path) as reg:
        lineage = Lineage(reg)
        lineage.bootstrap(ckpt(0))
        yield lineage


def test_lineage_promote_and_reject(lin):
    assert lin.current(Track.a) == "ck0" and lin.status("ck0") == CkptStatus.promoted
    assert lin.current(Track.b) is None and lin.status("nope") is None
    assert lin.register_candidate(ckpt(1, "ck0"), gen=1) is True
    assert lin.register_candidate(ckpt(1, "ck0"), gen=1) is False  # idempotent
    assert lin.status("ck1") == CkptStatus.candidate and lin.current(Track.a) == "ck0"
    lin.reject("ck1", 1, "gate failed")
    lin.reject("ck1", 1, "gate failed")  # idempotent
    assert lin.status("ck1") == CkptStatus.rejected and lin.current(Track.a) == "ck0"
    with pytest.raises(LineageError, match="rejected, not a candidate"):
        lin.promote("ck1", 1, "no")

    lin.register_candidate(ckpt(2, "ck0"), gen=2)
    lin.promote("ck2", 2, "main condition met")
    lin.promote("ck2", 2, "main condition met")
    assert lin.current(Track.a) == "ck2" and lin.promoted_history(Track.a) == ["ck0", "ck2"]
    assert lin.parent("ck2") == "ck0" and lin.ancestors("ck2") == ["ck0"]
    assert lin.checkpoint("ck2").status == CkptStatus.candidate  # stored record is untouched
    evs = lin.events()
    assert [e.seq for e in evs] == list(range(len(evs)))
    assert [(e.kind.value, e.ckpt_id) for e in evs] == [
        ("registered", "ck0"), ("promoted", "ck0"), ("registered", "ck1"), ("rejected", "ck1"),
        ("registered", "ck2"), ("promoted", "ck2")]
    assert evs[-1].current_before == "ck0" and evs[-1].current_after == "ck2"
    with pytest.raises(LineageError):
        lin.promote("unknown", 3, "x")
    with pytest.raises(LineageError):
        lin.register_candidate(ckpt(9).model_copy(update={"status": CkptStatus.promoted}), gen=3)


def test_lineage_rollback_records_why(lin):
    with pytest.raises(LineageError, match="no earlier checkpoint"):
        lin.rollback(Track.a, "nothing to go back to")
    lin.register_candidate(ckpt(1, "ck0"), gen=1)
    lin.promote("ck1", 1, "ok")
    lin.register_candidate(ckpt(2, "ck1"), gen=2)
    lin.promote("ck2", 2, "ok")
    with pytest.raises(LineageError, match="reason"):
        lin.rollback(Track.a, "  ")
    assert lin.rollback(Track.a, "sealed eval regressed") == "ck1"
    assert lin.current(Track.a) == "ck1" and lin.status("ck2") == CkptStatus.rolled_back
    last = lin.events()[-1]
    assert (last.kind.value, last.ckpt_id, last.reason) == ("rolled_back", "ck2", "sealed eval regressed")
    assert (last.current_before, last.current_after, last.gen) == ("ck2", "ck1", 2)
    assert lin.rollback(Track.a, "again") == "ck0"
    assert lin.promoted_history(Track.a) == ["ck0"]
    # the line continues from the restored checkpoint
    lin.register_candidate(ckpt(3, "ck0"), gen=3)
    lin.promote("ck3", 3, "ok")
    assert lin.promoted_history(Track.a) == ["ck0", "ck3"]


def test_lineage_best_ancestor_and_rejection_count(lin):
    lin.register_candidate(ckpt(1, "ck0"), gen=1)
    lin.promote("ck1", 1, "ok", branch="main")
    lin.register_candidate(ckpt(2, "ck1"), gen=2)
    lin.promote("ck2", 2, "fewer tokens", branch="efficiency")
    lin.register_candidate(ckpt(3, "ck2"), gen=3)
    lin.promote("ck3", 3, "fewer tokens", branch="efficiency")
    assert lin.best_ancestor("ck3") == "ck1"  # efficiency promotions do not move the accuracy anchor
    assert lin.best_ancestor("ck1") == "ck1" and lin.best_ancestor("ck0") == "ck0"
    for g in (4, 5):
        lin.register_candidate(ckpt(g, "ck3"), gen=g)
        lin.reject(f"ck{g}", g, "no")
    assert lin.consecutive_rejections(Track.a) == 2
    assert lin.consecutive_rejections(Track.a, before_gen=5) == 1
    assert lin.consecutive_rejections(Track.a, before_gen=4) == 0
    assert lin.consecutive_rejections(Track.b) == 0


def test_the_training_tip_follows_built_candidates_and_the_verdicts_are_kept_apart(lin):
    """Review of 2026-12-07: training goes on from the last built candidate whatever the gate says; the
    verdict and the best confirmed checkpoint are records; only confirmed main-branch checkpoints anchor."""
    for g in (1, 2, 3):
        lin.register_candidate(ckpt(g, f"ck{g - 1}"), gen=g)
        lin.inherit(f"ck{g}", g, "built")
        lin.inherit(f"ck{g}", g, "built")  # idempotent: a resume inherits once
    lin.reject("ck1", 1, "flat")
    lin.promote("ck2", 2, "better")
    lin.reject("ck3", 3, "worse")
    assert lin.current(Track.a) == "ck3" and lin.tip_history(Track.a) == ["ck0", "ck1", "ck2", "ck3"]
    assert lin.confirmed(Track.a) == "ck2" and lin.status("ck3") == CkptStatus.rejected
    assert lin.best_ancestor("ck3") == "ck2" and lin.best_ancestor("ck1") == "ck0"  # never an unconfirmed tip
    assert lin.current_after(Track.a, 1) == "ck1" and lin.current_after(Track.a, 2) == "ck2"
    assert sum(e.kind.value == "inherited" for e in lin.events()) == 3
    # an operator rolls the tip back, and can adopt a checkpoint explicitly
    assert lin.rollback(Track.a, "drifted") == "ck2" and lin.current(Track.a) == "ck2"
    lin.adopt("ck1", "go on from generation 1")
    assert lin.current(Track.a) == "ck1"
    with pytest.raises(LineageError, match="reason"):
        lin.adopt("ck2", " ")
    with pytest.raises(LineageError, match="unknown checkpoint"):
        lin.inherit("nope", 4, "x")


def test_lineage_survives_reopen(tmp_path):
    with Registry(tmp_path) as reg:
        lineage = Lineage(reg)
        lineage.bootstrap(ckpt(0))
        lineage.bootstrap(ckpt(0))
        lineage.register_candidate(ckpt(1, "ck0"), gen=1)
        lineage.promote("ck1", 1, "ok")
    with Registry(tmp_path) as reg:
        assert Lineage(reg).current(Track.a) == "ck1"
        assert len(list(reg.iter_records(LineageEvent))) == 4


# -------------------------------------------------------------------- budget

def test_stage_budget_refuses_what_would_exceed(tmp_path):
    ledger = BudgetLedger(tmp_path / "b.jsonl")
    gb = GenerationBudget(Allotment(gpu_s=100, tokens=None), {"TRAIN": Allotment(gpu_s=10, tokens=500)}, ledger)
    b = gb.open("TRAIN", "h1")
    b.charge(gpu_s=6, tokens=500)
    assert b.remaining() == Allotment(gpu_s=4, tokens=0)
    with pytest.raises(BudgetExceeded) as e:
        b.charge(gpu_s=4.5)
    assert (e.value.scope, e.value.resource, e.value.limit, e.value.spent) == ("stage TRAIN", "gpu_s", 10, 6)
    with pytest.raises(BudgetExceeded):
        b.check(tokens=1)
    b.charge(gpu_s=4)  # exactly the limit is allowed
    assert b.spent == Usage(10, 500) and ledger.total() == Usage(10, 500)  # refused charges are not recorded
    with pytest.raises(ValueError):
        b.charge(gpu_s=-1)
    assert gb.open("TRAIN", "h2").remaining().gpu_s == 10  # a new execution gets a fresh stage allotment
    assert gb.open("EVAL", "h3").remaining() == Allotment(gpu_s=90, tokens=None)  # no stage limit configured


def test_generation_budget_spans_stages_and_crashes(tmp_path):
    ledger = BudgetLedger(tmp_path / "b.jsonl")
    gb = GenerationBudget(Allotment(gpu_s=10), {}, ledger)
    gb.open("A", "1").charge(gpu_s=4)
    gb.open("B", "2").charge(gpu_s=4)
    with open(ledger.path, "a") as f:
        f.write('{"ts": 1, "state": "B", "gpu')  # a torn last line is ignored
    gb2 = GenerationBudget(Allotment(gpu_s=10), {}, BudgetLedger(ledger.path))  # after a restart
    c = gb2.open("C", "3")
    with pytest.raises(BudgetExceeded) as e:
        c.charge(gpu_s=3)
    assert e.value.scope == "generation" and e.value.spent == 8
    c.charge(gpu_s=2)
    assert ledger.by_state() == {"A": Usage(4, 0), "B": Usage(4, 0), "C": Usage(2, 0)}
    with pytest.raises(BudgetExceeded):
        gb2.open("D", "4")  # nothing left: the stage is not even started


# -------------------------------------------------------------------- config

def test_shipped_config_loads():
    cfg, strategy = load_config(REPO / "configs" / "base.yaml")
    std = cfg.inference.standard.to_inference_config()
    assert std.reasoning_effort == 0.7 and std.n_samples == 1 and std.max_tokens > 0
    assert len(cfg.replicas.urls) == 4 and cfg.gate.seeds_per_item == 3 and cfg.track == Track.a
    assert cfg.promotion.resolve().efficiency_token_reduction == 0.10
    assert cfg.budgets.generation.gpu_s > 0 and cfg.stage_set == "real"
    assert strategy.student.n_attempts == 8 and len(strategy.strategy_id) == 16


def _write(tmp_path, mutate=None, strategy_mutate=None):
    import yaml

    base = yaml.safe_load((REPO / "configs" / "base.yaml").read_text())
    strat = yaml.safe_load((REPO / "configs" / "strategy" / "default.yaml").read_text())
    (mutate or (lambda d: None))(base)
    (strategy_mutate or (lambda d: None))(strat)
    (tmp_path / "strategy").mkdir(exist_ok=True)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "strategy" / "default.yaml").write_text(yaml.safe_dump(strat))
    return tmp_path / "base.yaml"


@pytest.mark.parametrize("mutate, where", [
    (lambda d: d.update(colour="red"), "colour"),
    (lambda d: d["gate"].update(extra=1), "gate.extra"),
    (lambda d: d["inference"]["standard"].update(temperature=0.2), "inference.standard.temperature"),
    (lambda d: d["budgets"]["stages"].update(DEPLOY={"gpu_s": 1}), "budgets.stages.DEPLOY"),
    (lambda d: d["budgets"]["generation"].update(gpu_s=-1), "budgets.generation.gpu_s"),
    (lambda d: d["inference"]["standard"].update(reasoning_effort="extreme"), "reasoning_effort"),
    (lambda d: d["inference"]["standard"].update(reasoning_effort=1.5), "reasoning_effort"),
    (lambda d: d["replicas"].update(urls=[]), "replicas.urls"),
    (lambda d: d["replicas"].update(urls=["ftp://x"]), "replicas.urls"),
    (lambda d: d["gate"].update(seeds_per_item=0), "gate.seeds_per_item"),
    (lambda d: d.pop("base_model"), "base_model"),
    (lambda d: d.update(track="C"), "track"),
    (lambda d: d["promotion"].update(config="os:system"), "promotion.config"),
    (lambda d: d["promotion"].update(thresholds={"main_margin": -1}), "promotion.thresholds"),
])
def test_config_is_validated_strictly(tmp_path, mutate, where):
    with pytest.raises(ConfigError, match=where):
        load_config(_write(tmp_path, mutate))


def test_config_other_errors(tmp_path):
    with pytest.raises(ConfigError, match="not a PromotionConfig"):
        load_config(_write(tmp_path, lambda d: d["promotion"].update(config="rsi.eval.promote:decide")))
    with pytest.raises(ConfigError, match="curriculum.colour"):
        load_config(_write(tmp_path, strategy_mutate=lambda d: d["curriculum"].update(colour=1)))
    with pytest.raises(ConfigError, match="teacher"):
        load_config(_write(tmp_path, strategy_mutate=lambda d: d.pop("teacher")))
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.yaml")
    (tmp_path / "list.yaml").write_text("- 1\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_strategy(tmp_path / "list.yaml")
    cfg, _ = load_config(_write(tmp_path, lambda d: d["inference"]["standard"].update(reasoning_effort=0.2)),
                         data_root_override="/x", stage_set="fake")
    assert cfg.inference.standard.to_inference_config().reasoning_effort == 0.2
    assert str(cfg.root()) == "/x" and cfg.stage_set == "fake"


def test_result_hash_ignores_budgets_and_urls(tmp_path):
    a, _ = load_config(_write(tmp_path))
    b, _ = load_config(_write(tmp_path, lambda d: (d["budgets"]["generation"].update(gpu_s=1),
                                                   d["replicas"].update(urls=["http://h/v1"]))))
    c, _ = load_config(_write(tmp_path, lambda d: d["gate"].update(seeds_per_item=5)))
    assert a.result_hash() == b.result_hash() != c.result_hash()


def test_strategy_store_roundtrip(tmp_path):
    _, spec = load_config(REPO / "configs" / "base.yaml")
    store = StrategyStore(tmp_path)
    sid = store.put(spec)
    assert store.put(spec) == sid == spec.strategy_id and store.has(sid) and store.get(sid) == spec
    with pytest.raises(KeyError):
        store.get("0" * 16)
    (store.dir / f"{'0' * 16}.json").write_text((store.dir / f"{sid}.json").read_text())
    with pytest.raises(ConfigError):
        store.get("0" * 16)


# ----------------------------------------------------------------------- CLI

@pytest.fixture
def rsi(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RSI_CODE_VERSION", "test")
    monkeypatch.delenv("RSI_FAKE_SCRIPT", raising=False)
    conf = _write(tmp_path, lambda d: d.update(budgets={}))

    def call(*argv, stages="fake"):
        code = cli.main(["--config", str(conf), "--data-root", str(tmp_path / "data"), "--stages", stages, *argv])
        out = capsys.readouterr()
        return code, out.out, out.err

    return call


def test_cli_run_status_replay_rollback(rsi, monkeypatch):
    code, out, _ = rsi("resume", "--gen", "0")
    assert code == 1
    code, out, _ = rsi("run", "--gen", "0", "--until", "VERIFY")
    assert code == 0 and "generation 0: paused" in out and "executed 5" in out
    code, out, _ = rsi("resume", "--gen", "0")
    assert code == 0 and "generation 0: promoted" in out and "executed 6" in out and "skipped 5" in out
    code, out, _ = rsi("run", "--gen", "0")
    assert code == 0 and "executed 0" in out

    code, out, _ = rsi("status", "--json")
    st = json.loads(out)
    (g,) = st["generations"]
    assert st["current"] == st["promoted_history"][-1] == st["tip_history"][-1] and len(st["promoted_history"]) == 2
    assert [r["done"] for r in g["states"]] == [1] * 11 and g["last_run"]["status"] == "promoted"
    assert g["spent"] == {"gpu_s": 11.0, "tokens": 1100}
    assert [e["kind"] for e in st["lineage"]] == ["registered", "promoted", "registered", "inherited", "promoted"]
    code, out, _ = rsi("status")
    assert code == 0 and "generation 0: promoted" in out and "PROMOTE" in out and "training tip" in out

    code, out, _ = rsi("replay", "--gen", "0", "--state", "EVAL")
    assert code == 0 and "EVAL" in out and "MATCH" in out and "MISMATCH" not in out
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"valid_rate": 0.3}))
    code, out, _ = rsi("replay", "--gen", "0", "--state", "PROPOSE")
    assert code == 2 and "MISMATCH" in out and "n_valid" in out
    code, _, err = rsi("replay", "--gen", "7", "--state", "PROPOSE")
    assert code == 1 and "never started" in err

    code, out, _ = rsi("rollback", "--reason", "regression found later")
    assert code == 0 and st["promoted_history"][0] in out
    code, out, _ = rsi("status", "--json")
    after = json.loads(out)
    assert after["current"] == st["promoted_history"][0]
    assert after["lineage"][-1]["kind"] == "rolled_back" and after["lineage"][-1]["reason"] == "regression found later"
    code, _, err = rsi("rollback", "--reason", "again")
    assert code == 1 and "no earlier checkpoint" in err


def test_cli_non_ok_outcomes(rsi, monkeypatch):
    monkeypatch.setenv("RSI_FAKE_SCRIPT", json.dumps({"selected_per_round": [0]}))
    code, out, _ = rsi("run", "--gen", "0")
    assert code == 2 and "insufficient_experiences" in out
    code, _, err = rsi("run", "--gen", "1", stages="nope")
    assert code == 1 and "unknown stage set" in err
    monkeypatch.setenv("RSI_CODE_VERSION", "changed")
    monkeypatch.delenv("RSI_FAKE_SCRIPT")
    code, _, err = rsi("run", "--gen", "0")
    assert code == 1 and "--allow-drift" in err
    with pytest.raises(SystemExit):
        rsi("run", "--gen", "0", "--until", "DEPLOY")
