"""The experiment's GPU ledger (rsi/orchestrator/ledger.py) and the roll-ups of GPU time.

Review 4810811490: `budget_gpu_hours` of an experiment was displayed but not enforced over its arms,
seeds and common evaluation - every run had its own generation limit and the common evaluation was
outside any ledger. Now every entry has a reservation before anything starts, the balance is checked
before each command, and spending is read from where the work recorded it (run ledgers with META and
failed trials, the common evaluation's spend log, the replica meters for host arms)."""
import json
import random
import time
from pathlib import Path

import pytest

from rsi import cli
from rsi.orchestrator import ledger as L
from rsi.orchestrator.budget import BudgetLedger, Usage
from rsi.orchestrator.config import load_experiment

SPEC = """\
id: X1
title: ledger test
phase: 2
hypothesis: h
control: c
independent_variables: [{name: v, values: [1, 2]}]
metrics: [m]
budget_gpu_hours: 1.0
seeds: 1
success: s
stop: [budget spent]
driver: generation
arms:
  ctl: {control: true}
  a: {}
  b: {}
  probe: {driver: dev, args: [python, scripts/run_eval.py, --seed, "{seed}"]}
common_eval: {reserve_gpu_hours: 0.25}
"""


@pytest.fixture
def spec(tmp_path):
    p = tmp_path / "X1.yaml"
    p.write_text(SPEC)
    return load_experiment(p)


def spend(root: Path, run: str, gpu_s: float, *, gen=0, state="TRAIN", ts=None, detail=None):
    f = root / "pipeline" / run / "orchestrator" / f"gen_{gen:04d}" / "budget.jsonl"
    BudgetLedger(f).append(state, "h", Usage(gpu_s, 0), detail=detail)
    if ts is not None:  # back-date the line
        lines = f.read_text().splitlines()
        last = json.loads(lines[-1]) | {"ts": ts}
        f.write_text("\n".join([*lines[:-1], json.dumps(last)]) + "\n")


def test_reservations_are_fixed_before_anything_starts(spec, tmp_path):
    plan = {e.name: e for e in L.plan_entries(spec)}
    assert set(plan) == {"ctl/s0", "a/s0", "b/s0", "probe/s0", "common_eval"}
    assert plan["common_eval"].reserve_gpu_s == 900.0 and plan["common_eval"].explicit
    assert all(plan[n].reserve_gpu_s == pytest.approx(675.0) for n in ("ctl/s0", "a/s0", "b/s0", "probe/s0"))
    with pytest.raises(L.LedgerError, match="exceed its budget"):  # the common evaluation alone does not fit
        L.plan_entries(spec, limit_gpu_s=600.0)


def test_the_second_arm_is_refused_when_the_first_crossed_the_total(spec, tmp_path):
    root, limit = tmp_path / "data", 3600.0
    plan = L.plan_entries(spec)
    led = L.ExperimentLedger(root, "X1")
    led.open(plan, limit)
    first = led.begin(plan, limit, "a/s0")
    assert first["status"] == "ok" and first["allowed_gpu_s"] == pytest.approx(675.0)
    # its run was capped at 675 s, but requests in flight at the stop took it to 2,500 s
    spend(root, "X1-a-s0", 2500.0)
    led.end("a/s0", 2, plan)
    second = led.begin(plan, limit, "b/s0")
    assert second["status"] == "refused" and "GPU-h free" in second["reason"]
    # the control arm and the common evaluation keep their reservations, but the total is crossed
    assert led.begin(plan, limit, "common_eval")["status"] == "refused"
    st = led.state(plan, limit)
    assert st["spent_gpu_s"] == pytest.approx(2500.0) and st["free_gpu_s"] < 0


def test_an_arm_cannot_use_another_entrys_reservation(spec, tmp_path):
    root, limit = tmp_path / "data", 3600.0
    plan = L.plan_entries(spec)
    led = L.ExperimentLedger(root, "X1")
    spend(root, "X1-a-s0", 600.0)
    res = led.begin(plan, limit, "a/s0")  # its own reservation is the bound, not what is free in total
    assert res["allowed_gpu_s"] == pytest.approx(75.0)
    e = next(x for x in plan if x.name == "a/s0")
    words = L.cap_overrides(spec, root, e, res["allowed_gpu_s"], config_limit=10_000.0)
    assert words == ["--set", "budgets.generation.gpu_s=675.000"]  # what gen 0 has spent + what it may use


def test_a_resume_after_the_reservation_is_used_is_skipped_or_refused(spec, tmp_path):
    root, limit = tmp_path / "data", 3600.0
    plan = L.plan_entries(spec)
    led = L.ExperimentLedger(root, "X1")
    assert led.begin(plan, limit, "ctl/s0")["status"] == "ok"
    spend(root, "X1-ctl-s0", 675.0)
    # the driver was killed before it recorded the end: the same command again is refused, not skipped
    assert led.begin(plan, limit, "ctl/s0")["status"] == "refused"
    led.end("ctl/s0", 0, plan)
    assert led.begin(plan, limit, "ctl/s0")["status"] == "skip"  # it ran to its end before


def test_meta_trials_and_failures_count_once(spec, tmp_path):
    root = tmp_path / "data"
    spend(root, "X1-a-s0", 100.0, state="TRAIN", detail={"kind": "train", "outcome": "error"})
    spend(root, "X1-a-s0", 50.0, state="EVAL")
    spend(root, "X1-a-s0", 200.0, state="META")  # META charged its trials (capped at what was left)
    meta = root / "pipeline" / "X1-a-s0" / "meta" / "gen_0000"
    meta.mkdir(parents=True)
    (meta / "charged.json").write_text(json.dumps({"spent": {"gpu_s": 320.0}, "charged": {"gpu_s": 200.0}}))
    spend(root, "X1-a-s0.meta-g0000-aaaa", 250.0)  # a trial that finished
    spend(root, "X1-a-s0.meta-g0000-bbbb", 70.0)  # a trial that failed
    s = L.run_spent(root, "X1-a-s0")
    assert s.gpu_s == pytest.approx(100 + 50 + 200 - 200 + 250 + 70)  # what the trials really used, once
    assert s.by_kind["train:error"] == pytest.approx(100.0)


def test_the_common_evaluation_and_host_arms_are_counted(spec, tmp_path):
    root = tmp_path / "data"
    top = root / "experiments" / "X1" / "common_eval" / "abcd"
    top.mkdir(parents=True)
    (top / L.SPEND_LOG).write_text(json.dumps({"gpu_s": 30.0, "kept": True}) + "\n"
                                   + json.dumps({"gpu_s": 5.0, "kept": False}) + "\n")
    assert L.common_eval_spent(root, "X1").gpu_s == pytest.approx(35.0)  # the discarded chunk too
    (top / L.BOX_SPEND).write_text(json.dumps({"gpu_s": 10.0}))  # what the eval box reported
    assert L.common_eval_spent(root, "X1").gpu_s == pytest.approx(45.0)
    # a dev arm: requests on the replica meters and training jobs in its command's window
    led = L.ExperimentLedger(root, "X1")
    plan = L.plan_entries(spec)
    led.begin(plan, 3600.0, "probe/s0")
    t = time.time()
    mdir = root / "meter" / "replicas" / "http_loopback_8000"
    mdir.mkdir(parents=True)
    (mdir / "intervals-20261205.jsonl").write_text(
        json.dumps({"t0": t - 1, "t1": t, "gpu_s": 4.0, "status": "ok"}) + "\n"
        + json.dumps({"t0": t - 999, "t1": t - 900, "gpu_s": 99.0, "status": "ok"}) + "\n")  # before the window
    spend(root, "other-run", 7.0, detail={"kind": "train", "outcome": "ok"})
    spend(root, "other-run", 3.0)  # a request of a run: on the meters already, not counted twice
    led.end("probe/s0", 0, plan)
    probe = next(e for e in plan if e.name == "probe/s0")
    assert led.spent(probe).gpu_s == pytest.approx(11.0)


def test_cli_begin_and_end(spec, tmp_path, capsys):
    root = tmp_path / "data"
    path = str(tmp_path / "X1.yaml")
    assert cli.main(["experiment-ledger", path, "open", "--data-root", str(root)]) == 0
    assert cli.main(["experiment-ledger", path, "begin", "a/s0", "--data-root", str(root)]) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("--set budgets.generation.gpu_s=675.000")
    spend(root, "X1-a-s0", 5000.0)
    assert cli.main(["experiment-ledger", path, "end", "a/s0", "--status", "2", "--data-root", str(root)]) == 0
    assert cli.main(["experiment-ledger", path, "begin", "b/s0", "--data-root", str(root)]) == L.EXIT_REFUSED
    assert cli.main(["experiment-ledger", path, "begin", "a/s0", "--data-root", str(root)]) == L.EXIT_SKIP
    kinds = [r["kind"] for r in L.ExperimentLedger(root, "X1").records()]
    assert kinds == ["open", "begin", "end", "refused", "refused"]


def test_plan_lines_carry_their_entries(spec, tmp_path):
    cmds = cli.experiment_commands(spec)
    entries = cli.experiment_entries(spec, cmds)
    assert entries == ["ctl/s0", "a/s0", "b/s0", "probe/s0", "common_eval"]
    assert cmds[1][:5] == ["host", "scripts/run_generation.sh", "--gen", "0", "--run"] and cmds[1][5] == "X1-a-s0"


# ------------------------------------------------------------------ roll-ups

def synthetic_lines(n=500, seed=0):
    rng = random.Random(seed)
    days = [1_764_892_800 + 86_400 * d for d in range(3)]  # three UTC days
    out = []
    for _ in range(n):
        run = rng.choice(["E3-sft-s0", "E3-opsd-s1", "E8-lineage", "E8-lineage.meta-g0001-ab"])
        out.append({"ts": rng.choice(days) + rng.uniform(0, 86_399), "state": rng.choice(["STUDENT", "TEACH", "TRAIN",
                                                                                         "EVAL", "META"]),
                    "gpu_s": rng.uniform(0, 1e4), "tokens": rng.randrange(0, 10_000), "run": run,
                    "gen": rng.randrange(0, 4), "experiment": run.split("-", 1)[0]})
    for x in out:
        x["day"] = time.strftime("%Y-%m-%d", time.gmtime(x["ts"]))
    return out


def test_sums_agree_by_day_experiment_generation_and_stage():
    lines = synthetic_lines()
    r = L.rollup(lines)
    assert L.check_rollup(r) == []
    total = sum(x["gpu_s"] for x in lines)
    assert r["total"]["gpu_s"] == pytest.approx(total, rel=1e-12)
    assert len(r["day"]) == 3 and set(r["experiment"]) == {"E3", "E8"}
    assert r["generation"]["E8-lineage/1"]["gpu_s"] == pytest.approx(
        sum(x["gpu_s"] for x in lines if x["run"] == "E8-lineage" and x["gen"] == 1))
    broken = json.loads(json.dumps(r))
    broken["stage"]["TRAIN"]["gpu_s"] += 1.0  # a sum that lost or doubled a line is found
    assert L.check_rollup(broken) and L.check_rollup(broken)[0].startswith("stage")


def test_collect_lines_reads_the_run_ledgers(tmp_path):
    root = tmp_path / "data"
    spend(root, "E3-sft-s0", 10.0, gen=0, ts=1_764_892_800.0)
    spend(root, "E3-sft-s0", 5.0, gen=1, state="EVAL", ts=1_764_979_200.0)
    spend(root, "E3-sft-s0.meta-g0001-x", 2.0, gen=0)
    lines = L.collect_lines(root, ["E3-sft-s0"])
    r = L.rollup(lines)
    assert r["total"]["gpu_s"] == pytest.approx(17.0) and L.check_rollup(r) == []
    assert set(r["day"]) >= {"2025-12-05", "2025-12-06"} and r["experiment"] == {"E3": {"gpu_s": 17.0, "tokens": 0}}


def test_verified_tokens_are_read_from_every_trainer_call(tmp_path):
    # the metered trainer calls write kind sft / opsd / ... (rsi.pipeline.metered), never "train"; the COST
    # experiment's report showed 0 verified tokens for every arm before this was read
    root = tmp_path / "data"
    spend(root, "E3-sft-s0", 160.0, detail={"kind": "sft", "outcome": "ok", "train_tokens": 4000})
    spend(root, "E3-sft-s0", 90.0, detail={"kind": "opsd", "outcome": "overrun", "train_tokens": 500})
    spend(root, "E3-sft-s0", 60.0, detail={"kind": "sft", "outcome": "error", "train_tokens": 999})
    spend(root, "E3-sft-s0", 5.0, state="EVAL", detail={"kind": "eval", "outcome": "ok"})
    assert L.verified_train_tokens(root, "E3-sft-s0") == 4500


def test_efficiency_measures():
    m = L.efficiency(gpu_s=7200.0, gain_pp=3.0, verified_tokens=1_000_000,
                     curve=[(3600.0, 0.40), (7200.0, 0.52), (10800.0, 0.55)], target=0.5)
    assert m["gain_pp_per_gpu_h"] == pytest.approx(1.5)
    assert m["verified_train_tokens_per_gpu_h"] == pytest.approx(500_000)
    assert m["gpu_h_to_target"] == pytest.approx(2.0)
    assert L.efficiency(gpu_s=3600.0, curve=[(3600.0, 0.1)], target=0.5)["gpu_h_to_target"] is None


# ------------------------------------------------------------------ the common evaluation's spend log

class MeteredSolver:
    """A fake client with `usage()` like rsi.serve.client.Client: every request costs 0.5 GPU seconds."""

    def __init__(self, fail=False):
        self.fail, self.u = fail, {"gpu_s": 0.0, "gpu_s_failed": 0.0, "wait_s": 0.0, "n_requests": 0, "n_failed": 0,
                                   "n_tries": 0}

    def usage(self):
        return dict(self.u)

    async def complete(self, *, task_id, prompt, config, seed, role=None, level=0, ckpt="", messages=None,
                       tools=None):
        from rsi.store.schemas import Attempt, Role

        self.u["gpu_s"] += 0.5
        self.u["n_requests"] += 1
        self.u["n_tries"] += 1
        if self.fail:
            self.u["n_failed"] += 1
            raise RuntimeError("down")
        return Attempt(attempt_id=f"{task_id}:{seed}", task_id=task_id, ckpt=ckpt, role=role or Role.student,
                       config=config, level=level, text="Answer: 1", n_api_calls=1, out_tokens=5, wall_s=1.0,
                       gpu_s=0.5, seed=seed)

    async def aclose(self):
        pass


def test_every_chunk_of_the_common_evaluation_is_costed(tmp_path):
    from types import SimpleNamespace

    from rsi.eval import compare as cmp
    from rsi.store.schemas import InferenceConfig, Task

    tasks = [Task(task_id=f"t{i}", gen=0, domain="arith", kind="k", prompt=f"what is {i}?",
                  verifier_spec={"type": "exact", "answer": i, "template": "tpl", "difficulty": 0},
                  proposer_ckpt="x", seed=0) for i in range(3)]
    sizes = cmp.Sizes(items_per_domain=3, inference_seeds=2, suites=("standard",))
    std = InferenceConfig(reasoning_effort=0.7, max_tokens=64)
    serving = SimpleNamespace(max_loras=4, ensure=lambda models: None)
    models = [cmp.Model("base", "m0", "base", None), cmp.Model("cand", "m1", "c1", "/ckpt/x")]
    out = tmp_path / "experiments" / "X1" / "common_eval" / "abcd"
    with pytest.raises(cmp.CompareError):  # every request fails: the chunk is not kept, its cost is
        cmp.evaluate_models(models, {"standard": tasks}, standard=std, seeds=[0, 1], sizes=sizes, out_dir=out,
                            serving=serving, client_factory=lambda name: MeteredSolver(fail=name == "m1"))
    cmp.evaluate_models(models, {"standard": tasks}, standard=std, seeds=[0, 1], sizes=sizes, out_dir=out,
                        serving=serving, client_factory=lambda name: MeteredSolver())
    tot = cmp.spend_totals(out)
    # 3 items x 2 seeds = 6 requests per model and pass: m0 once (kept, reused on the rerun), m1 twice
    assert tot["gpu_s"] == pytest.approx(3 * 6 * 0.5) and tot["gpu_s_discarded"] == pytest.approx(3.0)
    assert (tot["n_chunks"], tot["n_chunks_discarded"]) == (3, 1)
    assert L.common_eval_spent(tmp_path, "X1").gpu_s == pytest.approx(9.0)


def test_replica_time_by_day(tmp_path):
    d = tmp_path / "http_loopback_8000"
    d.mkdir()
    rows = [{"t0": 1_764_892_800.0, "t1": 1_764_892_810.0, "gpu_s": 4.0, "status": "ok"},
            {"t0": 1_764_892_800.0, "t1": 1_764_892_812.0, "gpu_s": 6.0, "status": "retry"},
            {"t0": 1_764_979_100.0, "t1": 1_764_979_300.0, "gpu_s": 1.5, "status": "orphan"}]
    (d / "intervals-x.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    r = L.replica_rollup(tmp_path)["http_loopback_8000"]
    assert r["2025-12-05"] == {"gpu_s": 10.0, "failed_gpu_s": 6.0, "orphan_s": 0.0, "n_tries": 2}
    assert r["2025-12-06"]["orphan_s"] == 1.5


def test_l2_budget_is_shared_by_trials_and_counts_every_gpu_job_once(spec, tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("RSI_ENTRY_STARTED_AT", "0")
    monkeypatch.setenv("RSI_ENTRY_GPU_S", "20")
    for kind in ("host", "common_eval"):
        assert L.cap_overrides(spec, tmp_path, L.PlanEntry("entry", kind), 1) == ["--entry-gpu-s", "1"]
    for kind in ("sft", "opsd", "grpo", "loop_sd"):
        spend(tmp_path, "branch", 2, detail={"kind": kind, "outcome": "ok"})
    spend(tmp_path, "branch", 1, detail={"kind": "sft", "outcome": "error"})
    spend(tmp_path, "branch", 2, detail={"kind": "future", "gpu_job": True, "outcome": "interrupted"})
    spend(tmp_path, "branch", 4, detail={"kind": "request"})  # handled by the replica meters
    assert L.window_spent(tmp_path, [(0, time.time())]).gpu_s == 11
    assert L.entry_remaining() == 9
    from rsi.pipeline.runconfig import derive

    derive(Path(__file__).parents[2] / "configs/base.yaml", tmp_path / "pipeline/next/branch",
           ["budgets.generation.gpu_s=100"])
    assert L.trial_cap("next", 0) == 9
    spend(tmp_path, "branch", 9, detail={"kind": "opsd", "outcome": "ok"})
    with pytest.raises(L.LedgerError, match="no GPU budget"):
        L.trial_cap("next", 0)


def test_last_command_overrun_fails_and_is_recorded(spec, tmp_path):
    path = str(tmp_path / "X1.yaml")
    args = ["experiment-ledger", path]
    opts = ["common_eval", "--data-root", str(tmp_path)]
    assert cli.main([*args, "begin", *opts]) == 0
    box = tmp_path / "evalbox/outbox/common-cost/X1/abcd.json"
    box.parent.mkdir(parents=True)
    box.write_text(json.dumps({"gpu_s": 901.0}))
    assert cli.main([*args, "end", *opts]) == L.EXIT_REFUSED
    end = L.ExperimentLedger(tmp_path, "X1").records()[-1]
    assert end["overrun_gpu_s"] == 1.0 and end["status"] == L.EXIT_REFUSED
    # Fetch of the same commitment must not bill it a second time.
    fetched = tmp_path / "experiments/X1/common_eval/abcd/spend_box.json"
    fetched.parent.mkdir(parents=True)
    fetched.write_text(box.read_text())
    assert L.common_eval_spent(tmp_path, "X1").gpu_s == 901


def test_common_budget_stops_before_another_chunk_and_publishes_partial_cost(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from rsi.eval import compare as cmp
    from rsi.store.schemas import InferenceConfig, Task

    monkeypatch.setenv("RSI_ENTRY_GPU_S", "0.4")
    monkeypatch.setattr(cmp, "CHUNK_TASKS", 1)
    tasks = [Task(task_id=f"t{i}", gen=0, domain="arith", kind="k", prompt=f"what is {i}?",
                  verifier_spec={"type": "exact", "answer": i, "template": "tpl", "difficulty": 0},
                  proposer_ckpt="x", seed=0) for i in range(2)]
    solver, published = MeteredSolver(), []
    with pytest.raises(cmp.CompareError, match="exhausted GPU budget"):
        cmp.evaluate_models([cmp.Model("base", "m0", "base", None)], {"standard": tasks},
                            standard=InferenceConfig(reasoning_effort=0.7, max_tokens=64), seeds=[0],
                            sizes=cmp.Sizes(items_per_domain=2, inference_seeds=1, suites=("standard",)),
                            out_dir=tmp_path, serving=SimpleNamespace(max_loras=4, ensure=lambda models: None),
                            client_factory=lambda _: solver, on_spend=published.append)
    assert solver.usage()["n_requests"] == 1 and published == [0.5]
