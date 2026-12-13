"""Run both lineages on the CPU, replacing just the two GPU-facing boundaries."""

from dataclasses import asdict

import pytest
import yaml

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
from rsi.medchem import runner
from rsi.medchem.__main__ import report
from rsi.medchem.common import ROOT, SKILLS, config, digest, dumps, read, write
from rsi.medchem.curriculum import Strategy
from rsi.medchem.evaluation import evaluate


class Trainer:
    def __init__(self):
        self.saved = {}

    def train(self, examples, start, lr, seed, check):
        check()
        self.adapter(start)
        assert examples
        key = digest([start, lr, seed, [ex.key() for ex in examples]])
        self.saved[key] = start
        return key

    def adapter(self, key):
        assert key == "M0" or key in self.saved


class Replica:
    def __init__(self):
        self.fresh = 0
        self.activations = []
        self.reject = False

    def activate(self, key, *, reload=False):
        self.activations.append((key, reload))

    def ask(self, key, queries, check, *, fresh=False):
        check()
        self.fresh += int(fresh)

        def respond(task):
            if self.reject:
                return "unparseable"
            if task.prompt.startswith("Design"):
                return dumps({"target": 0, "difficulty": 1, "variant": 0})
            if task.prompt.startswith("Improve"):
                return dumps(asdict(Strategy(lr=3e-5)))
            return dumps(task.verifier_spec["expected"])

        return [
            {
                "answer": respond(t),
                "tokens": 10,
                "seconds": 0.01,
                "calls": 1,
                "gpu_seconds": 0.01,
                "truncated": False,
                "ids": [1, 2],
            }
            for t, seed, extra in queries
        ]


@pytest.fixture
def factory(tmp_path, monkeypatch):
    cfg = dict(config(), train_limit=16, min_clusters=4, gate_seeds=1, final_seeds=2)
    cfg["sizes"] = {r: 4 for r in cfg["sizes"]}

    def records(n, role):
        return [
            {
                "group": f"{role}-{i}",
                "endpoint": "LogD",
                "unit": "log10",
                "compounds": [{"smiles": "C" * k, "value": k} for k in range(1, 6)],
            }
            for i in range(n)
        ]

    # Use smaller bootstrap samples for repeated identical comparisons only.
    from rsi.medchem import evaluation

    old = evaluation.paired_bounds
    monkeypatch.setattr(
        evaluation, "paired_bounds", lambda xs, a, n_boot: old(xs, a, n_boot=50)
    )
    replica = Replica()
    trainer = Trainer()
    calls = []

    def box(role, models, gen, check):
        calls.append((role, gen))
        return evaluate(replica, records(4, role), role, models, cfg, check)

    def create(run="main", data="fixture"):
        return runner.Lineage(
            cfg,
            tmp_path / run,
            records(48, "train"),
            records(4, "dev"),
            records(4, "meta"),
            trainer,
            replica,
            box,
            run,
            data,
        )

    return create, calls


def test_six_generations_after_interruption_and_fixed_control(factory, tmp_path):
    create, calls = factory
    first = create()

    def interrupt(gen):
        if gen == 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        first.run_all(after_build=interrupt)
    persisted = read(first.file)
    assert len(persisted["generations"]) == 2
    assert persisted["pending"]["built"] == persisted["current"]
    assert first.fleet.fresh == 2
    with pytest.raises(ValueError, match="drift"):
        create(data="changed")
    second = create()
    state = second.run_all()
    assert second.fleet.fresh == 2
    assert state["best"] == "M0"
    assert state["current"] != state["best"]
    assert state["final"]["role"] == "sealed"
    assert state["final"]["stats"]["G6"]["responses"] == 8
    assert state["generations"][2]["built"] == persisted["current"]
    assert state["generations"][3]["parent"] == persisted["current"]
    assert all(
        row["meta"]["status"] == "unchanged" for row in state["generations"][:-1]
    )
    assert all(len(row["meta"]["trials"]) == 4 for row in state["generations"][:-1])
    assert len(calls) == 13
    assert create().run_all() == state
    assert len(calls) == 13
    assert calls[-1] == ("sealed", 6)
    fixed = create("control").run_all(evolved=state["current"])
    assert fixed["final"]["role"] == "l2_holdout"
    assert fixed["final"]["evolved_vs_fixed"]["delta"] == 0
    assert all(row["meta"]["status"] == "fixed" for row in fixed["generations"])
    assert calls.count(("sealed", 6)) == 1
    saved = report(tmp_path)
    assert saved["main"]["completed"] == saved["control"]["completed"] == 6
    assert "meta" not in saved["control"]["gpu_hours"]


def test_fail_closed_noop_bad_output_and_short_budget(factory, monkeypatch):
    create, _ = factory
    run = create()
    run.fleet.reject = True
    with pytest.raises(ValueError, match="no valid"):
        run.calibrate()
    run.fleet.reject = False
    run.calibrate()
    run.budget.final_reserve = 1
    run.state["calibration"]["generate_s"] = 1e9
    with pytest.raises(runner.Exhausted):
        run.scale(1)
    monkeypatch.setattr(run.trainer, "train", lambda examples, start, *args: start)
    with pytest.raises(ValueError, match="no-op"):
        run.fit(1, "M0", [], Strategy(), 0)


def test_charge_recovery_and_limits(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(runner.time, "time", lambda: now[0])
    path = tmp_path / "cost.json"
    b = runner.Budget(path, config())
    cap = b.meta_left(2)
    with b.charge("meta", 5, 2):
        assert b.check() == pytest.approx(now[0] + cap / 5)
        now[0] += 12
    assert b.meta_left(2) == pytest.approx(cap - 60)
    assert b.meta_left(3) == cap
    with pytest.raises(runner.Exhausted), b.charge("meta", 1, 2, limit=1):
        now[0] += 1
    b.book["active"] = {"stage": "generation", "cards": 5, "start": now[0], "gen": 2}
    write(path, b.book)
    now[0] += 10
    resumed = runner.Budget(path, config())
    assert resumed.book["spent"]["generation"] == 50
    assert not resumed.book["active"]
    now[0] = b.deadline - 10
    with pytest.raises(runner.Exhausted), resumed.charge("generation", 5):
        pytest.fail("final reservation spent")
    with resumed.charge("final", 2):
        assert resumed.check() == b.deadline


def test_curriculum_budget_and_fallback_labels(factory):
    create, _ = factory
    run = create()
    run.fleet.reject = True
    check = run.budget.check
    tasks = run.curr.propose("M0", 1, Strategy(), dict.fromkeys(SKILLS, 0.5), 4, check)
    assert len({t.group_id for t in tasks}) == 4
    examples, metrics = run.curr.collect("M0", tasks, Strategy(), check)
    assert metrics["requests"] == (4 + 4 + 2) * 4 and not metrics["verified"]
    assert all(
        ex.answer == dumps(ex.task.verifier_spec["expected"]) for ex, _ in examples
    )
    with pytest.raises(ValueError):
        Strategy.parse(dumps(asdict(Strategy()) | {"hours": 100}))


def test_isolated_layout():
    doc = yaml.safe_load((ROOT / "docker/medchem.yaml").read_text())
    services = doc["services"]
    assert all(n["internal"] for n in doc["networks"].values())
    for i, name in enumerate([f"vllm{i}" for i in range(7)] + ["worker"]):
        s = services[name]
        assert s["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == [
            str(i)
        ]
        assert "ports" not in s and s["environment"]["HF_HUB_OFFLINE"] == "1"
        assert s["networks"] == (["assessment"] if i in (5, 6) else ["rollout"])
        assert all("/private" not in x for x in s["volumes"])
    assert all("/public" not in x for x in services["evaluator"]["volumes"])
    assert services["evaluator"]["networks"] == ["assessment"]


def test_rollback_preserves_history_cost_and_best(factory, tmp_path):
    from rsi.medchem.__main__ import rollback

    create, _ = factory
    run = create()
    run.trainer.cfg = run.cfg

    def interrupt(gen):
        if gen == 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        run.run_all(after_build=interrupt)
    with pytest.raises(ValueError, match="unscored"):
        rollback(tmp_path, 0, run.trainer)
    # Simulate a stop at a clean generation boundary.
    run.state.pop("pending")
    run.state["current"] = run.state["generations"][1]["built"]
    run.save()
    costs = read(run.budget.path)
    event = rollback(tmp_path, 1, run.trainer)
    assert event["target"] == run.state["generations"][0]["built"]
    assert read(run.file)["best"] == run.state["best"]
    assert read(run.budget.path) == costs
    resumed = create().run_all()
    assert resumed["generations"][2]["parent"] == event["target"]
    with pytest.raises(ValueError):
        rollback(tmp_path, 1, run.trainer)


def test_proposer_learns_only_from_verified_frontier(factory, monkeypatch):
    run = factory[0]()
    curr, check = run.curr, run.budget.check
    tasks = curr.propose("M0", 1, Strategy(), dict.fromkeys(SKILLS, 0.5), 16, check)
    real = run.fleet.ask

    def mixed(*args, **kwargs):
        result = real(*args, **kwargs)
        for i, out in enumerate(result):
            if i % 4:
                out["answer"] = "wrong"
        return result

    monkeypatch.setattr(run.fleet, "ask", mixed)
    pool, stats = curr.collect("M0", tasks, Strategy(), check)
    assert stats["proposal_frontier"] == 1 and stats["student"] == 0.25
    selected = curr.select(pool, Strategy(), 16)
    assert len(selected) == 16
    plans = [x for x in selected if x.task.prompt.startswith("Design")]
    assert len(plans) == 1 and '"variant":0' in plans[0].answer


def test_meta_adopts_only_winner_and_keeps_previous_on_budget_exhaustion(
    factory, monkeypatch
):
    run = factory[0]()
    st = Strategy()
    weak = dict.fromkeys(SKILLS, 0.5)
    base = runner.measure
    calls = []

    def controlled(fleet, key, *args, **kwargs):
        calls.append(key)
        # Only the last (valid model-proposed) strategy solves the held-out tasks.
        fleet.reject = len(calls) < 4
        try:
            return base(fleet, key, *args, **kwargs)
        finally:
            fleet.reject = False

    monkeypatch.setattr(runner, "measure", controlled)
    chosen, info = run.improve(1, "M0", st, weak, 16)
    assert info["status"] == "adopted" and info["winner"] == "proposed"
    assert chosen == Strategy(lr=3e-5)
    run.budget.book["meta"]["2"] = run.budget.meta_left(2)
    retained, incomplete = run.improve(2, "M0", chosen, weak, 16)
    assert retained == chosen and incomplete["status"] == "incomplete"
    assert len(calls) == 4
