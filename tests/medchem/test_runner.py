"""Run both lineages on the CPU, replacing just the two GPU-facing boundaries."""

from contextlib import contextmanager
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
        self.calibrating = False

    @contextmanager
    def calibration_load(self):
        self.calibrating = True
        try:
            yield
        finally:
            self.calibrating = False

    def activate(self, key, *, reload=False):
        self.activations.append((key, reload))

    def ask(self, key, queries, check, *, fresh=False):
        check()
        assert self.calibrating == fresh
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

    def create(run="main", data="fixture", *, train_count=48):
        return runner.Lineage(
            cfg,
            tmp_path / run,
            records(train_count, "train"),
            records(4, "dev"),
            records(4, "meta"),
            trainer,
            replica,
            box,
            run,
            data,
        )

    return create, calls


def test_hardware_verification_only_calibrates_and_steers(factory, tmp_path):
    create, calls = factory
    run = create("verify")
    run.verify_hardware()
    assert calls == [("steer", 0), ("steer", 0)]
    report = read(run.root / "verified.json")
    assert report["candidate"] in run.trainer.saved
    assert report["candidate"] != "M0"
    assert report["steer"]["adapter"]["responses"] == 4
    assert report["steer"]["M0"]["exact"] == 1
    assert run.fleet.fresh == 2
    assert run.state["current"] == "M0" and not run.state["generations"]
    assert not (tmp_path / "main").exists()
    assert set(run.budget.book["spent"]) == {"setup"}
    with pytest.raises(ValueError, match="fresh"):
        run.verify_hardware()
    with pytest.raises(ValueError, match="fresh"):
        create().verify_hardware()


@pytest.mark.parametrize("lineage", ["main", "control"])
def test_first_build_precedes_all_evaluation(factory, lineage, monkeypatch):
    create, calls = factory
    run = create(lineage)

    def unexpected_calibration():
        pytest.fail("hardware verification must be explicitly requested")

    def unexpected_generation(*args, **kwargs):
        pytest.fail("first update must use train references without inference")

    train = run.trainer.train

    def check_references(examples, *args, **kwargs):
        assert not {"setup", "gate", "meta"} & run.budget.book["spent"].keys()
        for ex in examples:
            assert ex.task.group_id.startswith("train-")
            assert ex.answer == dumps(ex.task.verifier_spec["expected"])
            assert ex.supervision == "sft" and ex.reasoning is None
        return train(examples, *args, **kwargs)

    def interrupt(gen):
        assert gen == 1
        raise InterruptedError

    monkeypatch.setattr(run, "calibrate", unexpected_calibration)
    monkeypatch.setattr(run.fleet, "ask", unexpected_generation)
    monkeypatch.setattr(run.trainer, "train", check_references)
    sizes = [16] * 6 if lineage == "control" else None
    with pytest.raises(InterruptedError):
        run.run_all(after_build=interrupt, control_sizes=sizes)

    state = read(run.file)
    job = state["pending"]
    assert "calibration" not in state and run.fleet.fresh == 0
    assert not calls
    assert job["gen"] == 1 and job["parent"] == "M0"
    assert job["weak"] == dict.fromkeys(SKILLS, 0.5)
    assert job["collection"]["reference_labels"] == job["n"] == 16
    assert run.trainer.saved == {job["built"]: "M0"}
    assert "train" in run.budget.book["spent"]


@pytest.mark.parametrize(
    ("available", "limit", "expected"), [(48, 16, 16), (48, 2048, 48), (256, 2048, 128)]
)
def test_initial_size_respects_available_records_and_capacity(
    factory, available, limit, expected
):
    run = factory[0](train_count=available)
    run.cfg["train_limit"] = limit
    assert run.scale(1) == expected


def test_hardware_verification_requires_valid_adapter_evaluation(factory):
    create, calls = factory
    run = create("verify")
    evaluate = run.evaluate

    def broken(role, models, gen, check):
        result = evaluate(role, models, gen, check)
        if models["current"] != "M0":
            result["stats"]["current"]["invalid"] = 1
        return result

    run.evaluate = broken
    with pytest.raises(ValueError, match="invalid evaluation for adapter"):
        run.verify_hardware()
    assert len(calls) == 2 and not (run.root / "verified.json").exists()


def test_progress_does_not_reset_deadline_or_active_start(factory):
    budget = factory[0]().budget
    with budget.charge("meta", 5, 2):
        start = read(budget.path)["active"]["start"]
        deadline = budget.check()
        budget.note("初回解答")
        budget.note("追加解答")
        span = read(budget.path)["active"]
        assert span["operation"] == "META 試行 追加解答"
        assert span["start"] == start <= span["operation_start"]
        assert budget.check() == deadline
    assert read(budget.path)["active"] is None


def test_interrupted_calibration_keeps_uncached_generation_timing(factory, monkeypatch):
    create, _ = factory
    first = create()
    original = first.curr.collect

    def collect(*args, **kwargs):
        result = original(*args, **kwargs)
        now[0] += 80
        return result

    now = [runner.time.time()]
    monkeypatch.setattr(runner.time, "time", lambda: now[0])
    monkeypatch.setattr(first.curr, "collect", collect)

    def stop(*args, **kwargs):
        raise InterruptedError

    monkeypatch.setattr(first, "fit", stop)
    with pytest.raises(InterruptedError):
        first.calibrate()
    resumed = create()
    resumed.calibrate()
    assert resumed.state["calibration"]["generate_s"] == 10
    assert "calibration_generate_s" not in resumed.state


def test_meta_transport_failure_keeps_strategy_but_bad_request_stops(
    factory, monkeypatch
):
    from rsi.serve.client import RequestRejected

    run = factory[0]()
    strategy = Strategy()
    args = (1, "M0", strategy, dict.fromkeys(SKILLS, 0.5), 16)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(run.curr, "strategies", fail)
    for error in (
        runner.httpx.ReadTimeout("time"),
        runner.ServerUnavailable(3, "busy"),
    ):
        kept, details = run.improve(*args)
        assert kept == strategy and details["status"] == "incomplete"
    error = RequestRejected(400, "bad", "local")
    with pytest.raises(RequestRejected):
        run.improve(*args)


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
    assert first.fleet.fresh == 0
    with pytest.raises(ValueError, match="drift"):
        create(data="changed")
    second = create()
    state = second.run_all()
    assert second.fleet.fresh == 0
    assert state["best"] == "M0"
    assert state["current"] != state["best"]
    assert state["final"]["role"] == "sealed"
    assert state["final"]["stats"]["G6"]["responses"] == 8
    assert state["generations"][2]["built"] == persisted["current"]
    assert state["generations"][3]["parent"] == persisted["current"]
    assert all(
        row["meta"]["status"] == "unchanged" for row in state["generations"][:-1]
    )
    for row in state["generations"][:-1]:
        arms = row["meta"]["trials"]
        assert {"incumbent", "schedule", "proposed"} <= set(arms)
        assert all(
            not arm["strategy"]["opsd"]
            and not arm["strategy"]["revision"]
            and "distillation" not in arm["collection"]
            for arm in arms.values()
        )
        assert all(x["collection"]["tasks"] == 16 for x in arms.values())
        assert arms["schedule"]["strategy"] == row["strategy"] | {"schedule": "uniform"}
        assert arms["incumbent"]["collection"]["planning"]["calls"] == 4
        assert (
            arms["incumbent"]["collection"]["stage"]
            == state["generations"][row["gen"]]["collection"]["stage"]
        )
        assert sum(row["collection"]["trained_topics"].values()) == 16
        assert len(row["curriculum_signals"]) == 20
        assert len({dumps(x["strategy"]) for x in arms.values()}) == len(arms)

    assert len(calls) == 12
    assert calls[0] == ("gate", 1)
    assert [g for role, g in calls if role == "steer"] == list(range(2, 7))
    assert create().run_all() == state
    assert len(calls) == 12
    assert calls[-1] == ("sealed", 6)
    fixed = create("control").run_all(evolved=state["current"])
    assert fixed["final"]["role"] == "l2_holdout"
    assert fixed["final"]["evolved_vs_fixed"]["delta"] == 0
    assert all(row["meta"]["status"] == "fixed" for row in fixed["generations"])
    assert calls.count(("sealed", 6)) == 1
    saved = report(tmp_path)
    assert (
        saved["main"]["generations"][2]["curriculum_signals"]
        == state["generations"][2]["curriculum_signals"]
    )
    assert saved["main"]["completed"] == saved["control"]["completed"] == 6
    assert "meta" not in saved["control"]["gpu_hours"]


def test_verify_rejects_bad_output_and_fit_rejects_noop(factory, monkeypatch):
    create, _ = factory
    run = create("verify")
    run.fleet.reject = True
    with pytest.raises(ValueError, match="no valid"):
        run.calibrate()
    run.fleet.reject = False
    run.calibrate()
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
    assert metrics["requests"] == 2 * 4 and not metrics["verified"]
    assert metrics["reference_labels"] == 4
    run.cfg["sampling"] = "fixed"
    fixed, reference = run.curr.collect("M0", tasks, Strategy(), check)
    assert reference["requests"] == (4 + 4) * 4
    assert [x.key() for x, _ in examples] == [x.key() for x, _ in fixed]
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

    seen = set()

    def mixed(key, queries, check, **kwargs):
        result = real(key, queries, check, **kwargs)
        for (task, _, _), out in zip(queries, result, strict=True):
            if task.task_id not in seen:
                out["answer"] = "wrong"
                seen.add(task.task_id)
        return result

    monkeypatch.setattr(run.fleet, "ask", mixed)
    pool, stats = curr.collect("M0", tasks, Strategy(), check)
    assert (
        stats["proposal_frontier"] == 1
        and stats["student"] == 0
        and stats["requests"] == 32
    )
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


def test_rotation_and_focus_are_effective_at_small_budget(factory):
    run = factory[0]()
    weak = dict.fromkeys(SKILLS, 0.5)
    curr = run.curr
    first = curr.propose("M0", 1, Strategy(), weak, 32, run.budget.check, offset=0)
    second = curr.propose("M0", 2, Strategy(), weak, 16, run.budget.check, offset=32)
    assert len({x.group_id for x in first + second}) == 48
    for focus in SKILLS:
        tasks = curr.propose(
            "M0", 1, Strategy(focus=focus), weak, 16, run.budget.check, trial=True
        )
        assert all(tasks[i].verifier_spec["skills"][0] == focus for i in (8, 10, 12))


def test_constant_proposer_cannot_starve_training_formats(factory):
    run = factory[0]()
    curr = run.curr
    check = run.budget.check
    st = Strategy(focus="ranking", difficulty=0)
    seen = set()
    for g in range(1, 5):
        tasks = curr.propose("M0", g, st, dict.fromkeys(SKILLS, 0.5), 16, check)
        assert [t.verifier_spec["skills"][0] for t in tasks[:4]] == list(SKILLS)
        pool, metrics = curr.collect("M0", tasks, st, check)
        assert metrics["coverage_tasks"] == 8 and metrics["planning"]["calls"] == 4
        assert [t.verifier_spec["family"] for t in tasks[4:8]] == [
            "analogue",
            "evidence",
            "tradeoff",
            "physchem",
        ]
        assert metrics["proposal_valid"] == 1
        selected = curr.select(pool, st, 12)
        assert len(selected) == 12
        assert {t.task_id for t in tasks[:8]} <= {x.task.task_id for x in selected}
        pred = tasks[3]
        seen.add((pred.est_difficulty, "above" in pred.verifier_spec["expected"]))
    assert seen == {(d, v) for d in (1, 2) for v in (True, False)}


def test_adaptive_saves_first_pass_calls_without_changing_targets(factory):
    run = factory[0]()
    weak = dict.fromkeys(SKILLS, 0.5)
    curr = run.curr
    tasks = curr.propose("M0", 1, Strategy(), weak, 16, run.budget.check)
    adaptive, stats = curr.collect("M0", tasks, Strategy(), run.budget.check)
    run.cfg["sampling"] = "fixed"
    baseline, fixed = curr.collect("M0", tasks, Strategy(), run.budget.check)
    assert [x.key() for x, _ in adaptive] == [x.key() for x, _ in baseline]
    assert stats["first_pass_stops"] == stats["calls"] == 16 and fixed["calls"] == 64
    assert stats["tokens"] * 4 == fixed["tokens"]
    assert stats["verified"] == fixed["verified"] == 1


def test_mixed_adaptive_and_fixed_collection(factory, monkeypatch):
    run = factory[0]()
    curr = run.curr
    tasks = curr.propose(
        "M0", 1, Strategy(), dict.fromkeys(SKILLS, 0.5), 16, run.budget.check
    )
    real = run.fleet.ask
    group = {t.task_id: i // 4 for i, t in enumerate(tasks)}
    attempts = {}

    def mixed(key, queries, check, **kwargs):
        answers = real(key, queries, check, **kwargs)
        for (task, _, extra), answer in zip(queries, answers, strict=True):
            k = task.task_id
            attempts[k] = attempts.get(k, 0) + 1
            assert extra == "" and task is tasks[tasks.index(task)]
            solved = (True, attempts[k] >= 2, attempts[k] >= 3, False)[group[k]]
            if not solved:
                answer["answer"] = (
                    f"invalid-{attempts[k]}" if group[k] == 2 else "invalid"
                )
        return answers

    monkeypatch.setattr(run.fleet, "ask", mixed)
    adaptive, stats = curr.collect("M0", tasks, Strategy(), run.budget.check)
    attempts.clear()
    run.cfg["sampling"] = "fixed"
    fixed, baseline = curr.collect("M0", tasks, Strategy(), run.budget.check)
    assert [x.key() for x, _ in adaptive] == [x.key() for x, _ in fixed]
    for metrics in [stats, baseline]:
        assert metrics["first_pass"] == 0.25 and metrics["verified"] == 0.75
        assert metrics["corrected"] == metrics["revision_tasks"] == 0
        assert metrics["reference_labels"] == 4
    assert (stats["calls"], baseline["calls"]) == (36, 80)
    assert (stats["tokens"], baseline["tokens"]) == (360, 800)


def test_historical_strategy_cannot_inject_inputs_or_trigger_distillation(
    factory, monkeypatch
):
    run = factory[0]()
    curr = run.curr
    legacy = Strategy(opsd=True, revision=True)
    weak = dict.fromkeys(SKILLS, 0.5)
    tasks = curr.propose("M0", 1, legacy, weak, 16, run.budget.check)
    original = {t.task_id: t for t in tasks}
    attempts = {}
    ask = run.fleet.ask

    def answer(key, queries, check, **kwargs):
        replies = ask(key, queries, check, **kwargs)
        for (task, _, extra), reply in zip(queries, replies, strict=True):
            assert task is original[task.task_id] and not extra
            seen = attempts.get(task.task_id, 0)
            attempts[task.task_id] = seen + 1
            if seen:
                reply.update(
                    answer="  " + reply["answer"] + "\n", reasoning="raw trace"
                )
            else:
                reply["answer"] = "wrong <|message_user|>"
        return replies

    monkeypatch.setattr(run.fleet, "ask", answer)
    pool, metrics = curr.collect("M0", tasks, legacy, run.budget.check)
    assert metrics["first_pass"] == 0 and metrics["verified"] == 1
    assert metrics["corrected"] == metrics["revision_tasks"] == 0
    assert metrics["requests"] == 2 * len(tasks)
    for ex, _ in pool:
        assert ex.answer == "  " + dumps(ex.task.verifier_spec["expected"]) + "\n"
        assert ex.reasoning == "raw trace" and ex.supervision == "sft"
    selected = curr.select(pool, legacy, 16)
    assert all(x.task.kind in {"medchem", "medchem_plan"} for x in selected)
    run.fit(1, "M0", selected, legacy, 10, collection=metrics)
    assert len(run.trainer.saved) == 1 and "distillation" not in metrics


def test_legacy_distillation_proposal_is_excluded_from_meta(factory, monkeypatch):
    run = factory[0]()
    legacy = Strategy(opsd=True, revision=True)

    def propose(key, queries, check):
        return [{"answer": dumps(asdict(legacy)), "tokens": 1}]

    monkeypatch.setattr(run.fleet, "ask", propose)
    choices = run.curr.strategies(
        "M0", 2, legacy, dict.fromkeys(SKILLS, 0.5), run.budget.check
    )
    assert "proposed" not in choices
    assert all(not plan.opsd and not plan.revision for plan in choices.values())


def test_restart_for_final_is_permitted_within_reserve(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(runner.time, "time", lambda: clock[0])
    b = runner.Budget(tmp_path / "cost", config())
    clock[0] = b.deadline - 3600
    with pytest.raises(runner.Exhausted), b.charge("setup", 8):
        pytest.fail()
    with b.charge("setup", 8, final_start=True):
        clock[0] += 30
    assert b.book["spent"]["setup"] == 240
    with pytest.raises(runner.Exhausted), b.charge("train", 1, final_start=True):
        pytest.fail()


def test_rollback_only_after_material_regression_and_keep_terminal_candidate(factory):
    run = factory[0]()
    evaluate = run.evaluate
    improve = run.improve

    def switch(g, *args, **kwargs):
        if g == 1:
            return Strategy(lr=3e-5), {"status": "adopted"}
        return improve(g, *args, **kwargs)

    run.improve = switch

    def regression(role, models, g, check):
        data = evaluate(role, models, g, check)
        if role == "gate":
            data.update(
                regression=g in {2, 6}, decision="promote" if g == 1 else "retain"
            )
        return data

    run.evaluate = regression
    result = run.run_all()
    g1, g2, g3, _, _, g6 = result["generations"]
    assert g2["meta"]["status"] == "regression"
    assert g2["strategy"] != g1["strategy"] == g3["strategy"]
    assert g2["reverted_to"] == g1["built"] == g3["parent"] == result["best"]
    # G1 provided reference labels, not observations of the model's ability.
    # G2's attempts must not count after the rollback to G1.
    assert all(x["seen"] == 0 for x in g3["curriculum_signals"].values())
    assert {
        topic
        for topic, signal in g3["curriculum_signals"].items()
        if signal["last_trained"] == 1
    } == set(g1["collection"]["trained_topics"])
    assert result["final"]["models"]["G6"] == g6["built"] != result["best"]
