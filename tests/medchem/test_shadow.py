"""Paired development trials with a mock GPU boundary and real curriculum."""

from collections import Counter, defaultdict
from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import live, shadow
from rsi.medchem.common import digest, dumps, read, write


def records(role):
    return [
        {
            "group": f"{role}-{i}",
            "endpoint": "LogD",
            "unit": "log10",
            "compounds": [
                {"smiles": "C" * k + "c1ccccc1", "value": k} for k in range(1, 6)
            ],
        }
        for i in range(64)
    ]


def test_disjoint_stratified_dev():
    a, b = shadow.split_dev(records("meta_dev"), 419)
    assert len(a) == len(b) == 32
    assert not {t.group_id for t in a} & {t.group_id for t in b}
    for group in (a, b):
        assert (
            list(Counter(t.verifier_spec["family"] for t in group).values()) == [4] * 8
        )


@pytest.mark.parametrize(
    "proposal",
    [
        '{"lr":0.00005,"schedule":"uniform"}',
        '{"gate":0}',
        '{"lr":true}',
        '{"lr":0.00005,"lr":0.00003}',
        '{"lr":0.0001}',
        '{"self_slots":2}',
    ],
)
def test_model_cannot_change_criteria_or_inactive_fields(proposal):
    base = live.Recipe()
    with pytest.raises(ValueError):
        shadow.candidates(base, shadow.alternatives(base, []), {"answer": proposal}, 0)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    for name in ("META", "QUEUE", "STATE", "CKPT", "STEER"):
        d = tmp_path / name
        d.mkdir()
        monkeypatch.setattr(live, name, d)
    trials = tmp_path / "trials"
    trials.mkdir()
    monkeypatch.setattr(shadow, "TRIALS", trials)
    request = {
        "code": live.version(),
        "key": digest("G1"),
        "generation": 1,
        "recipe": asdict(live.Recipe()),
        "history": [],
        "budget": 30000,
    }
    write(live.META / "request.json", request)
    return request


def test_real_comparison_uses_same_sources_isolated_arms(sandbox, monkeypatch):
    write(live.META / "decision.json", {"experiment_index": 3})  # free proposal
    owners = {}
    training = defaultdict(list)
    eval_groups = defaultdict(set)
    key = sandbox["key"]

    class Session:
        def __init__(self, root, cfg, seed, *, lineage):
            assert root.is_relative_to(shadow.TRIALS) and lineage == "shadow"

        def start(self, parent):
            assert parent == key

        def train_step(self, examples, lr, *, key, parent, metadata):
            assert len(examples) == 16
            arm, seed = metadata["arm"], metadata["train_seed"]
            assert all(x.task.group_id.startswith("train-") for x in examples)
            training[seed, arm].extend(x.task.group_id for x in examples)
            owners[key] = arm

    class Replica:
        def __init__(self, *args):
            pass

        def ask(self, checkpoint, queries, check, *, fresh):
            check()
            assert fresh and self.urls == ["http://vllm3:8000/v1"]
            if checkpoint == key:
                task = queries[0][0]
                assert task.kind == "medchem_plan" and task.group_id.startswith(
                    "train-"
                )
                return [{"answer": '{"lr":0.00005}'}]
            name = owners[checkpoint]
            assert len(queries) == 32
            response = []
            for task, seed, _ in queries:
                assert task.group_id.startswith("meta_dev-")
                eval_groups[name].add(task.group_id)
                answer = (
                    dumps(task.verifier_spec["expected"])
                    if name == "proposed"
                    else "{}"
                )
                response.append(
                    {
                        "answer": answer,
                        "truncated": False,
                        "seconds": 1,
                        "tokens": 30,
                        "gpu_seconds": 1,
                        "calls": 1,
                    }
                )
            return response

    monkeypatch.setattr(shadow, "TrainerSession", Session)
    monkeypatch.setattr(shadow, "Fleet", Replica)
    monkeypatch.setattr(shadow, "load", lambda root, role, cfg: records(role))
    monkeypatch.setattr(shadow, "wait_for_servers", lambda *a, **kw: None)
    monkeypatch.setattr(shadow, "stage_cache", lambda *a: None)
    monkeypatch.setattr(shadow, "train_runtime_seed", lambda seed: None)
    monkeypatch.setattr(shadow, "export_adapter", lambda *a: None)
    result = shadow.compare()
    assert result["status"] == "adopted"
    assert result["winner"] == {**sandbox["recipe"], "lr": 5e-5}
    assert result["screened"] == "proposed"
    assert result["comparison"]["lower"] > 0
    assert result["comparison"]["retained_gain"] > 0
    assert sum(t["cells"] for t in result["trials"]) == 320
    assert result["paired_eval_seeds"] == {"417": 53, "733": 97}
    for seed in result["train_seeds"]:
        expected = set(training[seed, "incumbent"])
        assert len(expected) == 32
        assert (
            set(training[seed, "random"]) == set(training[seed, "proposed"]) == expected
        )
    assert len(eval_groups["incumbent"]) == len(eval_groups["proposed"]) == 64
    assert len(eval_groups["random"]) == 32
    assert read(live.META / "decision.json") == result
    assert not list(shadow.TRIALS.iterdir()) and not list(live.CKPT.iterdir())
    assert "meta_dev-" not in dumps(result)


def test_budget_is_local_to_trial(sandbox):
    write(live.META / "request.json", {**sandbox, "budget": 0})
    result = shadow.compare()
    assert result["status"] == "incomplete" and result["reason"] == "TimeoutError"
    assert result["winner"] == sandbox["recipe"]
    assert not list(live.STATE.iterdir())


@pytest.mark.parametrize("source", ["check", "client"])
def test_arm_budget_is_lifetime_not_per_slice(sandbox, monkeypatch, source):
    from scripts import continuous_host as host

    request = dict(
        sandbox,
        recipe=asdict(live.Recipe().upgraded()),
        steps=16,
        trial_id="a" * 32,
        slice_id="b" * 32,
        budget=6000,
    )
    now = [100]
    clock = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0])
    monkeypatch.setattr(shadow, "time", clock)
    monkeypatch.setattr(host, "time", clock)

    def run(job, cfg, opts, budget, folder, decision):
        budget.phase("training", arm="proposed", seed=417)
        if job["slice_id"] == "b" * 32:
            now[0] += 2450
            raise TimeoutError()
        # The next slice is larger. The original cap still applies to this pair.
        assert budget.check() - now[0] == (7200 - 4900) / 2
        now[0] += 1150
        if source == "client":
            raise TimeoutError()
        budget.check()

    monkeypatch.setattr(shadow, "_run", run)
    for job, prior in [
        (request, 0),
        (dict(request, budget=36000, slice_id="c" * 32), 4900),
    ]:
        active = {"start": now[0], "prior": prior}
        write(live.META / "active.json", active)
        write(live.META / "request.json", job)
        result = shadow.compare()
        host.finish_trial(live.META, active)
        if not prior:
            assert result["status"] == "paused"
            assert read(live.META / "paused.json") == job
    assert result["arm_limit_gpu_seconds"] == 7200
    assert result["arm_gpu_seconds"] == [
        {"arm": "proposed", "seed": 417, "seconds": 7200}
    ]
    assert result["status"] == "insufficient"
    assert result["reason"] == "arm_budget_exhausted"
    assert result["winner"] == request["recipe"]
    assert not (live.META / "paused.json").exists()
    assert read(live.META / "cost.json")["spent"] == 7200


def test_crash_and_restarted_host_settle_slice_once(sandbox, monkeypatch):
    from scripts import continuous_host as host

    job = dict(
        sandbox,
        recipe=asdict(live.Recipe().upgraded()),
        steps=16,
        trial_id="a" * 32,
        slice_id="b" * 32,
        budget=6000,
        strategy_experiment="c" * 64,
    )
    now = [110]
    clock = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0])
    monkeypatch.setattr(shadow, "time", clock)
    monkeypatch.setattr(host, "time", clock)
    active = {"start": 100, "heartbeat": 480, "prior": 1000}
    write(live.META / "active.json", active)
    write(live.META / "request.json", job)

    def crash(job, cfg, opts, budget, folder, decision):
        budget.phase("training", arm="incumbent", seed=417)
        now[0] += 10
        budget.phase("training", arm="proposed", seed=417)
        now[0] += 360
        raise SystemExit()  # no worker receipt

    monkeypatch.setattr(shadow, "_run", crash)
    with pytest.raises(SystemExit):
        shadow.compare()
    assert not (live.META / "slice-result.json").exists()
    archive = live.META / "trial-e8-16-000000001.json"

    def host_crash(path, obj):
        if path == archive:
            raise SystemExit()
        write(path, obj)

    with monkeypatch.context() as m:
        m.setattr(host, "write", host_crash)
        with pytest.raises(SystemExit):
            host.finish_trial(live.META, active)
    assert read(live.META / "cost.json")["spent"] == 1760
    now[0] += 40
    host.finish_trial(live.META, active)
    assert read(live.META / "cost.json")["spent"] == 1760
    assert read(archive)["total_gpu_seconds"] == 760
    assert read(archive)["status"] == "paused"
    assert read(archive)["strategy_experiment"] == job["strategy_experiment"]

    def resume(job, cfg, opts, budget, folder, decision):
        assert budget.spent == {("incumbent", 417): 20, ("proposed", 417): 720}
        assert budget.stage_seconds["incumbent", "training"] == 10
        budget.phase("training", arm="proposed", seed=733)
        now[0] += 10
        decision.update(
            status="diagnostic",
            credit_gain={"proposed": 0.2},
            teaching_effect={"proposed": {"gain_per_gpu_hour": 2}},
        )

    now[0] = 610
    second = {"start": 600, "prior": 1760}
    write(live.META / "active.json", second)
    write(live.META / "request.json", dict(job, slice_id="d" * 32))
    monkeypatch.setattr(shadow, "_run", resume)
    result = shadow.compare()
    assert result["gpu_seconds"] == 40  # startup plus worker
    assert result["total_gpu_seconds"] == 800
    now[0] += 5  # host observes teardown as well
    host.finish_trial(live.META, second)
    final = read(live.META / "decision.json")
    assert final == read(archive)
    assert final["slice_gpu_seconds"] == {"b" * 32: 760, "d" * 32: 50}
    assert final["total_gpu_seconds"] == 810
    assert read(live.META / "cost.json")["spent"] == 1810
    assert not final["arm_cost_complete"]
    assert final["gain_per_gpu_hour"]["proposed"] is None
    assert final["teaching_effect"]["proposed"]["gain_per_gpu_hour"] is None


def test_later_horizon_remains_visible_within_the_same_generation():
    from scripts.continuous_progress import _meta

    prior = {
        "generation": 5,
        "trial_id": "a" * 32,
        "status": "shortlisted",
        "steps": 16,
    }
    current = {"generation": 5, "trial_id": "b" * 32, "steps": 32}
    report = "\n".join(
        _meta(
            {
                "request": current,
                "progress": dict(current, stage="training", arm_cost_complete=False),
                "decision": prior,
            }
        )
    )
    assert "戦略比較・試験  G5  試験学習  各群各シード32更新" in report
    assert "GPU時あたりの改善量は未算出" in report
    assert "戦略比較・判定  G5  長期比較へ（本線保留）" in report


def test_pooling_cannot_hide_one_negative_learning_seed():
    def arm(values):
        return {
            i: [
                {"t": f"t{n}", "group": f"g{n}", "seed": 17, "score": value}
                for n in range(32)
            ]
            for i, value in enumerate(values)
        }

    comparison, accepted = shadow.confirm(arm([0.1, 0.1]), arm([1, 0]))
    assert comparison["lower"] > 0 and not accepted


class ByteTokens:
    """Reproduce Inkling's native boundaries without a checkpoint."""

    all_special_ids = tuple(range(256, 261))
    eos_token_id = 260

    def convert_tokens_to_ids(self, names):
        from rsi.train.data import (
            CONTENT_TEXT,
            CONTENT_THINKING,
            END_MESSAGE,
            END_SAMPLING,
            MESSAGE_MODEL,
        )

        assert names == [
            MESSAGE_MODEL,
            CONTENT_THINKING,
            CONTENT_TEXT,
            END_MESSAGE,
            END_SAMPLING,
        ]
        return list(self.all_special_ids)

    def __len__(self):
        return 261

    def get_added_vocab(self):
        return {}

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode()

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text.encode())


@pytest.mark.parametrize("role", ["teaching", "curriculum"])
@pytest.mark.parametrize("scenario", ["adopt", "same_input", "no_parent_gain"])
def test_paired_student_effect_controls_role_decision(
    sandbox, monkeypatch, role, scenario
):
    from types import SimpleNamespace

    from rsi.medchem import reasoning, stream
    from rsi.train.data import render_target

    parent = sandbox["key"]
    request = dict(sandbox, role=role, incumbent_key="M0", candidate_key=parent)
    write(live.META / "request.json", request)
    prior_strategy = {"generation": 0, "status": "unchanged"}
    write(live.META / "decision.json", prior_strategy)
    runs, seen, queries = {}, defaultdict(list), defaultdict(list)
    baseline_seeds = set()
    from rsi.medchem import teaching_effect

    original = teaching_effect.matched_drafts
    keys = {}

    def fixture_drafts(*args, **kwargs):
        drafts = original(*args, **kwargs)
        for ref, *_ in drafts:
            if not stream._hidden(ref.task):
                keys[ref.task.task_id] = ref.task.verifier_spec["expected"]
        return drafts

    monkeypatch.setattr(teaching_effect, "matched_drafts", fixture_drafts)
    evaluation_groups = defaultdict(list)
    starts = []
    calls = []

    class Student:
        def __init__(self, root, cfg, seed, *, lineage):
            assert root.is_relative_to(shadow.TRIALS) and lineage == "shadow"
            self.proc = SimpleNamespace(tokenizer=ByteTokens())

        def start(self, key):
            assert key == parent
            starts.append(key)
            self.parent = key

        def train_step(self, examples, lr, *, parent, key, metadata):
            assert lr == pytest.approx(3e-5)
            assert len(examples) == 16 and self.parent == parent and key not in runs
            self.parent = key
            name, seed = metadata["arm"], metadata["train_seed"]
            assert metadata["teacher"] == request[name + "_key"]
            assert metadata["loss_profile"] == reasoning.PROFILE
            calls.append(name)
            tokens = 0
            for ex in examples:
                assert ex.task.group_id.startswith("train-")
                assert stream._verified(ex.task, ex.answer)
                assert ex.reasoning is None and ex.sampled_ids is None
                tokens += len(render_target(ex.answer).encode())
                if ex.native:
                    from rsi.medchem import outcome_learning

                    assert (
                        role == "teaching"
                        and name == "candidate"
                        and scenario != "same_input"
                    )
                    assert not stream._hidden(ex.task)
                    plan = outcome_learning.plan(self.proc, ex)
                    tokens += plan.winner["thinking"] + plan.loser["thinking"]
                seen[seed, name].append(ex.task.group_id)
            runs[key] = name
            return {"tokens": tokens, "examples": len(examples)}

    class Replica:
        def __init__(self, cfg, root, cache):
            self.root = root

        def ask(self, key, batch, check, *, fresh):
            assert fresh and self.urls == ["http://vllm3:8000/v1"]
            assert key == "M0" or key in runs or (self.root / key).is_symlink()
            check()
            replies = []
            for task, seed, extra in batch:
                assert not extra
                if task.group_id.startswith("train-"):
                    assert key in {"M0", parent}
                    queries[key].append((task.task_id, task.prompt, seed))
                    candidate = key == parent and scenario != "same_input"
                    if role == "teaching":
                        assert task.kind == "medchem"
                        assert set(task.verifier_spec) == {"draw", "style"}
                        expected = keys[task.task_id]
                        independent = seed in baseline_seeds
                        if not independent:
                            baseline_seeds.add(seed ^ (1 << 30))
                        if independent and "smiles" in expected:
                            answer = dumps({**expected, "smiles": "O"})
                        else:
                            answer = (
                                dumps(expected)
                                if candidate and not independent
                                else "{}"
                            )
                        thought = "independent" if independent else "check"
                        ids = [
                            256,
                            257,
                            *thought.encode(),
                            259,
                            256,
                            258,
                            *answer.encode(),
                            259,
                            260,
                        ]
                        replies.append(
                            {
                                "answer": answer,
                                "reasoning": thought,
                                "ids": ids,
                                "tokens": len(ids),
                            }
                        )
                    else:
                        assert task.kind == "medchem_plan"
                        answer = (
                            '{"difficulty":0,"variant":1,"target":0}'
                            if candidate
                            else "{}"
                        )
                        replies.append({"answer": answer, "tokens": 15})
                else:
                    assert task.group_id.startswith("meta_dev-")
                    name = runs.get(key, "baseline")
                    evaluation_groups[name].append((task.task_id, seed))
                    correct = name == "candidate" or (
                        name == "baseline" and scenario == "no_parent_gain"
                    )
                    replies.append(
                        {
                            "answer": dumps(task.verifier_spec["expected"])
                            if correct
                            else "{}",
                            "truncated": False,
                            "tokens": 31,
                            "seconds": 1,
                            "gpu_seconds": 1,
                            "calls": 1,
                        }
                    )
            return replies

    monkeypatch.setattr(shadow, "TrainerSession", Student)
    monkeypatch.setattr(shadow, "Fleet", Replica)
    monkeypatch.setattr(shadow, "load", lambda root, role, cfg: records(role))
    monkeypatch.setattr(shadow, "wait_for_servers", lambda *a, **kw: None)
    monkeypatch.setattr(shadow, "stage_cache", lambda *a: None)
    monkeypatch.setattr(shadow, "train_runtime_seed", lambda seed: None)
    monkeypatch.setattr(shadow, "export_adapter", lambda *a: None)
    result = shadow.compare()
    assert len(starts) == 4
    assert calls == ["incumbent"] * 2 + ["candidate"] * 4 + ["incumbent"] * 2
    for seed in result["train_seeds"]:
        assert seen[seed, "candidate"] == seen[seed, "incumbent"]
        assert len(set(seen[seed, "candidate"])) == 32
    assert [q for q in queries[parent] if q[2] not in baseline_seeds] == queries[
        "M0"
    ] and queries[parent]
    for name in ("candidate", "incumbent"):
        assert set(evaluation_groups[name]) == set(evaluation_groups["baseline"])
        assert len(evaluation_groups[name]) == 64
        effect = result["teaching_effect"][name]
        assert effect["examples"] == 64 and effect["training_tokens"] > 0
        assert effect["generated_tokens"] > 0
    expected = scenario == "adopt"
    assert result["status"] == ("adopted" if expected else "unchanged")
    assert result["winner_key"] == (parent if expected else "M0")
    assert result["role"] == role and "winner" not in result
    assert result["changed_both_seeds"] == (scenario != "same_input")
    if expected:
        effect = result["teaching_effect"]["candidate"]
        assert effect["credit_gain"] > 0 and effect["gain_per_gpu_hour"] > 0
        assert (
            effect["gain_per_1k_train_tokens"] > effect["gain_per_1k_total_tokens"] > 0
        )
    assert read(live.META / "decision.json") == prior_strategy
    assert read(live.META / "role-decision.json") == result
    assert read(live.META / f"trial-{role}-000000001.json") == result
    assert "meta_dev-" not in dumps(result) and "check" not in dumps(result)
    assert not list(shadow.TRIALS.iterdir()) and not list(live.CKPT.iterdir())
    assert not list(live.QUEUE.iterdir())


@pytest.mark.parametrize("failure", ["budget", "bad_key", "overlap", "duplicate"])
def test_role_trial_failure_never_changes_teacher_or_recipe(
    sandbox, monkeypatch, failure
):
    request = dict(
        sandbox, role="teaching", incumbent_key="M0", candidate_key=sandbox["key"]
    )
    if failure == "budget":
        request["budget"] = 0
    if failure == "duplicate":
        request["candidate_key"] = "M0"
    if failure == "bad_key":
        request["candidate_key"] = "../external"
    monkeypatch.setattr(
        shadow,
        "load",
        lambda root, role, cfg: records("train" if failure == "overlap" else role),
    )
    write(live.META / "request.json", request)
    result = shadow.compare()
    assert result["status"] == "incomplete"
    assert result["winner_key"] == "M0"
    for k in ("role", "incumbent_key", "candidate_key", "generation"):
        assert result[k] == request[k]
    assert (
        result["parent"] == sandbox["key"]
        and not (live.META / "decision.json").exists()
    )
    assert not list(shadow.TRIALS.iterdir())


def test_primary_admission_guard():
    from rsi.medchem.common import SKILLS

    comparison = {
        "detailed_deltas": dict.fromkeys(
            ["topic/transcription", "topic/reassembly", "topic/estimation"], 0
        ),
        "delta": 0.1,
        "lower": 0.02,
        "seed_deltas": {"417": 0.09, "733": 0.11},
        "skill_deltas": dict.fromkeys(SKILLS, 0.1),
    }
    assert shadow.admission_reason(comparison) is None
    comparison["detailed_deltas"]["topic/estimation"] = -0.02
    assert shadow.admission_reason(comparison) == "primary_regression"
    del comparison["detailed_deltas"]["topic/estimation"]
    assert shadow.admission_reason(comparison) == "insufficient_coverage"


@pytest.mark.parametrize("e8", [False, True])
def test_resume_across_interrupted_evaluation_and_training(sandbox, monkeypatch, e8):
    request = dict(
        sandbox,
        recipe=asdict(live.Recipe().upgraded()),
        trial_id="a" * 32,
        slice_id="a" * 32,
        steps=16,
    )
    if e8:
        request.update(strategy_experiment=digest("E8"), applied_steps=254)
    write(live.META / "request.json", request)
    updates, cells = {}, set()
    interruption = ["reply", "step"]

    class Native:
        def __init__(self, *args):
            pass

        def ask(self, key, queries, check, *, on_reply, fresh):
            for index, (task, seed, _) in enumerate(queries):
                cell = (key, task.task_id, seed)
                assert cell not in cells
                cells.add(cell)
                if task.kind == "medchem_plan":
                    answer = '{"effective_lr":"low"}' if e8 else '{"field_loss":false}'
                elif updates.get(key) == "proposed":
                    answer = dumps(task.verifier_spec["expected"])
                else:
                    answer = "{}"
                on_reply(
                    index,
                    None,
                    {
                        "answer": answer,
                        "truncated": False,
                        "tokens": 4,
                        "seconds": 1,
                        "calls": 1,
                        "gpu_seconds": 1,
                    },
                )
                if len(cells) == 7 and interruption[0] == "reply":
                    interruption.pop(0)
                    raise TimeoutError()

    class Session:
        def __init__(self, *args, **kwargs):
            self.key = None

        def start(self, key):
            self.key = key

        def train_step(self, examples, lr, *, key, parent, metadata):
            assert self.key == parent
            if len(updates) == 4 and interruption:
                assert interruption.pop(0) == "step"
                raise TimeoutError()
            assert key not in updates
            updates[key] = metadata["arm"]
            self.key = key
            return {"tokens": 11}

    monkeypatch.setattr(shadow, "TrainerSession", Session)
    monkeypatch.setattr(shadow, "Fleet", Native)
    monkeypatch.setattr(shadow, "load", lambda root, role, cfg: records(role))
    monkeypatch.setattr(shadow, "wait_for_servers", lambda *a, **kw: None)
    monkeypatch.setattr(shadow, "stage_cache", lambda *a: None)
    monkeypatch.setattr(shadow, "train_runtime_seed", lambda seed: None)
    monkeypatch.setattr(shadow, "export_adapter", lambda *a: None)
    assert shadow.compare()["status"] == "paused"
    assert len(cells) == 7
    write(live.META / "request.json", dict(request, slice_id="b" * 32))
    assert shadow.compare()["status"] == "paused"
    assert len(updates) == 4
    write(live.META / "request.json", dict(request, slice_id="c" * 32))
    result = shadow.compare()
    assert result["status"] == "shortlisted"
    assert result["winner"] == request["recipe"]
    assert len(updates) == 64
    if e8:
        assert result["shortlist"]["effective_lr"] == "low"
        assert set(result["fields"]) <= set(live.ONLINE_FIELDS)
        assert read(live.META / "trial-e8-16-000000001.json") == result
    assert result["total_gpu_seconds"] >= result["gpu_seconds"]
    assert read(live.META / "slice-result.json") == result
    assert not (live.META / "decision.json").exists()


def test_retry_trial_uses_real_servable_draws_on_observable_sources(sandbox):
    from dataclasses import replace

    from rsi.medchem import stream
    from rsi.medchem.common import SKILLS, config

    cfg = config()
    base = live.Recipe().upgraded()
    budget = shadow.Budget(sandbox, live.settings()["meta"])
    samples = records("train")[:16]
    weak = dict.fromkeys(SKILLS, 0.5)

    class FixedDraws:
        n = 0
        expected = None

        def ask(self, key, queries, check, *, fresh):
            task, _, extra = queries[0]
            if self.expected is None:
                assert not stream._hidden(task)
                self.expected = task.verifier_spec["expected"]
            else:
                assert set(task.verifier_spec) == {"style", "draw"} and not extra
            assert key == sandbox["key"]
            self.n += 1
            success = self.n == 6 and not extra
            answer = dumps(self.expected) if success else str(self.n)
            return [{"answer": answer, "tokens": 5, "calls": 1}]

    outcomes = []
    for n in (4, 8):
        arm = replace(base, teacher=n)
        stats = Counter()
        rows = shadow.retry_material(
            sandbox, cfg, samples, 417, 0, weak, arm, FixedDraws(), budget, stats
        )
        for row in rows:
            sample = next(r for r in samples if r["group"] == row["source_id"])
            assert stream._restore(sample, row)
        outcomes.append(stats["rescued"])
    assert outcomes == [0, 1]


@pytest.mark.parametrize("wrong", [None, "other-build"])
def test_single_shot_trial_requires_verified_trainer_build(sandbox, monkeypatch, wrong):
    if wrong:
        sandbox["code"] = wrong
    else:
        sandbox.pop("code")
    write(live.META / "request.json", sandbox)
    monkeypatch.setattr(
        shadow, "_run", lambda *_: pytest.fail("wrong build entered worker")
    )
    out = shadow.compare()
    assert out["status"] == "incomplete" and out["reason"] == "IncompatibleTrial"
