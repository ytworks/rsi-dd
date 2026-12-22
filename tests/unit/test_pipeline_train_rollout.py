"""rsi.pipeline.rollout: samples, OPSD / GRPO records, the dev-split probe's stopping rule."""
import json
from types import SimpleNamespace

import pytest

from rsi.eval.holdout_gen import split_of
from rsi.orchestrator.budget import Allotment, BudgetExceeded
from rsi.orchestrator.stages import StageFailure, State
from rsi.pipeline import rollout as ro
from rsi.pipeline.testing import FakeModel, make_ctx
from rsi.store.schemas import InferenceConfig, Task
from rsi.train.data import Rollout

CONFIG = InferenceConfig(reasoning_effort=0.7, max_tokens=100)


def task(i):
    return Task(task_id=f"t{i}", gen=0, domain="code", kind="deduction", prompt=f"What is {i} + {i}?",
                verifier_spec={"type": "exact", "answer": 2 * i}, proposer_ckpt="p", seed=i)


def item(i, **kw):
    return ro.Item(exp_id=f"e{i}", task=task(i), answer=str(2 * i), reasoning=f"{i} twice", **kw)


def sample(i, index=0, **kw):
    return {"task_id": f"t{i}", "index": index, "answer": str(2 * i), "reasoning": "think", "out_tokens": 10,
            "complete": True, "passed": True, "flags": [], "source": "sampled", **kw}


# ---------------------------------------------------------------- records

def test_teacher_sees_the_prompt_and_then_the_verified_solution():
    (m,) = ro.teacher_messages("PROMPT", "42")
    assert m == {"role": "user", "content": "PROMPT" + ro.PRIVILEGED_HEADER + "42" + ro.PRIVILEGED_FOOTER}
    (m,) = ro.teacher_messages("PROMPT", "42", "because")
    assert "Reasoning:\nbecause\n\nAnswer:\n42" in m["content"] and m["content"].startswith("PROMPT")


def test_opsd_rollouts_keep_truncated_samples_and_drop_empty_ones():
    items = [item(1), item(2), item(3)]
    samples = [sample(1), sample(2, complete=False, answer="", reasoning="half a thou"),
               sample(3, answer="", reasoning=None), sample(9),  # no text; not a selected task
               sample(3, 1, tool_calls=True)]  # an answer with tool calls is never a training record
    rollouts = ro.opsd_rollouts(items, samples, effort="medium", round_no=2)
    assert [r.id for r in rollouts] == ["e1:r2:0", "e2:r2:0"] and all(isinstance(r, Rollout) for r in rollouts)
    full, cut = rollouts
    assert full.messages == ({"role": "user", "content": "What is 1 + 1?"},) and full.complete
    assert full.teacher_messages[0]["content"].endswith(ro.PRIVILEGED_HEADER + "2" + ro.PRIVILEGED_FOOTER)
    assert not cut.complete and cut.answer == "" and cut.output_text().endswith("half a thou")  # the block stays open
    assert "1 twice" not in full.teacher_messages[0]["content"]
    with_reasoning = ro.opsd_rollouts(items[:1], samples[:1], effort="medium", round_no=1, privileged_reasoning=True)
    assert "1 twice" in with_reasoning[0].teacher_messages[0]["content"]


def test_grpo_reward_and_groups():
    assert ro.grpo_reward(True, 0, 1000, 0.1) == 1.0 and ro.grpo_reward(True, 500, 1000, 0.1) == pytest.approx(0.95)
    assert ro.grpo_reward(False, 0, 1000, 0.1) == 0.0 and ro.grpo_reward(True, 5000, 1000, 0.5) == 0.0
    samples = [sample(1, 0, out_tokens=100), sample(1, 1, passed=False), sample(2, 0), sample(2, 1)]
    lines = ro.grpo_rollouts([item(1), item(2)], samples, effort="medium", round_no=1, b_std=1000, lambda_len=0.5)
    assert [(ln["group"], ln["reward"]) for ln in lines] == [("t1", 0.95), ("t1", 0.0), ("t2", 0.995), ("t2", 0.995)]
    assert lines[0]["messages"] == [{"role": "user", "content": "What is 1 + 1?"}] and lines[0]["id"] == "e1:r1:0"
    assert ro.mixed_groups(lines) == 1 and ro.mixed_groups(lines[2:]) == 0
    assert ro.grpo_rollouts([item(1)], [sample(1, tool_calls=True)], effort="medium", round_no=1, b_std=1000,
                            lambda_len=0.1) == []
    with pytest.raises(ValueError, match="has no verdict"):
        ro.grpo_rollouts([item(1)], [sample(1, passed=None)], effort="medium", round_no=1, b_std=1000, lambda_len=0.1)


def test_stopping_rule_and_best_round():
    assert ro.best_round([0.5, 0.7, 0.7, 0.6]) == 1  # the earlier round on a tie
    assert not ro.stop_after([], 1) and not ro.stop_after([0.5], 1) and not ro.stop_after([0.5, 0.6], 1)
    assert ro.stop_after([0.5, 0.5], 1) and ro.stop_after([0.6, 0.5], 1)
    assert not ro.stop_after([0.6, 0.5], 2) and ro.stop_after([0.6, 0.5, 0.6], 2)
    assert not ro.stop_after([0.6, 0.5, 0.7], 2)
    with pytest.raises(ValueError):
        ro.best_round([])


def test_probe_tasks_are_dev_split_only():
    tasks = ro.probe_tasks(7, 1)
    assert tasks and all(t.task_id.startswith("dev-") and split_of(t.prompt) == "dev" for t in tasks)
    assert [t.task_id for t in ro.probe_tasks(7, 1)] == [t.task_id for t in tasks]
    assert {t.domain for t in ro.probe_tasks(7, 1, ["number_theory"])} == {"number_theory"}
    assert ro.PROBE_SPLIT == "dev"


# ---------------------------------------------------------------- sampling

class Server:
    """A fake model: answers 2 * i for task t<i>; fails or is cut off for chosen tasks."""

    def __init__(self, fail=(), cut=()):
        self.fail, self.cut, self.models = set(fail), set(cut), []

    def factory(self, model):
        def answer(call):
            if call["task_id"] in self.fail:
                return ConnectionError("refused")
            i = int(call["task_id"][1:])
            return ("partial", CONFIG.max_tokens) if call["task_id"] in self.cut else (str(2 * i), 10)

        m = FakeModel(answer, model=model, reasoning="thinking it over")
        self.models.append(m)
        return m

    @property
    def calls(self):
        return [c for m in self.models for c in m.calls]


def runtime(server):
    return SimpleNamespace(client_factory=server.factory, verify_concurrency=4, urls=("http://fake/v1",))


def ctx(tmp_path, **kw):
    return make_ctx(tmp_path, State.TRAIN, parent="base", strategy_id="s", **kw)


def test_sample_rollouts_records_reasoning_and_truncation_and_charges_the_budget(tmp_path):
    server = Server(cut={"t2"})
    c = ctx(tmp_path)
    recs = ro.sample_rollouts(runtime(server), c, model="rsi-abc", ckpt="base+rsi-abc", tasks=[task(1), task(2)], k=2,
                              config=CONFIG, seed=5, verify=False, cache_dir=c.work_dir / "samples")
    assert [(r["task_id"], r["index"]) for r in recs] == [("t1", 0), ("t1", 1), ("t2", 0), ("t2", 1)]
    assert recs[0] == {"task_id": "t1", "index": 0, "answer": "2", "reasoning": "thinking it over", "out_tokens": 10,
                       "complete": True, "passed": None, "flags": [], "source": "sampled", "tool_calls": False}
    assert not recs[2]["complete"] and recs[2]["out_tokens"] == CONFIG.max_tokens
    calls = server.calls
    assert {x["model"] for x in calls} == {"rsi-abc"} and {x["ckpt"] for x in calls} == {"base+rsi-abc"}
    assert len({x["seed"] for x in calls}) == 4 and all(x["config"] == CONFIG for x in calls)
    assert c.budget.spent.tokens == 10 + 10 + 100 + 100 and c.budget.spent.gpu_s == pytest.approx(4 * 0.25)


def test_sample_rollouts_continues_with_the_missing_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "CHUNK_TASKS", 2)
    tasks = [task(i) for i in range(1, 6)]  # chunks: t1 t2 | t3 t4 | t5
    server = Server(fail={"t3", "t4"})
    c = ctx(tmp_path)
    kw = dict(model="m", ckpt="c", tasks=tasks, k=1, config=CONFIG, seed=1, verify=False, cache_dir=c.work_dir / "s")
    with pytest.raises(StageFailure, match="2 of 2 rollout requests to 'm' failed"):
        ro.sample_rollouts(runtime(server), c, **kw)
    assert sorted(p.name for p in (c.work_dir / "s").iterdir()) == ["chunk-00000.jsonl"]
    first = [json.loads(x) for x in (c.work_dir / "s" / "chunk-00000.jsonl").read_text().splitlines()]
    server2 = Server()
    recs = ro.sample_rollouts(runtime(server2), c, **kw)
    assert [x["task_id"] for x in server2.calls] == ["t3", "t4", "t5"]  # the finished chunk is not requested again
    assert recs[:2] == first and [r["task_id"] for r in recs] == ["t1", "t2", "t3", "t4", "t5"]
    # a few failed requests are tolerated: the sample is simply missing
    monkeypatch.setattr(ro, "CHUNK_TASKS", 64)
    monkeypatch.setattr(ro, "MAX_FAILED_FRACTION", 0.5)
    c2 = ctx(tmp_path, input_hash="h2")
    recs = ro.sample_rollouts(runtime(Server(fail={"t3"})), c2, **{**kw, "cache_dir": c2.work_dir / "s"})
    assert [r["task_id"] for r in recs] == ["t1", "t2", "t4", "t5"]


def test_sample_rollouts_stops_at_the_budget(tmp_path):
    c = ctx(tmp_path, stage=Allotment(tokens=250))  # room for two requests' worst case (100 each), not three
    server = Server()
    with pytest.raises(BudgetExceeded):
        ro.sample_rollouts(runtime(server), c, model="m", ckpt="c", tasks=[task(i) for i in range(1, 30)], k=1,
                           config=CONFIG, seed=1, verify=False, cache_dir=c.work_dir / "s")
    assert not list((c.work_dir / "s").glob("*.jsonl")) and c.budget.spent.tokens <= 250


def test_overrun_response_is_cached_and_settled_once_before_stopping(tmp_path):
    from rsi.orchestrator.budget import BudgetLedger, Usage

    server = Server()
    c = ctx(tmp_path, stage=Allotment(gpu_s=0.1))
    kw = {"model": "m", "ckpt": "c", "tasks": [task(1)], "k": 1, "config": CONFIG, "seed": 1,
          "verify": False, "cache_dir": c.work_dir / "s"}
    for _ in range(2):
        with pytest.raises(BudgetExceeded):
            ro.sample_rollouts(runtime(server), c, **kw)
    ledger = BudgetLedger(tmp_path / "orchestrator/gen_0000/budget.jsonl")
    assert len(server.calls) == 1 and ledger.total() == Usage(0.25, 10)
    resumed = ctx(tmp_path, stage=Allotment(gpu_s=1.0))
    assert ro.sample_rollouts(runtime(server), resumed, **kw)[0]["answer"] == "2"
    assert len(server.calls) == 1 and ledger.total() == Usage(0.25, 10)
