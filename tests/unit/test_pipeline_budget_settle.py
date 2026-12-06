"""Model requests and the budget ledger across resumes (RecordingClient, rsi/orchestrator/budget.py).

Review 4810501657: with a GPU budget of 0.1 s and a response that costs 0.25 s, the first run
stopped on the overrun with the response already stored; the same command again succeeded from
the stored response and the ledger showed nothing consumed."""
import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

from rsi.orchestrator.budget import Allotment, BudgetExceeded, BudgetLedger, GenerationBudget, Usage
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import State
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import RecordingClient, Runtime
from rsi.pipeline.testing import FakeModel, make_ctx
from rsi.serve.client import attempt_id_for
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Role

REPO = Path(__file__).resolve().parents[2]


class World:
    def __init__(self, tmp_path):
        self.root = tmp_path / "data"
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", ["inference.standard.max_tokens=100"])
        config, strategy = load_config(conf, str(self.root))
        reg = Registry(self.root)
        sv = Services(config, reg, ArtifactStore(self.root), StrategyStore(self.root), Lineage(reg))
        self.rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=lambda model: None)
        self.sid = sv.strategies.put(strategy)
        self.model = FakeModel(lambda call: "an answer")  # every response: 40 tokens, 0.25 GPU seconds

    def ctx(self, input_hash="s", **budgets):
        return make_ctx(self.root, State.STUDENT, parent="base", strategy_id=self.sid, input_hash=input_hash,
                        **budgets)

    def ask(self, ctx, task_id="t1", store=True):
        client = RecordingClient(self.rt, ctx, self.model, store=store)
        return asyncio.run(client.complete(task_id=task_id, prompt="p", config=self.rt.standard, seed=1, ckpt="base"))

    @property
    def ledger(self):
        return BudgetLedger(self.root / "orchestrator" / "gen_0000" / "budget.jsonl")


@pytest.mark.parametrize("limit", [{"stage": Allotment(gpu_s=0.1)}, {"generation": Allotment(gpu_s=0.1)}])
def test_a_response_past_the_budget_is_recorded_once_and_the_rerun_stops_too(tmp_path, limit):
    w = World(tmp_path)
    with pytest.raises(BudgetExceeded, match="gpu_s limit 0.1"):
        w.ask(w.ctx(**limit))
    (att,) = w.rt.registry.iter_records(Attempt, 0)  # the response is stored ...
    (line,) = w.ledger.entries()  # ... and what it consumed is in the ledger, under its attempt id
    assert (line["gpu_s"], line["tokens"], line["key"]) == (0.25, 40, att.attempt_id)
    # the same command with the same budget stops as well; it does not succeed from the stored response
    with pytest.raises(BudgetExceeded, match="gpu_s limit 0.1, already spent 0.25"):
        w.ask(w.ctx(**limit))
    # with a larger budget the stored response is reused, without a request and without a second charge
    out = w.ask(w.ctx(stage=Allotment(gpu_s=1.0), generation=Allotment(gpu_s=1.0)))
    assert out == att and len(w.model.calls) == 1 and w.ledger.total() == Usage(0.25, 40)


def test_a_stored_response_the_ledger_lacks_is_charged_when_it_is_reused(tmp_path):
    w = World(tmp_path)
    # stored, but never settled: a process that stopped in between, or a charge older code refused
    cfg = w.rt.standard
    att = Attempt(attempt_id=attempt_id_for(task_id="t1", ckpt="base", role=Role.student, config=cfg, level=0,
                                            seed=1),
                  task_id="t1", ckpt="base", role=Role.student, config=cfg, level=0, text="stored", n_api_calls=1,
                  out_tokens=30, wall_s=0.5, gpu_s=0.25, seed=1)
    w.rt.registry.put(att, gen=0)
    with pytest.raises(BudgetExceeded, match="stage STUDENT budget exceeded: gpu_s limit 0.1"):
        w.ask(w.ctx(stage=Allotment(gpu_s=0.1)))
    assert not w.model.calls and [(e["key"], e["gpu_s"]) for e in w.ledger.entries()] == [(att.attempt_id, 0.25)]
    # reused again (another execution, room enough): settled already, nothing more is entered
    assert w.ask(w.ctx(input_hash="s2", stage=Allotment(gpu_s=1.0))) == att
    assert w.ledger.total() == Usage(0.25, 30) and not w.model.calls


def test_responses_that_are_not_stored_are_charged_every_time(tmp_path):
    w = World(tmp_path)
    for _ in range(2):  # nothing is reused, so the same request sent twice consumed twice
        w.ask(w.ctx(), store=False)
    assert len(w.model.calls) == 2 and w.ledger.total() == Usage(0.5, 80)
    assert all("key" not in e for e in w.ledger.entries())


def test_a_generation_begun_by_code_without_settlement_keys_reuses_as_it_did(tmp_path):
    w = World(tmp_path)
    w.ask(w.ctx())
    lines = w.ledger.entries()
    w.ledger.path.write_text("".join(json.dumps({k: v for k, v in e.items() if k not in ("key", "v")}) + "\n"
                                     for e in lines))  # as the older code wrote them
    assert w.ask(w.ctx(input_hash="s2", stage=Allotment(gpu_s=0.1))).text == "an answer"  # presumed settled
    assert w.ledger.total() == Usage(0.25, 40)
    w.ask(w.ctx(input_hash="s3"), task_id="t2")  # a new response is entered all the same
    assert w.ledger.total() == Usage(0.5, 80)


def test_the_stage_allotment_covers_every_process_of_an_execution(tmp_path):
    ledger = BudgetLedger(tmp_path / "b.jsonl")
    gb = GenerationBudget(Allotment(), {"TRAIN": Allotment(gpu_s=10)}, ledger)
    gb.open("TRAIN", "h").charge(gpu_s=6)
    again = gb.open("TRAIN", "h")  # a rerun after a crash, or the other container after a hand-over
    assert again.remaining().gpu_s == 4 and again.spent == Usage() and again.stage_spent == Usage(6, 0)
    with pytest.raises(BudgetExceeded, match="stage TRAIN"):
        again.charge(gpu_s=5)
    again.charge(gpu_s=4)  # exactly the limit: the execution may still be continued
    assert gb.open("TRAIN", "h").remaining().gpu_s == 0
    with pytest.raises(BudgetExceeded, match="stage TRAIN"):
        gb.open("TRAIN", "h").settle(gpu_s=0.5)  # spent already: entered, then refused
    assert ledger.total() == Usage(10.5, 0)
    with pytest.raises(BudgetExceeded, match="stage TRAIN budget exceeded: gpu_s limit 10, already spent 10.5"):
        gb.open("TRAIN", "h")  # past its allotment: not started again with the same limit
    assert gb.open("TRAIN", "other").remaining().gpu_s == 10  # another execution has its own
    b = gb.open("EVAL", "e")
    b.settle("k", tokens=5)
    b.settle("k", tokens=5)  # a key is entered once
    assert ledger.by_state()["EVAL"] == Usage(0, 5) and gb.open("EVAL", "e2").settled("k")


def test_a_budget_that_only_charges_keeps_working(tmp_path):
    """A budget without settlement (a meta trial's meter wraps one) is charged for new responses."""
    w = World(tmp_path)

    class Meter:
        def __init__(self):
            self.charged = []

        def check(self, **kw):
            pass

        def charge(self, **kw):
            self.charged.append(kw)

    meter = Meter()
    ctx = dataclasses.replace(w.ctx(), budget=meter)
    w.ask(ctx)
    w.ask(ctx)  # reused: free, as before
    assert meter.charged == [{"tokens": 40, "gpu_s": 0.25}]
