"""Native exploration is an issue-time policy, witnessed by a committed draw."""

import pytest

pytest.importorskip("rdkit")
from test_live import active, run  # noqa: F401
from test_turns import PROC
from test_verified_experience import reply

from rsi.continuous.experiments import has_strategy_evidence, spec
from rsi.medchem import live, teacher
from rsi.medchem.common import config, digest, dumps, write


@pytest.mark.parametrize("limit,score", [(1, 0.5), (3, 0.5), (3, 0.95)])
def test_exploration_waits_for_a_consumed_changed_budget(run, limit, score):  # noqa: F811
    run.trainer.proc = PROC
    ctrl = run.connect()
    ledger = ctrl.ledger
    live.initialize_policy(ledger, ledger.state(), spec("adaptive", 0, "M0", 32, 417))
    ctrl.tick(active)
    ctrl.tick(active)
    parent = ledger.state()["recipe"]
    winner = dict(parent, exploration=limit)
    write(
        live.META / "decision.json",
        {
            "generation": 1,
            "status": "adopted",
            "trial_id": "draws",
            "intervention": "exploration",
            "steps": 128,
            "evaluation_split": "meta-confirm-v1",
            "evaluation_sources": 256,
            "train_seeds": [417, 733],
            "eval_seeds": [53, 97],
            "winner": winner,
            "parent_recipe": digest(parent),
            "arms": {"incumbent": parent, "proposed": winner},
            "comparison": {
                "joint_objectives": {
                    "paired": {"lower": 0.01},
                    "pareto_gain": True,
                    "replicated": True,
                }
            },
        },
    )
    ctrl.tick(active)
    state = ledger.state()
    configured = state["strategy_configured"]
    assert configured["configured_step"] == 3 and "strategy_applied" not in state
    cfg = config()
    policy = live.Recipe(**winner)
    jobs = teacher.assignments(run.sources, cfg, state, policy, live.latest_weak(), 0)
    job = next(x for x in jobs if not x["planned"])
    case = next(c for c in run.sources if c["group"] == job["source"])
    answer = dumps(teacher.build(job, case, "M0").verifier_spec["expected"])
    rows, pending = [], []

    def ask(*_):
        return "M0", reply(answer, "raw")

    def enqueue(kind, job):
        pending.append((kind, job))
        return True

    teacher.student(dict(job, score=score), case, cfg, ask, rows.append, enqueue)
    if pending:
        ((kind, issued),) = pending
        # Completion must retain the issued policy even if the worker now
        # sees a different limit.
        teacher.assist(kind, issued, case, cfg, ask, rows.append, live.Recipe(**parent))
    (row,) = rows
    assert row["recipe"]["exploration_policy"] == digest(configured)
    write(live.QUEUE / "1/ready" / (row["id"] + ".json"), row)
    excluded = ctrl.provider.reserve(state, {row["task_id"]})
    assert "strategy_applied" not in excluded
    write(live.QUEUE / "1/ready" / (row["id"] + ".json"), row)
    batch = ctrl.provider.reserve(state, set())
    assert batch["used"] == [row["id"]]
    if score == 0.95:
        assert row["attempts"] == 1 and "strategy_applied" not in batch
        return
    receipt = batch["strategy_applied"]
    assert receipt["row_ids"] == batch["used"]
    assert receipt["native_draws"] == 1 + limit
    for bad in (
        {"issued_step": 2},
        {"issued_step": 4},
        {"exploration_policy": "stale"},
        {"mastery": 0.95, "native_draws": 1},
        {"native_draws": 3},
        {"exploration": 2},
    ):
        assert not has_strategy_evidence(receipt | bad, configured)
    ledger.reserve(dict(batch, used=[]))
    with pytest.raises(ValueError, match="exploration material"):
        ledger.commit(ledger.pending(), {"step": 4, "loss": 1.0}, 2)
    ledger.abandon("test")
    ledger.reserve(batch)
    assert "strategy_applied" not in ledger.state()
    ctrl.tick(active)
    assert ledger.state()["strategy_applied"] == receipt
    assert ledger.state()["strategy_changes"] == 1
