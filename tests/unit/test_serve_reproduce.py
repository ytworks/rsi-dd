"""A successful restore requires both a disk reload and enough paired evidence."""
import dataclasses
from types import SimpleNamespace

import pytest

from rsi.eval.harness import ItemResult
from rsi.orchestrator.stages import StageFailure, State
from rsi.pipeline.testing import BoxHarness
from rsi.serve import reproduce as rp


def _answers(n, correct):
    return [ItemResult(task_id=f"q{i}", domain="d", cluster=f"group{i}", seed=0, difficulty=None,
                       ckpt="a", correct=correct, out_tokens=3, wall_s=1.0) for i in range(n)]


def test_noninferiority_requires_enough_complete_independent_pairs():
    small = rp.compare(_answers(4, True), _answers(4, False))
    assert small["loss_p_value"] == 0.0625 and small["status"] == "inconclusive" and not small["reproduced"]
    repeated = [dataclasses.replace(row, seed=s) for s in range(50) for row in _answers(4, True)]
    assert rp.compare(repeated, repeated)["status"] == "inconclusive"
    relabelled = [dataclasses.replace(row, cluster=f"group{i}") for i, row in enumerate(repeated)]
    assert rp.compare(relabelled, relabelled)["status"] == "inconclusive"
    ref = _answers(32, True)
    perfect = rp.compare(ref, ref)
    assert perfect["reproduced"] and perfect["lower"] > -perfect["noninferiority_margin"]
    worse = rp.compare(ref, _answers(32, False))
    assert worse["status"] == "degraded" and worse["upper"] < -worse["noninferiority_margin"]
    assert not rp.compare(ref, ref[:-1])["reproduced"]
    assert not rp.compare(ref, [*ref, ref[-1]])["reproduced"]
    assert not rp.compare(ref, [*ref[:-1], dataclasses.replace(ref[-1], failed=True)])["reproduced"]


def test_reference_counts_one_question_per_source_including_revisions():
    materials = [SimpleNamespace(id=k, meta={"_component": group}) for k, group in
                 [("q", "doc"), ("copy", "doc"), ("new", "doc2")]]
    tasks = [SimpleNamespace(task_id=str(i), verifier_spec=spec) for i, spec in enumerate([
        {"operator_item": "q"}, {"shown": [{"material_id": "copy"}]}, {"material_ids": ["new"]}, {}, {}])]
    assert rp._independent_domain_tasks(tasks, materials) == [tasks[0], tasks[2], tasks[3]]


@pytest.fixture
def built(tmp_path):
    harness = BoxHarness(tmp_path)
    harness.answers = {task.task_id: task.verifier_spec["answer"] for task in rp._procedural_tasks(0)}
    assert harness.runner.run(0, until=State.BUILD).candidate_ckpt
    harness.replica.calls.clear()
    return harness


@pytest.mark.parametrize("loaded", [False, True])
def test_reproduce_loads_from_disk_even_when_already_listed(built, loaded):
    if not loaded:
        built.replica.served = {built.config.base_model}
    report = rp.reproduce(built.rt, "cand:0")
    assert [op[0] for op in built.replica.calls] == (["unload", "load"] if loaded else ["load"])
    assert report["status"] == "reproduced"
    built.wrong = lambda call: True
    assert rp.reproduce(built.rt, "cand:0")["status"] == "degraded"


@pytest.mark.parametrize("failure", ["unload", "still_present", "disconnected"])
def test_a_failed_unload_or_unavailable_replica_cannot_count_as_reproduced(built, failure):
    def fail(*args):
        raise TimeoutError("replica offline")

    if failure == "disconnected":
        built.rt.list_models = fail
    else:
        built.rt.unload_adapter = fail if failure == "unload" else lambda *args: None
    before = len(built.pool.calls)
    with pytest.raises(StageFailure, match="failed to reload"):
        rp.reproduce(built.rt, "cand:0")
    assert not built.replica.calls and len(built.pool.calls) == before
