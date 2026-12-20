"""Paired development trials with a mock GPU boundary and real curriculum."""

from collections import Counter, defaultdict
from dataclasses import asdict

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
        "key": digest("G1"),
        "generation": 1,
        "recipe": asdict(live.Recipe()),
        "history": [],
        "budget": 30000,
    }
    write(live.META / "request.json", request)
    return request


def test_real_comparison_uses_same_sources_isolated_arms(sandbox, monkeypatch):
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
            assert len(queries) == 64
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
