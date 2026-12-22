"""A stopped training ledger and tiny synthetic files. No model or GPU needed."""

import hashlib
import json
import sqlite3
import struct
import zlib
from contextlib import closing

import pytest

from rsi.continuous.experiments import fingerprint
from rsi.continuous.ledger import Ledger, encode
from rsi.store.schemas import Task
from scripts.medchem_verify_metrics import training_summary


def commit(root, step, *, update=None, epoch=None, weights=None):
    (root / "state").mkdir(exist_ok=True)
    recipe = {"native_learning": True}
    profile = "native-outcome-and-kd-v4"
    ledger = Ledger(root / "state/ledger.db", "test", recipe)
    state = ledger.begin(epoch or str(step), 1)
    parent = state["latest"]
    examples, ids, admissions, details = [], [], [], []
    for i in range(16):
        task = Task(
            task_id=f"private-task-{i}",
            group_id=f"private-group-{i}",
            prompt="private prompt Δ",
            kind="medchem",
            domain="medchem",
            verifier_spec={},
            gen=step,
            proposer_ckpt=parent,
            seed=i,
        )
        native = None
        if step == 2 and i < 2:
            native = {
                "trials": [
                    {"valid": True, "exact": True, "reasoning": "private trace"},
                    {"valid": True, "exact": False, "reasoning": "private reply"},
                ]
            }
        example = {
            "task": task.model_dump(mode="json"),
            "answer": "private label",
            "native": native,
            "reasoning": None,
            "privileged": None,
            "sampled_ids": None,
            "feedback": None,
        }
        examples.append(example)
        parts = [task.digest(), example["answer"], None, None, None, None]
        ids.append(fingerprint(parts + ([native] if native else [])))
        admissions.append(
            {
                "source_id": task.group_id,
                "task_id": task.task_id,
                "origin": "self" if native else "reference",
            }
        )
        details.append({"thinking_tokens": 0})
    reasons = ["admitted", "admitted", "capacity"] if step == 2 else []
    audit = {
        "admissions": admissions,
        "queue_reasons": {"admitted": 2, "capacity": 1} if reasons else {},
        "queue_events": [{"reason": r, "row_id": "private-id"} for r in reasons],
    }
    metadata = {
        "generation": step,
        "identity": "test",
        "reference_key": parent,
        "recipe": recipe,
        "loss_profile": profile,
    }
    batch = dict(
        **metadata,
        step=step,
        parent=parent,
        ordered_ids=ids,
        counts={"reference": 14, "self": 2} if reasons else {"reference": 16},
        cursor={"last": audit},
        used=[],
    )
    key = fingerprint(batch)
    batch.update(key=key, examples=examples)
    weights = weights or bytes([step])
    metrics = {
        "step": step,
        "steps": 1,
        "examples": 16,
        "loss": 2.1,
        "loss_profile": profile,
        "peft": hashlib.sha256(b"{}" + weights).hexdigest(),
        "grad_norm": 1.1,
        "parameter_delta_l2": 0.001,
        "tokens": 300,
        "per_example": details,
        "thinking_tokens": 0,
        "thinking_examples": 0,
        "native_learned": [],
        "oom_retry_index": None,
    }
    if step == 2:
        details[0].update(
            thinking_tokens=19,
            reasoning_components={"pair": {"tokens": 19, "weight": 0.025}},
        )
        metrics.update(
            thinking_examples=1,
            thinking_tokens=19,
            pair_tokens=19,
            pair_examples=1,
            native_learned=["private-group-0"],
            kd_same_weights=1,
            oom_retry_index=1,
            pair_oom_fallback=1,
        )
    metrics.update(update or {})
    ledger.reserve(batch)
    ledger.commit(batch, metrics, 1)
    ledger.db.close()

    folder = root / "ckpt" / key
    (folder / "adapter").mkdir(parents=True)
    (folder / "adapter/adapter_model.safetensors").write_bytes(
        struct.pack("<Q", 2) + b"{}" + weights
    )
    (folder / "adapter/adapter_config.json").write_bytes(b"{}")
    (folder / "optimizer.pt").write_bytes(b"state")
    binding = {
        "key": key,
        "step": step,
        "parent": parent,
        "ordered_ids": ids,
        "metrics": metrics,
        "metadata": dict(metadata, batch=key),
        "examples": 16,
        "dropped": 0,
        "peft": metrics["peft"],
        "peft_config": hashlib.sha256(b"{}").hexdigest(),
        "optimizer": hashlib.sha256(b"state").hexdigest(),
    }
    (folder / "train_binding.json").write_text(
        encode(dict(binding, manifest_hash=fingerprint(binding)))
    )
    return folder


def test_stopped_run_reads_only_committed_gradient_counts(tmp_path):
    first = commit(tmp_path, 1)
    initial = training_summary(tmp_path, 1)
    assert initial["parent"] == "M0" and initial["counts"] == {"reference": 16}
    assert initial["reasoning_tokens"] == initial["native_learned"] == 0
    second = commit(tmp_path, 2)
    ledger = tmp_path / "state/ledger.db"
    before = ledger.read_bytes()
    stats = training_summary(tmp_path, 2)
    assert list(ledger.parent.iterdir()) == [ledger] and ledger.read_bytes() == before
    assert stats["key"] == second.name and stats["parent"] == first.name
    assert stats["step"] == stats["generation"] == 2
    assert stats["native_examples"] == 2 and stats["native_draws"] == 4
    assert stats["reasoning_tokens"] == stats["pair_tokens"] == 19
    assert stats["native_learned"] == 1 and stats["learned_by_origin"] == {"self": 1}
    assert stats["kd_tokens"] == 0 and stats["kd_same_weights"] == 1
    assert stats["oom_retry"] and stats["pair_oom_fallback"] == 1
    assert stats["queue_reasons"]["capacity"] == 1
    assert "private" not in json.dumps(stats)
    with pytest.raises(ValueError, match="number of training commits"):
        training_summary(tmp_path, 1)


def test_two_losses_on_one_example_count_as_one_learned_source(tmp_path):
    commit(tmp_path, 1)
    detail = {
        "thinking_tokens": 26,
        "reasoning_components": {
            "pair": {"tokens": 19, "weight": 0.0125},
            "kd": {"tokens": 7, "weight": 0.0125},
        },
    }
    commit(
        tmp_path,
        2,
        update={
            "thinking_tokens": 26,
            "kd_tokens": 7,
            "kd_examples": 1,
            "kd_same_weights": 0,
            "per_example": [detail] + [{"thinking_tokens": 0}] * 15,
        },
    )
    stats = training_summary(tmp_path, 2)
    assert stats["reasoning_tokens"] == 26
    assert (
        stats["native_learned"] == stats["kd_examples"] == stats["pair_examples"] == 1
    )


@pytest.mark.parametrize("name", ["loss", "grad_norm", "parameter_delta_l2"])
def test_nonfinite_update(tmp_path, name):
    commit(tmp_path, 1)
    with closing(sqlite3.connect(tmp_path / "state/ledger.db")) as db, db:
        row = json.loads(db.execute("SELECT body FROM steps").fetchone()[0])
        row["metrics"][name] = row["state"]["metrics"][name] = float("inf")
        db.execute("UPDATE steps SET body=?", (json.dumps(row),))
    with pytest.raises(ValueError, match=name):
        training_summary(tmp_path, 1)


@pytest.mark.parametrize(
    "update",
    [
        {"grad_norm": 0},
        {"parameter_delta_l2": -1},
        {"parameter_delta_l2": True},
        {"examples": 15},
        {"steps": 2},
        {"thinking_tokens": 900},
        {"native_learned": ["private-group-1"]},
        {"kd_tokens": 17},
    ],
)
def test_reject_unsubstantiated_metrics(tmp_path, update):
    commit(tmp_path, 1, update=update)
    with pytest.raises(ValueError):
        training_summary(tmp_path, 1)


@pytest.mark.parametrize(
    "damage",
    ["pending", "parent", "history", "binding", "optimizer", "weights", "epoch"],
)
def test_recheck_first_commit_after_restart(tmp_path, damage):
    first = commit(tmp_path, 1)
    commit(
        tmp_path,
        2,
        epoch="1" if damage == "epoch" else "2",
        weights=b"\x01" if damage == "weights" else None,
    )
    with closing(sqlite3.connect(tmp_path / "state/ledger.db")) as db, db:
        if damage == "pending":
            db.execute("INSERT INTO pending VALUES(1,'{}')")
        elif damage == "parent":
            db.execute("UPDATE steps SET parent='unrelated' WHERE step=1")
        elif damage == "history":
            # A replaced example with a fresh history checksum still disagrees
            # with the ordered example IDs recorded by the trainer.
            row = json.loads(
                db.execute("SELECT body FROM steps WHERE step=1").fetchone()[0]
            )
            examples = Ledger.read_training_examples(db, 1)
            examples[0]["answer"] = "changed"
            data = {
                "key": first.name,
                "examples": examples,
                "ordered_ids": row["ordered_ids"],
            }
            row["training_history_hash"] = fingerprint(data)
            db.execute("UPDATE steps SET body=? WHERE step=1", (encode(row),))
            db.execute(
                "UPDATE training_history SET payload=? WHERE step=1",
                (zlib.compress(encode(data).encode()),),
            )
        elif damage == "binding":
            path = first / "train_binding.json"
            binding = json.loads(path.read_text())
            del binding["manifest_hash"]
            binding["ordered_ids"].reverse()
            path.write_text(encode(dict(binding, manifest_hash=fingerprint(binding))))
        elif damage == "optimizer":
            (first / "optimizer.pt").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        training_summary(tmp_path, 2)
