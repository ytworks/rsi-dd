"""One fresh draw on each of eight public development questions for a smoke run."""

import argparse
import time
from pathlib import Path
from statistics import mean

from rsi.store.schemas import derive_seed

from . import blind, evaluation, native_io, tasks
from .common import config, digest, dumps, write

PUBLIC = Path("/public")
STATE = Path("/evalstate")
N = 8
SEED = 53


def run(key):
    evaluation.validate_key(key)
    cfg = config()
    records = evaluation.load(PUBLIC, "train_dev", cfg)
    cohort = evaluation.task_set(records, "train_dev", cfg["seed"])[:N]
    if len({task.task_id for task in cohort}) != N:
        raise ValueError("expected eight distinct public questions")

    queries = []
    questions = []
    for task in cohort:
        evaluation.validate_unassisted(task)
        # Student and teacher share this view. Keep labels local to scoring.
        visible = blind.view(task)
        policy = native_io.policy_hash(cfg, task.kind)
        question = native_io.question(task, policy)
        if (
            set(visible.verifier_spec) != {"draw", "style"}
            or question != native_io.question(visible, policy)
            or tasks.messages(task) != tasks.messages(visible)
        ):
            raise ValueError("removing the verifier changed the public question")
        seed = derive_seed("medchem-inference", task.task_id, SEED)
        queries.append((visible, seed, ""))
        questions.append(question)

    inputs = digest(
        [
            (task.task_id, q.question_id, seed)
            for (task, seed, _), q in zip(queries, questions, strict=True)
        ]
    )
    rows = {}

    def finished(index, query, reply):
        if not 0 <= index < N or index in rows or query != queries[index]:
            raise ValueError("unexpected probe reply")
        native_io.verify(questions[index], key, query[1], reply)
        ids = reply["ids"]
        if not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("missing or invalid generated token IDs")
        score = evaluation.score_reply(cohort[index], SEED, reply)
        rows[index] = {
            "primary": score["primary"],
            "exact": score["passed"],
            "invalid": score["invalid"],
            "trunc": score["truncated"],
            "thoughts": bool(reply["reasoning"].strip()),
            "tokens": score["tokens"],
            "calls": score["calls"],
            "seconds": score["seconds"],
            "gpu_seconds": score["gpu_seconds"],
            "reasoning_tokens": score["reasoning_tokens"],
        }
        progress = {"key": key, "done": len(rows), "index": index, **rows[index]}
        print(dumps(progress), flush=True)

    fleet = evaluation.Fleet(cfg, "/ckpt", STATE / "probe", evaluation=True)
    evaluation.wait_for_servers(fleet)
    start = time.monotonic()
    fleet.ask(key, queries, lambda: None, fresh=True, on_reply=finished)
    if len(rows) != N:
        raise ValueError("incomplete probe")
    result = {
        "key": key,
        "seconds": time.monotonic() - start,
        "n": len(rows),
        "inputs": inputs,
        "primary": mean(r["primary"] for r in rows.values()),
    }
    for field in (
        "exact",
        "invalid",
        "tokens",
        "calls",
        "trunc",
        "thoughts",
        "gpu_seconds",
    ):
        result[field] = sum(r[field] for r in rows.values())
    counts = [r["reasoning_tokens"] for r in rows.values()]
    result["reasoning_tokens"] = None if None in counts else sum(counts)
    write(STATE / (key + ".json"), result)
    print(dumps(result), flush=True)


def check_assets(hf=Path("/hf"), marker=Path("/ready.json")):
    from .prepare import SOURCE_PINS, read, verify_models

    ready = read(marker)
    if ready["models"] != {repo: rev for repo, rev, *_ in SOURCE_PINS}:
        raise ValueError("unrecognized model revisions")
    if ready["files"] != verify_models(hf):
        raise ValueError("changed model assets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--key")
    mode.add_argument("--assets", action="store_true")
    args = parser.parse_args()
    if args.assets:
        check_assets()
    else:
        run(args.key)
