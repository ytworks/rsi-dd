"""Final train_dev comparison for a completed, isolated development branch.

The host owns the branch lease and finishes both exports before running this
entry point on generate2. This worker writes no state, promotions or requests.
"""

from __future__ import annotations

import fcntl

from rsi.continuous.experiments import validate
from rsi.store.schemas import derive_seed

from . import assessment, champion, development_split, diagnostic_report, live
from .common import MODEL_REV, VERSION, config, digest, dumps, read, sha, write
from .data import load
from .evaluation import breakdown, forecast_comparison, paired, score_reply, task_set
from .inference import Fleet, validate_key, wait_for_servers


def _tip():
    branch = validate(read(live.STATE / "branch.json"))
    current = read(live.STATE / "current.json")
    if (
        read(live.SERVE / "development.json") != branch
        or current.get("experiment") != branch["experiment"]
        or current.get("experiment_seed") != branch["seed"]
        or type(current.get("step")) is not int
        or current["step"] != branch["start_step"] + branch["updates"]
        or current["latest"] in ("M0", branch["parent"])
    ):
        raise ValueError("expected the final step of the selected development branch")
    validate_key(branch["parent"])
    validate_key(current["latest"])
    return branch, current["latest"], current["step"]


def _adapter(key, step):
    if key == "M0":
        return MODEL_REV
    folder = live.CKPT / key
    binding = read(folder / "binding.json")
    if (
        binding["key"] != key
        or binding["step"] != step
        or binding["model_revision"] != MODEL_REV
        or binding["served_config"] != sha(folder / "vllm/adapter_config.json")
        or binding["served"] != sha(folder / "vllm/adapter_model.safetensors")
    ):
        raise ValueError("development export mismatch")
    return digest([binding["served"], binding["served_config"]])


def _scorer():
    """Bind the installed development entry point, separately from training."""
    from . import dev_diagnostics, strategy_experiment

    return digest(
        [
            assessment._protocol_hash(),
            sha(__file__),
            sha(champion.__file__),
            sha(development_split.__file__),
            sha(diagnostic_report.__file__),
            sha(dev_diagnostics.__file__),
            sha(strategy_experiment.__file__),
        ]
    )


def _cohort(cfg, seeds, scorer):
    records = load(live.INPUT, "train_dev", cfg)
    if (
        len(records) != champion.SIZE
        or len({r["group"] for r in records}) != champion.SIZE
        or any(
            "max_public_similarity" in r
            or any(r.get(k, "train_dev") != "train_dev" for k in ("split", "role"))
            for r in records
        )
    ):
        raise ValueError("expected the fixed 64 train_dev sources")
    tasks = task_set(records, "train_dev", cfg["seed"])
    ordered = [tasks[i] for i in champion.ORDER]
    cells = [(task, seed) for task in ordered for seed in seeds]
    if len({(t.task_id, s) for t, s in cells}) != champion.SIZE * len(seeds):
        raise ValueError("duplicate development cell")
    suite = digest(
        [
            "branch-train-dev-v2",
            VERSION,
            MODEL_REV,
            scorer,
            cfg["seed"],
            cfg["effort"],
            cfg["concurrency"],
            seeds,
            records,
            [t.digest() for t in ordered],
        ]
    )
    return suite, cells


def _skills_cohort(cfg, seeds, scorer):
    train, held, confirmation = development_split.partition(
        load(live.INPUT, "train", cfg)
    )
    reservation = development_split.manifest(train, held, confirmation)
    if read(live.STATE / "skills-dev.json") != reservation:
        raise ValueError("development panel does not match the training reservation")
    tasks = task_set(held, development_split.VERSION, cfg["seed"])
    cells = [(task, seed) for task in tasks for seed in seeds]
    suite = digest(
        [
            development_split.VERSION,
            reservation,
            MODEL_REV,
            scorer,
            cfg,
            seeds,
            [task.digest() for task in tasks],
        ]
    )
    return suite, cells


def _measure(directory, fleet, role, model, identity, cells, scorer):
    """Persist scored cells in completion order, return them in fixed panel order."""
    from .inference import validate_unassisted

    for task, _ in cells:
        validate_unassisted(task)
    cfg = fleet.cfg
    rows = [None] * len(cells)
    pending = []
    for i, (task, seed) in enumerate(cells):
        path = directory / "cells" / f"{role}-{i:03}.json"
        token = digest([identity, role, model, task.task_id, seed])
        if path.exists():
            cached = read(path)
            if cached.get("scorer") != scorer:
                raise ValueError("development scorer changed during resume")
            row = cached["row"]
            original = cached.get("original")
            if (
                not original
                or cached["checksum"] != digest([token, row, original])
                or (
                    row["t"],
                    row["group"],
                    row["seed"],
                )
                != (task.task_id, task.group_id, seed)
            ):
                raise ValueError("development cell provenance mismatch")
            assessment.check_response(
                cfg, task, model, seed, original, row, development=True
            )
            rows[i] = row
        else:
            pending.append((i, path, token))

    queries = [
        (
            cells[i][0],
            derive_seed("medchem-inference", cells[i][0].task_id, cells[i][1]),
            "",
        )
        for i, _, _ in pending
    ]

    def score(index, query, reply):
        i, path, token = pending[index]
        if rows[i] is not None or queries[index] != query:
            raise ValueError("development response mismatch")
        task, seed = cells[i]
        row = score_reply(task, seed, reply)
        assessment._prediction_details(task, reply, row)
        row["diagnostic"] = diagnostic_report.classify(task, reply)
        original = assessment.response_record(cfg, task, model, seed, reply)
        write(
            path,
            {
                "scorer": scorer,
                "checksum": digest([token, row, original]),
                "row": row,
                "original": original,
            },
        )
        rows[i] = row

    if queries:
        wait_for_servers(fleet)
        fleet.ask(model, queries, lambda: None, fresh=True, on_reply=score)
    if any(row is None for row in rows):
        raise RuntimeError("incomplete development comparison")
    return rows


def evaluate():
    branch, latest, step = _tip()
    directory = live.QUEUE / "branch-eval"
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = config()
        scorer = _scorer()
        protocol = directory / "scorer.json"
        if not protocol.exists() and not (directory / "cells").exists():
            write(protocol, {"scorer": scorer})
        if not protocol.exists() or read(protocol) != {"scorer": scorer}:
            raise ValueError("development scorer changed during resume")
        cohort = (
            _skills_cohort if branch["split"] == development_split.VERSION else _cohort
        )
        suite, cells = cohort(cfg, branch["eval_seeds"], scorer)
        parent = branch["parent"]
        identity = digest(
            [
                suite,
                branch["experiment"],
                parent,
                _adapter(parent, branch["start_step"]),
                latest,
                _adapter(latest, step),
            ]
        )
        fleet = Fleet(cfg, live.CKPT, directory / "unused-cache")
        fleet.urls = ["http://vllm2:8000/v1"]
        fleet.limit = cfg["concurrency"]
        rows = {
            role: _measure(directory, fleet, role, key, identity, cells, scorer)
            for role, key in (("parent", parent), ("latest", latest))
        }
        if _tip() != (branch, latest, step):
            raise ValueError("development branch changed during scoring")
        report = {
            "branch": branch,
            "experiment": branch["experiment"],
            "suite": suite,
            "training_identity": read(live.STATE / "current.json").get("identity"),
            "scorer": scorer,
            "split": branch["split"],
            "diagnostics": {
                k: diagnostic_report.aggregate_failures(
                    v,
                    {
                        (r["t"], r["seed"]): r["diagnostic"]
                        for r in v
                        if "diagnostic" in r
                    },
                )
                for k, v in rows.items()
            },
            "parent": parent,
            "latest": latest,
            "step": step,
            "baseline": assessment._stats(rows["parent"]),
            "stats": assessment._stats(rows["latest"]),
            "delta": paired(rows["latest"], rows["parent"], two_sided=True),
            "blind_forecast": forecast_comparison(
                rows, "latest", "parent", cfg["min_clusters"]
            ),
            "by_topic": {k: breakdown(r, "topic") for k, r in rows.items()},
            "by_family": {k: breakdown(r, "family") for k, r in rows.items()},
            "rows_digest": digest(rows),
        }
        write(directory / "rows.json", rows)
        write(directory / "summary.json", report)
        return report


if __name__ == "__main__":
    print(dumps(evaluate()))
