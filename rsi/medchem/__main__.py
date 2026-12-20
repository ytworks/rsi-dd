from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .common import VERSION, config, digest, read, version, write


def report(root):
    results = {}
    for name in ("main", "control"):
        d = root / name
        if not (d / "state.json").exists():
            continue
        state = read(d / "state.json")
        book = read(d / "cost.json")
        rows = []
        scores = {}
        for entry in state["generations"]:
            gate = entry["gate"]
            stats = gate["stats"]["candidate"]
            scores["M0"] = gate["stats"]["M0"]["credit"]
            gain = stats["credit"] - scores[entry["parent"]]
            cost = entry.get("gpu_seconds", 0) / 3600
            rows.append(
                {
                    "gen": entry["gen"],
                    "weights": entry["built"],
                    "parent": entry["parent"],
                    "strategy": entry["strategy"],
                    "curriculum_signals": entry.get("curriculum_signals"),
                    "meta": entry["meta"],
                    "collection": entry["collection"],
                    "decision": gate["decision"],
                    "reverted_to": entry.get("reverted_to"),
                    "regression_bound": gate.get("regression_bound"),
                    "vs_best": gate["vs_best"]["candidate"],
                    "metrics": stats,
                    "stage_gpu_seconds": entry["stage_gpu_s"],
                    "gain_per_gpu_hour": gain / cost if cost else None,
                }
            )
            scores[entry["built"]] = stats["credit"]
        results[name] = {
            "benchmark": VERSION,
            "completed": len(rows),
            "current": state["current"],
            "best": state["best"],
            "data": state["data"],
            "calibration": state.get("calibration"),
            "generations": rows,
            "gpu_hours": {k: v / 3600 for k, v in book["spent"].items()},
            "failure": state.get("failure"),
            "pending": state.get("pending", {}).get("gen"),
            "rollbacks": state.get("rollbacks", []),
            "start": book["start"],
            "active": book["active"],
            "elapsed_hours": (state.get("finished_at", time.time()) - book["start"])
            / 3600,
            "final": state.get("final", {"status": "incomplete"}),
        }
    if not results:
        raise SystemExit("No run found.")
    return results


def preflight(root, run, assets):
    """Run without network or GPU before leasing the pool. Return remaining wall seconds."""
    from .prepare import verify_assets
    from .runner import Budget

    marker = read(assets / "ready.json")
    if marker != verify_assets(assets):
        raise ValueError("prepared assets changed")
    if run == "verify":
        # Outer timeout for a fresh scratch run. Never start the main clock.
        return 3600
    cfg = config()
    if run == "control":
        main = read(root / "main/state.json")
        if not main.get("final") or main["identity"] != digest(
            [version(), cfg, marker["data"], "main"]
        ):
            raise ValueError("control requires completed matching main lineage")
    path = root / run / "state.json"
    if path.exists():
        state = read(path)
        if state["identity"] != digest([version(), cfg, marker["data"], run]):
            raise ValueError("cannot resume with different code or data")
        if state.get("final"):
            return 0
        if not (path.parent / "cost.json").exists():
            raise ValueError("missing budget history")
    budget = Budget(path.parent / "cost.json", cfg)
    return max(1, int(budget.check() - time.time()))


def rollback(root, gen, trainer):
    """Select a previous parent for the next build. Preserve history, cost and best."""
    import fcntl

    path = root / "main/state.json"
    with (path.parent / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(path)
        generations = state["generations"]
        if (
            type(gen) is not int
            or not 0 <= gen < len(generations) < 6
            or state.get("final")
            or state.get("pending", {}).get("built")
        ):
            raise ValueError(
                "rollback requires an earlier generation and no unscored build or final"
            )
        if state["identity"] != digest([version(), trainer.cfg, state["data"], "main"]):
            raise ValueError("invalid run identity")
        key = "M0" if gen == 0 else generations[gen - 1]["built"]
        trainer.adapter(key)
        event = {
            "after": len(generations),
            "previous": state["current"],
            "target": key,
            "interrupted": state.pop("pending", None),
            "time": time.time(),
        }
        state.setdefault("rollbacks", []).append(event)
        state["current"] = key
        write(path, state)
        return event


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "prepare",
            "verify",
            "main",
            "control",
            "evaluator",
            "report",
            "check",
            "preflight",
            "rollback",
        ),
    )
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--run", choices=("main", "control", "verify"), default="main")
    parser.add_argument("--gen", type=int)
    parser.add_argument("--require-final", action="store_true")
    a = parser.parse_args()
    if a.action == "prepare":
        from .prepare import prepare

        prepare()
    elif a.action == "evaluator":
        from .evaluation import serve

        serve()
    elif a.action == "report":
        results = report(a.root)
        print(json.dumps(results, indent=2))
        if a.require_final and "conclusion" not in results.get(a.run, {}).get(
            "final", {}
        ):
            raise SystemExit("incomplete run")
    elif a.action == "preflight":
        print(preflight(a.root, a.run, Path("/assets")))
    elif a.action == "rollback":
        from .train import Trainer

        print(
            json.dumps(rollback(a.root, a.gen, Trainer(Path("/ckpt"), config(), None)))
        )
    elif a.action == "check":
        print(json.dumps(config(), indent=2))
    else:
        from .prepare import stage_cache

        stage_cache(Path("/hf"), Path("/tmp/worker-hf"))
        from .runner import run

        run(a.action)


if __name__ == "__main__":
    main()
