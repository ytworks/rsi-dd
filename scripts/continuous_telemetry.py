"""Host-only, bounded utilization history and development budget estimates."""

import csv
import json
import subprocess
import time
from statistics import mean

from rsi.continuous.experiments import fingerprint


def sample(root, shadow, read, write):
    path = root / "utilization.json"
    history = read(path).get("samples", [])
    now = time.time()
    if history and now - history[-1]["time"] < 60:
        return
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        roles = [
            "planner",
            "teacher",
            "student",
            "trial_eval" if shadow else "student",
            "trial_train" if shadow else "selection",
            "evaluation",
            "evaluation",
            "training",
        ]
        if read(root / "state/current.json").get("recipe", {}).get("native_learning"):
            roles[:5] = [
                "student",
                "planner" if shadow else "student",
                "teacher",
                "trial_eval" if shadow else "planner",
                "trial_train" if shadow else "selection",
            ]
        devices = {}
        for line in csv.reader(output.splitlines()):
            i, util, used = map(int, line)
            devices[str(i)] = {"role": roles[i], "util": util, "mib": used}
        if set(devices) != set(map(str, range(8))):
            raise ValueError("missing GPU")
        write(path, {"samples": [*history[-1439:], {"time": now, "devices": devices}]})
    except (ValueError, IndexError, OSError, subprocess.SubprocessError) as exc:
        write(path, {"samples": history, "error": type(exc).__name__, "time": now})


def utilization(root, now):
    try:
        record = json.loads((root / "utilization.json").read_text())
    except (OSError, ValueError):
        return {}
    recent = [s for s in record["samples"] if s["time"] >= now - 3600]
    roles = {}
    for s in recent:
        for d in s["devices"].values():
            roles.setdefault(d["role"], []).append(d["util"])
    return {
        "observations": len(recent),
        "error": record.get("error"),
        "last": record["samples"][-1]["time"] if record["samples"] else None,
        "roles": {k: round(mean(v), 1) for k, v in roles.items()},
    }


def trial_plan(current, decision, role, policy):
    """Two seeds x two arms x two GPUs. Extra inference/setup time is an estimate."""
    floor = policy["min_gpu_hours"]
    recipe = current["recipe"]
    if not recipe.get("enhanced"):
        return {"hours": floor}
    v3 = recipe.get("learning_v3")
    steps = 4 if role != "strategy" else (32 if v3 else 16)
    proposal = {}
    if (
        role == "strategy"
        and decision.get("status") == "shortlisted"
        and decision.get("steps") in ((32, 64) if v3 else (16, 32))
        and decision.get("arms", {}).get("incumbent") == recipe
    ):
        steps = (
            decision["steps"] * 2 if v3 else (32 if decision["steps"] == 16 else 128)
        )
        proposal = {
            "shortlist": decision["shortlist"],
            "prior_trial": decision["generation"],
        }
        if v3:
            # Bind the exact previous receipt, including its parent, seed
            # crossing and training prefix, not just the proposed policy.
            proposal.update(
                strategy_id=decision.get("strategy_id"),
                prior_decision=fingerprint(decision),
            )
    elif not v3 and role == "strategy" and not current.get("strategy_origin"):
        # Interleave non-promoting factorial and replay checks with regular proposals.
        index = decision.get("control_cycle", -1) + 1
        proposal["control_cycle"] = index
        control = {0: "forecast", 3: "answer", 6: "review"}.get(index % 10)
        if control:
            proposal["control"] = control
            steps = 4
    seconds = max(1, current.get("gpu_seconds", 0)) / max(1, current.get("step", 0))
    hours = (8 * steps * seconds * 1.15 / 3600) + (2.5 if role != "strategy" else 1.5)
    if "control" in proposal:
        hours = hours * 2
    if policy.get("resumable_trials"):
        return {"hours": floor, "estimate_hours": hours, "steps": steps, **proposal}
    return {"hours": max(floor, hours), "steps": steps, **proposal}


def supply(root, current, read, write):
    """Measure public queue pressure every minute. No evaluation contents are read."""
    path = root / "meta/supply.json"
    previous = read(path)
    now = time.time()
    elapsed = now - previous.get("time", 0)
    if previous and 0 <= elapsed < 60:
        return previous
    queues = root / "incoming"
    ready, eligible, sources = 0, 0, set()
    for item in queues.glob("[0-4]/ready/*.json"):
        row = read(item)
        if not row:
            continue
        ready += 1
        draws = row.get("recipe", {}).get("native", {}).get("trials", ())
        valid = [
            d
            for d in draws
            if d.get("valid") and d.get("sampled_ids") and d.get("reasoning")
        ]
        if len({d.get("credit") for d in valid}) > 1 or (
            valid and row["recipe"]["native"].get("teacher")
        ):
            eligible += 1
            sources.add(row.get("source_id"))
    pools, published = {}, 0
    for i in range(5):
        folder = queues / str(i)
        counts = read(folder / "counter.json").get("counts", {})
        published += counts.get("reasoning_published", 0)
        pool = read(folder / "progress.json").get("pool", {})
        pools[str(i)] = {
            key: pool.get(key)
            for key in (
                "request_wait_seconds",
                "adapter_switch_seconds",
                "waiting",
                "completed",
            )
        }
    exposed = current.get("trial_cursor", {}).get("native_exposure", {})
    debt = exposed.get("debt", {})
    steps = current["step"] - previous.get("step", current["step"])
    train_s = current.get("gpu_seconds", 0)
    shortage = len(sources) < current["recipe"].get("thought_slots", 8)
    elapsed_train = train_s - previous.get("training_s", train_s)
    row = {
        "time": now,
        "step": current["step"],
        "training_s": train_s,
        "ready": ready,
        "potential_reasoning": eligible,
        "unique_sources": len(sources),
        "published": published,
        "shortage": shortage,
        "skill_debt": debt,
        "pools": pools,
        "admitted": sum(exposed.get("trained", {}).values()),
        "committed_per_minute": 60 * steps / elapsed
        if previous and elapsed > 0
        else None,
        "published_per_minute": 60 * (published - previous["published"]) / elapsed
        if previous and elapsed > 0
        else None,
        "trainer_outside_step_s": max(0, elapsed - elapsed_train)
        if previous and steps
        else None,
        "evaluation_waiting": sum(
            not (root / "reports/continuous" / request.name).is_file()
            for request in (root / "requests/continuous").glob("gate-*.json")
        ),
        "trial_gpu_seconds": read(root / "meta/cost.json").get("spent", 0),
    }
    if previous and elapsed > 0:
        row["admitted_per_minute"] = (
            60 * (row["admitted"] - previous["admitted"]) / elapsed
        )
    write(path, row)
    return row
