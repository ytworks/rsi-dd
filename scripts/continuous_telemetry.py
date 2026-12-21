"""Host-only, bounded utilization history and development budget estimates."""

import csv
import json
import subprocess
import time
from statistics import mean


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
