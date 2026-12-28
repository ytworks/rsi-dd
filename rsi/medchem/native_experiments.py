"""Compile a CPU-only experiment manifest. No launcher, shell or model access."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rsi.continuous.experiments import EVAL_SEEDS, SEEDS, fingerprint, spec

# A comparison reports candidate minus control, so a gain over no_pair
# estimates the contribution of enabling preference learning.
TRIALS = {
    "R0": ("M0", (), 0),
    "R1": ("M0", ("measured",), 32),
    "R2": ("measured", ("measured_graph",), 32),
    "R3": ("measured", ("measured_numeric",), 32),
    "R4": ("no_pair", ("joint",), 64),
    "R5": ("no_kd", ("joint",), 64),
    "R6": ("uniform", ("joint",), 64),
    "R7": ("V0", ("V1", "V2", "V3"), 64),
    "R8": (
        "joint",
        (
            "by_skill",
            "lr1",
            "lr2",
            "clip_half",
            "clip_two",
            "pcgrad",
            "target_qv",
            "target_attention",
            "no_kd",
        ),
        64,
    ),
    "R9": ("measured", ("joint",), 128),
    "R10": ("joint", ("adaptive",), 128),
    "R11": ("joint", ("adaptive",), 256),
    "R12": (
        "legacy_v4",
        ("joint", "no_cot_answer_ce", "beta1", "no_structure_shaping"),
        64,
    ),
}
GRADIENT_ARMS = {
    "G0": ["joint"],  # standard 3e-5
    "G1": ["by_skill"],
    "G2": ["lr1", "lr2", "joint"],
    "G3": ["clip_half", "clip_two"],
    "G4": ["pcgrad"],
    "G5": ["target_qv", "target_attention"],
    "G6": ["no_kd", "joint"],
}


def conflicts(audit):
    """Use observed full-coordinate skill conflicts, never a clipping rate."""
    if not audit or audit.get("errors") or audit.get("unavailable"):
        return []
    return sorted(
        key
        for key, row in audit.get("distributions", {}).items()
        if key.startswith("exact_gradient/pair/")
        and row.get("n", 0) > 0
        and type(row.get("median")) in (int, float)
        and math.isfinite(row["median"])
        and -1.0 <= row["median"] < 0
    )


def manifest(
    root, *, trial_ids=None, long_updates=256, audit=None, vision_seconds=7200
):
    """Use spec() as the sole authority on branch names, horizons and seeds."""
    root = Path(root)
    if not root.is_absolute() or root == Path("/") or ":" in str(root):
        raise ValueError("expected an absolute MedChem asset directory")
    if type(long_updates) is not int or long_updates < 256:
        raise ValueError("R11 requires at least 256 paired updates")
    if type(vision_seconds) is not int or vision_seconds <= 0:
        raise ValueError("positive per-arm vision budget required")
    runs = {}
    comparisons = {}
    control_conflicts = conflicts(audit)
    env = {"RSI_MEDCHEM_ROOT": str(root)}

    def branch(arm, step, seed):
        item = spec(arm, 0, "M0", step, seed)
        name = f"v4-{arm}-{seed}-{step}"
        bound = f"RUN_NAME={name}"
        runs[name] = {
            "policy": item,
            "create": [
                "python3",
                "-m",
                "scripts.medchem_branch",
                "--root",
                str(root),
                "--name",
                name,
                "--arm",
                arm,
                "--seed",
                str(seed),
                "--updates",
                str(step),
                "--from-step",
                "0",
            ],
            "start": ["make", "medchem-8gpu", bound, "GENS="],
            "progress": ["make", "medchem-progress", bound],
            "after_stopped_at_update": step,
            "score": ["make", "medchem-dev-score", bound],
        }
        return str(root / "continuous" / name)

    def run_paths(arm, step):
        return [branch(arm, step, seed) for seed in SEEDS]

    def vision(seed, step, arms):
        # In the dedicated offline training image. Training and serving trees
        # are read-only mounts and trial output is a separate writable mount.
        outputs = []
        for arm in arms:
            name = f"v4-{arm.lower()}-{seed}-{step}"
            outputs.append(f"/trial/{name}")
            runs[name] = {
                "arm": arm,
                "runtime": "isolated-vision",
                "start": [
                    "python",
                    "-m",
                    "rsi.medchem.vision_trial",
                    "run",
                    "--arm",
                    arm,
                    "--parent",
                    "M0",
                    "--ckpt",
                    "/ckpt",
                    "--hf",
                    "/hf",
                    "--public",
                    "/public",
                    "--out",
                    outputs[-1],
                    "--seed",
                    str(seed),
                    "--steps",
                    str(step),
                    "--gpu-seconds",
                    str(vision_seconds),
                ],
            }
        return ["python", "-m", "rsi.medchem.vision_trial", "compare", *outputs]

    for code in TRIALS if trial_ids is None else trial_ids:
        if code not in TRIALS or code in comparisons:
            raise ValueError("unknown or duplicate native trial")
        control, candidates, step = TRIALS[code]
        if code == "R11":
            step = long_updates
        record = comparisons[code] = {
            "updates": step,
            "control": control,
            "compare": [],
        }
        if code == "R7":
            record["compare"] = [
                vision(seed, step, (control, *candidates)) for seed in SEEDS
            ]
            continue
        if code == "R8":
            record.update(groups=GRADIENT_ARMS, conflicts=control_conflicts)
            if not control_conflicts:
                record["deferred"] = ["pcgrad"]
                candidates = tuple(k for k in candidates if k != "pcgrad")
        cli = ["python3", "-m", "scripts.medchem_compare"]
        if code in ("R0", "R1"):
            # The frozen parent is already measured on the same 256 articles
            # by each measured branch. Never start another run just for R0.
            if code == "R0":
                paths = [
                    str(root / "continuous" / f"v4-measured-{seed}-32")
                    for seed in SEEDS
                ]
                record["requires_scored"] = paths
            else:
                paths = run_paths("measured", 32)
            record["compare"].append(cli + ["--parent", "--candidate", *paths])
            record["read"] = "control" if code == "R0" else "paired"
        else:
            reference = run_paths(control, step)
            for arm in candidates:
                record["compare"].append(
                    cli
                    + ["--control", *reference, "--candidate", *run_paths(arm, step)]
                )
    body = {
        "format": "medchem-native-v4",
        "environment": env,
        "parent": "M0",
        "split": "skills-dev-v1",
        "sources": 256,
        "train_seeds": list(SEEDS),
        "eval_seeds": list(EVAL_SEEDS),
        "auto_promote": False,
        "runs": runs,
        "comparisons": comparisons,
    }
    return {**body, "manifest_hash": fingerprint(body)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--trials", nargs="+", choices=TRIALS)
    parser.add_argument("--long-updates", type=int, default=256)
    parser.add_argument("--vision-seconds", type=int, default=7200)
    parser.add_argument(
        "--audit", type=Path, help="read-only continuous_audit JSON for G4"
    )
    args = parser.parse_args()
    result = manifest(
        args.root,
        trial_ids=args.trials,
        long_updates=args.long_updates,
        vision_seconds=args.vision_seconds,
        audit=json.loads(args.audit.read_text()) if args.audit else None,
    )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
