"""Operator-invoked planning for a future, single-use v3 final evaluation.

python -m scripts.medchem_final_plan register --assets DATA --role sealed --generation N
Retain the returned SHA-256 before the chosen generation runs. Only the separate
'submit' command publishes an assessment request, via continuous_host.submit_final.
This is not a training trigger or a modification of the frozen assessment protocol.
"""

import argparse
import os
import tempfile
from pathlib import Path

from rsi.medchem.assessment import FINAL, _protocol_hash
from rsi.medchem.common import VERSION, config, digest, dumps, read
from rsi.medchem.evaluation_protocol import predecessors
from scripts import continuous_host as host


def _plan(assets, role, generation, name="main"):
    if role not in FINAL or type(generation) is not int or generation < 1:
        raise ValueError("invalid final comparison")
    cfg = config()
    manifest = read(assets / "public/manifest.json")
    if manifest["config"] != digest(cfg) or manifest["benchmark"] != VERSION:
        raise ValueError("public suite changed")
    lineages = {}
    host.final_root(assets, name, compare=role == "l2_holdout")
    for run in (name, "control") if role == "l2_holdout" else (name,):
        state = read(assets / "continuous" / run / "state/current.json")
        lineages[run] = digest([state["identity"], state["created"]])
    return {
        "lineages": lineages,
        "generation": generation,
        "role": role,
        "protocol": _protocol_hash(),
        "manifest": digest(manifest),
        "primary": "v3 paired credit lower bound > 0, existing support checks",
        "source_count": cfg["sizes"][role],
        "draws": cfg["final_seeds"],
        "reference": "M0" if role == "sealed" else "control",
    }


def register(assets, role, generation, name="main"):
    plan = _plan(assets, role, generation, name)
    root = assets / "continuous" / name
    folder = root / "precommit"
    with host.retention(root), host.retention(root.parent):
        states = [root]
        if role == "l2_holdout":
            states.append(root.parent / "control")
        for lineage in states:
            current = read(lineage / "state/current.json")
            if (
                generation <= current["completed"] + int(current.get("within", 0) > 0)
                or (lineage / "state/generations" / f"{generation:09d}.json").exists()
            ):
                raise ValueError("generation already started")
            if bool(current.get("fixed")) != (lineage.name == "control"):
                raise ValueError("unexpected control lineage")
        host.validate_final_claim(root, role)
        folder.mkdir(exist_ok=True)
        target = folder / (role + ".json")
        if target.exists() or target.is_symlink():
            raise ValueError("plan already registered")
        plan["registered_at_step"] = read(root / "state/current.json")["step"]
        with tempfile.NamedTemporaryFile(mode="w", dir=folder) as temp:
            temp.write(dumps(plan) + "\n")
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, target)
    return {"plan": plan, "sha256": digest(plan)}


def submit(assets, role, generation, sha256, name="main"):
    plan = _plan(assets, role, generation, name)
    root = assets / "continuous" / name
    path = root / "precommit" / (role + ".json")
    registered = read(path)
    if registered.get("protocol") in predecessors(plan["protocol"]):
        plan["protocol"] = registered["protocol"]
    if (
        path.is_symlink()
        or digest(registered) != sha256
        or registered
        != {**plan, "registered_at_step": registered["registered_at_step"]}
    ):
        raise ValueError("plan or fingerprint changed")
    if host.generation(root, generation)["step"] <= registered["registered_at_step"]:
        raise ValueError("unregistered generation")
    control = root.parent / "control" if role == "l2_holdout" else None
    if control and not read(control / "state/current.json").get("fixed"):
        raise ValueError("expected a fixed strategy")
    host.submit_final(root, generation, control)
    return {"submitted": role, "generation": generation, "sha256": sha256}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "submit"))
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--name", default="main")
    parser.add_argument("--role", choices=sorted(FINAL), required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.action == "register":
        print(dumps(register(args.assets, args.role, args.generation, args.name)))
    else:
        if not args.sha256:
            parser.error("supply precommitted SHA-256")
        print(
            dumps(
                submit(args.assets, args.role, args.generation, args.sha256, args.name)
            )
        )
