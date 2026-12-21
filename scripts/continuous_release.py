"""Select and publish the best scored, still available MedChem LoRA.

Host only. No trainer, evaluator or retention lock is held during an upload.
An explicit opt-in file binds a single main ledger to one private Hub repo.
"""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing
from pathlib import Path

from scripts.continuous_archive import (
    KEY,
    LORA_FILES,
    WEIGHTS,
    archive_path,
    read,
    sha,
    verify_archive,
)
from scripts.continuous_hub import HubError, PrivateHub

BENCHMARK = "MedChem-Local-v3"
NAME = "Inkling-2-Mini-MedChem"
BASE = "unsloth/Inkling-2-Mini"
SERVE = "thinkingmachines/Inkling-2-Mini"
PROFILE = Path.home() / ".config/rsi-medchem/hf"
PYTHON = Path.home() / ".local/share/rsi-medchem-publisher/venv/bin/python"
RECHECK = 6 * 3600


def _write(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        json.dump(value, file, sort_keys=True, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def launch(root):
    """Called by the minute watcher *after* the archive lock is released."""
    if root.name != "main" or not (root / "private-hub/config.json").is_file():
        return None
    # No inherited HF tokens, proxy settings, Python paths or open trainer FDs.
    return subprocess.Popen(
        [str(PYTHON), "-m", "scripts.continuous_release", "--root", str(root)],
        env={"HOME": str(Path.home()), "PATH": "/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _ledger(root):
    uri = (root / "state/ledger.db").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        state = json.loads(db.execute("SELECT body FROM run WHERE id=1").fetchone()[0])
        identity = state["identity"]
        if not KEY.fullmatch(identity):
            raise ValueError("invalid run")
        rows = {}
        for g, step, key, body in db.execute(
            "SELECT generation,step,key,body FROM steps WHERE ended=1 ORDER BY generation"
        ):
            row = json.loads(body)
            if (
                g in rows
                or not row["ended"]
                or not KEY.fullmatch(key)
                or g < 1
                or g > state["completed"]
                or (row["generation"], row["step"], row["key"], row["identity"])
                != (g, step, key, identity)
            ):
                raise ValueError("inconsistent generation ledger")
            rows[g] = row
    return identity, rows


def _gate(root, g, key):
    path = root / "reports/continuous" / f"gate-{g:09d}.json"
    if not path.exists():
        return None
    report = read(path)
    stats = report["stats"]
    if (
        report["role"] != "gate"
        or report["generation"] != g
        or report["key"] != key
        or report["suite"] != BENCHMARK
        or not KEY.fullmatch(report["suite_id"])
        or not KEY.fullmatch(report["model_id"])
        or not report["finished_at"]
        or (stats["items"], stats["clusters"], stats["responses"]) != (192, 192, 576)
        or any(
            type(stats[k]) not in (float, int) or not 0 <= stats[k] <= 1
            for k in ("credit", "exact", "blind_credit")
        )
    ):
        raise ValueError("invalid completed gate")
    return report


def _model_id(suite, key, served):
    data = json.dumps([suite, key, served], separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def select(root, rows):
    """Use the raw gate mean. Ignore diagnostics, supplements and partial results."""
    m0 = _gate(root, 0, "M0")
    if not m0:
        return None
    best = None
    for g, row in rows.items():
        folder = archive_path(root, g)
        if not folder.is_dir():
            continue  # e.g. checkpoints pruned before the archive was introduced
        gate = _gate(root, g, row["key"])
        if not gate:
            continue
        if gate["suite_id"] != m0["suite_id"]:
            raise ValueError("incomparable gate")
        if not best or gate["stats"]["credit"] > best[1]["stats"]["credit"]:
            best = row, gate, m0
    return best


def build_bundle(root, selection, dest):
    """Only verified weights, their configs and explicitly selected statistics."""
    row, gate, m0 = selection
    g = row["generation"]
    folder = archive_path(root, g)
    manifest = verify_archive(root, row)
    binding = read(folder / "binding.json")
    served = manifest["sha256"][f"vllm/{WEIGHTS}"]
    if (
        gate["model_id"] != _model_id(gate["suite_id"], row["key"], served)
        or m0["model_id"] != _model_id(m0["suite_id"], "M0", binding["model_revision"])
        or not all(
            re.fullmatch("[0-9a-f]{40}", binding[k])
            for k in ("model_revision", "train_revision")
        )
        or read(folder / "adapter/adapter_config.json")["base_model_name_or_path"]
        != BASE
    ):
        raise ValueError("gate does not correspond to this adapter")
    hashes = {}
    for name in LORA_FILES:
        target = name.removeprefix("adapter/")
        path = dest / target
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(folder / name, path)
        hashes[target] = sha(path)
        if hashes[target] != manifest["sha256"][name]:
            raise ValueError("copy mismatch")
    stats = gate["stats"]
    metrics = {
        "benchmark": BENCHMARK,
        "suite_id": gate["suite_id"],
        "identity": row["identity"],
        "key": row["key"],
        "generation": g,
        "step": row["step"],
        "sha256": hashes,
        "score": 100 * stats["credit"],
        "exact_count": round(stats["exact"] * 576),
        "responses": 576,
        "sources": 192,
        "unknown_value_score": 100 * stats["blind_credit"],
        "baseline_score": 100 * m0["stats"]["credit"],
        "train_revision": binding["train_revision"],
        "model_revision": binding["model_revision"],
    }
    (dest / "evaluation").mkdir()
    _write(dest / "evaluation/metrics.json", metrics)
    (dest / "README.md").write_text(f"""---
base_model: {BASE}
base_model_relation: adapter
library_name: peft
tags:
- lora
- medicinal-chemistry
---

# Inkling 2 Mini MedChem · G{g}

Generation {g} at update {row["step"]}. The repository contains LoRA adapters only.
Load the root adapter with PEFT on `{BASE}` at `{binding["train_revision"]}`.
For vLLM, use only the converted `vllm/` adapter with LoRA enabled on
`{SERVE}` at `{binding["model_revision"]}`. The two adapters encode the same update.

## Evaluation

Highest mean among archived generations scored on {BENCHMARK} at selection time.
The mean is **{metrics["score"]:.2f}/100**, with {metrics["exact_count"]}/576 exact
answers across 192 sources and three seeds. The base model scored
{metrics["baseline_score"]:.2f}/100. The unknown-value subset scored
{metrics["unknown_value_score"]:.2f}/100. The 128-source supplemental assessment
is separate. The repeated selection set does not establish final held-out performance.
This is a local evaluation and makes no claim about official MedChemBench scores.

Training used measured values derived from ChEMBL 37 (EMBL-EBI, CC BY-SA 3.0)
and locally verified model-generated examples. Research use. Predictions require
independent validation. File hashes and evaluation metadata are in
`evaluation/metrics.json`.
""")
    return metrics


def _account():
    # Use only the dedicated CLI profile. Browser OAuth can refresh on get_token().
    for key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
        "HF_OIDC_RESOURCE",
    ):
        os.environ.pop(key, None)
    os.environ["HF_HOME"] = str(PROFILE)
    from scripts.continuous_hub import get_account

    return get_account()


def sync(root, *, enable=False, force=False):
    root = root.resolve()
    if root.name != "main":
        raise ValueError("only the main lineage can publish")
    hub = root / "private-hub"
    config = hub / "config.json"
    status = hub / "status.json"
    if not enable and not config.is_file():
        return {"state": "disabled"}
    hub.mkdir(mode=0o700, exist_ok=True)
    if hub.resolve() != hub or config.is_symlink():
        raise ValueError("unsafe publisher path")
    with (hub / "sync.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"state": "busy"}
        now = time.time()
        report = {"time": now, "state": "waiting_for_score"}
        try:
            identity, rows = _ledger(root)
            if enable and not config.exists():
                _write(config, {"identity": identity})
            settings = read(config)
            if settings.get("identity") != identity:
                raise HubError("run_mismatch")
            if settings.get("repo"):
                report["repo"] = settings["repo"]
            previous = read(status) if status.exists() else {}
            if previous.get("published"):
                report["published"] = previous["published"]
            selected = select(root, rows)
            if selected:
                row, score, _ = selected
                candidate = {
                    "generation": row["generation"],
                    "key": row["key"],
                    "score": score["stats"]["credit"] * 100,
                }
                report["candidate"] = candidate
                prior = report.get("published", {})
                if (
                    prior
                    and prior["score"] >= candidate["score"]
                    and prior["key"] != row["key"]
                ):
                    raise HubError("refuse_downgrade")
                if (
                    not force
                    and prior.get("key") == row["key"]
                    and prior.get("repo") == settings.get("repo")
                    and previous.get("state") == "published"
                    and 0 <= now - prior["verified_at"] < RECHECK
                ):
                    report["state"] = "published"
                    _write(status, report)
                    return report
            if selected or not settings.get("repo"):
                user, token = _account()
                repo = f"{user}/{NAME}"
                client = PrivateHub(repo, token)
                if "repo" not in settings:
                    _write(config, {"identity": identity, "repo": repo})
                elif settings["repo"] != repo:
                    raise HubError("account_mismatch")
                report["repo"] = repo
                if selected:
                    report["state"] = "uploading"
                    _write(status, report)
                    with tempfile.TemporaryDirectory(dir=hub) as work:
                        build_bundle(root, selected, Path(work))
                        commit = client.publish(Path(work))
                    report.update(
                        state="published",
                        published={
                            **candidate,
                            "repo": repo,
                            "commit": commit,
                            "verified_at": time.time(),
                        },
                    )
        except HubError as error:
            report.update(
                state="waiting_for_login"
                if error.code in {"invalid_token", "auth"}
                else "retry",
                error=error.code,
            )
        except Exception:  # noqa: BLE001 - never persist SDK error text
            # An exception from a third party could contain credentials or signed URLs.
            report.update(state="retry", error="local_verification")
        report["time"] = time.time()
        _write(status, report)
        return report


def main():
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--enable", action="store_true", help="opt in this main ledger")
    parser.add_argument("--force", action="store_true", help="recheck the remote now")
    parser.add_argument(
        "--check", action="store_true", help="verify and stage offline only"
    )
    args = parser.parse_args()
    if args.check:
        root = args.root.resolve()
        selected = select(root, _ledger(root)[1])
        if not selected:
            print("No completed gate with an archived adapter yet.")
            return
        with tempfile.TemporaryDirectory() as work:
            print(json.dumps(build_bundle(root, selected, Path(work))))
        return
    result = sync(args.root, enable=args.enable, force=args.force)
    print(json.dumps(result))
    if result["state"] == "retry":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
