"""Linux supervisor for the dedicated 8-GPU MedChem project. No training dependencies."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

if not __package__:
    # The CLI runs by filename on a host without the training package installed.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.continuous import holdouts
from rsi.continuous.atomic import is_pending, sync_directory, write
from rsi.continuous.experiments import validate as validate_branch
from rsi.continuous.serving import export_job, export_valid, selection_folder
from rsi.continuous.trial_archive import archived_charge
from rsi.continuous.trial_archive import persist as archive_trial
from rsi.medchem.trace_candidates import shortage
from scripts import continuous_telemetry as telemetry
from scripts.continuous_reader import ledger_reader


def read(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


NATIVE_LINEAGE = {"format": "native-outcome-and-kd-v4", "base": "M0"}


def _unstarted_ledger(path):
    """Only a fresh schema or an initial M0 row can precede Ledger.begin."""
    if not path.exists():
        return True
    if path.is_symlink() or not path.is_file():
        raise ValueError("invalid ledger")
    tables = {
        "run",
        "pending",
        "steps",
        "consumed",
        "observation_index",
        "replay",
        "training_history",
        "events",
    }
    try:
        with ledger_reader(path) as db:
            db.execute("BEGIN")
            names = {
                r[0]
                for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not names <= tables:
                raise ValueError("unrecognized ledger")
            if "run" in names:
                row = db.execute("SELECT body FROM run WHERE id=1").fetchone()
                if row:
                    state = json.loads(row[0])
                    if state["epoch"] is not None:
                        return False
                    if not (
                        state["latest"] == "M0"
                        and state["recipe"].get("native_learning")
                        and state["step"] == state["within"] == state["completed"] == 0
                        and state["target"] is None
                        and not state["cursor"]
                        and not state["history"]
                    ):
                        raise ValueError("unexpected uninitialized ledger")
            # A crash can leave a prefix of the CREATE TABLE statements.
            for table in names - {"run"}:
                if db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    raise ValueError("uninitialized ledger contains previous work")
            return True
    except (KeyError, TypeError, sqlite3.Error) as exc:
        raise ValueError("unreadable ledger") from exc


def interrupted_start(root):
    """Recognize the original v4 intent on either side of SQLite creation."""
    state = root / "state"
    command = state / "command.json"
    marker = state / "native-lineage.json"
    if (
        (state / "current.json").exists()
        or (state / "fork.json").exists()
        or (state / "branch.json").exists()
        or marker.is_symlink()
        or command.is_symlink()
        or read(marker) != NATIVE_LINEAGE
    ):
        return None
    spec = read(command)
    if (
        spec.get("native_learning") is True
        and spec.get("learning_v3") is True
        and spec.get("resume") is False
        and spec.get("fixed") is (root.name == "control")
        and re.fullmatch("[0-9a-f]{32}", str(spec.get("epoch")))
        and (
            spec.get("count") is None
            or (type(spec["count"]) is int and spec["count"] > 0)
        )
        and _unstarted_ledger(state / "ledger.db")
    ):
        return spec
    return None


def _legacy_token_cut(error):
    """Recognize a compact JSON write stopped at a boundary or inside a token.

    The old writer serialized an object in ASCII. Ask the same decoder
    whether completing just one token reaches the end of the open document.
    Nothing probed here is written back or used as configuration.
    """
    tail = error.doc[error.pos :]
    if not tail:
        return True
    # A digit closes an incomplete sign, decimal point or signed exponent.
    # Inside strings allow a final backslash or a partial Unicode escape.
    endings = ["0", 'n"', '0000"']
    for literal in ("true", "false", "null"):
        if literal.startswith(tail):
            endings.append(literal[len(tail) :])
    for ending in endings:
        try:
            json.loads(error.doc + ending)
        except json.JSONDecodeError as probe:
            if probe.pos == len(probe.doc):
                return True
    return False


def _legacy_heartbeat_cut(stamp):
    """Require a prefix the old compact JSON writer could actually emit."""
    # The writer serialized one positive finite binary64 value. Even a
    # syntactically valid JSON number may overflow or have a noncanonical
    # mantissa. Require a real round-trip witness, never a guessed timestamp.
    if not stamp[:1].isdigit() or len(stamp) > len(repr(sys.float_info.max)):
        return False
    if b"0.0001".startswith(stamp):  # Fixed-point prefixes still equal to zero.
        return True

    def matches(number):
        # The cut may end in trailing zeros. Test the first representable
        # value above the prefix as well as the rounded prefix itself.
        return any(
            0 < value < math.inf and repr(value).encode().startswith(stamp)
            for value in (number, math.nextafter(number, math.inf))
        )

    mantissa, marker, exponent = stamp.partition(b"e")
    try:
        if not marker and matches(float(mantissa)):
            return True
        # A cut may precede the 'e'. Only a single leading nonzero digit
        # can start scientific notation. Check all possible binary64 scales.
        if mantissa[:1] == b"0" or mantissa[1:2] not in (b"", b"."):
            return False
        for power in range(-324, 309):
            suffix = f"e{power:+03d}".encode()
            if suffix.startswith(marker + exponent) and matches(
                float(mantissa + suffix)
            ):
                return True
    except ValueError:
        return False
    return False


def _legacy_bootstrap_stage(path):
    """Identify abandoned NamedTemporaryFile writes before the first M0 begin.

    The caller verifies the original start intent and the empty ledger. No
    temporary bytes become configuration, heartbeat or training history.
    """
    if not re.fullmatch(r"tmp[a-z0-9_]{8}", path.name):
        return False
    stat = path.stat()
    if stat.st_nlink != 1 or stat.st_size > 4096:
        return False
    raw = path.read_bytes()
    # A hard stop after file creation may precede even the first flush.
    heartbeat = b'{"time":'
    policy = b'{"batch_size":16,"evaluation":{'
    if heartbeat.startswith(raw) or policy.startswith(raw):
        return True
    if not raw.startswith((heartbeat, policy)):
        return False
    try:
        record = json.loads(raw.decode("ascii"))
    except UnicodeDecodeError:
        return False
    except json.JSONDecodeError as exc:
        if raw.startswith(heartbeat):
            return _legacy_heartbeat_cut(raw[len(heartbeat) :])
        return _legacy_token_cut(exc)
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    if raw not in (canonical, canonical + b"\n"):
        return False
    if raw.startswith(policy):
        meta = record.get("meta")
        return (
            isinstance(meta, dict)
            and type(meta.get("fraction")) in (int, float)
            and 0 < meta["fraction"] <= 0.20
            and isinstance(record.get("learning"), dict)
            and {"generations", "max_examples", "queue_per_replica"} <= record.keys()
        )
    return (
        set(record) == {"time"}
        and type(record["time"]) is float
        and math.isfinite(record["time"])
        and record["time"] > 0
    )


def validate_start(root):
    """Never seed a new run with the scores or workers of a lost ledger."""
    state = root / "state"
    interrupted = interrupted_start(root)
    if not (state / "ledger.db").exists() or interrupted:
        permitted = {state / "native-lineage.json"}
        staging = {"native-lineage.json", "command.json"}
        if interrupted:
            staging.update({"policy.json", "heartbeat.json", "status.json", "stop"})
            permitted.update(
                state / f
                for f in (
                    "command.json",
                    "trainer.lock",
                    "heartbeat.json",
                    "policy.json",
                    "stop",
                )
            )
            if (state / "ledger.db").is_file():
                permitted.update(
                    state / f"ledger.db{suffix}" for suffix in ("", "-wal", "-shm")
                )
            # Earlier supervisors could start dispatch before the first
            # train process. Only these exact, deterministic M0 requests
            # are replayable. Never accept prior scores or worker queues.
            for role in ("gate", "steer"):
                path = root / "requests/continuous" / f"{role}-000000000.json"
                if not path.is_symlink() and read(path) == {
                    "role": role,
                    "generation": 0,
                    "key": "M0",
                }:
                    permitted.add(path)
            if read(state / "status.json").get("stage") == "recovering":
                permitted.add(state / "status.json")
        # A crash can leave a partially written stage at any byte offset.
        # Never promote its contents. Only committed names have authority.
        if state.is_dir():
            for p in state.iterdir():
                if (
                    not p.is_symlink()
                    and p.is_file()
                    and (
                        is_pending(p, staging)
                        or interrupted
                        and _legacy_bootstrap_stage(p)
                    )
                ):
                    permitted.add(p)
        for directory in (
            "state",
            "incoming",
            "ckpt",
            "archive-lora",
            "admitted",
            "reports",
            "requests",
            "evalstate",
            "serve",
            "meta",
            "trials",
        ):
            if any(
                p.is_symlink() or (p.is_file() and p not in permitted)
                for p in (root / directory).rglob("*")
            ):
                raise ValueError(
                    "existing training artifacts without a ledger, choose a fresh root for M0"
                )
        return
    current = read(state / "current.json")
    complete = current.get("target") is not None and current["target"] == current.get(
        "completed"
    )
    forked = not current and read(state / "fork.json").get("generation") is not None
    if not (complete or forked):
        raise ValueError("choose a fresh root for M0 or resume the existing lineage")


def bind_native_lineage(root, *, resume):
    """Refuse any upgrade in place before starting services or changing stop state."""
    state = root / "state"
    marker = state / "native-lineage.json"
    protocol = NATIVE_LINEAGE
    if marker.is_symlink() or (marker.exists() and read(marker) != protocol):
        raise ValueError("incompatible lineage marker")
    if (state / "ledger.db").exists():
        if read(marker) != protocol:
            raise ValueError(
                "historical ledger is read-only, choose a fresh M0 run name"
            )
        return
    if resume:
        raise ValueError("no native ledger")
    validate_start(root)
    if not marker.exists():
        write(marker, protocol)


def setup(root):
    if root.parent.name == "continuous":
        holdouts.prepare(root.parent.parent)
    for name in (
        "state/jobs",
        "state/generations",
        "ckpt",
        "archive-lora",
        "incoming",
        "admitted",
        "requests/continuous",
        "reports/steer",
        "reports/continuous",
        "evalstate",
        "serve",
        "meta",
        "trials",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    # Compose mounts this file into the rollout workers. Create the inode
    # first so a missing bind source cannot become a directory.
    (root / "retention.lock").touch(exist_ok=True)


@contextmanager
def retention(root):
    """Publish a durable consumer claim before the cleaner may select this snapshot."""
    if not root.is_dir():
        raise ValueError(f"lineage not found: {root.name}")
    with (root / "retention.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def fingerprint():
    paths = [Path("docker/Dockerfile.medchem")]
    for pattern in (
        "rsi/**/*.py",
        "configs/**/*.yaml",
        "docker/medchem*",
        "docker/continuous.yaml",
    ):
        paths.extend(sorted(Path().glob(pattern)))
    h = hashlib.sha256()
    for p in paths:
        h.update(str(p).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def docker(*args, capture=False, check=True, timeout=None):
    return subprocess.run(
        ["docker", *args],
        check=check,
        timeout=timeout,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )


def compose(*args, **kw):
    return docker("compose", "-f", "docker/continuous.yaml", *args, **kw)


def build(assets):
    """Controller updates rebuild code images only. Data and models are immutable."""
    legacy = ["compose", "-f", "docker/medchem.yaml", "--profile", "prepare"]
    marker = read(assets / "continuous-build.json")
    source = fingerprint()

    def images():
        return docker(
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            "rsi-medchem-cpu:local",
            "rsi-medchem-train:local",
            capture=True,
            check=False,
        ).stdout

    if marker.get("source") != source or marker.get("images") != images():
        docker(*legacy, "build", "prepare", "worker")
        write(assets / "continuous-build.json", {"source": source, "images": images()})
    vllm = compose("config", "--images", "vllm0", capture=True).stdout.strip()
    if not re.fullmatch("vllm/vllm-openai@sha256:[0-9a-f]{64}", vllm):
        raise ValueError("missing vLLM image digest")
    if docker("image", "inspect", vllm, capture=True, check=False).returncode:
        compose("pull", "vllm0")
    if not (assets / "ready.json").exists():
        # Use the input directory, never the per-run checkpoint directory.
        subprocess.run(
            [
                "docker",
                *legacy,
                "run",
                "--rm",
                "--no-deps",
                "--pull",
                "never",
                "-T",
                "prepare",
            ],
            env={**os.environ, "MC_ROOT": str(assets)},
            check=True,
        )
    manifest = read(assets / "public/manifest.json")
    checksum = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if read(assets / "ready.json").get("data") != checksum or not manifest:
        raise ValueError("unverified data split")
    if (
        hashlib.sha256((assets / "public/train.jsonl").read_bytes()).hexdigest()
        != manifest["files"]["train"]
    ):
        raise ValueError("training partition changed")


def up(*names, check=False, timeout=None):
    return compose(
        "up",
        "-d",
        "--no-build",
        "--pull",
        "never",
        "--no-deps",
        *names,
        check=check,
        timeout=timeout,
    )


def running():
    return set(
        compose("ps", "--status", "running", "--services", capture=True).stdout.split()
    )


_WRITERS = tuple(f"generate{i}" for i in range(5))


def writer_containers(*services):
    return compose(
        "ps", "--all", "--quiet", *(services or _WRITERS), capture=True
    ).stdout.split()


def stop_previous_writers(*services):
    """Fence ledger or rollout writers under the host lease before a new epoch.

    Old workers held jobs on unlinked inodes. Neither an empty queue nor
    idle log locks imply that all their responses have landed. Include all
    five slots even during a comparison, and check restarting containers too.
    """
    ids = writer_containers(*services)
    if not ids:
        return
    compose("stop", "-t", "30", *(services or _WRITERS))
    # Inspect the original IDs, including a worker which disappeared from
    # the service listing. A different producer must not enter mid-handoff.
    states = docker(
        "inspect", "--format", "{{.State.Status}}", *ids, capture=True
    ).stdout.split()
    if (
        len(states) != len(ids)
        or any(s not in ("exited", "created") for s in states)
        or set(writer_containers(*services)) - set(ids)
    ):
        raise RuntimeError("previous writers have not stopped")


def available():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {int(i): int(m) for i, m in (line.split(",") for line in rows.splitlines())}


def required(root, services, shadow):
    free = available()
    needed = []
    # An unavailable helper can never stop GPU 7. A busy GPU is left alone.
    if "train" not in services and free.get(7, 0) > 76000:
        needed.append("train")
    # The trainer publishes current.json only after Ledger.begin commits.
    # Model servers may warm up in parallel, but no other writer may seed a
    # new lineage before the trainer has durably acknowledged this epoch.
    state = root / "state"
    command = read(state / "command.json")
    ready = not command.get("native_learning") or (
        read(state / "current.json").get("epoch") == command["epoch"]
    )
    if ready and "dispatcher" not in services:
        needed.append("dispatcher")
    development = (root / "state/branch.json").is_file()
    for i in range(5 if development else 7):
        if i == 4 and shadow:
            continue
        name = f"vllm{i}"
        if name not in services and free.get(i, 0) > 90000:
            needed.append(name)
        if (
            ready
            and i < 5
            and not (shadow and i >= 3)
            and (name in services or name in needed)
            and f"generate{i}" not in services
        ):
            needed.append(f"generate{i}")
    if ready and not development and "assessment" not in services:
        needed.append("assessment")
    if needed:
        print("Starting", needed, flush=True)
        if "train" in needed:
            up("train")
            needed.remove("train")
        if needed:
            up(*needed)


ROLES = ("teaching", "curriculum", "strategy")


def _available_model(root, key, *, teacher=True):
    if key == "M0":
        return True
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        return False
    ckpt = root / "ckpt"
    if teacher:
        # Match shadow._run and the rollout pool, including recovered teachers.
        return export_valid(selection_folder(ckpt, key), key)
    # The training parent needs the original checkpoint, never a serving copy.
    path = ckpt / key / "binding.json"
    return path.resolve() == path and path.is_file() and read(path).get("key") == key


def _arm_exhausted(receipt):
    limit = receipt.get("arm_limit_gpu_seconds")
    return limit is not None and any(
        row["seconds"] >= limit for row in receipt.get("arm_gpu_seconds", ())
    )


def _next_trial(root, current, cost, done, registry, job):
    """Try the longest-waiting eligible role. Missing educators never gate strategy."""
    last = cost.get("by_role", {})
    educators = read(root / "incoming/champions/educators.json")
    for role in sorted(ROLES, key=lambda name: last.get(name, 0)):
        if last.get(role, 0) >= job["generation"]:
            continue
        if role == "strategy":
            # Do not overwrite a promotion before the learner has seen it.
            if done.get("status") == "adopted" and done["generation"] > current.get(
                "last_trial", 0
            ):
                continue
        else:
            if not registry:
                continue
            general = registry.get("general", "M0")
            incumbent = educators.get(
                role, "M0" if "family_teachers" in registry else general
            )
            candidate = job["key"] if incumbent != job["key"] else general
            if candidate == incumbent or not all(
                _available_model(root, k, teacher=k != job["key"])
                for k in (candidate, incumbent)
            ):
                continue
            job.update(role=role, incumbent_key=incumbent, candidate_key=candidate)
        job.update(trial_id=uuid.uuid4().hex, slice_id=uuid.uuid4().hex)
        return job
    return None


def _incompatible_trial(job, current):
    return bool(job) and (not job.get("code") or job["code"] != current.get("code"))


def _quarantine_trial(directory, job, receipt):
    """Caller holds the retention lock. Pin every model before dropping any pin."""
    trial_id = job.get("trial_id")
    if not trial_id:
        # Legacy single-shot trials have no journal ID. Give their pins a
        # stable name so an interrupted quarantine can safely be repeated.
        trial_id = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[
            :32
        ]
    if not re.fullmatch(r"[0-9a-f]{32}", trial_id):
        raise ValueError("invalid paused trial id")
    write(
        directory / "incompatible" / f"{trial_id}.json",
        dict(
            job,
            reason="code_changed" if job.get("code") else "unknown_code",
            receipt=receipt
            if receipt and receipt.get("trial_id") == trial_id
            else None,
        ),
    )


def _retire_changed_trials(root, current):
    """Settle abandoned native comparisons while holding retention.lock.

    An old image cannot safely finish this chain. Preserve its evidence and
    cost, retire only its own references, and leave the current generation
    available for an unrelated trial. Never publish a synthetic decision to
    the learner (that would consume last_trial).
    """
    meta = root / "meta"
    if (
        not current.get("recipe", {}).get("native_learning")
        or not current.get("code")
        or current.get("experiment")
        or (root / "state/branch.json").exists()
        or (meta / "active.json").exists()
    ):
        return
    records = {
        key: read(meta / f"{key}.json") for key in ("decision", "paused", "request")
    }
    if records["decision"].get("status") != "shortlisted":
        del records["decision"]
    expired = {}
    for name, record in records.items():
        if (
            record.get("role", "strategy") not in ROLES
            or "strategy_experiment" in record
            or not _incompatible_trial(record, current)
        ):
            continue
        # Teaching and curriculum compare only one horizon, so their
        # stable identity across pauses is the trial ID itself.
        chain = record.get("strategy_id") or record.get("trial_id")
        if not isinstance(chain, str) or not re.fullmatch("[0-9a-f]{32}", chain):
            # A pre-chain shortlist also cannot survive a change of code.
            # Legacy paused/draining jobs use the explicit quarantine below.
            if name != "decision":
                continue
            chain = hashlib.sha256(
                json.dumps(record, sort_keys=True).encode()
            ).hexdigest()
        expired.setdefault(chain, {})[name] = record

    for chain, receipts in expired.items():
        retired = meta / "retired" / chain / "receipt.json"
        if not retired.exists():
            write(
                retired,
                {
                    "reason": "code_changed",
                    "replacement_code": current["code"],
                    "cost": read(meta / "cost.json"),
                    **receipts,
                },
            )
        # Retain the complete evidence before unlinking the live requests.
        # A retry after interruption may see only a subset of the same receipt.
        proof = read(retired)
        if any(proof.get(k) != v for k, v in receipts.items()):
            raise ValueError("inconsistent retired trial receipt")
        if "request" in receipts:
            (meta / "drain.json").unlink(missing_ok=True)
        for name in receipts:
            (meta / f"{name}.json").unlink(missing_ok=True)


def trial_request(root):
    """The supervisor holds retention.lock while settling and issuing claims."""
    branch = read(root / "state/branch.json")
    if not branch.get("meta_trials", True) or (root / "meta/active.json").exists():
        return None
    current = read(root / "state/current.json")
    policy = read(root / "state/policy.json").get("meta")
    e8 = branch.get("arm") == "E8"
    if not policy or current.get("fixed") or (not e8 and not current.get("completed")):
        return None
    if e8 and (
        not current.get("strategy_origin")
        or current.get("strategy_applied")
        or current.get("experiment") != branch["experiment"]
        or current["strategy_origin"]["key"] != branch["parent"]
    ):
        return None
    _retire_changed_trials(root, current)
    done = read(root / "meta/decision.json")
    cost = read(root / "meta/cost.json")
    resumable = policy.get("resumable_trials") and current["recipe"].get("enhanced")
    spent = cost.get("spent", 0)
    regular = current["gpu_seconds"] + sum(
        read(p).get("gpu_seconds", 0)
        for p in (root / "incoming").glob("*/counter.json")
    )
    fraction = policy["fraction"]
    if not 0 < fraction <= 0.20:
        raise ValueError("development trials may use at most 20% of total GPU time")
    budget = regular * fraction / (1 - fraction) - spent
    if not math.isfinite(budget) or budget < policy["min_gpu_hours"] * 3600:
        return None
    if resumable:
        paused = read(root / "meta/paused.json")
        receipt = cost.get("trial", {})
        if (
            paused
            and paused.get("trial_id")
            and receipt.get("trial_id") == paused["trial_id"]
            and _arm_exhausted(receipt)
        ):
            # Older hosts could leave an exhausted trial marked paused. Skip
            # that allocation even when a later slice has earned fresh budget.
            if e8:
                return None
        elif _incompatible_trial(paused, current):
            # A trial journal is immutable. Preserve its work and parent pins,
            # but never present it to the next build as a resumable slice.
            return None
        elif paused:
            keys = (
                paused["key"],
                paused.get("candidate_key", "M0"),
                paused.get("incumbent_key", "M0"),
            )
            if not all(
                _available_model(root, key, teacher=key != paused["key"])
                for key in keys
            ):
                raise ValueError("missing paused trial checkpoint")
            return dict(paused, budget=budget, slice_id=uuid.uuid4().hex)
    last = max(done.get("generation", 0), cost.get("generation", 0))
    if not resumable and last and current["completed"] < last + policy["interval"]:
        return None
    continuation = (
        current["recipe"].get("learning_v3") and done.get("status") == "shortlisted"
    )
    if e8:
        # One comparison from a fixed parent. No generation boundary is
        # needed between horizons, but the same GPU budget still applies.
        parent = current["strategy_origin"]
        generation = parent["generation"]
        if not resumable or (
            done
            and (
                done.get("strategy_experiment") != branch["experiment"]
                or done.get("parent") != parent["key"]
                or done.get("generation") != generation
                or done.get("status") != "shortlisted"
                or done.get("steps") not in (16, 32)
                or done.get("arms", {}).get("incumbent") != current["recipe"]
            )
        ):
            return None
    else:
        generation = done["generation"] if continuation else current["completed"]
        parent = read(root / "state/generations" / f"{generation:09}.json")
        if not parent or parent["recipe"] != current["recipe"]:
            return None
        if continuation and (
            not resumable
            or not re.fullmatch(r"[0-9a-f]{32}", done.get("strategy_id") or "")
            or done.get("code") != current.get("code")
            or done.get("role") != "strategy"
            or done.get("steps") not in (32, 64)
            or done.get("parent") != parent["key"]
            or done.get("arms", {}).get("incumbent") != parent["recipe"]
            or done["arms"].get("proposed") != done.get("shortlist")
            or any(done.get(k) != policy[k] for k in ("train_seeds", "eval_seeds"))
            or generation > current["completed"]
        ):
            return None
    if not _available_model(root, parent["key"], teacher=False):
        return None
    job = {
        "generation": generation,
        "key": parent["key"],
        "recipe": current["recipe"],
        "history": done["history"] if continuation else current["history"],
        "budget": budget,
        "applied_steps": current.get("step", 0),
        "curriculum_steps": parent.get("trial_cursor", {}).get("curriculum_steps", {}),
        "recent_drawings": parent.get("trial_cursor", {}).get("recent_drawings", []),
    }
    if current.get("code"):
        job["code"] = current["code"]
    if current["recipe"].get("learning_v3"):
        job["exposure"] = parent.get("trial_cursor", {}).get("exposure", {})
        job["native_exposure"] = parent.get("trial_cursor", {}).get(
            "native_exposure", {}
        )
        job["applied_steps"] = parent["step"]
    champions = root / "incoming/champions"
    registry = read(champions / "registry.json")
    if e8:
        job.update(
            strategy_experiment=branch["experiment"],
            trial_id=uuid.uuid4().hex,
            slice_id=uuid.uuid4().hex,
        )
    elif continuation:
        # The same generation may run all three horizons. A new trial ID
        # gives each its own bounded allocation and resumable step journal.
        job.update(trial_id=uuid.uuid4().hex, slice_id=uuid.uuid4().hex)
    elif resumable:
        if not _next_trial(root, current, cost, done, registry, job):
            return None
        if current["recipe"].get("learning_v3") and "role" not in job:
            job["strategy_id"] = job["trial_id"]
    elif registry:
        index = (ROLES.index(cost.get("last_role", "strategy")) + 1) % len(ROLES)
        role = ROLES[index]
        if role != "strategy":
            general = registry.get("general", "M0")
            incumbent = read(champions / "educators.json").get(role, general)
            candidate = parent["key"] if incumbent != parent["key"] else general
            if candidate != incumbent:
                if not all(
                    _available_model(root, k, teacher=k != parent["key"])
                    for k in (incumbent, candidate)
                ):
                    return None
                job.update(role=role, incumbent_key=incumbent, candidate_key=candidate)
    plan = telemetry.trial_plan(current, done, job.get("role", "strategy"), policy)
    if budget < plan.pop("hours") * 3600:
        return None
    job.update(plan)
    return job


def _role_publication(root, job, decision):
    """Plan the publication under retention.lock, without changing any reader.

    None denotes an invalid comparison. An empty mapping is a valid trial
    without a publishable result, e.g. a pending or exhausted slice.
    """
    role = job["role"]
    expected = {
        "generation": job["generation"],
        "parent": job["key"],
        "role": role,
        "incumbent_key": job["incumbent_key"],
        "candidate_key": job["candidate_key"],
    }
    if any(decision.get(k) != v for k, v in expected.items()):
        return None
    if decision.get("status") in ("incomplete", "paused", "insufficient"):
        return {}
    if (
        role not in ("teaching", "curriculum")
        or job["incumbent_key"] == job["candidate_key"]
        or decision.get("status") not in ("adopted", "unchanged")
        or (
            job.get("recipe", {}).get("native_learning")
            and not re.fullmatch(r"[0-9a-f]{32}", job.get("trial_id") or "")
        )
    ):
        return None
    winner = job[
        "candidate_key" if decision["status"] == "adopted" else "incumbent_key"
    ]
    if decision.get("winner_key") != winner or not _available_model(
        root, winner, teacher=winner != job["key"]
    ):
        return None
    path = root / "incoming/champions/educators.json"
    teachers = read(path)
    if teachers.get(role, job["incumbent_key"]) not in (job["incumbent_key"], winner):
        return None
    # Freeze the tested incumbent even if the solver advanced during a trial.
    teachers[role] = winner
    teachers["pins"] = sorted(
        {teachers[r] for r in ("teaching", "curriculum") if r in teachers}
    )
    return teachers


def _settle_slice(directory, job, decision, previous, elapsed, valid, *, archived=None):
    """Settle each two-card allocation once, including a lost worker result."""
    trial_id, slice_id = job["trial_id"], job["slice_id"]
    if previous.get("trial_id") != trial_id:
        previous = {}
    charges = previous.get("slice_gpu_seconds", {})
    if slice_id in charges:
        return previous  # host restart after cost.json, before clearing active.json

    record = decision if valid else read(directory / "progress.json")
    if record.get("trial_id") != trial_id or record.get("slice_id") != slice_id:
        record = {}
    measured = record.get("gpu_seconds", 0)
    charged = max(2 * elapsed, measured)
    if archived is not None:
        if archived < measured:
            raise ValueError("archived charge below worker time")
        charged = archived
    receipt = dict(
        previous,
        trial_id=trial_id,
        slice_gpu_seconds={**charges, slice_id: charged},
        total_gpu_seconds=previous.get("total_gpu_seconds", 0) + charged,
    )
    for key in ("arm_limit_gpu_seconds", "arm_gpu_seconds", "stage_seconds"):
        if key in record:
            receipt[key] = record[key]
    receipt["arm_cost_complete"] = (
        valid
        and previous.get("arm_cost_complete", True)
        and record.get("arm_cost_complete", True)
    )
    if not valid and record.get("arm"):
        # The last phase was still in flight. Debit the active arm through the
        # observed end of the allocation, but never present that as exact timing.
        rows = receipt.setdefault("arm_gpu_seconds", [])
        for row in rows:
            if row["arm"] == record["arm"] and row["seed"] == record["seed"]:
                break
        else:
            row = {"arm": record["arm"], "seed": record["seed"], "seconds": 0}
            rows.append(row)
        row["seconds"] += charged - measured
    return receipt


def finish_trial(directory, active):
    with retention(directory.parent):
        job = read(directory / "request.json")
        role = job.get("role", "strategy")
        path = directory / (
            "decision.json" if role == "strategy" else "role-decision.json"
        )
        resumable = "trial_id" in job
        decision = read(directory / "slice-result.json" if resumable else path)
        # The supervisor may be coming back after the host was powered off.
        # Count only intervals with a running service or a recorded result.
        now = time.time()
        record = read(directory / "active.json")
        if record and (record["start"], record["prior"]) != (
            active["start"],
            active["prior"],
        ):
            raise ValueError("trial allocation changed")
        active = record or active
        end = active.get("ended", min(now, active.get("heartbeat", now) + 10))
        archivable = resumable and bool(re.fullmatch(r"[0-9a-f]{32}", job["trial_id"]))
        saved = archived_charge(directory.parent, job) if archivable else None
        if resumable and saved is None and "ended" not in active:
            # A retry after an archive or metadata write failure must settle the
            # same allocation, even if the host is restarted much later.
            write(directory / "active.json", dict(active, ended=end))
        elapsed = max(0, end - active["start"])
        matches = not resumable or (
            all(decision.get(k) == job[k] for k in ("trial_id", "slice_id"))
            and decision.get("parent") == job["key"]
            and decision.get("role") == role
        )
        seconds = decision.get("gpu_seconds")
        valid = (
            matches
            and type(seconds) in (float, int)
            and math.isfinite(seconds)
            and seconds >= 0
            and (
                "strategy_id" not in job
                or all(decision.get(k) == job[k] for k in ("strategy_id", "steps"))
            )
            and (
                "strategy_experiment" not in job
                or all(
                    decision.get(k) == job[k] for k in ("strategy_experiment", "steps")
                )
            )
            and decision.get("generation") == job["generation"]
        )
        publication = None
        if valid and role != "strategy":
            publication = _role_publication(directory.parent, job, decision)
            valid = publication is not None
        if not valid:
            decision = {
                "status": "paused" if resumable and not matches else "incomplete",
                "role": role,
                "generation": job["generation"],
                "parent": job["key"],
                "reason": "shadow ended without a matching result",
                "gpu_seconds": 2 * elapsed,
            }
        book = read(directory / "cost.json")
        by_role = book.get("by_role", {})
        by_role[role] = job["generation"]
        cost = {
            "generation": job["generation"],
            "last_role": role,
            "by_role": by_role,
        }
        charged = max(2 * elapsed, decision["gpu_seconds"])
        if resumable:
            # An earlier host may already have made a durable two-card
            # settlement without a matching cost.json or end timestamp.
            # Recompute every other field from the worker and the prior book.
            receipt = _settle_slice(
                directory,
                job,
                decision,
                book.get("trial", {}),
                elapsed,
                valid,
                archived=saved,
            )
            cost["trial"] = receipt
            charged = receipt["slice_gpu_seconds"][job["slice_id"]]
            decision.update(receipt, slice_id=job["slice_id"], gpu_seconds=charged)
            if decision["status"] == "paused" and _arm_exhausted(receipt):
                # Settlement includes the unfinished phase of a killed worker.
                # Match Budget.check before allocating GPUs for another slice.
                decision.update(status="insufficient", reason="arm_budget_exhausted")
            if "strategy_experiment" in job:
                decision.update(
                    strategy_experiment=job["strategy_experiment"], steps=job["steps"]
                )
            if "strategy_id" in job and decision["status"] == "shortlisted":
                # Store the history used by this trial while the learner's
                # history, weak skills and queue continue to change.
                decision.update(history=job["history"], code=job["code"])
        # Keep private comparison evidence off the training and shadow mounts.
        # Never release the active slice or reap its files on archive failure.
        if archivable and decision["status"] not in ("paused", "incomplete"):
            archive_trial(directory.parent, job, decision)
        elif saved is not None:
            raise ValueError("archived trial changed")
        # Commit global spend and the corresponding trial receipt atomically.
        cost["status"] = decision["status"]
        write(directory / "cost.json", dict(cost, spent=active["prior"] + charged))
        if resumable:
            prefix = f"{role}-" if role in ("curriculum", "teaching") else ""
            if "strategy_experiment" in job:
                prefix = f"e8-{int(job['steps'])}-"
            elif "strategy_id" in job:
                prefix = f"strategy-{int(job['steps'])}-"
            write(directory / f"trial-{prefix}{job['generation']:09}.json", decision)
            write(
                directory / "progress.json",
                {
                    "time": now,
                    "trial_id": job["trial_id"],
                    "slice_id": job["slice_id"],
                    "role": role,
                    "generation": job["generation"],
                    "status": decision["status"],
                    "gpu_seconds": charged,
                    "total_gpu_seconds": receipt["total_gpu_seconds"],
                    "arm_cost_complete": receipt["arm_cost_complete"],
                },
            )
        if decision.get("reason") == "IncompatibleTrial":
            _quarantine_trial(directory, job, receipt if resumable else None)
        if decision["status"] == "paused":
            write(directory / "paused.json", job)
        else:
            if resumable or not valid:
                write(path, decision)
            # This is the only point at which running generators can observe
            # a new educator. The evidence, settlement and role receipt are
            # already durable. Retrying the publication is idempotent.
            if publication:
                write(
                    directory.parent / "incoming/champions/educators.json", publication
                )
            (directory / "paused.json").unlink(missing_ok=True)
        (directory / "drain.json").unlink(missing_ok=True)
        (directory / "active.json").unlink(missing_ok=True)
        sync_directory(directory)
    if archivable and decision["status"] not in ("paused", "incomplete"):
        folder = directory.parent / "trials" / ("trial-" + job["trial_id"])
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder)
        if decision["status"] != "shortlisted" and re.fullmatch(
            r"[0-9a-f]{32}", job.get("strategy_id", "")
        ):
            material = directory.parent / "trials" / ("strategy-" + job["strategy_id"])
            if material.is_dir() and not material.is_symlink():
                shutil.rmtree(material)


def _observe_shadow(root, active, *, ended=False):
    """Persist the last live observation even while the trainer is draining."""
    now = time.time()
    with retention(root):
        active = dict(active, heartbeat=now)
        if ended:
            active["ended"] = now
        write(root / "meta/active.json", active)


def shadow_step(root, services):
    directory = root / "meta"
    active = read(directory / "active.json")
    current = read(root / "state/current.json")
    if not active and "shadow" in services:
        # Never retire or supersede a live worker, even while its supervisor
        # is recovering the allocation record.
        return True
    if current.get("recipe", {}).get("native_learning"):
        if not active:
            # A depleted queue defers scheduling, never stale-pin cleanup.
            with retention(root):
                _retire_changed_trials(root, current)
        supply = telemetry.supply(root, current, read, write)
        if supply["shortage"]:
            if active and "shadow" in services:
                # Budget.check pauses the journal at a recoverable boundary.
                if not (directory / "yield.json").exists():
                    write(directory / "yield.json", {"time": time.time()})
            elif not active:
                (directory / "drain.json").unlink(missing_ok=True)
                return False
        if not active:
            (directory / "yield.json").unlink(missing_ok=True)
    if active:
        if "shadow" in services:
            _observe_shadow(root, active)
            return True
        finish_trial(directory, active)
        up("vllm4", "generate3", "generate4")
        return False
    if not {"vllm3", "vllm4", "generate3", "generate4"} <= services:
        return False
    drain = directory / "drain.json"
    acks = [root / f"incoming/{i}/drained.json" for i in (3, 4)]
    with retention(root):
        current = read(root / "state/current.json")
        paused = read(directory / "paused.json")
        pending = read(drain)
        request = read(directory / "request.json") if pending else {}
        if _incompatible_trial(paused, current):
            _quarantine_trial(
                directory, paused, read(directory / "cost.json").get("trial")
            )
            (directory / "paused.json").unlink()
        if pending:
            if _incompatible_trial(request, current):
                _quarantine_trial(
                    directory, request, read(directory / "cost.json").get("trial")
                )
                drain.unlink()
                return False
            if pending.get("generation") != request.get("generation"):
                drain.unlink()
                return False
            if any(read(path) != pending for path in acks):
                return False
            if current.get("recipe", {}).get("native_learning") and shortage(
                root / "incoming", current, read
            ):
                drain.unlink(missing_ok=True)
                return False
        else:
            if current.get("recipe", {}).get("learning_v3") and not current[
                "recipe"
            ].get("native_learning"):
                # Keep two rollout GPUs until a full queue allowance is available.
                # A bounded delay prevents indefinite starvation of comparisons.
                supply = sum(1 for _ in (root / "incoming").glob("[0-4]/ready/*.json"))
                delay = directory / "supply-delay.json"
                if supply < 8:
                    start = read(delay).get("since")
                    if start is None:
                        write(delay, {"since": time.time()})
                        return False
                    if time.time() - start < 120:
                        return False
            job = trial_request(root)
            if not job:
                return False
            if current.get("recipe", {}).get("native_learning") and shortage(
                root / "incoming", current, read
            ):
                return False
            if "trial_id" in job:
                job.setdefault("initial_budget", job["budget"])
            (directory / "supply-delay.json").unlink(missing_ok=True)
            write(directory / "request.json", job)
            # An initial M0 contest can be in flight before the registry is
            # first published. The selection owner already knows how to drain.
            if (
                current.get("recipe", {}).get("native_learning")
                or (root / "incoming/champions/registry.json").is_file()
                or read(root / "incoming/4/progress.json").get("role") == "selection"
            ):
                write(drain, {"generation": job["generation"], "id": uuid.uuid4().hex})
                return False
        start = time.time()
        write(
            directory / "active.json",
            {
                "start": start,
                "heartbeat": start,
                "prior": read(directory / "cost.json").get("spent", 0),
            },
        )
    compose("stop", "-t", "12", "generate3", "generate4", "vllm4")
    if available().get(4, 0) > 76000:
        up("shadow")
    return True


def _finish_smoke(root, branch, current, services):
    """Keep the CPU dispatcher alive until it acknowledges this exact final LoRA."""
    from scripts.continuous_cache import committed

    if validate_branch(branch) != read(root / "serve/development.json"):
        raise ValueError("inconsistent development markers")
    state, rows, _ = committed(root)
    row = rows[-1]
    step, key = row["step"], row["key"]
    tip = {"step": step, "key": key}
    if (
        state["epoch"] != current["epoch"]
        or state["experiment"] != branch["experiment"]
        or current["experiment"] != branch["experiment"]
        or step != branch["start_step"] + branch["updates"]
        or step != current["step"]
        or key != current["latest"]
        or current["metrics"]["peft"] != row["metrics"]["peft"]
        or read(root / "state/published.json") != tip
    ):
        raise ValueError("development tip differs from committed checkpoint")
    folder = root / "ckpt" / key
    training = read(folder / "train_binding.json")
    job = root / "state/jobs" / f"{step:012}.json"
    expected = export_job(row)
    requested = False
    for second in range(121):
        if second:
            time.sleep(1)
        if (root / "state/stop").exists():
            return None
        if not job.exists():
            # dispatch writes latest and only then removes the job. A stale
            # acknowledgement or a damaged derived copy can be replayed once.
            if read(root / "serve/latest.json") == expected and export_valid(
                folder, key
            ):
                binding = read(folder / "binding.json")
                if binding == dict(
                    training,
                    served=binding["served"],
                    served_config=binding["served_config"],
                ):
                    return tip
            if requested:
                raise ValueError(f"invalid serving export for step {step}")
            write(job, expected)
            requested = True
        if second == 0 and "dispatcher" not in services:
            up("dispatcher", check=True, timeout=30)
    raise TimeoutError(f"dispatcher did not acknowledge step {step} within 120s")


def serve(root, epoch):
    # The file descriptor holding the GPU lease is inherited only by this supervisor.
    cleaner = None
    while True:
        try:
            command = read(root / "state/command.json")
            if command.get("epoch") != epoch:
                return
            status = read(root / "state/status.json")
            current = read(root / "state/current.json")
            stop = (root / "state/stop").exists()
            services = running()
            write(
                root / "supervisor.json",
                {
                    "pid": os.getpid(),
                    "time": time.time(),
                    "services": sorted(services),
                    "epoch": epoch,
                },
            )
            finished = (
                current.get("epoch") == epoch
                and status.get("stage") == "stopped"
                and status.get("time", 0) >= command["requested"]
            ) or (stop and "train" not in services)
            if stop or finished:
                active = read(root / "meta/active.json")
                if active and "shadow" in services:
                    _observe_shadow(root, active)
                if finished:
                    break
            else:
                try:
                    if command.get("native_learning") and current.get("epoch") != epoch:
                        # Ignore the previous epoch's build and trial cursor
                        # until the current trainer announces its identity.
                        shadow = "shadow" in services
                    else:
                        shadow = shadow_step(root, services)
                except (OSError, KeyError, ValueError, subprocess.SubprocessError):
                    traceback.print_exc()
                    shadow = "shadow" in services
                required(root, services, shadow)
                try:
                    if current.get("recipe", {}).get("enhanced"):
                        telemetry.sample(root, shadow, read, write)
                except (OSError, ValueError):
                    traceback.print_exc()
                if current.get("step", 0) > 2 and (
                    cleaner is None or cleaner.poll() is not None
                ):
                    cleaner = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "scripts.continuous_cache",
                            "--root",
                            str(root),
                            "--watch-epoch",
                            epoch,
                            "--apply",
                        ],
                        stdin=subprocess.DEVNULL,
                    )
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            traceback.print_exc()
        time.sleep(10)
    # Capture the end of a live allocation before slower, unrelated services
    # are torn down or archived. Never advance a missing worker's heartbeat.
    if active and "shadow" in services:
        stopped = compose("stop", "-t", "30", "shadow", check=False)
        if not getattr(stopped, "returncode", 0):
            _observe_shadow(root, active, ended=True)
    result = {"stopped": True, "epoch": epoch}
    failure = None
    # A two-update E10 check can finish between two dispatch polls, well
    # inside a generation. Archival alone cannot export an intra-generation tip.
    if not stop and not status.get("manual"):
        try:
            branch = read(root / "state/branch.json")
            if branch.get("arm") == "E10" and branch.get("updates") == 2:
                result["exported"] = _finish_smoke(root, branch, current, services)
        except Exception as exc:  # noqa: BLE001 - re-raise after releasing the services
            failure = exc
            result["export_error"] = str(exc)
    # Do not wait for a score. Unfinished requests stay on disk.
    compose("down", "--timeout", "30")
    # A short run may end between two cleaner sweeps, or before first export.
    if (root / "state/ledger.db").is_file():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.continuous_cache",
                "--root",
                str(root),
                "--apply",
                "--archive-only",
            ],
            check=False,
        )
    if (root / "meta/active.json").exists():
        finish_trial(root / "meta", read(root / "meta/active.json"))
    (root / "meta/drain.json").unlink(missing_ok=True)
    write(root / "supervisor.json", dict(result, time=time.time()))
    if failure is not None:
        raise RuntimeError(f"E10 export failed: {failure}") from failure


def lease(assets):
    lock = (assets / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(
            "A supervisor already owns this GPU pool. Use make medchem-progress."
        ) from exc
    return lock


def generation(root, gen):
    row = read(root / "state/generations" / f"{gen:09}.json")
    if not row:
        raise ValueError(f"{root.name} G{gen}: generation not committed")
    if not re.fullmatch(r"[0-9a-f]{64}", row["key"]) or row.get("generation") != gen:
        raise ValueError(f"{root.name} G{gen}: invalid generation record")
    return row


def saved(root, row, *, training=False):
    """Check the requested boundary before publishing a branch or final request."""
    key = row["key"]
    folder = root / "ckpt" / key
    which = "training" if training else "serving"
    message = (
        f"{root.name} G{row['generation']}: {which} checkpoint not retained or invalid"
    )
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(message)

    from scripts.continuous_cache import sha, validate

    try:
        if training:
            validate(folder, row, full=True)
        else:
            record = read(folder / "binding.json")
            if (
                record["key"] != key
                or record["step"] != row["step"]
                or record["peft"] != row["metrics"]["peft"]
                or sha(folder / "vllm/adapter_config.json") != record["served_config"]
                or sha(folder / "vllm/adapter_model.safetensors") != record["served"]
            ):
                raise ValueError(message)
    except (OSError, KeyError, ValueError, TypeError, struct.error) as exc:
        raise ValueError(message) from exc
    return folder


def final_root(assets, name, *, compare=False):
    """A named M0 mainline can use the same one-shot protocol as main."""
    if not re.fullmatch("[a-z][a-z0-9_-]{0,60}", name) or name == "control":
        raise ValueError("invalid final lineage")
    root = assets / "continuous" / name
    if (
        root.is_symlink()
        or (root / "state/branch.json").exists()
        or (root / "serve/development.json").exists()
    ):
        raise ValueError("development runs cannot claim a final cohort")
    if name == "main" and not (root / "state/native-lineage.json").exists():
        return root
    identity = None
    for path in [root, *([root.parent / "control"] if compare else [])]:
        state = path / "state"
        current = read(state / "current.json")
        if (
            path.is_symlink()
            or (state / "native-lineage.json").is_symlink()
            or read(state / "native-lineage.json") != NATIVE_LINEAGE
            or not (state / "ledger.db").is_file()
            or (state / "branch.json").exists()
            or (state / "fork.json").exists()
            or (path / "serve/development.json").exists()
            or current.get("experiment")
            or not current.get("recipe", {}).get("native_learning")
            or bool(current.get("fixed")) != (path != root)
            or not current.get("identity")
            or (identity is not None and current["identity"] != identity)
        ):
            raise ValueError("incompatible or uncommitted final lineage")
        identity = current["identity"]
    return root


def validate_final_claim(root, role, data=None):
    """Check every durable use of the cohort under the shared publication lock.

    The legacy evaluator did not publish a global claim. In particular, a
    request file can disappear after the evaluator has opened the holdout.
    Registration passes no data and therefore cannot match a prior attempt.
    """
    conflict = "another final comparison was already requested"
    shared = root.parent
    assets = shared.parent
    owner = {"lineage": root.name, "request": data}
    claimed = holdouts.check(assets / "holdouts", role, owner if data else None)
    claim = shared / f".{role}-claim.json"
    if claim.is_symlink() or (claim.exists() and (not data or read(claim) != owner)):
        raise ValueError(conflict)
    # Finite runs used the asset root directly, and report filenames were
    # request digests. Their model identities cannot equal a continuous job.
    finite = assets / "evalstate" / (role + ".json")
    if finite.exists() or finite.is_symlink():
        raise ValueError(conflict)
    if (
        not claimed
        and read(assets / "requests/active.json").get("job", {}).get("role") == role
    ):
        raise ValueError(conflict)
    for path in (assets / "reports").glob("*.json"):
        if read(path).get("result", {}).get("role") == role:
            raise ValueError(conflict)

    expected = f"{role}-{data['generation']:09}" if data else None
    for lineage in shared.iterdir():
        if not lineage.is_dir():
            continue
        prior = lineage / "evalstate" / (role + ".json")
        for path in (
            *([prior] if prior.exists() or prior.is_symlink() else []),
            *(lineage / "requests/continuous").glob(f"{role}-*.json"),
            *(lineage / "reports/continuous").glob(f"{role}-*.json"),
            *(lineage / "reports/continuous").glob(f"{role}-*.progress"),
        ):
            if (
                not data
                or lineage != root
                or path.is_symlink()
                or (path != prior and path.stem != expected)
            ):
                raise ValueError(conflict)
            record = read(path)
            if path.suffix == ".progress" and not record.get("role"):
                # A failed load can expose only a retry counter. It proves
                # no identity without a separate matching request or claim.
                if (
                    not claim.exists()
                    and not (
                        root / "requests/continuous" / (expected + ".json")
                    ).is_file()
                ):
                    raise ValueError(conflict)
            elif any(record.get(k) != v for k, v in data.items()):
                raise ValueError(conflict)


def submit_final(root, gen, control=None):
    if not gen or gen < 1:
        raise ValueError("GEN required")
    with retention(root), ExitStack() as locks:
        row = generation(root, gen)
        saved(root, row)
        role = "sealed" if control is None else "l2_holdout"
        data = {"role": role, "generation": gen, "key": row["key"]}
        path = root / "requests/continuous" / f"{role}-{gen:09}.json"
        if control is not None:
            locks.enter_context(retention(control))
            fixed = generation(control, gen)
            key = fixed["key"]
            if key == row["key"]:
                raise ValueError("fixed and evolved checkpoints must be distinct")
            data["fixed"] = key
        for p in path.parent.glob(role + "-*.json"):
            if read(p) != data:
                raise ValueError("another final comparison was already requested")
        if root.parent.name == "continuous":
            locks.enter_context(retention(root.parent))
            validate_final_claim(root, role, data)
            holdouts.reserve(
                root.parent.parent, {"lineage": root.name, "request": data}
            )
        if control is not None:
            # A private copy in main remains valid for a retry after control moves on.
            target = root / "ckpt" / key
            if not target.exists():
                source = saved(control, fixed)
                with tempfile.TemporaryDirectory(dir=target.parent) as staging:
                    shutil.copytree(source, Path(staging) / key)
                    os.rename(Path(staging) / key, target)
            saved(root, fixed)
        if root.parent.name == "continuous":
            claim = root.parent / f".{role}-claim.json"
            if not claim.exists():
                write(claim, {"lineage": root.name, "request": data})
        write(path, data)


def fork(root, source, gen):
    with retention(source):
        if gen:
            origin = generation(source, gen)
            saved(source, origin, training=True)
        os.environ["MC_SOURCE"] = str(source)
        setup(root)
        compose(
            "run",
            "--rm",
            "--no-deps",
            "-T",
            "fork",
            "python",
            "-m",
            "rsi.medchem.live",
            "fork",
            "--gen",
            str(gen),
        )
        write(root / "state/fork.json", {"generation": gen})
        # Ledger.branch preserves the full ancestry, and live.fork publishes
        # an export job for each past boundary. Keep its history even if the
        # corresponding weights were retired, but never queue a missing model.
        if gen and generation(root, gen)["key"] != origin["key"]:
            raise ValueError("branch tip differs from verified source")
        for job in sorted((root / "state/jobs").glob("*.json")):
            row = read(job)
            key = row["key"]
            if not re.fullmatch(r"[0-9a-f]{64}", key):
                raise ValueError("invalid branch checkpoint key")
            folder = source / "ckpt" / key
            if row["generation"] < gen and (
                folder.is_symlink()
                or not (folder / "train_binding.json").is_file()
                or not (folder / "adapter/adapter_model.safetensors").is_file()
            ):
                job.unlink()
                continue
            shutil.copytree(folder, root / "ckpt" / key)


def development_score(root):
    """Evaluate a completed development run with only a public-data worker."""
    branch = read(root / "state/branch.json")
    current = read(root / "state/current.json")
    supervisor = read(root / "supervisor.json")
    if not (
        branch
        and branch == read(root / "serve/development.json")
        and supervisor.get("stopped")
        and "export_error" not in supervisor
        and current.get("epoch") == supervisor.get("epoch")
        and current.get("experiment") == branch["experiment"]
        and current["step"] == branch["start_step"] + branch["updates"]
    ):
        raise ValueError("a completed development run is required")
    try:
        compose(
            "run",
            "--rm",
            "--no-deps",
            "-T",
            "dispatcher",
            "python",
            "-m",
            "rsi.medchem.live",
            "branch-export",
            "--key",
            current["latest"],
        )
        up("vllm2", check=True)
        compose(
            "run",
            "--rm",
            "--no-deps",
            "-T",
            "generate2",
            "python",
            "-m",
            "rsi.medchem.branch_eval",
        )
    finally:
        compose("down", "--timeout", "30")


def _export_retries(root, started):
    """Keep failed export jobs durable for the next dispatcher invocation."""
    jobs = list((root / "state/jobs").glob("*.json"))
    failed = {}
    if jobs:
        status = read(root / "serve/error.json")
        if status.get("time", 0) >= started:
            attempts = status.get("attempts", {})
            for path in jobs:
                if attempts.get(read(path).get("key"), 0) >= 3:
                    failed[f"export-{path.name}"] = "repeated export failures"
    return len(jobs) > len(failed), failed


def _regular_retries(reports, pending, replay, started, offsets):
    """Count only this assessment invocation's failures on available copies."""
    failed = dict(replay.get("regular_failed", {}))
    deferred = set(replay.get("regular_deferred", ()))
    for name in pending:
        progress = (reports / name).with_suffix(".progress")
        try:
            # A failure before the first cell has no updated_at. Later
            # failures can retain the timestamp of an older successful cell.
            if progress.stat().st_mtime < started:
                continue
            status = read(progress)
        except FileNotFoundError:
            continue
        if status.get("status") != "retry":
            continue
        attempts = status.get("attempts", 0)
        if name in deferred:
            offsets[name] = attempts
        elif attempts - offsets.get(name, 0) >= 3:
            failed[name] = "repeated evaluator failures"
    return failed


def drain(root):
    """Evaluate immutable requests without starting a single training process."""
    if not (root / "state/current.json").exists():
        raise ValueError("no trained lineage")
    if (root / "state/branch.json").exists():
        raise ValueError("development branches cannot request private assessments")
    from scripts.continuous_cache import _forecast

    marker = root / "state/assessing.json"
    extra = (root.parent.parent / "private/forecast-v1").is_dir()
    current = read(root / "state/current.json")
    started = time.time()
    skipped, regular, offsets = {}, {}, {}
    reports = root / "reports/continuous"
    requests = root / "requests/continuous"
    try:
        up("dispatcher", "vllm5", "vllm6", "assessment", check=True)
        while True:
            write(marker, {"time": time.time(), "step": current["step"]})
            exporting, exports = _export_retries(root, started)
            pending = {
                path.name
                for path in requests.glob("*.json")
                if not (reports / path.name).is_file()
            }
            regular = {name: why for name, why in regular.items() if name in pending}
            if extra:
                # A new assess invocation retries every unfinished generation.
                # Limit repeated errors here only, never in the training loop.
                for path in (root / "reports/forecast-v1/retries").glob("gate-*.json"):
                    failure = read(path)
                    if (
                        failure.get("updated_at", 0) >= started
                        and failure.get("attempts", 0) >= 3
                    ):
                        skipped[failure["generation"]] = "repeated evaluator failures"
            options = {}
            if not extra:
                options["supplemental"] = False
            if skipped:
                options["skip"] = skipped
            if regular:
                options["regular_skip"] = regular
            with retention(root):
                replay = _forecast(root, current, **options)
            failed = _regular_retries(reports, pending, replay, started, offsets)
            newly_failed = failed.keys() - regular.keys()
            regular.update(failed)
            base = "gate-000000000.json"
            regular_done = (
                not exporting
                and not pending.difference(regular)
                and ((reports / base).is_file() or base in regular)
            )
            waiting = set(replay["forecast_pending"])
            for generation in waiting:
                name = f"gate-{generation:09d}.json"
                if name in regular:
                    skipped[generation] = "regular gate incomplete"
                elif (requests / name).is_file() and (reports / name).is_file():
                    # The evaluator may have succeeded during a later job.
                    if skipped.get(generation) == "regular gate incomplete":
                        del skipped[generation]
                elif regular_done or (reports / name).is_file():
                    # A missing immutable job cannot monopolize the replay
                    # slot while a different generation still needs it.
                    skipped[generation] = "missing immutable gate job"
            if newly_failed and replay.get("forecast_replay") is not None:
                # Give the cache a pass to release or hand off the slot.
                continue
            if regular_done:
                failures = {
                    **replay.get("forecast_failed", {}),
                    **{g: skipped[g] for g in waiting & skipped.keys()},
                }
                # M0 is the reference for every comparison. Otherwise finish
                # all healthy generations before reporting any residual gaps.
                if 0 in failures or not waiting.difference(failures):
                    errors = []
                    if regular or exports:
                        incomplete = {**exports, **regular}
                        detail = ", ".join(
                            f"{name.removesuffix('.json')} ({incomplete[name]})"
                            for name in sorted(incomplete)
                        )
                        errors.append(f"incomplete regular assessment: {detail}")
                    if failures:
                        detail = ", ".join(
                            f"G{g} ({failures[g]})" for g in sorted(failures)
                        )
                        errors.append(f"incomplete supplemental assessment: {detail}")
                    if errors:
                        raise ValueError("; ".join(errors))
                    return
            time.sleep(5)
    finally:
        marker.unlink(missing_ok=True)
        compose("down", "--timeout", "30")


def configure_project(assets, name):
    """Bind Compose and the shared evaluator to the same named lineage."""
    root = assets / "continuous" / name
    os.environ.update(
        MC_INPUT=str(assets),
        MC_ROOT=str(root),
        MC_LINEAGE=name,
        MC_UID=str(os.getuid()),
        MC_GID=str(os.getgid()),
        COMPOSE_PROJECT_NAME="medchem-live-" + name,
    )
    return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=[
            "start",
            "attach",
            "resume",
            "stop",
            "supervise",
            "progress",
            "report",
            "final",
            "fork",
            "build",
            "control",
            "assess",
            "dev-score",
            "l2",
        ],
    )
    ap.add_argument("--count", type=int)
    ap.add_argument("--gen", type=int)
    ap.add_argument("--epoch")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--name", default="main")
    a = ap.parse_args()
    assets = a.root.resolve()
    if not re.fullmatch("[a-z][a-z0-9_-]{0,60}", a.name) or assets == Path("/"):
        ap.error("invalid root or name")
    name = "control" if a.action == "control" else a.name
    root = configure_project(assets, name)
    if a.action in ("progress", "report"):
        argv = [sys.executable, "scripts/continuous_progress.py", "--root", str(root)]
        if a.action == "report":
            argv.append("--json")
        os.execv(sys.executable, argv)
    if a.action == "supervise":
        serve(root, a.epoch)
        return
    if a.action == "stop":
        write(root / "state/stop", {"requested": time.time()})
        print("Stop requested. The trainer will finish its current update.")
        return
    if a.action in ("final", "l2"):
        control = assets / "continuous/control" if a.action == "l2" else None
        try:
            root = final_root(assets, name, compare=control is not None)
            submit_final(root, a.gen, control)
        except ValueError as exc:
            ap.error(str(exc))
        return
    assets.mkdir(parents=True, exist_ok=True)
    lock = lease(assets)
    if a.action == "attach":
        command = read(root / "state/command.json")
        epoch = command.get("epoch")
        if (
            not epoch
            or read(root / "state/current.json").get("epoch") != epoch
            or (root / "state/stop").exists()
            or a.count is not None
            or "train" not in running()
        ):
            ap.error("attach requires an active training epoch with no stop request")
        setup(root)
        launch_supervisor(assets, root, name, epoch, lock)
        return
    if a.count is not None and a.count < 1:
        ap.error("GENS must be positive")
    if a.action == "resume":
        try:
            interrupted = interrupted_start(root)
        except ValueError as exc:
            ap.error(str(exc))
        if interrupted:
            a.action, a.count = "start", interrupted["count"]
        elif not (root / "state/ledger.db").exists():
            ap.error("no prior training state")
    if a.action == "control" and not a.count:
        ap.error("finite control needs GENS=N")
    if a.action == "fork":
        if name == "main":
            name = "fork-" + uuid.uuid4().hex[:12]
            root = configure_project(assets, name)
        if a.gen is None or a.gen < 0 or root.exists():
            ap.error("choose an unused RUN_NAME and a committed GEN")
        try:
            fork(root, assets / "continuous/main", a.gen)
        except ValueError as exc:
            ap.error(str(exc))
        print(f"Branch created. Start with make medchem-8gpu RUN_NAME={name}")
        return
    branch = read(root / "state/branch.json")
    if branch != read(root / "serve/development.json"):
        ap.error("inconsistent development run markers")
    if a.action == "dev-score" and not branch:
        ap.error("development scoring is only available on an isolated run")
    if branch and (a.action == "assess" or a.count is not None):
        ap.error("development runs have fixed update budgets and public data only")
    if a.action in ("start", "control") and not branch:
        try:
            validate_start(root)
        except ValueError as exc:
            ap.error(str(exc))
    if a.action in {"start", "resume", "control"} and not branch:
        try:
            bind_native_lineage(root, resume=a.action == "resume")
        except ValueError as exc:
            ap.error(str(exc))
    setup(root)
    build(assets)
    if a.action == "dev-score":
        development_score(root)
        return
    if a.action == "assess":
        drain(root)
        return
    if a.action == "build":
        return
    if "train" in running():
        ap.error("trainer already running")
    stop_previous_writers()
    (root / "state/stop").unlink(missing_ok=True)
    epoch = uuid.uuid4().hex
    write(
        root / "state/command.json",
        {
            "epoch": epoch,
            "legacy_writer_epoch": epoch,
            "count": a.count,
            "resume": a.action == "resume",
            "fixed": name == "control",
            "learning_v3": not branch,
            "native_learning": not branch,
            "requested": time.time(),
        },
    )
    launch_supervisor(assets, root, name, epoch, lock)


def launch_supervisor(assets, root, name, epoch, lock):
    with (root / "supervisor.log").open("ab") as log:
        service = subprocess.Popen(
            [
                sys.executable,
                __file__,
                "supervise",
                "--epoch",
                epoch,
                "--root",
                str(assets),
                "--name",
                name,
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(lock.fileno(),),
        )
    print(f"Supervisor PID {service.pid}. Run data {root}", flush=True)


if __name__ == "__main__":
    main()
