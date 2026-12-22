"""One isolated, bounded native MedChem smoke run on an eight-GPU host."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from rsi.continuous.atomic import write
from rsi.continuous.serving import export_valid
from rsi.medchem.trace_candidates import potential
from scripts import continuous_host as host
from scripts.medchem_verify_metrics import training_summary

SERVERS = [f"vllm{i}" for i in range(7)]
WORKERS = [f"generate{i}" for i in range(5)]
ALWAYS = [*SERVERS, "dispatcher"]
BUDGET = 30 * 60


def prepare(assets):
    """Reuse only prepared inputs. Do not build over live application tags."""
    manifest = host.read(assets / "public/manifest.json")
    checksum = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        not manifest
        or host.read(assets / "ready.json").get("data") != checksum
        or not (assets / "hf/revisions.json").is_file()
    ):
        raise ValueError("missing verified assets; run make medchem-prepare first")
    for name in ("train", "train_dev"):
        with (assets / f"public/{name}.jsonl").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != manifest["files"][name]:
                raise ValueError(f"invalid {name} data")
    root = Path(tempfile.mkdtemp(prefix="verify-native-", dir=assets))
    host.bind_native_lineage(root, resume=False)
    host.setup(root)
    # Keep production batch size and objectives. One committed update per
    # process, so the second update must restore the first checkpoint.
    profile = Path("configs/continuous.yaml").read_text().splitlines()
    for field in ("initial_examples", "max_examples"):
        [i] = [i for i, line in enumerate(profile) if line.startswith(field + ":")]
        profile[i] = field + ": 16"
    (root / "check.yaml").write_text("\n".join(profile) + "\n")
    return root


def supply(root):
    state = host.read(root / "state/current.json")
    ready = eligible = 0
    for path in (root / "incoming").glob("[0-4]/ready/*.json"):
        item = host.read(path)
        ready += bool(item)
        eligible += any(potential(item, state["recipe"], state["latest"]))
    return {"ready": ready, "eligible": eligible}


def gpu_memory(field):
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            f"--query-gpu=index,memory.{field}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=15,
    )
    return {int(i): int(m) for i, m in (line.split(",") for line in rows.splitlines())}


def check_services(raw, required, jobs):
    # Docker Compose emits either JSONL or a JSON array depending on version.
    rows = (
        json.loads(raw)
        if raw.lstrip().startswith("[")
        else [json.loads(row) for row in raw.splitlines() if row.strip()]
    )
    services = {r["Service"]: r for r in rows}
    finished = set()
    for name in [*required, *jobs]:
        status = services.get(name, {})
        if status.get("State") == "running":
            continue
        if (
            name in jobs
            and status.get("State") == "exited"
            and status.get("ExitCode") == 0
        ):
            finished.add(name)
            continue
        raise RuntimeError(
            f"{name}: {status.get('State', 'missing')} exit={status.get('ExitCode')}"
        )
    return finished


def evaluation(root, key):
    summary = host.read(root / "evalstate" / (key + ".json"))
    if summary["key"] != key or summary["n"] != 8 or summary["calls"] < 8:
        raise ValueError("incomplete or stale evaluation")
    return summary


class Verification:
    def __init__(self, assets, root):
        self.root = root
        self.start = self.last_progress = time.monotonic()
        self.project = "mc-" + root.name
        self.result = {
            "root": str(root),
            "project": self.project,
            "base": "M0",
            "updates": [],
            "evaluation": [],
            "peak_mib": [0] * 8,
        }
        self.env = dict(
            os.environ,
            MC_INPUT=str(assets),
            MC_ROOT=str(root),
            MC_UID=str(os.getuid()),
            MC_GID=str(os.getgid()),
            MC_LINEAGE=root.name,
            MC_VERIFY_KEY="M0",
            MC_VERIFY_IMAGE=host.fingerprint()[:16],
        )
        self.result["image_tag"] = self.env["MC_VERIFY_IMAGE"]

    def compose(self, *args, capture=False, timeout=None):
        if timeout is None:
            timeout = self.remaining()
        return subprocess.run(
            [
                "docker",
                "compose",
                "-p",
                self.project,
                "-f",
                "docker/continuous.yaml",
                "-f",
                "docker/verify.yaml",
                *args,
            ],
            check=True,
            text=True,
            env=self.env,
            stdout=subprocess.PIPE if capture else None,
            timeout=timeout,
        ).stdout

    def remaining(self):
        seconds = self.start + BUDGET - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("GPU verification deadline")
        return seconds

    def stage(self, stage, **details):
        event = {
            "stage": stage,
            "seconds": round(time.monotonic() - self.start, 1),
            **details,
        }
        self.result.update(stage=stage, seconds=event["seconds"], last_event=event)
        write(self.root / "status.json", self.result)
        print(json.dumps(event, sort_keys=True), flush=True)

    def up(self, *services):
        self.compose(
            "up",
            "-d",
            "--no-deps",
            "--no-build",
            "--pull",
            "never",
            "--force-recreate",
            *services,
        )

    def poll(self, workers, *jobs):
        self.remaining()
        state = self.compose("ps", "--all", "--format", "json", capture=True)
        done = check_services(state, ALWAYS + (WORKERS if workers else []), jobs)
        for i, used in gpu_memory("used").items():
            if i < 8:
                self.result["peak_mib"][i] = max(self.result["peak_mib"][i], used)
        if time.monotonic() - self.last_progress >= 30:
            self.last_progress = time.monotonic()
            print(
                json.dumps(
                    {
                        "stage": self.result["stage"],
                        "seconds": round(self.last_progress - self.start),
                        "waiting_for": sorted(set(jobs) - done),
                        "trainer": host.read(self.root / "state/status.json").get(
                            "stage"
                        ),
                        "ready": sum(
                            1
                            for _ in (self.root / "incoming").glob("[0-4]/ready/*.json")
                        ),
                    }
                ),
                flush=True,
            )
        return done

    def command(self):
        epoch = uuid.uuid4().hex
        write(
            self.root / "state/command.json",
            {
                "epoch": epoch,
                "legacy_writer_epoch": epoch,
                "count": 1,
                "resume": False,
                "fixed": False,
                "learning_v3": True,
                "native_learning": True,
                "requested": time.time(),
            },
        )

    def wait_update(self, step):
        key = None
        workers = False
        while True:
            jobs = ["train", "assessment"] if step == 1 else ["train"]
            finished = self.poll(workers, *jobs)
            current = host.read(self.root / "state/current.json")
            if step == 1 and current and not workers:
                if not current["recipe"].get("native_learning"):
                    raise ValueError("expected native run")
                self.up(*WORKERS)
                workers = True
            if "train" in finished and key is None:
                item = training_summary(self.root, step)
                self.result["updates"].append(item)
                self.stage("committed", step=step, update=item)
                key = item["key"]
            if step == 1 and "assessment" in finished and not self.result["evaluation"]:
                summary = evaluation(self.root, "M0")
                self.result["evaluation"].append(summary)
                self.stage("M0_evaluated", baseline=summary)
            latest = host.read(self.root / "serve/latest.json")
            if (
                key
                and latest.get("key") == key
                and latest["step"] == step
                and (step == 2 or (workers and self.result["evaluation"]))
            ):
                if not export_valid(self.root / "ckpt" / key, key):
                    raise ValueError("invalid exported adapter")
                self.stage("served", step=step, checkpoint=key)
                return key
            time.sleep(4)

    def run(self):
        self.stage("build", directory=str(self.root))
        self.compose("config", "-q")
        self.compose("build", "dispatcher", "train")
        self.compose("pull", "--policy", "missing", "vllm0")
        self.stage("checking_assets")
        self.compose(
            "run", "--rm", "--no-deps", "--pull", "never", "-T", "check-assets"
        )
        gpu = gpu_memory("free")
        if any(gpu.get(i, 0) < 90000 for i in range(8)):
            raise RuntimeError("expected eight available 96 GB GPUs")
        self.command()
        self.stage("M0_and_update_1")
        self.up(*ALWAYS, "train", "assessment")
        self.wait_update(1)

        # Bound only this diagnostic. Never put a queue or score gate in
        # production. If supply is thin, report actual exposure after step two.
        until = time.monotonic() + 360
        while True:
            self.poll(True)
            counts = supply(self.root)
            self.stage("collecting", supply=counts)
            if counts["eligible"] >= 2 or time.monotonic() >= until:
                break
            time.sleep(10)
        self.compose("stop", "-t", "10", *WORKERS)
        self.command()
        self.stage("restore_and_update_2")
        self.up("train")
        key = self.wait_update(2)
        self.env["MC_VERIFY_KEY"] = key
        self.stage("evaluating_update_2")
        self.up("assessment")
        while "assessment" not in self.poll(False, "assessment"):
            time.sleep(4)
        after = evaluation(self.root, key)
        before = self.result["evaluation"][0]
        if before["inputs"] != after["inputs"]:
            raise ValueError("non-paired development questions")
        self.result["evaluation"].append(after)
        self.stage("evaluated", candidate=after)
        if not self.result["updates"][-1]["reasoning_tokens"]:
            raise RuntimeError("no reasoning tokens in second backward pass")
        if not all(self.result["peak_mib"]):
            raise RuntimeError("incomplete GPU telemetry")

    def execute(self):
        try:
            self.run()
        except BaseException as exc:
            self.stage(
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=str(exc) or type(exc).__name__,
            )
            raise
        finally:
            # A failed up may have created only part of the project. Save
            # diagnostic logs, and always tear down this unique project.
            try:
                with (self.root / "services.log").open("w") as log:
                    log.write(
                        self.compose(
                            "logs",
                            "--no-color",
                            "--tail",
                            "120",
                            capture=True,
                            timeout=25,
                        )
                    )
            except (subprocess.SubprocessError, OSError) as exc:
                print(f"could not collect logs: {exc}", flush=True)
            finally:
                self.compose("down", "--timeout", "20", timeout=120)
                if self.compose(
                    "ps", "--all", "--quiet", capture=True, timeout=30
                ).strip():
                    raise RuntimeError("verification containers still present")
                self.result["teardown"] = True
                write(self.root / "status.json", self.result)
        self.stage("verified")
        write(self.root / "verified.json", self.result)
        print(json.dumps(self.result, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    assets = parser.parse_args().root.resolve(strict=True)

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    with host.lease(assets):
        Verification(assets, prepare(assets)).execute()


if __name__ == "__main__":
    main()
