"""Replace changed application images while vLLM and active comparisons stay live.

Run from the tested new source tree after building. No container is selected by PID.
The supervisor relinquishes its lease on an epoch change. The trainer's pending
transaction is recovered exactly once if the new image arrives inside a step.
"""

from __future__ import annotations

import argparse
import sys
import time
import uuid
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import continuous_host as host


def services_to_upgrade(running, trial):
    keep = {"train", "dispatcher", "assessment", "generate0", "generate1", "generate2"}
    if not trial:
        keep.update({"generate3", "generate4"})
    return sorted(keep & running)


def handover(assets, timeout=120):
    assets = assets.resolve()
    root = host.configure_project(assets, "main")
    host.bind_native_lineage(root, resume=True)
    command = root / "state/command.json"
    old = host.read(command)
    current = host.read(root / "state/current.json")
    before = host.read(root / "supervisor.json")
    if (
        not old.get("epoch")
        or before.get("epoch") != old["epoch"]
        or before.get("stopped")
        or current.get("epoch") != old["epoch"]
        or (root / "state/stop").exists()
        or "train" not in host.running()
        or current.get("fixed")
        or not current.get("step")
        or old.get("fixed")
    ):
        raise ValueError("expected live main training")
    host.build(assets)
    # The old evaluator can still claim a panel during the build. Prepare
    # the same mounts and claims as a normal resume before changing epochs.
    host.setup(root)
    if host.read(command) != old or (root / "state/stop").exists():
        raise ValueError("run changed while building")
    # Passing resume=True preserves both finite and unbounded targets.
    new = dict(old, epoch=uuid.uuid4().hex, resume=True, requested=time.time())
    # This first publication only asks the previous supervisor to exit.
    # It must never attest a handoff that has not happened yet.
    new.pop("legacy_writer_epoch", None)
    host.write(command, new)
    deadline = time.monotonic() + timeout
    while True:
        try:
            lock = host.lease(assets)
            break
        except SystemExit:
            if time.monotonic() >= deadline:
                if host.read(command) == new:
                    host.write(command, old)
                raise RuntimeError(
                    "existing supervisor did not relinquish lease"
                ) from None
            time.sleep(1)
    with lock:
        if host.read(command) != new:
            raise RuntimeError("superseded by a newer command")
        confirmed = dict(new, legacy_writer_epoch=new["epoch"])
        published = False
        try:
            if (root / "state/stop").exists():
                return
            current = host.read(root / "state/current.json")
            print("Committed before handover", current["step"], flush=True)
            active = (root / "meta/active.json").is_file() or (
                root / "meta/drain.json"
            ).is_file()
            services = services_to_upgrade(host.running(), active)
            # Stop the old ledger owner first. It must not commit a partial
            # view while the generators exit, or survive a failed Compose up
            # and keep the new supervisor waiting forever for its epoch.
            # After this point an interrupted rollout is a missing service,
            # which required() can start again without replacing a new owner.
            host.stop_previous_writers("train")
            if host.read(command) != new:
                raise RuntimeError("superseded while stopping trainer")
            if (root / "state/stop").exists():
                return
            host.stop_previous_writers()
            if host.read(command) != new:
                raise RuntimeError("superseded while stopping generators")
            if (root / "state/stop").exists():
                return
            host.write(command, confirmed)
            published = True
            # Replace only applications. All vLLM instances and an active
            # comparison keep their serving caches, process and original image.
            if services:
                host.compose(
                    "up",
                    "-d",
                    "--no-build",
                    "--pull",
                    "never",
                    "--no-deps",
                    "--force-recreate",
                    *services,
                )
        finally:
            # Restore the old epoch if the fence or its durability barrier
            # failed. Never overwrite or launch on behalf of another command.
            selected = host.read(command)
            if not published and selected in (new, confirmed):
                host.write(command, old)
                selected = old
            if selected in (old, confirmed):
                host.launch_supervisor(assets, root, "main", selected["epoch"], lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    handover(parser.parse_args().assets)


if __name__ == "__main__":
    main()
