"""A CPU-only second provider for the continuous training contract.

    python -m rsi.continuous.arithmetic ./arithmetic-run --generations 3
    python -m rsi.continuous.arithmetic ./arithmetic-run --resume

Omit the generation count to continue until SIGINT/SIGTERM. A tiny linear
network learns x + y - z from integer triples. Only the controller, ledger
and verifier are shared with the larger project. The scores describe this
toy model only.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import os
import random
import signal
import tempfile
import uuid
from pathlib import Path
from threading import Event

from rsi.store.schemas import derive_seed
from rsi.verify.toolsim import calc_eval

from .controller import RunController
from .ledger import Ledger, encode

CONFIG = {"batch_size": 16, "initial_examples": 64, "max_examples": 128}
RECIPE = {"lr": 0.1}


def _digest(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def identity(seed):
    return _digest(["arithmetic-v1", seed, CONFIG, RECIPE])


def example(seed, index, *, diagnostic=False):
    rng = random.Random(derive_seed(seed, index, diagnostic))
    x = rng.randint(17, 32) if diagnostic else rng.randint(-16, 16)
    y, z = rng.randint(-16, 16), rng.randint(-16, 16)
    return [x, y, z, calc_eval(f"({x}) + ({y}) - ({z})")]


class ArithmeticProvider:
    def __init__(self, root, seed, parent="M0"):
        import torch

        self.root, self.seed = Path(root), seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = torch.nn.Linear(
                3, 1, bias=False, dtype=torch.float64, device="cpu"
            )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), betas=(0.5, 0.999), **RECIPE
        )
        self.key = "M0"
        if parent != "M0":
            self._restore(parent)

    def _restore(self, key):
        import torch

        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid arithmetic checkpoint key")
        checkpoint = torch.load(
            self.root / f"{key}.pt", map_location="cpu", weights_only=True
        )
        if checkpoint["key"] != key or checkpoint["identity"] != identity(self.seed):
            raise ValueError("mismatched arithmetic checkpoint")
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.key = key
        return checkpoint["metrics"]

    def reserve(self, state, excluded):
        start = state["cursor"].get("index", 0)
        indices = []
        while len(indices) < CONFIG["batch_size"]:
            if str(start) not in excluded:
                indices.append(start)
            start += 1
        batch = {
            "parent": state["latest"],
            "step": state["step"] + 1,
            "generation": state["completed"] + 1,
            "recipe": state["recipe"],
            "identity": identity(self.seed),
            "cursor": {"index": start},
            "used": [str(i) for i in indices],
            "counts": {"verified": len(indices)},
            "examples": [example(self.seed, i) for i in indices],
        }
        return dict(batch, key=_digest(batch))

    def _check(self, reservation):
        key = reservation["key"]
        if _digest({k: v for k, v in reservation.items() if k != "key"}) != key:
            raise ValueError("arithmetic reservation changed")
        if reservation["parent"] != self.key or reservation["identity"] != identity(
            self.seed
        ):
            raise ValueError("wrong arithmetic parent")
        return key

    def recover(self, reservation):
        key = self._check(reservation)
        if (self.root / f"{key}.pt").exists():
            return self._restore(key)
        return None

    def evaluate(self):
        import torch

        # This split is disjoint by construction. Its first operand is outside
        # the training range and its results never influence updates.
        diag = torch.tensor(
            [example(self.seed, i, diagnostic=True) for i in range(64)],
            dtype=torch.float64,
            device="cpu",
        )
        with torch.no_grad():
            error = self.model(diag[:, :3]).flatten() - diag[:, 3]
            return {
                "diagnostic_mse": error.square().mean().item(),
                "diagnostic_exact": (error.abs() < 0.5).sum().item() / len(diag),
            }

    def update(self, reservation):
        import torch

        key = self._check(reservation)
        data = torch.tensor(reservation["examples"], dtype=torch.float64, device="cpu")
        self.optimizer.zero_grad(set_to_none=True)
        loss = (self.model(data[:, :3]).flatten() - data[:, 3]).square().mean()
        if not math.isfinite(loss.item()):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        self.optimizer.step()
        result = {"step": reservation["step"], "loss": loss.item(), **self.evaluate()}
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as tmp:
            torch.save(
                {
                    "key": key,
                    "identity": identity(self.seed),
                    "metrics": result,
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                },
                tmp,
            )
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, self.root / f"{key}.pt")
        fd = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        self.key = key
        return result


def run(
    root,
    generations=None,
    *,
    seed=4261,
    resume=False,
    stopped=lambda: False,
    report=None,
):
    if resume and generations is not None:
        raise ValueError("resume preserves the original generation target")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(root / "arithmetic.db", identity(seed), RECIPE)
        try:
            state = ledger.begin(uuid.uuid4().hex, generations, resume=resume)
            provider = ArithmeticProvider(root, seed, state["latest"])
            controller = RunController(ledger, provider, CONFIG)
            while row := controller.tick(stopped):
                if report and row["ended"]:
                    report({"generation": row["generation"], **row["metrics"]})
            return ledger.state()
        finally:
            ledger.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=4261)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--generations", type=int)
    group.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    run(
        **vars(args),
        stopped=stop.is_set,
        report=lambda row: print(encode(row), flush=True),
    )


if __name__ == "__main__":
    main()
