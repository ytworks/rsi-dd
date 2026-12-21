"""Two resident LoRAs, with one owner per public rollout replica.

Only admission and the vLLM control plane are serialized. A lease spans the
complete HTTP response, including any retries. A live selector is re-read when
a slot becomes available so intermediate training steps need not be loaded.
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Condition

import httpx

from rsi.continuous.serving import replay_lease, selection_folder

from .common import BASE, read, sha
from .inference import Fleet, validate_key


class _LeasedFleet(Fleet):
    """Keep the exact MedChem request, retry, metering and response semantics."""

    def __init__(self, pool, key, name):
        super().__init__(pool.cfg, pool.root, pool.root)
        self.urls = [pool.url]
        self.limit = 1
        self.key, self.name = key, name

    def activate(self, key, *, reload=False):
        if reload or key != self.key:
            raise ValueError("request does not match adapter lease")
        return self.name


class AdapterPool:
    """One synchronous, thread-safe router for a two-slot rollout server.

    A key supplier is a cheap, side-effect-free read of the current target.
    Fixed keys are never substituted. Callers can share this instance across
    independent student, teacher, planner and development requests.
    """

    def __init__(self, cfg, root: Path, url: str, pin):
        self.cfg, self.root = cfg, Path(root)
        self.url, self.pin = url.rstrip("/"), pin
        self.limit = cfg["concurrency"]
        if self.limit < 1:
            raise ValueError("inference concurrency must be positive")
        self._control = httpx.Client(timeout=120, trust_env=False)
        self._cv = Condition()
        self._active = Counter()  # checkpoint -> requests (for observability)
        self._users = Counter()  # adapter -> requests (keys can share weights)
        self._loaded = {}  # oldest use first, reconciled with the server
        self._verified = {}  # file identity -> fingerprint, bounded by the two slots
        self._totals = dict.fromkeys(
            ("requests", "completed", "failed", "loads", "unloads"), 0
        )
        self._waiting = 0
        self._switch_seconds = self._wait_seconds = 0.0
        self._last_key = None
        self._student = None
        self._student_refs = Counter()
        self._totals["coalesced"] = 0
        self._closed = False

    def snapshot(self):
        with self._cv:
            return {
                **self._totals,
                "active": dict(self._active),
                "waiting": self._waiting,
                "adapter_switch_seconds": self._switch_seconds,
                "request_wait_seconds": self._wait_seconds,
                "loaded": list(self._loaded),
                "last_key": self._last_key,
                "student": self._student,
            }

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify_all()
            self._control.close()

    def _models(self):
        response = self._control.get(self.url + "/models").raise_for_status()
        models = {m["id"] for m in response.json()["data"]}
        if BASE not in models:
            raise RuntimeError("unexpected served base")
        models.remove(BASE)
        # The process or vLLM can restart independently. Discover stale adapters
        # and account for foreign ones without ever trying to unload them.
        for name in set(self._loaded) - models:
            del self._loaded[name]
        for name in sorted(models):
            self._loaded.setdefault(name, None)

    def _identity(self, key, folder=None):
        if folder is None:
            folder = selection_folder(self.root, key)
        src = folder / "vllm"
        path = src / "adapter_model.safetensors"
        stat = path.stat()
        signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
        fingerprint = self._verified.get(signature)
        if fingerprint is None:
            fingerprint = sha(path)
            if len(self._verified) >= 2:
                del self._verified[next(iter(self._verified))]
            self._verified[signature] = fingerprint
        binding = read(folder / "binding.json")
        if fingerprint != binding["served"] or (
            folder.parent != self.root
            and (
                binding["key"] != key
                or sha(src / "adapter_config.json") != binding["served_config"]
            )
        ):
            raise ValueError("adapter changed after BUILD")
        return "mc-" + fingerprint[:32], str(src)

    def _activate(self, key, folder):
        """Under the admission lock. Return None only if a slot must drain."""
        if key == "M0":
            return BASE
        name, location = self._identity(key, folder)
        self._models()
        while name not in self._loaded and len(self._loaded) >= 2:
            victim = next(
                (n for n in self._loaded if n.startswith("mc-") and not self._users[n]),
                None,
            )
            if victim is None:
                return None
            self._control.post(
                self.url + "/unload_lora_adapter", json={"lora_name": victim}
            ).raise_for_status()
            self._models()
            if victim in self._loaded:
                raise RuntimeError("adapter did not unload")
            self._totals["unloads"] += 1
        if name not in self._loaded:
            switching = time.monotonic()
            self._control.post(
                self.url + "/load_lora_adapter",
                json={"lora_name": name, "lora_path": location},
            ).raise_for_status()
            self._models()
            if name not in self._loaded:
                raise RuntimeError("adapter did not load")
            self._totals["loads"] += 1
            self._switch_seconds += time.monotonic() - switching
        # Touch only the selected adapter. Idle LoRAs can be evicted in LRU order.
        self._loaded[name] = self._loaded.pop(name)
        return name

    def _reserve(self, selector, lease, rolling):
        with self._cv:
            self._totals["requests"] += 1
            self._waiting += 1
            try:
                while True:
                    self._cv.wait_for(
                        lambda: self._closed or self._active.total() < self.limit
                    )
                    if self._closed:
                        raise RuntimeError("adapter pool closed")
                    key = selector() if callable(selector) else selector
                    validate_key(key)
                    # Keep filling only the newer student when two versions
                    # are decoding. The older one must drain for the next swap.
                    # Teacher and dev calls never enter the fallback set.
                    if (
                        rolling
                        and key != "M0"
                        and self._student
                        and key not in self._active
                        and len(self._users.keys() - {BASE}) == 2
                    ):
                        key = self._student
                        self._totals["coalesced"] += 1
                    try:
                        with ExitStack() as tentative:
                            folder = None
                            if key != "M0":
                                tentative.enter_context(self.pin({key}))
                                folder = selection_folder(self.root, key)
                                if folder.parent != self.root:
                                    tentative.enter_context(replay_lease(folder))
                            name = self._activate(key, folder)
                            if name is not None:
                                lease.enter_context(tentative.pop_all())
                                self._users[name] += 1
                                self._active[key] += 1
                                if rolling and key != "M0":
                                    self._student_refs[key] += 1
                                    self._student = key
                                self._last_key = key
                                return key, name
                    except FileNotFoundError:
                        # The old tip could have been reclaimed between reading
                        # latest.json and claiming a pin. Never mask corruption.
                        if callable(selector) and key != selector():
                            continue
                        raise
                    # Normally awakened by release. Also recheck the server if
                    # an external diagnostic occupied the remaining slot.
                    self._cv.wait(timeout=5)
            finally:
                self._waiting -= 1

    @contextmanager
    def _lease(self, selector, rolling):
        with ExitStack() as lease:
            key, name = self._reserve(selector, lease, rolling)
            try:
                yield key, name
            finally:
                with self._cv:
                    for counts, item in ((self._users, name), (self._active, key)):
                        counts[item] -= 1
                        if not counts[item]:
                            del counts[item]
                    if rolling and key != "M0":
                        self._student_refs[key] -= 1
                        if not self._student_refs[key]:
                            del self._student_refs[key]
                            if self._student == key:
                                self._student = None
                    self._cv.notify_all()

    def ask_one(self, key_or_supplier, query, *, follow_latest=False):
        """Report the actual model. Only a live Student supplier may coalesce."""
        outcome = "failed"
        try:
            rolling = follow_latest and callable(key_or_supplier)
            requested = time.monotonic()
            with self._lease(key_or_supplier, rolling) as (key, name):
                accepted = time.monotonic()
                with self._cv:
                    self._wait_seconds += accepted - requested
                wall = time.time()
                fleet = _LeasedFleet(self, key, name)
                (reply,) = fleet.ask(key, [query], lambda: None, fresh=True)
            outcome = "completed"
            if isinstance(reply, dict):
                reply = dict(
                    reply,
                    _timing={
                        "accepted": wall,
                        "wait": accepted - requested,
                        "inference": time.monotonic() - accepted,
                    },
                )
            return key, reply
        finally:
            with self._cv:
                self._totals[outcome] += 1

    def ask(self, key, queries, *, on_reply=None):
        """Ordered replies for fixed-key comparisons, sharing the rollout limit."""
        if not queries:
            return []
        with ThreadPoolExecutor(max_workers=min(self.limit, len(queries))) as workers:
            cells = {
                workers.submit(self.ask_one, key, q): i for i, q in enumerate(queries)
            }
            results = [None] * len(queries)
            error = None
            for cell in as_completed(cells):
                i = cells[cell]
                if cell.exception() is not None:
                    error = cell.exception()
                    continue
                results[i] = cell.result()[1]
                if on_reply:
                    on_reply(i, results[i])
            if error is not None:
                raise error
            return results
