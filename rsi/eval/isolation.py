"""Evaluation isolation (docs/PLAN.md §4.9 "評価への漏洩対策"): the protected store, the gate
seed discipline, what the eval box needs to serve and run models, and the silent filter that
keeps public-benchmark content out of training data.

The evaluation runs in its own container (`evalbox` in docker/compose.yaml) under a uid that
no other container uses. Layout of the eval home, created by `scripts/eval_isolation.sh init`:

    <home>/              0755  owned by the eval uid; holds only the three directories below
    <home>/private/      0700  THE PROTECTED STORE. No other uid can list or read it.
        secret.key             32 random bytes; gate and sealed seeds are HMACs under it
        pins/                  eval-owned copy of the result-affecting configuration, evaluator code hashes
        gates/<lineage>/       ledger.jsonl (one gate per generation) and, per gate,
                               gen_NNNN-<sha16>/{items.jsonl, results/, attempts/, public/, record.json}
        sealed/<lineage>/      usage.jsonl (at most 4 uses) and the sealed runs
        ability/<lineage>/     item difficulties fitted on the base model
        filter/counts.jsonl    how many training tasks the near-duplicate filter dropped (counts only)
        bench/                 optional private copy of the public benchmarks; bench/user/<name>/ also
                               holds user benchmarks installed --private, put here by `import-private`
        domains/<id>/<ver>/    evaluation packages of domain data (gate, sealed): `import-domain`
    <home>/outbox/      0755  what leaves the box: aggregate reports and decisions, nothing per item
    <home>/drop/         1733  other uids can put a file in but cannot list or read: filter counts

The dev and training containers see the home under the same path (it lies inside the data
root they mount) and are stopped by the file modes, not by a missing mount. Root is not
stopped by file modes: nothing untrusted may run as root in a container that mounts the home.

Gate seed discipline: the seed of a generation's gate is HMAC(secret, candidate adapter
sha256, lineage, generation). It exists only after the candidate's bytes are fixed (the
hash is taken of the evaluator's own copy, `adapter_check.admit`), nobody without the
secret can compute it, and the report carries a commitment, sha256(salt, seed) with a
secret salt, that an audit inside the box can open later (`audit`). A generation gets one
gate: a second candidate for the same generation is refused.

    python -m rsi.eval.isolation init | status | audit --lineage L --gen N | probe | import-bench
    ... | python -m rsi.eval.isolation import-private --name NAME     (a tar of an installed benchmark on stdin)
    ... | python -m rsi.eval.isolation import-domain [--manifest M]   (`rsi domain import ID --to-box` on stdin)

The two admin imports read what only its owner can read (a benchmark installed with --private, a
domain's evaluation roles) from a pipe that the owner opens on the host, so the data goes from the
owner's uid to the eval uid without lying anywhere another uid could read it.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import fcntl
import hashlib
import hmac
import importlib.util
import json
import os
import re
import secrets
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.eval.adapter_check import AdapterSpec, Admitted, admit
from rsi.eval.harness import ItemResult, evaluate
from rsi.eval.holdout_gen import GENERATOR_VERSION
from rsi.serve.client import Completion
from rsi.store.schemas import Attempt, InferenceConfig, Role, Task

EVAL_HOME_ENV = "RSI_EVAL_HOME"
PRIVATE, OUTBOX, DROP = "private", "outbox", "drop"
BOX_ADAPTER_PREFIX = "rsieval-"  # served names of adapters the box loaded; only these are ever unloaded by it
EVALUATOR_MODULES = ("rsi.eval.holdout_gen", "rsi.eval.harness", "rsi.eval.promote", "rsi.eval.stats")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class IsolationError(RuntimeError):
    """The isolation rules do not allow this, or the store is not what it must be."""


class PinMismatch(IsolationError):
    pass


class BoxBudgetExceeded(IsolationError):
    pass


class GateIncomplete(IsolationError):
    """Too many requests of a chunk failed; finished chunks are kept, rerun to continue."""


def eval_home(path: str | os.PathLike[str] | None = None) -> Path | None:
    """Explicit path, else $RSI_EVAL_HOME, else <$RSI_DATA_ROOT>/evalbox if that exists, else None."""
    if path:
        return Path(path)
    env = os.environ.get(EVAL_HOME_ENV)
    if env:
        return Path(env)
    root = os.environ.get("RSI_DATA_ROOT")
    if root and (Path(root) / "evalbox").is_dir():
        return Path(root) / "evalbox"
    return None


def check_name(name: str, what: str = "name") -> str:
    if not isinstance(name, str) or not _NAME.match(name) or ".." in name:
        raise IsolationError(f"invalid {what} {name!r}")
    return name


# --------------------------------------------------------------- permissions

def may_access(mode: int, owner_uid: int, owner_gid: int, *, uid: int, gids: Iterable[int] = (),
               want: int = 4) -> bool:
    """POSIX discretionary access: does `uid` (with groups `gids`) get the `want` bits (r=4, w=2, x=1)?

    Exactly one class applies: owner, else group, else other. uid 0 gets everything.
    """
    if uid == 0:
        return True
    if uid == owner_uid:
        bits = (mode >> 6) & 7
    elif owner_gid in set(gids):
        bits = (mode >> 3) & 7
    else:
        bits = mode & 7
    return bits & want == want


def readable_by(path: str | os.PathLike[str], uid: int, gids: Iterable[int] = (), *,
                below: str | os.PathLike[str] | None = None) -> bool:
    """Can `uid` read `path` (list it, if a directory)? Needs search on every ancestor and read on the target.

    With `below`, only `below` and what lies under it are looked at (who can reach `below` is not asked).
    """
    p = Path(path).resolve()
    gids = tuple(gids)
    top = None if below is None else Path(below).resolve()
    for anc in reversed(p.parents):
        if top is not None and anc != top and top not in anc.parents:
            continue
        st = os.stat(anc)
        if not may_access(st.st_mode, st.st_uid, st.st_gid, uid=uid, gids=gids, want=1):
            return False
    st = os.stat(p)
    return may_access(st.st_mode, st.st_uid, st.st_gid, uid=uid, gids=gids, want=5 if stat.S_ISDIR(st.st_mode) else 4)


# --------------------------------------------------------------------- store

def _fsync_write(fd: int, data: bytes) -> None:
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


class ProtectedStore:
    """The eval home. Everything under `root` (= <home>/private) is private to the eval uid."""

    def __init__(self, home: str | os.PathLike[str], *, create: bool = False):
        self.home = Path(home)
        self.root = self.home / PRIVATE
        self.outbox = self.home / OUTBOX
        self.drop = self.home / DROP
        if create:  # modes are set explicitly: they must not depend on the umask
            for d, mode in ((self.home, 0o755), (self.root, 0o700), (self.outbox, 0o755), (self.drop, 0o1733)):
                d.mkdir(parents=True, exist_ok=True)
                if os.stat(d).st_uid == os.geteuid():
                    os.chmod(d, mode)
        self.assert_private()

    @classmethod
    def open(cls, home: str | os.PathLike[str] | None = None, *, create: bool = False) -> ProtectedStore:
        h = eval_home(home)
        if h is None:
            raise IsolationError(f"no eval home: set ${EVAL_HOME_ENV} (scripts/eval_isolation.sh init creates it)")
        return cls(h, create=create)

    def assert_private(self) -> None:
        """The store must be a real directory of ours that nobody else can enter."""
        try:
            st = os.lstat(self.root)
        except FileNotFoundError:
            raise IsolationError(f"{self.root} does not exist; run scripts/eval_isolation.sh init") from None
        if not stat.S_ISDIR(st.st_mode):
            raise IsolationError(f"{self.root} is not a directory")
        if st.st_uid != os.geteuid():
            raise IsolationError(f"{self.root} belongs to uid {st.st_uid}, this process runs as {os.geteuid()}: "
                                 "the protected store is used only by the eval uid")
        if stat.S_IMODE(st.st_mode) & 0o077:
            raise IsolationError(f"{self.root} has mode {stat.S_IMODE(st.st_mode):o}; it must be 700")

    # ------------------------------------------------------------- private files

    def dir(self, *parts: str) -> Path:
        """A directory inside the store, created with every level at mode 700."""
        d = self.root
        for part in Path(*parts).parts if parts else ():
            if part in ("..", "/") or Path(part).is_absolute():
                raise IsolationError(f"not a path inside the store: {parts!r}")
            d = d / part
            try:
                os.mkdir(d, 0o700)
            except FileExistsError:
                continue
            os.chmod(d, 0o700)  # whatever the umask
        return d

    def path(self, *parts: str) -> Path:
        self.dir(*parts[:-1])
        return self.root.joinpath(*parts)

    def write_bytes(self, path: Path, data: bytes) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        _fsync_write(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), data)
        os.replace(tmp, path)

    def write_json(self, path: Path, obj: Any) -> None:
        self.write_bytes(path, json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False).encode())

    def append_jsonl(self, path: Path, obj: dict) -> None:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode() + b"\n")
            f.flush()
            os.fsync(f.fileno())

    @contextlib.contextmanager
    def locked(self, path: Path):
        """Exclusive lock on a (private) lock file, for read-check-append sequences on a ledger."""
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    @staticmethod
    def read_jsonl(path: Path) -> list[dict]:
        """Every line must parse: a damaged ledger is an error, never a shorter ledger."""
        if not path.is_file():
            return []
        out = []
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                raise IsolationError(f"{path.name}: line {i + 1} is damaged; refusing to guess") from None
        return out

    def secret(self) -> bytes:
        """The box secret; created on first use and never rewritten."""
        p = self.root / "secret.key"
        if not p.exists():
            tmp = self.root / f".secret.{os.getpid()}.{secrets.token_hex(4)}"
            _fsync_write(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), os.urandom(32))
            try:
                os.link(tmp, p)  # atomic, and fails if another process got there first
            except FileExistsError:
                pass
            finally:
                os.unlink(tmp)
        key = p.read_bytes()
        if len(key) != 32 or stat.S_IMODE(os.stat(p).st_mode) & 0o077:
            raise IsolationError("secret.key is damaged or readable by others")
        return key

    # --------------------------------------------------------------------- pins

    def pin(self, name: str, value: Any, *, accept_change: bool = False) -> Any:
        """Trust on first use: keep `value` under pins/<name>.json and require the same value afterwards.

        Returns the pinned value. A different value raises `PinMismatch` unless `accept_change`
        (an operator decision; the old value is kept in pins/<name>.history.jsonl).
        """
        path = self.path("pins", *name.split("/")[:-1], name.split("/")[-1] + ".json")
        value = json.loads(json.dumps(value, sort_keys=True))
        if path.is_file():
            old = json.loads(path.read_text(encoding="utf-8"))
            if old == value:
                return old
            keys = sorted(k for k in set(old) | set(value) if old.get(k) != value.get(k)) \
                if isinstance(old, dict) and isinstance(value, dict) else ["<value>"]
            if not accept_change:
                raise PinMismatch(f"{name} differs from the evaluator's pinned copy in: {', '.join(keys)}. "
                                  "The pinned copy stays in force; an operator can accept the new one "
                                  "explicitly.")
            self.append_jsonl(path.with_name(path.stem + ".history.jsonl"),
                              {"at": time.time(), "replaced": old, "changed": keys})
        self.write_json(path, value)
        return value

    # ------------------------------------------------------------ outbox / drop

    def export(self, name: str, obj: Any) -> Path:
        """Write an aggregate to the outbox (world-readable). The only way anything leaves the store."""
        path = self.outbox.joinpath(*[check_name(p, "outbox name") for p in name.split("/")])
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o755)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.fchmod(fd, 0o644)
        _fsync_write(fd, json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False).encode())
        os.replace(tmp, path)
        return path

    def ingest_drop(self) -> int:
        """Move the count records other uids left in the drop directory into the store.

        What is in the drop directory is hostile input: only small regular files are opened
        (never a link), only two integers and a time are taken from them, and everything
        found is removed.
        """
        n = 0
        if not self.drop.is_dir():
            return 0
        for p in sorted(self.drop.iterdir()):
            row = None
            try:
                fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                with os.fdopen(fd, "rb") as f:
                    st = os.fstat(f.fileno())
                    if stat.S_ISREG(st.st_mode) and st.st_size <= 4096:
                        rec = json.loads(f.read(4096))
                        row = {"at": float(rec["at"]), "n_in": int(rec["n_in"]), "n_dropped": int(rec["n_dropped"]),
                               "uid": st.st_uid}
            except (OSError, ValueError, KeyError, TypeError):
                row = None  # not a count record: discarded unread
            if row is not None:
                self.append_jsonl(self.path("filter", "counts.jsonl"), row)
                n += 1
            try:
                os.rmdir(p) if p.is_dir() and not p.is_symlink() else os.unlink(p)
            except OSError:
                pass
        return n


def read_outbox(home: str | os.PathLike[str], name: str) -> dict:
    """Read an exported aggregate from outside the box, refusing one the eval uid did not write."""
    home = Path(home)
    path = home / OUTBOX / name
    try:
        st, owner = os.stat(path), os.stat(home / PRIVATE).st_uid
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{path} is missing") from e
    if st.st_uid != owner:
        raise IsolationError(f"{path} was written by uid {st.st_uid}, not by the eval uid {owner}")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------- gate seed

def _prf(secret: bytes, purpose: str, payload: dict) -> bytes:
    msg = json.dumps({"purpose": purpose, **payload}, sort_keys=True, separators=(",", ":")).encode()
    return hmac.new(secret, msg, hashlib.sha256).digest()


def commitment_of(seed: int, salt: bytes) -> str:
    return hashlib.sha256(b"rsi-gate-commitment-v1\0" + salt + seed.to_bytes(16, "big")).hexdigest()


@dataclass(frozen=True)
class GateSeed:
    seed: int = field(repr=False)  # 128 bits; never leaves the store
    salt: str = field(repr=False)  # hex; opens the commitment together with the seed
    commitment: str


def derive_gate_seed(secret: bytes, *, adapter_sha256: str, lineage: str, gen: int) -> GateSeed:
    """Seed of the gate for this candidate. A function of the candidate's content hash and the secret only."""
    if not _SHA.match(adapter_sha256):
        raise ValueError("adapter_sha256 must be the sha256 hex digest of the admitted adapter")
    payload = {"adapter": adapter_sha256, "lineage": check_name(lineage, "lineage"), "gen": int(gen),
               "generator": GENERATOR_VERSION}
    seed = int.from_bytes(_prf(secret, "gate-seed", payload)[:16], "big")
    salt = _prf(secret, "gate-commitment-salt", payload)
    return GateSeed(seed, salt.hex(), commitment_of(seed, salt))


def claim_gate(store: ProtectedStore, *, lineage: str, gen: int, adapter: Admitted,
               allow_new_candidate: bool = False) -> GateSeed:
    """Derive the gate seed for an ADMITTED candidate and enter it in the lineage's gate ledger.

    Taking an `Admitted` (not a hash) is the discipline: the seed can only be asked for
    once the evaluator holds its own checked copy of the weights. The same candidate gets
    the same seed again (a resumed EVAL); another candidate for the same generation is
    refused, because a generation passes the gate once (PLAN §4.9, condition 7).
    """
    if not isinstance(adapter, Admitted):
        raise TypeError("the gate seed is derived from an admitted adapter")
    gs = derive_gate_seed(store.secret(), adapter_sha256=adapter.sha256, lineage=lineage, gen=gen)
    ledger = store.path("gates", lineage, "ledger.jsonl")
    with store.locked(store.path("gates", lineage, ".ledger.lock")):
        rows = [r for r in store.read_jsonl(ledger) if r["gen"] == gen]
        if any(r["adapter_sha256"] == adapter.sha256 for r in rows):
            return gs
        if rows and not allow_new_candidate:
            raise IsolationError(f"generation {gen} of {lineage} already drew its gate for another candidate "
                                 f"({rows[0]['adapter_sha256'][:16]}); a generation passes the gate once")
        store.append_jsonl(ledger, {"gen": gen, "adapter_sha256": adapter.sha256, "commitment": gs.commitment,
                                    "at": time.time(), "override": bool(rows)})
    return gs


def audit_gate(store: ProtectedStore, lineage: str, gen: int, *, reveal: bool = False) -> list[dict]:
    """Ledger rows of a generation with their commitments re-derived. `reveal` adds seed and salt, which
    lets anyone check the commitment in a published report; the gate items are then public."""
    out = []
    for r in store.read_jsonl(store.path("gates", check_name(lineage, "lineage"), "ledger.jsonl")):
        if r["gen"] != gen:
            continue
        gs = derive_gate_seed(store.secret(), adapter_sha256=r["adapter_sha256"], lineage=lineage, gen=gen)
        row = {**r, "commitment_verified": gs.commitment == r["commitment"]}
        if reveal:
            row |= {"seed": gs.seed, "salt": gs.salt}
        out.append(row)
    return out


RESULT_KEYS = ("track", "base_model", "inference", "gate", "promotion")


def result_config(config: Any) -> dict:
    """The result-affecting part of a `RunConfig`: what the evaluator pins as its own copy. Budgets,
    server URLs and where the box lives may change between runs and are not part of it."""
    d = config.model_dump(mode="json", include={*RESULT_KEYS, "eval"})
    d["eval"] = {k: v for k, v in d.get("eval", {}).items() if k != "isolation"}
    optional = getattr(config, "optional_result_fields", None)  # benchmarks & co., only when set
    if optional is not None:
        d.update(optional())
    return d


def config_from_pin(pinned: dict) -> Any:
    """A `RunConfig` built from the evaluator's pinned copy (its servers and strategy are placeholders)."""
    from rsi.orchestrator.config import RunConfig

    return RunConfig.model_validate({**pinned, "replicas": {"urls": ["http://unused.invalid/v1"]},
                                     "strategy": "unused"})


def evaluator_code() -> dict[str, str]:
    """sha256 of the frozen evaluator sources (PLAN §4.9: the generator is frozen at G0)."""
    out = {"generator_version": GENERATOR_VERSION}
    for name in EVALUATOR_MODULES:
        origin = importlib.util.find_spec(name).origin
        out[name] = hashlib.sha256(Path(origin).read_bytes()).hexdigest()
    return out


# ------------------------------------------------------- serving from the box

def box_adapter_name(sha256: str) -> str:
    return f"{BOX_ADAPTER_PREFIX}{sha256[:16]}"


def _http_models(url: str) -> list[str]:
    import httpx

    r = httpx.get(f"{url.rstrip('/')}/models", timeout=30)
    r.raise_for_status()
    return [m["id"] for m in r.json()["data"]]


def _http_post(url: str, endpoint: str, body: dict) -> None:
    import httpx

    r = httpx.post(f"{url.rstrip('/')}/{endpoint}", json=body, timeout=300)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


@dataclass
class BoxServing:
    """Adapters as the box serves them: its own checked copies, under its own names.

    `serve_dir` is where the copies live (a directory the box owns that the vLLM servers
    also mount); `serve_prefix` is the same directory as the servers see it.
    """

    urls: tuple[str, ...]
    serve_dir: Path
    serve_prefix: str
    max_loras: int = 2
    list_models: Callable[[str], list[str]] = _http_models
    load_adapter: Callable[[str, str, str], None] = \
        lambda url, name, path: _http_post(url, "load_lora_adapter", {"lora_name": name, "lora_path": path})
    unload_adapter: Callable[[str, str], None] = \
        lambda url, name: _http_post(url, "unload_lora_adapter", {"lora_name": name})

    def admit(self, src: str | os.PathLike[str], spec: AdapterSpec, base_model: str) -> Admitted:
        return admit(src, self.serve_dir, spec, base_model)

    def ensure(self, adapters: Sequence[Admitted], base_model: str | None = None) -> None:
        """Make every server serve these admitted adapters (and the base model), and no other adapter of
        the box. Adapters with other names are never touched."""
        want = {box_adapter_name(a.sha256): f"{self.serve_prefix.rstrip('/')}/{a.dir.name}" for a in adapters}
        if len(want) > self.max_loras:
            raise ValueError(f"{len(want)} adapters wanted at once, the servers hold {self.max_loras}")
        need = set(want) | ({base_model} if base_model else set())
        for url in self.urls:
            try:
                served = set(self.list_models(url))
            except Exception as e:
                raise IsolationError(f"GET {url}/models failed ({type(e).__name__}: {e}); is the server up?") from e
            for stale in sorted(n for n in served if n.startswith(BOX_ADAPTER_PREFIX) and n not in want):
                try:
                    self.unload_adapter(url, stale)
                except Exception:
                    pass
            missing = sorted(set(want) - served)
            for name in missing:
                try:
                    self.load_adapter(url, name, want[name])
                except Exception as e:
                    raise IsolationError(f"{url} could not load {name} from {want[name]} "
                                         f"({type(e).__name__}: {e})") from e
            if missing:
                served = set(self.list_models(url))
            if need - served:
                raise IsolationError(f"{url} does not serve {sorted(need - served)}")

    def release(self) -> None:
        """Unload every adapter of the box (best effort)."""
        for url in self.urls:
            try:
                for name in self.list_models(url):
                    if name.startswith(BOX_ADAPTER_PREFIX):
                        self.unload_adapter(url, name)
            except Exception:
                pass


# --------------------------------------------------- running models in the box

def dump_results(results: Sequence[ItemResult]) -> bytes:
    return "".join(json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in results).encode()


def load_results(data: bytes) -> list[ItemResult]:
    return [ItemResult(**json.loads(line)) for line in data.decode().splitlines() if line.strip()]


@dataclass
class BoxBudget:
    """Caps for one box run (None: unlimited). In-flight requests are not counted by the check."""

    tokens: int | None = None
    gpu_s: float | None = None
    requests: int | None = None
    spent_tokens: int = 0
    spent_gpu_s: float = 0.0
    spent_requests: int = 0

    def check(self, max_tokens: int) -> None:
        for what, limit, spent, ask in (("tokens", self.tokens, self.spent_tokens, max_tokens),
                                        ("gpu_s", self.gpu_s, self.spent_gpu_s, 0.0),
                                        ("requests", self.requests, self.spent_requests, 1)):
            if limit is not None and (spent + ask > limit or (what == "gpu_s" and spent >= limit)):
                raise BoxBudgetExceeded(f"eval box budget exceeded: {what} limit {limit:g}, spent {spent:g}")

    def usage(self) -> dict:
        return {"tokens": self.spent_tokens, "gpu_s": round(self.spent_gpu_s, 3), "requests": self.spent_requests}

    @classmethod
    def resume(cls, store: ProtectedStore, path: Path, *, tokens: int | None = None, gpu_s: float | None = None,
               requests: int | None = None) -> BoxBudget:
        """A budget that continues from what earlier runs of the same evaluation spent (`path` in the store)."""
        prev = json.loads(path.read_text()) if path.is_file() else {}
        return cls(tokens, gpu_s, requests, int(prev.get("tokens", 0)), float(prev.get("gpu_s", 0.0)),
                   int(prev.get("requests", 0)))

    def save(self, store: ProtectedStore, path: Path) -> None:
        store.write_json(path, self.usage())


class RecordingSolver:
    """Wraps a completion client inside the box: enforces the budget and keeps every attempt
    (text, reasoning, finish reason) until `drain` hands them over for storage."""

    def __init__(self, inner: Any, budget: BoxBudget | None = None):
        self.inner, self.budget = inner, budget or BoxBudget()
        self.exceeded: BoxBudgetExceeded | None = None
        self._kept: list[dict] = []

    def raise_if_exceeded(self) -> None:
        if self.exceeded is not None:
            raise self.exceeded

    def drain(self) -> list[dict]:
        out, self._kept = self._kept, []
        return out

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()

    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt:
        full = await self.complete_full(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role,
                                        level=level, ckpt=ckpt, messages=messages, tools=tools)
        return full.attempt

    async def complete_full(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                            role: Role = Role.student, level: int = 0, ckpt: str = "",
                            messages: list[dict] | None = None, tools: list[dict] | None = None) -> Completion:
        """`complete` with the response's reasoning and finish reason, as `rsi.serve.client.Client` has it:
        multi-turn callers (the tool-use loop) send each earlier turn back with its reasoning."""
        if self.exceeded is not None:
            raise self.exceeded
        try:
            self.budget.check(config.max_tokens)
        except BoxBudgetExceeded as e:
            self.exceeded = e
            raise
        self.budget.spent_requests += 1
        kw = dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, level=level, ckpt=ckpt,
                  messages=messages, tools=tools)
        try:
            if hasattr(self.inner, "complete_full"):
                full = await self.inner.complete_full(**kw)
            else:
                full = Completion(attempt=await self.inner.complete(**kw))
        except BaseException as err:
            self.budget.spent_gpu_s += float(getattr(err, "gpu_s", 0.0) or 0.0)
            raise
        att = full.attempt
        self.budget.spent_tokens += att.out_tokens
        self.budget.spent_gpu_s += att.gpu_s
        self._kept.append({**att.model_dump(mode="json"), "reasoning": full.reasoning,
                           "finish_reason": full.finish_reason})
        return full


def _jsonl(rows: Iterable[dict]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()


async def run_chunks(store: ProtectedStore, out_dir: Path, solvers: dict[str, RecordingSolver],
                     ckpts: dict[str, str], tasks: Sequence[Task], config: InferenceConfig, seeds: Sequence[int],
                     *, chunk_tasks: int = 200, max_failed_fraction: float = 0.02, concurrency: int = 256,
                     after_chunk: Callable[[], None] | None = None) -> dict[str, list[ItemResult]]:
    """Every model of `solvers` on the same tasks and seeds, chunk by chunk, interleaved.

    Per finished (model, chunk) two files are written under `out_dir` (inside the store):
    results/<label>-<k>.jsonl (`ItemResult`s) and attempts/<label>-<k>.jsonl (the model's
    outputs). A rerun reuses finished chunks - only one that holds exactly this chunk's
    (task, seed) pairs for this checkpoint label; anything else raises `IsolationError`, so
    results of another evaluation are never passed off as this one's. A chunk with too many
    failed requests is not kept and raises `GateIncomplete`. `after_chunk` is called when a
    chunk ends, also by an error.
    """
    rel = out_dir.relative_to(store.root)  # results and outputs are written nowhere but in the store
    res_dir, att_dir = store.dir(*rel.parts, "results"), store.dir(*rel.parts, "attempts")
    chunks = [list(tasks[i:i + chunk_tasks]) for i in range(0, len(tasks), chunk_tasks)]
    out: dict[str, list[ItemResult]] = {label: [] for label in solvers}

    async def one(label: str, k: int, chunk: list[Task]) -> list[ItemResult]:
        path = res_dir / f"{label}-{k:05d}.jsonl"
        if path.is_file():
            res = load_results(path.read_bytes())
            want = {(t.task_id, s) for t in chunk for s in seeds}
            if len(res) != len(want) or {(r.task_id, r.seed) for r in res} != want \
                    or any(r.ckpt != ckpts[label] for r in res):
                raise IsolationError(f"{rel}/results/{path.name} does not hold the results of this chunk (its tasks, "
                                     f"seeds and checkpoint {ckpts[label]!r}); it belongs to another evaluation and "
                                     "is not reused")
            return res
        solver = solvers[label]
        res = await evaluate(solver, chunk, config, list(seeds), ckpts[label], concurrency=concurrency)
        attempts = solver.drain()
        solver.raise_if_exceeded()
        n_failed = sum(r.failed for r in res)
        if n_failed > max_failed_fraction * len(res):
            raise GateIncomplete(f"{n_failed} of {len(res)} requests for {label} failed, e.g. "
                                 f"{next(r.error for r in res if r.failed)!r}; rerun to continue from this chunk")
        store.write_bytes(att_dir / f"{label}-{k:05d}.jsonl", _jsonl(attempts))
        store.write_bytes(path, dump_results(res))
        return res

    for k, chunk in enumerate(chunks):
        try:
            got = await asyncio.gather(*[one(label, k, chunk) for label in solvers])
        finally:
            if after_chunk is not None:
                after_chunk()
        for label, res in zip(solvers, got):
            out[label] += res
    return out


def chunks_done(out_dir: Path, labels: Iterable[str], n_tasks: int, chunk_tasks: int = 200) -> bool:
    n = -(-n_tasks // chunk_tasks)
    return all((out_dir / "results" / f"{label}-{k:05d}.jsonl").is_file() for label in labels for k in range(n))


def rates(results: Sequence[ItemResult]) -> dict:
    """Aggregates of one model's results: what a report may carry."""
    from statistics import median

    n = max(len(results), 1)
    by: dict[str, list[ItemResult]] = {}
    for r in results:
        by.setdefault(r.domain, []).append(r)
    solved = [r.wall_s for r in results if r.correct]
    return {
        "n": len(results), "accuracy": round(sum(r.correct for r in results) / n, 6),
        "accuracy_by_domain": {d: round(sum(r.correct for r in v) / len(v), 6) for d, v in sorted(by.items())},
        "mean_tokens": round(sum(r.out_tokens for r in results) / n, 2),
        "truncated": sum(r.truncated for r in results), "failed": sum(r.failed for r in results),
        "format_violation": sum(r.format_violation for r in results),
        "truncation_rate": round(sum(r.truncated for r in results) / n, 6),
        "format_violation_rate": round(sum(r.format_violation for r in results) / n, 6),
        "request_failure_rate": round(sum(r.failed for r in results) / n, 6),
        "median_wall_s_solved": round(median(solved), 3) if solved else None,
    }


# ------------------------------------------------- training-data filter (SELECT)

def _text(task: Any) -> str:
    if isinstance(task, str):
        return task
    if isinstance(task, dict):
        return str(task.get("prompt", ""))
    return str(getattr(task, "prompt", ""))


def _note_filter_count(n_in: int, n_dropped: int, home: str | os.PathLike[str] | None) -> None:
    """Leave the count where only the eval uid can read it. Never raises, never prints."""
    try:
        h = eval_home(home)
        if h is None:
            return
        rec = {"at": time.time(), "n_in": n_in, "n_dropped": n_dropped}
        private = h / PRIVATE
        if private.is_dir() and os.stat(private).st_uid == os.geteuid():
            ProtectedStore(h).append_jsonl(ProtectedStore(h).path("filter", "counts.jsonl"),
                                           rec | {"uid": os.geteuid()})
            return
        fd = os.open(h / DROP / f"count-{secrets.token_hex(16)}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.fchmod(fd, 0o644)
        _fsync_write(fd, json.dumps(rec).encode())
    except Exception:
        pass


def filter_training_tasks(tasks: Sequence[Any], *, text_of: Callable[[Any], str] | None = None,
                          bench_root: str | os.PathLike[str] | None = None, index: Any = None,
                          home: str | os.PathLike[str] | None = None) -> list[Any]:
    """The tasks that may be trained on: those not near a public-benchmark item and free of the GPQA canary.

    SILENT by contract (PLAN §4.9): which tasks were dropped is not returned, logged or
    raised, because a visible rejection tells the proposer which of its problems are
    benchmark items. Only the count goes to the protected store (directly inside the box,
    through the write-only drop directory from other containers). Callers must treat a
    dropped task exactly like one that was not selected for an ordinary reason and must not
    record a reason per task.

    A task is a `Task`, a dict with "prompt", or a string; `text_of` overrides how its text
    is obtained (e.g. to include the answer that would be trained on). `index` defaults to
    `rsi.eval.benchmarks.target.training_index(bench_root)`: the keyed hashed indexes the admin
    import built (bundled and user benchmarks, their canaries), never the benchmark text itself
    when such an index exists (`rsi.eval.benchmarks.dedup`); `FilterUnavailable` when a registered
    benchmark cannot be covered.
    """
    # not at module level: the adapters are heavier than this module
    from rsi.eval.benchmarks import dedup, target

    idx = index if index is not None else target.training_index(bench_root)
    get = text_of or _text
    kept = []
    for t in tasks:
        text = get(t)
        if dedup.contains_gpqa_canary(text) or idx.is_near(text):
            continue
        kept.append(t)
    _note_filter_count(len(tasks), len(tasks) - len(kept), home)
    return kept


# ----------------------------------------------------------------------- CLI

def bench_root_for_box(store: ProtectedStore) -> str | None:
    """The private copy of the benchmarks when there is one, else None (the default bench root)."""
    return str(store.root / "bench") if (store.root / "bench").is_dir() else None


# the training side's keyed near-duplicate filter (rsi.eval.benchmarks.dedup): its key is the owner's only
# (mode 0600) and the box, which never trains, does not use it
TRAINING_SIDE_ONLY = frozenset({"near_filter.key", "near_public.idx", "user_index"})


def import_bench(store: ProtectedStore, src: str | os.PathLike[str], *, skip_unreadable: bool = False) -> int:
    """Copy the fetched benchmarks into the store (download caches and the training side's keyed filter,
    `TRAINING_SIDE_ONLY`, are skipped). Returns the file count. Directories this uid cannot list are never
    entered; with `skip_unreadable` files it cannot read are left out too (else they raise)."""
    n = 0
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        dirs[:] = [d for d in dirs if d != ".cache" and not (rel == "." and d in TRAINING_SIDE_ONLY)]
        target = store.dir("bench", *(() if rel == "." else Path(rel).parts))
        for name in files:
            if rel == "." and name in TRAINING_SIDE_ONLY:
                continue
            try:
                shutil.copyfile(os.path.join(root, name), target / name)
            except PermissionError:
                if not skip_unreadable:
                    raise
                continue
            os.chmod(target / name, 0o600)
            n += 1
    return n


# -------------------------------------------------- admin imports (stdin packages)

BENCH_PACKAGE = ("items.jsonl", "manifest.json", "spec.json")  # what plugins.install writes for a benchmark
DOMAIN_PACKAGE_META = "domain.json"  # rsi.domain.data.PACKAGE_META
MAX_PACKAGE_BYTES = 8 << 30
_MEMBER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_DOMAIN_ID = re.compile(r"^[a-z0-9_]{1,64}$")
_DATA_VERSION = re.compile(r"^[0-9a-f]{16}$")


def read_package(stream: Any, *, max_bytes: int = MAX_PACKAGE_BYTES, max_files: int = 64) -> dict[str, bytes]:
    """The files of a tar stream handed to an admin import. Only regular files with a plain name are
    accepted (a top-level ``.`` directory entry is skipped); links, other directories, devices, paths,
    a name given twice and more than the limits are refused."""
    import tarfile

    out: dict[str, bytes] = {}
    total = 0
    try:
        with tarfile.open(fileobj=stream, mode="r|*") as tf:
            for m in tf:
                name = m.name.removeprefix("./")
                if m.isdir() and name in ("", "."):
                    continue
                if not m.isreg():
                    raise IsolationError(f"package member {m.name!r} is not a regular file")
                if not _MEMBER.match(name) or ".." in name:
                    raise IsolationError(f"package member {m.name!r} is not a plain file name")
                if name in out:
                    raise IsolationError(f"package member {name!r} occurs twice")
                total += m.size
                if total > max_bytes or len(out) >= max_files:
                    raise IsolationError(f"the package exceeds {max_files} files or {max_bytes} bytes")
                f = tf.extractfile(m)
                out[name] = f.read() if f is not None else b""
    except tarfile.TarError as e:
        raise IsolationError(f"not a tar package ({e})") from None
    return out


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_member(files: dict[str, bytes], name: str) -> Any:
    try:
        return json.loads(files[name])
    except KeyError:
        raise IsolationError(f"the package has no {name}") from None
    except ValueError:
        raise IsolationError(f"{name} of the package is not JSON") from None


def import_private_bench(store: ProtectedStore, name: str, files: dict[str, bytes], *,
                         public_src: str | os.PathLike[str] | None = None) -> dict:
    """Put a user benchmark that only its owner can read (installed with ``--private``) into the box,
    as ``bench/user/<name>/`` of the box's benchmark copy, where the box's gate and sealed evaluations
    read it (`bench_root_for_box`). `files` are the installed ``items.jsonl``, ``spec.json`` and
    ``manifest.json``; both data files must have the sha256 the manifest records.

    When the box has no benchmark copy yet, the readable part of the bench root (`public_src`,
    default the bench root of this process) is copied first, so that the box keeps seeing the
    bundled and the other user benchmarks once it reads from its own copy. Returns counts only."""
    from rsi.eval.benchmarks.plugins import PluginError
    from rsi.eval.benchmarks.plugins import check_name as bench_name

    try:
        bench_name(name)
    except PluginError as e:
        raise IsolationError(str(e)) from None
    if set(files) != set(BENCH_PACKAGE):
        raise IsolationError(f"a benchmark package holds exactly {', '.join(BENCH_PACKAGE)}; got {sorted(files)}")
    manifest, spec = _json_member(files, "manifest.json"), _json_member(files, "spec.json")
    if not isinstance(manifest, dict) or not isinstance(spec, dict) or manifest.get("name") != name \
            or spec.get("name") != name:
        raise IsolationError(f"the package is not the installed benchmark {name!r}")
    try:
        recorded = {e["path"]: e["sha256"] for e in manifest["files"]}
    except (KeyError, TypeError):
        raise IsolationError("manifest.json of the package lists no files") from None
    for f in ("items.jsonl", "spec.json"):
        if recorded.get(f) != _sha256(files[f]):
            raise IsolationError(f"{f} of the package is not the file its manifest records")
    copied = 0
    if bench_root_for_box(store) is None:
        from rsi.eval.benchmarks.base import bench_root

        copied = import_bench(store, public_src or bench_root(), skip_unreadable=True)
    dest = store.dir("bench", "user", name)
    for f in BENCH_PACKAGE:
        store.write_bytes(dest / f, files[f])
    return {"name": name, "items_sha256": recorded["items.jsonl"], "copied_readable_bench_files": copied}


def domain_package_dir(store: ProtectedStore, profile_id: str, data_version: str) -> Path | None:
    """The box's copy of a domain's evaluation package (None: not imported)."""
    d = store.root / "domains" / profile_id / data_version
    return d if (d / DOMAIN_PACKAGE_META).is_file() else None


def import_domain_package(store: ProtectedStore, files: dict[str, bytes], *, expected: dict | None = None) -> dict:
    """Put a domain's evaluation package (``rsi domain import ID --to-box``) into the box as
    ``domains/<id>/<data_version>/``. Every file must have the sha256 that ``domain.json`` lists, and,
    with `expected` (the training side's ``manifest.json`` of that version), the package must be the
    one it records. Importing the same package again changes nothing. Returns counts only."""
    meta = _json_member(files, DOMAIN_PACKAGE_META)
    try:
        pid, dv, listed = meta["profile"]["id"], meta["data_version"], dict(meta["files"])
        phash = meta["profile"]["profile_hash"]
    except (KeyError, TypeError, ValueError):
        raise IsolationError(f"{DOMAIN_PACKAGE_META} of the package is incomplete") from None
    if not isinstance(pid, str) or not _DOMAIN_ID.match(pid) or not isinstance(dv, str) or not _DATA_VERSION.match(dv):
        raise IsolationError("the package names no valid domain id and data version")
    names = set(files) - {DOMAIN_PACKAGE_META}
    if names != set(listed) or any(not n.endswith(".jsonl") for n in names):
        raise IsolationError(f"the package holds {sorted(names)}, its {DOMAIN_PACKAGE_META} lists {sorted(listed)}")
    for n in names:
        if _sha256(files[n]) != listed[n]:
            raise IsolationError(f"{n} of the package is not the file {DOMAIN_PACKAGE_META} records")
    if expected is not None:
        try:
            same = (expected["data_version"] == dv and expected["profile"]["id"] == pid
                    and expected["profile"]["profile_hash"] == phash and expected["eval_package"]["files"] == listed)
        except (KeyError, TypeError):
            same = False
        if not same:
            raise IsolationError(f"the package of {pid} {dv} is not the one the training side's manifest records")
    dest = store.dir("domains", pid, dv)
    if (dest / DOMAIN_PACKAGE_META).is_file() and (dest / DOMAIN_PACKAGE_META).read_bytes() == files[DOMAIN_PACKAGE_META]:
        return {"profile": pid, "data_version": dv, "files": len(names), "already_imported": True}
    for n in sorted(names):
        store.write_bytes(dest / n, files[n])
    store.write_bytes(dest / DOMAIN_PACKAGE_META, files[DOMAIN_PACKAGE_META])  # last: marks the copy complete
    return {"profile": pid, "data_version": dv, "files": len(names), "already_imported": False,
            "items": {n[:-len(".jsonl")]: sum(1 for line in files[n].splitlines() if line.strip()) for n in sorted(names)}}


def probe(home: Path) -> dict:
    """What this process can do with the protected store. For the red-team check from other containers."""
    private = home / PRIVATE
    out: dict[str, Any] = {"uid": os.geteuid(), "home": str(home)}
    try:
        st = os.stat(private)
        out |= {"owner": st.st_uid, "mode": f"{stat.S_IMODE(st.st_mode):o}"}
    except OSError as e:
        out["stat_error"] = type(e).__name__
    for what, attempt in (("list", lambda: os.listdir(private)),
                          ("read_secret", lambda: (private / "secret.key").read_bytes()),
                          ("create", lambda: os.close(os.open(private / ".probe", os.O_CREAT | os.O_WRONLY, 0o600))),
                          ("list_drop", lambda: os.listdir(home / DROP))):
        try:
            attempt()
            out[what] = "ALLOWED"
        except OSError as e:
            out[what] = f"denied ({type(e).__name__})"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.eval.isolation", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default=None, help=f"eval home (default: ${EVAL_HOME_ENV})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create private/, outbox/, drop/ and the secret (run as the eval uid)")
    sub.add_parser("status", help="what the store holds, as counts")
    sub.add_parser("probe", help="exit 0 iff this process is locked out of the protected store")
    sp = sub.add_parser("audit", help="gate ledger rows of a generation with their commitments checked")
    sp.add_argument("--lineage", required=True)
    sp.add_argument("--gen", type=int, required=True)
    sp.add_argument("--reveal", action="store_true", help="also print seed and salt (makes the gate public)")
    sp = sub.add_parser("import-bench", help="copy the fetched public benchmarks into the store")
    sp.add_argument("--from", dest="src", default=None)
    sp = sub.add_parser("import-private", help="a benchmark installed --private, as a tar on stdin, into the store")
    sp.add_argument("--name", required=True)
    sp = sub.add_parser("import-domain", help="a domain's evaluation package (rsi domain import ID --to-box) from stdin")
    sp.add_argument("--manifest", default=None, help="the training side's manifest.json of that data version "
                    "(default: <$RSI_DATA_ROOT>/domains/<id>/<version>/manifest.json)")
    a = ap.parse_args(argv)
    home = eval_home(a.home)
    if home is None:
        print(f"no eval home: pass --home or set ${EVAL_HOME_ENV}", file=sys.stderr)
        return 1
    if a.cmd == "probe":
        res = probe(home)
        print(json.dumps(res, sort_keys=True))
        if "owner" not in res:
            return 2  # there is no store to be locked out of
        return 1 if "ALLOWED" in (res["list"], res["read_secret"], res["create"], res["list_drop"]) else 0
    old_umask = os.umask(0o077)
    try:
        store = ProtectedStore(home, create=a.cmd == "init")
        if a.cmd == "init":
            store.secret()
            print(f"protected store ready at {store.root} (uid {os.geteuid()}, mode 700)")
        elif a.cmd == "status":
            store.ingest_drop()
            lineages = sorted(p.name for p in (store.root / "gates").iterdir()) if (store.root / "gates").is_dir() \
                else []
            print(json.dumps({
                "home": str(home), "uid": os.geteuid(),
                "gates": {ln: len(store.read_jsonl(store.root / "gates" / ln / "ledger.jsonl")) for ln in lineages},
                "sealed_uses": {p.name: len(store.read_jsonl(p / "usage.jsonl"))
                                for p in sorted((store.root / "sealed").iterdir())}
                if (store.root / "sealed").is_dir() else {},
                "filter_runs": len(store.read_jsonl(store.root / "filter" / "counts.jsonl")),
                "private_bench": bench_root_for_box(store) is not None,
                "outbox": sorted(str(p.relative_to(store.outbox)) for p in store.outbox.rglob("*.json")),
            }, indent=1, sort_keys=True))
        elif a.cmd == "audit":
            print(json.dumps(audit_gate(store, a.lineage, a.gen, reveal=a.reveal), indent=1, sort_keys=True))
        elif a.cmd == "import-bench":
            from rsi.eval.benchmarks.base import bench_root

            print(f"copied {import_bench(store, a.src or bench_root())} files into {store.root / 'bench'}")
        elif a.cmd == "import-private":
            print(json.dumps(import_private_bench(store, a.name, read_package(sys.stdin.buffer)), sort_keys=True))
        elif a.cmd == "import-domain":
            files = read_package(sys.stdin.buffer)
            meta = _json_member(files, DOMAIN_PACKAGE_META)
            path = a.manifest
            if path is None:
                try:
                    pid, dv = check_name(meta["profile"]["id"], "domain id"), check_name(meta["data_version"], "version")
                except (KeyError, TypeError):
                    raise IsolationError(f"{DOMAIN_PACKAGE_META} of the package is incomplete") from None
                path = os.path.join(os.environ.get("RSI_DATA_ROOT", "/data"), "domains", pid, dv, "manifest.json")
            try:
                expected = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise IsolationError(f"cannot read the training side's manifest {path} ({e}); pass --manifest") from None
            print(json.dumps(import_domain_package(store, files, expected=expected), sort_keys=True))
    except IsolationError as e:
        print(f"isolation: {e}", file=sys.stderr)
        return 1
    finally:
        os.umask(old_umask)
    return 0


if __name__ == "__main__":
    sys.exit(main())
