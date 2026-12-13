"""What the real stages share: services, serving endpoints, paths, record helpers
and the request wrapper that makes model calls resumable and budgeted.

Checkpoints are adapters on the unchanged base model (docs/compat.md). Everything
about where an adapter lives and under which name it is served follows from its
hash:

    <ckpt_dir>/adapters/<hash16>/peft    as saved by the trainer (PEFT names)
    <ckpt_dir>/adapters/<hash16>/vllm    converted by BUILD (vLLM names)
    served model name                    rsi-<hash16>   (the base: `config.base_model`)

Adapters are loaded into the RUNNING replicas (`Runtime.ensure_served`): vLLM started with
`--enable-lora --max-lora-rank 64 --max-loras 2` and VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
accepts POST /v1/load_lora_adapter {"lora_name", "lora_path"} and /v1/unload_lora_adapter
without a restart (measured: 0.07 s). Every stage that sends requests first makes each
replica serve the adapters it needs and unloads other `rsi-*` adapters (an old parent, a
rejected candidate), so at most `max_loras` of ours are loaded. Adapters with other names
are never touched. One pipeline run per set of replicas: two runs would unload each
other's adapters.

Environment (all optional):

    RSI_REPLICA_URLS        comma-separated OpenAI base URLs; overrides `replicas.urls`
    RSI_CKPT_DIR            where adapters are written (default <data root>/ckpt)
    RSI_CKPT_SERVE_PREFIX   the same directory as the vLLM container sees it (default /ckpt)
    RSI_MAX_LORAS           adapters of ours loaded per replica at once (default 2 = --max-loras)
    RSI_MAX_CONCURRENCY     requests in flight per model (default 256)
    RSI_VERIFY_CONCURRENCY  sandbox runs in flight (default 16)
"""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.curriculum import azr_tasks
from rsi.orchestrator.budget import BudgetExceeded, settle_on
from rsi.orchestrator.config import RunConfig, StrategySpec, StrategyStore
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import StageContext, StageFailure
from rsi.serve.client import Completion, attempt_id_for
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import ConflictError, Registry
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Record,
    Role,
    Task,
    Verdict,
    content_hash,
)

TRUNCATION_VERIFIER = "pipeline.truncation"
TRUNCATION_VERSION = "1.0.0"


ADAPTER_PREFIX = "rsi-"  # only models with this prefix are ever unloaded


def adapter_name(adapter_hash: str) -> str:
    """Name a candidate adapter is served under."""
    return f"{ADAPTER_PREFIX}{adapter_hash[:16]}"


def adapter_rel(adapter_hash: str) -> str:
    """Directory of an adapter relative to the checkpoint directory."""
    return f"adapters/{adapter_hash[:16]}"


def role_ckpt(config: RunConfig, ctx: StageContext, role: Role | str) -> str:
    """The configured checkpoint of a role (`roles:` in the run config), else `ctx.parent_ckpt`."""
    return config.roles.get(getattr(role, "value", role)) or ctx.parent_ckpt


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


def _http_load(url: str, name: str, path: str) -> None:
    _http_post(url, "load_lora_adapter", {"lora_name": name, "lora_path": path})


def _http_unload(url: str, name: str) -> None:
    _http_post(url, "unload_lora_adapter", {"lora_name": name})


def _default_client(urls: tuple[str, ...], concurrency: int) -> Callable[[str], Any]:
    def make(model: str):
        from rsi.serve.client import Client

        return Client(list(urls), max_concurrency=concurrency, model=model)

    return make


def load_benchmarks(config: Any, root: str | os.PathLike[str] | None = None, *, domain: bool = True
                    ) -> tuple[str, ...]:
    """Register what the run configuration's `benchmarks` / `benchmark_plugins` name (docs/BENCHMARKS.md),
    with `rsi.eval.benchmarks.plugins.load_configured`; returns the configured names in order.

    Called once per stage process where the runtime is built (`Runtime.__post_init__`), so every
    stage of the process (SELECT's training-data filter too) sees the same registry; calling it
    again with the same configuration changes nothing. Nothing is imported when neither key is set.
    Relative paths were made absolute against the config file's directory when it was loaded.
    `root` is the bench root (default: $RSI_BENCH_ROOT, else <$RSI_DATA_ROOT>/bench). `domain`: also
    the target domain's evaluation package when it is readable here (`load_domain_benchmark`; the eval
    box registers its own copy instead).
    """
    entries = getattr(config, "benchmarks", None) or ()
    modules = tuple(getattr(config, "benchmark_plugins", None) or ())
    names: tuple[str, ...] = ()
    if entries or modules:
        from rsi.eval.benchmarks import plugins
        from rsi.orchestrator.config import ConfigError

        try:
            names = tuple(plugins.load_configured(config.benchmark_entries(), plugin_modules=modules, root=root))
        except plugins.PluginError as e:
            raise ConfigError(f"the configured benchmarks cannot be registered: {e}") from e
    dom = load_domain_benchmark(config) if domain else None
    return names + ((dom,) if dom is not None and dom not in names else ())


def load_domain_benchmark(config: Any, package_dir: str | os.PathLike[str] | None = None,
                          profile: Any = None) -> str | None:
    """Register the target domain's evaluation package as the benchmark `domain-<id>` (`use: main`,
    `rsi.domain.bench`) when the run configuration has a domain and the package is readable here:
    `package_dir`, else the local package of the current data version (an import without a box). With
    the package in the eval box only, the training side registers at most the public steer items.
    Returns the benchmark name or None."""
    if getattr(config, "domain", None) is None:
        return None
    from rsi.domain import bench
    from rsi.domain.data import DomainError, require_data
    from rsi.orchestrator.config import ConfigError

    if package_dir is None:
        from rsi.pipeline.evaluate import isolation_enabled

        prof = config.domain_profile()
        pin = config.domain_pin()
        if pin["data_version"] is None:  # nothing imported yet: the stages that need the data say so
            return None
        package_dir = bench.local_package_dir(config.domain_root(), prof.id, pin["data_version"])
        if not prof.protect_steer and any(s.kind == "benchmark" and "steer" in s.roles for s in prof.sources):
            try:
                local = package_dir if not isolation_enabled(config) and (package_dir / "domain.json").is_file() else None
                built = bench.register_steer(prof, require_data(prof, config.domain_root()),
                                             config=config, directory=local)
                return built.name if built is not None else None
            except (DomainError, ValueError, OSError) as e:
                raise ConfigError(f"domain {prof.id} steer data: {e}") from e
        if isolation_enabled(config) or not (Path(package_dir) / "domain.json").is_file():
            return None
        profile = prof
    try:
        return bench.register(bench.profile_from_package(package_dir, profile), package_dir, config=config).name
    except (DomainError, ValueError, OSError) as e:
        raise ConfigError(f"domain evaluation package {package_dir}: {e}") from e


TOOL_USE_FAMILY = "tool_use"
DEFAULT_TOOL_CALLS = 16  # the family's reference programs need 2-5 calls (more at high difficulty); room to explore


def tool_call_cap(config: Any) -> int:
    """Tool calls allowed per attempt at a `tool_use` task: `tool_use.max_tool_calls` of the run
    configuration, else `inference.standard.max_tool_calls` when above 0, else `DEFAULT_TOOL_CALLS`."""
    explicit = getattr(getattr(config, "tool_use", None), "max_tool_calls", None)
    if explicit is not None:
        return int(explicit)
    std = config.inference.standard.max_tool_calls
    return std if std > 0 else DEFAULT_TOOL_CALLS


def procedure_min_calls(task: Task) -> int | None:
    """The tool calls a task's fixed procedure needs at least (a domain task with a record-store
    procedure, e.g. `struct_transform`: `verifier_spec.procedure.min_calls`); None for other tasks."""
    proc = (task.verifier_spec or {}).get("procedure")
    if not isinstance(proc, dict):
        return None
    return int(proc.get("min_calls") or 1)


def tool_cap_for(config: Any, task: Task, given: int) -> int | None:
    """The tool-call cap of one attempt at `task` (None: the task uses no tools, keep `given`). A task
    of the `tool_use` family, or a domain task with a fixed procedure, gets `tool_use.max_tool_calls` of
    the run configuration when it is set, else `given` when above 0, else `tool_call_cap`; a procedure
    task at least its procedure's `min_calls` (fewer could never satisfy it)."""
    need = procedure_min_calls(task)
    if need is None:
        try:
            if family_for(task).name != TOOL_USE_FAMILY:
                return None
        except StageFailure:
            return None
    explicit = getattr(getattr(config, "tool_use", None), "max_tool_calls", None)
    if explicit is not None:
        cap = int(explicit)
    else:
        cap = given if given > 0 else tool_call_cap(config)
    return max(cap, need or 0)


def with_tool_calls(rt: Runtime, task: Task, config: InferenceConfig) -> InferenceConfig:
    """The inference config of one attempt at `task`: with the cap of `tool_cap_for` for a task that
    uses tools (it needs calls allowed, or its loop ends before the first call). Every other task gets
    `config` itself, unchanged, so the attempt ids of a run without tool tasks are what they were."""
    cap = tool_cap_for(rt.config, task, config.max_tool_calls)
    if cap is None or cap == config.max_tool_calls:
        return config
    return config.model_copy(update={"max_tool_calls": cap})


class ExtraStore:
    """Reasoning text and finish reason of attempts, which the `Attempt` record has no field for.

    Append-only JSONL per generation: <root>/pipeline/gen_NNNN/attempt_extra.jsonl. A line is
    written before its `Attempt` goes to the registry, so a stored attempt always has its line.
    """

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, gen: int) -> Path:
        return self.root / "pipeline" / f"gen_{gen:04d}" / "attempt_extra.jsonl"

    def append(self, gen: int, attempt_id: str, reasoning: str, finish_reason: str | None) -> None:
        p = self.path(gen)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"attempt_id": attempt_id, "reasoning": reasoning, "finish_reason": finish_reason},
                          ensure_ascii=False).encode() + b"\n"
        with open(p, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if f.tell() > 0:  # a crashed writer may have left an unterminated line
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    f.write(b"\n")
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def load(self, gen: int, wanted: Iterable[str] | None = None) -> dict[str, dict]:
        """attempt_id -> {"reasoning", "finish_reason"}; only `wanted` ids when given."""
        want = None if wanted is None else set(wanted)
        out: dict[str, dict] = {}
        p = self.path(gen)
        if not p.is_file():
            return out
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if want is None or d.get("attempt_id") in want:
                    out[d["attempt_id"]] = d
        return out


@dataclass
class Runtime:
    config: RunConfig
    registry: Registry
    artifacts: ArtifactStore
    strategies: StrategyStore
    lineage: Lineage
    urls: tuple[str, ...]
    ckpt_dir: Path
    serve_prefix: str = "/ckpt"
    max_concurrency: int = 256
    verify_concurrency: int = 16
    max_loras: int = 2
    client_factory: Callable[[str], Any] = None  # type: ignore[assignment]  # model name -> client
    list_models: Callable[[str], list[str]] = _http_models  # base URL -> served model names
    load_adapter: Callable[[str, str, str], None] = _http_load  # (base URL, name, path seen by the server)
    unload_adapter: Callable[[str, str], None] = _http_unload  # (base URL, name)
    verify: Callable[..., Verdict] = azr_tasks.verify
    train_fn: Callable[..., dict] | None = None  # None: rsi.train.sft.train_sft (imported lazily)
    extras: ExtraStore = field(init=False)
    benchmark_names: tuple[str, ...] = field(init=False, default=())  # configured benchmarks, in order
    # text -> its token count under the served model's tokenizer (None: vLLM's POST /tokenize of a replica)
    count_tokens: Callable[[str], int] | None = None
    _domain: Any = field(init=False, default=None, repr=False)  # (profile, manifest), loaded on first use
    _exclusion: Any = field(init=False, default=None, repr=False)  # the domain's exclusion index, loaded on first use

    def __post_init__(self) -> None:
        self.extras = ExtraStore(self.root)
        self._real_client = self.client_factory is None  # the replicas are real servers (their /tokenize too)
        if self.client_factory is None:
            self.client_factory = _default_client(self.urls, self.max_concurrency)
        self.benchmark_names = load_benchmarks(self.config)

    def token_counts(self, texts: Sequence[str]) -> tuple[list[int], str]:
        """Token counts of `texts` under the base model's tokenizer - `count_tokens`, else vLLM's POST /tokenize
        on the first replica - and the method: "tokenizer", or "estimate" (characters / 3.5) when no tokenizer
        answers here."""
        count = self.count_tokens
        if count is None and self.urls and self._real_client:
            from urllib.parse import urlsplit

            u = urlsplit(self.urls[0])
            root = f"{u.scheme}://{u.netloc}"

            def count(text: str) -> int:
                import json as _json
                import urllib.request

                req = urllib.request.Request(root + "/tokenize", _json.dumps(
                    {"model": self.config.base_model, "prompt": text, "add_special_tokens": False}).encode(),
                    {"content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return int(_json.load(r)["count"])
        if count is not None:
            try:
                return [int(count(t)) for t in texts], "tokenizer"
            except Exception:  # noqa: BLE001 - no tokenizer here (a fake replica, a server without the endpoint)
                pass
        return [int(len(t) / 3.5) + 1 for t in texts], "estimate"

    def domain(self) -> tuple[Any, Any] | None:
        """(profile, manifest) of the run's target domain (`domain:` of the run config,
        docs/DOMAINS.md), or None without one. The manifest is the imported data version, checked to
        belong to the profile and to be unchanged on disk (`rsi.domain.data.require_data`); the
        generation pinned the same version when it started (its result hash holds the domain pin), so a
        re-import between stages shows up as drift. `StageFailure` when the data cannot be used."""
        if self.config.domain is None:
            return None
        if self._domain is None:
            from rsi.domain.data import DomainError, require_data  # imported here: the domain layer is optional

            profile = self.config.domain_profile()
            try:
                self._domain = (profile, require_data(profile, self.config.domain_root()))
            except DomainError as e:
                raise StageFailure(f"domain {profile.id}: {e}") from e
        return self._domain

    def domain_exclusion(self) -> list[Any]:
        """The target domain's exclusion index (`rsi.domain.data.exclusion_index`: every item of the
        domain that is not `train` - evaluation package and training-side evaluation sets - and its
        canaries, as keyed hashes), as a list to pass where extra training-text indexes are taken
        (`rsi.pipeline.select.trainable`, `clean_records`); [] without a domain."""
        dom = self.domain()
        if dom is None:
            return []
        if self._exclusion is None:
            from rsi.domain.data import DomainError, exclusion_index

            try:
                self._exclusion = exclusion_index(dom[1])
            except DomainError as e:
                raise StageFailure(f"domain {dom[0].id}: training text cannot be checked against its evaluation "
                                   f"items: {e}") from e
        return [self._exclusion]

    def domain_materials(self, role: str) -> list[Any]:
        """Training-side material of one role of the run's domain (`rsi.domain.data.materials`): `train`
        for proposers and trainers, `steer` / `train_dev` / `meta_dev` for the training side's own
        measurements. [] without a domain; gate and sealed are never available here."""
        dom = self.domain()
        if dom is None:
            return []
        from rsi.domain.data import materials

        return materials(dom[0], dom[1], role=role)

    @classmethod
    def from_services(cls, sv, **overrides) -> Runtime:
        env = os.environ
        urls = tuple(u.strip() for u in env.get("RSI_REPLICA_URLS", "").split(",") if u.strip())
        root = sv.registry.root
        kw: dict[str, Any] = dict(
            config=sv.config, registry=sv.registry, artifacts=sv.artifacts, strategies=sv.strategies,
            lineage=sv.lineage, urls=urls or tuple(sv.config.replicas.urls),
            ckpt_dir=Path(env.get("RSI_CKPT_DIR") or root / "ckpt"),
            serve_prefix=(env.get("RSI_CKPT_SERVE_PREFIX") or "/ckpt").rstrip("/"),
            max_concurrency=int(env.get("RSI_MAX_CONCURRENCY") or 256),
            max_loras=int(env.get("RSI_MAX_LORAS") or 2),
            verify_concurrency=int(env.get("RSI_VERIFY_CONCURRENCY") or 16),
        )
        kw.update(overrides)
        return cls(**kw)

    # ------------------------------------------------------------------ basics

    @property
    def root(self) -> Path:
        return self.registry.root

    @property
    def standard(self) -> InferenceConfig:
        return self.config.inference.standard.to_inference_config()

    def strategy(self, ctx: StageContext) -> StrategySpec:
        return self.strategies.get(ctx.strategy_id)

    def model_name(self, ckpt_id: str) -> str:
        """Model id to request for a checkpoint: the base model, or its adapter's served name."""
        h = self.lineage.checkpoint(ckpt_id).adapter_hash
        return self.config.base_model if h is None else adapter_name(h)

    def role_ckpt(self, ctx: StageContext, role: Role | str) -> str:
        """Checkpoint that plays `role` ("student", "teacher", "proposer") in this run: the
        `roles.<role>` override of the run config, else the generation's parent."""
        return role_ckpt(self.config, ctx, role)

    def adapter_dir(self, adapter_hash: str) -> Path:
        return self.ckpt_dir / adapter_rel(adapter_hash)

    def serve_path(self, adapter_hash: str) -> str:
        return f"{self.serve_prefix}/{adapter_rel(adapter_hash)}/vllm"

    # ---------------------------------------------------------------- serving

    def check_bindings(self, adapter_hashes: Iterable[str]) -> None:
        """`StageFailure` for an adapter bound to another domain (or profile version) or another base model
        than this run's (`rsi.serve.binding`): independent domains' lineages are never mixed up."""
        from rsi.serve import binding

        expected = {"base_model": self.config.base_model,
                    "domain": self.config.domain_pin() if self.config.domain is not None else None}
        for h in adapter_hashes:
            bad = binding.problems(binding.read(self.adapter_dir(h)), expected)
            if bad and not self.adapter_dir(h).is_dir():  # not a missing binding: the wrong place is looked in
                bad = [f"it is not under this run's checkpoint directory ({self.adapter_dir(h)}); is $RSI_CKPT_DIR "
                       "the run's (the scripts set <data root>/ckpt/pipeline/<run>)?"]
            if bad:
                raise StageFailure(f"adapter {h[:16]} cannot be served in this run: {'; '.join(bad)}")

    def ensure_served(self, ckpt_ids: Iterable[str] = (), adapter_hashes: Iterable[str | None] = (),
                      base: bool = False) -> None:
        """Make every replica serve these checkpoints (and adapters given by hash), nothing else of ours.

        Per replica: other `rsi-*` adapters are unloaded (best effort), missing ones are loaded
        from their converted directory, and GET /models is checked afterwards. An adapter that
        is already listed (loaded earlier, or given to vLLM with --lora-modules) is left as is.
        Raises `StageFailure` when a replica cannot be made to serve them; nothing is marked
        done then, so the generation can be run again once the server is fixed.
        """
        hashes = [h for h in adapter_hashes if h]
        for ckpt in ckpt_ids:
            h = self.lineage.checkpoint(ckpt).adapter_hash
            if h is None:
                base = True
            else:
                hashes.append(h)
        self.check_bindings(hashes)
        want = {adapter_name(h): self.serve_path(h) for h in hashes}
        if len(want) > self.max_loras:
            raise ValueError(f"{len(want)} adapters wanted at once, the replicas hold {self.max_loras}")
        need = set(want) | ({self.config.base_model} if base else set())
        hint = ("The replicas must run with --enable-lora --max-lora-rank 64 --max-loras 2 and "
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True and see the checkpoint directory under "
                f"{self.serve_prefix}; or serve the adapters statically (--lora-modules, "
                "scripts/run_generation.sh --restart-servers).")
        for url in self.urls:
            try:
                served = set(self.list_models(url))
            except Exception as e:
                raise StageFailure(f"GET {url}/models failed ({type(e).__name__}: {e}); is the server up?") from e
            for stale in sorted(n for n in served if n.startswith(ADAPTER_PREFIX) and n not in want):
                try:
                    self.unload_adapter(url, stale)
                except Exception:
                    pass
            loaded = False
            for name in sorted(set(want) - served):
                try:
                    self.load_adapter(url, name, want[name])
                except Exception as e:
                    raise StageFailure(f"{url} could not load adapter {name} from {want[name]} "
                                       f"({type(e).__name__}: {e}). {hint}") from e
                loaded = True
            if loaded:
                served = set(self.list_models(url))
            if need - served:
                raise StageFailure(f"{url} does not serve {sorted(need - served)} (it serves {sorted(served)}). "
                                   + (hint if set(want) - served else "Check the replica URLs."))

    # --------------------------------------------------------- blobs / records

    def put_blob(self, ctx: StageContext, name: str, data: bytes) -> str:
        """Store bytes and return their digest. In replay only `ctx.work_dir` is written."""
        if ctx.replay:
            (ctx.work_dir / name).write_bytes(data)
            return hashlib.sha256(data).hexdigest()
        return self.artifacts.put_bytes(data)

    def put_json(self, ctx: StageContext, name: str, obj: Any) -> str:
        return self.put_blob(ctx, name, json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())

    def get_json(self, ref: str) -> Any:
        return json.loads(self.artifacts.get_bytes(ref))

    def put_record(self, ctx: StageContext, rec: Record) -> None:
        if not ctx.replay:
            self.registry.put(rec, gen=ctx.gen)

    def put_task(self, ctx: StageContext, task: Task) -> None:
        """Task ids hash kind + verifier spec, so the same program proposed twice gives the same id
        with different metadata. The record stored first stays; its spec is identical."""
        if ctx.replay:
            return
        try:
            self.registry.put(task)
        except ConflictError:
            pass

    def put_verdict(self, ctx: StageContext, verdict: Verdict) -> None:
        """A resumed stage verifies again; if the evidence hash differs the first verdict stays."""
        if ctx.replay:
            return
        try:
            self.registry.put(verdict, gen=ctx.gen)
        except ConflictError:
            pass

    def tasks(self, task_ids: Iterable[str]) -> list[Task]:
        out = []
        for tid in task_ids:
            t = self.registry.get(Task, tid)
            if t is None:
                raise LookupError(f"task {tid} is not in the registry")
            out.append(t)
        return out

    def attempts(self, attempt_ids: Iterable[str]) -> list[Attempt]:
        out = []
        for aid in attempt_ids:
            a = self.registry.get(Attempt, aid)
            if a is None:
                raise LookupError(f"attempt {aid} is not in the registry")
            out.append(a)
        return out

    def verdict_index(self, gen: int) -> dict[str, Verdict]:
        """attempt_id -> stored verdict (the first one written) for one generation."""
        out: dict[str, Verdict] = {}
        for v in self.registry.iter_records(Verdict, gen):
            out.setdefault(v.attempt_id, v)
        return out

    # ------------------------------------------------------------ verification

    async def verify_attempt(self, task: Task, att: Attempt, sem: asyncio.Semaphore) -> Verdict:
        """Verdict of one answer. An answer cut off at the token cap fails without being run."""
        if att.out_tokens >= att.config.max_tokens:
            return Verdict(attempt_id=att.attempt_id, passed=False, verifier_id=TRUNCATION_VERIFIER,
                           verifier_version=TRUNCATION_VERSION,
                           evidence_hash=content_hash({"truncated": att.attempt_id}), flags=("truncated",))
        async with sem:
            v = await asyncio.to_thread(self.verify, task, att.text, attempt_id=att.attempt_id)
        return v if v.attempt_id == att.attempt_id else v.model_copy(update={"attempt_id": att.attempt_id})


class RecordingClient:
    """Wraps a completion client for one stage execution.

    * Resume: an `Attempt` with the same deterministic id already in the registry is returned
      without a request. Its cost is charged at most once per generation: a stored response
      whose consumption the ledger does not hold (the process that stored it stopped before
      settling, or the settlement was refused by older code) is settled when it is first
      reused, and that may raise `BudgetExceeded` like a new response.
    * Budget: `check` for the request's worst case before it is sent; what a response actually
      consumed is settled afterwards (`StageBudget.settle`): entered in the ledger under its
      attempt id whatever the limits say (with `store` false, where nothing is reused, without
      an id), then `BudgetExceeded` if a limit is passed. A response is stored before it is
      settled, so a settled id always has its record. Requests already in flight are not
      counted by `check`, so a limit can be passed by at most the in-flight worst case, and
      the ledger shows by how much.
    * Records: new attempts go to the registry (with their reasoning in the `ExtraStore`)
      unless `store` is false.

    `rsi.curriculum.proposer.propose`, `rsi.teacher.ladder.solve` and `rsi.eval.harness.evaluate`
    swallow request exceptions, so a refused charge is remembered; call `raise_if_exceeded()`
    after them.
    """

    def __init__(self, rt: Runtime, ctx: StageContext, inner: Any, *, store: bool = True):
        self.rt, self.ctx, self.inner, self.store = rt, ctx, inner, store
        self.exceeded: BudgetExceeded | None = None
        self.n_cached = 0
        self.n_requests = 0
        self.tokens = 0
        self._full: dict[str, tuple[str, str | None] | None] = {}  # complete_full's requests: id -> what came back
        self._stored_extras: dict[str, dict] | None = None  # the generation's ExtraStore, read once when needed

    def raise_if_exceeded(self) -> None:
        if self.exceeded is not None:
            raise self.exceeded

    async def aclose(self) -> None:
        close = getattr(self.inner, "aclose", None)
        if close is not None:
            await close()

    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt:
        if self.store:
            hit = self.rt.registry.get(Attempt, attempt_id_for(
                task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed))
            if hit is not None:
                self.n_cached += 1
                self._settle(hit, reused=True)
                return hit
        if self.exceeded is not None:
            raise self.exceeded
        try:
            self.ctx.budget.check(tokens=config.max_tokens)
        except BudgetExceeded as e:
            self.exceeded = e
            raise
        kw = dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, level=level, ckpt=ckpt,
                  messages=messages, tools=tools)
        self.n_requests += 1
        reasoning, finish = "", None
        detail = None
        try:
            if hasattr(self.inner, "complete_full"):
                full = await self.inner.complete_full(**kw)
                att, reasoning, finish = full.attempt, full.reasoning, full.finish_reason
                detail = _request_detail(full)
            else:
                att = await self.inner.complete(**kw)
        except Exception as e:  # a request that failed for good still occupied the replica
            self._settle_failed(e)
            raise
        if att.attempt_id in self._full:  # complete_full's request: it hands the reasoning on
            self._full[att.attempt_id] = (reasoning, finish)
        self.tokens += att.out_tokens
        if self.store and not self.ctx.replay:
            if reasoning or finish:
                self.rt.extras.append(self.ctx.gen, att.attempt_id, reasoning, finish)
            self.rt.registry.put(att, gen=self.ctx.gen)
        self._settle(att, reused=False, detail=detail)
        return att

    async def complete_full(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                            role: Role = Role.student, level: int = 0, ckpt: str = "",
                            messages: list[dict] | None = None, tools: list[dict] | None = None) -> Completion:
        """`complete`, with the reasoning text and finish reason of the request: what the server
        returned, or for a stored attempt what the `ExtraStore` kept of it ("" and None when it
        kept nothing). A function-calling loop sends a turn back with its reasoning
        (`rsi.curriculum.families.tool_use`), on a rerun the same reasoning as the first time."""
        aid = attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed)
        self._full[aid] = None
        try:
            att = await self.complete(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role,
                                      level=level, ckpt=ckpt, messages=messages, tools=tools)
            got = self._full.get(att.attempt_id)
        finally:
            self._full.pop(aid, None)
        if got is None:  # reused from the registry
            got = self._stored_extra(att.attempt_id)
        return Completion(attempt=att, reasoning=got[0] or "", finish_reason=got[1])

    def _stored_extra(self, attempt_id: str) -> tuple[str, str | None]:
        if self._stored_extras is None:
            self._stored_extras = self.rt.extras.load(self.ctx.gen)
        if attempt_id not in self._stored_extras:  # stored after the generation's extras were read
            self._stored_extras[attempt_id] = self.rt.extras.load(self.ctx.gen, [attempt_id]).get(attempt_id, {})
        e = self._stored_extras[attempt_id]
        return e.get("reasoning") or "", e.get("finish_reason")

    def _settle(self, att: Attempt, *, reused: bool, detail: dict | None = None) -> None:
        """Enter what `att` consumed (see the class docstring); a reused response only when the
        ledger does not hold it yet. A budget without settlement (one that only knows `charge`)
        is charged for new responses only, as before. `detail`: the request's queue wait and
        failed tries (`rsi.serve.client.Completion`), for the ledger line."""
        budget = self.ctx.budget
        try:
            if not hasattr(budget, "settle"):
                if not reused:
                    budget.charge(tokens=att.out_tokens, gpu_s=att.gpu_s)
                return
            key = att.attempt_id if self.store else None
            if reused and budget.settled(att.attempt_id):
                return
            settle_on(budget, key, tokens=att.out_tokens, gpu_s=att.gpu_s, detail=detail)
        except BudgetExceeded as e:
            self.exceeded = e
            raise

    def _settle_failed(self, err: Exception) -> None:
        """Enter what a request that failed for good cost (`ServeError.gpu_s`: its tries on the
        replicas). The request's own exception goes on; a limit it passes is remembered."""
        cost = float(getattr(err, "gpu_s", 0.0) or 0.0)
        if cost <= 0:
            return
        try:
            settle_on(self.ctx.budget, None, gpu_s=cost, detail={
                "kind": "request", "outcome": "failed", "error": f"{type(err).__name__}: {err}"[:200]})
        except BudgetExceeded as e:
            self.exceeded = e


def _request_detail(full: Any) -> dict | None:
    """The ledger details of a request (`rsi.serve.client.Completion`): queue wait, failed tries."""
    out = {"wait_s": round(float(getattr(full, "wait_s", 0.0) or 0.0), 3),
           "gpu_s_failed": round(float(getattr(full, "gpu_s_failed", 0.0) or 0.0), 6),
           "tries": int(getattr(full, "n_http_tries", 1) or 1)}
    out = {k: v for k, v in out.items() if (v > 1 if k == "tries" else v > 0)}
    return out or None


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, sort_keys=True, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------
# Shared by the rollout stages (ANALYZE, PROPOSE, STUDENT, TEACH, VERIFY, SELECT).
#
# Task families: every answer is requested, verified and given feedback through the family that
# owns the task's kind (`rsi.curriculum.registry`: `family.attempt`, `family.verify`,
# `family.feedback`). The registry is imported when it is first needed, so this module loads
# without it. A verifier put on `Runtime.verify` (tests, experiments) replaces every family's.
#
# State between generations: nothing mutable is shared by the stages. What one generation hands
# to the next (difficulty per family, the teacher's cost policy, the unsolved pool) is computed
# by ANALYZE from the previous generation's recorded stage outputs and stored in the profile
# (`profile["state"]`); PROPOSE writes the profile's reference into the task set, where the
# later stages of the round find it. A rerun or a replay of a stage sees what the first run saw.

GENERATION_STATE_VERSION = 1


def family_registry():
    """`rsi.curriculum.registry`, imported on first use."""
    try:
        from rsi.curriculum import registry
    except ImportError as e:  # a family module that cannot be loaded in this container
        raise StageFailure(f"the task-family registry cannot be imported ({type(e).__name__}: {e})") from e
    return registry


def get_family(name: str):
    try:
        return family_registry().get(name)
    except KeyError as e:
        raise StageFailure(f"the strategy names a task family that is not registered: {e.args[0]}") from e


def family_for(task: Task):
    """The family that owns the task's kind."""
    try:
        return family_registry().family_for(task)
    except KeyError as e:
        raise StageFailure(str(e.args[0])) from e


def family_name(task: Task, known: dict[str, str] | None = None) -> str:
    """Family of a task: the name recorded for it (`known`, from a task set), else the registry's."""
    if known and task.task_id in known:
        return known[task.task_id]
    return family_for(task).name


def verify_text(rt: Runtime, task: Task, text: str, attempt_id: str = "",
                tool_calls: Iterable[dict] | None = None) -> Verdict:
    """Verdict of an answer text from the task's family. Blocking (may run the sandbox).

    `tool_calls` is the trace of the attempt that produced the text; it is handed to a family
    whose `verify` declares a `tool_calls` parameter (its verdict then covers the calls too).
    """
    if rt.verify is not azr_tasks.verify:  # an injected verifier stands in for all of them
        return rt.verify(task, text, attempt_id=attempt_id)
    family = family_for(task)
    if tool_calls:
        import inspect

        if "tool_calls" in inspect.signature(family.verify).parameters:
            return family.verify(task, text, attempt_id=attempt_id, tool_calls=tuple(tool_calls))
    return family.verify(task, text, attempt_id=attempt_id)


def is_truncated(att: Attempt) -> bool:
    """A single request that reached its token cap. An attempt composed from several requests
    (a tool loop) is not judged by its token sum; its family's verifier decides."""
    return att.n_api_calls <= 1 and att.out_tokens >= att.config.max_tokens


async def verify_answer(rt: Runtime, task: Task, att: Attempt, sem: asyncio.Semaphore) -> Verdict:
    """`Runtime.verify_attempt` through the task's family: an answer cut off at the token cap
    fails without being run, everything else gets its family's verdict."""
    if is_truncated(att):
        return Verdict(attempt_id=att.attempt_id, passed=False, verifier_id=TRUNCATION_VERIFIER,
                       verifier_version=TRUNCATION_VERSION,
                       evidence_hash=content_hash({"truncated": att.attempt_id}), flags=("truncated",))
    async with sem:
        v = await asyncio.to_thread(verify_text, rt, task, att.text, att.attempt_id, att.tool_calls)
    return v if v.attempt_id == att.attempt_id else v.model_copy(update={"attempt_id": att.attempt_id})


async def family_attempt(rt: Runtime, ctx: StageContext, client: RecordingClient, task: Task, *,
                         config: InferenceConfig, seed: int, ckpt: str, role: Role, level: int,
                         messages: list[dict] | None = None) -> Attempt:
    """One sample of an answer through the task's family, recorded.

    `RecordingClient` stores every request a family makes. An attempt a family composes from
    several requests (a tool loop) is stored here; its id must not be the id of one of its own
    requests, or a rerun would read the composed record back in place of that request.
    """
    family = family_for(task)
    att = await family.attempt(client, task, config=config, seed=seed, ckpt=ckpt, role=role, level=level,
                               messages=messages)
    if client.store and not ctx.replay:
        stored = rt.registry.get(Attempt, att.attempt_id)
        if stored is None:
            rt.registry.put(att, gen=ctx.gen)
        elif stored != att:
            raise StageFailure(f"task family {family.name!r} returned attempt {att.attempt_id} for task "
                               f"{task.task_id} that differs from the record already stored under that id")
    return att


def stage_runs(rt: Runtime, gen: int, state: Any) -> list[tuple[dict, dict]]:
    """(input, output) of every completed execution of `state` in a generation, in completion order."""
    from rsi.orchestrator.state_machine import read_envelope

    out = []
    for name, _, ref in rt.registry.done_states(gen):
        if name == state.value:
            env = read_envelope(rt.artifacts, ref)
            if env.get("status") == "ok" and env.get("output"):
                out.append((env["input"], env["output"]))
    return out


def initial_generation_state() -> dict[str, Any]:
    return {"v": GENERATION_STATE_VERSION, "difficulty": {}, "cost_policy": None, "unsolved_pool": []}


def previous_generation_state(rt: Runtime, gen: int) -> dict[str, Any]:
    """`profile["state"]` of the closest earlier generation that has one, else the initial state."""
    from rsi.orchestrator.stages import State

    for g in range(gen - 1, -1, -1):
        runs = stage_runs(rt, g, State.ANALYZE)
        if runs:
            state = rt.get_json(runs[-1][1]["profile_ref"]).get("state")
            if state:
                return state
    return initial_generation_state()


def round_generation_state(rt: Runtime, task_set: dict) -> dict[str, Any]:
    """The generation state a round works with: the one in the profile its task set names."""
    ref = task_set.get("profile_ref")
    state = rt.get_json(ref).get("state") if ref else None
    return state or initial_generation_state()
