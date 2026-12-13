"""A target domain's evaluation package as the designated target benchmark (dev instruction 1/2, step 5).

The operator's evaluation items of a domain (sources of kind ``benchmark`` in the ``gate`` and
``sealed`` roles of the package ``rsi domain import`` wrote: locally under
``<data_root>/domain_eval/<id>/<data_version>/``, in the eval box under
``domains/<id>/<data_version>/``) become one registered benchmark, ``domain-<id>``, with ``use:
main``: the evidence the promotion decision rests on (``rsi.eval.promote``: target-only main and
efficiency branches, required suites, skill guards). Every item is turned into a task of the
profile's own task family (``DomainFamily.eval_task``: the doc_qa or struct_transform format with
the answer in the verifier spec) and scored by the profile's registered scorer exactly as the
family's self-proposed tasks are: same prompt format, same scorer, same tool loop for a procedure
item (``Benchmark.solve``), the scorer's flags (wrong source, missing citation, rejected or
forbidden tool call, wrong final state, ...) kept on every result (``ItemResult.flags``) so that
grounding and tool correctness are reported beside the solve rate.

An item's role is the one the import assigned (it never moves: ``rsi domain import`` refuses an
import that would move an evaluation item to the training side); its cluster is the source's
``group_by`` key (the document of a question, the case of a conversion), so the paired bootstrap
resamples whole documents / cases. An item that cannot become a task (its evidence does not occur
in the cited version, its trace does not reach the expected state, ...) is left out and counted
(``dropped``): it is a data error of the operator's file, reported, never guessed around.

The required suite of the domain (``required_suites``): every important skill with its
``min_eval_items`` (clusters: at least 2, or what the profile's ``required.min_clusters`` asks of
the whole suite), so that promotion needs that much evidence per skill and otherwise ends as
``insufficient_evidence``.
"""
from __future__ import annotations

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.domain.data import (
    LOCAL_EVAL_DIR,
    PACKAGE_META,
    SHARED,
    DomainError,
    package_items,
)
from rsi.domain.profile import EVAL_ROLES

__all__ = ["BENCH_PREFIX", "DomainBench", "bench_name", "build", "forget", "local_package_dir",
           "profile_from_package", "register", "register_steer", "registered", "registered_all", "required_suites"]

BENCH_PREFIX = "domain-"
MIN_SKILL_CLUSTERS = 2  # per important skill, unless the profile asks for fewer items than that

_LOCK = threading.Lock()
_BUILT: dict[str, DomainBench] = {}  # benchmark name -> the registered build (one data version per process)


def bench_name(profile_id: str) -> str:
    """``domain-<id>``; a long id is shortened with a hash (benchmark names have at most 64 characters)."""
    name = BENCH_PREFIX + profile_id
    if len(name) <= 64:
        return name
    return f"{BENCH_PREFIX}{profile_id[:44]}-{hashlib.sha256(profile_id.encode()).hexdigest()[:12]}"


def local_package_dir(data_root: str | Path, profile_id: str, data_version: str) -> Path:
    """Where an import without a box left the evaluation package."""
    return Path(data_root) / LOCAL_EVAL_DIR / profile_id / data_version


def profile_from_package(directory: str | Path, profile: Any = None) -> Any:
    """The profile an evaluation package was made from: ``profile`` itself when given (checked to be
    the package's), else a mapping rebuilt from the package's ``domain.json`` (in the eval box, where
    the profile file is not readable), with the output schema the import stored there."""
    meta = json.loads((Path(directory) / PACKAGE_META).read_text(encoding="utf-8"))
    ident = meta.get("profile") or {}
    if profile is not None:
        if getattr(profile, "profile_hash", None) not in (None, ident.get("profile_hash")):
            raise DomainError(f"the evaluation package {directory} was made from another version of profile "
                              f"{ident.get('id')!r} ({str(ident.get('profile_hash'))[:12]}…, the run has "
                              f"{str(profile.profile_hash)[:12]}…)")
        return profile
    canonical = (meta.get("canonical_profile") or {}).get("profile")
    if not isinstance(canonical, Mapping):
        raise DomainError(f"the evaluation package {directory} does not carry its profile")
    out = {**canonical, "profile_hash": ident.get("profile_hash")}
    if (canonical.get("io") or {}).get("output_schema") is not None:
        text = meta.get("output_schema_text")
        if not isinstance(text, str):
            raise DomainError(f"the evaluation package {directory} predates stored output schemas; import the "
                              "domain again (`rsi domain import <id>`, with --to-box for the eval box)")
        if hashlib.sha256(text.encode("utf-8")).hexdigest() not in (meta.get("canonical_profile") or {}).get(
                "files", {}).values():
            raise DomainError(f"the output schema stored in {directory} is not the one its profile hash covers")
        out["output_schema_json"] = json.loads(text)
    return out


def _evaluating_family(pv: Any) -> Any:
    from rsi.curriculum.families.domain_common import DomainFamily
    from rsi.domain import registry

    fams = registry.families()
    for name in pv.families:
        fam = fams.get(name)
        if isinstance(fam, DomainFamily) and fam.scorer == pv.scorer:
            return fam
    raise DomainError(f"profile {pv.id}: none of its families {list(pv.families)} makes {pv.scorer!r} tasks, so "
                      "its evaluation items cannot be turned into tasks")


@dataclass
class DomainBench:
    """One domain's evaluation package, read once: the benchmark items of its evaluation roles."""
    name: str
    profile_id: str
    data_version: str
    profile_hash: str
    items: list[Any]                                   # BenchItem, payload = the Task (answer inside)
    dropped: dict[str, int] = field(default_factory=dict)
    canary: str | None = None
    skills: tuple[Any, ...] = ()
    min_clusters: int = 0
    retain: dict[str, float] = field(default_factory=dict)
    protect_steer: bool = False

    def per_role(self) -> dict[str, int]:
        return dict(sorted(Counter(it.meta["role"] for it in self.items).items()))


def build(profile: Any, directory: str | Path, *, roles: Sequence[str] = (*EVAL_ROLES, "steer")) -> DomainBench:
    """The ``DomainBench`` of an evaluation package (``profile``: a ``DomainProfile`` or the mapping of
    ``profile_from_package``)."""
    d = Path(directory)
    meta = json.loads((d / PACKAGE_META).read_text(encoding="utf-8"))
    shared = package_items(d, SHARED) if f"{SHARED}.jsonl" in meta.get("files", {}) else []
    materials = {r: package_items(d, r) + shared for r in roles if f"{r}.jsonl" in meta.get("files", {})}
    return _from_roles(profile, str(meta["data_version"]), materials)


def _from_roles(profile: Any, data_version: str, materials: Mapping[str, list]) -> DomainBench:
    from rsi.curriculum.families.domain_common import MaterialView, ProfileView
    from rsi.eval.benchmarks.base import BenchItem

    pv = ProfileView.of(profile)
    fam = _evaluating_family(pv)
    name = bench_name(pv.id)
    items, dropped = [], Counter()
    for role, mats in materials.items():
        context = [m for m in mats if m.kind != "benchmark"]
        for m in sorted((m for m in mats if m.kind == "benchmark"), key=lambda m: m.id):
            task = fam.eval_task(profile, m, context)
            if isinstance(task, str):
                dropped[task] += 1
                continue
            skill = (m.skill_ids or ("uncategorised",))[0]
            items.append(BenchItem(
                item_id=f"{name}/{m.id}", benchmark=name, cluster=pv.group_key(MaterialView.of(m)),
                prompt=task.prompt, source_text=m.text or "", payload=task,
                meta={"role": role, "skill": skill, "skills": list(m.skill_ids), "category": skill,
                      "source_id": m.source_id, "tools": bool(fam.eval_attempt_needs_tools(task))}))
    canaries = sorted({str(pget_canary(s)) for s in (_get(profile, "sources") or ()) if pget_canary(s)})
    req = _get(profile, "required") or {}
    return DomainBench(name=name, profile_id=pv.id, data_version=data_version, profile_hash=pv.hash,
                       items=items, dropped=dict(sorted(dropped.items())), canary=canaries[0] if canaries else None,
                       skills=tuple(_get(profile, "skills") or ()),
                       min_clusters=int(_get(req, "min_clusters") or 0),
                       protect_steer=bool(_get(profile, "protect_steer")),
                       retain={_get(r, "suite"): float(_get(r, "margin_pp"))
                               for r in _get(profile, "retain") or ()})


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


def pget_canary(src: Any) -> str | None:
    return _get(src, "canary") if _get(src, "kind") == "benchmark" else None


def _score(item: Any, attempts: Sequence[Any]) -> Any:
    from rsi.domain import scorers
    from rsi.eval.benchmarks.base import Score

    task = item.payload
    att = attempts[0]
    v = scorers.score_answer(task.verifier_spec, att.text, attempt_id=getattr(att, "attempt_id", ""),
                             tool_calls=tuple(getattr(att, "tool_calls", ()) or ()))
    flags = tuple(v.flags)
    return Score(correct=v.passed, credit=v.credit, component_scores=v.component_scores, format_violation=bool({"no_answer", "parse_error"} & set(flags)), flags=flags)


def _solver(run_config: Any) -> Any:
    """The episode of one attempt: one completion of the prompt, or, for a procedure item, the
    family's function-calling loop on a fresh record store with the tool-call cap of
    ``rsi.pipeline.runtime.tool_cap_for`` (at least the procedure's ``min_calls``)."""
    from rsi.curriculum import registry as fam_registry
    from rsi.pipeline.runtime import procedure_min_calls, tool_cap_for
    from rsi.store.schemas import Role

    async def solve(client: Any, item: Any, *, task_id: str, config: Any, seed: int, ckpt: str) -> Any:
        task = item.payload
        if not item.meta.get("tools"):
            return await client.complete(task_id=task_id, prompt=item.prompt, config=config, seed=seed,
                                         role=Role.student, level=0, ckpt=ckpt)
        cap = (tool_cap_for(run_config, task, config.max_tool_calls) if run_config is not None
               else max(config.max_tool_calls, procedure_min_calls(task) or 0))
        cfg = config if cap is None or cap == config.max_tool_calls else \
            config.model_copy(update={"max_tool_calls": cap})
        fam = fam_registry.family_for(task)
        return await fam.attempt(client, task.model_copy(update={"task_id": task_id}), config=cfg, seed=seed,
                                 ckpt=ckpt, role=Role.student, level=0)

    return solve


def register_steer(profile: Any, manifest: Any, *, config: Any, directory: Path | None = None) -> DomainBench | None:
    """Public steer only, optionally alongside a local package. Never read protected steer here."""
    from rsi.domain.data import materials

    public = _from_roles(profile, manifest.data_version, {"steer": materials(profile, manifest, "steer")})
    if directory is None:
        return _register(public, config) if public.items else None
    built = build(profile_from_package(directory, profile), directory, roles=EVAL_ROLES)
    if built.data_version != public.data_version:
        raise DomainError("steer and evaluation data versions differ")
    built.items.extend(public.items)
    built.dropped = dict(Counter(built.dropped) + Counter(public.dropped))
    return _register(built, config)


def register(profile: Any, directory: str | Path, *, config: Any = None) -> DomainBench:
    """Register the package's benchmark (``use: main``; replaces another data version of the same
    domain registered earlier in this process). ``config``: the run configuration (tool-call caps of
    procedure items). Returns the build (its ``dropped`` counts are for the operator's report)."""
    return _register(build(profile, directory), config)


def _register(built: DomainBench, config: Any) -> DomainBench:
    from rsi.eval.benchmarks import base, plugins
    from rsi.eval.benchmarks.base import Benchmark

    with _LOCK:
        old = _BUILT.get(built.name)
        if (old is not None and plugins.is_user(built.name) and old.per_role() == built.per_role()
                and (old.data_version, old.profile_hash) == (built.data_version, built.profile_hash)):
            return old
        items = list(built.items)
        bench = Benchmark(name=built.name, dirname=f"{LOCAL_EVAL_DIR}/{built.profile_id}",
                          load=lambda root=None, **_: list(items),
                          score=lambda item, texts: _score(item, [_Text(t) for t in base.as_texts(texts)]),
                          solve=_solver(config), score_attempts=_score)
        plugins.register(bench, use="main", canary=built.canary, replace=True,
                         _source=f"domain package {built.profile_id}@{built.data_version}",
                         _fingerprint=f"domain:{built.profile_hash}:{built.data_version}")
        base._ROLE_RESOLVERS[built.name] = _role_of  # the import's assignment, never a hash of the cluster
        _BUILT[built.name] = built
    return built


@dataclass(frozen=True)
class _Text:
    text: str
    tool_calls: tuple = ()
    attempt_id: str = ""


def _role_of(item: Any) -> str:
    return str(item.meta["role"])


def registered(name: str) -> DomainBench | None:
    with _LOCK:
        return _BUILT.get(name)


def registered_all() -> list[DomainBench]:
    """The domain benchmarks registered in this process (one per run configuration in practice)."""
    from rsi.eval.benchmarks import plugins

    with _LOCK:
        return [b for name, b in sorted(_BUILT.items()) if plugins.is_user(name)]


def forget(name: str) -> None:
    """Unregister a domain benchmark (tests, long-lived processes)."""
    from rsi.eval.benchmarks import plugins

    with _LOCK:
        _BUILT.pop(name, None)
        if plugins.is_user(name):
            plugins.unregister(name)


def required_suites(built: DomainBench) -> list[dict[str, Any]]:
    """The domain's required suite in the shape of ``benchmark_eval.gate.required`` entries: the whole
    benchmark with the profile's ``required.min_clusters`` (at least 1), and every important skill with
    its ``min_eval_items`` and at least ``MIN_SKILL_CLUSTERS`` clusters (fewer when it asks for fewer
    items)."""
    skills = []
    for sk in built.skills:
        if not _get(sk, "important"):
            continue
        n = int(_get(sk, "min_eval_items") or 0)
        skills.append({"name": str(_get(sk, "id")), "min_items": max(1, n),
                       "min_clusters": max(1, min(MIN_SKILL_CLUSTERS, n))})
    n_all = sum(int(_get(sk, "min_eval_items") or 0) for sk in built.skills)
    return [{"name": built.name, "benchmarks": [built.name], "min_items": max(1, n_all),
             "min_clusters": max(1, built.min_clusters), "skills": skills, "skill_key": "skill"}]
