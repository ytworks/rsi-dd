"""User benchmarks as plug-ins: registration, declarative specs, Python modules, installation.

A user benchmark enters the same registry as the bundled ones (``rsi.eval.benchmarks.BENCHMARKS``),
so ``runner.run_bench``, the near-duplicate index and every script that takes a benchmark name
work with it unchanged. Three ways in, none of which edits this package:

1. a declarative spec file (YAML / JSON) naming one of the no-code formats of ``formats`` and a
   JSON-lines data file: ``register_spec(path)``;
2. the same benchmark installed under the data root by ``scripts/add_benchmark.py``
   (``<bench root>/user/<name>/``): ``register_installed(name)``, i.e. "load it by name";
3. a Python module that builds a ``Benchmark`` and calls ``register`` when imported:
   ``load_module(path or dotted name)``, or the environment variable ``RSI_BENCHMARK_PLUGINS``
   (entries separated by ``:`` or ``,``; spec files and names of installed benchmarks are
   accepted there too), which is read when ``rsi.eval.benchmarks`` is imported.

``load_configured`` does all of it from the ``benchmarks`` / ``benchmark_plugins`` entries of a
run configuration.

Every user benchmark has a policy: how its gate role is used in the promotion decision
(``use``: main | veto | report), how its items are split into roles (``roles``) and whether a
few steer items may be shown to the task proposer as style examples
(``allow_style_references``, default false). A name that collides with a bundled benchmark is
an error. Bundled benchmarks stay registered whether or not their data was ever fetched;
nothing here needs them.

A Python plug-in is the owner's code and runs with the evaluator's privileges when it is loaded.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as _replace
from typing import Any

import yaml

import rsi.eval.benchmarks as _pkg  # BENCHMARKS and BUNDLED are defined before the package imports this module
from rsi.eval.benchmarks import base, dedup, formats
from rsi.eval.benchmarks.base import ROLES, BenchItem, Benchmark, bench_root, sha256_file
from rsi.eval.benchmarks.roles import DEFAULT_ROLES, RoleError, RoleSpec, assign, moved, role_of
from rsi.eval.benchmarks.roles import counts as role_counts
from rsi.store.schemas import content_hash

USES: tuple[str, str, str] = ("main", "veto", "report")
DEFAULT_USE = "veto"
ENV_VAR = "RSI_BENCHMARK_PLUGINS"
USER_DIR = "user"  # <bench root>/user/<name>/: installed user benchmarks
INDEX_DIR = "user_index"  # <bench root>/user_index/<name>.idx: hashed near-duplicate index, readable by training
DATA_FILE = "items.jsonl"
SPEC_FILE = "spec.json"
MANIFEST = "manifest.json"
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_RESERVED = frozenset({USER_DIR, INDEX_DIR})
_SPEC_KEYS = ("name", "format", "data", "options", "use", "roles", "allow_style_references", "stratum",
              "index_by_cluster", "canary", "description", "licence", "license")
_ENTRY_KEYS = ("name", "spec", "use", "roles", "allow_style_references")


class PluginError(ValueError):
    """A benchmark that cannot be registered, loaded or installed, with the reason."""


def check_name(name: Any) -> str:
    if not isinstance(name, str) or not _NAME.match(name) or name in _RESERVED:
        raise PluginError(f"benchmark name {name!r} is not usable: 1-64 characters of a-z, 0-9, '_' and '-', "
                          f"starting with a letter or digit, and not one of {sorted(_RESERVED)}")
    return name


def _check_use(use: Any) -> str:
    if use not in USES:
        raise PluginError(f"use must be one of {USES}, got {use!r}")
    return use


def _role_spec(value: Any) -> RoleSpec:
    try:
        return RoleSpec.from_mapping(value)
    except RoleError as e:
        raise PluginError(str(e)) from None


# --- policy and registry ---------------------------------------------------------

@dataclass(frozen=True)
class BenchPolicy:
    use: str = DEFAULT_USE  # of the gate role: main evidence, veto, or reported only
    roles: RoleSpec | None = DEFAULT_ROLES  # None: a bundled benchmark (gate / sealed halves, no steer role)
    allow_style_references: bool = False
    canary: str | None = None  # text that marks benchmark material; anything containing it is kept out of training

    def to_json(self) -> dict[str, Any]:
        return {"use": self.use, "roles": None if self.roles is None else self.roles.to_json(),
                "allow_style_references": self.allow_style_references, "canary": self.canary}


@dataclass(frozen=True)
class BenchSpec:
    """A declarative benchmark: what a spec file says, validated, with the format's defaults filled in."""

    name: str
    format: str
    data: str  # the data file as written: absolute, or relative to the spec file
    options: Mapping[str, Any]
    use: str = DEFAULT_USE
    roles: RoleSpec = DEFAULT_ROLES
    allow_style_references: bool = False
    stratum: str | None = None  # benchmarks sharing a stratum are pooled in the veto (runner.stratum_of)
    index_by_cluster: bool = False  # near-duplicate index: one document per cluster instead of per item
    canary: str | None = None
    description: str = ""
    licence: str = ""

    @classmethod
    def from_mapping(cls, data: Any, *, source: str = "spec") -> BenchSpec:
        if not isinstance(data, Mapping):
            raise PluginError(f"{source}: a benchmark spec is a mapping with the keys {list(_SPEC_KEYS[:-1])}")
        problems: list[str] = []
        unknown = sorted(set(data) - set(_SPEC_KEYS))
        if unknown:
            problems.append(f"unknown key(s) {unknown}; allowed: {list(_SPEC_KEYS[:-1])}")
        for key in ("name", "format", "data"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                problems.append(f"{key!r} is required and must be a non-empty string")
        fields: dict[str, Any] = {}

        def attempt(key: str, build: Callable[[], Any]) -> None:
            try:
                fields[key] = build()
            except (PluginError, formats.FormatError) as e:
                problems.extend(getattr(e, "problems", None) or [str(e)])

        if isinstance(data.get("name"), str):
            attempt("name", lambda: check_name(data["name"]))
        if isinstance(data.get("format"), str) and data["format"].strip():
            attempt("options", lambda: formats.validate_options(data["format"], data.get("options")))
        attempt("use", lambda: _check_use(data.get("use", DEFAULT_USE)))
        attempt("roles", lambda: _role_spec(data.get("roles")))
        for key in ("allow_style_references", "index_by_cluster"):
            if not isinstance(data.get(key, False), bool):
                problems.append(f"{key!r} must be true or false")
        for key in ("stratum", "canary"):
            v = data.get(key)
            if v is not None and (not isinstance(v, str) or not v.strip() or "\n" in v):
                problems.append(f"{key!r} must be a non-empty single-line string or null")
        if isinstance(data.get("canary"), str) and len(dedup._SPACE.sub("", data["canary"])) < 12:
            problems.append("'canary' must have at least 12 non-space characters (a short one would match "
                            "ordinary text)")
        if "licence" in data and "license" in data and data["licence"] != data["license"]:
            problems.append("'licence' and 'license' are two spellings of one key: give one")
        for key in ("description", "licence", "license"):
            if not isinstance(data.get(key, ""), str):
                problems.append(f"{key!r} must be a string")
        if problems:
            raise PluginError(f"{source}: invalid benchmark spec\n" + "\n".join(f"  {p}" for p in problems))
        return cls(
            name=fields["name"], format=data["format"], data=data["data"], options=fields["options"],
            use=fields["use"], roles=fields["roles"],
            allow_style_references=data.get("allow_style_references", False), stratum=data.get("stratum"),
            index_by_cluster=data.get("index_by_cluster", False), canary=data.get("canary"),
            description=data.get("description", ""), licence=data.get("licence", data.get("license", "")),
        )

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "format": self.format, "data": self.data, "options": dict(self.options),
                "use": self.use, "roles": self.roles.to_json(),
                "allow_style_references": self.allow_style_references, "stratum": self.stratum,
                "index_by_cluster": self.index_by_cluster, "canary": self.canary,
                "description": self.description, "licence": self.licence}

    def with_overrides(self, *, use: str | None = None, roles: Any = None,
                       allow_style_references: bool | None = None) -> BenchSpec:
        """The spec with the settings a run configuration may override (None keeps the spec's)."""
        out = self
        if use is not None:
            out = _replace(out, use=_check_use(use))
        if roles is not None:
            out = _replace(out, roles=_role_spec(roles))
        if allow_style_references is not None:
            if not isinstance(allow_style_references, bool):
                raise PluginError("allow_style_references must be true or false")
            out = _replace(out, allow_style_references=allow_style_references)
        return out

    def policy(self) -> BenchPolicy:
        return BenchPolicy(self.use, self.roles, self.allow_style_references, self.canary)


@dataclass(frozen=True)
class Registered:
    benchmark: Benchmark
    policy: BenchPolicy
    spec: BenchSpec | None = None  # None: registered from Python
    source: str = ""  # the spec file, the installed directory or the module it came from
    fingerprint: str = ""  # equal fingerprints: registering again is a no-op
    frozen_roles: bool = False  # installed: the roles are fixed by the manifest


_LOCK = threading.RLock()
_USER: dict[str, Registered] = {}
_BUNDLED_USE: dict[str, str] = {}
_MODULES: dict[str, tuple[str, ...]] = {}  # loaded plug-in module -> the names it registered
_ITEM_CACHE: dict[tuple, list[BenchItem]] = {}
_ITEM_CACHE_MAX = 8
_version = 0


def registry_version() -> int:
    """Changes whenever a user benchmark is registered, removed or re-configured (cache key for indexes)."""
    return _version


def _bump() -> None:
    global _version
    _version += 1


def register(benchmark: Benchmark, *, use: str | None = None, roles: Any = None,
             allow_style_references: bool = False, canary: str | None = None, replace: bool = False,
             _spec: BenchSpec | None = None, _source: str = "", _fingerprint: str = "",
             _frozen_roles: bool = False) -> Benchmark:
    """Add a user benchmark to the registry. Returns the benchmark.

    ``roles`` is a ``RoleSpec`` or its mapping (default: steer 0.3 / gate 0.5 / sealed 0.2).
    A name already used by a bundled benchmark is an error, always; a name already used by a
    user benchmark is an error unless ``replace`` is true.
    """
    if not isinstance(benchmark, Benchmark):
        raise PluginError(f"register() takes a rsi.eval.benchmarks.Benchmark, got {type(benchmark).__name__}")
    name = check_name(benchmark.name)
    if not callable(benchmark.load) or not callable(benchmark.score):
        raise PluginError(f"benchmark {name!r}: load and score must be callable")
    pol = BenchPolicy(_check_use(use or DEFAULT_USE), _role_spec(roles), bool(allow_style_references), canary)
    with _LOCK:
        if name in _pkg.BUNDLED:
            raise PluginError(f"benchmark name {name!r} collides with a bundled benchmark; choose another name "
                              f"(bundled: {sorted(_pkg.BUNDLED)})")
        current = _USER.get(name)
        if current is not None and _fingerprint and current.fingerprint == _fingerprint:
            return current.benchmark
        if (current is not None or name in _pkg.BENCHMARKS) and not replace:
            where = f" (from {current.source})" if current is not None and current.source else ""
            raise PluginError(f"benchmark {name!r} is already registered{where}; unregister it first or pass "
                              "replace=True")
        _pkg.BENCHMARKS[name] = benchmark
        base._ROLE_RESOLVERS[name] = functools.partial(role_of, spec=pol.roles)
        _USER[name] = Registered(benchmark, pol, _spec, _source, _fingerprint, _frozen_roles)
        _bump()
    return benchmark


def unregister(name: str) -> None:
    """Remove a user benchmark. Bundled benchmarks cannot be removed."""
    with _LOCK:
        if name in _pkg.BUNDLED:
            raise PluginError(f"{name!r} is a bundled benchmark and cannot be unregistered")
        if name not in _USER:
            raise PluginError(f"no user benchmark named {name!r} is registered")
        del _USER[name]
        _pkg.BENCHMARKS.pop(name, None)
        base._ROLE_RESOLVERS.pop(name, None)
        _bump()


def reset() -> None:
    """Forget every user benchmark, loaded plug-in module and configured use (tests, long-lived processes)."""
    with _LOCK:
        for name in list(_USER):
            unregister(name)
        _MODULES.clear()
        _BUNDLED_USE.clear()
        _ITEM_CACHE.clear()
        _bump()


def is_user(name: str) -> bool:
    return name in _USER


def user_benchmarks() -> list[str]:
    """Names of the registered user benchmarks, in registration order."""
    return list(_USER)


def get(name: str) -> Benchmark:
    """A registered benchmark, bundled or user."""
    try:
        return _pkg.BENCHMARKS[name]
    except KeyError:
        raise PluginError(f"unknown benchmark {name!r}; registered: {sorted(_pkg.BENCHMARKS)}. A user benchmark "
                          "is registered by plugins.load_configured / register_installed / register_spec") from None


def registered(name: str) -> Registered:
    if name not in _USER:
        raise PluginError(f"no user benchmark named {name!r} is registered")
    return _USER[name]


def policy(name: str) -> BenchPolicy:
    """The policy of a registered benchmark. A bundled one is a veto by default and has no steer role."""
    if name in _USER:
        return _USER[name].policy
    if name in _pkg.BUNDLED:
        return BenchPolicy(use=_BUNDLED_USE.get(name, DEFAULT_USE), roles=None)
    raise PluginError(f"unknown benchmark {name!r}; registered: {sorted(_pkg.BENCHMARKS)}")


def set_policy(name: str, *, use: str | None = None, roles: Any = None,
               allow_style_references: bool | None = None) -> BenchPolicy:
    """Change the policy of a registered benchmark (None keeps a setting).

    A bundled benchmark only has a ``use``. The roles of an installed benchmark are frozen:
    giving different ones is an error (the same ones are accepted). The roles of a benchmark
    registered from a spec file are changed where it is registered (``register_spec(path,
    roles=...)``), because its loader checks its items against them.
    """
    with _LOCK:
        if name in _pkg.BUNDLED:
            if roles is not None or allow_style_references:
                raise PluginError(f"{name!r} is a bundled benchmark: it has gate / sealed halves and no steer "
                                  "role, so only 'use' can be configured")
            if use is not None and _BUNDLED_USE.get(name, DEFAULT_USE) != _check_use(use):
                _BUNDLED_USE[name] = use
                _bump()
            return policy(name)
        reg = registered(name)
        pol = reg.policy
        if use is not None:
            pol = _replace(pol, use=_check_use(use))
        if allow_style_references is not None:
            if not isinstance(allow_style_references, bool):
                raise PluginError("allow_style_references must be true or false")
            pol = _replace(pol, allow_style_references=allow_style_references)
        if roles is not None:
            new_roles = _role_spec(roles)
            if reg.frozen_roles and new_roles != pol.roles:
                raise PluginError(_frozen_message(name, pol.roles, new_roles))
            if reg.spec is not None and new_roles != pol.roles:
                raise PluginError(f"benchmark {name!r} was registered from {reg.source}: give its roles there "
                                  "(register_spec(path, roles=...), or 'roles' next to 'spec' in the configuration)")
            pol = _replace(pol, roles=new_roles)
        if pol != reg.policy:
            spec = None if reg.spec is None else _replace(reg.spec, use=pol.use, roles=pol.roles,
                                                         allow_style_references=pol.allow_style_references)
            _USER[name] = _replace(reg, policy=pol, spec=spec)
            base._ROLE_RESOLVERS[name] = functools.partial(role_of, spec=pol.roles)
            _bump()
        return pol


def _frozen_message(name: str, old: RoleSpec | None, new: RoleSpec) -> str:
    return (f"benchmark {name!r}: its roles are frozen at {None if old is None else old.to_json()} and "
            f"{new.to_json()} was asked for. Changing them would move items between steer, gate and sealed "
            "(a sealed item could start steering the curriculum); install the data under a new name instead")


def load_items(name: str, root: str | os.PathLike[str] | None = None, *, role: str | None = None
               ) -> list[BenchItem]:
    """The items of a registered benchmark, optionally of one role, after checking the role split.

    For a bundled benchmark the roles are its halves (``gate`` / ``sealed``; no item is ``steer``).
    Raises ``FileNotFoundError`` when the data is not on disk.
    """
    if role is not None and role not in ROLES:
        raise PluginError(f"role must be one of {ROLES}, got {role!r}")
    items = get(name).load(root)
    pol = policy(name)
    if pol.roles is not None:
        try:
            assign(items, pol.roles)
        except RoleError as e:
            raise PluginError(f"benchmark {name!r}: {e}") from None
    return items if role is None else [it for it in items if it.role == role]


# --- declarative benchmarks --------------------------------------------------------

def load_spec(path: str | os.PathLike[str]) -> BenchSpec:
    """Read and validate a spec file (``.yaml`` / ``.yml`` / ``.json``)."""
    p = os.fspath(path)
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f) if p.lower().endswith(".json") else yaml.safe_load(f)
    except OSError as e:
        raise PluginError(f"{p}: cannot read the spec file ({e.strerror or e})") from None
    except (ValueError, yaml.YAMLError) as e:
        raise PluginError(f"{p}: not valid {'JSON' if p.lower().endswith('.json') else 'YAML'} ({e})") from None
    return BenchSpec.from_mapping(data, source=p)


def data_path(spec: BenchSpec, spec_path: str | os.PathLike[str]) -> str:
    """The spec's data file: absolute as written, else relative to the directory of the spec file."""
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(os.fspath(spec_path))), spec.data))


def _load_cached(spec: BenchSpec, path: str, seed: int | None, verify: Callable[[str], None] | None
                 ) -> list[BenchItem]:
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size, seed, content_hash(spec.to_json()))
    with _LOCK:
        hit = _ITEM_CACHE.get(key)
    if hit is None:
        if verify is not None:
            verify(path)
        hit = formats.load_file(spec.name, spec.format, path, spec.options, seed=seed)
        try:
            assign(hit, spec.roles)
        except RoleError as e:
            raise PluginError(f"benchmark {spec.name!r}: {e}") from None
        with _LOCK:
            while len(_ITEM_CACHE) >= _ITEM_CACHE_MAX:
                _ITEM_CACHE.pop(next(iter(_ITEM_CACHE)))
            _ITEM_CACHE[key] = hit
    return list(hit)


def benchmark_from_spec(spec: BenchSpec, locate: Callable[[str | os.PathLike[str] | None], str],
                        verify: Callable[[str], None] | None = None) -> Benchmark:
    """The ``Benchmark`` of a spec. ``locate(root)`` gives the data file for a bench root (or None)."""
    fmt = formats.get_format(spec.format)

    def load(root: str | os.PathLike[str] | None = None, *, seed: int | None = None) -> list[BenchItem]:
        path = locate(root)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} is missing: the data of benchmark {spec.name!r} is not there")
        return _load_cached(spec, path, seed, verify)

    return Benchmark(spec.name, f"{USER_DIR}/{spec.name}", load, fmt.score, uses_sandbox=fmt.uses_sandbox,
                     stratum=spec.stratum, index_by_cluster=spec.index_by_cluster)


def register_spec(path: str | os.PathLike[str], *, use: str | None = None, roles: Any = None,
                  allow_style_references: bool | None = None, replace: bool = False) -> Benchmark:
    """Register the benchmark of a spec file, reading its data file in place (nothing is copied).

    The keyword arguments override the spec's settings. Registering the same spec with the
    same settings again is a no-op.
    """
    spec = load_spec(path).with_overrides(use=use, roles=roles, allow_style_references=allow_style_references)
    source = os.path.abspath(os.fspath(path))
    data = data_path(spec, source)
    fingerprint = content_hash({"spec": spec.to_json(), "data": data, "kind": "spec"})
    return register(benchmark_from_spec(spec, lambda root: data), use=spec.use, roles=spec.roles,
                    allow_style_references=spec.allow_style_references, canary=spec.canary, replace=replace,
                    _spec=spec, _source=source, _fingerprint=fingerprint)


# --- installed benchmarks ------------------------------------------------------------

def user_dir(name: str, root: str | os.PathLike[str] | None = None) -> str:
    return os.path.join(bench_root(root), USER_DIR, check_name(name))


def index_path(name: str, root: str | os.PathLike[str] | None = None) -> str:
    return os.path.join(bench_root(root), INDEX_DIR, f"{check_name(name)}.idx")


def read_manifest(name: str, root: str | os.PathLike[str] | None = None) -> dict[str, Any] | None:
    path = os.path.join(user_dir(name, root), MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_installed(root: str | os.PathLike[str] | None = None) -> list[str]:
    """Names of the user benchmarks installed under the bench root."""
    top = os.path.join(bench_root(root), USER_DIR)
    try:
        names = sorted(os.listdir(top))
    except (FileNotFoundError, NotADirectoryError):
        return []
    return [n for n in names if _NAME.match(n) and os.path.isfile(os.path.join(top, n, MANIFEST))]


def installed_spec(name: str, root: str | os.PathLike[str] | None = None) -> BenchSpec:
    path = os.path.join(user_dir(name, root), SPEC_FILE)
    if not os.path.isfile(path):
        raise PluginError(f"benchmark {name!r} is not installed under {bench_root(root)} ({path} is missing). "
                          f"Install it with: python scripts/add_benchmark.py <spec file>; installed: "
                          f"{list_installed(root) or 'none'}")
    spec = load_spec(path)
    if spec.name != name:
        raise PluginError(f"{path}: the spec is for {spec.name!r}, not {name!r}")
    return spec


def _verify_installed(path: str) -> None:
    """The data file must be the one the manifest recorded: roles and results depend on its bytes."""
    man_path = os.path.join(os.path.dirname(path), MANIFEST)
    try:
        with open(man_path, encoding="utf-8") as f:
            files = {e["path"]: e["sha256"] for e in json.load(f).get("files", [])}
    except (OSError, ValueError, KeyError, TypeError):
        raise PluginError(f"{man_path}: missing or unreadable manifest; re-install the benchmark with "
                          "scripts/add_benchmark.py") from None
    name = os.path.basename(path)
    if files.get(name) != sha256_file(path):
        raise PluginError(f"{path}: the file is not the one recorded in {MANIFEST} (changed after it was "
                          "installed); re-install the benchmark with scripts/add_benchmark.py --update")


def register_installed(name: str, root: str | os.PathLike[str] | None = None, *, use: str | None = None,
                       roles: Any = None, allow_style_references: bool | None = None, replace: bool = False
                       ) -> Benchmark:
    """Register a benchmark that ``scripts/add_benchmark.py`` installed, by name.

    ``use`` and ``allow_style_references`` override the installed spec. ``roles`` may only
    repeat the installed ones: they are frozen. The benchmark's ``load(root)`` reads the copy
    under ``root`` when one is given (e.g. the evaluation box's private copy), else the copy
    it was registered from.
    """
    spec = installed_spec(name, root)
    if roles is not None and _role_spec(roles) != spec.roles:
        raise PluginError(_frozen_message(name, spec.roles, _role_spec(roles)))
    spec = spec.with_overrides(use=use, allow_style_references=allow_style_references)
    top = bench_root(root)

    def locate(at: str | os.PathLike[str] | None) -> str:
        return os.path.join(bench_root(at) if at else top, USER_DIR, name, DATA_FILE)

    fingerprint = content_hash({"spec": spec.to_json(), "root": os.path.abspath(top), "kind": "installed"})
    return register(benchmark_from_spec(spec, locate, _verify_installed), use=spec.use, roles=spec.roles,
                    allow_style_references=spec.allow_style_references, canary=spec.canary, replace=replace,
                    _spec=spec, _source=user_dir(name, root), _fingerprint=fingerprint, _frozen_roles=True)


def load_installed(root: str | os.PathLike[str] | None = None, names: Sequence[str] | None = None) -> list[str]:
    """Register installed benchmarks by name (default: every one under the bench root). Returns the names."""
    out = list(names) if names is not None else list_installed(root)
    for name in out:
        register_installed(name, root)
    return out


def summarize(items: Sequence[BenchItem], roles: RoleSpec) -> dict[str, Any]:
    """Counts of a benchmark's items: totals, per role, per category and per difficulty. No item content."""
    by_role = assign(items, roles)
    return {
        "items": len(items), "clusters": len({it.cluster for it in items}), "roles": role_counts(items, roles),
        "categories": dict(sorted(Counter(str(it.meta.get("category", "")) or "(none)" for it in items).items())),
        "difficulties": dict(sorted(Counter(str(it.meta.get("difficulty", "")) or "(none)"
                                            for it in items).items())),
        "categories_by_role": {
            role: dict(sorted(Counter(str(it.meta.get("category", "")) or "(none)" for it in items
                                      if by_role[it.item_id] == role).items()))
            for role in ROLES},
    }


def near_docs(items: Sequence[BenchItem], index_by_cluster: bool = False) -> list[tuple[str, str]]:
    """(document id, problem statement) pairs for the near-duplicate index: per item, or per cluster."""
    if not index_by_cluster:
        return [(it.item_id, it.source_text) for it in items]
    merged: dict[str, list[str]] = {}
    for it in items:
        merged.setdefault(f"{it.benchmark}/{it.cluster}", []).append(it.source_text)
    return [(key, "\n\n".join(dict.fromkeys(texts))) for key, texts in merged.items()]


def near_index(items: Sequence[BenchItem], index_by_cluster: bool = False) -> dedup.PublicIndex:
    """The near-duplicate index of some items: hashes of their problem statements, never text."""
    return dedup.PublicIndex.build(near_docs(items, index_by_cluster))


def index_meta_path(name: str, root: str | os.PathLike[str] | None = None) -> str:
    return os.path.join(bench_root(root), INDEX_DIR, f"{check_name(name)}.json")


def _write(path: str, data: bytes, mode: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb", closefd=False) as f:
            f.write(data)
            f.flush()
            os.fsync(fd)
    finally:
        os.close(fd)


def check_update(spec: BenchSpec, new_roles: Mapping[str, str], root: str | os.PathLike[str] | None = None, *,
                 update: bool = True) -> dict[str, int] | None:
    """Whether ``spec`` with the role assignment ``new_roles`` may replace the installed benchmark of that name.

    None when nothing is installed; else the numbers of items kept, added and removed. Raises
    ``PluginError`` when the roles differ from the installed (frozen) ones, when an item that
    stays would change its role, or when ``update`` is false.
    """
    top = bench_root(root)
    dest = user_dir(spec.name, top)
    if read_manifest(spec.name, top) is None:
        return None
    if not update:
        raise PluginError(f"benchmark {spec.name!r} is already installed in {dest}; pass --update "
                          "(update=True) to replace it, or install under another name")
    old_spec = installed_spec(spec.name, top)
    if old_spec.roles != spec.roles:
        raise PluginError(_frozen_message(spec.name, old_spec.roles, spec.roles))
    old_items = formats.load_file(old_spec.name, old_spec.format, os.path.join(dest, DATA_FILE), old_spec.options)
    old_roles = assign(old_items, old_spec.roles)
    changed = moved(old_roles, new_roles)
    if changed:
        raise PluginError(f"benchmark {spec.name!r}: the update would move {len(changed)} item(s) to another "
                          f"role (their cluster or release_date changed), e.g. {list(changed)[:5]}; an item "
                          "must keep its role for as long as the benchmark exists")
    return {"items": len(old_items), "kept": len(old_roles.keys() & new_roles.keys()),
            "added": len(new_roles.keys() - old_roles.keys()),
            "removed": len(old_roles.keys() - new_roles.keys())}


def install(spec: BenchSpec, data: str | os.PathLike[str], root: str | os.PathLike[str] | None = None, *,
            update: bool = False, private: bool = False, source: str | None = None) -> dict[str, Any]:
    """Validate a benchmark and write it to ``<bench root>/user/<name>/``. Returns the manifest.

    Written: ``items.jsonl`` (the data file, byte for byte), ``spec.json``, ``manifest.json``
    (sha256 of both, counts per role and category, the frozen roles) and, outside the
    directory, ``<bench root>/user_index/<name>.idx`` (+ ``<name>.json`` with the canary as keyed
    hashes, ``canary_hashes``): the hashed near-duplicate index that the training side reads to
    filter its own tasks, and which holds no text.

    An installed benchmark is replaced only with ``update``, and only if that moves no item to
    another role: the roles must be the installed ones, and an item that stays must keep its
    cluster and release date. ``private`` makes the directory readable by its owner only
    (mode 0700; the index stays readable).
    """
    data = os.fspath(data)
    items = formats.load_file(spec.name, spec.format, data, spec.options)
    try:
        new_roles = assign(items, spec.roles)
    except RoleError as e:
        raise PluginError(f"benchmark {spec.name!r}: {e}") from None
    top = bench_root(root)
    dest = user_dir(spec.name, top)
    if spec.name in _pkg.BUNDLED:
        raise PluginError(f"benchmark name {spec.name!r} collides with a bundled benchmark; choose another name")
    replaced = check_update(spec, new_roles, top, update=update)
    dir_mode, file_mode = (0o700, 0o600) if private else (0o755, 0o644)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f"{dest}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    os.mkdir(tmp, dir_mode)
    os.chmod(tmp, dir_mode)
    try:
        with open(data, "rb") as f:
            _write(os.path.join(tmp, DATA_FILE), f.read(), file_mode)
        stored = _replace(spec, data=DATA_FILE)
        _write(os.path.join(tmp, SPEC_FILE), (json.dumps(stored.to_json(), indent=1, sort_keys=True) + "\n").encode(),
               file_mode)
        idx_path = index_path(spec.name, top)
        os.makedirs(os.path.dirname(idx_path), exist_ok=True)
        near_index(items, spec.index_by_cluster).save(idx_path)
        os.chmod(idx_path, 0o644)
        # the canary as keyed hashes under the index directory's key (no text the training side could read)
        sealed = dedup.CanarySet(dedup.filter_key(os.path.dirname(os.path.abspath(idx_path)), create=True))
        if spec.canary:
            sealed.add(spec.canary)
        _write(index_meta_path(spec.name, top),
               (json.dumps({"name": spec.name, "canary_hashes": sealed.entries()}, sort_keys=True) + "\n").encode(),
               0o644)
        manifest = {
            "name": spec.name, "status": "installed", "format": spec.format, "use": spec.use,
            "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "private": private,
            "spec": stored.to_json(), "roles": spec.roles.to_json(), "counts": summarize(items, spec.roles),
            "files": [{"path": rel, "sha256": sha256_file(os.path.join(tmp, rel)),
                       "bytes": os.path.getsize(os.path.join(tmp, rel))} for rel in (DATA_FILE, SPEC_FILE)],
            "near_index": {"path": os.path.relpath(idx_path, top), "sha256": sha256_file(idx_path),
                           "documents": len({it.cluster for it in items}) if spec.index_by_cluster else len(items)},
            "source": {"spec": source, "data": os.path.abspath(data)}, "replaced": replaced,
        }
        _write(os.path.join(tmp, MANIFEST), (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode(),
               file_mode)
        old = f"{dest}.old-{os.getpid()}"
        if os.path.isdir(dest):
            os.rename(dest, old)
        os.rename(tmp, dest)
        shutil.rmtree(old, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    with _LOCK:
        _ITEM_CACHE.clear()
    return manifest


# --- Python plug-ins -------------------------------------------------------------------

def _is_path(ref: str) -> bool:
    return ref.endswith(".py") or os.sep in ref or os.path.exists(ref)


def load_module(ref: str, *, base_dir: str | os.PathLike[str] | None = None) -> tuple[str, ...]:
    """Import a plug-in module that calls ``register``: a ``.py`` file or a dotted module name.

    Returns the benchmark names it registered. Loading the same module again is a no-op as
    long as its benchmarks are still registered.
    """
    if not isinstance(ref, str) or not ref.strip():
        raise PluginError(f"a plug-in is a .py path or a dotted module name, got {ref!r}")
    ref = ref.strip()
    is_file = _is_path(ref) or (base_dir is not None and os.path.exists(os.path.join(base_dir, ref)))
    key = os.path.abspath(os.path.join(base_dir, ref) if base_dir is not None else ref) if is_file else ref
    with _LOCK:
        done = _MODULES.get(key)
        if done is not None and all(n in _USER for n in done):
            return done
        before = set(_USER)
        try:
            if is_file:
                if not os.path.isfile(key):
                    raise PluginError(f"plug-in {key}: no such file")
                mod_name = "rsi_user_benchmark_" + hashlib.sha256(key.encode()).hexdigest()[:12]
                spec = importlib.util.spec_from_file_location(mod_name, key)
                if spec is None or spec.loader is None:
                    raise PluginError(f"plug-in {key}: not an importable Python file")
                module = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = module
                try:
                    spec.loader.exec_module(module)
                except BaseException:
                    sys.modules.pop(mod_name, None)
                    raise
            elif key in sys.modules and done is None:
                # Imported by someone else before: what it registered then is in the registry now.
                names = tuple(n for n, reg in _USER.items()
                              if getattr(reg.benchmark.load, "__module__", None) == key)
                if not names:
                    raise PluginError(f"plug-in {key} is imported but none of its benchmarks is registered")
                _MODULES[key] = names
                return names
            elif key in sys.modules:
                importlib.reload(sys.modules[key])
            else:
                importlib.import_module(key)
        except PluginError:
            raise
        except Exception as e:  # whatever the owner's module raises, name the module
            raise PluginError(f"plug-in {key}: {type(e).__name__}: {e}") from e
        names = tuple(n for n in _USER if n not in before)
        if not names:
            raise PluginError(f"plug-in {key} registered no benchmark: it must call "
                              "rsi.eval.benchmarks.register(Benchmark(...)) when it is imported")
        for n in names:
            if not _USER[n].source:
                _USER[n] = _replace(_USER[n], source=key)
        _MODULES[key] = names
        return names


def load_plugin(ref: str, *, base_dir: str | os.PathLike[str] | None = None,
                root: str | os.PathLike[str] | None = None) -> tuple[str, ...]:
    """A plug-in entry: a spec file (``.yaml`` / ``.yml`` / ``.json``), the name of a benchmark installed
    under the bench root, or a Python module (a ``.py`` path or a dotted name)."""
    if isinstance(ref, str) and _NAME.match(ref.strip()) and os.path.isfile(
            os.path.join(bench_root(root), USER_DIR, ref.strip(), SPEC_FILE)):
        name = ref.strip()
        with _LOCK:
            reg = _USER.get(name)
            if reg is None or not reg.frozen_roles or reg.source != user_dir(name, root):
                register_installed(name, root)  # else: registered from there already; its policy may have changed
        return (name,)
    if isinstance(ref, str) and ref.strip().lower().endswith((".yaml", ".yml", ".json")):
        path = os.path.abspath(ref.strip() if base_dir is None else os.path.join(base_dir, ref.strip()))
        with _LOCK:
            done = _MODULES.get(path)
            if done is None or not all(n in _USER for n in done):
                done = _MODULES[path] = (register_spec(path).name,)
            return done
    return load_module(ref, base_dir=base_dir)


def load_env(environ: Mapping[str, str] | None = None, *, root: str | os.PathLike[str] | None = None) -> list[str]:
    """Load the plug-ins named in ``RSI_BENCHMARK_PLUGINS`` (separated by ``:`` or ``,``): spec files,
    Python modules, or names of benchmarks installed under the bench root (``root``, else the default)."""
    raw = (os.environ if environ is None else environ).get(ENV_VAR, "")
    names: list[str] = []
    for ref in re.split(f"[,{re.escape(os.pathsep)}]", raw):
        if ref.strip():
            try:
                names += load_plugin(ref, root=root)
            except PluginError as e:
                raise PluginError(f"{ENV_VAR}: {e}") from e
    return names


# --- run configuration -------------------------------------------------------------------

def load_configured(entries: Sequence[Mapping[str, Any]] | None = None, *, plugin_modules: Sequence[str] = (),
                    root: str | os.PathLike[str] | None = None, base_dir: str | os.PathLike[str] | None = None,
                    env: bool = True) -> list[str]:
    """Register everything a run configuration names. Returns the configured benchmark names, in order.

    ``entries`` is the ``benchmarks`` list of the configuration, each entry a mapping

        name                    (required) a benchmark installed by scripts/add_benchmark.py, registered by a
                                plug-in module, or bundled
        spec                    a spec file to load in place instead of the installed copy
        use                     main | veto | report
        roles                   {steer, gate, sealed, after, after_role}; frozen once installed
        allow_style_references  true | false

    ``plugin_modules`` is its ``benchmark_plugins`` list (``.py`` paths, dotted modules or spec
    files); with ``env`` the ``RSI_BENCHMARK_PLUGINS`` entries are loaded first. Relative
    paths are relative to ``base_dir`` (the directory of the configuration file). Calling this
    again with the same configuration changes nothing.
    """
    if env:
        load_env(root=root)
    for ref in plugin_modules:
        load_plugin(ref, base_dir=base_dir, root=root)
    names: list[str] = []
    for k, entry in enumerate(entries or ()):
        where = f"benchmarks[{k}]"
        if not isinstance(entry, Mapping):
            raise PluginError(f"{where}: an entry is a mapping with the keys {list(_ENTRY_KEYS)}")
        unknown = sorted(set(entry) - set(_ENTRY_KEYS))
        if unknown:
            raise PluginError(f"{where}: unknown key(s) {unknown}; allowed: {list(_ENTRY_KEYS)}")
        if not isinstance(entry.get("name"), str):
            raise PluginError(f"{where}: 'name' is required")
        name = entry["name"]
        if name in names:
            raise PluginError(f"{where}: benchmark {name!r} is listed twice")
        settings = {"use": entry.get("use"), "roles": entry.get("roles"),
                    "allow_style_references": entry.get("allow_style_references")}
        try:
            if entry.get("spec") is not None:
                path = os.fspath(entry["spec"])
                path = path if base_dir is None else os.path.join(base_dir, path)
                declared = load_spec(path).name
                if declared != name:
                    raise PluginError(f"the spec file {path} is for {declared!r}")
                register_spec(path, **settings, replace=True)
            elif name in _pkg.BUNDLED or (name in _USER and _USER[name].spec is None):
                set_policy(name, **settings)  # bundled, or registered by a Python plug-in
            elif name in _USER and not _USER[name].frozen_roles:
                register_spec(_USER[name].source, **settings, replace=True)  # a spec file among the plug-ins
            else:
                register_installed(check_name(name), root, **settings, replace=True)
        except PluginError as e:
            raise PluginError(f"{where} ({name}): {e}") from e
        names.append(name)
    return names
