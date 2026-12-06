"""What a domain profile may name: registered scorers, task families and tools.

``ensure_loaded`` imports the modules that register implementations, once per process:

- ``BUILTIN_MODULES``: the domain scorers / tools / families bundled with the package (their
  implementing modules add themselves here);
- ``$RSI_DOMAIN_PLUGINS``: the operator's modules (``:`` or ``,`` separated dotted names or ``.py``
  paths), the same convention as ``RSI_BENCHMARK_PLUGINS``.

Task families live in ``rsi.curriculum.registry.FAMILIES`` (a domain family registers there like
the existing ones); scorers in ``rsi.domain.scorers.SCORERS``; tools in ``rsi.domain.tools.TOOLS``.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import re
import sys
import threading

__all__ = ["BUILTIN_MODULES", "ENV_VAR", "RegistryError", "ensure_loaded", "families", "scorers", "tools"]

ENV_VAR = "RSI_DOMAIN_PLUGINS"
# the bundled scorers (doc_grounded, struct_schema) and families (doc_qa, struct_transform; the latter
# also registers the struct_convert tools)
BUILTIN_MODULES: tuple[str, ...] = ("rsi.domain.scorers", "rsi.curriculum.registry")

_LOCK = threading.RLock()
_LOADED: set[str] = set()


class RegistryError(ValueError):
    pass


def _import(ref: str) -> None:
    if ref.endswith(".py") or os.sep in ref:
        path = os.path.abspath(ref)
        if not os.path.isfile(path):
            raise RegistryError(f"{ENV_VAR}: no such file {path}")
        name = "rsi_domain_plugin_" + hashlib.sha256(path.encode()).hexdigest()[:12]
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RegistryError(f"{ENV_VAR}: {path} is not an importable Python file")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    else:
        importlib.import_module(ref)


def ensure_loaded(extra: tuple[str, ...] = ()) -> None:
    """Import the bundled and the operator's registering modules (each once)."""
    refs = list(BUILTIN_MODULES) + [r.strip() for r in re.split(r"[,:]", os.environ.get(ENV_VAR, "")) if r.strip()]
    refs += list(extra)
    with _LOCK:
        for ref in refs:
            if ref in _LOADED:
                continue
            try:
                _import(ref)
            except RegistryError:
                raise
            except Exception as e:  # the operator's module: name it
                raise RegistryError(f"domain plug-in {ref}: {type(e).__name__}: {e}") from e
            _LOADED.add(ref)


def scorers() -> dict:
    from rsi.domain.scorers import SCORERS

    ensure_loaded()
    return dict(SCORERS)


def families() -> dict:
    from rsi.curriculum.registry import FAMILIES

    ensure_loaded()
    return dict(FAMILIES)


def tools() -> dict:
    from rsi.domain.tools import TOOLS

    ensure_loaded()
    return dict(TOOLS)
