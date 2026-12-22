"""Write a run configuration derived from a base config with overrides.

    python -m rsi.pipeline.runconfig --base configs/base.yaml --out DIR \
        --set gate.items_per_domain=60 --set strategy.curriculum.n_tasks=200

Keys are dotted paths; a key starting with `strategy.` goes to the strategy file, the rest
to the base config. Values are parsed as YAML (`[4, 8]`, `0.5`, `null`). The output
(DIR/base.yaml and DIR/strategy.yaml) is a pure function of the inputs and is only
rewritten when its content changes, so calling this again with the same arguments is a
no-op. Prints the path of the derived base config.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from rsi.orchestrator.config import _absolute_benchmark_paths, load_config


def _set(tree: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        nxt = tree.get(k)
        if not isinstance(nxt, dict):
            nxt = tree[k] = {}
        tree = nxt
    tree[keys[-1]] = value


def _write_if_changed(path: Path, text: str) -> None:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def derive(base: Path, out: Path, overrides: list[str]) -> Path:
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    strategy = yaml.safe_load((base.parent / cfg["strategy"]).read_text(encoding="utf-8"))
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        value = yaml.safe_load(raw)
        if key.startswith("strategy."):
            _set(strategy, key[len("strategy."):], value)
        else:
            _set(cfg, key, value)
    cfg["strategy"] = "strategy.yaml"
    # the derived file lives in another directory: relative benchmark spec / plugin paths would
    # then point elsewhere, so resolve them against the directory of the base config first
    _absolute_benchmark_paths(cfg, base.parent)
    out.mkdir(parents=True, exist_ok=True)
    _write_if_changed(out / "strategy.yaml", yaml.safe_dump(strategy, sort_keys=True))
    _write_if_changed(out / "base.yaml", yaml.safe_dump(cfg, sort_keys=True))
    load_config(out / "base.yaml")  # reject unknown keys and bad values now, not in the middle of a run
    return out / "base.yaml"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.runconfig", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="configs/base.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    print(derive(Path(a.base), Path(a.out), a.overrides))
    return 0


if __name__ == "__main__":
    sys.exit(main())
