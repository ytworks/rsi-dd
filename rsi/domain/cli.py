"""``rsi domain check | show | import`` (docs/DOMAINS.md). Nothing here uses a GPU or a model.

    rsi domain check ID|PATH [--json] [--no-registries]
        Load the profile and list every problem (unknown scorer / family / tool, inconsistent splits,
        missing files, invalid JSON Schema ...). Exit 0 when it can be used, 1 otherwise.
    rsi domain show ID|PATH [--json] [--data-root D]
        The profile (identity, skills, sources with version / licence / roles) and, when its data was
        imported, the current data version with counts per role.
    rsi domain import ID|PATH [--data-root D] [--config C] [--to-box | --local] [--force]
        Read the sources, split them by group, write the training side under
        <data root>/domains/<id>/<data version>/ and hand the evaluation package (gate, sealed) on:
        --to-box writes it as a tar to stdout for the eval box,
            rsi domain import ID --to-box | <evalbox> python -m rsi.eval.isolation import-domain
        --local keeps it in <data root>/domain_eval/<id>/<version>/ (owner only, not isolated).
        Without either, the run configuration decides: eval.isolation.enabled requires --to-box.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

from rsi.domain.profile import DomainError, check_profile, load_profile


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rsi domain", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="action", required=True)
    sp = sub.add_parser("check", help="list the problems of a profile (before any GPU is used)")
    sp.add_argument("profile")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--no-registries", action="store_true",
                    help="skip the scorer / family / tool lookups (data checks only)")
    sp = sub.add_parser("show", help="the profile and its current imported data")
    sp.add_argument("profile")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--data-root", default=None)
    sp.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    sp = sub.add_parser("import", help="split and import the profile's data")
    sp.add_argument("profile")
    sp.add_argument("--data-root", default=None)
    sp.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    where = sp.add_mutually_exclusive_group()
    where.add_argument("--to-box", action="store_true",
                       help="write the evaluation package as a tar to stdout, for rsi.eval.isolation import-domain")
    where.add_argument("--local", action="store_true",
                       help="keep the evaluation package in <data root>/domain_eval (owner only; not isolated)")
    sp.add_argument("--force", action="store_true",
                    help="accept an import that moves evaluation items into training-side roles")
    return p


def _config(args: Any) -> tuple[Any, str | None]:
    """(the run configuration or None, why it could not be loaded)."""
    from rsi.orchestrator.config import ConfigError, load_config

    try:
        return load_config(args.config, args.data_root)[0], None
    except (ConfigError, OSError) as e:
        return None, str(e)


def _data_root(args: Any, cfg: Any) -> str:
    from rsi.store.artifacts import data_root

    return str(cfg.root() if cfg is not None else data_root(args.data_root))


def _describe(profile: Any) -> dict[str, Any]:
    return {
        **profile.identity(), "title": profile.title, "purpose": profile.purpose, "language": profile.language,
        "file": str(profile.path), "dir": str(profile.dir), "scorer": profile.scorer,
        "families": dict(profile.families), "tools": list(profile.tools),
        "io": profile.io.model_dump(mode="json"),
        "skills": [s.model_dump(mode="json") for s in profile.skills],
        "sources": [{k: v for k, v in s.model_dump(mode="json").items() if k != "canary"} for s in profile.sources],
        "splits": profile.splits.model_dump(mode="json"), "required": profile.required.model_dump(mode="json"),
        "retain": [r.model_dump(mode="json") for r in profile.retain], "protect_steer": profile.protect_steer,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        profile = load_profile(args.profile)
        if args.action == "check":
            problems = check_profile(profile, registries=not args.no_registries)
            if args.json:
                print(json.dumps({**profile.identity(), "problems": problems}, ensure_ascii=False, indent=1))
            elif problems:
                print(f"domain {profile.id}: {len(problems)} problem(s)", file=sys.stderr)
                for p in problems:
                    print(f"  {p}", file=sys.stderr)
            else:
                print(f"domain {profile.id} v{profile.version} ({profile.profile_hash[:16]}): ok")
            return 1 if problems else 0
        from rsi.domain import data

        cfg, why = _config(args)
        root = _data_root(args, cfg)
        if args.action == "show":
            out = _describe(profile)
            dv = data.current_data_version(profile.id, root)
            out["data"] = data.summary(data.load_manifest(profile, root, dv)) if dv else None
            if args.json:
                print(json.dumps(out, ensure_ascii=False, indent=1))
            else:
                print(f"{out['id']} v{out['version']} {out['profile_hash'][:16]}  {out['title']}")
                print(f"  {out['purpose']}")
                print(f"  language {out['language']}, scorer {out['scorer']}, families {out['families']}, "
                      f"tools {out['tools'] or 'none'}")
                for s in out["skills"]:
                    print(f"  skill {s['id']}{' (important)' if s['important'] else ''}: {s['description']}")
                for s in out["sources"]:
                    print(f"  source {s['id']} ({s['kind']}, {s['version']}, {s['license']}): roles "
                          f"{', '.join(s['roles'])}{'' if s['trainable'] else ', not trainable'}")
                d = out["data"]
                print(f"  data: {'not imported' if d is None else d['data_version'] + ' ' + json.dumps(d['items'])}")
            return 0
        isolated = bool(cfg is not None and cfg.eval.isolation.enabled)
        if args.to_box:
            if sys.stdout.isatty():
                print("rsi domain import --to-box writes the evaluation package to stdout: pipe it into the eval "
                      "box (python -m rsi.eval.isolation import-domain), not to a terminal", file=sys.stderr)
                return 1
            sink: Any = data.TarEvalSink(sys.stdout.buffer)
        elif args.local or (cfg is not None and not isolated):
            sink = data.LocalEvalSink(root)
        else:
            reason = (f"eval.isolation is enabled in {args.config}" if isolated
                      else f"the run configuration does not load ({why})")
            print(f"rsi domain import: {reason}; pass --to-box and pipe the evaluation package into the eval box "
                  f"(rsi domain import {args.profile} --to-box | <evalbox> python -m rsi.eval.isolation "
                  "import-domain), or --local to keep it outside the box knowingly", file=sys.stderr)
            return 1
        manifest = data.import_domain(profile, root, eval_sink=sink, force=args.force)
        report = json.dumps(data.summary(manifest), ensure_ascii=False, indent=1)
        print(report, file=sys.stderr if args.to_box else sys.stdout)
        if sink.location == "local":
            print("rsi domain import: the evaluation package is NOT isolated (readable by this uid); with an eval "
                  "box use --to-box", file=sys.stderr)
        return 0
    except DomainError as e:
        print(f"rsi domain: {e}", file=sys.stderr)
        return 1
