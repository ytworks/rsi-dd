"""Validate your own benchmark and install it under the data root, so that it can be used by name.

    python scripts/add_benchmark.py my_bench.yaml --check-only     # validate and show, write nothing
    python scripts/add_benchmark.py my_bench.yaml                  # install to <bench root>/user/<name>/
    python scripts/add_benchmark.py my_bench.yaml --update         # replace an installed one (roles stay frozen)

The spec file (YAML or JSON) names the benchmark, one of the no-code formats (exact,
multiple_choice, code_tests, sympy) and a JSON-lines data file; docs/BENCHMARKS.md has an
example of each. The script

1. validates the spec and every record of the data file (all problems are listed, by line);
2. shows the role split (steer / gate / sealed, by hashed cluster), the categories, what the
   gate role can detect, and a few parsed items of the steer role (no answers);
3. scores each item's own answer with its scorer (for code_tests: the optional reference
   `solution`, in the sandbox), which catches a wrong answer format or broken tests;
4. unless --check-only, writes the data file, the normalised spec and a manifest (sha256,
   counts, the frozen roles) to <bench root>/user/<name>/ and the hashed near-duplicate index
   to <bench root>/user_index/<name>.idx.

No model is called. Exit status 0: valid (and installed); 2: something is wrong (see stderr).
The last line of stdout is a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from rsi.eval.benchmarks import BUNDLED, formats, plugins, target
from rsi.eval.benchmarks.base import ROLES, bench_root
from rsi.eval.benchmarks.roles import RoleError, assign

SANDBOX_SELF_CHECK_LIMIT = 20
PREVIEW_CHARS = 280


def _table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def _preview(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= PREVIEW_CHARS else flat[:PREVIEW_CHARS] + " ..."


def warnings_for(spec: plugins.BenchSpec, summary: dict, power: dict | None) -> list[str]:
    roles = summary["roles"]
    out = []
    if roles["steer"]["items"] == 0:
        out.append("no steer items: this benchmark cannot guide the curriculum or the capability analysis")
    if roles["gate"]["items"] == 0 and spec.use != "report":
        out.append(f"no gate items, but use is {spec.use}: nothing can enter the promotion decision")
    if spec.use == "main" and power is not None and power["noninferiority_margin"] > 0.02:
        out.append(f"use is main, but with {roles['gate']['items']} gate item(s) a candidate exactly as good as "
                   f"its parent has a lower bound near -{100 * power['noninferiority_margin']:.1f}pp, below the "
                   "-2pp per-domain guard of the promotion rule: it would rarely be promoted. Add items, or "
                   "use it as a veto")
    if summary["categories"].keys() == {"(none)"}:
        out.append("no item has a category: the capability hint can only report the overall pass rate")
    if spec.allow_style_references:
        out.append("allow_style_references is true: steer items may be shown to the model as style examples")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", help="benchmark spec file (.yaml / .yml / .json)")
    ap.add_argument("--data", default=None, help="data file (default: the spec's `data`, relative to the spec)")
    ap.add_argument("--root", default=None, help="bench root (default: $RSI_BENCH_ROOT or $RSI_DATA_ROOT/bench)")
    ap.add_argument("--check-only", action="store_true", help="validate and show; write nothing")
    ap.add_argument("--update", action="store_true", help="replace an installed benchmark of the same name")
    ap.add_argument("--private", action="store_true",
                    help="make the installed directory readable by its owner only (mode 0700)")
    ap.add_argument("--use", default=None, choices=plugins.USES, help="override the spec's use")
    ap.add_argument("--show", type=int, default=3, help="steer items to show (default 3; never gate or sealed)")
    ap.add_argument("--no-self-check", action="store_true", help="do not score the items' own answers")
    ap.add_argument("--self-check-limit", type=int, default=None,
                    help=f"items to self-check (default: all; {SANDBOX_SELF_CHECK_LIMIT} for sandbox formats)")
    a = ap.parse_args(argv)

    def fail(message: str) -> int:
        print(f"error: {message}", file=sys.stderr)
        return 2

    try:
        spec = plugins.load_spec(a.spec).with_overrides(use=a.use)
        if spec.name in BUNDLED:
            return fail(f"benchmark name {spec.name!r} collides with a bundled benchmark; choose another name")
        data = os.path.abspath(a.data) if a.data else plugins.data_path(spec, a.spec)
        if not os.path.isfile(data):
            return fail(f"{data}: the data file does not exist")
        items = formats.load_file(spec.name, spec.format, data, spec.options)
        role_of_item = assign(items, spec.roles)
        summary = plugins.summarize(items, spec.roles)
        replaced = plugins.check_update(spec, role_of_item, a.root, update=a.update or a.check_only)
    except (plugins.PluginError, formats.FormatError, RoleError) as e:
        return fail(str(e))

    fmt = formats.get_format(spec.format)
    roles = summary["roles"]
    n_gate = roles["gate"]["items"]
    power = target.expected_power(n_gate) if n_gate else None
    print(f"benchmark {spec.name}: format {spec.format}, {summary['items']} items in {summary['clusters']} "
          f"cluster(s), use: {spec.use}, style references: {'allowed' if spec.allow_style_references else 'off'}")
    r = spec.roles
    cutoff = f"; released after {r.after} -> {r.after_role}" if r.after else ""
    print(f"\nroles (steer {r.steer:g} / gate {r.gate:g} / sealed {r.sealed:g} by hashed cluster{cutoff}):")
    print(_table([("role", "items", "clusters", "may be used for"),
                  ("steer", str(roles["steer"]["items"]), str(roles["steer"]["clusters"]),
                   "capability analysis, curriculum hints"),
                  ("gate", str(n_gate), str(roles["gate"]["clusters"]), f"promotion ({spec.use})"),
                  ("sealed", str(roles["sealed"]["items"]), str(roles["sealed"]["clusters"]),
                   "milestone reports only")]))
    if power is not None:
        print(f"\ngate role, {n_gate} item(s), assuming candidate and parent disagree on 15% of them and one "
              f"cluster per item:\n  standard error of the accuracy difference  {100 * power['se']:.2f}pp\n"
              f"  smallest improvement detected (80% power)  {100 * power['min_detectable_diff']:.2f}pp")
    cats = summary["categories_by_role"]
    names = sorted(summary["categories"])
    print("\ncategories (items per role):")
    print(_table([("category", *ROLES)] + [(c, *(str(cats[role].get(c, 0)) for role in ROLES)) for c in names]))
    if replaced is not None:
        print(f"\ninstalled copy: {replaced['items']} item(s); this file keeps {replaced['kept']}, adds "
              f"{replaced['added']}, removes {replaced['removed']}; no item changes its role")

    steer = [it for it in items if role_of_item[it.item_id] == "steer"]
    if a.show > 0:
        print(f"\nparsed items (steer role only, {min(a.show, len(steer))} of {len(steer)}; answers are not shown):")
        if not steer:
            print("  none: there is no steer item, and gate and sealed items are not printed")
        for it in steer[:a.show]:
            d = formats.describe(it)
            labels = ", ".join(f"{k}={d[k]}" for k in ("cluster", "category", "difficulty", "release_date")
                               if d[k] is not None)
            print(f"  {d['id']}  [{labels}]  answer: {d['answer']}\n    prompt: {_preview(it.prompt)}")

    check = None
    if not a.no_self_check:
        limit = a.self_check_limit
        sandbox_ok = True
        if fmt.uses_sandbox:
            from rsi.verify.sandbox import sandbox_available

            sandbox_ok = sandbox_available()
            limit = SANDBOX_SELF_CHECK_LIMIT if limit is None else limit
        if not sandbox_ok:
            print("\nself-check: skipped, the bubblewrap sandbox is not available here (run in the dev container)")
        else:
            check = formats.self_check(items, fmt.score, limit=limit)
            print(f"\nself-check: {check.checked} item(s) scored with their own answer, {len(check.failed)} failed, "
                  f"{check.skipped} skipped" + (" (no reference solution, or over the limit)" if check.skipped else ""))
            if check.failed:
                shown = ", ".join(check.failed[:10]) + (" ..." if len(check.failed) > 10 else "")
                return fail(f"the scorer rejects the data file's own answer for: {shown}. Check the answers, the "
                            "option answer_regex / answer_type, or (code_tests) the reference solution and tests")

    notes = warnings_for(spec, summary, power)
    for note in notes:
        print(f"warning: {note}")

    result = {"name": spec.name, "status": "checked", "format": spec.format, "use": spec.use,
              "items": summary["items"], "clusters": summary["clusters"],
              "roles": {role: roles[role]["items"] for role in ROLES}, "warnings": len(notes),
              "self_check": None if check is None else {"checked": check.checked, "failed": len(check.failed),
                                                        "skipped": check.skipped}}
    if not a.check_only:
        try:
            manifest = plugins.install(spec, data, a.root, update=a.update, private=a.private,
                                       source=os.path.abspath(a.spec))
        except (plugins.PluginError, formats.FormatError, OSError) as e:
            return fail(str(e))
        dest = plugins.user_dir(spec.name, a.root)
        print(f"\ninstalled to {dest} (data sha256 {manifest['files'][0]['sha256'][:16]}...), near-duplicate index "
              f"at {os.path.join(bench_root(a.root), manifest['near_index']['path'])}\n"
              f"use it in the run configuration as:\n  benchmarks:\n    - {{name: {spec.name}, use: {spec.use}}}")
        result |= {"status": "installed", "dir": dest, "data_sha256": manifest["files"][0]["sha256"]}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
