"""Sealed evaluation: report-only, at most four times per lineage (docs/PLAN.md §4.9).

The sealed set is the sealed halves of the fetched public benchmarks plus procedural items
of the generator's `sealed` split, drawn with a seed that is an HMAC under the box secret
and fixed per lineage, so every milestone (G0, G3, G6, final) is measured on the same items.
It exists to report where a lineage stands on data that no decision has ever looked at:

* REPORT-ONLY. Nothing here computes or feeds a promotion decision; the report says so and
  the gate never reads it. A design change made after looking at a sealed result ends the
  set's usefulness, which is why uses are counted.
* AT MOST `MAX_SEALED_USES` USES PER LINEAGE. A use is entered in the ledger inside the
  protected store before any sealed item is generated or sent to a model, and it stays used
  if the run then fails. Rerunning the same milestone for the same model continues that use
  (finished chunks are reused); anything else is a new use, and the fifth is refused. The
  limit is a constant of this module, not a setting.
* A USE IS ONE EVALUATION. What it evaluates is fixed when it starts and kept next to its
  items (`definition.json`: the items, seeds and inference settings, the model's label, the
  public sealed halves and the owner's benchmarks that are part of it, `use_definition`). A
  rerun that asks for anything else under the same milestone and model - another `--limit`,
  other seeds or inference settings, with or without the public part, other benchmark items -
  is refused with `SealedChanged` before anything is sent or reused, so earlier results are
  never reported as another evaluation's. The refusal consumes no use: the use is still the
  one its first run consumed, and it can be continued with the settings it was started with.
  To evaluate otherwise, name another milestone; that is a new use. A use directory from
  before definitions were kept is checked against what it holds (its items, its report, the
  seeds, settings and labels of its stored outputs) and then gets its definition.

Runs inside the eval box. scripts/run_lineage.sh calls it at the configured milestones as
`scripts/eval_isolation.sh sealed` with exactly these arguments:

    python -m rsi.eval.sealed --lineage NAME --milestone G3 --config PATH (--base | --adapter DIR)

NAME is the run name (the key of the usage counter), PATH the run's base.yaml, DIR the
checkpoint's SERVED adapter directory (`.../adapters/<hash16>/vllm`): the adapter is admitted
like a gate candidate (`rsi.eval.adapter_check`), so trainer-side (PEFT) names are refused.

Per-item results and model outputs stay in the protected store; the outbox gets aggregates.

The owner's benchmarks (`benchmarks` of the pinned configuration, docs/BENCHMARKS.md): their
SEALED role is part of the sealed set (`run_sealed(benchmarks=...)`), under the same usage
counter. ONE ledger counts every look at those items: the plug-in side keeps its own
(`<bench root>/sealed_uses.jsonl`, written by `rsi.eval.benchmarks.target.sealed_items` and
`scripts/run_public_bench.py --allow-sealed`), and every milestone found there for one of the
lineage's benchmarks that this box did not enter itself counts as a use of the lineage
(`claim_use(..., outside=...)`), so going around the box does not buy a fifth look. Conversely
a use of the box is entered in that ledger too (label `evalbox:<lineage>:<milestone>`) wherever
the box can write it, so `target.sealed_items` sees it; where it cannot (the data root is
read-only in the box) the report says so.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from rsi.eval import ability, public_veto
from rsi.eval.adapter_check import AdapterSpec, Admitted
from rsi.eval.holdout_gen import DOMAINS, GENERATOR_VERSION, generate, templates_for
from rsi.eval.isolation import (
    BoxBudget,
    BoxServing,
    IsolationError,
    ProtectedStore,
    RecordingSolver,
    _prf,
    bench_root_for_box,
    box_adapter_name,
    check_name,
    dump_results,
    load_results,
    rates,
    run_chunks,
)
from rsi.store.schemas import InferenceConfig, Task

MAX_SEALED_USES = 4  # PLAN §4.9: G0, G3, G6 and the final model
SPLIT = "sealed"
BENCH_LEDGER = "sealed_uses.jsonl"  # rsi.eval.benchmarks.target.SEALED_LEDGER, under a bench root
BOX_LABEL = "evalbox"  # milestone labels this module enters in a bench ledger: evalbox:<lineage>:<milestone>


class SealedExhausted(IsolationError):
    """The lineage has used its sealed set as often as it may."""


class SealedChanged(IsolationError):
    """A rerun of a sealed use asks for another evaluation than the one the use was started with."""


DEFINITION = "definition.json"  # in a use directory: what the use evaluates (`use_definition`)


# ------------------------------------------------------------- usage counter

def _files(store: ProtectedStore, lineage: str) -> tuple[Path, Path]:
    d = store.dir("sealed", check_name(lineage, "lineage"))
    return d / "usage.jsonl", d / "usage.count"


def uses(store: ProtectedStore, lineage: str) -> tuple[list[dict], int]:
    """(ledger rows, number of uses consumed). The count never goes down: it is the larger of the
    ledger length and a separately stored high-water mark, so a lost ledger line is still a used use."""
    ledger, counter = _files(store, lineage)
    rows = store.read_jsonl(ledger)
    mark = 0
    if counter.is_file():
        try:
            mark = int(counter.read_text().strip())
        except ValueError:
            raise IsolationError("the sealed-use counter is damaged; refusing to guess") from None
    return rows, max(len(rows), mark)


def use_key(milestone: str, model_id: str) -> str:
    return hashlib.sha256(f"{milestone}\0{model_id}".encode()).hexdigest()[:16]


def claim_use(store: ProtectedStore, lineage: str, *, milestone: str, model_id: str,
              outside: Collection[str] = ()) -> dict:
    """Enter a sealed use, or return the entry of the same (milestone, model) to continue it.

    `outside` are the milestone labels under which the sealed role of one of the lineage's
    benchmarks was looked at without this ledger (`outside_uses`); each counts as a use.
    Raises `SealedExhausted` when the lineage has no use left.
    """
    check_name(milestone, "milestone")
    ledger, counter = _files(store, lineage)
    key = use_key(milestone, model_id)
    with store.locked(ledger.with_name(".usage.lock")):
        rows, used = uses(store, lineage)
        for r in rows:
            if r["key"] == key:
                return r
        if used + len(set(outside)) >= MAX_SEALED_USES:
            extra = f" and {len(set(outside))} outside the box" if outside else ""
            raise SealedExhausted(f"lineage {lineage} has used its sealed set {used} times{extra}; the limit is "
                                  f"{MAX_SEALED_USES} (PLAN §4.9) and there is no way to raise it")
        row = {"n": used + 1, "key": key, "milestone": milestone, "model": model_id, "at": time.time()}
        if outside:
            row["outside"] = len(set(outside))
        store.append_jsonl(ledger, row)
        store.write_bytes(counter, str(used + 1).encode())
    return row


def box_label(lineage: str, milestone: str) -> str:
    return f"{BOX_LABEL}:{lineage}:{milestone}"


def _bench_ledger_rows(root: str) -> list[dict]:
    path = os.path.join(root, BENCH_LEDGER)
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                raise IsolationError(f"{path}: line {i + 1} is damaged; refusing to guess how often the sealed "
                                     "items were used") from None
    return out


def outside_uses(names: Sequence[str], roots: Sequence[str]) -> set[str]:
    """Milestone labels under which the sealed role of one of `names` was used without the box: the bench
    ledgers of `roots` (as `rsi.eval.benchmarks.target.sealed_milestones` reads them), minus the
    labels entered by the box itself (`box_label`), which its lineages' counters already hold."""
    out: set[str] = set()
    wanted = set(names)
    for root in dict.fromkeys(roots):
        for rec in _bench_ledger_rows(root):
            if wanted & set(rec.get("benchmarks", ())) and rec.get("half") in ("sealed", "all"):
                label = rec.get("milestone") or f"{rec.get('ckpt', '')}@{rec.get('at', '')}"
                if not str(label).startswith(f"{BOX_LABEL}:"):
                    out.add(str(label))
    return out


def mirror_use(names: Sequence[str], roots: Sequence[str], *, lineage: str, milestone: str, n: int) -> dict:
    """Enter the box's use in the bench ledger of every root (so `target.sealed_items` counts it), once.
    Returns {"written": [...roots], "not_writable": {root: why}}."""
    label = box_label(lineage, milestone)
    done: dict[str, Any] = {"written": [], "not_writable": {}}
    for root in dict.fromkeys(roots):
        try:
            if any(r.get("milestone") == label for r in _bench_ledger_rows(root)):
                done["written"].append(root)
                continue
            rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "milestone": label, "half": "sealed",
                   "benchmarks": list(names), "by": "rsi.eval.sealed", "use": n}
            with open(os.path.join(root, BENCH_LEDGER), "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            done["written"].append(root)
        except OSError as e:
            done["not_writable"][root] = f"{type(e).__name__}: {e.strerror or e}"
    return done


# ------------------------------------------------------------------ the run

def sealed_seed(store: ProtectedStore, lineage: str) -> int:
    """Seed of the lineage's procedural sealed items: fixed, and unknowable without the box secret."""
    return int.from_bytes(_prf(store.secret(), "sealed-seed", {"lineage": check_name(lineage, "lineage"),
                                                                "generator": GENERATOR_VERSION})[:16], "big")


def sealed_tasks(seed: int, items_per_domain: int) -> list[Task]:
    """At least `items_per_domain` sealed-split tasks per domain, the same number from each template."""
    tasks: list[Task] = []
    for d in DOMAINS:
        n_tpl = len(templates_for(SPLIT, [d]))
        if n_tpl:
            tasks += generate(SPLIT, seed, math.ceil(items_per_domain / n_tpl), [d])
    return tasks


def _thin(tasks: list[Task], limit: int | None) -> list[Task]:
    if limit is None or limit >= len(tasks):
        return tasks
    keep = {t.task_id for t in sorted(tasks, key=lambda t: hashlib.sha256(t.task_id.encode()).digest())[:limit]}
    return [t for t in tasks if t.task_id in keep]


def _digest(ids: Sequence[Any]) -> str:
    return hashlib.sha256(json.dumps(list(ids), sort_keys=True).encode()).hexdigest()


def use_definition(*, model_id: str, ckpt: str, served_as: str, tasks: Sequence[Task], seeds: Sequence[int],
                   inference: InferenceConfig, items_per_domain: int, limit: int | None, plan: Any,
                   max_public_requests: int, public_benchmarks: Sequence[str] | None, names: Sequence[str],
                   bench_items: Sequence[Any]) -> dict:
    """Everything that decides what a sealed use evaluates and what its stored results mean. Item ids
    are kept as digests (the items themselves are in the use directory)."""
    return {
        "v": 1, "model": model_id, "ckpt": ckpt, "served_as": served_as, "generator": GENERATOR_VERSION,
        "items_per_domain": items_per_domain, "limit": limit,
        "n_items": len(tasks), "items": _digest([t.task_id for t in tasks]),
        "seeds": list(seeds), "inference": inference.model_dump(mode="json"),
        "public": None if plan is None else {
            "max_requests": max_public_requests,
            "benchmarks": None if public_benchmarks is None else sorted(public_benchmarks),
            "n_items": len(plan.all_items),
            "items": _digest(sorted([k, it.item_id] for k, v in plan.items.items() for it in v))},
        "benchmarks": None if not names else {
            "names": list(names), "n_items": len(bench_items),
            "items": _digest(sorted([it.benchmark, it.item_id] for it in bench_items))},
    }


def _first_rows(path: Path) -> list[dict]:
    """The first record of a JSONL file (one is enough: a file is written whole by one run)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return [json.loads(line)]
    return []


def _legacy_differences(out_dir: Path, definition: dict, tasks: Sequence[Task]) -> list[str]:
    """For a use directory from before definitions were kept: what it holds that contradicts `definition`."""
    held = [json.loads(line)["task_id"] for line in (out_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    diff = [] if held == [t.task_id for t in tasks] else [f"items ({len(held)} held, {len(tasks)} asked for)"]
    rep_file = out_dir / "report.json"
    if rep_file.is_file():
        rep = json.loads(rep_file.read_text(encoding="utf-8"))
        for key, was, now in (("limit", rep.get("limited_to"), definition["limit"]),
                              ("seeds", rep.get("seeds"), definition["seeds"]),
                              ("inference", rep.get("inference"), definition["inference"]),
                              ("ckpt", (rep.get("model") or {}).get("ckpt"), definition["ckpt"]),
                              ("public", rep.get("public") is None, definition["public"] is None)):
            if was != now:
                diff.append(key)
    seeds = set(definition["seeds"])
    for sub, label_key in (("results", "ckpt"), ("attempts", "ckpt")):
        d = out_dir / sub
        for path in sorted(d.glob("*.jsonl")) if d.is_dir() else ():
            for row in _first_rows(path):
                if row.get("seed") not in seeds:
                    diff.append(f"seeds ({sub}/{path.name})")
                if row.get(label_key) != definition["ckpt"]:
                    diff.append(f"ckpt ({sub}/{path.name})")
                if sub == "attempts" and row.get("config") != definition["inference"]:
                    diff.append(f"inference ({sub}/{path.name})")
    return list(dict.fromkeys(diff))


def resume_use(store: ProtectedStore, out_dir: Path, definition: dict, tasks: Sequence[Task]) -> None:
    """Start the use in `out_dir` (write its items and definition), or check that a rerun asks for
    the evaluation it was started with; `SealedChanged` names what differs."""
    path = out_dir / DEFINITION
    items_file = out_dir / "items.jsonl"
    if path.is_file():
        old = json.loads(path.read_text(encoding="utf-8"))
        diff = [k for k in dict.fromkeys([*definition, *old]) if old.get(k) != definition.get(k)]
    elif items_file.is_file():
        diff = _legacy_differences(out_dir, definition, tasks)
    else:
        diff = []
    if diff:
        raise SealedChanged(
            f"this sealed use ({out_dir.name}) was started as another evaluation; it differs in: {', '.join(diff)}. "
            "A use is one evaluation: rerun with the settings it was started with to continue it (this refusal "
            "consumes no use), or name another milestone for a new use")
    if not items_file.is_file():
        store.write_bytes(items_file, "".join(t.model_dump_json() + "\n" for t in tasks).encode())
    if not path.is_file():
        store.write_json(path, definition)


def run_sealed(store: ProtectedStore, *, lineage: str, milestone: str, ckpt: str, base_model: str,
               adapter: Admitted | None, inference: InferenceConfig, seeds: Sequence[int], items_per_domain: int,
               serving: BoxServing, client_factory: Callable[[str], Any], public: bool = True,
               max_public_requests: int = 4000, public_benchmarks: Sequence[str] | None = None,
               budget: BoxBudget | None = None, limit: int | None = None, concurrency: int = 256,
               bench_root: str | None = None, sandbox_ok: bool | None = None,
               benchmarks: Sequence[str] = (), domain_pin: Mapping[str, Any] | None = None) -> dict:
    """One sealed use for one model (`adapter=None`: the base model). Returns the exported report.

    `benchmarks`: registered user benchmarks whose sealed role is part of this use (see the module
    docstring for the one ledger that counts their uses)."""
    model_id = f"base:{base_model}" if adapter is None else adapter.sha256
    names = list(benchmarks)
    outside: set[str] = set()
    roots: list[str] = []
    if names:
        from rsi.eval.benchmarks.base import bench_root as default_root

        roots = list(dict.fromkeys(r for r in (bench_root or bench_root_for_box(store) or default_root(),
                                               default_root()) if r))
        outside = outside_uses(names, roots)
    # before anything sealed exists
    use = claim_use(store, lineage, milestone=milestone, model_id=model_id, outside=outside)
    mirrored = mirror_use(names, roots, lineage=lineage, milestone=milestone, n=use["n"]) if names else None
    out_dir = store.dir("sealed", lineage, f"use{use['n']}-{use['key']}")
    tasks = _thin(sealed_tasks(sealed_seed(store, lineage), items_per_domain), limit)
    name = base_model if adapter is None else box_adapter_name(adapter.sha256)
    bench_root = bench_root or bench_root_for_box(store)
    if public and public_benchmarks is None and _user_benchmarks_registered():
        from rsi.eval.benchmarks import BUNDLED

        public_benchmarks = sorted(BUNDLED)  # the sealed role of a user benchmark is counted below, not here
    plan = public_veto.plan(bench_root, names=public_benchmarks, seeds_per_item=len(seeds),
                            max_requests=max_public_requests, half=SPLIT, sandbox_ok=sandbox_ok, n_models=1) \
        if public else None
    public_file = out_dir / "public.jsonl"
    bench_items = _user_sealed_items(names, bench_root)
    bench_file = out_dir / "benchmarks.jsonl"
    # a rerun continues this use only as the evaluation it was started as (nothing is sent before this)
    definition = use_definition(
        model_id=model_id, ckpt=ckpt, served_as=name, tasks=tasks, seeds=seeds, inference=inference,
        items_per_domain=items_per_domain, limit=limit, plan=plan, max_public_requests=max_public_requests,
        public_benchmarks=public_benchmarks, names=names, bench_items=bench_items)
    if domain_pin is not None:
        definition["domain"] = dict(domain_pin)
    resume_use(store, out_dir, definition, tasks)
    limits = budget or BoxBudget()
    budget = BoxBudget.resume(store, out_dir / "usage.json", tokens=limits.tokens, gpu_s=limits.gpu_s,
                              requests=limits.requests)
    solver = RecordingSolver(client_factory(name), budget)

    async def main() -> tuple[list, list, list]:
        try:
            got = await run_chunks(store, out_dir, {"model": solver}, {"model": ckpt}, tasks, inference, seeds,
                                   concurrency=concurrency, after_chunk=lambda: budget.save(store, out_dir / "usage.json"))
            own: list = []
            if bench_items:
                want = {(it.item_id, s) for it in bench_items for s in seeds}
                if bench_file.is_file():
                    own = load_results(bench_file.read_bytes())
                    _same(bench_file, own, want)
                else:
                    from rsi.eval.benchmarks import runner

                    own = await runner.evaluate_bench(solver, bench_items, inference, list(seeds), ckpt,
                                                      concurrency=min(concurrency, 64))
                    solver.drain()  # outputs on the owner's sealed items are not kept
                    solver.raise_if_exceeded()
                    store.write_bytes(bench_file, dump_results(own))
            pub: list = []
            if plan is not None and plan.all_items:
                want = {(it.item_id, s) for it in plan.all_items for s in seeds}
                if public_file.is_file():
                    pub = load_results(public_file.read_bytes())
                    _same(public_file, pub, want)
                else:
                    from rsi.eval.benchmarks import runner

                    pub = await runner.evaluate_bench(solver, plan.all_items, inference, list(seeds), ckpt,
                                                      concurrency=min(concurrency, 64))
                    solver.drain()  # outputs on public items are not kept (GPQA text must not be stored)
                    solver.raise_if_exceeded()
                    store.write_bytes(public_file, dump_results(pub))
            return got["model"], pub, own
        finally:
            await solver.aclose()

    try:
        serving.ensure([] if adapter is None else [adapter], base_model if adapter is None else None)
        results, pub, own = asyncio.run(main())
    finally:
        budget.save(store, out_dir / "usage.json")
        serving.release()

    table_file = store.path("ability", lineage, "sealed-difficulty.json")
    scale = None
    if not table_file.is_file() and adapter is None and limit is None:
        store.write_json(table_file, ability.fit_difficulty(results).to_json())
    if table_file.is_file():
        a = ability.estimate_ability(results, ability.DifficultyTable.from_json(json.loads(table_file.read_text())))
        scale = {"theta": round(a.theta, 4), "lower": round(a.lower, 4), "upper": round(a.upper, 4),
                 "conf": a.conf, "n_results": a.n_results, "n_unscaled": a.n_unscaled, "clamped": a.clamped,
                 "origin": "the base model on the sealed procedural items"}
    by_bench: dict[str, list] = {}
    for r in pub:
        by_bench.setdefault(r.domain, []).append(r)
    _, used = uses(store, lineage)
    used += len(outside)
    report = {
        "v": 1, "kind": "sealed", "report_only": True,
        "note": "Sealed results are for reporting. They are not an input of any promotion decision.",
        "lineage": lineage, "milestone": milestone, "use": use["n"], "uses_consumed": used,
        "uses_left": MAX_SEALED_USES - used, "model": {"ckpt": ckpt, "served_as": name,
                                                       "adapter_sha256": None if adapter is None else adapter.sha256},
        "generator": GENERATOR_VERSION, "inference": inference.model_dump(mode="json"), "seeds": list(seeds),
        "limited_to": limit, "n_tasks": len(tasks), "procedural": rates(results), "ability": scale,
        "public": None if plan is None else {
            "half": SPLIT, "skipped": dict(sorted(plan.skipped.items())),
            "items": {k: len(v) for k, v in sorted(plan.items.items())},
            "benchmarks": {k: {kk: vv for kk, vv in rates(v).items() if kk != "accuracy_by_domain"}
                           for k, v in sorted(by_bench.items())}},
        "usage": budget.usage(),
    }
    if names:  # the owner's benchmarks: aggregates per benchmark, and the one ledger's view
        own_by: dict[str, list] = {}
        for r in own:
            own_by.setdefault(r.domain, []).append(r)
        report["benchmarks"] = {
            "role": SPLIT, "items": {n: sum(it.benchmark == n for it in bench_items) for n in names},
            "results": {k: {kk: vv for kk, vv in rates(v).items() if kk != "accuracy_by_domain"}
                        for k, v in sorted(own_by.items())},
            "outside_uses": len(outside), "ledger": mirrored}
    if domain_pin is not None:
        from rsi.domain.bench import bench_name

        domain = bench_name(domain_pin["id"])
        report["domain"] = {**domain_pin, "benchmark": domain, "n_items": report["benchmarks"]["items"][domain],
                            "results": report["benchmarks"]["results"].get(domain)}
    store.write_json(out_dir / "report.json", report)
    store.export(f"{lineage}/sealed-use{use['n']}.json", report)
    return report


def _same(path: Path, results: Sequence[Any], want: set[tuple[str, int]]) -> None:
    """Stored results of a use are reused only when they are exactly what the use asks for."""
    if {(r.task_id, r.seed) for r in results} != want or len(results) != len(want):
        raise SealedChanged(f"{path.name} of this sealed use holds results of other items or seeds than it asks for "
                            "now; a use is one evaluation and is not re-evaluated under another definition")


def _user_benchmarks_registered() -> bool:
    mod = sys.modules.get("rsi.eval.benchmarks.plugins")  # nothing to restrict if the registry was never loaded
    return bool(mod is not None and mod.user_benchmarks())


def _user_sealed_items(names: Sequence[str], root: str | None) -> list:
    """The sealed-role items of the registered user benchmarks `names`, read where this process reads them."""
    if not names:
        return []
    from rsi.eval.benchmarks import plugins

    items: list = []
    for n in names:
        if not plugins.is_user(n):
            raise ValueError(f"{n!r} is not a registered user benchmark; a bundled benchmark's sealed half is part "
                             "of the public part")
        try:
            items += plugins.load_items(n, root, role=SPLIT)
        except PermissionError as e:
            raise NotImplementedError(
                f"benchmark {n!r}: the eval uid cannot read its data ({e}); a benchmark installed with --private "
                "for another uid cannot be part of the sealed set, since nothing copies it into the protected "
                "store") from e
    return items



def _sealed_domain(store: ProtectedStore, lineage: str, run_cfg: Any, cfg: Any) -> tuple[str, dict]:
    """Pin the box's package and scorer once, even if CURRENT changes between milestones."""
    from rsi.domain.bench import bench_name
    from rsi.pipeline.evaluate import benchmark_code, box_domain_benchmark
    from rsi.pipeline.runtime import load_domain_benchmark

    pin_path = store.path("pins", "sealed", lineage, "domain.json")
    profile = run_cfg.domain_profile()
    name = bench_name(profile.id)
    if pin_path.is_file():
        pin = json.loads(pin_path.read_text(encoding="utf-8"))
        if pin["profile_hash"] != profile.profile_hash or pin["id"] != profile.id:
            raise IsolationError("sealed milestones must keep their pinned domain profile")
    else:
        pin = run_cfg.domain_pin()
        # When available, use the same package as the lineage's gate, also on a read-only eval host.
        gate = store.path("pins", "benchmark_code", f"{lineage}.json")
        package = json.loads(gate.read_text()).get(f"{name}:package") if gate.is_file() else None
        if package is not None:
            if not package.startswith(f"domain:{profile.profile_hash}:"):
                raise IsolationError("the gate was evaluated with a different domain profile")
            pin["data_version"] = package.rsplit(":", 1)[1]
        if not pin["data_version"]:
            candidates = [p.parent.name for p in (store.root / "domains" / profile.id).glob("*/domain.json")
                          if json.loads(p.read_text())["profile"]["profile_hash"] == profile.profile_hash]
            if len(candidates) != 1:
                raise IsolationError("no unambiguous data version for the sealed domain; import its pinned package")
            pin["data_version"] = candidates[0]
    name = box_domain_benchmark(store, {"domain": pin}, cfg, load_domain_benchmark)
    store.pin(f"sealed/{lineage}/domain", pin)
    store.pin(f"sealed/{lineage}/code", benchmark_code([name]))
    return name, pin


def _split_urls(value: str | None) -> tuple[str, ...]:
    return tuple(u.strip() for u in (value or "").split(",") if u.strip())


def sealed_urls(explicit: str | None, env: Mapping[str, str], eval_urls: Sequence[str] | None,
                stage_urls: Sequence[str] | None) -> tuple[str, ...]:
    """Servers of a sealed run, evaluation-only ones first: --urls, $RSI_EVAL_REPLICA_URLS, the config's
    eval.isolation.replica_urls, and only then the stages' replicas ($RSI_REPLICA_URLS, replicas.urls).
    A formal layout gives evaluation its own servers (docs/OPERATIONS.md §1); the stages' replicas
    are a fallback for setups without them."""
    return (_split_urls(explicit) or _split_urls(env.get("RSI_EVAL_REPLICA_URLS")) or tuple(eval_urls or ())
            or _split_urls(env.get("RSI_REPLICA_URLS")) or tuple(stage_urls or ()))

def main(argv: list[str] | None = None) -> int:
    from rsi.eval.isolation import config_from_pin, result_config

    ap = argparse.ArgumentParser(prog="python -m rsi.eval.sealed", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", default=None)
    ap.add_argument("--lineage", required=True)
    ap.add_argument("--milestone", required=True, help="e.g. G0, G3, G6, final")
    ap.add_argument("--config", required=True, help="run configuration (compared with the evaluator's pinned copy)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--base", action="store_true", help="evaluate the base model")
    g.add_argument("--adapter", default=None, help="directory holding the adapter's safetensors file")
    ap.add_argument("--ckpt", default=None, help="label written into the results (default: base / the adapter hash)")
    ap.add_argument("--urls", default=None,
                    help="evaluation servers; default: $RSI_EVAL_REPLICA_URLS, then the config's "
                         "eval.isolation.replica_urls, then $RSI_REPLICA_URLS, then replicas.urls")
    ap.add_argument("--no-public", action="store_true", help="omit bundled public benchmarks")
    ap.add_argument("--max-public-requests", type=int, default=4000)
    ap.add_argument("--limit", type=int, default=None, help="smoke runs: only this many procedural items "
                                                            "(the use is consumed all the same)")
    ap.add_argument("--accept-config", action="store_true")
    a = ap.parse_args(argv)
    old_umask = os.umask(0o077)
    try:
        from rsi.orchestrator.config import ConfigError, load_config
        from rsi.serve.client import Client

        store = ProtectedStore.open(a.home)
        run_cfg = load_config(a.config)[0]
        cfg = config_from_pin(store.pin(f"config/{check_name(a.lineage, 'lineage')}", result_config(run_cfg),
                                        accept_change=a.accept_config))
        urls = sealed_urls(a.urls, os.environ, run_cfg.eval.isolation.replica_urls, run_cfg.replicas.urls)
        conc = int(os.environ.get("RSI_MAX_CONCURRENCY") or 256)
        serve_dir = Path(os.environ.get("RSI_EVAL_SERVE_DIR") or store.home / "serve")
        serving = BoxServing(urls, serve_dir, os.environ.get("RSI_EVAL_SERVE_PREFIX") or str(serve_dir),
                             max_loras=int(os.environ.get("RSI_MAX_LORAS") or 2))
        adapter = None
        if a.adapter:
            ad = cfg.eval.adapter
            adapter = serving.admit(a.adapter, AdapterSpec(rank=ad.rank, lora_alpha=ad.lora_alpha,
                                                           max_bytes=ad.max_bytes), cfg.base_model)
        own: list[str] = []
        if cfg.benchmarks or cfg.benchmark_plugins:  # the owner's benchmarks, from the PINNED configuration
            from rsi.eval.benchmarks import plugins

            configured = plugins.load_configured(cfg.benchmark_entries(), plugin_modules=cfg.benchmark_plugins,
                                                 root=bench_root_for_box(store))
            own = [n for n in configured if plugins.is_user(n)]
        pin = None
        if cfg.domain is not None:
            domain, pin = _sealed_domain(store, a.lineage, run_cfg, cfg)
            if domain not in own:
                own.append(domain)
        stage = run_cfg.budgets.stages.get("EVAL")
        report = run_sealed(
            store, lineage=a.lineage, milestone=a.milestone,
            ckpt=a.ckpt or ("base" if adapter is None else adapter.sha256[:16]), base_model=cfg.base_model,
            adapter=adapter, inference=cfg.inference.standard.to_inference_config(),
            seeds=list(range(cfg.gate.seeds_per_item)), items_per_domain=cfg.gate.items_per_domain,
            serving=serving, client_factory=lambda model: Client(list(urls), max_concurrency=conc, model=model),
            public=not a.no_public, max_public_requests=a.max_public_requests,
            budget=BoxBudget(tokens=stage.tokens if stage else None, gpu_s=stage.gpu_s if stage else None),
            limit=a.limit, concurrency=conc, benchmarks=own, domain_pin=pin)
    except (IsolationError, ConfigError, ValueError, OSError) as e:
        print(f"sealed: {e}", file=sys.stderr)
        return 1
    finally:
        os.umask(old_umask)
    print(json.dumps({k: report[k] for k in ("lineage", "milestone", "use", "uses_left", "n_tasks", "procedural",
                                             "ability", "usage", "domain", "benchmarks") if k in report},
                     indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
