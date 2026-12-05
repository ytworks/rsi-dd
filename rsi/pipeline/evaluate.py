"""EVAL: candidate, parent and best ancestor on a fresh procedurally generated gate.

All models answer the same tasks with the same inference seeds at the standard config,
interleaved on the same servers so that they see the same load. The replicas hold at most
`Runtime.max_loras` adapters at once (vLLM --max-loras): candidate and parent are always
evaluated together; if the best ancestor is a third adapter it is evaluated in a second pass
after the parent's adapter has been swapped for it.

Two ways to run, chosen by `eval.isolation.enabled` of the run configuration.

DEFAULT (isolation off). The stage runs in the dev container. The gate seed arrives in
`EvalInput.gate_seed`; the state machine derives it from the served hash of the candidate,
i.e. after the candidate's weights are fixed. Tasks are evaluated in chunks and each finished
(model, chunk) is a JSONL file in the stage's work directory; a rerun only evaluates the
missing ones. Per-item results go to the artifact store and PROMOTE
(`rsi.orchestrator.promoter.DecidePromoter`) decides from them.

ISOLATED (docs/PLAN.md §4.9 "評価への漏洩対策"). The gate runs in the eval box, a container
under its own uid whose store no other container can read (`rsi.eval.isolation`):

    dev   python -m rsi.pipeline.evaluate request --gen N    who is to be evaluated (public facts only)
    box   python -m rsi.pipeline.evaluate box --request F    admit the adapters, draw the gate, evaluate, decide
    dev   python -m rsi.pipeline.evaluate apply --gen N      EVAL and PROMOTE of the state machine from the report

(scripts/eval_isolation.sh run does the three). In the box the candidate enters as one
checked safetensors file (`rsi.eval.adapter_check.admit`), the gate seed is an HMAC of that
file's hash under the box secret (`EvalInput.gate_seed`, which anyone can compute, is not
used), items, model outputs and per-item results are stored in the protected store, and
`rsi.eval.promote.decide` runs there with the wall-time and output-quality checks. What
leaves the box is one aggregate report with the decision and a commitment to the gate seed.
On the dev side `BoxEvaluate` and `BoxPromoter` turn that report into the stage outputs:
the `*_results_ref` of `EvalOutput` then point to small commitment records, not to results.
With isolation on, this stage never generates a gate item outside the box.

Public-benchmark veto (`eval.public_veto.enabled`, `rsi.eval.public_veto`): candidate and
best ancestor on the gate halves of the fetched public benchmarks within a request budget;
the resulting bound is `public_bench_ref`. Off by default, and then the veto of the promotion
rule is "not provided".
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rsi.eval.harness import ItemResult, evaluate
from rsi.eval.holdout_gen import DOMAINS, GENERATOR_VERSION, generate, templates_for
from rsi.orchestrator.promoter import dump_results, load_results
from rsi.orchestrator.stages import (
    EvalInput,
    EvalOutput,
    PromoteInput,
    PromoteOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.pipeline.runtime import RecordingClient, Runtime, write_json_atomic
from rsi.store.schemas import Task, derive_seed

SPLIT = "gate"
CHUNK_TASKS = 200
MAX_FAILED_FRACTION = 0.02  # of one model's requests in a chunk; above it the chunk is not kept
REQUEST_VERSION = 1
BOX_HINT = "run scripts/eval_isolation.sh run --gen {gen} --run <run> (it evaluates in the eval box and applies the result)"


def gate_tasks(seed: int, items_per_domain: int) -> list[Task]:
    """At least `items_per_domain` tasks per domain: the same number from each of its templates."""
    tasks: list[Task] = []
    for d in DOMAINS:
        n_tpl = len(templates_for(SPLIT, [d]))
        if n_tpl:
            tasks += generate(SPLIT, seed, math.ceil(items_per_domain / n_tpl), [d])
    return tasks


def summarize(results: list[ItemResult]) -> dict:
    by: dict[str, list[ItemResult]] = defaultdict(list)
    for r in results:
        by[r.domain].append(r)
    n = max(len(results), 1)
    return {
        "n": len(results), "accuracy": round(sum(r.correct for r in results) / n, 6),
        "accuracy_by_domain": {d: round(sum(r.correct for r in v) / len(v), 6) for d, v in sorted(by.items())},
        "mean_tokens": round(sum(r.out_tokens for r in results) / n, 2),
        "truncated": sum(r.truncated for r in results), "failed": sum(r.failed for r in results),
        "format_violation": sum(r.format_violation for r in results),
    }


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _eval_cfg(config: Any) -> Any:
    """The `eval` section of the run configuration, or None in a configuration without one."""
    return getattr(config, "eval", None)


def isolation_enabled(config: Any) -> bool:
    ecfg = _eval_cfg(config)
    return ecfg is not None and ecfg.isolation.enabled


class Evaluate:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: EvalInput) -> EvalOutput:
        rt = self.rt
        if isolation_enabled(rt.config):
            return BoxEvaluate(rt)(ctx, inp)
        try:
            tasks = gate_tasks(inp.gate_seed, inp.items_per_domain)
        except RuntimeError as e:
            raise StageFailure(f"gate generation failed: {e}") from e
        models = [("cand", inp.ckpt_id), ("parent", inp.parent_ckpt)]
        if inp.best_ancestor_ckpt is not None:
            models.append(("ancestor", inp.best_ancestor_ckpt))
        seeds = list(inp.inference_seeds)
        chunks = [tasks[i:i + CHUNK_TASKS] for i in range(0, len(tasks), CHUNK_TASKS)]
        cache = ctx.work_dir / "eval"
        cache.mkdir(parents=True, exist_ok=True)

        # Passes: every model at once when their adapters fit on a replica together.
        adapters = {rt.lineage.checkpoint(ckpt).adapter_hash for _, ckpt in models} - {None}
        passes = [models] if len(adapters) <= rt.max_loras else [models[:2], models[2:]]

        async def main(models: list[tuple[str, str]]) -> dict[str, list[ItemResult]]:
            clients = {label: RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
                       for label, ckpt in models}
            out: dict[str, list[ItemResult]] = {label: [] for label, _ in models}

            async def one(label: str, ckpt: str, k: int, chunk: list[Task]) -> list[ItemResult]:
                path = cache / f"{label}-{k:05d}.jsonl"
                if path.is_file():
                    return load_results(path.read_bytes())
                res = await evaluate(clients[label], chunk, inp.inference, seeds, ckpt,
                                     concurrency=rt.max_concurrency)
                clients[label].raise_if_exceeded()
                n_failed = sum(r.failed for r in res)
                if n_failed > MAX_FAILED_FRACTION * len(res):
                    raise StageFailure(
                        f"{n_failed} of {len(res)} gate requests for {label} ({rt.model_name(ckpt)!r}) failed, "
                        f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to continue from this chunk")
                _write(path, dump_results(res))
                return res

            try:
                for k, chunk in enumerate(chunks):
                    got = await asyncio.gather(*[one(label, ckpt, k, chunk) for label, ckpt in models])
                    for (label, _), res in zip(models, got):
                        out[label] += res
            finally:
                for c in clients.values():
                    await c.aclose()
            return out

        results: dict[str, list[ItemResult]] = {}
        for group in passes:
            def missing(label: str) -> bool:
                return any(not (cache / f"{label}-{k:05d}.jsonl").is_file() for k in range(len(chunks)))

            if any(missing(label) for label, _ in group):  # a finished pass needs no server
                rt.ensure_served([ckpt for _, ckpt in group])
            results |= asyncio.run(main(group))
        refs = {label: rt.put_blob(ctx, f"results-{label}.jsonl", dump_results(res))
                for label, res in results.items()}
        public, public_ref = None, None
        ecfg = _eval_cfg(rt.config)
        if ecfg is not None and ecfg.public_veto.enabled:
            public, public_ref = self._public_veto(ctx, inp, cache, ecfg.public_veto)
        report = {
            "gen": ctx.gen, "split": SPLIT, "gate_seed": inp.gate_seed, "inference_seeds": seeds,
            "inference": inp.inference.model_dump(mode="json"), "n_tasks": len(tasks),
            "served_hash": inp.served_hash, "served_path": inp.served_path,
            "models": {label: {"ckpt": ckpt, "model": rt.model_name(ckpt), "results_ref": refs[label],
                               **summarize(results[label])} for label, ckpt in models},
            "public_bench": public,
        }
        return EvalOutput(report_ref=rt.put_json(ctx, "report.json", report), cand_results_ref=refs["cand"],
                          parent_results_ref=refs["parent"], ancestor_results_ref=refs.get("ancestor"),
                          public_bench_ref=public_ref, n_items=len(tasks))

    def _public_veto(self, ctx: StageContext, inp: EvalInput, cache: Path, pv: Any) -> tuple[dict, str | None]:
        """Candidate and best ancestor on the public gate halves (default mode: in this container).
        Returns (aggregates for the report, ref of the bound or None)."""
        from rsi.eval import public_veto
        from rsi.orchestrator.config import PromotionPointer

        rt = self.rt
        anc_ckpt = inp.best_ancestor_ckpt or inp.parent_ckpt
        try:
            plan = public_veto.plan(None, names=pv.benchmarks, seeds_per_item=pv.seeds_per_item,
                                    max_requests=pv.max_requests)
        except ImportError as e:
            raise StageFailure(f"the public veto is enabled but the benchmark adapters cannot be imported: {e}") \
                from e
        promo = PromotionPointer(config=rt.config.promotion.config).resolve()
        seeds = [derive_seed(ctx.gen, "EVAL", "public", i) for i in range(pv.seeds_per_item)]

        def load(label: str) -> list[ItemResult] | None:
            path = cache / f"public-{label}.jsonl"
            return load_results(path.read_bytes()) if path.is_file() else None

        async def main():
            clients = {label: RecordingClient(rt, ctx, rt.client_factory(rt.model_name(ckpt)), store=False)
                       for label, ckpt in (("cand", inp.ckpt_id), ("ancestor", anc_ckpt))}
            try:
                return await public_veto.run(
                    clients["cand"], clients["ancestor"], plan, config=inp.inference, seeds=seeds,
                    cand_ckpt=inp.ckpt_id, ancestor_ckpt=anc_ckpt, alpha=promo.alpha, n_boot=promo.n_boot,
                    boot_seed=promo.boot_seed, concurrency=min(rt.max_concurrency, 64),
                    sandbox_workers=rt.verify_concurrency, load=load,
                    save=lambda label, res: _write(cache / f"public-{label}.jsonl", dump_results(res)))
            except public_veto.VetoIncomplete as e:
                for c in clients.values():
                    c.raise_if_exceeded()
                raise StageFailure(str(e)) from e
            finally:
                for c in clients.values():
                    await c.aclose()

        if plan.all_items and not all((cache / f"public-{label}.jsonl").is_file() for label in ("cand", "ancestor")):
            rt.ensure_served([inp.ckpt_id, anc_ckpt])
        outcome = asyncio.run(main())
        bound = outcome.bound_json()
        return outcome.public(), None if bound is None else rt.put_json(ctx, "public_bench.json", bound)


# ============================================================== isolated mode

def lineage_id(root: Path) -> str:
    """Name of a run's lineage in the eval box: the name of the run's data directory, i.e. the run name
    of scripts/run_generation.sh and the `--lineage` of the sealed evaluation (scripts/run_lineage.sh).
    Gate ledger, sealed-use counter and the pinned configuration are kept per lineage."""
    return Path(root).resolve().name


def request_path(root: Path, gen: int) -> Path:
    return Path(root) / "evalbox" / "requests" / f"gen_{gen:04d}.json"


def report_name(lineage: str, gen: int) -> str:
    return f"{lineage}/gen_{gen:04d}.json"


# ------------------------------------------------------------ dev side: request

def build_request(rt: Runtime, gen: int) -> dict:
    """Who the box is to evaluate for generation `gen`. Public facts only: checkpoint ids, where the
    served adapter files are, and the configuration as the dev side has it (the box compares it with
    its own pinned copy and uses that)."""
    from rsi.eval.isolation import result_config
    from rsi.orchestrator.generation import LineageEventKind
    from rsi.orchestrator.state_machine import read_envelope, read_manifest

    m = read_manifest(rt.root, gen)
    if m is None:
        raise StageFailure(f"generation {gen} was never started")
    builds = [env["output"] for env in (read_envelope(rt.artifacts, ref) for state, _, ref in
                                        rt.registry.done_states(gen) if state == State.BUILD.value)
              if env["status"] == "ok"]
    if not builds:
        raise StageFailure(f"generation {gen} has no completed BUILD; there is no candidate to evaluate")
    cands = [e.ckpt_id for e in rt.lineage.events(m.track)
             if e.kind == LineageEventKind.registered and e.ckpt_id.startswith(f"g{gen:04d}-")
             and rt.lineage.checkpoint(e.ckpt_id).parent_id == m.parent_ckpt
             and rt.lineage.checkpoint(e.ckpt_id).served_hash == builds[-1]["served_hash"]]
    if not cands:
        raise StageFailure(f"generation {gen}: no registered candidate matches the last BUILD")

    def entry(ckpt_id: str) -> dict:
        ck = rt.lineage.checkpoint(ckpt_id)
        if ck.adapter_hash is None:
            return {"ckpt": ckpt_id, "adapter_hash": None, "path": None, "served_hash": None}
        return {"ckpt": ckpt_id, "adapter_hash": ck.adapter_hash, "served_hash": ck.served_hash,
                "path": str((rt.adapter_dir(ck.adapter_hash) / "vllm").resolve())}

    stage = rt.config.budgets.stages.get(State.EVAL)
    ecfg = rt.config.eval
    return {
        "v": REQUEST_VERSION, "lineage": lineage_id(rt.root), "gen": gen,
        "candidate": entry(cands[-1]), "parent": entry(m.parent_ckpt),
        "ancestor": None if m.best_ancestor_ckpt == m.parent_ckpt else entry(m.best_ancestor_ckpt),
        "config": result_config(rt.config),
        "budget": {"tokens": stage.tokens if stage else None, "gpu_s": stage.gpu_s if stage else None},
        "replica_urls": list(ecfg.isolation.replica_urls or rt.urls),
    }


def write_request(rt: Runtime, gen: int) -> Path:
    path = request_path(rt.root, gen)
    write_json_atomic(path, build_request(rt, gen))
    return path


# ------------------------------------------------------------- box side: run

def box_run(store: Any, request: dict, *, serving: Any, client_factory: Callable[[str], Any],
            spec: Any = None, allow_new_candidate: bool = False, accept_config: bool = False,
            accept_code: bool = False, concurrency: int = 256, bench_root: str | None = None,
            sandbox_ok: bool | None = None) -> dict:
    """Evaluate a generation's candidate inside the eval box and export the aggregate report.

    `store` is the `ProtectedStore`, `serving` a `BoxServing`, `client_factory(model name)` a
    completion client. `spec` overrides the adapter layout (tests); the default is Inkling 2
    Mini's with the rank of the pinned configuration. Rerunning continues: finished chunks,
    the gate seed and the admitted adapters are reused, and the same report comes out.
    """
    from rsi.eval import ability, public_veto
    from rsi.eval import isolation as iso
    from rsi.eval.adapter_check import AdapterSpec, verify
    from rsi.eval.promote import decide

    if request.get("v") != REQUEST_VERSION:
        raise iso.IsolationError(f"unsupported request version {request.get('v')!r}")
    lineage, gen = iso.check_name(request["lineage"], "lineage"), int(request["gen"])
    store.ingest_drop()
    pinned = store.pin(f"config/{lineage}", request["config"], accept_change=accept_config)
    code = store.pin("evaluator_code", iso.evaluator_code(), accept_change=accept_code)
    cfg = iso.config_from_pin(pinned)
    base_model = cfg.base_model
    if spec is None:
        ad = cfg.eval.adapter
        spec = AdapterSpec(rank=ad.rank, lora_alpha=ad.lora_alpha, max_bytes=ad.max_bytes)
    promo = cfg.promotion.resolve()
    inference = cfg.inference.standard.to_inference_config()
    seeds = [derive_seed(gen, "EVAL", "infer", i) for i in range(cfg.gate.seeds_per_item)]

    entries = [("cand", request["candidate"]), ("parent", request["parent"])]
    if request.get("ancestor") is not None:
        entries.append(("ancestor", request["ancestor"]))
    home = store.home.resolve()
    admitted: dict[str, Any] = {}
    for label, e in entries:
        if e["path"] is None:
            continue
        src = Path(e["path"]).resolve()
        if home == src or home in src.parents:
            raise iso.IsolationError("an adapter path inside the eval home is not a candidate")
        admitted[label] = serving.admit(src, spec, base_model)
    if "cand" not in admitted:
        raise iso.IsolationError("the candidate has no adapter; the base model is not a candidate")
    cand = admitted["cand"]
    claimed = request["candidate"].get("served_hash")
    if claimed is not None and claimed != cand.sha256:
        raise iso.IsolationError(f"the candidate file has sha256 {cand.sha256[:16]}…, the request names "
                                 f"{str(claimed)[:16]}…: the adapter changed after BUILD")

    gate = iso.claim_gate(store, lineage=lineage, gen=gen, adapter=cand, allow_new_candidate=allow_new_candidate)
    gdir = store.dir("gates", lineage, f"gen_{gen:04d}-{cand.sha256[:16]}")
    tasks = gate_tasks(gate.seed, cfg.gate.items_per_domain)
    if not (gdir / "items.jsonl").is_file():
        store.write_bytes(gdir / "items.jsonl", "".join(t.model_dump_json() + "\n" for t in tasks).encode())
    # what earlier (interrupted) runs of this gate spent counts against the budget and is in the report
    budget = iso.BoxBudget.resume(store, gdir / "usage.json", tokens=request.get("budget", {}).get("tokens"),
                                  gpu_s=request.get("budget", {}).get("gpu_s"))

    def save_usage() -> None:
        budget.save(store, gdir / "usage.json")
    names = {label: base_model if label not in admitted else iso.box_adapter_name(admitted[label].sha256)
             for label, _ in entries}
    ckpts = {label: e["ckpt"] for label, e in entries}

    def serve(labels: list[str]) -> None:
        serving.ensure(list({admitted[x].sha256: admitted[x] for x in labels if x in admitted}.values()),
                       base_model if any(x not in admitted for x in labels) else None)

    async def gate_pass(labels: list[str]) -> dict[str, list[ItemResult]]:
        solvers = {label: iso.RecordingSolver(client_factory(names[label]), budget) for label in labels}
        try:
            return await iso.run_chunks(store, gdir, solvers, ckpts, tasks, inference, seeds,
                                        chunk_tasks=CHUNK_TASKS, max_failed_fraction=MAX_FAILED_FRACTION,
                                        concurrency=concurrency, after_chunk=save_usage)
        finally:
            for s in solvers.values():
                await s.aclose()

    labels = [label for label, _ in entries]
    n_adapters = len({a.sha256 for a in admitted.values()})
    passes = [labels] if n_adapters <= serving.max_loras else [labels[:2], labels[2:]]
    results: dict[str, list[ItemResult]] = {}
    veto = None
    try:
        for group in passes:
            if not iso.chunks_done(gdir, group, len(tasks), CHUNK_TASKS):  # a finished pass needs no server
                serve(group)
            results |= asyncio.run(gate_pass(group))

        pv = cfg.eval.public_veto
        if pv.enabled:
            anc_label = "ancestor" if "ancestor" in ckpts else "parent"
            plan = public_veto.plan(bench_root or iso.bench_root_for_box(store), names=pv.benchmarks,
                                    seeds_per_item=pv.seeds_per_item, max_requests=pv.max_requests,
                                    sandbox_ok=sandbox_ok)
            pdir = store.dir("gates", lineage, gdir.name, "public")

            def load(label: str) -> list[ItemResult] | None:
                path = pdir / f"{label}.jsonl"
                return iso.load_results(path.read_bytes()) if path.is_file() else None

            async def veto_run():
                solvers = {"cand": iso.RecordingSolver(client_factory(names["cand"]), budget),
                           "ancestor": iso.RecordingSolver(client_factory(names[anc_label]), budget)}
                try:
                    return await public_veto.run(
                        solvers["cand"], solvers["ancestor"], plan, config=inference,
                        seeds=[derive_seed(gen, "EVAL", "public", i) for i in range(pv.seeds_per_item)],
                        cand_ckpt=ckpts["cand"], ancestor_ckpt=ckpts[anc_label], alpha=promo.alpha,
                        n_boot=promo.n_boot, boot_seed=promo.boot_seed, concurrency=min(concurrency, 64),
                        load=load,
                        save=lambda label, res: store.write_bytes(pdir / f"{label}.jsonl", iso.dump_results(res)))
                except public_veto.VetoIncomplete as e:
                    for s in solvers.values():
                        s.raise_if_exceeded()
                    raise iso.GateIncomplete(str(e)) from e
                finally:
                    for s in solvers.values():
                        await s.aclose()

            if plan.all_items and not all((pdir / f"{x}.jsonl").is_file() for x in ("cand", "ancestor")):
                serve(["cand", anc_label])
            veto = asyncio.run(veto_run())
    finally:
        save_usage()
        serving.release()
    for a in admitted.values():  # what was served is still what was checked
        verify(a.dir, a.sha256, spec, base_model)

    decision = decide(results["cand"], results["parent"], best_ancestor=results.get("ancestor"),
                      public_bench=None if veto is None else veto.bound, config=promo)

    # Ability scale (PLAN L1 / L2a): difficulties are fitted once, on the base model's gate results.
    table_file = store.path("ability", lineage, "gate-difficulty.json")
    if not table_file.is_file() and "parent" not in admitted:
        store.write_json(table_file, ability.fit_difficulty(results["parent"]).to_json())
    scale = None
    if table_file.is_file():
        table = ability.DifficultyTable.from_json(json.loads(table_file.read_text()))
        try:
            per = {label: ability.estimate_ability(res, table, n_boot=500) for label, res in results.items()}
            gain = ability.ability_gain(results["cand"], results["parent"], table, n_boot=500)
            scale = {"origin": f"the base model ({table.base_ckpt}) on its gate", "scale": table.version,
                     "models": {label: {"theta": round(a.theta, 4), "lower": round(a.lower, 4),
                                        "upper": round(a.upper, 4), "n_unscaled": a.n_unscaled,
                                        "clamped": a.clamped} for label, a in per.items()},
                     "gain_over_parent": {"estimate": round(gain.estimate, 4), "lower": round(gain.lower, 4),
                                          "upper": round(gain.upper, 4), "conf": gain.conf}}
        except ValueError as e:  # e.g. no gate template overlaps the fitted cells
            scale = {"error": str(e)}

    def digest(label: str) -> str:
        return hashlib.sha256(iso.dump_results(results[label])).hexdigest()

    report = {
        "v": 1, "kind": "gate", "lineage": lineage, "gen": gen, "split": SPLIT, "generator": GENERATOR_VERSION,
        "gate_commitment": gate.commitment, "items_per_domain": cfg.gate.items_per_domain, "n_tasks": len(tasks),
        "inference_seeds": seeds, "inference": inference.model_dump(mode="json"),
        "candidate_sha256": cand.sha256,
        "models": {label: {"ckpt": ckpts[label], "model": names[label],
                           "adapter_sha256": admitted[label].sha256 if label in admitted else None,
                           "results_sha256": digest(label), **iso.rates(results[label])} for label in labels},
        "public_bench": None if veto is None else veto.public(),
        "ability": scale,
        "promotion_config": pinned["promotion"]["config"],
        "decision": json.loads(json.dumps(dataclasses.asdict(decision))),
        "usage": budget.usage(),
        "pins": {"config": hashlib.sha256(json.dumps(pinned, sort_keys=True).encode()).hexdigest(),
                 "evaluator_code": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest()},
    }
    store.write_json(gdir / "record.json", {"report": report, "request": request})
    store.export(report_name(lineage, gen), report)
    return report


# ----------------------------------------------- dev side: stages from a report

def _pointer(report: dict, label: str) -> dict:
    """What a `*_results_ref` holds in isolated mode: where the results are and their digest, not the results."""
    m = report["models"][label]
    return {"sealed_in": "evalbox", "lineage": report["lineage"], "gen": report["gen"], "label": label,
            "ckpt": m["ckpt"], "n_results": m["n"], "results_sha256": m["results_sha256"],
            "gate_commitment": report["gate_commitment"]}


def _blob(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()


def load_report(rt: Runtime, gen: int) -> dict:
    """The box's report for generation `gen`, or `StageFailure` telling how to get one."""
    from rsi.eval import isolation as iso
    from rsi.orchestrator.state_machine import read_manifest

    home = iso.eval_home(rt.config.eval.isolation.home)
    m = read_manifest(rt.root, gen)
    if home is None or m is None:
        raise StageFailure("evaluation isolation is on but there is no eval home (eval.isolation.home / "
                           f"$RSI_EVAL_HOME); {BOX_HINT.format(gen=gen)}")
    lineage = lineage_id(rt.root)
    try:
        rep = iso.read_outbox(home, report_name(lineage, gen))
        if not isinstance(rep, dict) or (rep.get("v"), rep.get("kind"), rep.get("lineage"), rep.get("gen")) != (
                1, "gate", lineage, gen):
            raise ValueError("it is not the gate report of this generation")
        missing = {"models", "decision", "candidate_sha256", "items_per_domain", "inference_seeds", "inference",
                   "n_tasks", "usage", "gate_commitment", "promotion_config"} - set(rep)
        if missing or not {"cand", "parent"} <= set(rep["models"]):
            raise ValueError(f"it is incomplete ({sorted(missing) or 'models'})")
        return rep
    except FileNotFoundError:
        raise StageFailure(f"evaluation isolation is on and the eval box has not reported generation {gen}: "
                           f"{BOX_HINT.format(gen=gen)}. The gate is never drawn in this container.") from None
    except (iso.IsolationError, ValueError) as e:
        raise StageFailure(f"the eval box report of generation {gen} cannot be used: {e}") from e


class BoxEvaluate:
    """EVAL in isolated mode: checks that the box evaluated what the state machine asks for and
    returns references to the aggregate report and to commitment records."""

    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: EvalInput) -> EvalOutput:
        rt = self.rt
        rep = load_report(rt, ctx.gen)
        models = rep["models"]
        got = {"candidate": models["cand"]["ckpt"], "parent": models["parent"]["ckpt"],
               "best ancestor": models["ancestor"]["ckpt"] if "ancestor" in models else None,
               "served hash": rep["candidate_sha256"], "items per domain": rep["items_per_domain"],
               "inference seeds": list(rep["inference_seeds"]), "inference": rep["inference"]}
        want = {"candidate": inp.ckpt_id, "parent": inp.parent_ckpt, "best ancestor": inp.best_ancestor_ckpt,
                "served hash": inp.served_hash, "items per domain": inp.items_per_domain,
                "inference seeds": list(inp.inference_seeds), "inference": inp.inference.model_dump(mode="json")}
        diff = [f"{k}: box {got[k]!r}, state machine {want[k]!r}" for k in want if got[k] != want[k]]
        if diff:
            raise StageFailure("the eval box evaluated something else than this EVAL asks for ("
                               + "; ".join(diff) + "). If the configuration changed, the box keeps its pinned "
                               "copy until an operator accepts the new one (scripts/eval_isolation.sh).")
        ctx.budget.charge(tokens=int(rep["usage"]["tokens"]), gpu_s=float(rep["usage"]["gpu_s"]))
        refs = {label: rt.put_blob(ctx, f"sealed-{label}.json", _blob(_pointer(rep, label))) for label in models}
        bound = (rep.get("public_bench") or {}).get("bound")
        return EvalOutput(
            report_ref=rt.put_blob(ctx, "report.json", _blob(rep)), cand_results_ref=refs["cand"],
            parent_results_ref=refs["parent"], ancestor_results_ref=refs.get("ancestor"),
            public_bench_ref=None if bound is None else rt.put_blob(ctx, "public_bench.json", _blob(bound)),
            n_items=int(rep["n_tasks"]))


class BoxPromoter:
    """PROMOTE in isolated mode: the decision was taken in the box by `rsi.eval.promote.decide`
    on the per-item results; this returns it. The report is the one EVAL imported (read back
    from the artifact store through EVAL's completion record), so PROMOTE cannot see another."""

    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: PromoteInput) -> PromoteOutput:
        from rsi.orchestrator.state_machine import read_envelope

        rt = self.rt
        rep = None
        for state, _, ref in rt.registry.done_states(ctx.gen):
            if state != State.EVAL.value:
                continue
            out = read_envelope(rt.artifacts, ref).get("output") or {}
            if out.get("cand_results_ref") == inp.cand_results_ref and out.get("parent_results_ref") == \
                    inp.parent_results_ref:
                rep = rt.get_json(out["report_ref"])
        if rep is None or rep.get("kind") != "gate" or "decision" not in rep:
            raise StageFailure("PROMOTE in isolated mode needs the report of an EVAL that came from the eval box; "
                               "none matches these result references")
        ok = (hashlib.sha256(_blob(_pointer(rep, "cand"))).hexdigest() == inp.cand_results_ref
              and rep["models"]["cand"]["ckpt"] == inp.ckpt_id and rep["models"]["parent"]["ckpt"] == inp.parent_ckpt
              and rep["promotion_config"] == inp.promotion_config)
        if not ok:
            raise StageFailure("the eval box report does not belong to this PROMOTE (checkpoints, result "
                               "commitment or promotion configuration differ)")
        d = rep["decision"]
        blob = json.dumps(d, sort_keys=True).encode()
        if ctx.replay:
            (ctx.work_dir / "decision.json").write_bytes(blob)
            ref = hashlib.sha256(blob).hexdigest()
        else:
            ref = rt.artifacts.put_bytes(blob)
        return PromoteOutput(promote=bool(d["promote"]), branch=str(d["branch"]), reasons=tuple(d["reasons"]),
                             decision_ref=ref)


def promoter_for(rt: Runtime):
    """The PROMOTE stage that fits the configuration: the box's decision when the evaluation is isolated,
    else `DecidePromoter` on the per-item results."""
    from rsi.orchestrator.promoter import DecidePromoter

    return BoxPromoter(rt) if isolation_enabled(rt.config) else DecidePromoter(rt.artifacts)


def box_stages(rt: Runtime):
    """A stage set that can do exactly two things: EVAL and PROMOTE from the eval box's report."""
    from rsi.orchestrator.stages import Stages

    def not_here(ctx: StageContext, inp):
        raise StageFailure(f"{ctx.state.value} is not done; applying the eval box's report only runs EVAL and "
                           "PROMOTE (run the earlier states with scripts/run_generation.sh first)")

    other = {f.name: not_here for f in dataclasses.fields(Stages) if f.name not in ("eval", "promote")}
    return Stages(eval=BoxEvaluate(rt), promote=BoxPromoter(rt), **other)


def apply(rt: Runtime, strategy: Any, gen: int, *, allow_drift: bool = False, version: str | None = None):
    """Run EVAL and PROMOTE of generation `gen` in the state machine from the box's report (dev side).

    Everything before EVAL must be done already; the state machine marks both stages done and
    applies the decision to the lineage, so a later `rsi run --gen N` continues with META.
    """
    from rsi.orchestrator.state_machine import GenerationRunner

    runner = GenerationRunner(config=rt.config, strategy=strategy, stages=box_stages(rt), registry=rt.registry,
                              artifacts=rt.artifacts, version=version)
    return runner.run(gen, until=State.PROMOTE, allow_drift=allow_drift)


# ------------------------------------------------------------------------ CLI

def _services(config: str, data_root: str | None):
    from rsi.orchestrator.config import StrategyStore, load_config
    from rsi.orchestrator.factories import Services
    from rsi.orchestrator.generation import Lineage
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    cfg, strategy = load_config(config, data_root)
    reg = Registry(cfg.root())
    return Services(cfg, reg, ArtifactStore(cfg.root()), StrategyStore(cfg.root()), Lineage(reg)), strategy


def _box_main(a) -> int:
    from rsi.eval import isolation as iso
    from rsi.eval.adapter_check import AdapterRejected
    from rsi.serve.client import Client

    request = json.loads(Path(a.request).read_text(encoding="utf-8"))
    env = os.environ
    urls = tuple(u.strip() for u in (env.get("RSI_EVAL_REPLICA_URLS") or "").split(",") if u.strip()) \
        or tuple(request["replica_urls"])
    conc = int(env.get("RSI_MAX_CONCURRENCY") or 256)
    old_umask = os.umask(0o077)
    try:
        store = iso.ProtectedStore.open(a.home)
        serve_dir = Path(env.get("RSI_EVAL_SERVE_DIR") or store.home / "serve")
        serving = iso.BoxServing(urls, serve_dir, (env.get("RSI_EVAL_SERVE_PREFIX") or str(serve_dir)).rstrip("/"),
                                 max_loras=int(env.get("RSI_MAX_LORAS") or 2))
        report = box_run(store, request, serving=serving,
                         client_factory=lambda model: Client(list(urls), max_concurrency=conc, model=model),
                         allow_new_candidate=a.allow_new_candidate, accept_config=a.accept_config,
                         accept_code=a.accept_code, concurrency=conc)
    except (iso.IsolationError, AdapterRejected) as e:
        print(f"eval box: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)
    d = report["decision"]
    print(f"eval box: generation {report['gen']} of {report['lineage']}: "
          f"{'PROMOTE' if d['promote'] else 'REJECT'} (branch {d['branch']}); "
          f"report {store.outbox / report_name(report['lineage'], report['gen'])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    ap.add_argument("--data-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("enabled", help="exit 0 iff eval.isolation.enabled is set in the configuration")
    sp = sub.add_parser("request", help="dev side: write the box request of a generation and print its path")
    sp.add_argument("--gen", type=int, required=True)
    sp = sub.add_parser("box", help="eval side: evaluate a request and export the aggregate report")
    sp.add_argument("--request", required=True)
    sp.add_argument("--home", default=None)
    sp.add_argument("--allow-new-candidate", action="store_true",
                    help="operator override: draw a second gate for a generation that already drew one")
    sp.add_argument("--accept-config", action="store_true", help="replace the evaluator's pinned configuration")
    sp.add_argument("--accept-code", action="store_true", help="replace the pinned evaluator code hashes")
    sp = sub.add_parser("apply", help="dev side: EVAL and PROMOTE of the state machine from the box's report")
    sp.add_argument("--gen", type=int, required=True)
    sp.add_argument("--allow-drift", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "box":
        return _box_main(a)
    from rsi.orchestrator.config import ConfigError, load_config

    try:
        if a.cmd == "enabled":
            return 0 if isolation_enabled(load_config(a.config, a.data_root)[0]) else 1
        sv, strategy = _services(a.config, a.data_root)
    except ConfigError as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 1
    try:
        if not isolation_enabled(sv.config):
            print("evaluate: eval.isolation.enabled is off in this configuration", file=sys.stderr)
            return 1
        rt = Runtime.from_services(sv)
        if a.cmd == "request":
            print(write_request(rt, a.gen))
            return 0
        from rsi.orchestrator.state_machine import OK_STATUSES

        res = apply(rt, strategy, a.gen, allow_drift=a.allow_drift)
        print(f"generation {res.gen}: {res.status.value}\n  {res.detail}")
        return 0 if res.status in OK_STATUSES else 2
    except StageFailure as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 2
    finally:
        sv.registry.close()


if __name__ == "__main__":
    sys.exit(main())
