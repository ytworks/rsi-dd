"""Paired comparisons on the same items under the same inference conditions (docs/PLAN.md §4.9, §8).

The requirement is that a trained model beats the base model AT THE SAME INFERENCE BUDGET on four
measures together: accuracy, LLM API calls until solved, total generated tokens, time until solved.
This module reports the four on one item set where every model answered the same items with the
same inference seeds and the same inference config (`measures`, `compare_sets`), and runs the two
evaluations that produce such sets:

EXPERIMENT (`python -m rsi.eval.compare experiment ID`, the last step of `rsi experiment ID` /
scripts/run_experiment.sh). The promotion gate of an arm's run draws its problems from that arm's
candidate hash, so two arms never share a gate problem and cannot be paired. Once every arm has
finished, this step evaluates the candidate of every (arm, training seed), and the base model as a
reference row, on ONE common problem set:

* models: the candidate built in generation s of run `<ID>-<arm>-s<s>` (the commands of
  `rsi experiment`), whether it was promoted or not. A run that ended without a candidate
  (insufficient experiences, diverged training) is represented by its parent, the base model, and
  says so (`status: no_candidate`). A run that is not finished stops the step (`--allow-incomplete`
  evaluates what is there and marks the result incomplete). Before it is served, every adapter is
  checked against the served hash its run registered.
* items: the seed of the common set is derived only now, from the sorted served hashes of all
  candidates (`common_seed`), so it cannot be computed before every arm's weights are fixed; the
  result carries a commitment to it. Standard items are a fresh gate-split draw of that seed
  (`rsi.pipeline.evaluate.fresh_gate`) without the problems of every gate the involved runs drew,
  revision items a stratified subset of them, tool-use items `rsi.eval.multiturn.tool_tasks`.
* inference: `inference.standard` of the experiment's run configuration - its base config with the
  experiment-wide overrides, NOT an arm's overrides (an arm that changes the standard config for its
  own training, e.g. E3's opsd-effort0, is still compared at the common one, and the report says
  which arms trained at another). Inference seeds come from the common seed. Sizes: the experiment
  file's `common_eval` section (`rsi.orchestrator.config.CommonEvalSpec`).
* results (under <data root>/experiments/<ID>/common_eval/<commitment[:16]>/, `latest.json` one
  level up points to the newest): manifest.json (models, hashes, commitment, inference, budgets,
  sizes), per (suite, model) the per-item `ItemResult`s in <suite>/<label>.jsonl - files that
  scripts/experiments/compare_runs.py pairs directly - and report.json: the four measures of every
  model and suite, every non-control arm against every control arm (pooled over training seeds and
  per seed) and every arm against the base model.

TRACK B (E5; rsi/eval/trackb_compare.py): the same set, first at the student pass count (every arm's
1-pass student), then with `--teacher-passes N` the arms of an N-pass teacher and the base model at N
passes on the same items - each teacher condition's non-inferiority. Each step first verifies on the
servers that its replicas serve its pass count (rsi.serve.passcheck).

GENERATION (`python -m rsi.eval.compare generation --gen G`, in a run's environment): parent and
candidate of one generation on the multi-turn suites (and, on request, the standard one), paired,
at the run's standard config - the path that shows a change of API calls until solved between
generations. Its seed comes from the candidate's served hash, as the gate's does.

IN THE EVAL BOX. A formal experiment (`formal: true`, its arms evaluate in the box), or one whose
configuration or arm runs have `eval.isolation.enabled`, is evaluated in the eval box like the gate
(docs/PLAN.md §4.9): `experiment` then only writes a request of public facts (runs, checkpoint ids,
served hashes, adapter paths, the configuration) and exits 3; in the evalbox container `box` admits
every candidate as the box's own checked copy (its sha256 must be the registered served hash), draws
the seed as an HMAC under the box secret, leaves out the problems of the arm runs' gates in the box,
evaluates on the evaluation replicas at the box's pinned copy of the configuration, keeps items and
per-item results in the protected store and exports only the aggregate report; `fetch` puts that
report into the experiment's result directory. scripts/experiments/common_eval.sh does the three
(it is the step `rsi experiment` plans). The generation comparison of an isolated run goes the same
way (`generation` writes <run>/evalbox/requests/compare_gen_NNNN.json and exits 3, `box` runs
`box_generation`, `fetch` puts the report under <run>/pipeline/compare/gen_NNNN/); the host command
is `scripts/eval_isolation.sh compare --run NAME --gen G`.

LINEAGE ARMS AND THE PER-MODEL TABLE. A lineage arm named in `common_eval.arms` (E8's `lineage`)
takes part with the training tip after its last generation (`inspect_lineage`), so a
many-generation lineage and a one-generation control (E8's `single-generation`) are compared with
the base model on the same unseen items once both final hashes are fixed. Every report carries
`table`: per model the target-domain accuracy (the standard suite), general retention (with
`common_eval.retention`: the gate halves of the fetched public benchmarks, `RETENTION`), API calls,
tokens and seconds of every suite, and the GPU time its run actually consumed (`gpu_s`).

    scripts/experiments/common_eval.sh E3 [--seeds N]          the step as `rsi experiment` plans it
    python -m rsi.eval.compare experiment E3 [--seeds N] [--dry-run] [--allow-incomplete]
    python -m rsi.eval.compare box --request F | fetch --request F    the isolated variant (see above)
    python -m rsi.eval.compare generation --gen G [--suites revision,tool_use]
    python -m rsi.eval.compare report DIR          recompute DIR/report.json from the result files
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any

from rsi.eval.harness import COST_METRICS, ItemResult, cost_pairs, pair
from rsi.eval.holdout_gen import GENERATOR_VERSION
from rsi.eval.isolation import GateSeed, _prf, commitment_of
from rsi.eval.multiturn import (
    DEFAULT_REVISION_TURNS,
    SUITES,
    TOOL_EVAL_VERSION,
    budget,
    evaluate_suite,
    stratified,
    tool_tasks,
)
from rsi.eval.stats import paired_bounds, token_reduction_bound
from rsi.store.schemas import InferenceConfig, Task, derive_seed

REPO = Path(__file__).resolve().parents[2]
PUBLIC_KEY = b"rsi-common-eval-public-v1"  # PRF key outside the box: the seed is then public once the hashes are
CHUNK_TASKS = 200
MAX_FAILED_FRACTION = 0.02  # of one model's requests in a chunk; above it the chunk is not kept
NO_CANDIDATE_STATUSES = ("insufficient_experiences", "train_diverged")
BASE_LABEL = "base"
SERVE_ROOT = "/ckpt"  # <data root>/ckpt as the vLLM replicas see it (docker/compose.yaml)


class CompareError(RuntimeError):
    pass


# ================================================================ inference settings, one source

def config_path(path: str | os.PathLike[str] | None = None) -> Path:
    """The run configuration an evaluation entry point reads: `path`, else $RSI_CONFIG, else configs/base.yaml."""
    p = Path(path or os.environ.get("RSI_CONFIG") or REPO / "configs" / "base.yaml")
    return p if p.is_absolute() or p.exists() else REPO / p


def standard_inference(path: str | os.PathLike[str] | None = None, *, effort: float | None = None,
                       max_tokens: int | None = None) -> tuple[InferenceConfig, Any]:
    """(`inference.standard` of the run configuration - C_std, what the gate, the common evaluation and
    TRAIN's rollouts use -, the configuration). `effort` / `max_tokens` replace one setting each, for an
    entry point that varies it on purpose (E0's effort sweep); every evaluation entry point starts here."""
    from rsi.orchestrator.config import load_config

    cfg, _ = load_config(config_path(path))
    std = cfg.inference.standard.to_inference_config()
    update = {k: v for k, v in (("reasoning_effort", effort), ("max_tokens", max_tokens)) if v is not None}
    return InferenceConfig(**{**std.model_dump(), **update}), cfg  # validated again


# ================================================================ the four measures

def _mean(xs: Sequence[float]) -> float | None:
    return round(fmean(xs), 6) if xs else None


def measures(results: Sequence[ItemResult]) -> dict:
    """Accuracy and the cost of the items in API calls, generated tokens and seconds: the mean over all
    (item, seed) cells, over the solved cells, and the total divided by the number solved."""
    n = len(results)
    solved = [r for r in results if r.correct]
    out: dict[str, Any] = {"n": n, "solved": len(solved), "accuracy": round(len(solved) / n, 6) if n else None}
    for metric in COST_METRICS:
        values = [float(getattr(r, metric)) for r in results]
        out[metric] = {"mean": _mean(values), "mean_solved": _mean([float(getattr(r, metric)) for r in solved]),
                       "per_solved": round(sum(values) / len(solved), 6) if solved else None}
    out["n_tool_calls_mean"] = _mean([float(r.n_tool_calls) for r in results])
    for flag in ("truncated", "format_violation", "failed"):
        out[flag] = sum(getattr(r, flag) for r in results)
    return out


def compare_sets(cands: Sequence[Sequence[ItemResult]], refs: Sequence[Sequence[ItemResult]], *,
                 alpha: float = 0.05, n_boot: int = 2000) -> dict:
    """`cands` against `refs`, one result list per training seed on each side (paired by position;
    one reference list for all is allowed). Every pair must cover the same (task, seed) cells.

    accuracy   difference cand - ref, macro over domains, with its one-sided lower bound (bootstrap over
               templates and inference seeds; with several training seeds also over those,
               `rsi.eval.l2.difference`)
    <cost>     on the cells both solved: relative saving 1 - cand / ref per domain, macro-averaged, with
               its lower bound (`rsi.eval.stats.token_reduction_bound`: the inference seeds of a task
               stay together, templates are resampled; the pairs of all training seeds are pooled),
               and the means of both sides there PER JOINTLY SOLVED (task, seed) CELL. Positive = the
               candidate is cheaper. Beside them, per side, the solve rate and the mean cost over all
               attempts (`all_attempts`), so that a model whose few solved cells got shorter is seen.
    """
    cands = [list(c) for c in cands]
    refs = [list(r) for r in refs] if refs else []
    if len(refs) == 1 and len(cands) > 1:
        refs = refs * len(cands)
    if not cands or len(cands) != len(refs):
        raise ValueError("need the same non-zero number of result lists on both sides")
    for c, r in zip(cands, refs):
        pair(c, r)  # raises unless both cover the same tasks and seeds
    out: dict[str, Any] = {"n_train_seeds": len(cands), "alpha_one_sided": alpha}
    if len(cands) == 1:
        macro, per = paired_bounds(pair(cands[0], refs[0]), alpha=alpha, n_boot=n_boot)
        out["accuracy"] = {"estimate": round(macro.estimate, 6), "lower": round(macro.lower, 6)}
        out["accuracy_by_domain"] = {d: {"estimate": round(b.estimate, 6), "lower": round(b.lower, 6)}
                                     for d, b in per.items()}
    else:
        from rsi.eval.l2 import (
            difference,  # imported here: the analysis module is only needed for this case
        )

        est = difference(cands, refs, alpha=alpha, n_boot=n_boot)
        out["accuracy"] = {"estimate": round(est.estimate, 6), "lower": round(est.lower, 6),
                           "upper": round(est.upper, 6)}
    cells = [cr for c, r in zip(cands, refs) for cr in _jointly_solved(c, r)]
    for metric in COST_METRICS:
        pairs = [tp for c, r in zip(cands, refs) for tp in cost_pairs(c, r, metric)]
        row: dict[str, Any] = {"jointly_solved_tasks": len(pairs), "jointly_solved_cells": len(cells)}
        row["all_attempts"] = {side: {"solve_rate": round(fmean(float(x.correct) for x in xs), 6),
                                      "mean": round(fmean(float(getattr(x, metric)) for x in xs), 6)}
                               for side, xs in (("cand", [x for c in cands for x in c]),
                                                ("ref", [x for r in refs for x in r])) if xs}
        if pairs:
            # per jointly solved (task, seed) cell: `cost_pairs` sums a task's seeds, so its mean per task
            # grows with the number of inference seeds
            row["cand_mean"] = round(fmean(float(getattr(c, metric)) for c, _ in cells), 6)
            row["ref_mean"] = round(fmean(float(getattr(r, metric)) for _, r in cells), 6)
            try:
                b = token_reduction_bound(pairs, alpha=alpha, n_boot=n_boot)
                row["reduction"] = {"estimate": round(b.estimate, 6), "lower": round(b.lower, 6)}
            except ValueError as e:  # e.g. no cost at all on the reference side
                row["reduction"] = None
                row["note"] = str(e)
        out[f"{metric}_on_jointly_solved"] = row
    return out


def _jointly_solved(cand: Sequence[ItemResult], ref: Sequence[ItemResult]) -> list[tuple[ItemResult, ItemResult]]:
    """The (task, seed) cells both sides solved, as (candidate result, reference result)."""
    by = {(r.task_id, r.seed): r for r in ref}
    return [(c, by[(c.task_id, c.seed)]) for c in cand
            if (c.task_id, c.seed) in by and c.correct and by[(c.task_id, c.seed)].correct]


# ================================================================ the common seed

def common_seed(payload: Mapping[str, Any], secret: bytes | None = None) -> GateSeed:
    """Seed of a common evaluation set, a PRF of `payload` (which names the served hashes of every
    evaluated candidate): it exists only once all of them are fixed. With the eval box's `secret` it is
    the box's HMAC and nobody else can compute it (`rsi.eval.isolation.derive_gate_seed` does the same
    for the gate); without, the key is public. `commitment` is what a report carries."""
    key = PUBLIC_KEY if secret is None else secret
    body = {"payload": dict(payload), "generators": [GENERATOR_VERSION, TOOL_EVAL_VERSION]}
    seed = int.from_bytes(_prf(key, "common-eval-seed", body)[:16], "big")
    salt = _prf(key, "common-eval-commitment-salt", body)
    return GateSeed(seed, salt.hex(), commitment_of(seed, salt))


def inference_seeds(seed: int, n: int) -> list[int]:
    return [derive_seed("common-eval", "infer", seed, i) for i in range(n)]


# ================================================================ items

TARGET = "standard"  # the suite of the target domains: the gate generator's domains, which the gate promotes on
RETENTION = "retention"  # general retention: the gate halves of the fetched public benchmarks (rsi.eval.public_veto)
# A run configuration with a target domain (`domain:`, docs/DOMAINS.md): the operator's evaluation items of its
# holdout role for final comparisons, gate role for per-generation diagnostics. It is
# then the target column of the per-model table; "standard" stays as general ability.
DOMAIN = "domain"


@dataclass(frozen=True)
class Sizes:
    items_per_domain: int  # standard suite (gate split)
    inference_seeds: int
    suites: tuple[str, ...] = SUITES
    revision_items_per_domain: int = 200
    revision_turns: int = DEFAULT_REVISION_TURNS
    tool_per_template: int = 30
    max_tool_calls: int = 16
    retention: bool = False  # also the RETENTION suite
    retention_max_requests: int = 20000  # of one model on the RETENTION suite (stable subsets beyond it)

    def __post_init__(self) -> None:
        if not self.suites or set(self.suites) - set(SUITES) or len(set(self.suites)) != len(self.suites):
            raise ValueError(f"suites must be distinct names of {SUITES}, got {self.suites}")
        if min(self.items_per_domain, self.inference_seeds, self.revision_turns) < 1 or \
                min(self.revision_items_per_domain, self.tool_per_template, self.retention_max_requests) < 1:
            raise ValueError("every size must be >= 1")


def sizes_json(sizes: Sizes) -> dict:
    """`sizes` as a manifest / request records it; the retention fields only when the suite is on
    (manifests written before it existed stay equal)."""
    d = dataclasses.asdict(sizes)
    if not sizes.retention:
        d.pop("retention")
        d.pop("retention_max_requests")
    return d


def build_items(seed: int, sizes: Sizes, exclude: set[str] | frozenset[str] = frozenset(), *,
                bench_root: str | None = None, domain_items: Sequence[Any] | None = None) -> tuple[dict, dict]:
    """(suite -> tasks, information about the draw). Standard items avoid the prompts in `exclude`.
    With `sizes.retention` the RETENTION suite holds the public benchmarks' gate halves found under
    `bench_root` (default: the fetched ones); when there is none, `info["retention"]` says why.
    `domain_items`: the target domain's evaluation items (`rsi.domain.bench`), the DOMAIN suite."""
    from rsi.pipeline.evaluate import (
        fresh_gate,  # the gate's own generator and ledger rules
    )

    out: dict[str, list[Task]] = {}
    info: dict[str, Any] = {}
    if {"standard", "revision"} & set(sizes.suites):
        standard, overlap = fresh_gate(seed, sizes.items_per_domain, exclude)
        info["standard_draw"] = overlap
        if "standard" in sizes.suites:
            out["standard"] = standard
        if "revision" in sizes.suites:
            out["revision"] = stratified(standard, sizes.revision_items_per_domain)
    if "tool_use" in sizes.suites:
        out["tool_use"] = tool_tasks("gate", seed, sizes.tool_per_template)
    if sizes.retention:
        from rsi.eval import public_veto

        vp = public_veto.plan(bench_root, seeds_per_item=sizes.inference_seeds,
                              max_requests=sizes.retention_max_requests, n_models=1)
        info[RETENTION] = {"half": vp.half, "items": {n: len(v) for n, v in sorted(vp.items.items())},
                           "skipped": dict(sorted(vp.skipped.items())), "requests_per_model": vp.n_requests,
                           "available_requests_per_model": vp.available_requests}
        if vp.all_items:
            out[RETENTION] = vp.all_items
        else:
            info[RETENTION]["not_measured"] = "no public benchmark is available to the evaluation"
    if domain_items is not None:
        from rsi.pipeline.evaluate import benchmark_code, prompt_hash

        role = {it.role for it in domain_items}
        if role not in ({"gate"}, {"holdout"}):
            raise CompareError("the domain suite needs one nonempty gate or holdout set")
        if role == {"holdout"} and any(prompt_hash(it.prompt) in exclude for it in domain_items):
            raise CompareError("a fixed domain holdout prompt was already used at a gate")
        out[DOMAIN] = sorted(domain_items, key=lambda it: it.item_id)
        name = out[DOMAIN][0].benchmark
        identity = [benchmark_code([name]), [(it.item_id, it.cluster, prompt_hash(it.prompt)) for it in out[DOMAIN]]]
        info[DOMAIN] = {"benchmark": name, "role": next(iter(role)),
                        "digest": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                        "items": len(out[DOMAIN]), "clusters": len({it.cluster for it in out[DOMAIN]})}
    info["n_items"] = {s: len(t) for s, t in out.items()}
    return out, info


def suite_budget(suite: str, standard: InferenceConfig, sizes: Sizes) -> dict:
    """What bounds one episode of a suite (`rsi.eval.multiturn.budget`, and the RETENTION suite)."""
    if suite == RETENTION:
        return {"suite": suite, "request": standard.model_dump(mode="json"), "max_api_calls": 1,
                "max_tokens_per_episode": standard.max_tokens, "items": "gate halves of the public benchmarks"}
    if suite == DOMAIN:
        return {"suite": suite, "request": standard.model_dump(mode="json"),
                "items": "the target domain's evaluation items; a procedure item is a tool-calling "
                         "episode with the tool-call cap of its procedure"}
    return budget(suite, standard, max_turns=sizes.revision_turns, max_tool_calls=sizes.max_tool_calls)


# ================================================================ models and serving

@dataclass(frozen=True)
class Model:
    label: str  # unique in one evaluation
    name: str  # the model id requested from the replicas
    ckpt: str  # written into every ItemResult
    serve_path: str | None  # adapter directory as the replicas see it; None: the base model
    info: dict = field(default_factory=dict, compare=False)


def _http_models(url: str) -> list[str]:
    from rsi.pipeline.runtime import _http_models as f

    return f(url)


def _http_load(url: str, name: str, path: str) -> None:
    from rsi.pipeline.runtime import _http_load as f

    f(url, name, path)


def _http_unload(url: str, name: str) -> None:
    from rsi.pipeline.runtime import _http_unload as f

    f(url, name)


@dataclass
class Serving:
    """Makes the replicas serve a group of models (adapters loaded at run time, as `Runtime.ensure_served`)."""

    urls: tuple[str, ...]
    base_model: str
    max_loras: int = 2
    list_models: Callable[[str], list[str]] = _http_models
    load: Callable[[str, str, str], None] = _http_load
    unload: Callable[[str, str], None] = _http_unload

    def ensure(self, models: Sequence[Model]) -> None:
        from rsi.pipeline.runtime import ADAPTER_PREFIX

        want = {m.name: m.serve_path for m in models if m.serve_path is not None}
        if len(want) > self.max_loras:
            raise ValueError(f"{len(want)} adapters wanted at once, the replicas hold {self.max_loras}")
        need = set(want) | ({self.base_model} if any(m.serve_path is None for m in models) else set())
        for url in self.urls:
            try:
                served = set(self.list_models(url))
            except Exception as e:
                raise CompareError(f"GET {url}/models failed ({type(e).__name__}: {e}); is the server up?") from e
            for stale in sorted(n for n in served if n.startswith(ADAPTER_PREFIX) and n not in want):
                with contextlib.suppress(Exception):  # best effort, as the pipeline does
                    self.unload(url, stale)
            missing = sorted(set(want) - served)
            for name in missing:
                try:
                    self.load(url, name, want[name])
                except Exception as e:
                    raise CompareError(f"{url} could not load adapter {name} from {want[name]} "
                                       f"({type(e).__name__}: {e})") from e
            if missing:
                served = set(self.list_models(url))
            if need - served:
                raise CompareError(f"{url} does not serve {sorted(need - served)} (it serves {sorted(served)})")


def groups(models: Sequence[Model], max_loras: int) -> list[list[Model]]:
    """Passes over the replicas: at most `max_loras` adapters each; the base model rides in the first."""
    base = [m for m in models if m.serve_path is None]
    adapters = [m for m in models if m.serve_path is not None]
    out = [adapters[i:i + max_loras] for i in range(0, len(adapters), max(1, max_loras))] or [[]]
    out[0] = base + out[0]
    return [g for g in out if g]


def _key(name: str) -> str:
    return name.replace("/", "__")


# ================================================================ evaluation

def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _dump(results: Sequence[ItemResult]) -> bytes:
    return "".join(json.dumps(dataclasses.asdict(r), sort_keys=True) + "\n" for r in results).encode()


def load_results(path: Path) -> list[ItemResult]:
    return [ItemResult(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


SPEND_LOG = "spend.jsonl"  # what every evaluated chunk cost (rsi.orchestrator.ledger reads it)


class SharedResponses:
    """A model client that answers a request it already answered under the same conditions - the same item,
    prompt, inference config, seed, role and level, a first turn without earlier messages or tools - from
    memory instead of asking again (dev instruction 2/2 item 2). In a common evaluation the revision items
    are a subset of the standard items and a revision episode's first turn is exactly the standard request,
    so its first answers are the standard suite's. Physical requests come from the inner client's `usage`;
    `shared_responses` counts the answers reused (an episode's `n_api_calls` still counts them: the calls
    the model needed). Only within one evaluation pass of one model: nothing is reused across models,
    conditions or after an update."""

    def __init__(self, inner: Any):
        self.inner = inner
        self._memo: dict[tuple, Any] = {}
        self.shared = 0

    @staticmethod
    def _key(kw: Mapping[str, Any]) -> tuple | None:
        if kw.get("messages") or kw.get("tools"):
            return None
        cfg = kw["config"]
        return (kw["task_id"], kw["prompt"], json.dumps(cfg.model_dump(mode="json"), sort_keys=True), kw["seed"],
                str(kw.get("role")), kw.get("level", 0), kw.get("ckpt", ""))

    async def complete(self, **kw: Any) -> Any:
        key = self._key(kw)
        if key is not None and key in self._memo:
            self.shared += 1
            return self._memo[key]
        att = await self.inner.complete(**kw)
        if key is not None:
            self._memo[key] = att
        return att

    async def complete_full(self, **kw: Any) -> Any:
        """Passed through (a tool episode's turns carry tools and earlier messages: never reused)."""
        from rsi.serve.client import Completion

        full = getattr(self.inner, "complete_full", None)
        if full is None:
            return Completion(attempt=await self.complete(**kw))
        return await full(**kw)

    def usage(self) -> dict[str, Any]:
        f = getattr(self.inner, "usage", None)
        return {**(dict(f()) if callable(f) else {}), "shared_responses": self.shared}

    async def aclose(self) -> None:
        if (close := getattr(self.inner, "aclose", None)) is not None:
            await close()


def _usage(client: Any) -> dict | None:
    f = getattr(client, "usage", None)
    return dict(f()) if callable(f) else None


def _record_spend(out_dir: Path, suite: str, m: Model, k: int, before: dict | None, client: Any, kept: bool) -> float:
    """One line of `SPEND_LOG`: the GPU seconds of a chunk's requests (`rsi.serve.client.Client.usage`), also
    of a chunk that was not kept (too many failed requests) or was interrupted by an error."""
    after = _usage(client)
    if before is None or after is None:
        return 0.0
    line = {"ts": time.time(), "suite": suite, "model": m.name, "chunk": k, "kept": kept,
            **{key: after[key] - before[key] for key in ("gpu_s", "gpu_s_failed", "wait_s", "n_requests", "n_failed",
                                                          "n_tries", "shared_responses")
               if key in after and key in before}}
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / SPEND_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return float(line.get("gpu_s", 0))


def spend_totals(out_dir: Path) -> dict:
    """The sums of `SPEND_LOG` (what an evaluation directory's requests cost, chunks not kept included)."""
    tot = {"gpu_s": 0.0, "gpu_s_discarded": 0.0, "n_chunks": 0, "n_chunks_discarded": 0, "n_requests": 0,
           "shared_responses": 0}
    p = out_dir / SPEND_LOG
    for line in p.read_text(encoding="utf-8").splitlines() if p.is_file() else ():
        with contextlib.suppress(ValueError, KeyError):
            x = json.loads(line)
            tot["gpu_s"] += float(x["gpu_s"])
            tot["n_chunks"] += 1
            tot["n_requests"] += int(x.get("n_requests") or 0)
            tot["shared_responses"] += int(x.get("shared_responses") or 0)
            if not x.get("kept", True):
                tot["gpu_s_discarded"] += float(x["gpu_s"])
                tot["n_chunks_discarded"] += 1
    return tot


def evaluate_models(models: Sequence[Model], items: Mapping[str, list[Task]], *, standard: InferenceConfig,
                    seeds: Sequence[int], sizes: Sizes, out_dir: Path, serving: Serving,
                    client_factory: Callable[[str], Any], concurrency: int = 256,
                    on_spend: Callable[[float], None] | None = None) -> dict[str, dict[str, list]]:
    """Every model on every suite's items with the same seeds and config. A model id that two labels share
    (the same adapter) is evaluated once. Finished (suite, model, chunk) files under out_dir/chunks are
    kept, so a rerun only evaluates what is missing; within a pass the models' chunks are interleaved on
    the same replicas so that they see the same load. Returns suite -> label -> results."""
    seeds = list(seeds)
    # begin supplied a fresh allowance net of earlier attempts. Preserve their
    # cost in the export, while enforcing this allowance on new work only.
    limit = float(os.environ.get("RSI_ENTRY_GPU_S", "inf"))
    previous = spend_totals(out_dir)["gpu_s"] if on_spend else 0.0
    spent = 0.0

    def check_limit() -> None:
        if not spent < limit:
            raise CompareError(f"common evaluation exhausted GPU budget: {spent:g} of {limit:g} GPU-s")

    unique: dict[str, Model] = {}
    for m in models:
        unique.setdefault(m.name, m)
    chunked = {s: [ts[i:i + CHUNK_TASKS] for i in range(0, len(ts), CHUNK_TASKS)] for s, ts in items.items()}

    def path(suite: str, m: Model, k: int) -> Path:
        return out_dir / "chunks" / suite / f"{_key(m.name)}-{k:05d}.jsonl"

    async def one(client: Any, suite: str, m: Model, k: int, chunk: list[Task]) -> None:
        nonlocal spent
        p = path(suite, m, k)
        if p.is_file():  # kept from an earlier run: reused, not computed again (and not charged again)
            return
        before, kept = _usage(client), False
        try:
            if suite in (RETENTION, DOMAIN):  # benchmark items, scored by their own adapters
                from rsi.eval.benchmarks.runner import evaluate_bench

                res = await evaluate_bench(client, chunk, standard, seeds, m.ckpt, concurrency=min(concurrency, 64))
            else:
                res = await evaluate_suite(client, suite, chunk, standard, seeds, m.ckpt, concurrency=concurrency,
                                           max_turns=sizes.revision_turns, max_tool_calls=sizes.max_tool_calls)
            n_failed = sum(r.failed for r in res)
            if n_failed > MAX_FAILED_FRACTION * len(res):
                raise CompareError(f"{n_failed} of {len(res)} {suite} requests for {m.label} ({m.name!r}) failed, "
                                   f"e.g. {next(r.error for r in res if r.failed)!r}; rerun to continue from this chunk")
            _write(p, _dump(res))
            kept = True
        finally:  # the experiment's GPU ledger counts every chunk's cost (rsi.orchestrator.ledger)
            spent += _record_spend(out_dir, suite, m, k, before, client, kept)
            if on_spend:
                on_spend(previous + spent)

    async def run(group: list[Model]) -> None:
        # the revision suite's first turns are the standard suite's requests: answered once (`SharedResponses`)
        clients = {m.name: SharedResponses(client_factory(m.name)) for m in group}
        try:
            for suite, chunks in chunked.items():
                for k, chunk in enumerate(chunks):
                    check_limit()
                    await asyncio.gather(*[one(clients[m.name], suite, m, k, chunk) for m in group])
                    check_limit()  # an overrun in the final chunk also fails the command
        finally:
            for c in clients.values():
                if (close := getattr(c, "aclose", None)) is not None:
                    await close()

    for group in groups(list(unique.values()), serving.max_loras):
        if any(not path(s, m, k).is_file() for m in group for s, cs in chunked.items() for k in range(len(cs))):
            serving.ensure(group)
            asyncio.run(run(group))

    out: dict[str, dict[str, list]] = {}
    for suite, chunks in chunked.items():
        out[suite] = {}
        for m in models:
            src = unique[m.name]
            res = [r for k in range(len(chunks)) for r in load_results(path(suite, src, k))]
            out[suite][m.label] = res if src.ckpt == m.ckpt else [dataclasses.replace(r, ckpt=m.ckpt) for r in res]
            _write(out_dir / suite / f"{m.label}.jsonl", _dump(out[suite][m.label]))
    return out


def run_common(models: Sequence[Model], *, seed: GateSeed, exclude: set[str] | frozenset[str], sizes: Sizes,
               standard: InferenceConfig, out_dir: Path, serving: Serving, client_factory: Callable[[str], Any],
               manifest: Mapping[str, Any], concurrency: int = 256,
               on_spend: Callable[[float], None] | None = None,
               bench_root: str | None = None, domain_items: Sequence[Any] | None = None) -> dict[str, dict[str, list]]:
    """Draw the items of `seed`, write the manifest (refusing a directory that holds another evaluation)
    and evaluate. The seed itself is not written; the manifest has its commitment."""
    labels = [m.label for m in models]
    if len(set(labels)) != len(labels):
        raise ValueError("model labels must be unique")
    if (domain_items is not None and manifest.get("kind") == "experiment"
            and (not domain_items or list(domain_items) != domain_holdout(domain_items[0].benchmark))):
        raise CompareError("a final experiment must use its complete fixed domain holdout")
    items, info = build_items(seed.seed, sizes, exclude, bench_root=bench_root, domain_items=domain_items)
    seeds = inference_seeds(seed.seed, sizes.inference_seeds)
    full = {**manifest, "commitment": seed.commitment, "inference": standard.model_dump(mode="json"),
            "budgets": {s: suite_budget(s, standard, sizes) for s in items},
            "sizes": sizes_json(sizes), "items": info, "n_excluded_prompts": len(exclude),
            "models": [{"label": m.label, "name": m.name, "ckpt": m.ckpt, **m.info} for m in models]}
    mpath = out_dir / "manifest.json"
    if mpath.is_file():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        keep = {k: v for k, v in old.items() if k not in ("written_at",)}
        if keep != json.loads(json.dumps(full)):
            raise CompareError(f"{out_dir} holds an evaluation with another manifest; remove it or use another "
                               "directory")
    else:
        _write(mpath, json.dumps({**full, "written_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                                 indent=1, sort_keys=True).encode())
    return evaluate_models(models, items, standard=standard, seeds=seeds, sizes=sizes, out_dir=out_dir,
                           serving=serving, client_factory=client_factory, concurrency=concurrency, on_spend=on_spend)


def read_results(out_dir: Path) -> tuple[dict, dict[str, dict[str, list]]]:
    """(manifest, suite -> label -> results) of a finished evaluation directory."""
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    res: dict[str, dict[str, list]] = {}
    for suite in manifest["budgets"]:
        res[suite] = {}
        for m in manifest["models"]:
            p = out_dir / suite / f"{m['label']}.jsonl"
            if not p.is_file():
                raise FileNotFoundError(f"{p} is missing: the evaluation did not finish")
            res[suite][m["label"]] = load_results(p)
    return manifest, res


# ================================================================ reports

def comparisons(manifest: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """(name, arm, reference) of an experiment's evaluation: every non-control arm against every control
    arm, and every arm against the base model. A generation's: the candidate against its parent."""
    if manifest.get("kind") == "generation":
        return [("cand vs parent", "cand", "parent")]
    arms = manifest.get("arms", {})
    controls = [a for a, v in arms.items() if v.get("control")]
    out = [(f"{a} vs {c}", a, c) for a in arms for c in controls if a != c and not arms[a].get("control")]
    return out + [(f"{a} vs {BASE_LABEL}", a, BASE_LABEL) for a in arms]


def _by_seed(manifest: Mapping[str, Any], arm: str) -> dict[int, str]:
    return {m["train_seed"]: m["label"] for m in manifest["models"] if m.get("arm") == arm}


def build_report(manifest: Mapping[str, Any], results: Mapping[str, Mapping[str, list]], *, alpha: float = 0.05,
                 n_boot: int = 2000) -> dict:
    """The four measures of every model and suite and the paired comparisons of `comparisons`."""
    report: dict[str, Any] = {k: manifest.get(k) for k in ("kind", "experiment", "run", "gen", "commitment",
                                                             "seed_kind", "inference", "budgets", "complete",
                                                             "missing", "arms_trained_at_another_inference")
                              if k in manifest}
    report["alpha_one_sided"] = alpha
    report["suites"] = {}
    for suite, by_label in results.items():
        block: dict[str, Any] = {"measures": {label: measures(rs) for label, rs in by_label.items()},
                                 "comparisons": {}}
        for name, a, ref in comparisons(manifest):
            if manifest.get("kind") == "generation":
                cands, refs = [by_label[a]], [by_label[ref]]
                per_seed = {}
            else:
                sa = _by_seed(manifest, a)
                if ref == BASE_LABEL:
                    seeds = sorted(sa)
                    cands, refs = [by_label[sa[s]] for s in seeds], [by_label[BASE_LABEL]]
                    pairs = {s: (sa[s], BASE_LABEL) for s in seeds}
                else:
                    sr = _by_seed(manifest, ref)
                    seeds = sorted(set(sa) & set(sr))
                    cands, refs = [by_label[sa[s]] for s in seeds], [by_label[sr[s]] for s in seeds]
                    pairs = {s: (sa[s], sr[s]) for s in seeds}
                if not seeds:
                    block["comparisons"][name] = {"note": "no training seed that both have"}
                    continue
                per_seed = {str(s): compare_sets([by_label[x]], [by_label[y]], alpha=alpha, n_boot=n_boot)
                            for s, (x, y) in pairs.items()} if len(seeds) > 1 else {}
            row = compare_sets(cands, refs, alpha=alpha, n_boot=n_boot)
            if per_seed:
                row["per_train_seed"] = per_seed
            block["comparisons"][name] = row
        report["suites"][suite] = block
    report["table"] = model_table(manifest, report["suites"])
    return report


def model_table(manifest: Mapping[str, Any], suites: Mapping[str, Any]) -> dict:
    """One row per evaluated model, every number from the same items, inference seeds and inference
    config: accuracy on the target domains (the TARGET suite), general retention (the RETENTION suite,
    or why it was not measured), the mean API calls, generated tokens and seconds per episode of every
    suite (and per solved episode), and the GPU time that produced the model - what its run actually
    consumed (`gpu_s` of the model's entry: the run's budget ledgers, `rsi.eval.l2.run_gpu_seconds`;
    0 for the base model, which nothing trained)."""
    rows: dict[str, Any] = {}
    for m in manifest.get("models", []):
        label = m["label"]
        meas = {s: b["measures"][label] for s, b in suites.items() if label in b["measures"]}
        row: dict[str, Any] = {k: m[k] for k in ("arm", "train_seed", "run", "driver", "status", "gen", "candidate")
                               if m.get(k) is not None}
        row["target_accuracy"] = (meas.get(DOMAIN if DOMAIN in suites else TARGET) or {}).get("accuracy")
        if DOMAIN in suites:
            row["general_accuracy"] = (meas.get(TARGET) or {}).get("accuracy")
        row["retention_accuracy"] = (meas.get(RETENTION) or {}).get("accuracy")
        for metric in COST_METRICS:
            row[metric] = {s: x[metric]["mean"] for s, x in meas.items()}
            row[f"{metric}_per_solved"] = {s: x[metric]["per_solved"] for s, x in meas.items()}
        gpu = 0.0 if m.get("status") == "base" else m.get("gpu_s")
        row["gpu_s"] = gpu
        row["gpu_h"] = None if gpu is None else round(gpu / 3600, 4)
        rows[label] = row
    info = (manifest.get("items") or {}).get(RETENTION)
    if RETENTION in suites:
        retention = "measured"
    elif info is not None:
        retention = f"not measured: {info.get('not_measured', 'no item')}"
    else:
        retention = "not requested (common_eval.retention is off)"
    target = DOMAIN if DOMAIN in suites else (TARGET if TARGET in suites else None)
    return {"target_suite": target, "retention": retention, "rows": rows}


# ================================================================ experiments

def _experiment_base_config(spec: Any) -> Path:
    """The run configuration every generation arm starts from (`--config` of the experiment's args)."""
    args = list(spec.args)
    paths = {REPO / args[args.index("--config") + 1] if "--config" in args else REPO / "configs" / "base.yaml"}
    for arm in spec.all_arms().values():
        if "--config" in arm.args:
            paths.add(REPO / arm.args[arm.args.index("--config") + 1])
    if len(paths) != 1:
        raise CompareError(f"experiment {spec.id}: the arms start from different run configurations "
                           f"{sorted(map(str, paths))}; there is no common inference config to evaluate them at")
    return paths.pop()


def experiment_arms(spec: Any, only: Sequence[str] = ()) -> list[str]:
    """The arms the common evaluation covers: `only`, else every runnable generation arm. A lineage arm
    takes part when it is named: its model is the training tip after its last generation."""
    arms = spec.all_arms()
    names = list(only) or [n for n, a in arms.items() if not a.needs and (a.driver or spec.driver) == "generation"]
    for n in names:
        if n not in arms:
            raise CompareError(f"experiment {spec.id} has no arm {n!r}")
        if (arms[n].driver or spec.driver) not in ("generation", "lineage"):
            raise CompareError(f"experiment {spec.id}, arm {n}: only generation and lineage arms build a model "
                               "to compare")
    return names


def _last_status(root: Path, gen: int) -> str | None:
    from rsi.orchestrator.state_machine import gen_dir

    p = gen_dir(root, gen) / "run_log.jsonl"
    last = None
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("event") == "generation_end":
                last = rec.get("status")
    return last


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class ArmRun:
    arm: str
    train_seed: int
    run: str
    gen: int
    status: str  # candidate | no_candidate | missing
    detail: str = ""
    ckpt: str | None = None
    adapter_hash: str | None = None
    served_hash: str | None = None
    base_model: str | None = None
    inference: dict | None = None  # the run's own standard config
    isolated: bool = False  # the run evaluated in the eval box
    driver: str = "generation"  # "lineage": the model is the training tip after the last generation
    gpu_s: float | None = None  # what the run actually consumed (rsi.eval.l2.run_gpu_seconds)
    track: str = "A"  # rsi.store.schemas.Track value of the run (Track A unless its configuration says otherwise)


def _read_run(out: ArmRun, root: Path) -> None:
    """The run configuration's facts (base model, standard inference, isolation) and the GPU time the
    run consumed, into `out`."""
    from rsi.eval.l2 import run_gpu_seconds

    conf = root / "config" / "base.yaml"
    if conf.is_file():
        from rsi.orchestrator.config import ConfigError, load_config

        try:
            from rsi.pipeline.evaluate import isolation_enabled

            cfg, _ = load_config(conf, str(root))
            out.base_model = cfg.base_model
            out.inference = cfg.inference.standard.to_inference_config().model_dump(mode="json")
            out.isolated = isolation_enabled(cfg)
            out.track = cfg.track.value
        except (ConfigError, OSError) as e:  # what it trained at is then unknown; the candidate still counts
            out.detail = f"its run configuration cannot be read ({e})"
    out.gpu_s = run_gpu_seconds(root)["gpu_s"]


def inspect_run(data_root: Path, arm: str, train_seed: int, run: str, gen: int) -> tuple[ArmRun, set[str]]:
    """What one arm run left: its candidate (or why it has none), and the prompt hashes of every gate
    it drew up to and including generation `gen`."""
    from types import SimpleNamespace

    from rsi.orchestrator.generation import Lineage
    from rsi.pipeline.evaluate import earlier_gate_prompts
    from rsi.pipeline.meta import built_ckpt
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    root = data_root / "pipeline" / run
    out = ArmRun(arm, train_seed, run, gen, "missing")
    if not (root / "index.sqlite").is_file():
        out.detail = "the run was never started"
        return out, set()
    _read_run(out, root)
    reg = Registry(root)
    try:
        rt = SimpleNamespace(root=root, registry=reg, artifacts=ArtifactStore(root), lineage=Lineage(reg))
        exclude = earlier_gate_prompts(rt, gen + 1, write=False)
        ckpt = built_ckpt(rt, gen)
        if ckpt is not None:
            ck = rt.lineage.checkpoint(ckpt)
            out.status, out.ckpt, out.adapter_hash, out.served_hash = "candidate", ckpt, ck.adapter_hash, ck.served_hash
            return out, exclude
    finally:
        reg.close()
    status = _last_status(root, gen)
    if status in NO_CANDIDATE_STATUSES:
        out.status, out.detail = "no_candidate", f"generation {gen} ended {status}: the arm's model is its parent"
    else:
        out.detail = f"generation {gen} has no candidate yet (last end: {status or 'none'})"
    return out, exclude


def lineage_gens(spec: Any, arm: Any) -> int | None:
    """The `--gens N` a lineage arm runs (scripts/run_lineage.sh: generations 0 .. N-1)."""
    args = [*spec.args, *arm.args]
    return int(args[args.index("--gens") + 1]) if "--gens" in args else None


def inspect_lineage(data_root: Path, arm: str, run: str, n_gens: int | None) -> tuple[ArmRun, set[str]]:
    """What a lineage arm left: the training tip after its last generation (M_N after N generations:
    the last built candidate, whether its gate confirmed it or not; the base model if none was built),
    once `n_gens` generations are over - else `missing`. A lineage a former rule stopped early (four
    rejections in a row) has not reached its final generation and is missing too: its last model is
    not reported as the final one. `gen` is that last generation; the prompt hashes are those of every
    gate the lineage drew."""
    from types import SimpleNamespace

    from rsi.orchestrator.generation import Lineage
    from rsi.orchestrator.state_machine import read_manifest
    from rsi.pipeline.evaluate import earlier_gate_prompts
    from rsi.pipeline.meta import adopted_after, generation_over, last_run_end
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry
    from rsi.store.schemas import Track

    root = data_root / "pipeline" / run
    out = ArmRun(arm, 0, run, -1, "missing", driver="lineage")
    if not (root / "index.sqlite").is_file():
        out.detail = "the run was never started"
        return out, set()
    _read_run(out, root)
    reg = Registry(root)
    try:
        rt = SimpleNamespace(root=root, registry=reg, artifacts=ArtifactStore(root), lineage=Lineage(reg),
                             config=SimpleNamespace(track=Track(out.track)))
        started = sorted(int(p.name[4:]) for p in (root / "orchestrator").glob("gen_[0-9]*")
                         if read_manifest(root, int(p.name[4:])) is not None)
        if not started:
            out.detail = "no generation was started"
            return out, set()
        last = started[-1]
        over = generation_over(rt, last)
        if not over or (n_gens is not None and last < n_gens - 1):
            end = last_run_end(root, last)
            stopped = " (stopped there by a former rule; `rsi next` continues it)" \
                if end is not None and end.get("status") == "stopped" else ""
            out.detail = (f"{last + 1 if over else last} of {n_gens or '?'} generations are over{stopped}; the "
                          "lineage's final model is not fixed yet")
            return out, set()
        ckpt = adopted_after(rt, last)
        ck = rt.lineage.checkpoint(ckpt)
        out.gen, out.status, out.ckpt, out.adapter_hash, out.served_hash = last, "candidate", ckpt, ck.adapter_hash, \
            ck.served_hash
        out.detail = f"the training tip after generation {last}"
        return out, earlier_gate_prompts(rt, last + 1, write=False)
    finally:
        reg.close()


def experiment_plan(spec: Any, data_root: Path, *, seeds: int | None = None,
                    arms: Sequence[str] = ()) -> tuple[list[ArmRun], set[str]]:
    """Every (arm, training seed) run of the experiment as `rsi experiment` names them (a lineage arm:
    its one run `<id>-<arm>`), and the union of their gates' prompt hashes."""
    all_arms = spec.all_arms()
    runs, exclude = [], set()
    for name in experiment_arms(spec, arms):
        a = all_arms[name]
        if (a.driver or spec.driver) == "lineage":
            r, ex = inspect_lineage(data_root, name, f"{spec.id}-{name}", lineage_gens(spec, a))
            runs.append(r)
            exclude |= ex
            continue
        for s in range(seeds or a.seeds or spec.seeds):
            r, ex = inspect_run(data_root, name, s, f"{spec.id}-{name}-s{s}", s)
            runs.append(r)
            exclude |= ex
    return runs, exclude


def experiment_models(runs: Sequence[ArmRun], base_model: str, data_root: Path,
                      serve_root: str = SERVE_ROOT) -> list[Model]:
    """The base model and one model per (arm, seed): its candidate, or the base model when it has none.
    Every candidate's served file is checked against the hash its run registered."""
    from rsi.pipeline.runtime import adapter_name, adapter_rel

    models = [Model(BASE_LABEL, base_model, BASE_LABEL, None, {"status": "base"})]
    for r in runs:
        info = {"arm": r.arm, "train_seed": r.train_seed, "run": r.run, "gen": r.gen, "status": r.status,
                "served_hash": r.served_hash, "candidate": r.ckpt, "driver": r.driver, "gpu_s": r.gpu_s}
        if r.status == "no_candidate" or r.adapter_hash is None:
            if r.status == "candidate":  # a candidate without an adapter is the base model itself
                info["status"] = "candidate_is_base"
            models.append(Model(f"{r.run}", base_model, f"{r.run}:{BASE_LABEL}", None, info))
            continue
        rel = adapter_rel(r.adapter_hash)
        local = data_root / "ckpt" / "pipeline" / r.run / rel / "vllm" / "adapter_model.safetensors"
        if not local.is_file():
            raise CompareError(f"{r.run}: the served adapter {local} is missing")
        got = _sha256(local)
        if got != r.served_hash:
            raise CompareError(f"{r.run}: {local} has sha256 {got[:16]}, but the run registered served hash "
                               f"{str(r.served_hash)[:16]} for {r.ckpt}; the adapter changed after BUILD")
        models.append(Model(r.run, adapter_name(r.adapter_hash), r.ckpt or r.run,
                            f"{serve_root}/pipeline/{r.run}/{rel}/vllm", info))
    return models


def _common_eval_settings(spec: Any) -> Any:
    ce = getattr(spec, "common_eval", None)
    if ce is not None:
        return ce
    from rsi.orchestrator.config import CommonEvalSpec

    return CommonEvalSpec()


def _sizes(ce: Any, cfg: Any, overrides: Mapping[str, Any]) -> Sizes:
    from rsi.pipeline.runtime import tool_call_cap

    get = lambda k: overrides.get(k) if overrides.get(k) is not None else getattr(ce, k)
    seeds = get("inference_seeds") or cfg.gate.seeds_per_item
    items = get("items_per_domain") or cfg.gate.items_per_domain
    design = getattr(ce, "power", None)
    if design is not None and overrides.get("items_per_domain") is None:  # sized from what it must detect
        from rsi.eval.holdout_gen import DOMAINS
        from rsi.eval.sizing import discordance_of, items_needed, per_group

        items = per_group(items_needed(design, seeds=seeds, discordance=discordance_of(design)), len(DOMAINS),
                          design.min_items)
    return Sizes(items_per_domain=items,
                 inference_seeds=seeds,
                 suites=tuple(get("suites")), revision_items_per_domain=get("revision_items_per_domain"),
                 revision_turns=get("revision_turns"), tool_per_template=get("tool_per_template"),
                 max_tool_calls=tool_call_cap(cfg), retention=bool(getattr(ce, "retention", False)),
                 retention_max_requests=getattr(ce, "retention_max_requests", 20000))


def _urls(a: argparse.Namespace, cfg: Any) -> tuple[str, ...]:
    raw = a.urls or os.environ.get("RSI_REPLICA_URLS") or ""
    urls = tuple(u.strip() for u in raw.split(",") if u.strip())
    return urls or tuple(cfg.replicas.urls)


def _isolation_refusal(cfg: Any, what: str, boxed: bool = False) -> str | None:
    """Why this evaluation may not run here: the configuration (or, `boxed`, the experiment) evaluates in the box."""
    from rsi.pipeline.evaluate import isolation_enabled

    if boxed or isolation_enabled(cfg):
        return (f"{what}: evaluation is isolated in the eval box (eval.isolation.enabled); items and per-item results "
                "may not be produced outside it")
    return None


EXIT_BOXED = 3  # `experiment`: the evaluation is isolated; the box request is written (its path on stdout)
REQUEST_VERSION = 1


def request_path(top: Path) -> Path:
    return top / "request.json"


def outbox_name(experiment: str) -> str:
    return f"common_eval/{experiment}.json"


def _experiment_cmd(a: argparse.Namespace) -> int:
    from rsi.orchestrator.config import load_config, load_experiment
    from rsi.pipeline.runconfig import derive
    from rsi.store.artifacts import data_root as default_root
    from rsi.store.schemas import Track

    spec = load_experiment(a.id)
    ce = _common_eval_settings(spec)
    root = Path(a.data_root) if a.data_root else default_root()
    top = Path(a.out) if a.out else root / "experiments" / spec.id / "common_eval"
    conf = derive(_experiment_base_config(spec), top / "config", list(spec.overrides))
    cfg, _ = load_config(conf, str(root))
    if cfg.track != Track.a:  # E5: 1-pass students, then each teacher condition at its pass count, verified
        from rsi.eval.trackb_compare import trackb_experiment

        return trackb_experiment(a, spec, ce, cfg, conf, root, top)
    if getattr(a, "teacher_passes", None) is not None:
        print("rsi.eval.compare: --teacher-passes is for Track B experiments", file=sys.stderr)
        return 1
    runs, exclude = experiment_plan(spec, root, seeds=a.seeds, arms=tuple(ce.arms))
    # a formal experiment's arms evaluate in the eval box (rsi.cli.formal_problems), so does their comparison
    boxed = _isolation_refusal(cfg, f"experiment {spec.id}",
                               getattr(spec, "formal", False) or any(r.isolated for r in runs)) is not None
    missing = [r for r in runs if r.status == "missing"]
    for r in runs:
        print(f"  {r.run}: {r.status}" + (f" {r.ckpt}" if r.ckpt else "") + (f" - {r.detail}" if r.detail else ""),
              file=sys.stderr)
    if missing and not a.allow_incomplete:
        print(f"rsi.eval.compare: {len(missing)} of {len(runs)} arm runs are not finished; the common set is drawn "
              "once every candidate is fixed (--allow-incomplete evaluates the finished ones)", file=sys.stderr)
        return 2
    runs = [r for r in runs if r.status != "missing"]
    if not runs:
        print("rsi.eval.compare: no arm run to evaluate", file=sys.stderr)
        return 2
    wrong = sorted({r.run for r in runs if r.base_model not in (None, cfg.base_model)})
    if wrong:
        print(f"rsi.eval.compare: runs {wrong} trained another base model than {cfg.base_model}", file=sys.stderr)
        return 1
    standard = cfg.inference.standard.to_inference_config()
    sizes = _sizes(ce, cfg, {"items_per_domain": a.items_per_domain, "inference_seeds": a.inference_seeds,
                             "suites": tuple(a.suites.split(",")) if a.suites else None})
    other = sorted(r.arm for r in runs if r.inference is not None and r.inference != standard.model_dump(mode="json"))
    arms = {n: {"control": spec.all_arms()[n].control} for n in dict.fromkeys(r.arm for r in runs)}
    if boxed:
        return _write_request(spec.id, cfg, runs, sizes, top, a, root=root, complete=not missing,
                              missing=[r.run for r in missing], arms=arms, other=sorted(set(other)))
    hashes = sorted({r.served_hash for r in runs if r.status == "candidate" and r.served_hash})
    seed = common_seed({"experiment": spec.id, "base_model": cfg.base_model, "served": hashes})
    out_dir = top / seed.commitment[:16]
    models = experiment_models(runs, cfg.base_model, root, a.serve_root)
    manifest = {"kind": "experiment", "experiment": spec.id, "seed_kind": "public", "seed": seed.seed,
                "complete": not missing, "missing": [r.run for r in missing], "arms": arms,
                "arms_trained_at_another_inference": sorted(set(other)), "run_config": str(conf)}
    if a.dry_run:
        print(json.dumps({"out_dir": str(out_dir), "commitment": seed.commitment, "sizes": dataclasses.asdict(sizes),
                          "inference": standard.model_dump(mode="json"), "n_excluded_prompts": len(exclude),
                          "models": [{"label": m.label, "name": m.name, **m.info} for m in models]}, indent=1))
        return 0
    serving = Serving(_urls(a, cfg), cfg.base_model, max_loras=int(os.environ.get("RSI_MAX_LORAS") or 2))
    concurrency = int(os.environ.get("RSI_MAX_CONCURRENCY") or 256)
    factory = _client_factory(serving.urls, concurrency)
    results = run_common(models, seed=seed, exclude=exclude, sizes=sizes, standard=standard, out_dir=out_dir,
                         serving=serving, client_factory=factory, manifest=manifest, concurrency=concurrency,
                         domain_items=domain_items(cfg))
    report = build_report(json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")), results,
                          alpha=a.alpha, n_boot=a.n_boot)
    _write(out_dir / "report.json", json.dumps(report, indent=1, sort_keys=True).encode())
    _write(top / "latest.json", json.dumps({"dir": str(out_dir), "commitment": seed.commitment,
                                            "complete": not missing}, indent=1).encode())
    print(json.dumps(_headline(report), indent=1))
    return 0


def domain_holdout(name: str) -> list:
    """Only the import's dedicated, cluster-disjoint final set. Never borrow from gate or sealed."""
    from rsi.domain import bench
    from rsi.pipeline.evaluate import prompt_hash

    registered = bench.registered(name)
    items = registered.items if registered else []
    holdout = [it for it in items if it.role == "holdout"]
    if not holdout:
        raise CompareError(f"{name}: no fixed holdout. Import a profile with splits.holdout and sources "
                           "allowing holdout before the experiment")
    other = [it for it in items if it.role != "holdout"]
    for key_of in (lambda it: it.item_id, lambda it: it.cluster, lambda it: prompt_hash(it.prompt)):
        if {key_of(it) for it in other}.intersection(key_of(it) for it in holdout):
            raise CompareError(f"{name}: holdout overlaps another role by item, source cluster or prompt")
    return sorted(holdout, key=lambda it: it.item_id)


def domain_items(cfg: Any, package_dir: Any = None, profile: Any = None, *, generation: bool = False) -> list | None:
    """The holdout (gate for generation diagnostics) of the target domain (registered from its evaluation package:
    the local one, or `package_dir` in the eval box), None without a domain. `CompareError` when the run
    has a domain whose package cannot be read here."""
    if getattr(cfg, "domain", None) is None:
        return None
    from rsi.eval.benchmarks import target
    from rsi.orchestrator.config import ConfigError
    from rsi.pipeline.runtime import load_domain_benchmark

    try:
        name = load_domain_benchmark(cfg, package_dir, profile)
    except ConfigError as e:
        raise CompareError(str(e)) from e
    if name is None:
        raise CompareError("the target domain's evaluation package is not readable here; import it (`rsi domain "
                           "import`, with --to-box for an isolated experiment)")
    return target.gate_items(name) if generation else domain_holdout(name)


# ================================================================ experiments in the eval box

def _write_request(exp: str, cfg: Any, runs: Sequence[ArmRun], sizes: Sizes, top: Path, a: argparse.Namespace, *,
                   root: Path, complete: bool, missing: list[str], arms: dict, other: list[str]) -> int:
    """Dev side of an isolated experiment: who the box is to evaluate (public facts only - runs, checkpoint
    ids, served hashes and where the served adapter files are; the configuration as the dev side has it,
    which the box compares with its own pinned copy). Exit `EXIT_BOXED`, the request's path on stdout."""
    from rsi.eval.isolation import result_config
    from rsi.pipeline.runtime import adapter_rel

    raw = os.environ.get("RSI_EVAL_REPLICA_URLS") or ""
    urls = [u.strip() for u in raw.split(",") if u.strip()] or list(cfg.eval.isolation.replica_urls or [])
    if not urls:
        print(f"rsi.eval.compare: experiment {exp} evaluates in the eval box, on evaluation replicas of their own: "
              "name them in RSI_EVAL_REPLICA_URLS (or eval.isolation.replica_urls)", file=sys.stderr)
        return 1
    models = []
    for r in runs:
        path = None
        if r.status == "candidate" and r.adapter_hash is not None:  # as the box sees it: the data root is mounted alike
            path = str((root / "ckpt" / "pipeline" / r.run / adapter_rel(r.adapter_hash) / "vllm").resolve())
        models.append({"label": r.run, "arm": r.arm, "train_seed": r.train_seed, "run": r.run, "gen": r.gen,
                       "status": r.status if path or r.status != "candidate" else "candidate_is_base",
                       "ckpt": r.ckpt, "served_hash": r.served_hash, "path": path, "driver": r.driver,
                       "gpu_s": r.gpu_s})
    request = {"v": REQUEST_VERSION, "experiment": exp, "config": result_config(cfg), "models": models,
               "domain": cfg.domain_pin() if cfg.domain is not None else None,
               "sizes": {k: v for k, v in sizes_json(sizes).items() if k != "max_tool_calls"},
               "arms": arms, "complete": complete, "missing": missing, "arms_trained_at_another_inference": other,
               "replica_urls": urls}
    path = request_path(top)
    if a.dry_run:
        print(json.dumps(request, indent=1))
        return 0
    _write(path, json.dumps(request, indent=1, sort_keys=True).encode())
    print(f"rsi.eval.compare: experiment {exp} evaluates in the eval box; request {path} (scripts/experiments/"
          "common_eval.sh runs the box and fetches its report)", file=sys.stderr)
    print(f"request {path}")
    return EXIT_BOXED


@dataclass
class _BoxGroups:
    """`Serving` for `evaluate_models` inside the box: the box's own admitted copies (`BoxServing`)."""

    box: Any
    admitted: dict[str, Any]  # served name -> Admitted
    base_model: str

    @property
    def max_loras(self) -> int:
        return self.box.max_loras

    def ensure(self, models: Sequence[Model]) -> None:
        adapters = {m.name: self.admitted[m.name] for m in models if m.serve_path is not None}
        self.box.ensure(list(adapters.values()), self.base_model if any(m.serve_path is None for m in models) else None)


def box_common(store: Any, request: Mapping[str, Any], *, serving: Any, client_factory: Callable[[str], Any],
               spec: Any = None, accept_config: bool = False, concurrency: int = 256) -> tuple[dict, str]:
    """The common evaluation of an experiment inside the eval box (PLAN §4.9). Every candidate enters as the
    box's own checked copy (`BoxServing.admit`) and must have the served hash its run registered; the seed is
    an HMAC under the box secret of the sorted admitted hashes (`common_seed`); the problems of every gate
    the arm runs drew in the box are left out; the inference config is the box's pinned copy of the
    experiment's configuration. Items and per-item results stay in the protected store
    (common_eval/<experiment>/<commitment[:16]>/); what leaves is the aggregate report (`build_report`: the
    four measures and the paired comparisons, a commitment to the seed), exported to the outbox under
    `outbox_name(experiment)`. Returns (report, outbox name)."""
    from rsi.eval import isolation as iso
    from rsi.pipeline.evaluate import box_earlier_gate_prompts

    if request.get("v") != REQUEST_VERSION:
        raise iso.IsolationError(f"unsupported request version {request.get('v')!r}")
    exp = iso.check_name(request["experiment"], "experiment")
    pinned = store.pin(f"config/experiment.{exp}", request["config"], accept_change=accept_config)
    cfg = iso.config_from_pin(pinned)
    base_model = cfg.base_model
    entries, exclude = [], set()
    for e in request["models"]:
        run = iso.check_name(e["run"], "run")
        info = {k: e.get(k) for k in ("arm", "train_seed", "run", "gen", "status", "served_hash", "driver", "gpu_s")}
        info["candidate"] = e.get("ckpt")
        exclude |= box_earlier_gate_prompts(store, run, int(e["gen"]) + 1)
        entries.append((run, e, info))
    models, admitted = _box_models(store, serving, _box_spec(cfg, spec), base_model, entries, request)
    dom_items = None
    if cfg.domain is not None:  # fixed before any model was selected, in the box's own package
        from rsi.pipeline.evaluate import box_domain_benchmark
        from rsi.pipeline.runtime import load_domain_benchmark

        dom_items = domain_holdout(box_domain_benchmark(store, request, cfg, load_domain_benchmark))
    hashes = sorted({a.sha256 for a in admitted.values()})
    seed = common_seed({"experiment": exp, "base_model": base_model, "served": hashes}, secret=store.secret())
    out_dir = store.dir("common_eval", exp, seed.commitment[:16])
    manifest = {"kind": "experiment", "experiment": exp, "seed_kind": "box",
                **{k: request.get(k) for k in ("complete", "missing", "arms", "arms_trained_at_another_inference")}}
    report = _box_evaluate(store, cfg, models, admitted, request, seed=seed, exclude=exclude, out_dir=out_dir,
                           manifest=manifest, serving=serving, client_factory=client_factory, concurrency=concurrency,
                           domain_items=dom_items)
    name = outbox_name(exp)
    store.export(name, report)
    return report, name


def _box_spec(cfg: Any, spec: Any) -> Any:
    from rsi.eval.adapter_check import AdapterSpec

    if spec is not None:
        return spec
    ad = cfg.eval.adapter
    return AdapterSpec(rank=ad.rank, lora_alpha=ad.lora_alpha, max_bytes=ad.max_bytes)


def _box_models(store: Any, serving: Any, spec: Any, base_model: str,
                entries: Sequence[tuple[str, Mapping[str, Any], dict]],
                request: Mapping[str, Any] | None = None) -> tuple[list[Model], dict[str, Any]]:
    """The base model and every `(label, request entry, info)` as the box serves it: an entry without
    `path` is the base model; one with is admitted as the box's own checked copy, whose sha256 must be the
    `served_hash` its run registered at BUILD. Returns (models, served name -> Admitted)."""
    from rsi.eval import isolation as iso

    home = store.home.resolve()
    admitted: dict[str, Any] = {}
    models = [Model(BASE_LABEL, base_model, BASE_LABEL, None, {"status": "base"})]
    for label, e, info in entries:
        if e.get("path") is None:
            models.append(Model(label, base_model, f"{label}:{BASE_LABEL}", None, info))
            continue
        src = Path(e["path"]).resolve()
        if home == src or home in src.parents:
            raise iso.IsolationError("an adapter path inside the eval home is not a candidate")
        if request is not None and request.get("domain") is not None:  # rsi.serve.binding: never another domain's
            from rsi.pipeline.evaluate import adapter_binding_problems

            bad = adapter_binding_problems(src, request, base_model)
            if bad:
                raise iso.IsolationError(f"{label}: {'; '.join(bad)}")
        adm = serving.admit(src, spec, base_model)
        if adm.sha256 != e.get("served_hash"):
            raise iso.IsolationError(f"{label}: the adapter file has sha256 {adm.sha256[:16]}, its run registered "
                                     f"{str(e.get('served_hash'))[:16]}: the adapter changed after BUILD")
        name = iso.box_adapter_name(adm.sha256)
        admitted[name] = adm
        models.append(Model(label, name, e.get("ckpt") or label, f"{serving.serve_prefix.rstrip('/')}/{adm.dir.name}",
                            info))
    return models, admitted


def _box_evaluate(store: Any, cfg: Any, models: Sequence[Model], admitted: dict[str, Any],
                  request: Mapping[str, Any], *, seed: GateSeed, exclude: set[str], out_dir: Path,
                  manifest: Mapping[str, Any], serving: Any, client_factory: Callable[[str], Any],
                  concurrency: int, domain_items: Sequence[Any] | None = None) -> dict:
    """`run_common` inside the box at the pinned configuration's standard inference, and the aggregate
    report: what may leave the box."""
    from rsi.eval import isolation as iso
    from rsi.pipeline.runtime import tool_call_cap

    sizes = Sizes(**{**request["sizes"], "suites": tuple(request["sizes"]["suites"]),
                     "max_tool_calls": tool_call_cap(cfg)})

    def publish_cost(gpu_s: float) -> None:
        store.export(f"common-cost/{request['experiment']}/{seed.commitment[:16]}.json", {"gpu_s": gpu_s})

    results = run_common(models, seed=seed, exclude=exclude, sizes=sizes,
                         standard=cfg.inference.standard.to_inference_config(), out_dir=out_dir,
                         serving=_BoxGroups(serving, admitted, cfg.base_model), client_factory=client_factory,
                         manifest=manifest, concurrency=concurrency, bench_root=iso.bench_root_for_box(store),
                         on_spend=publish_cost if "RSI_ENTRY_GPU_S" in os.environ and "experiment" in request else None,
                         domain_items=domain_items)
    full = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    report = build_report(full, results)
    report |= {"per_item": "kept in the eval box", "n_items": full["items"]["n_items"],
               "n_excluded_prompts": full["n_excluded_prompts"], "sizes": full["sizes"],
               "spend": spend_totals(out_dir),  # what the box's requests cost: the experiment's GPU ledger
               "models": [{k: m.get(k) for k in ("label", "arm", "train_seed", "run", "status", "served_hash",
                                                 "candidate", "driver", "gpu_s")} for m in full["models"]]}
    if RETENTION in full["items"]:
        report["retention_items"] = full["items"][RETENTION]
    if DOMAIN in full["items"]:
        report["domain_items"] = full["items"][DOMAIN]
    return report


def generation_outbox_name(lineage: str, gen: int) -> str:
    return f"compare/{lineage}/gen_{gen:04d}.json"


def generation_request_path(root: Path, gen: int) -> Path:
    return Path(root) / "evalbox" / "requests" / f"compare_gen_{gen:04d}.json"


def box_generation(store: Any, request: Mapping[str, Any], *, serving: Any, client_factory: Callable[[str], Any],
                   spec: Any = None, accept_config: bool = False, concurrency: int = 256) -> tuple[dict, str]:
    """The generation comparison (parent and candidate of one generation, `generation`) of an isolated run,
    inside the eval box: both adapters admitted as the box's copies and checked against their served
    hashes, the seed an HMAC under the box secret of the candidate's hash, the problems of every gate the
    lineage drew in the box up to this generation left out, the box's pinned copy of the run's
    configuration (the gate's pin). Per-item results stay in the store (compare/<lineage>/gen_NNNN/...);
    the aggregate report goes to the outbox (`generation_outbox_name`). Returns (report, outbox name)."""
    from rsi.eval import isolation as iso
    from rsi.pipeline.evaluate import box_earlier_gate_prompts

    if request.get("v") != REQUEST_VERSION or request.get("kind") != "generation":
        raise iso.IsolationError(f"not a generation comparison request (v {request.get('v')!r}, "
                                 f"kind {request.get('kind')!r})")
    lineage, gen = iso.check_name(request["lineage"], "lineage"), int(request["gen"])
    pinned = store.pin(f"config/{lineage}", request["config"], accept_change=accept_config)
    cfg = iso.config_from_pin(pinned)
    by = {e["label"]: e for e in request["models"]}
    if set(by) != {"parent", "cand"}:
        raise iso.IsolationError("a generation comparison names exactly a parent and a candidate")
    entries = [(label, by[label], {"ckpt": by[label].get("ckpt"), "served_hash": by[label].get("served_hash")})
               for label in ("parent", "cand")]
    models, admitted = _box_models(store, serving, _box_spec(cfg, spec), cfg.base_model, entries, request)
    dom_items = None
    if cfg.domain is not None:  # the target domain's gate items from the box's own package
        from rsi.eval.benchmarks import target
        from rsi.pipeline.evaluate import box_domain_benchmark
        from rsi.pipeline.runtime import load_domain_benchmark

        dom_items = target.gate_items(box_domain_benchmark(store, request, cfg, load_domain_benchmark))
    # parent and candidate (the base model takes part only as a parent without adapter), under their checkpoint ids
    models = [dataclasses.replace(m, ckpt=by[m.label].get("ckpt") or m.ckpt) for m in models[1:]]
    if models[0].name == models[1].name:
        raise iso.IsolationError("the candidate serves the same model as its parent")
    seed = common_seed({"run": lineage, "gen": gen, "served": [by["cand"].get("served_hash")]}, secret=store.secret())
    out_dir = store.dir("compare", lineage, f"gen_{gen:04d}", seed.commitment[:16])
    manifest = {"kind": "generation", "run": lineage, "gen": gen, "seed_kind": "box"}
    report = _box_evaluate(store, cfg, models, admitted, request, seed=seed,
                           exclude=box_earlier_gate_prompts(store, lineage, gen + 1), out_dir=out_dir,
                           manifest=manifest, serving=serving, client_factory=client_factory, concurrency=concurrency,
                           domain_items=dom_items)
    name = generation_outbox_name(lineage, gen)
    store.export(name, report)
    return report, name


def _box_cmd(a: argparse.Namespace) -> int:
    from rsi.eval import isolation as iso
    from rsi.eval.adapter_check import AdapterRejected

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
        if not urls:
            raise iso.IsolationError("no evaluation replicas: name them in RSI_EVAL_REPLICA_URLS")
        run = box_generation if request.get("kind") == "generation" else box_common
        try:
            report, name = run(store, request, serving=serving, client_factory=_client_factory(urls, conc),
                               accept_config=a.accept_config, concurrency=conc)
        finally:
            serving.release()
    except (iso.IsolationError, AdapterRejected, CompareError) as e:
        print(f"eval box: {e}", file=sys.stderr)
        return 2
    finally:
        os.umask(old_umask)
    what = f"generation {report['gen']} of {report['run']}" if report.get("kind") == "generation" else \
        f"the common evaluation of {report['experiment']}"
    print(f"eval box: {what} exported to {store.outbox / name}")
    return 0


def _fetch_cmd(a: argparse.Namespace) -> int:
    """Dev side: the box's aggregate report into the experiment's (or the generation's) result directory."""
    from rsi.eval.isolation import eval_home, read_outbox

    path = Path(a.request)
    request = json.loads(path.read_text(encoding="utf-8"))
    home = eval_home(a.home)
    if home is None:
        print("rsi.eval.compare: no eval home (set RSI_EVAL_HOME)", file=sys.stderr)
        return 1
    if request.get("kind") == "generation":
        report = read_outbox(home, generation_outbox_name(request["lineage"], int(request["gen"])))
        if (report.get("kind"), report.get("run"), report.get("gen")) != ("generation", request["lineage"],
                                                                           int(request["gen"])):
            raise CompareError("the box's report is not the comparison of this generation")
        top = Path(request["out"])
    else:
        report = read_outbox(home, outbox_name(request["experiment"]))
        top = path.parent
    out_dir = top / report["commitment"][:16]
    _write(out_dir / "report.json", json.dumps(report, indent=1, sort_keys=True).encode())
    if request.get("kind") != "generation" and isinstance(report.get("spend"), dict):
        _write(out_dir / "spend_box.json", json.dumps(report["spend"], indent=1, sort_keys=True).encode())
    _write(top / "latest.json", json.dumps({"dir": str(out_dir), "commitment": report["commitment"],
                                            "complete": report.get("complete"), "in_box": True}, indent=1).encode())
    print(json.dumps(_headline(report), indent=1))
    return 0


def _client_factory(urls: tuple[str, ...], concurrency: int) -> Callable[[str], Any]:
    def make(model: str):
        from rsi.serve.client import Client

        return Client(list(urls), max_concurrency=concurrency, model=model)

    return make


def _headline(report: Mapping[str, Any]) -> dict:
    """The four measures of every model and the accuracy difference / savings of every comparison, per suite."""
    out: dict[str, Any] = {k: report.get(k) for k in ("experiment", "run", "gen", "commitment", "complete")
                           if k in report}
    for suite, block in report["suites"].items():
        rows = {label: {"accuracy": m["accuracy"], "api_calls": m["n_api_calls"]["mean"],
                        "tokens": m["out_tokens"]["mean"], "wall_s": m["wall_s"]["mean"]}
                for label, m in block["measures"].items()}
        comp = {}
        for name, c in block["comparisons"].items():
            if "accuracy" not in c:
                comp[name] = c
                continue
            comp[name] = {"accuracy": [c["accuracy"]["estimate"], c["accuracy"]["lower"]],
                          **{f"{m}_saving": (c[f"{m}_on_jointly_solved"].get("reduction") or {}).get("estimate")
                             for m in COST_METRICS}}
        out[suite] = {"measures": rows, "comparisons": comp}
    if report.get("table"):
        t = report["table"]
        out["per_model"] = {"retention": t["retention"],
                            **{label: {k: r.get(k) for k in ("target_accuracy", "retention_accuracy", "gpu_h")}
                               for label, r in t["rows"].items()}}
    return out


# ================================================================ generations

def _generation_cmd(a: argparse.Namespace) -> int:
    from rsi.orchestrator.config import StrategyStore, load_config
    from rsi.orchestrator.factories import Services
    from rsi.orchestrator.generation import Lineage
    from rsi.orchestrator.state_machine import read_manifest
    from rsi.pipeline.evaluate import earlier_gate_prompts, lineage_id
    from rsi.pipeline.meta import built_ckpt
    from rsi.pipeline.runtime import Runtime, adapter_name
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    cfg, _ = load_config(a.config, a.data_root)
    root = cfg.root()
    reg = Registry(root)
    try:
        rt = Runtime.from_services(Services(cfg, reg, ArtifactStore(root), StrategyStore(root), Lineage(reg)))
        m = read_manifest(root, a.gen)
        cand = built_ckpt(rt, a.gen)
        if m is None or cand is None:
            print(f"rsi.eval.compare: generation {a.gen} has no candidate yet", file=sys.stderr)
            return 2
        models = []
        for label, ckpt in (("parent", m.parent_ckpt), ("cand", cand)):
            h = rt.lineage.checkpoint(ckpt).adapter_hash
            models.append(Model(label, rt.model_name(ckpt), ckpt, None if h is None else rt.serve_path(h),
                                {"ckpt": ckpt, "served_hash": rt.lineage.checkpoint(ckpt).served_hash}))
        if models[0].name == models[1].name:
            print("rsi.eval.compare: the candidate serves the same model as its parent", file=sys.stderr)
            return 1
        ce = _common_eval_settings(None)
        sizes = _sizes(ce, cfg, {"items_per_domain": a.items_per_domain or ce.revision_items_per_domain,
                                 "inference_seeds": a.inference_seeds,
                                 "suites": tuple((a.suites or "revision,tool_use").split(","))})
        if _isolation_refusal(cfg, f"generation {a.gen}") is not None:  # the box evaluates (eval_isolation.sh compare)
            return _generation_request(rt, cfg, a, models, sizes)
        served = rt.lineage.checkpoint(cand).served_hash
        seed = common_seed({"run": lineage_id(root), "gen": a.gen, "served": [served]})
        out_dir = Path(a.out) if a.out else root / "pipeline" / "compare" / f"gen_{a.gen:04d}" / seed.commitment[:16]
        serving = Serving(rt.urls, cfg.base_model, max_loras=rt.max_loras, list_models=rt.list_models,
                          load=rt.load_adapter, unload=rt.unload_adapter)
        manifest = {"kind": "generation", "run": lineage_id(root), "gen": a.gen, "seed_kind": "public",
                    "seed": seed.seed, "candidate_model": adapter_name(rt.lineage.checkpoint(cand).adapter_hash)
                    if rt.lineage.checkpoint(cand).adapter_hash else cfg.base_model}
        results = run_common(models, seed=seed, exclude=earlier_gate_prompts(rt, a.gen + 1, write=False), sizes=sizes,
                             standard=rt.standard, out_dir=out_dir, serving=serving, client_factory=rt.client_factory,
                             manifest=manifest, concurrency=rt.max_concurrency,
                             domain_items=domain_items(cfg, generation=True))  # parent = M0 at gen 0
    finally:
        reg.close()
    report = build_report(json.loads((out_dir / "manifest.json").read_text(encoding="utf-8")), results,
                          alpha=a.alpha, n_boot=a.n_boot)
    _write(out_dir / "report.json", json.dumps(report, indent=1, sort_keys=True).encode())
    print(json.dumps(_headline(report), indent=1))
    return 0


def _generation_request(rt: Any, cfg: Any, a: argparse.Namespace, models: Sequence[Model], sizes: Sizes) -> int:
    """Dev side of the generation comparison of an isolated run: the request for the eval box (public facts:
    checkpoints, served hashes, where the served adapter files are, the run's configuration). Exit
    `EXIT_BOXED` with the request's path on stdout; `scripts/eval_isolation.sh compare` runs the box and
    `fetch` (`box_generation`)."""
    from rsi.eval.isolation import result_config
    from rsi.pipeline.evaluate import lineage_id

    urls = [u.strip() for u in (os.environ.get("RSI_EVAL_REPLICA_URLS") or "").split(",") if u.strip()] \
        or list(cfg.eval.isolation.replica_urls or [])
    if not urls:
        print(f"rsi.eval.compare: generation {a.gen} evaluates in the eval box, on evaluation replicas of their own: "
              "name them in RSI_EVAL_REPLICA_URLS (or eval.isolation.replica_urls)", file=sys.stderr)
        return 1
    entries = []
    for m in models:
        ck = rt.lineage.checkpoint(m.ckpt)
        entries.append({"label": m.label, "ckpt": m.ckpt, "served_hash": ck.served_hash,
                        "path": None if ck.adapter_hash is None else str((rt.adapter_dir(ck.adapter_hash) / "vllm")
                                                                         .resolve())})
    top = Path(a.out) if a.out else rt.root / "pipeline" / "compare" / f"gen_{a.gen:04d}"
    request = {"v": REQUEST_VERSION, "kind": "generation", "lineage": lineage_id(rt.root), "gen": a.gen,
               "config": result_config(cfg), "models": entries,
               "domain": cfg.domain_pin() if cfg.domain is not None else None,
               "sizes": {k: v for k, v in sizes_json(sizes).items() if k != "max_tool_calls"},
               "replica_urls": urls, "out": str(top)}
    path = generation_request_path(rt.root, a.gen)
    _write(path, json.dumps(request, indent=1, sort_keys=True).encode())
    print(f"rsi.eval.compare: generation {a.gen} evaluates in the eval box; request {path} "
          "(scripts/eval_isolation.sh compare runs the box and fetches its report)", file=sys.stderr)
    print(f"request {path}")
    return EXIT_BOXED


def _report_cmd(a: argparse.Namespace) -> int:
    out_dir = Path(a.dir)
    if (out_dir / "latest.json").is_file() and not (out_dir / "manifest.json").is_file():
        out_dir = Path(json.loads((out_dir / "latest.json").read_text(encoding="utf-8"))["dir"])
    if not (out_dir / "manifest.json").is_file() and (out_dir / "report.json").is_file():  # evaluated in the box
        print(json.dumps(_headline(json.loads((out_dir / "report.json").read_text(encoding="utf-8"))), indent=1))
        return 0
    manifest, results = read_results(out_dir)
    report = build_report(manifest, results, alpha=a.alpha, n_boot=a.n_boot)
    _write(out_dir / "report.json", json.dumps(report, indent=1, sort_keys=True).encode())
    print(json.dumps(_headline(report), indent=1))
    return 0


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m rsi.eval.compare", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def sizes(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--items-per-domain", type=int, default=None, help="standard items per domain")
        sp.add_argument("--inference-seeds", type=int, default=None)
        sp.add_argument("--suites", default=None, help=f"comma-separated, of {','.join(SUITES)}")
        sp.add_argument("--alpha", type=float, default=0.05)
        sp.add_argument("--n-boot", type=int, default=2000)
        sp.add_argument("--out", default=None, help="result directory (default: under the data root)")

    sp = sub.add_parser("experiment", help="every arm's candidate and the base model on one common set")
    sp.add_argument("id", help="experiment id or file")
    sp.add_argument("--seeds", type=int, default=None, help="training seeds per arm (default: the experiment's)")
    sp.add_argument("--data-root", default=None, help="default: $RSI_DATA_ROOT")
    sp.add_argument("--urls", default=None, help="replica URLs (default: $RSI_REPLICA_URLS, else the config's)")
    sp.add_argument("--serve-root", default=SERVE_ROOT, help="<data root>/ckpt as the replicas see it")
    sp.add_argument("--allow-incomplete", action="store_true", help="evaluate the finished arm runs only")
    sp.add_argument("--dry-run", action="store_true", help="say what would be evaluated; evaluate nothing")
    sp.add_argument("--teacher-passes", type=int, default=None,
                    help="Track B: the arms with an N-pass teacher and the base model at N passes on the same items "
                         "(non-inferiority per teacher condition; rsi/eval/trackb_compare.py)")
    sizes(sp)
    sp = sub.add_parser("generation", help="parent and candidate of one generation, paired")
    sp.add_argument("--gen", type=int, required=True)
    sp.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    sp.add_argument("--data-root", default=None)
    sizes(sp)
    sp = sub.add_parser("box", help="eval box: the common evaluation of a request, aggregate report to the outbox")
    sp.add_argument("--request", required=True)
    sp.add_argument("--home", default=None, help="eval home (default: $RSI_EVAL_HOME)")
    sp.add_argument("--accept-config", action="store_true",
                    help="replace the box's pinned copy of the experiment's configuration (an operator decision)")
    sp = sub.add_parser("fetch", help="dev side: the box's report into the experiment's result directory")
    sp.add_argument("--request", required=True)
    sp.add_argument("--home", default=None, help="eval home as this container sees it (default: $RSI_EVAL_HOME)")
    sp = sub.add_parser("report", help="recompute report.json of a result directory")
    sp.add_argument("dir")
    sp.add_argument("--alpha", type=float, default=0.05)
    sp.add_argument("--n-boot", type=int, default=2000)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.cmd == "experiment":
            return _experiment_cmd(a)
        if a.cmd == "generation":
            return _generation_cmd(a)
        if a.cmd == "box":
            return _box_cmd(a)
        if a.cmd == "fetch":
            return _fetch_cmd(a)
        return _report_cmd(a)
    except (CompareError, ValueError, LookupError, OSError) as e:
        print(f"rsi.eval.compare: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # the orchestrator's errors, without importing them at module level
        if type(e).__name__ in ("ConfigError", "StageFailure", "LineageError"):
            print(f"rsi.eval.compare: {e}", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())
