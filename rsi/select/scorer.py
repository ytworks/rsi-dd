"""Selection score and budgeted selection (docs/PLAN.md §4.6).

    S = w_a*align + w_n*novelty + w_b*brevity - w_r*redundancy - w_h*harm

`score_and_select` is pure: it takes the per-candidate terms and returns scores in
the shape of `rsi.store.schemas.Experience.scores` (a dict of floats) plus the
selected subset. `plan_budget` decides, before any gradient is computed, how the
gradient terms are obtained within a GPU-seconds budget (PLAN: selection may use at
most 20% of the generation's training GPU time):

    1. the requested gradient mode for every candidate, if its estimated cost fits;
    2. else the first of `fallback_plans` that fits (a cheaper mode);
    3. else gradients for cluster representatives only (k-centre on token n-grams),
       every other candidate inheriting align / harm from its representative;
    4. else no gradient terms at all (align = harm = 0).

Which of these happened is recorded in the report. `select_experiences` runs the
whole thing on a loaded model (training image).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from rsi.select import redundancy as R
from rsi.select.grad_align import MODE_LORA, GradConfig

SCORE_KEYS = ("align", "harm", "novelty", "brevity", "redundancy", "select")


@dataclass(frozen=True)
class SelectWeights:
    align: float = 1.0
    novelty: float = 0.25
    brevity: float = 0.25
    redundancy: float = 0.5
    harm: float = 0.5


@dataclass(frozen=True)
class CostModel:
    """Estimated GPU seconds per example: fixed + per_1k * tokens / 1000, per plan key
    (`GradConfig.key`). Defaults are the measurements in `scripts/bench_select.py`
    (RTX PRO 6000 Blackwell, Inkling 2 Mini, attention-only LoRA r=16, batch 1,
    UNSLOTH_GC_KEEP_LAYERS=0); re-measure after changing any of these."""
    per_example: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_COSTS))
    load_s: float = 25.0

    def example_s(self, key: str, tokens: float) -> float:
        entry = self.per_example.get(key) or self.per_example.get(key.split("@")[0])
        if entry is None:
            raise KeyError(f"no cost entry for gradient plan {key!r}; known: {sorted(self.per_example)}")
        return entry[0] + entry[1] * tokens / 1000.0

    def total_s(self, key: str, tokens: Sequence[float]) -> float:
        return sum(self.example_s(key, t) for t in tokens)


# plan key -> (fixed seconds, seconds per 1,000 tokens), SFT loss. Fitted to 200 candidates of
# 1,012-2,281 tokens (runs/select_bench/run1.json), the two last-4-layer plans with a 5% margin.
# At 1,500 tokens: lora / lora_sketch 1.08 s, last_layers@4 0.56 s, lora@4 / lora_sketch@4 0.39 s.
# The OPSD loss adds a teacher forward pass (about 0.35 s at 2,000 teacher tokens) per candidate.
DEFAULT_COSTS: dict[str, tuple[float, float]] = {
    "lora": (0.57, 0.34),
    "lora_sketch": (0.57, 0.34),
    "last_layers@4": (0.47, 0.062),
    "lora@4": (0.27, 0.08),
    "lora_sketch@4": (0.27, 0.08),
}


def default_grad() -> GradConfig:
    """LoRA gradient of the last 4 layers, exact dot products (see scripts/bench_select.py)."""
    return GradConfig(mode=MODE_LORA, lora_layers=4)


@dataclass(frozen=True)
class SelectConfig:
    weights: SelectWeights = SelectWeights()
    top_fraction: float | None = 0.5   # share of the eligible candidates to keep
    top_k: int | None = None           # absolute cap (both given: the smaller)
    min_score: float | None = None     # stop selecting below this S
    clip_harm: bool = True             # S uses max(0, harm): aligning with the retain set earns nothing
    grad: GradConfig = field(default_factory=default_grad)
    fallback_plans: tuple[GradConfig, ...] = field(default_factory=lambda: (default_grad(),))
    max_train_fraction: float = 0.2    # budget = this * training GPU seconds, when only those are given
    min_representatives: int = 8       # fewer affordable representatives than this: no gradient terms
    ngram_n: int = 4
    redundancy_sources: tuple[str, ...] = ("grad", "ngram")
    cost: CostModel = CostModel()

    def __post_init__(self):
        if self.top_fraction is not None and not 0.0 < self.top_fraction <= 1.0:
            raise ValueError("top_fraction must be in (0, 1]")
        if self.top_k is not None and self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if set(self.redundancy_sources) - {"grad", "ngram"}:
            raise ValueError("redundancy_sources may contain 'grad' and 'ngram'")

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> SelectConfig:
        """Build from the free-form `select.params` of a strategy, e.g.
        {"w_align": 1, "w_harm": 0.5, "top_fraction": 0.3, "mode": "c@4", "sketch_dim": 8192}.
        Unknown keys raise."""
        p = dict(params)
        w = {f.name: float(p.pop(f"w_{f.name}")) for f in fields(SelectWeights) if f"w_{f.name}" in p}
        g_keys = {"mode": "mode", "last_layers": "last_layers", "lora_layers": "lora_layers",
                  "sketch_dim": "sketch_dim", "sketch_seed": "seed"}
        g = {dst: p.pop(src) for src, dst in g_keys.items() if src in p}
        mode = g.pop("mode", None)  # 'a' | 'b' | 'c' | a mode name, optionally '@N'
        grad = replace(default_grad(), **g) if mode is None else GradConfig.parse(mode, **g)
        if "fallback_modes" in p:
            p["fallback_plans"] = tuple(GradConfig.parse(m, sketch_dim=g.get("sketch_dim", 8192),
                                                         seed=g.get("seed", 0)) for m in p.pop("fallback_modes"))
        if "redundancy_sources" in p:
            p["redundancy_sources"] = tuple(p["redundancy_sources"])
        unknown = set(p) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown select params: {sorted(unknown)}")
        return cls(weights=SelectWeights(**w), grad=grad, **p)


# ---------------------------------------------------------------- budget

@dataclass(frozen=True)
class BudgetPlan:
    grad: GradConfig | None   # None: no gradient terms
    n_score: int              # candidates that get their own gradient
    fallback: str             # "none" | "cheaper_mode" | "representatives" | "no_gradient"
    reason: str
    budget_s: float | None
    est_s: float              # estimated GPU seconds of what will run
    requested_est_s: float    # estimated GPU seconds of the requested mode on every candidate

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["grad"] = None if self.grad is None else self.grad.key
        return d


def plan_budget(cfg: SelectConfig, cand_tokens: Sequence[float], ref_tokens: Sequence[float],
                budget_s: float | None, *, overhead_s: float = 0.0) -> BudgetPlan:
    """Choose how to obtain gradient terms within `budget_s` GPU seconds.

    `cand_tokens`: input length of each candidate; `ref_tokens`: lengths of the
    reference and retain examples together (they are always computed);
    `overhead_s`: GPU time selection spends anyway (model load). Estimates come
    from `cfg.cost`. With `budget_s=None` the requested mode runs on everything.
    """
    cost, n = cfg.cost, len(cand_tokens)

    def est(g: GradConfig, tokens: Sequence[float]) -> float:
        return overhead_s + cost.total_s(g.key, ref_tokens) + cost.total_s(g.key, tokens)

    want = est(cfg.grad, cand_tokens)
    if budget_s is None or want <= budget_s:
        return BudgetPlan(cfg.grad, n, "none", "requested mode fits the budget" if budget_s is not None
                          else "no budget given", budget_s, want, want)
    plans = [cfg.grad, *cfg.fallback_plans]
    for g in plans[1:]:
        e = est(g, cand_tokens)
        if e <= budget_s:
            return BudgetPlan(g, n, "cheaper_mode",
                              f"{cfg.grad.key} needs ~{want:.0f}s > budget {budget_s:.0f}s; "
                              f"{g.key} needs ~{e:.0f}s", budget_s, e, want)
    g = min(plans, key=lambda q: est(q, cand_tokens))
    fixed = est(g, ())
    per_cand = cost.total_s(g.key, cand_tokens) / n if n else 0.0
    k = int((budget_s - fixed) / per_cand + 1e-9) if per_cand > 0 and budget_s > fixed else 0
    k = min(k, n)
    if k >= max(1, cfg.min_representatives):
        return BudgetPlan(g, k, "representatives",
                          f"{cfg.grad.key} needs ~{want:.0f}s and the cheapest mode {g.key} "
                          f"~{est(g, cand_tokens):.0f}s > budget {budget_s:.0f}s; gradients for {k} "
                          f"cluster representatives of {n} candidates", budget_s, fixed + k * per_cand, want)
    return BudgetPlan(None, 0, "no_gradient",
                      f"budget {budget_s:.0f}s covers only {max(k, 0)} gradient(s) with {g.key} "
                      f"(reference sets alone ~{fixed:.0f}s); align and harm are 0",
                      budget_s, 0.0, want)


# ---------------------------------------------------------------- scoring

def base_score(w: SelectWeights, align: float, harm: float, novelty: float, brevity: float,
               clip_harm: bool = True) -> float:
    """S without the redundancy term."""
    h = max(0.0, harm) if clip_harm else harm
    return w.align * align + w.novelty * novelty + w.brevity * brevity - w.harm * h


def n_to_select(n_eligible: int, top_fraction: float | None, top_k: int | None) -> int:
    k = n_eligible
    if top_fraction is not None:
        k = min(k, math.ceil(top_fraction * n_eligible - 1e-9))
    if top_k is not None:
        k = min(k, top_k)
    return max(0, k)


@dataclass
class SelectionResult:
    ids: list[str]
    scores: list[dict[str, float]]   # per candidate, the `Experience.scores` shape
    selected: list[bool]
    rank: list[int | None]           # 0 = first pick
    order: list[int]                 # selected candidate indices, best first
    report: dict[str, Any] = field(default_factory=dict)

    def records(self, task_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
        return [{"id": self.ids[i], **({"task_id": task_ids[i]} if task_ids else {}),
                 "scores": self.scores[i], "selected": self.selected[i], "rank": self.rank[i]}
                for i in range(len(self.ids))]

    def experience_scores(self) -> dict[str, dict[str, float]]:
        return dict(zip(self.ids, self.scores))


def score_and_select(ids: Sequence[str], *, align: Sequence[float], harm: Sequence[float],
                     novelty: Sequence[float], brevity: Sequence[float], cfg: SelectConfig,
                     sim_row: Callable[[int], Sequence[float]] | None = None,
                     eligible: Sequence[bool] | None = None,
                     extra: Mapping[str, Sequence[float]] | None = None) -> SelectionResult:
    """Combine the terms into S and select greedily (see `redundancy.greedy_select`).

    `eligible[i] = False` keeps candidate i out of the selection (it still gets
    scores). `extra` adds per-candidate float columns to the score dicts (e.g. the
    candidate loss, or `proxy` = 1 when align/harm came from a representative).
    """
    n = len(ids)
    for name, col in (("align", align), ("harm", harm), ("novelty", novelty), ("brevity", brevity)):
        if len(col) != n:
            raise ValueError(f"{name}: expected {n} values, got {len(col)}")
    ok = [True] * n if eligible is None else [bool(e) for e in eligible]
    w = cfg.weights
    base = [base_score(w, align[i], harm[i], novelty[i], brevity[i], cfg.clip_harm) for i in range(n)]
    k = n_to_select(sum(ok), cfg.top_fraction, cfg.top_k)
    res = R.greedy_select(base, sim_row, k, w.redundancy, eligible=ok, min_score=cfg.min_score)
    rank: list[int | None] = [None] * n
    for r, i in enumerate(res.order):
        rank[i] = r
    scores = []
    for i in range(n):
        row = {"align": float(align[i]), "harm": float(harm[i]), "novelty": float(novelty[i]),
               "brevity": float(brevity[i]), "redundancy": float(res.redundancy[i]),
               "select": float(res.score[i])}
        for key, col in (extra or {}).items():
            row[key] = float(col[i])
        scores.append({k_: (v if math.isfinite(v) else 0.0) for k_, v in row.items()})
    return SelectionResult(list(ids), scores, [r is not None for r in rank], rank, list(res.order),
                           {"n_candidates": n, "n_eligible": sum(ok), "n_selected": len(res.order),
                            "target_k": k, "weights": asdict(w), "clip_harm": cfg.clip_harm})


# ---------------------------------------------------------------- end to end (training image)

@dataclass(frozen=True)
class CandidateItem:
    example: Any                        # rsi.train.data.SFTExample, or Rollout for the OPSD loss
    task_id: str = ""                   # groups solutions of one task for brevity; default: example.id
    shortest_tokens: int | None = None  # shortest verified solution of the task, if not a candidate


def select_experiences(model: Any, tokenizer: Any, candidates: Sequence[CandidateItem],
                       reference: Sequence[Any], retain: Sequence[Any], cfg: SelectConfig, *,
                       previous: Sequence[Any] = (), budget_gpu_s: float | None = None,
                       train_gpu_s: float | None = None, spent_gpu_s: float = 0.0,
                       max_seq_len: int = 4096, candidate_loss: str = "sft",
                       opsd_top_k: int | None = 256, opsd_frozen_teacher: bool = False,
                       log: Callable[[str], None] = print) -> SelectionResult:
    """Score and select `candidates` on a loaded model (from `rsi.train._runtime.load_model`).

    `reference`: SFT examples (verified solutions) of problems the student fails;
    `retain`: of problems it already solves; `previous`: examples used for training
    before (novelty). Budget: `budget_gpu_s`, or `cfg.max_train_fraction *
    train_gpu_s`; `spent_gpu_s` (e.g. the model load) counts against it. Candidates
    longer than `max_seq_len` tokens are not eligible (the trainers drop them).
    `candidate_loss="opsd"` takes `Rollout` candidates and uses the OPSD loss for g_c.
    """
    from rsi.select.grad_align import compute_grad_features
    from rsi.train import data as D

    encode = D.make_encoder(tokenizer)
    cand_examples = [c.example for c in candidates]
    check = D.check_against_template(tokenizer, [*cand_examples[:4], *reference[:2], *retain[:2]])
    if not check.ok:
        raise RuntimeError(f"prompts differ from the chat template: {check.mismatches[:3]}")
    if candidate_loss == "sft":
        enc = [D.encode_example(e, encode) for e in cand_examples]
        sol_tokens = [e.n_target for e in enc]
        token_seqs = [e.input_ids for e in enc]
        loss_fn = None
    elif candidate_loss == "opsd":
        from rsi.train.opsd import opsd_batch_loss

        enc = [D.encode_rollout(e, encode) for e in cand_examples]
        sol_tokens = [e.n_output for e in enc]
        token_seqs = [e.student_ids for e in enc]
        loss_fn = lambda b: opsd_batch_loss(model, b, top_k=opsd_top_k,
                                            frozen_teacher=opsd_frozen_teacher)
    else:
        raise ValueError("candidate_loss must be 'sft' or 'opsd'")
    ref_enc, n_ref_drop = D.drop_too_long([D.encode_example(e, encode) for e in reference], max_seq_len)
    ret_enc, n_ret_drop = D.drop_too_long([D.encode_example(e, encode) for e in retain], max_seq_len)
    n = len(candidates)
    ids = [getattr(c.example, "id", "") or str(i) for i, c in enumerate(candidates)]
    task_ids = [c.task_id or ids[i] for i, c in enumerate(candidates)]
    eligible = [len(e) <= max_seq_len for e in enc]
    idx = [i for i in range(n) if eligible[i]]

    sets = [R.ngram_set(t, cfg.ngram_n) for t in token_seqs]
    prev_sets = [R.ngram_set(D.encode_example(e, encode).input_ids, cfg.ngram_n) for e in previous]
    nov = R.novelty_scores(sets, prev_sets)
    known = {t: c.shortest_tokens for t, c in zip(task_ids, candidates) if c.shortest_tokens}
    brev = R.brevity_scores(task_ids, sol_tokens, known)

    budget = budget_gpu_s if budget_gpu_s is not None else (
        None if train_gpu_s is None else cfg.max_train_fraction * train_gpu_s)
    plan = plan_budget(cfg, [len(enc[i]) for i in idx], [len(e) for e in ref_enc + ret_enc], budget,
                       overhead_s=spent_gpu_s)
    log(f"select: {n} candidates ({n - len(idx)} too long), plan {plan.to_dict()}")

    align, harm, loss, proxy = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    grad_sim, feats_summary, gpu_s = None, None, 0.0
    if plan.grad is not None and idx and ref_enc:
        if plan.fallback == "representatives":
            cl = R.pick_representatives([sets[i] for i in idx], plan.n_score,
                                        priority=[brev[i] + nov[i] for i in idx])
            scored = [idx[j] for j in cl.representatives]
            owner = {idx[j]: idx[cl.assignment[j]] for j in range(len(idx))}
        else:
            scored, owner = idx, {i: i for i in idx}
        feats = compute_grad_features(model, [enc[i] for i in scored], ref_enc, ret_enc, plan.grad,
                                      loss_fn=loss_fn, ids=[ids[i] for i in scored], progress=log)
        pos = {i: j for j, i in enumerate(scored)}
        for i in idx:
            j = pos[owner[i]]
            align[i], harm[i], loss[i] = feats.align[j], feats.harm[j], feats.loss[j]
            proxy[i] = float(owner[i] != i)
        if feats.sketch_sim is not None and plan.fallback != "representatives" and "grad" in cfg.redundancy_sources:
            full = {i: j for j, i in enumerate(scored)}

            def grad_sim(j: int, _f=feats, _m=full) -> list[float]:
                if j not in _m:
                    return [0.0] * n
                row = _f.sketch_sim[_m[j]]
                return [row[_m[i]] if i in _m else 0.0 for i in range(n)]
        feats_summary, gpu_s = feats.summary(), feats.timing["gpu_s"]
    sources = [grad_sim, R.ngram_sim_row(sets) if "ngram" in cfg.redundancy_sources else None]
    sim_row = R.combined_sim_row(*sources) if any(s is not None for s in sources) else None

    res = score_and_select(ids, align=align, harm=harm, novelty=nov, brevity=brev, cfg=cfg,
                           sim_row=sim_row, eligible=eligible,
                           extra={"loss": loss, "proxy": proxy,
                                  "too_long": [float(not e) for e in eligible]})
    total = spent_gpu_s + gpu_s
    res.report.update({
        "plan": plan.to_dict(), "requested_mode": cfg.grad.key,
        "used_mode": None if plan.grad is None else plan.grad.key, "fallback": plan.fallback,
        "candidate_loss": candidate_loss, "n_too_long": n - len(idx),
        "n_reference": len(ref_enc), "n_retain": len(ret_enc),
        "n_reference_dropped": n_ref_drop, "n_retain_dropped": n_ret_drop, "n_previous": len(prev_sets),
        "gradient_gpu_s": gpu_s, "spent_gpu_s": spent_gpu_s, "selection_gpu_s": round(total, 3),
        "budget_gpu_s": budget, "train_gpu_s": train_gpu_s,
        "fraction_of_train": None if not train_gpu_s else round(total / train_gpu_s, 4),
        "budget_exceeded": bool(budget is not None and total > budget),
        "redundancy_sources": [s for s, f in zip(("grad", "ngram"), sources) if f is not None],
        "features": feats_summary, "task_ids": task_ids})
    return res


def with_grad(cfg: SelectConfig, grad: GradConfig) -> SelectConfig:
    return replace(cfg, grad=grad)
