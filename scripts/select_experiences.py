"""Score and select training experiences by gradient alignment (rsi.select, PLAN §4.6).
Run in the training image:

    TRAIN_GPUS=6 docker compose --env-file .env.example -f docker/compose.yaml --profile train \
        run --rm train python scripts/select_experiences.py CANDIDATES.jsonl OUT_DIR \
        --reference REF.jsonl --retain RETAIN.jsonl [--previous USED.jsonl] --train-gpu-s 900

Inputs (JSONL, the `rsi.train.data` formats):
    CANDIDATES  SFT examples (or OPSD rollouts with --candidate-loss opsd). A line may
                carry an extra object "meta": {"task_id": "...", "shortest_tokens": 123}
                (solutions of one task share a task_id; used for brevity).
    --reference SFT examples: verified solutions of problems the student currently fails
    --retain    SFT examples: problems the student already solves (harm)
    --previous  SFT examples used for training before (novelty)

Outputs in OUT_DIR:
    scores.jsonl    one line per candidate: id, task_id, scores {align, harm, novelty,
                    brevity, redundancy, select, loss, proxy, too_long}, selected, rank
    selected.jsonl  the selected candidates, best first, in the input format (meta removed):
                    `scripts/train_sft.py` reads it directly
    report.json     configuration, the budget plan (including any fallback), GPU seconds

The GPU budget is --budget-gpu-s, or --max-train-fraction (default 0.2) of --train-gpu-s.
If the requested gradient mode does not fit, a cheaper mode or cluster representatives
are used and `report.json` says so.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_with_meta(path: str, cls) -> tuple[list, list[dict]]:
    items, metas = [], []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                metas.append(d.pop("meta", None) or {})
                items.append(cls.from_dict(d))
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return items, metas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidates")
    ap.add_argument("out_dir")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--retain", default=None)
    ap.add_argument("--previous", default=None)
    ap.add_argument("--candidate-loss", default="sft", choices=["sft", "opsd"])
    ap.add_argument("--mode", default="a@4",
                    help="a = LoRA gradient, b = all parameters of the last 4 layers, c = sketched LoRA "
                         "gradient; a@N / c@N restrict the LoRA gradient to the last N layers, b@N sets "
                         "the number of layers. Default a@4: the cheapest measured plan")
    ap.add_argument("--fallback-modes", default="a@4", help="comma-separated cheaper modes, tried in order")
    ap.add_argument("--sketch-dim", type=int, default=8192)
    ap.add_argument("--sketch-seed", type=int, default=0)
    ap.add_argument("--top-fraction", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-score", type=float, default=None)
    for name, default in (("align", 1.0), ("novelty", 0.25), ("brevity", 0.25), ("redundancy", 0.5), ("harm", 0.5)):
        ap.add_argument(f"--w-{name}", type=float, default=default)
    ap.add_argument("--no-clip-harm", action="store_true", help="let a negative harm raise the score")
    ap.add_argument("--budget-gpu-s", type=float, default=None)
    ap.add_argument("--train-gpu-s", type=float, default=None, help="GPU seconds of the training this selection feeds")
    ap.add_argument("--max-train-fraction", type=float, default=0.2)
    ap.add_argument("--base", default="unsloth/Inkling-2-Mini")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--init-adapter", default=None, help="PEFT adapter dir of the current student")
    ap.add_argument("--teacher-adapter", default=None, help="opsd only: frozen teacher adapter (default: base)")
    ap.add_argument("--opsd-top-k", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0, help="model seed (LoRA initialisation when no --init-adapter)")
    ap.add_argument("--gc-keep-layers", default="0", help="UNSLOTH_GC_KEEP_LAYERS, or 'unset'")
    a = ap.parse_args()

    from rsi.select.grad_align import GradConfig
    from rsi.select.scorer import (
        CandidateItem,
        SelectConfig,
        SelectWeights,
        select_experiences,
    )
    from rsi.train import _runtime as rt
    from rsi.train.data import Rollout, SFTExample, load_examples

    cls = SFTExample if a.candidate_loss == "sft" else Rollout
    cands, metas = read_with_meta(a.candidates, cls)
    if not cands:
        raise SystemExit("no candidates")
    reference = load_examples(a.reference)
    retain = load_examples(a.retain) if a.retain else []
    previous = load_examples(a.previous) if a.previous else []
    kw = {"sketch_dim": a.sketch_dim, "seed": a.sketch_seed}
    cfg = SelectConfig(
        weights=SelectWeights(a.w_align, a.w_novelty, a.w_brevity, a.w_redundancy, a.w_harm),
        top_fraction=a.top_fraction, top_k=a.top_k, min_score=a.min_score, clip_harm=not a.no_clip_harm,
        grad=GradConfig.parse(a.mode, **kw), max_train_fraction=a.max_train_fraction,
        fallback_plans=tuple(GradConfig.parse(m, **kw) for m in a.fallback_modes.split(",") if m))

    model, tok, info = rt.load_model(a.base, max_seq_len=a.max_seq_len, rank=a.rank, seed=a.seed,
                                     init_adapter=a.init_adapter,
                                     gc_keep_layers=None if a.gc_keep_layers == "unset" else a.gc_keep_layers)
    if a.teacher_adapter:
        rt.add_frozen_teacher(model, a.teacher_adapter)
    items = [CandidateItem(c, task_id=str(m.get("task_id", "")), shortest_tokens=m.get("shortest_tokens"))
             for c, m in zip(cands, metas)]
    res = select_experiences(model, tok, items, reference, retain, cfg, previous=previous,
                             budget_gpu_s=a.budget_gpu_s, train_gpu_s=a.train_gpu_s,
                             spent_gpu_s=info["load_s"], max_seq_len=a.max_seq_len,
                             candidate_loss=a.candidate_loss, opsd_top_k=a.opsd_top_k,
                             opsd_frozen_teacher=bool(a.teacher_adapter))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    task_ids = res.report.pop("task_ids")
    with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(rec, ensure_ascii=False) + "\n" for rec in res.records(task_ids))
    with open(out / "selected.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(cands[i].to_dict(), ensure_ascii=False) + "\n" for i in res.order)
    report = {"args": vars(a), "model": info, **res.report}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print("SELECT_JSON " + json.dumps({k: v for k, v in report.items() if k not in ("features", "args")},
                                      default=str))


if __name__ == "__main__":
    main()
