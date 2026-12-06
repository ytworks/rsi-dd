"""Summary of what the stages of one generation produced, from the recorded outputs.

    python -m rsi.pipeline.report --gen N [--config PATH] [--data-root DIR]

Prints JSON: per execution the proposal valid rate and rejection reasons, the p_S
distribution, teacher solves by ladder level, selection counts, and time / tokens per stage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

from rsi.orchestrator.state_machine import gen_dir, read_envelope
from rsi.pipeline.runtime import Runtime
from rsi.store.schemas import Attempt


def _stage_usage(rt: Runtime, gen: int) -> list[dict]:
    p = gen_dir(rt.root, gen) / "run_log.jsonl"
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") in ("done", "diverged", "stage_failed", "budget_exceeded", "error") and "label" in e:
                out.append({k: e.get(k) for k in ("label", "event", "duration_s", "gpu_s", "tokens", "detail")
                            if e.get(k) is not None})
    return out


def summarize(rt: Runtime, gen: int) -> dict:
    out: dict = {"gen": gen, "executions": []}
    for state, _, ref in rt.registry.done_states(gen):
        env = read_envelope(rt.artifacts, ref)
        o, row = env["output"] or {}, {"label": env["label"], "status": env["status"]}
        if state == "PROPOSE":
            ts = rt.get_json(o["task_set_ref"])
            kinds = Counter(t.kind for t in rt.tasks(ts["task_ids"]))
            toks = [r["out_tokens"] for r in ts["records"] if r["out_tokens"] is not None]
            row |= {"n_proposed": o["n_proposed"], "n_valid": o["n_valid"],
                    "valid_rate": round(o["n_valid"] / o["n_proposed"], 4) if o["n_proposed"] else None,
                    "rejections": ts["rejections"], "n_tasks": len(ts["task_ids"]), "tasks_by_kind": dict(kinds),
                    "mean_proposal_tokens": round(sum(toks) / len(toks)) if toks else None,
                    "buffer_size": ts["buffer_size"]}
        elif state == "STUDENT":
            st = rt.get_json(o["attempt_set_ref"])
            ps = st["p_s"]
            atts = rt.attempts(a for v in st["attempts"].values() for a in v)
            kind = {t.task_id: t.kind for t in rt.tasks(ps)}
            by_kind: dict[str, list[float]] = {}
            for tid, p in ps.items():
                by_kind.setdefault(kind[tid], []).append(p)
            row |= {"model": st["model"], "n_tasks": o["n_tasks"], "n_attempts": o["n_attempts"],
                    "n_failed_requests": st["n_failed_requests"],
                    "p_s_zero": sum(p == 0 for p in ps.values()),
                    "p_s_between": sum(0 < p < 1 for p in ps.values()),
                    "p_s_one": sum(p == 1 for p in ps.values()),
                    "p_s_histogram": dict(sorted(Counter(f"{p:.3f}" for p in ps.values()).items())),
                    "mean_p_s": round(sum(ps.values()) / len(ps), 4) if ps else None,
                    "mean_p_s_by_kind": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_kind.items())},
                    "mean_tokens": round(sum(a.out_tokens for a in atts) / len(atts)) if atts else None,
                    "truncated": sum(a.out_tokens >= a.config.max_tokens for a in atts)}
        elif state == "TEACH":
            res = rt.get_json(o["attempt_set_ref"])["results"]
            row |= {"n_attempted": o["n_attempted"], "n_solved": o["n_solved"],
                    "solved_at_level": dict(sorted(Counter(str(r["final_level"]) for r in res.values()
                                                           if r["solved"]).items())),
                    "stop_reasons": dict(Counter(r["stop_reason"] for r in res.values())),
                    "n_requests": sum(len(r["attempts"]) for r in res.values()),
                    "n_request_errors": sum(r["n_errors"] for r in res.values()),
                    "tokens": sum(r["total_tokens"] for r in res.values())}
        elif state == "VERIFY":
            cs = rt.get_json(o["experience_candidates_ref"])
            sol = [c["solution"] for c in cs["candidates"] if c["solution"]]
            row |= {"n_verdicts": o["n_verdicts"], "n_passed": o["n_passed"], "n_candidates": o["n_candidates"],
                    "solutions_from": dict(Counter(s["role"] for s in sol)),
                    "recheck_failed": len(cs["recheck_failed"])}
        elif state == "SELECT":
            lines = [json.loads(x) for x in rt.artifacts.get_bytes(o["selected_set_ref"]).decode().splitlines()]
            row |= {"n_candidates": o["n_candidates"], "n_selected": o["n_selected"],
                    "examples_with_reasoning": sum(bool(x.get("reasoning")) for x in lines),
                    "mean_answer_chars": round(sum(len(x["answer"]) for x in lines) / len(lines)) if lines else None,
                    "mean_reasoning_chars": round(sum(len(x.get("reasoning") or "") for x in lines) / len(lines))
                    if lines else None, "selected_set_ref": o["selected_set_ref"]}
        else:
            row |= {k: v for k, v in o.items() if not isinstance(v, (list, dict))}
        out["executions"].append(row)
    out["usage"] = _stage_usage(rt, gen)
    out["n_attempt_records"] = len(rt.registry.ids(Attempt, gen))
    return out


def main(argv: list[str] | None = None) -> int:
    from rsi.pipeline.build import _runtime

    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.report", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--gen", type=int, required=True)
    a = ap.parse_args(argv)
    rt = _runtime(a.config, a.data_root)
    try:
        print(json.dumps(summarize(rt, a.gen), indent=1))
    finally:
        rt.registry.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
