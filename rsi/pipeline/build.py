"""BUILD: make the candidate adapter servable and get it served.

There is no merge and no re-quantisation (docs/compat.md: vLLM rejects a BF16-merged model
and NVFP4 export is unavailable). BUILD

1. converts the adapter's tensor names for vLLM (`rsi.train.adapter_convert`),
2. writes a serve manifest, <data root>/serve/gen_NNNN/manifest.json, listing the LoRA
   modules EVAL needs (candidate, parent, best ancestor) with their paths as vLLM sees them,
3. loads the candidate (and the parent's adapter) into every running replica through
   POST /v1/load_lora_adapter and checks GET /models (`Runtime.ensure_served`). No server
   is restarted. If a replica cannot do it the stage raises `StageFailure`; nothing is
   marked done, so the generation can be run again.

Fallback when runtime loading is unavailable: start vLLM with the manifest's modules as
`--lora-modules` (scripts/run_generation.sh --restart-servers does that); step 3 then finds
the names already listed and loads nothing.

Hashes of the resulting checkpoint: `served_hash` is the sha256 of the converted
safetensors file; `master_hash` is a hash of (base model id, adapter hash) because no
separate BF16 master exists in this representation.

    python -m rsi.pipeline.build manifest --gen N --phase pre|eval

prints one `name=path` line per LoRA module the servers need for that phase
(pre: the parent, for PROPOSE..SELECT; eval: candidate, parent and best ancestor) and,
for `eval`, converts the trained adapter and writes the manifest. Only the fallback needs it.

    python -m rsi.pipeline.build phase --gen N

prints which container the generation needs next: `pre` (ANALYZE..SELECT, dev image),
`train` (enough experiences are selected), `eval` (an adapter is trained), `done`, or
`insufficient` (SELECT came up short after the last allowed loop back to PROPOSE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from rsi.orchestrator.stages import (
    BuildInput,
    BuildOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.pipeline.runtime import Runtime, adapter_name, write_json_atomic
from rsi.store.schemas import content_hash
from rsi.train.adapter_convert import UnsupportedAdapter, convert

MAX_LORA_RANK = 64


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def manifest_path(root: Path, gen: int) -> Path:
    return Path(root) / "serve" / f"gen_{gen:04d}" / "manifest.json"


def _module(rt: Runtime, adapter_hash: str, role: str) -> dict:
    return {"name": adapter_name(adapter_hash), "path": rt.serve_path(adapter_hash), "role": role,
            "adapter_hash": adapter_hash}


def lineage_modules(rt: Runtime, ckpts: list[tuple[str, str]]) -> list[dict]:
    """LoRA modules for (role, ckpt id) pairs; the base model needs none. Deduplicated by name."""
    out: dict[str, dict] = {}
    for role, ckpt in ckpts:
        h = rt.lineage.checkpoint(ckpt).adapter_hash
        if h is not None:
            out.setdefault(adapter_name(h), _module(rt, h, role))
    return list(out.values())


def prepare(rt: Runtime, gen: int, adapter_hash: str, adapter_path: str, parent_ckpt: str,
            best_ancestor_ckpt: str) -> dict:
    """Convert the adapter (idempotent) and write the serve manifest. Returns the manifest."""
    src = rt.ckpt_dir / adapter_path
    dst = src.parent / "vllm"
    if not (dst / "convert.json").is_file():
        tmp = dst.with_name(f".tmp-vllm-{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        summary = convert(src, tmp)
        (tmp / "convert.json").write_text(json.dumps(summary, sort_keys=True))
        shutil.rmtree(dst, ignore_errors=True)
        os.replace(tmp, dst)
    cfg = json.loads((dst / "adapter_config.json").read_text())
    if int(cfg.get("r") or 0) > MAX_LORA_RANK:
        raise UnsupportedAdapter(f"adapter rank {cfg.get('r')} exceeds --max-lora-rank {MAX_LORA_RANK}")
    cand = _module(rt, adapter_hash, "candidate")
    others = [m for m in lineage_modules(rt, [("parent", parent_ckpt), ("ancestor", best_ancestor_ckpt)])
              if m["name"] != cand["name"]]
    manifest = {
        "gen": gen, "base_model": rt.config.base_model, "candidate": cand["name"],
        "max_lora_rank": MAX_LORA_RANK, "lora_modules": [cand, *others],
        "required_models": sorted({cand["name"], rt.model_name(parent_ckpt), rt.model_name(best_ancestor_ckpt)}),
        "served_hash": _sha256(dst / "adapter_model.safetensors"),
        "master_hash": content_hash({"base": rt.config.base_model, "adapter": adapter_hash}),
    }
    write_json_atomic(manifest_path(rt.root, gen), manifest)
    return manifest


class Build:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: BuildInput) -> BuildOutput:
        rt = self.rt
        try:
            man = prepare(rt, ctx.gen, inp.adapter_hash, inp.adapter_path, inp.parent_ckpt, ctx.best_ancestor_ckpt)
        except (UnsupportedAdapter, FileNotFoundError) as e:
            raise StageFailure(f"cannot convert the adapter for serving: {e}") from e
        rt.ensure_served([inp.parent_ckpt], adapter_hashes=[inp.adapter_hash])
        return BuildOutput(master_hash=man["master_hash"], served_hash=man["served_hash"],
                           served_path=rt.serve_path(inp.adapter_hash), quant_divergence=None)


# ------------------------------------------------------------------------ CLI

def _runtime(config: str, data_root: str | None) -> Runtime:
    from rsi.orchestrator.config import StrategyStore, load_config
    from rsi.orchestrator.factories import Services
    from rsi.orchestrator.generation import Lineage
    from rsi.store.artifacts import ArtifactStore
    from rsi.store.registry import Registry

    cfg, _ = load_config(config, data_root)
    reg = Registry(cfg.root())
    return Runtime.from_services(Services(cfg, reg, ArtifactStore(cfg.root()), StrategyStore(cfg.root()),
                                          Lineage(reg)))


def phase_modules(rt: Runtime, gen: int, phase: str) -> list[dict]:
    from rsi.orchestrator.state_machine import read_envelope, read_manifest

    m = read_manifest(rt.root, gen)
    parent = m.parent_ckpt if m else rt.lineage.current(rt.config.track)
    if phase == "pre":
        return [] if parent is None else lineage_modules(rt, [("parent", parent)])
    if m is None:
        raise SystemExit(f"generation {gen} was never started")
    outs = [env["output"] for env in (read_envelope(rt.artifacts, ref) for state, _, ref in
                                      rt.registry.done_states(gen) if state == State.TRAIN.value)
            if env["status"] == "ok"]
    if not outs:
        raise SystemExit(f"generation {gen} has no completed TRAIN")
    return prepare(rt, gen, outs[-1]["adapter_hash"], outs[-1]["adapter_path"], m.parent_ckpt,
                   m.best_ancestor_ckpt)["lora_modules"]


def next_phase(rt: Runtime, gen: int) -> str:
    from rsi.orchestrator.state_machine import MAX_PROPOSE_LOOPS, read_envelope

    envs = [read_envelope(rt.artifacts, ref) for _, _, ref in rt.registry.done_states(gen)]
    by = {s: [e for e in envs if e["state"] == s.value] for s in (State.META, State.TRAIN, State.SELECT)}
    if by[State.META]:
        return "done"
    if any(e["status"] == "ok" for e in by[State.TRAIN]):
        return "eval"
    if by[State.SELECT]:
        last = by[State.SELECT][-1]
        if last["output"]["n_selected"] >= last["input"]["min_experiences"]:
            return "train"
        if len(by[State.SELECT]) > MAX_PROPOSE_LOOPS:
            return "insufficient"
    return "pre"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rsi.pipeline.build", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.environ.get("RSI_CONFIG", "configs/base.yaml"))
    ap.add_argument("--data-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("manifest")
    sp.add_argument("--gen", type=int, required=True)
    sp.add_argument("--phase", choices=["pre", "eval"], required=True)
    sp = sub.add_parser("phase")
    sp.add_argument("--gen", type=int, required=True)
    a = ap.parse_args(argv)
    rt = _runtime(a.config, a.data_root)
    try:
        if a.cmd == "phase":
            print(next_phase(rt, a.gen))
            return 0
        for mod in phase_modules(rt, a.gen, a.phase):
            print(f"{mod['name']}={mod['path']}")
    finally:
        rt.registry.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
