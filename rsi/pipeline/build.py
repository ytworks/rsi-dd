"""BUILD: make the candidate adapter servable and get it served.

There is no merge and no re-quantisation (docs/compat.md: vLLM rejects a BF16-merged model
and NVFP4 export is unavailable). BUILD

1. converts the adapter's tensor names for vLLM (`rsi.train.adapter_convert`; TRAIN has
   normally done it already, see `convert_adapter`: the conversion is a pure function of the
   adapter, which is why TRAIN can report the served hash and the state machine can
   register the candidate before BUILD),
2. writes a serve manifest, <data root>/serve/gen_NNNN/manifest.json, listing the LoRA
   modules EVAL needs (candidate, parent, best ancestor) with their paths as vLLM sees them,
3. loads the candidate (and the parent's adapter) into every running replica through
   POST /v1/load_lora_adapter and checks GET /models (`Runtime.ensure_served`). No server
   is restarted. If a replica cannot do it the stage raises `StageFailure`; nothing is
   marked done, so the generation can be run again.

Fallback when runtime loading is unavailable: start vLLM with the manifest's modules as
`--lora-modules` (scripts/run_generation.sh --restart-servers does that); step 3 then finds
the names already listed and loads nothing.

Track B (`ctx.track`): the same, with step 3 on every replica group that needs the candidate -
the student-pass replicas, and the teacher-pass ones when EVAL compares there or ladder level 5
uses the adapter (`rsi.pipeline.trackb.build_trackb`).

Hashes of the resulting checkpoint: `served_hash` is the sha256 of the converted
safetensors file; `master_hash` is a hash of (base model id, adapter hash) because no
separate BF16 master exists in this representation.

    python -m rsi.pipeline.build manifest --gen N --phase pre|eval

prints one `name=path` line per LoRA module the servers need for that phase
(pre: the parent, for PROPOSE..SELECT; eval: candidate, parent and best ancestor) and,
for `eval`, converts the trained adapter and writes the manifest. Only the fallback needs it.

    python -m rsi.pipeline.build phase --gen N

prints where the generation is: `pre` (ANALYZE..SELECT), `train` (enough experiences are
selected; TRAIN is next or under way), `eval` (an adapter is trained), `done`, or
`insufficient` (SELECT came up short after the last allowed loop back to PROPOSE). When a
stage has handed over to the other container (`rsi.orchestrator.stages.NeedsContainer`) and
is waiting for it, the container follows after a colon: `train:dev`, `train:train`.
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
from rsi.orchestrator.state_machine import pending_container
from rsi.pipeline.runtime import Runtime, adapter_name, write_json_atomic
from rsi.store.schemas import Track, content_hash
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


def convert_adapter(src: Path) -> Path:
    """Write the vLLM form of the PEFT adapter in `src` next to it (`<src>/../vllm`) unless it is
    there, and return that directory. The result depends on the adapter only, so whoever
    converts first (TRAIN, or BUILD) decides nothing. Raises `UnsupportedAdapter` for tensors
    or a rank vLLM cannot serve, `FileNotFoundError` when the adapter is missing."""
    dst = src.parent / "vllm"
    if not (dst / "convert.json").is_file():
        tmp = dst.with_name(f".tmp-vllm-{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        summary = convert(src, tmp)
        (tmp / "convert.json").write_text(json.dumps(summary, sort_keys=True))
        shutil.rmtree(dst, ignore_errors=True)
        try:
            os.replace(tmp, dst)
        except OSError:  # another process converted the same adapter first
            shutil.rmtree(tmp, ignore_errors=True)
            if not (dst / "convert.json").is_file():
                raise
    cfg = json.loads((dst / "adapter_config.json").read_text())
    if int(cfg.get("r") or 0) > MAX_LORA_RANK:
        raise UnsupportedAdapter(f"adapter rank {cfg.get('r')} exceeds --max-lora-rank {MAX_LORA_RANK}")
    return dst


def checkpoint_hashes(base_model: str, adapter_hash: str, vllm_dir: Path) -> tuple[str, str]:
    """(master_hash, served_hash) of an adapter checkpoint: there is no BF16 master of its own, so
    the first is a hash of (base model id, adapter hash); the second is the sha256 of the file
    vLLM loads."""
    return (content_hash({"base": base_model, "adapter": adapter_hash}),
            _sha256(vllm_dir / "adapter_model.safetensors"))


def prepare(rt: Runtime, gen: int, adapter_hash: str, adapter_path: str, parent_ckpt: str,
            best_ancestor_ckpt: str) -> dict:
    """Convert the adapter (idempotent) and write the serve manifest. Returns the manifest."""
    dst = convert_adapter(rt.ckpt_dir / adapter_path)
    master_hash, served_hash = checkpoint_hashes(rt.config.base_model, adapter_hash, dst)
    cand = _module(rt, adapter_hash, "candidate")
    others = [m for m in lineage_modules(rt, [("parent", parent_ckpt), ("ancestor", best_ancestor_ckpt)])
              if m["name"] != cand["name"]]
    from rsi.serve import binding

    peft = rt.ckpt_dir / adapter_path
    try:  # the candidate's binding (TRAIN wrote it; an adapter installed otherwise gets it here)
        bound = binding.read(peft) or binding.write(peft.parent, rt.config, peft)
    except binding.BindingError as e:
        raise StageFailure(str(e)) from e
    rt.check_bindings([adapter_hash])
    manifest = {
        "gen": gen, "base_model": rt.config.base_model, "candidate": cand["name"],
        "max_lora_rank": MAX_LORA_RANK, "lora_modules": [cand, *others],
        "required_models": sorted({cand["name"], rt.model_name(parent_ckpt), rt.model_name(best_ancestor_ckpt)}),
        "served_hash": served_hash, "master_hash": master_hash, "binding": bound,
    }
    write_json_atomic(manifest_path(rt.root, gen), manifest)
    return manifest


class Build:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: BuildInput) -> BuildOutput:
        rt = self.rt
        if ctx.track == Track.b:
            from rsi.pipeline import trackb  # imported here: trackb imports this module

            return trackb.build_trackb(rt, ctx, inp)
        try:
            man = prepare(rt, ctx.gen, inp.adapter_hash, inp.adapter_path, inp.parent_ckpt, ctx.best_ancestor_ckpt)
        except (UnsupportedAdapter, FileNotFoundError) as e:
            raise StageFailure(f"cannot convert the adapter for serving: {e}") from e
        rt.ensure_served([inp.parent_ckpt], adapter_hashes=[inp.adapter_hash])
        if not ctx.replay:  # what the served candidate does now, for `python -m rsi.serve.reproduce` later
            from rsi.serve.reproduce import record_reference, serve_dir

            try:
                man["reference"] = record_reference(rt, ctx, inp.adapter_hash)
            except StageFailure as e:  # the reference is a convenience of the operator's: BUILD stands
                man["reference"] = {"error": str(e)[:500]}
                write_json_atomic(serve_dir(rt.root, ctx.gen) / "reference_summary.json", man["reference"])
            write_json_atomic(manifest_path(rt.root, ctx.gen), man)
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
            phase, waiting = next_phase(rt, a.gen), pending_container(rt.registry, a.gen)
            print(phase if waiting is None or phase == "done" else f"{phase}:{waiting}")
            return 0
        for mod in phase_modules(rt, a.gen, a.phase):
            print(f"{mod['name']}={mod['path']}")
    finally:
        rt.registry.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
