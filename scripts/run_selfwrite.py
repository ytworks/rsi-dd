"""E10 (docs/PLAN.md §8): gradient-free self-editing after SELFWRITE, one step at a time.

A generation is six steps. Each is its own subcommand because they need different
containers; every step is idempotent and resumes from what is on disk, so after an
interruption the same command is run again. `rsi.edit` holds the logic; this file
only wires real services into `rsi.edit.loop.SelfWriteLoop`.

    step     container        needs                         does
    -------  ---------------  ----------------------------  ------------------------------------------
    init     dev or train     -                             fixes the run's settings (run.json)
    review   dev              replicas (--urls)             the current model answers a fresh diag set
    extract  train            1 GPU, loads the real model   weights + review activations -> gen_NNN/inputs
    propose  dev              replicas                      prompt -> K programs
    build    train            CPU only (sandbox, no GPU)    sandbox, validation, caps, composed adapters
    grade    dev              replicas                      each built candidate vs parent, once, hidden set
    decide   dev or train     -                             best strictly positive -> new parent; stop rule
    status / prompt           -                             show the run / print the next prompt
    next                      -                             which step the run needs now (for the host driver)

From the host, scripts/run_selfwrite.sh runs the steps in their containers, generation after
generation, until `decide` reports that the loop has stopped:

    scripts/run_selfwrite.sh --run e10 --urls http://localhost:8000/v1,http://localhost:8001/v1 --train-gpu 4

By hand, one generation (C = docker compose --env-file .env -f docker/compose.yaml):

    U=http://localhost:8000/v1,http://localhost:8001/v1
    $C --profile dev   run --rm dev   python scripts/run_selfwrite.py init    --run e10
    $C --profile dev   run --rm dev   python scripts/run_selfwrite.py review  --run e10 --urls $U
    TRAIN_GPUS=4 $C --profile train run --rm train python scripts/run_selfwrite.py extract --run e10
    $C --profile dev   run --rm dev   python scripts/run_selfwrite.py propose --run e10 --urls $U
    TRAIN_GPUS=4 $C --profile train run --rm train python scripts/run_selfwrite.py build   --run e10
    $C --profile dev   run --rm dev   python scripts/run_selfwrite.py grade   --run e10 --urls $U
    $C --profile dev   run --rm dev   python scripts/run_selfwrite.py decide  --run e10

and again from `review` until `decide` reports that the loop has stopped.

Where things live (the data root is /data in both containers; vLLM mounts <data root>/ckpt
at /ckpt):

    /data/selfwrite/<run>/                 run.json, config.json, state.json, gen_NNN/record.json, ...
    /data/ckpt/selfwrite/<run>/gen_NNN/cK/ peft/ (PEFT names) and vllm/ (served names) of each candidate

Serving: adapters are loaded into the RUNNING replicas as `swe-<hash16>` (POST
/v1/load_lora_adapter) and unloaded after use; at most the parent and one candidate are
loaded at a time. The replicas' --max-loras slots are shared with whatever else uses
them, so do not grade on replicas a pipeline run (scripts/run_generation.sh) is using.

What the model can influence: the text of its programs. What it cannot: the review and
grading items (generated here from `rsi.eval.holdout_gen` with seeds it never sees; the
grading seed is derived from the hashes of the built adapters, i.e. drawn after they are
fixed), the caps, the scorer, the acceptance rule. Programs run only in `build`, inside
the sandbox.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from rsi.edit import api
from rsi.edit.api import Caps
from rsi.edit.loop import (
    BUILT,
    PENDING,
    BuildRequest,
    GradeRequest,
    LoopConfig,
    ParentRef,
    Prepared,
    SelfWriteLoop,
    write_json_atomic,
)
from rsi.edit.runner import EditLimits
from rsi.store.schemas import derive_seed

SERVED_BASE = "thinkingmachines/Inkling-2-Mini"   # the base model's name on the replicas
TRAIN_BASE = "unsloth/Inkling-2-Mini"             # the BF16 base the extraction loads


@dataclasses.dataclass(frozen=True)
class RunSettings:
    """Everything that must not change during a run. Written once by `init`."""

    run: str
    k_candidates: int = 8
    max_barren: int = 3
    max_generations: int | None = None
    accept_on: str = "delta"
    max_rank: int = 64
    max_rel_fro: float = 0.1
    on_violation: str = "project"
    max_adapter_rank: int = 64
    # sandbox
    cpu_s: int = 600
    wall_s: float = 900.0
    memory_mb: int = 32768
    threads: int = 4
    max_output_mb: int = 256
    # review (diag split) and grading (hidden procedural split)
    review_split: str = "diag"
    review_per_template: int = 6
    review_seeds: tuple[int, ...] = (0,)
    grade_split: str = "dev"
    grade_per_template: int = 30
    grade_seeds: tuple[int, ...] = (0, 1, 2)
    effort: float = 0.7
    max_tokens: int = 16000
    max_failed_frac: float = 0.02
    alpha: float = 0.05
    n_boot: int = 2000
    # program generation
    propose_effort: float = 0.9
    propose_max_tokens: int = 32000
    # extraction
    train_base: str = TRAIN_BASE
    served_base: str = SERVED_BASE
    max_seq_len: int = 8192
    span: str = "turn"
    pool: str = "mean"
    max_per_label: int = 128
    layers: tuple[int, ...] | None = None
    kinds: tuple[str, ...] | None = None
    on_shape_mismatch: str = "error"

    def loop_config(self) -> LoopConfig:
        return LoopConfig(k_candidates=self.k_candidates, max_barren=self.max_barren,
                          max_generations=self.max_generations, accept_on=self.accept_on, run_name=self.run)

    def caps(self) -> Caps:
        return Caps(self.max_rank, self.max_rel_fro, self.on_violation)

    def limits(self) -> EditLimits:
        return EditLimits(cpu_s=self.cpu_s, wall_s=self.wall_s, memory_mb=self.memory_mb, threads=self.threads,
                          max_output_mb=self.max_output_mb)


@dataclasses.dataclass(frozen=True)
class Paths:
    run_dir: Path      # records
    ckpt_dir: Path     # adapters, as this container sees them
    serve_prefix: str  # the same directory as vLLM sees it

    def gen(self, gen: int) -> Path:
        return self.run_dir / f"gen_{gen:03d}"

    def adapter_dir(self, gen: int, index: int) -> Path:
        return self.ckpt_dir / f"gen_{gen:03d}" / f"c{index}"

    def serve_path(self, local: str | Path) -> str:
        rel = Path(local).resolve().relative_to(self.ckpt_dir.resolve())
        return f"{self.serve_prefix.rstrip('/')}/{rel.as_posix()}"


def code_version() -> str:
    if os.environ.get("RSI_CODE_VERSION"):
        return os.environ["RSI_CODE_VERSION"]
    try:
        root = Path(__file__).resolve().parents[1]
        git = ["git", "-C", str(root)]
        sha = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=False)
        dirty = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, timeout=10, check=False)
        if sha.returncode == 0:
            return sha.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def load_settings(paths: Paths) -> RunSettings:
    p = paths.run_dir / "run.json"
    if not p.is_file():
        raise SystemExit(f"{p} not found: run `init` first")
    d = json.loads(p.read_text())
    for key in ("review_seeds", "grade_seeds", "layers", "kinds"):
        if d.get(key) is not None:
            d[key] = tuple(d[key])
    return RunSettings(**d)


def served_name(parent: ParentRef, settings: RunSettings) -> str:
    from rsi.edit.grading import adapter_name

    return settings.served_base if parent.sha256 is None else adapter_name(parent.sha256)


def make_loop(paths: Paths, settings: RunSettings, **stages: Any) -> SelfWriteLoop:
    lim = settings.limits()
    return SelfWriteLoop(paths.run_dir, settings.loop_config(), code_version=code_version(),
                         prompt_options={"cpu_s": lim.cpu_s, "wall_s": lim.wall_s, "memory_mb": lim.memory_mb,
                                         "torch_available": True},
                         **stages)


def prepare_from_disk(paths: Paths):
    """`prepare` for the loop: the review and the extraction were made by their own steps;
    check that both exist and belong to this parent."""
    from rsi.edit.grading import load_review, review_summary
    from rsi.train._runtime import file_sha256

    def prepare(gen: int, parent: ParentRef, gen_dir: Path) -> Prepared:
        review, inputs = gen_dir / "review.jsonl", gen_dir / "inputs"
        if not review.is_file():
            raise SystemExit(f"generation {gen} has no review yet: run `review`")
        if not (inputs / api.MANIFEST_NAME).is_file():
            raise SystemExit(f"generation {gen} has no extraction yet: run `extract` (training container)")
        manifest = api.load_manifest(inputs)
        if manifest.source.get("parent_adapter_sha256") != parent.sha256:
            raise SystemExit("the extraction was made with a different parent adapter than the current one")
        if manifest.source.get("review_sha256") != file_sha256(review):
            raise SystemExit("the extraction was made from a different review file")
        return Prepared(str(inputs), review_summary(load_review(review)),
                        {"review_path": str(review), "review_sha256": manifest.source["review_sha256"]})

    return prepare


# ------------------------------------------------------------------------ steps

def cmd_init(a: argparse.Namespace, paths: Paths) -> int:
    fields = {f.name for f in dataclasses.fields(RunSettings)}
    given = {k: v for k, v in vars(a).items() if k in fields and v is not None}
    for key in ("review_seeds", "grade_seeds", "layers", "kinds"):
        if key in given:
            given[key] = tuple(given[key])
    settings = RunSettings(**given)
    settings.caps(), settings.loop_config(), settings.limits()  # validate
    if settings.max_rank > settings.max_adapter_rank:
        raise SystemExit("--max-rank cannot exceed --max-adapter-rank (what the replicas accept)")
    p = paths.run_dir / "run.json"
    if p.is_file():
        if load_settings(paths) != settings:
            raise SystemExit(f"{p} exists with different settings; a run's settings are fixed")
        print(f"run {settings.run} already initialised")
        return 0
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    loop = make_loop(paths, settings)
    if a.parent_adapter:
        from rsi.train._runtime import tensors_sha256
        from rsi.train.adapter_convert import convert

        dst = paths.ckpt_dir / "parent0"
        if dst.exists():
            raise SystemExit(f"{dst} already exists")
        shutil.copytree(a.parent_adapter, dst / "peft")
        convert(dst / "peft", dst / "vllm")
        sha = tensors_sha256(dst / "peft")
        serve = {"peft_dir": str(dst / "peft"), "vllm_dir": str(dst / "vllm"), "sha256": sha}
        loop.set_initial_parent(ParentRef(str(dst / "peft"), sha, None, serve))
    write_json_atomic(p, dataclasses.asdict(settings))
    print(json.dumps({"run_dir": str(paths.run_dir), "ckpt_dir": str(paths.ckpt_dir), "parent": loop.state().parent.sha256}))
    return 0


def ensure_parent_served(adapters: Any, parent: ParentRef, paths: Paths) -> None:
    from rsi.edit.grading import adapter_name

    if parent.sha256 is not None:
        adapters.load(adapter_name(parent.sha256), paths.serve_path(parent.serve["vllm_dir"]))


def cmd_review(a: argparse.Namespace, paths: Paths) -> int:
    from rsi.edit.grading import (
        ReplicaAdapters,
        review_summary,
        run_review,
        save_review,
    )
    from rsi.eval.holdout_gen import RESERVED_SPLITS, generate
    from rsi.serve.client import Client
    from rsi.store.schemas import InferenceConfig

    settings = load_settings(paths)
    loop = make_loop(paths, settings)
    st = loop.state()
    if st.stopped:
        raise SystemExit(f"the loop has stopped: {st.stop_reason}")
    if settings.review_split in RESERVED_SPLITS:
        raise SystemExit(f"split {settings.review_split} is reserved for evaluation and cannot be reviewed")
    out = paths.gen(st.next_gen) / "review.jsonl"
    if out.is_file():
        print(f"{out} exists; nothing to do")
        return 0
    urls = replica_urls(a)
    ensure_parent_served(ReplicaAdapters(urls), st.parent, paths)
    model = served_name(st.parent, settings)
    tasks = generate(settings.review_split, derive_seed("selfwrite", settings.run, "review", st.next_gen),
                     settings.review_per_template)
    cfg = InferenceConfig(reasoning_effort=settings.effort, max_tokens=settings.max_tokens)

    async def go():
        client = Client(urls, model=model, max_concurrency=a.concurrency)
        try:
            return await run_review(client, tasks, cfg, list(settings.review_seeds), model, concurrency=a.concurrency)
        finally:
            await client.aclose()

    items = asyncio.run(go())
    failed = sum(it.failed for it in items)
    if failed > settings.max_failed_frac * len(items):
        raise SystemExit(f"{failed} of {len(items)} review requests failed; nothing was saved")
    save_review(out, items)
    summary = review_summary(items)
    write_json_atomic(out.with_name("review_summary.json"), summary)
    print(json.dumps({"gen": st.next_gen, "model": model, **{k: summary[k] for k in ("n", "n_correct", "n_incorrect")}}))
    return 0


def cmd_extract(a: argparse.Namespace, paths: Paths) -> int:
    from rsi.edit.extract import extract_inkling
    from rsi.train._runtime import file_sha256

    settings = load_settings(paths)
    st = make_loop(paths, settings).state()
    if st.stopped:
        raise SystemExit(f"the loop has stopped: {st.stop_reason}")
    gdir = paths.gen(st.next_gen)
    review, inputs = gdir / "review.jsonl", gdir / "inputs"
    if not review.is_file():
        raise SystemExit(f"{review} not found: run `review` first")
    if (inputs / api.MANIFEST_NAME).is_file():
        print(f"{inputs} exists; nothing to do")
        return 0
    manifest = extract_inkling(
        review_path=review, out_dir=inputs, caps=settings.caps(), base=settings.train_base,
        parent_adapter=st.parent.adapter_dir, max_seq_len=settings.max_seq_len, span=settings.span,
        pool=settings.pool, max_per_label=settings.max_per_label, layers=settings.layers, kinds=settings.kinds,
        on_shape_mismatch=settings.on_shape_mismatch, source={"review_sha256": file_sha256(review), "gen": st.next_gen})
    if manifest.source.get("parent_adapter_sha256") != st.parent.sha256:
        raise SystemExit("internal error: the extraction recorded a different parent hash than the run state")
    print(json.dumps({"gen": st.next_gen, "inputs": str(inputs), "editable_modules": len(manifest.modules),
                      "n_correct": manifest.review["n_correct"], "n_incorrect": manifest.review["n_incorrect"],
                      "skipped_modules": manifest.review.get("skipped_modules", {})}))
    return 0


def cmd_propose(a: argparse.Namespace, paths: Paths) -> int:
    from rsi.edit.grading import ReplicaAdapters
    from rsi.serve.client import Client
    from rsi.store.schemas import InferenceConfig, Role

    settings = load_settings(paths)
    state = make_loop(paths, settings).state()
    model = served_name(state.parent, settings)
    urls = replica_urls(a)
    cfg = InferenceConfig(reasoning_effort=settings.propose_effort, max_tokens=settings.propose_max_tokens)

    def propose(prompt: str, seeds: list[int]) -> list[str]:
        ensure_parent_served(ReplicaAdapters(urls), state.parent, paths)

        async def go():
            client = Client(urls, model=model, max_concurrency=len(seeds))
            try:
                done = await asyncio.gather(*[
                    client.complete_full(task_id=f"selfwrite-{settings.run}-g{state.next_gen}", prompt=prompt,
                                         config=cfg, seed=s, role=Role.student, ckpt=model) for s in seeds])
            finally:
                await client.aclose()
            return [c.attempt.text for c in done]

        return asyncio.run(go())  # a failed request raises: nothing is recorded and the step can be repeated

    loop = make_loop(paths, settings, prepare=prepare_from_disk(paths), propose=propose)
    loop.step_prepare()
    rec = loop.step_propose()
    print(json.dumps({"gen": rec["gen"], "model": model, "prompt_chars": rec["prompt"]["chars"],
                      "programs": sum(c["program_path"] is not None for c in rec["candidates"]),
                      "no_program": [c["candidate_id"] for c in rec["candidates"] if c["status"] == "no_program"]}))
    return 0


def cmd_build(a: argparse.Namespace, paths: Paths) -> int:
    from rsi.edit.build import build_candidate
    from rsi.verify.sandbox import sandbox_available

    if not sandbox_available():
        raise SystemExit("the sandbox cannot start here (bubblewrap / security_opt): run `build` in the training container")
    settings = load_settings(paths)

    def build(req: BuildRequest):
        return build_candidate(req.program, req.inputs_dir, req.work_dir, paths.adapter_dir(req.gen, req.index),
                               parent_adapter=req.parent.adapter_dir, limits=settings.limits(),
                               max_adapter_rank=settings.max_adapter_rank, base_model=settings.train_base,
                               metadata={"run": settings.run, "candidate": req.candidate_id})

    rec = make_loop(paths, settings, build=build).step_build()
    print(json.dumps({"gen": rec["gen"], "status": {c["candidate_id"]: c["status"] for c in rec["candidates"]}}))
    return 0


def cmd_grade(a: argparse.Namespace, paths: Paths) -> int:
    from rsi.edit.grading import (
        ReplicaAdapters,
        adapter_name,
        evaluate_model,
        grade_pair,
        load_results,
        save_results,
    )
    from rsi.eval.holdout_gen import generate
    from rsi.serve.client import Client
    from rsi.store.schemas import InferenceConfig

    settings = load_settings(paths)
    urls = replica_urls(a)
    adapters = ReplicaAdapters(urls)
    cfg = InferenceConfig(reasoning_effort=settings.effort, max_tokens=settings.max_tokens)
    seeds = list(settings.grade_seeds)
    loop = make_loop(paths, settings)
    rec = loop.record(loop.state().next_gen)
    if rec is None:
        raise SystemExit("nothing to grade: run the earlier steps of this generation first")
    # the hidden set is drawn after the candidates are fixed: its seed depends on their hashes
    built = sorted(c["build"]["adapter"]["sha256"] for c in rec["candidates"] if c["status"] in ("built", "graded"))
    grade_seed = derive_seed("selfwrite", settings.run, "grade", rec["gen"], built)
    tasks = generate(settings.grade_split, grade_seed, settings.grade_per_template)

    def make_solver(model: str):
        return Client(urls, model=model, max_concurrency=a.concurrency)

    def run_model(model: str, who: str):
        results = asyncio.run(evaluate_model(make_solver, model, tasks, cfg, seeds, concurrency=a.concurrency))
        failed = sum(r.failed for r in results)
        if failed > settings.max_failed_frac * len(results):
            raise SystemExit(f"{failed} of {len(results)} requests failed for {who}; no grade was recorded")
        return results

    def evaluate(req: GradeRequest):
        parent_file = Path(req.gen_dir) / "parent_results.jsonl"
        ensure_parent_served(adapters, req.parent, paths)
        if parent_file.is_file():
            parent = load_results(parent_file)
        else:
            parent = run_model(served_name(req.parent, settings), "the parent")
            save_results(parent_file, parent)
        name = adapter_name(req.adapter["sha256"])
        adapters.load(name, paths.serve_path(req.adapter["vllm_dir"]))
        try:
            cand = run_model(name, req.candidate_id)
        finally:
            adapters.unload(name)
        save_results(Path(req.work_dir) / "grade_results.jsonl", cand)
        grade = grade_pair(cand, parent, alpha=settings.alpha, n_boot=settings.n_boot)
        grade.detail.update(split=settings.grade_split, grade_seed=grade_seed, served_as=name)
        return grade

    rec = make_loop(paths, settings, evaluate=evaluate).step_grade()
    print(json.dumps({"gen": rec["gen"], "grades": {c["candidate_id"]: (c["grade"] or {}).get("delta")
                                                    for c in rec["candidates"]}}))
    return 0


def cmd_decide(a: argparse.Namespace, paths: Paths) -> int:
    settings = load_settings(paths)
    loop = make_loop(paths, settings)
    rec = loop.step_decide()
    st = loop.state()
    print(json.dumps({"gen": rec["gen"], **rec["decision"], "next_gen": st.next_gen, "parent": st.parent.sha256}))
    return 0


def cmd_status(a: argparse.Namespace, paths: Paths) -> int:
    settings = load_settings(paths)
    loop = make_loop(paths, settings)
    st = loop.state()
    gens = []
    for rec in loop.records():
        gens.append({"gen": rec["gen"], "prepared": bool(rec["prepared"]),
                     "status": {c["candidate_id"]: c["status"] for c in rec["candidates"]},
                     "delta": {c["candidate_id"]: c["grade"]["delta"] for c in rec["candidates"] if c.get("grade")},
                     "decision": rec["decision"]})
    print(json.dumps({"state": st.to_dict(), "generations": gens}, indent=1, default=str))
    return 0


STEPS = ("review", "extract", "propose", "build", "grade", "decide")  # of one generation, in order


def next_step(paths: Paths) -> tuple[str, int, str]:
    """(step, generation, detail): what the run needs next, read from what is on disk.

    The step is `init` for a run without settings, one of `STEPS` for the generation in
    progress (the first one whose work is not complete; every step skips what is done, so
    running it is always safe), or `stopped` once the loop's stop rule has fired. Nothing is
    written and no server or model is needed."""
    if not (paths.run_dir / "run.json").is_file():
        return "init", 0, "the run has no settings yet"
    loop = make_loop(paths, load_settings(paths))
    st = loop.state()
    gen, rec = st.next_gen, loop.record(st.next_gen)
    if rec is not None and rec.get("decision"):
        return "decide", gen, "decided; the run state has not been advanced yet"
    if st.stopped:
        return "stopped", gen, st.stop_reason
    gdir = paths.gen(gen)
    if not (gdir / "review.jsonl").is_file():
        return "review", gen, ""
    if not (gdir / "inputs" / api.MANIFEST_NAME).is_file():
        return "extract", gen, ""
    cands = (rec or {}).get("candidates") or []
    if rec is None or not rec.get("prepared") or not cands or any(c["raw_output_path"] is None for c in cands):
        return "propose", gen, ""
    if any(c["status"] == PENDING for c in cands):
        return "build", gen, ""
    if any(c["status"] == BUILT for c in cands):
        return "grade", gen, ""
    return "decide", gen, ""


def cmd_next(a: argparse.Namespace, paths: Paths) -> int:
    step, gen, detail = next_step(paths)
    print(f"{step} {gen}")
    if detail:
        print(detail, file=sys.stderr)
    return 0


def cmd_prompt(a: argparse.Namespace, paths: Paths) -> int:
    settings = load_settings(paths)
    loop = make_loop(paths, settings, prepare=prepare_from_disk(paths))
    print(loop.build_prompt(loop.step_prepare()))
    return 0


def replica_urls(a: argparse.Namespace) -> list[str]:
    raw = a.urls or os.environ.get("RSI_REPLICA_URLS", "")
    urls = [u for u in raw.split(",") if u]
    if not urls:
        raise SystemExit("this step talks to the replicas: give --urls or set RSI_REPLICA_URLS")
    return urls


# ------------------------------------------------------------------------ CLI

def _ints(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(",") if x != "")


def _strs(text: str) -> tuple[str, ...]:
    return tuple(x for x in text.split(",") if x)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--run", required=True, help="run name; data under <data root>/selfwrite/<run>")
        sp.add_argument("--data-root", default=os.environ.get("RSI_DATA_ROOT", "/data"))
        sp.add_argument("--ckpt-dir", default=None, help="adapter directory (default <data root>/ckpt/selfwrite/<run>)")
        sp.add_argument("--serve-prefix", default=None,
                        help="the adapter directory as vLLM sees it (default /ckpt/selfwrite/<run>)")

    def served(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--urls", default=None, help="comma-separated OpenAI base URLs [RSI_REPLICA_URLS]")
        sp.add_argument("--concurrency", type=int, default=256, help="requests in flight; keep <= ~256 per replica")

    sp = sub.add_parser("init", help="fix the settings of a new run")
    common(sp)
    d = RunSettings(run="")
    sp.add_argument("--parent-adapter", default=None, help="start from this trained adapter (PEFT directory) instead of the base")
    sp.add_argument("--k-candidates", type=int, help=f"programs per generation (default {d.k_candidates})")
    sp.add_argument("--max-barren", type=int, help=f"stop after this many generations without an accepted edit (default {d.max_barren})")
    sp.add_argument("--max-generations", type=int)
    sp.add_argument("--accept-on", choices=["delta", "lower"], help="judge by the paired difference (default) or its lower bound")
    sp.add_argument("--max-rank", type=int, help=f"rank cap of one edit per module (default {d.max_rank})")
    sp.add_argument("--max-rel-fro", type=float, help=f"relative Frobenius cap of one edit per module (default {d.max_rel_fro})")
    sp.add_argument("--on-violation", choices=["project", "reject"])
    sp.add_argument("--max-adapter-rank", type=int, help="rank the replicas accept (--max-lora-rank, default 64)")
    for name, typ in (("cpu-s", int), ("wall-s", float), ("memory-mb", int), ("threads", int), ("max-output-mb", int),
                      ("review-per-template", int), ("grade-per-template", int), ("effort", float), ("max-tokens", int),
                      ("max-failed-frac", float), ("alpha", float), ("n-boot", int), ("propose-effort", float),
                      ("propose-max-tokens", int), ("max-seq-len", int), ("max-per-label", int)):
        sp.add_argument(f"--{name}", type=typ)
    sp.add_argument("--review-split", choices=["diag"], help="the review set is always the diag split")
    sp.add_argument("--grade-split", choices=["dev", "meta_dev", "gate"], help=f"hidden grading split (default {d.grade_split})")
    sp.add_argument("--review-seeds", type=_ints)
    sp.add_argument("--grade-seeds", type=_ints)
    sp.add_argument("--train-base")
    sp.add_argument("--served-base")
    sp.add_argument("--span", choices=["turn", "prompt", "all"])
    sp.add_argument("--pool", choices=["mean", "last"])
    sp.add_argument("--layers", type=_ints, help="editable layers, e.g. 6,7,8 (default: all)")
    sp.add_argument("--kinds", type=_strs, help="editable projections out of q,k,v,o,gate (default: all)")
    sp.add_argument("--on-shape-mismatch", choices=["error", "skip"])
    sp.set_defaults(fn=cmd_init)

    for name, fn, is_served, text in (
            ("review", cmd_review, True, "[dev] the current model answers a fresh diag set"),
            ("extract", cmd_extract, False, "[train, GPU] weights and review activations"),
            ("propose", cmd_propose, True, "[dev] ask the model for K edit programs"),
            ("build", cmd_build, False, "[train, CPU] sandbox, validate, compose, write adapters"),
            ("grade", cmd_grade, True, "[dev] grade each built candidate once against the parent"),
            ("decide", cmd_decide, False, "accept the best strictly positive candidate, or none"),
            ("status", cmd_status, False, "print the run state"),
            ("next", cmd_next, False, "print `<step> <generation>`: what the run needs next (init, a step, stopped)"),
            ("prompt", cmd_prompt, False, "print the prompt of the current generation")):
        sp = sub.add_parser(name, help=text)
        common(sp)
        if is_served:
            served(sp)
        sp.set_defaults(fn=fn)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if not a.run or not all(ch.isalnum() or ch in "_.-" for ch in a.run) or a.run.startswith("."):
        raise SystemExit(f"bad run name {a.run!r}")
    root = Path(a.data_root)
    paths = Paths(run_dir=root / "selfwrite" / a.run,
                  ckpt_dir=Path(a.ckpt_dir) if a.ckpt_dir else root / "ckpt" / "selfwrite" / a.run,
                  serve_prefix=a.serve_prefix or f"/ckpt/selfwrite/{a.run}")
    return a.fn(a, paths)


if __name__ == "__main__":
    sys.exit(main())
