"""Offline vision adapter trials. A process owns exactly one private arm."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import math
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from rsi.store.schemas import derive_seed
from rsi.train import _runtime as rt
from rsi.train.data import (
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    END_SAMPLING,
    MESSAGE_MODEL,
)

from . import dev_diagnostics, session, train
from .common import (
    MODEL_REV,
    TRAIN_REV,
    config,
    digest,
    dumps,
    read,
    sha,
    version,
    write,
)
from .data import keys, load
from .evaluation import task_set
from .live import Recipe, settings
from .stream import TrainStream
from .tasks import MedChemScorer
from .vision_adapter import (
    ARMS,
    Incompatible,
    attach,
    require_updates,
    restore_state,
    save_state,
    train_batch,
)


def decode_turn(tok, ids):
    """Score exactly one completed Inkling answer. Never parse JSON from a thought."""
    m, think, text, end, eos = tok.convert_tokens_to_ids(
        [MESSAGE_MODEL, CONTENT_THINKING, CONTENT_TEXT, END_MESSAGE, END_SAMPLING]
    )
    special = {m, think, text, end, eos}
    if len(special) != 5 or eos != tok.eos_token_id:
        raise Incompatible("unsupported turn framing")
    special |= set(tok.all_special_ids) | set(tok.get_added_vocab().values())
    answer = ""
    truncated = not ids or ids[-1] != eos
    reasoning = []
    if ids[:2] == [m, think]:
        stop = ids.index(end) if end in ids else len(ids)
        reasoning = ids[2:stop]
        ids = ids[stop + 1 :]
    if (
        ids[:2] == [m, text]
        and ids[-2:] == [end, eos]
        and special.isdisjoint(ids[2:-2])
        and special.isdisjoint(reasoning)
    ):
        answer = tok.decode(ids[2:-2], skip_special_tokens=False)
    return {
        "answer": answer,
        "truncated": truncated,
        "reasoning_tokens": len(reasoning),
        "reasoning": tok.decode(reasoning, skip_special_tokens=False),
    }


def prompt(trainer, task):
    """Render only user content. The SMILES control receives no image tokens."""
    import torch

    proc = trainer.proc
    if (
        not task.image_refs
        or "\nReference drawing identities (SMILES):\n" in task.prompt
    ):
        messages = [
            {"role": "user", "content": [{"type": "text", "text": task.prompt}]}
        ]
        text = proc.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=trainer.cfg["effort"],
        )
        ids = proc.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids
        if (ids == proc.image_token_id).any():
            raise Incompatible("unexpected image in the text control")
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    batch = train.encode(
        trainer.proc, train.Example(task, "{}"), trainer.cfg, allow_windows=True
    )
    ids = batch["ids"][:, : -len(batch["labels"])]
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "pixel_values": batch["pixel_values"],
        "image_grid_thw": batch["image_grid_thw"],
    }


def calls(model, layout):
    return {name: model.get_submodule(name).vision_calls for name in layout}


def check_calls(model, before):
    if any(now <= before[key] for key, now in calls(model, before).items()):
        raise Incompatible("vision projection bypassed during inference")


def probe(trainer, task, layout):
    """Hash a single next-token distribution without serializing model outputs."""
    import torch

    batch = prompt(trainer, task)
    ids = batch["input_ids"]
    batch.update(ids=ids, cols=torch.tensor([ids.shape[1] - 1]))
    before = calls(trainer.model, layout)
    trainer.model.eval()
    with torch.no_grad():
        z = train.positions(trainer.model, batch, lambda z: z.float(), ())
    check_calls(trainer.model, before)
    if not z.isfinite().all():
        raise Incompatible("nonfinite probe")
    return hashlib.sha256(z.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def generate(trainer, task, seed, layout, check):
    import torch
    from transformers import StoppingCriteriaList

    check()
    model = trainer.model
    model.eval()
    rt.seed_everything(seed)
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in prompt(trainer, task).items()}
    n = batch["input_ids"].shape[1]
    remaining = model.config.text_config.max_position_embeddings - n
    if remaining <= 0:
        raise Incompatible("prompt exhausts native context")
    tok = trainer.proc.tokenizer
    before = calls(model, layout) if "pixel_values" in batch else {}

    def budget(*args, **kwargs):
        check()
        return False

    with torch.no_grad():
        result = model.generate(
            **batch,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=remaining,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            stopping_criteria=StoppingCriteriaList([budget]),
            return_dict_in_generate=False,
        )
    check()
    check_calls(model, before)
    if result.shape[0] != 1 or not torch.equal(result[0, :n], batch["input_ids"][0]):
        raise Incompatible("unrecognized generation result")
    ids = result[0, n:].tolist()
    return dict(decode_turn(tok, ids), tokens=len(ids))


def measure(tasks, seed, infer):
    """Public development scores and image controls have separate denominators."""
    scorer = MedChemScorer()
    rows = []
    by_skill = {}
    direct = {}
    for task in tasks:
        spec = task.verifier_spec
        reply = infer(task, derive_seed("vision-trial", seed, task.task_id))
        answer = "" if reply["truncated"] else reply["answer"]
        verdict = scorer.score(spec, answer)
        skill = spec["skills"][0]
        primary = verdict.component_scores[skill]
        by_skill.setdefault(skill, []).append(primary)
        if spec["family"] == "structure":
            scores = direct.setdefault(
                spec["topic"], {"original": [], "redrawn": [], "no_image": []}
            )
            scores["original"].append(primary)
            for arm, control in dev_diagnostics.direct_controls(task).items():
                probe_reply = infer(
                    control, derive_seed("vision-trial", seed, task.task_id)
                )
                text = "" if probe_reply["truncated"] else probe_reply["answer"]
                scores[arm].append(scorer.score(spec, text).component_scores[skill])
        rows.append(
            [
                verdict.credit,
                primary,
                verdict.passed,
                "parse_error" in verdict.flags,
                reply["truncated"],
                reply["tokens"],
                reply["reasoning_tokens"],
                dev_diagnostics.cell(task, answer, reasoning=reply["reasoning"]),
            ]
        )

    def controls(offset):
        absent = {}

        def ask(key, queries):
            replies = []
            for i, (task, sample, _) in enumerate(queries):
                trial_seed = derive_seed(seed, sample)
                replies.append(infer(task, trial_seed))
                if i % len(dev_diagnostics.CONTROLS) == 0:
                    # Same exact text, no images and no replacement SMILES.
                    reply = infer(dev_diagnostics.no_image(task), trial_seed)
                    answer = "" if reply["truncated"] else reply["answer"]
                    spec = task.verifier_spec
                    absent[spec["topic"]] = scorer.score(spec, answer).credit
            return replies

        result = dev_diagnostics.ablate("trial", tasks, ask, offset)
        for topic, group in result.items():
            group["no_image"] = {
                "credit": absent[topic],
                "image_gain": group["original"]["credit"] - absent[topic],
            }
        return result

    return {
        "n": len(rows),
        "credit": mean(r[0] for r in rows),
        "exact": sum(r[2] for r in rows),
        "primary": {k: {"n": len(v), "credit": mean(v)} for k, v in by_skill.items()},
        "invalid_rate": mean(r[3] for r in rows),
        "truncated_rate": mean(r[4] for r in rows),
        "tokens": mean(r[5] for r in rows),
        "reasoning_tokens": mean(r[6] for r in rows),
        "diagnostics": dev_diagnostics.summarize(rows),
        "controls": [controls(offset) for offset in (0, 1)],
        "direct_controls": {
            topic: {
                "n": len(scores["original"]),
                **{k: mean(v) for k, v in scores.items()},
            }
            for topic, scores in direct.items()
        },
    }


def cohorts(public, cfg):
    records = load(public, "train", cfg)
    dev = load(public, "train_dev", cfg)
    seen = set()
    for case in [*records, *dev]:
        identifiers = keys(case)
        if not seen.isdisjoint(identifiers):
            raise ValueError("overlapping train/dev sources, identities or series")
        seen.update(identifiers)
    if len(dev) != cfg["sizes"]["train_dev"] or len(records) < cfg["min_train"]:
        raise ValueError("incomplete development cohorts")
    return records, task_set(dev, "train_dev", cfg["seed"])


def train_arm(trainer, out, trial, records, recipe, check):
    protocol = trial["protocol"]
    stream = TrainStream(dict(trainer.cfg, seed=protocol["seed"]), records)
    folders = sorted(out.glob("step-*"))
    history = restore_state(folders[-1], trainer, trial) if folders else []
    cursor = {}
    for i in range(protocol["steps"]):
        check()
        from rsi.continuous.controller import steps_for

        within = i
        generation = 1
        opts = settings()
        while within >= steps_for(generation, opts):
            within -= steps_for(generation, opts)
            generation += 1
        examples, cursor, _ = stream.reserve_batch(
            generation, within, cursor, [], recipe
        )
        order = digest([e.key() for e in examples])
        if i < len(history):
            if order != history[i]["batch"]:
                raise Incompatible("training examples changed during resume")
            continue
        update = train_batch(trainer, examples, recipe)
        history.append(dict(update, batch=order, examples=len(examples)))
        save_state(out, trainer, trial, history)
    require_updates(trial["layout"], history)
    return history


def experiment(args, check):
    from .prepare import stage_cache

    if rt._KEPT or settings()["vision"] != {"trial_only": True, "auto_promote": False}:
        raise Incompatible(
            "a fresh isolated process and trial-only settings are required"
        )
    cfg = config()
    legacy = getattr(args, "legacy", False)
    base = Recipe(lr=cfg["lr"])
    recipe = base.main_policy() if legacy else base.v3_policy()
    if not legacy and args.parent != "M0":
        raise Incompatible("new vision trials must start from M0")
    records, tasks = cohorts(args.public, cfg)
    from .development_split import training
    from .numeric_loss import NumericObjective

    if not legacy:
        records = training(records)
    with tempfile.TemporaryDirectory() as tmp:
        stage_cache(args.hf, Path(tmp))
        check()
        # Keep Unsloth first in the import order.
        import unsloth  # isort: skip  # noqa: F401
        import torch  # isort: skip

        if torch.cuda.device_count() != 1:
            raise Incompatible("expose exactly one dedicated GPU")
        torch.cuda.reset_peak_memory_stats()
        trainer = session.TrainerSession(
            args.ckpt, cfg, args.seed, hf=args.hf, lineage="vision"
        ).start(args.parent)
        check()
        if not legacy:
            trainer.numeric_objective = NumericObjective(records)
        initial = probe(trainer, tasks[0], {})
        layout = attach(trainer, args.arm, args.seed)
        if probe(trainer, tasks[0], layout) != initial:
            raise Incompatible(
                "zero-initialized adapters changed the initial distribution"
            )
        protocol = {
            "model": MODEL_REV,
            "train": TRAIN_REV,
            "code": version(),
            "parent": args.parent,
            "binding": digest(trainer.binding),
            "parent_step": trainer.step,
            "seed": args.seed,
            "steps": args.steps,
            "recipe": asdict(recipe),
            "lr": recipe.actual_lr(),
            "manifest": sha(args.public / "manifest.json"),
            "dev": digest([t.digest() for t in tasks]),
            "dev_size": len(tasks),
            "initial": initial,
            "backend": rt.versions(),
            "device": torch.cuda.get_device_name(),
        }
        trial = {"protocol": protocol, "arm": args.arm, "layout": layout}
        meta = args.out / "trial.json"
        if meta.exists() and digest(read(meta)) != digest(trial):
            raise Incompatible("resume protocol mismatch")
        write(meta, trial)
        rt.seed_everything(args.seed)
        training_start = time.monotonic()
        history = train_arm(trainer, args.out, trial, records, recipe, check)
        training_seconds = time.monotonic() - training_start
        check()
        trained = probe(trainer, tasks[0], layout)
        if trained == initial:
            raise Incompatible("probe unchanged after training")
        restored = restore_state(args.out / f"step-{args.steps:06d}", trainer, trial)
        if restored != history or probe(trainer, tasks[0], layout) != trained:
            raise Incompatible("save/reload probe mismatch")
        check()
        evaluation_start = time.monotonic()
        metrics = measure(
            tasks, args.seed, lambda t, s: generate(trainer, t, s, layout, check)
        )
        check()
        return {
            "status": "complete",
            "arm": args.arm,
            "trial": digest(trial),
            "batches": digest([r["batch"] for r in history]),
            "examples": sum(r["examples"] for r in history),
            "tokens": sum(r["tokens"] for r in history),
            "updated": sorted({name for row in history for name in row["changed"]}),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "last_attempt_train_seconds": training_seconds,
            "last_attempt_eval_seconds": time.monotonic() - evaluation_start,
            "promotion": False,
            "probe_after_reload": trained,
            "metrics": metrics,
        }


def run(args):
    if not 0 < args.gpu_seconds < math.inf or not 1 <= args.steps <= 999999:
        raise ValueError("positive GPU seconds and 1..999999 steps required")
    for path in (args.public, args.hf, args.ckpt):
        if (
            not path.is_dir()
            or args.out.is_relative_to(path)
            or path.is_relative_to(args.out)
        ):
            raise ValueError(
                "private workspace and three distinct read-only inputs required"
            )
    if (
        args.ckpt.name == "ckpt"
        and args.ckpt.parent != Path("/")
        and args.out.is_relative_to(args.ckpt.parent)
    ):
        raise ValueError("output must be outside the production tree")
    args.out.mkdir(exist_ok=True, parents=True)
    lock = args.out / ".trial"
    if not lock.exists() and any(args.out.iterdir()):
        raise ValueError("refusing to overwrite an unrelated directory")
    with lock.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report_path = args.out / "report.json"
        previous = read(report_path) if report_path.exists() else {}
        if previous.get("status") == "complete":
            raise ValueError("completed trial is immutable")
        if previous and previous["arm"] != args.arm:
            raise ValueError("use a separate workspace per arm")
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            UNSLOTH_DISABLE_STATISTICS="1",
            WANDB_MODE="disabled",
        )
        start = time.monotonic()

        def record(result):
            elapsed = time.monotonic() - start
            result.update(
                seconds=elapsed + previous.get("seconds", 0.0),
                attempts=1 + previous.get("attempts", 0),
                budget=args.gpu_seconds,
            )
            write(report_path, result)

        def check():
            if (
                time.monotonic() - start >= args.gpu_seconds
                or (args.out / "stop").exists()
            ):
                raise TimeoutError("time budget exhausted or stop requested")

        try:
            check()
            result = experiment(args, check)
        except (Incompatible, ImportError, TimeoutError, KeyboardInterrupt) as e:
            status = (
                "interrupted"
                if isinstance(e, (TimeoutError, KeyboardInterrupt))
                else "incompatible"
            )
            result = {
                "status": status,
                "arm": args.arm,
                "reason": str(e) or type(e).__name__,
            }
        except Exception as e:
            result = {"status": "error", "arm": args.arm, "reason": type(e).__name__}
            record(result)
            raise
        record(result)
        return result


def compare(paths):
    by_arm = {}
    protocols = set()
    for path in paths:
        report = read(path / "report.json")
        if report["status"] != "complete":
            raise ValueError("cannot compare an incomplete arm")
        trial = read(path / "trial.json")
        protocol = trial["protocol"]
        arm = report["arm"]
        if (
            report["trial"] != digest(trial)
            or arm != trial["arm"]
            or arm not in ARMS
            or arm in by_arm
            or report["metrics"]["n"] != protocol["dev_size"]
            or {v["group"] for v in trial["layout"].values()} != set(ARMS[arm])
            or report["updated"] != sorted({"language", *trial["layout"]})
        ):
            raise ValueError("invalid or duplicate arm")
        protocols.add(
            (digest(protocol), report["batches"], report["examples"], report["tokens"])
        )
        by_arm[arm] = report
    if len(protocols) != 1 or "V0" not in by_arm or len(by_arm) < 2:
        raise ValueError("matched V0 and at least one other arm required")
    base = by_arm["V0"]["metrics"]
    return {
        arm: {
            "credit_delta": value["metrics"]["credit"] - base["credit"],
            "exact_delta": value["metrics"]["exact"] - base["exact"],
            "metrics": value["metrics"],
            "seconds": value["seconds"],
            "peak_allocated_bytes": value["peak_allocated_bytes"],
        }
        for arm, value in sorted(by_arm.items())
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    run_parser = modes.add_parser("run")
    run_parser.add_argument("--arm", choices=ARMS, required=True)
    run_parser.add_argument("--parent", required=True)
    run_parser.add_argument(
        "--legacy",
        action="store_true",
        help="use the previous v2 policy and data partition",
    )
    for name in ("ckpt", "hf", "public", "out"):
        run_parser.add_argument(
            "--" + name, type=lambda v: Path(v).resolve(), required=True
        )
    run_parser.add_argument("--seed", type=int, default=417)
    run_parser.add_argument("--steps", type=int, required=True)
    run_parser.add_argument("--gpu-seconds", type=float, required=True)
    modes.add_parser("compare").add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "compare":
        print(dumps(compare(args.paths)))
        return 0
    result = run(args)
    print(dumps(result))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
