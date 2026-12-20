"""One resumable lineage. The protected evaluator never returns answers or individual scores."""

from __future__ import annotations

import contextlib
import fcntl
import time
from dataclasses import asdict
from pathlib import Path
from statistics import median

import httpx

from rsi.serve.client import ServerUnavailable
from rsi.store.schemas import derive_seed

from .common import SKILLS, VERSION, config, digest, read, version, write
from .curriculum import MedChemCurriculum, Strategy, generation_tokens
from .data import load
from .evaluation import RemoteEvaluation, measure, paired, summary, task_set
from .inference import Fleet, wait_for_servers
from .syllabus import ancestry
from .train import Trainer


class Exhausted(RuntimeError):
    pass


class Budget:
    """Count occupied cards conservatively, including retries and aborted work.

    The global deadline also bounds the whole eight-card reservation. Persist the
    start of every span before dispatch, so crashes cannot buy additional time.
    """

    def __init__(self, path, cfg):
        self.cfg, self.path = cfg, path
        self.book = (
            read(path)
            if path.exists()
            else {"start": time.time(), "spent": {}, "meta": {}, "active": None}
        )
        self.deadline = self.book["start"] + 3600 * min(
            cfg["hours"], cfg["gpu_hours"] / 8
        )
        self.close()
        self.cutoff = self.deadline

    def close(self):
        span = self.book["active"]
        if span:
            n = max(0, min(time.time(), self.deadline) - span["start"]) * span["cards"]
            for table, k in [("spent", span["stage"]), ("meta", str(span["gen"]))]:
                if table == "meta" and span["stage"] != "meta":
                    continue
                self.book[table][k] = self.book[table].get(k, 0) + n
            self.book["active"] = None
        write(self.path, self.book)

    def remaining(self, stage):
        return self.cfg["allocation"][stage] * 3600 - self.book["spent"].get(stage, 0)

    def note(self, operation):
        """Expose the current operation without starting a new billable interval."""
        span = self.book["active"]
        if span is not None:
            if span["stage"] == "meta" and not operation.startswith("META"):
                operation = "META 試行 " + operation
            span["operation"] = operation
            span["operation_start"] = time.time()
            write(self.path, self.book)
            print(f"G{span['gen']}  {operation}", flush=True)

    def check(self):
        if time.time() >= self.cutoff:
            raise Exhausted("run or stage budget exhausted")
        return self.cutoff

    def meta_left(self, gen):
        regular = sum(
            self.cfg["allocation"][k] for k in ("generation", "train", "gate")
        )
        f = self.cfg["meta_fraction"]
        cap = (
            min(self.cfg["allocation"]["meta"], regular * f / (1 - f))
            * 3600
            / self.cfg["generations"]
        )
        return min(self.remaining("meta"), cap - self.book["meta"].get(str(gen), 0))

    @contextlib.contextmanager
    def charge(self, stage, cards, gen=0, *, limit=None, final_start=False):
        if self.book["active"]:
            raise RuntimeError("nested budgets")
        now = time.time()
        allowed = self.remaining(stage)
        if stage == "meta":
            # At most 10% of a pre-allocated generation, including the trials' evaluation.
            allowed = self.meta_left(gen)
        if limit is not None:
            allowed = min(allowed, limit)
        total = sum(self.book["spent"].values())
        end = (
            self.deadline
            if stage == "final" or (stage == "setup" and final_start)
            else self.deadline
            - getattr(self, "final_reserve", self.cfg["allocation"]["final"] * 3600 / 8)
        )
        self.cutoff = min(
            end, now + min(allowed, self.cfg["gpu_hours"] * 3600 - total) / cards
        )
        if now >= self.cutoff:
            self.cutoff = self.deadline
            raise Exhausted("run or stage budget exhausted")
        self.book["active"] = {"stage": stage, "cards": cards, "start": now, "gen": gen}
        write(self.path, self.book)
        try:
            yield
            self.check()
        finally:
            self.close()
            self.cutoff = self.deadline


class Lineage:
    def __init__(
        self, cfg, root, records, dev, meta_dev, trainer, fleet, evaluator, run, data
    ):
        self.cfg, self.root, self.run = cfg, Path(root), run
        self.root.mkdir(parents=True, exist_ok=True)
        self.trainer, self.fleet, self.evaluate = trainer, fleet, evaluator
        self.curr = MedChemCurriculum(cfg, records, fleet)
        self.probe = task_set(dev, "train_dev", cfg["seed"])
        self.meta = task_set(meta_dev, "meta_dev", cfg["seed"])
        self.file = self.root / "state.json"
        self.identity = digest([version(), cfg, data, run])
        self.state = (
            read(self.file)
            if self.file.exists()
            else {
                "identity": self.identity,
                "data": data,
                "benchmark": VERSION,
                "current": "M0",
                "best": "M0",
                "strategy": asdict(Strategy(lr=cfg["lr"])),
                "generations": [],
            }
        )
        if self.identity != self.state["identity"]:
            raise ValueError("input, code, dataset or configuration drift")
        self.budget = Budget(self.root / "cost.json", cfg)
        self.curr.on_sample = self.budget.note
        self.save()

    def save(self):
        write(self.file, self.state)

    def fit(
        self, gen, start, examples, strategy, seed, *, meta_end=None, collection=None
    ):
        def charge(stage, cards):
            if gen == 0:
                return contextlib.nullcontext()
            if meta_end is not None:
                return self.budget.charge(
                    "meta",
                    cards,
                    gen,
                    limit=meta_end - self.budget.book["meta"].get(str(gen), 0),
                )
            return self.budget.charge(stage, cards, gen)

        check = self.budget.check
        with charge("train", 1):
            self.budget.note(f"SFT 学習 {len(examples)} 件")
            sft = self.trainer.train(examples, start, strategy.lr, seed, check)
            self.trainer.adapter(sft)
            if sft == start:
                raise ValueError("invalid no-op BUILD")
            if collection is not None:
                collection["selection"] = self.curr.selection
                applied = self.curr.selection["selected_topics"]
                if hasattr(self.trainer, "root"):
                    applied = read(self.trainer.root / sft / "binding.json")[
                        "trained_topics"
                    ]
                collection["trained_topics"] = applied
        if not strategy.opsd:
            return sft
        with charge("generation", 5):
            self.budget.note("OPSD 用の解答生成")
            rollouts = self.curr.rollouts(
                sft, examples, check, revision=strategy.revision
            )
            if collection is not None:
                collection["distillation"] = self.curr.rollout_usage
            if not rollouts:
                raise ValueError("no complete on-policy student tokens")
        with charge("train", 1):
            self.budget.note(f"OPSD 学習 {len(rollouts)} 件")
            key = self.trainer.train(rollouts, sft, strategy.lr * 0.5, seed, check)
            self.trainer.adapter(key)
            if key in (sft, start):
                raise ValueError("invalid no-op distillation")
            return key

    def calibrate(self):
        if "calibration" in self.state:
            return
        with self.budget.charge("setup", 8):
            check = self.budget.check
            st = Strategy()
            self.budget.note("校正用の出題")
            t = time.time()
            tasks = self.curr.propose("M0", 0, st, {s: 0.5 for s in SKILLS}, 8, check)
            examples, metrics = self.curr.collect("M0", tasks, st, check)
            # A retry after training or evaluation can read all the answers
            # from cache. Never size G1 using just the time to read them.
            generate_s = max(
                self.state.get("calibration_generate_s", 0.0),
                (time.time() - t) / len(tasks),
            )
            self.state["calibration_generate_s"] = generate_s
            self.save()
            t = time.time()
            samples = self.curr.select(examples, st, 8)
            candidate = self.fit(0, "M0", samples, st, 12345, collection=metrics)
            wall_fit = time.time() - t
            # Reuse optimizer timing if calibration was interrupted after BUILD.
            # The one-time cold model load must not be multiplied by the training set.
            if hasattr(self.trainer, "root"):
                record = read(self.trainer.root / candidate / "binding.json")
                wall_fit = max(
                    record["metrics"]["train_s"]
                    + record["metrics"].get("train_s_reused", 0),
                    wall_fit - record["runtime"].get("load_s", 0),
                )
            fit_s = max(0.01, wall_fit / len(samples))

            # Force a real unload and reload. An unchanged response cache cannot pass this check.
            # A single long answer can dominate latency regardless of GPU count.
            # Measure both public probes at the protected fleet's actual concurrency.
            def probe(operation):
                self.budget.note(operation)
                self.fleet.activate(candidate, reload=True)
                started = time.time()
                with self.fleet.calibration_load():
                    rows = measure(
                        self.fleet, candidate, self.probe, [11], check, fresh=True
                    )
                return rows, time.time() - started

            before, first_s = probe("校正用 LoRA の初回評価")
            after, reload_s = probe("校正用 LoRA の再読み込み・再評価")
            eval_s = (first_s + reload_s) / (len(before) + len(after))
            reproducibility = paired(after, before)
            if (
                reproducibility["lower"] <= -0.1
                or summary(before)["clusters"] < self.cfg["min_clusters"]
            ):
                raise ValueError("reload non-inferiority not established")
            if summary(before)["invalid"] == 1:
                raise ValueError("no valid structured response in calibration")
            self.budget.note("蒸留用の生成トークン検査")
            if not self.curr.rollouts(candidate, samples, check):
                raise ValueError(
                    "calibration needs completed student responses with token IDs"
                )
            self.budget.note("ベースモデルの開発用評価")
            self.state["calibration"] = {
                "candidate": candidate,
                "generate_s": generate_s,
                "fit_s": fit_s,
                "eval_s": eval_s,
                "smoke": metrics,
                "reload": reproducibility,
                "before_reload": summary(before),
                "after_reload": summary(after),
                "M0": summary(measure(self.fleet, "M0", self.probe, [11], check)),
            }
            self.state.pop("calibration_generate_s", None)
        self.save()

    def verify_hardware(self):
        """Exercise both fleets without starting a generation or promoting a model."""
        if self.run != "verify" or self.state.get("calibration"):
            raise ValueError("hardware verification requires a fresh verification run")
        print("G0: calibrating training and reload", flush=True)
        self.calibrate()
        cal = self.state["calibration"]
        result = {
            "identity": self.identity,
            "candidate": cal["candidate"],
            "reload": cal["reload"],
            "steer": {},
        }
        for label, key in (("M0", "M0"), ("adapter", cal["candidate"])):
            print(f"G0: checking {label} on evaluation replicas", flush=True)
            with self.budget.charge("setup", 8):
                start = time.monotonic()
                stats = self.evaluate("steer", {"current": key}, 0, self.budget.check)[
                    "stats"
                ]["current"]
                if (
                    stats["responses"] != self.cfg["sizes"]["steer"]
                    or stats["clusters"] != stats["responses"]
                    or stats["invalid"] == 1
                ):
                    raise ValueError(f"incomplete or invalid evaluation for {label}")
                result["steer"][label] = {
                    "wall_s": time.monotonic() - start,
                    **{
                        k: stats[k]
                        for k in (
                            "responses",
                            "credit",
                            "exact",
                            "invalid",
                            "truncated",
                            "tokens",
                        )
                    },
                }
        result["elapsed_s"] = time.time() - self.budget.book["start"]
        write(self.root / "verified.json", result)

    def scale(self, gen):
        cfg, cal = self.cfg, self.state["calibration"]
        left = cfg["generations"] - gen + 1
        # Include both stages in wall-time accounting. Never trade away report-only evaluation.
        gate_s = cal["eval_s"] * (
            cfg["sizes"]["steer"] + 3 * cfg["sizes"]["gate"] * cfg["gate_seeds"]
        )
        available = (
            self.budget.deadline - time.time() - self.budget.final_reserve
        ) / left - 1.25 * gate_s
        mult = 2 if self.state["strategy"]["opsd"] else 1
        # G0 is a small, latency-dominated probe. Learn throughput from complete
        # generations, including retries; limit growth to 2x per generation.
        history = self.state["generations"][-3:]
        generate_s = cal["generate_s"]
        fit_s = cal["fit_s"]
        limit = cfg["train_limit"]
        if history:
            generate_s = median(
                row["stage_gpu_s"]["generation"] / 5 / row["n"] for row in history
            )
            fit_s = median(
                row["stage_gpu_s"]["train"]
                / row["n"]
                / (2 if row["strategy"]["opsd"] else 1)
                for row in history
            )
            limit = min(limit, 2 * history[-1]["n"])
        size = min(
            limit,
            len(self.curr.records),
            int(self.budget.remaining("generation") / left / 5 / max(0.01, generate_s)),
            int(self.budget.remaining("train") / left / max(0.01, fit_s * mult)),
            int(available * 0.65 / max(0.01, generate_s + fit_s * mult)),
        )
        if size < 16:
            raise Exhausted("cannot fit even one batch per remaining generation")
        return size

    def steering(self, key, gen):
        cached = self.state.get("steering")
        if cached and cached["key"] == key:
            return cached["weak"]
        with self.budget.charge("gate", 2, gen):
            self.budget.note("出題配分の評価（steer）")
            stats = self.evaluate("steer", {"current": key}, gen, self.budget.check)[
                "stats"
            ]["current"]
        # Only the four primary scores and eight format aggregates leave this path.
        weak = {s: stats["components"][s] for s in SKILLS}
        weak["families"] = {
            k: v["primary_credit"] for k, v in stats["families"].items()
        }
        weak["support"] = {k: v["sources"] for k, v in stats["families"].items()}
        self.state["steering"] = {"key": key, "weak": weak}
        self.save()
        return weak

    def improve(self, g, key, incumbent, weak, n):
        if self.run == "control" or g == self.cfg["generations"]:
            return incumbent, {
                "status": "fixed" if self.run == "control" else "terminal"
            }
        check = self.budget.check
        info = {"status": "incomplete", "trials": {}}
        try:
            pending = self.state.get("pending")
            history = ancestry(
                self.state["generations"] + ([pending] if pending else []), key
            )
            with self.budget.charge("meta", 5, g):
                self.budget.note("META 学習戦略の提案")
                prev = history[-2]["meta"] if len(history) > 1 else None
                plans = self.curr.strategies(
                    key, g, incumbent, weak, check, previous=prev
                )
            results = {}
            cap = self.budget.meta_left(g) / len(plans)

            def spent():
                return self.budget.book["meta"].get(str(g), 0)

            k = min(n, self.cfg["meta_tasks"])
            if k < 8:
                raise ValueError("insufficient tasks for skill-allocation comparison")
            for label, st in plans.items():
                start = spent()
                with self.budget.charge("meta", 5, g, limit=cap):
                    self.budget.note(f"META 比較用の出題（{label}）")
                    tasks = self.curr.propose(
                        key, g + 1, st, weak, k, check, trial=True, history=history
                    )
                    pool, collection = self.curr.collect(key, tasks, st, check)
                    examples = self.curr.select(pool, st, max(4, int(k * 0.8)))
                trial = self.fit(
                    g,
                    key,
                    examples,
                    st,
                    derive_seed(g, "trial"),
                    meta_end=start + cap,
                    collection=collection,
                )
                with self.budget.charge("meta", 5, g, limit=cap + start - spent()):
                    self.budget.note(f"META 戦略の評価（{label}）")
                    results[label] = measure(
                        self.fleet, trial, self.meta, [derive_seed(g, "dev")], check
                    )
                info["trials"][label] = {
                    "strategy": asdict(st),
                    "checkpoint": trial,
                    "score": summary(results[label]),
                    "collection": collection,
                    "gpu_seconds": spent() - start,
                }
            # Screen *all* arms for evidence before ranking them. A noisy trial
            # with a high point estimate must not hide a reliable improvement.
            alpha = 0.05 / ((len(plans) - 1) * (self.cfg["generations"] - 1))
            eligible = ["incumbent"]
            for label, rows in results.items():
                if label == "incumbent":
                    continue
                trial = info["trials"][label]
                bound = paired(rows, results["incumbent"], alpha=alpha)
                trial["vs_incumbent"] = bound
                if (
                    bound["lower"] > 0
                    and trial["score"]["clusters"] >= self.cfg["min_clusters"]
                ):
                    eligible.append(label)

            def quality(label):
                trial = info["trials"][label]
                # Compare logical cost, not wall time saved by a previous arm's cache.
                tokens = generation_tokens(trial["collection"])
                return (trial["score"]["credit"], -trial["score"]["tokens"], -tokens)

            winner = max(eligible, key=quality)
            info.update(
                status="adopted" if winner != "incumbent" else "unchanged",
                winner=winner,
                difference=info["trials"][winner].get("vs_incumbent"),
            )
            return plans[winner], info
        except (
            Exhausted,
            FloatingPointError,
            ValueError,
            TimeoutError,
            httpx.TimeoutException,
            ServerUnavailable,
        ) as exc:
            info["reason"] = str(exc)
            return incumbent, info

    def run_all(self, *, evolved=None, after_build=None, control_sizes=None):
        if self.state.get("final"):
            return self.state
        self.calibrate()
        b = self.budget
        final_items = self.cfg["sizes"][
            "sealed" if self.run == "main" else "l2_holdout"
        ]
        final_s = (
            1.25
            * self.state["calibration"]["eval_s"]
            * 3
            * final_items
            * self.cfg["final_seeds"]
        )
        b.final_reserve = max(b.cfg["allocation"]["final"] * 3600 / 8, final_s)
        if (
            final_s > b.remaining("final") / 2
            and len(self.state["generations"]) < self.cfg["generations"]
        ):
            raise Exhausted("projected final evaluation exceeds its allocation")
        for g in range(len(self.state["generations"]) + 1, self.cfg["generations"] + 1):
            job = self.state.get("pending")
            if not job:
                n = self.scale(g)
                if control_sizes is not None:
                    n = control_sizes[g - 1]
                    if (
                        not 16
                        <= n
                        <= min(self.cfg["train_limit"], len(self.curr.records))
                    ):
                        raise ValueError("invalid matched control size")
                job = {
                    "gen": g,
                    "offset": sum(row["n"] for row in self.state["generations"]),
                    "prior_cost": sum(b.book["spent"].values()),
                    "prior_spent": dict(b.book["spent"]),
                    "parent": self.state["current"],
                    "strategy": self.state["strategy"],
                    "n": n,
                }
                self.state["pending"] = job
                self.save()
            print(
                f"{self.run} G{g}   {job['n']} tasks   parent={job['parent']}",
                flush=True,
            )
            start = job["parent"]
            st = Strategy(**job["strategy"])
            seed = derive_seed(self.cfg["seed"], g)
            if "weak" not in job:
                job["weak"] = self.steering(start, g)
                self.save()
            if "built" not in job:
                with b.charge("generation", 5, g):
                    b.note(f"カリキュラムの作成・出題 {job['n']} 問")
                    tasks = self.curr.propose(
                        start,
                        g,
                        st,
                        job["weak"],
                        job["n"],
                        b.check,
                        offset=job["offset"],
                        history=ancestry(self.state["generations"], start),
                    )
                    job["curriculum_signals"] = self.curr.estimates
                    pool, job["collection"] = self.curr.collect(
                        start, tasks, st, b.check
                    )
                    b.note("検証済み学習例の選別")
                    examples = self.curr.select(
                        pool, st, max(16, int(0.8 * len(tasks)))
                    )
                new = self.fit(
                    g, start, examples, st, seed, collection=job["collection"]
                )
                with b.charge("generation", 5, g):
                    b.note("候補 LoRA の読み込み")
                    self.fleet.activate(new, reload=True)
                job["built"] = new
                self.state["current"] = new
                self.save()
                if after_build:
                    after_build(g)
            key = job["built"]
            self.trainer.adapter(key)
            if "gate" not in job:
                with b.charge("gate", 2, g):
                    b.note("昇格評価（gate）")
                    gate = self.evaluate(
                        "gate",
                        {"M0": "M0", "candidate": key, "best": self.state["best"]},
                        g,
                        b.check,
                    )
                job["gate"] = gate
                if gate["decision"] == "promote":
                    self.state["best"] = key
                elif gate.get("regression") and g < self.cfg["generations"]:
                    self.state["current"] = self.state["best"]
                    job["reverted_to"] = self.state["best"]
                self.save()
            if "reverted_to" in job:
                # Reuse the recipe that produced the accepted checkpoint, not
                # the one that just failed or an untested successor from META.
                restore = job["reverted_to"]
                if restore == "M0":
                    next_st = Strategy(lr=self.cfg["lr"])
                else:
                    source = next(
                        row
                        for row in self.state["generations"]
                        if row["built"] == restore
                    )
                    next_st = Strategy(**source["strategy"])
                job["meta"] = {"status": "regression", "restored_from": restore}
            else:
                # Move next generation's steering measurement before the trials.
                # The same checkpoint reuses it at the start of the next generation.
                weak = (
                    self.steering(key, g + 1)
                    if g < self.cfg["generations"]
                    else job["weak"]
                )
                next_st, job["meta"] = self.improve(g, key, st, weak, job["n"])
            job["gpu_seconds"] = sum(b.book["spent"].values()) - job["prior_cost"]
            job["stage_gpu_s"] = {
                k: v - job["prior_spent"].get(k, 0) for k, v in b.book["spent"].items()
            }
            self.state["strategy"] = asdict(next_st)
            self.state["generations"].append(self.state.pop("pending"))
            print(
                "completed",
                g,
                key,
                "credit",
                job["gate"]["stats"]["candidate"]["credit"],
                "gate",
                job["gate"]["decision"],
                "META",
                job["meta"]["status"],
                flush=True,
            )
            self.save()
        cohort = {"M0": "M0", "G6": self.state["current"], "best": self.state["best"]}
        role = "sealed"
        if self.run == "control":
            role = "l2_holdout"
            cohort = {"M0": "M0", "evolved": evolved, "fixed": self.state["current"]}
        with b.charge("final", 2, self.cfg["generations"]):
            b.note("独立最終評価")
            result = self.evaluate(role, cohort, 6, b.check)
        self.state["finished_at"] = time.time()
        self.state["final"] = result
        self.save()
        return self.state


def run(run_name):
    cfg = config()
    root = Path("/runs") / run_name
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    public = Path("/public")
    identity = digest(read(public / "manifest.json"))
    evolved = control_sizes = None
    if run_name == "control":
        main = read(Path("/runs/main/state.json"))
        if not main.get("final") or main["identity"] != digest(
            [version(), cfg, identity, "main"]
        ):
            raise ValueError("control requires a complete and matching evolving run")
        evolved = main["current"]
        control_sizes = [entry["n"] for entry in main["generations"]]
    fleet = Fleet(cfg, "/ckpt", root / "cache")
    box = RemoteEvaluation(run_name, identity, Path("/requests"), Path("/reports"))
    runner = Lineage(
        cfg,
        root,
        *(load(public, k, cfg) for k in ("train", "train_dev", "meta_dev")),
        Trainer(Path("/ckpt"), cfg, Path("/hf"), lineage=run_name),
        fleet,
        box,
        run_name,
        identity,
    )
    if runner.state.get("final"):
        return
    try:
        runner.state.pop("failure", None)
        runner.save()
        with runner.budget.charge(
            "setup",
            8,
            final_start=len(runner.state["generations"]) == cfg["generations"],
        ):
            runner.budget.note("推論サーバーの起動待ち")
            wait_for_servers(fleet)
        if run_name == "verify":
            runner.verify_hardware()
        else:
            runner.run_all(evolved=evolved, control_sizes=control_sizes)
    except Exception as exc:
        runner.state["failure"] = {
            "error": type(exc).__name__,
            "message": str(exc)[:400],
        }
        runner.save()
        raise
