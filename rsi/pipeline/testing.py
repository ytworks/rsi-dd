"""Scripted stand-ins for the model server and the trainer, for tests of the real stages.

`FakeModel` answers the prompts the pipeline really sends: proposal requests, the three
kinds of AZR tasks (it knows the programs it "proposed", so it can answer them correctly
or wrongly on demand) and gate tasks. `fake_train_sft` has the signature of
`rsi.train.sft.train_sft` and writes a tiny but well-formed attention-only adapter.
"""
from __future__ import annotations

import dataclasses
import json
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rsi.curriculum import azr_tasks as az
from rsi.orchestrator.budget import Allotment, BudgetLedger, GenerationBudget
from rsi.orchestrator.stages import StageContext, State
from rsi.serve.client import Completion, attempt_id_for
from rsi.store.schemas import Attempt, Role, Track, derive_seed

# (program, calls, description): what the fake model proposes, in this order.
PROGRAMS: tuple[tuple[str, tuple[tuple, ...], str], ...] = (
    ("def f(xs, k):\n    return [x * k for x in xs if x % 2 == 0]\n",
     (([1, 2, 3, 4], 3), ([6], 2), ([], 5), ([2, 2], 0), ([10, 11, 12], 1), ([8, 3], 7)),
     "Multiplies the even elements by k."),
    ("def f(s):\n    return ''.join(sorted(set(s))), len(s)\n",
     (("banana",), ("",), ("abc",), ("zzz",), ("hello",), ("ba",)),
     "Returns the sorted distinct characters and the length."),
    ("def f(a, b):\n    total = 0\n    for i in range(a, b):\n        total += i * i\n    return total\n",
     ((0, 3), (2, 5), (5, 5), (1, 2), (3, 7), (0, 10)),
     "Sums the squares of the integers from a up to b."),
    ("def f(d):\n    return sorted((v, k) for k, v in d.items())\n",
     (({"a": 2, "b": 1},), ({},), ({"x": 0},), ({"p": 5, "q": 5},), ({"m": 3, "n": 1, "o": 2},), ({"z": -1},)),
     "Lists (value, key) pairs in sorted order."),
    # a second batch, for a later generation (the first four are in the buffer by then)
    ("def f(n):\n    out = []\n    while n:\n        n, r = divmod(n, 3)\n        out.append(r)\n    return out\n",
     ((5,), (0,), (9,), (26,), (100,), (2,)), "Ternary digits of n, least significant first."),
    ("def f(words, c):\n    return {w: w.count(c) for w in words if c in w}\n",
     ((["apple", "pear", "fig"], "p"), ([], "a"), (["aa", "b"], "a"), (["xyz"], "q"), (["noon", "on"], "o"),
      (["a"], "a")), "Counts occurrences of a character in the words that contain it."),
    ("def f(t):\n    lo, hi = min(t), max(t)\n    return hi - lo, t.index(hi) - t.index(lo)\n",
     (((3, 1, 4),), ((7,),), ((2, 9, 2, 9),), ((5, 4, 3),), ((0, 0),), ((1, 2, 3, 4),)),
     "Range of a tuple and the distance between the first maximum and first minimum."),
    ("def f(a, b, m):\n    r = 1\n    while b > 0:\n        if b & 1:\n            r = r * a % m\n"
     "        a = a * a % m\n        b >>= 1\n    return r\n",
     ((2, 10, 1000), (3, 0, 7), (5, 3, 13), (7, 2, 5), (10, 9, 6), (2, 5, 3)),
     "Modular exponentiation by repeated squaring."),
)
N_FIRST = 4  # proposals a fake model makes by default


def proposal_text(k: int) -> str:
    program, calls, description = PROGRAMS[k]
    lines = "\n".join(az.render_call(c) for c in calls)
    return f"### Program\n```python\n{program}```\n### Inputs\n{lines}\n### Description\n{description}\n"


def _fn(program: str) -> Callable:
    ns: dict[str, Any] = {}
    exec(program, ns)
    return ns["f"]


def task_kind(prompt: str) -> str:
    if prompt.startswith("You are given a Python function and a call"):
        return az.DEDUCTION
    if prompt.startswith("You are given a Python function and a value it returned"):
        return az.ABDUCTION
    if prompt.startswith("A hidden Python function"):
        return az.INDUCTION
    return "other"


def azr_answer(prompt: str, correct: bool) -> str:
    """An answer to an AZR task derived from `PROGRAMS`, right or wrong as asked."""
    kind = task_kind(prompt)
    if kind == az.INDUCTION:
        program = next(p for p, _, d in PROGRAMS if f"Description: {d}" in prompt)
        return "```python\n" + (program if correct else "def f(*args):\n    return None\n") + "```"
    program = az.code_blocks(prompt)[0][2]
    entry = next((p, c) for p, c, _ in PROGRAMS if p.strip() == program.strip())
    if kind == az.DEDUCTION:
        call = next(ln[len("Call: "):] for ln in prompt.splitlines() if ln.startswith("Call: "))
        return az.render(_fn(program)(*az.parse_call(call))) if correct else "'wrong-answer'"
    want = next(ln[len("Returned value: "):] for ln in prompt.splitlines() if ln.startswith("Returned value: "))
    args = next(c for c in entry[1] if az.render(_fn(program)(*c)) == want)
    return az.render_call(args) if correct else "f()"


class FakeModel:
    """One fake server. `answer(call) -> text | (text, tokens) | Exception` decides every reply.

    `call` holds the request (task_id, prompt, config, seed, role, level, ckpt, messages) plus
    `model` and `index` (0-based count of requests this object has seen).
    """

    def __init__(self, answer: Callable[[dict], Any], *, model: str = "", tokens: int = 40,
                 reasoning: str = "worked through it step by step"):
        self.answer, self.model, self.tokens, self.reasoning = answer, model, tokens, reasoning
        self.calls: list[dict] = []

    async def complete_full(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                            messages=None, tools=None, extra_body=None) -> Completion:
        call = dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, level=level, ckpt=ckpt,
                    messages=messages, model=self.model, index=len(self.calls))
        self.calls.append(call)
        item = self.answer(call)
        if isinstance(item, Exception):
            raise item
        text, tokens = item if isinstance(item, tuple) else (item, self.tokens)
        att = Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
            out_tokens=min(tokens, config.max_tokens), wall_s=0.5, gpu_s=0.25, seed=seed)
        return Completion(attempt=att, reasoning=self.reasoning, finish_reason="stop")

    async def complete(self, **kw) -> Attempt:
        return (await self.complete_full(**kw)).attempt

    async def aclose(self) -> None:
        pass


def scripted(proposals: list[Any] | None = None, correct: Callable[[dict], bool] = lambda call: True,
             gate: Callable[[dict], Any] | None = None) -> Callable[[dict], Any]:
    """The usual `answer` function: proposal i gets `proposals[i]` (default: `PROGRAMS` in order,
    four of them, then junk), AZR tasks are answered right or wrong per `correct(call)`, anything else by `gate`."""

    def answer(call: dict):
        tid = call["task_id"]
        if tid.startswith("propose-"):
            i = int(tid.rsplit("-", 1)[1])
            if proposals is not None:
                return proposals[i] if i < len(proposals) else "no idea"
            return proposal_text(i) if i < N_FIRST else "no idea"
        if task_kind(call["prompt"]) != "other":
            return azr_answer(call["prompt"], correct(call))
        if gate is None:
            raise AssertionError(f"unexpected request {tid}")
        return gate(call)

    return answer


class ModelPool:
    """`client_factory` for a `Runtime`: one `FakeModel` per served model name, all sharing `answer`."""

    def __init__(self, answer: Callable[[dict], Any], **kw):
        self.answer, self.kw = answer, kw
        self.models: dict[str, FakeModel] = {}

    def __call__(self, model: str) -> FakeModel:
        if model not in self.models:
            self.models[model] = FakeModel(lambda call: self.answer(call), model=model, **self.kw)
        return self.models[model]

    @property
    def calls(self) -> list[dict]:
        return [c for m in self.models.values() for c in m.calls]


def make_ctx(root: Path, state: State, *, gen: int = 0, key: str = "", parent: str, best: str | None = None,
             strategy_id: str, input_hash: str = "h0", stage: Allotment = Allotment(),
             generation: Allotment = Allotment(), replay: bool = False,
             container: str | None = None) -> StageContext:
    """A `StageContext` like the state machine builds, with a real ledger under `root`."""
    work = Path(root) / "work" / f"gen_{gen:04d}" / f"{state.value}-{input_hash}"
    work.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(Path(root) / "orchestrator" / f"gen_{gen:04d}" / "budget.jsonl")
    budget = GenerationBudget(generation, {state.value: stage}, ledger).open(state.value, input_hash)
    return StageContext(gen=gen, state=state, track=Track.a, parent_ckpt=parent, best_ancestor_ckpt=best or parent,
                        strategy_id=strategy_id, seed=derive_seed(gen, state.value, key), code_version="test",
                        input_hash=input_hash, work_dir=work, budget=budget, replay=replay, container=container)


# ----------------------------------------------------------------- fake trainer

def write_adapter(adapter_dir: Path, *, fill: int = 1, rank: int = 16, layers: int = 2,
                  module: str = "self_attn.q_proj.linear") -> None:
    """A minimal PEFT-style attention-only adapter: valid safetensors, 8 bytes per tensor."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    header, data = {}, b""
    for layer in range(layers):
        for ab in ("lora_A", "lora_B"):
            key = f"base_model.model.model.language_model.layers.{layer}.{module}.{ab}.weight"
            header[key] = {"dtype": "F32", "shape": [1, 2], "data_offsets": [len(data), len(data) + 8]}
            data += struct.pack("<2f", float(fill), float(layer))
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    (adapter_dir / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(blob)) + blob + data)
    (adapter_dir / "adapter_config.json").write_text(json.dumps(
        {"r": rank, "lora_alpha": rank, "target_modules": ["q_proj"], "peft_type": "LORA"}))


class FakeTrainer:
    """Stands in for `rsi.train.sft.train_sft`. Records its calls; `fail` is raised if set."""

    def __init__(self, fail: Exception | None = None):
        self.calls: list[dict] = []
        self.fail = fail

    def __call__(self, examples_path, out_dir, *, lr, seed, attention_only=True, init_adapter=None, rank=16,
                 **kw) -> dict:
        from rsi.train import _runtime as rt
        from rsi.train.data import load_examples

        examples = load_examples(examples_path)
        self.calls.append(dict(examples_path=str(examples_path), out_dir=str(out_dir), lr=lr, seed=seed,
                               attention_only=attention_only, init_adapter=init_adapter, rank=rank,
                               n_examples=len(examples), **kw))
        if self.fail is not None:
            raise self.fail
        adapter = Path(out_dir) / "adapter"
        # the tensors depend on the data and on the adapter continued from, like a real run
        fill = (len(examples) * 7 + seed + (int(rt.tensors_sha256(init_adapter)[:8], 16) if init_adapter else 0)) % 9973
        write_adapter(adapter, fill=fill, rank=rank)
        return {"kind": "sft", "adapter_dir": str(adapter), "adapter_sha256": rt.tensors_sha256(adapter),
                "servable": rt.is_servable(adapter), "steps": 3 * len(examples), "loss_first": 2.0,
                "loss_last": 0.5, "wall_s": 1.0, "n_examples": len(examples), "loss_curve": [{"step": 1}]}


class ExistingAdapterTrainer:
    """Stands in for `train_sft` in LIVE smoke runs of BUILD/EVAL without a GPU for training:
    "trains" by copying an adapter that already exists (PEFT format). Not a training result."""

    def __init__(self, adapter_dir: str | Path):
        self.adapter_dir = Path(adapter_dir)

    def __call__(self, examples_path, out_dir, **kw) -> dict:
        import shutil

        from rsi.train import _runtime as rt
        from rsi.train.data import load_examples

        adapter = Path(out_dir) / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            shutil.copyfile(self.adapter_dir / name, adapter / name)
        return {"kind": "copied-existing-adapter", "source": str(self.adapter_dir), "adapter_dir": str(adapter),
                "adapter_sha256": rt.tensors_sha256(adapter), "servable": rt.is_servable(adapter), "steps": 0,
                "loss_last": None, "wall_s": 0.0, "n_examples": len(load_examples(examples_path))}


# ------------------------------------------------- isolated evaluation (eval box)

class FakeReplica:
    """One fake vLLM server for `Runtime` and `rsi.eval.isolation.BoxServing`: it lists, loads and unloads."""

    def __init__(self, base_model: str):
        self.served: set[str] = {base_model}
        self.calls: list[tuple] = []

    def list_models(self, url: str) -> list[str]:
        return sorted(self.served)

    def load(self, url: str, name: str, path: str) -> None:
        self.calls.append(("load", name, path))
        self.served.add(name)

    def unload(self, url: str, name: str) -> None:
        self.calls.append(("unload", name))
        self.served.discard(name)


class BoxHarness:
    """A run's data root, an eval home and fake servers, for GPU-free tests of the isolated EVAL.

    The stages before TRAIN are `rsi.orchestrator.fakes`; TRAIN writes a small well-formed
    attention-only adapter (`spec`), BUILD is the real one, EVAL / PROMOTE are the box's.
    The fake model knows the answers of the gate items that are in the protected store (it
    is the test's oracle) and of whatever a test puts into `answers`; `wrong(call)` makes an
    answer wrong.
    """

    def __init__(self, tmp_path: Path, *, overrides: tuple[str, ...] = (), isolated: bool = True,
                 wrong: Callable[[dict], bool] = lambda call: False, max_loras: int = 2):
        from rsi.eval.adapter_check import AdapterSpec
        from rsi.eval.isolation import BoxServing, ProtectedStore
        from rsi.orchestrator.config import StrategyStore, load_config
        from rsi.orchestrator.factories import Services
        from rsi.orchestrator.fakes import FakeStages
        from rsi.orchestrator.generation import Lineage
        from rsi.orchestrator.state_machine import GenerationRunner
        from rsi.pipeline.build import Build
        from rsi.pipeline.evaluate import BoxEvaluate, BoxPromoter, Evaluate, promoter_for
        from rsi.pipeline.runconfig import derive
        from rsi.pipeline.runtime import Runtime
        from rsi.store.artifacts import ArtifactStore
        from rsi.store.registry import Registry

        self.tmp, self.root, self.home = Path(tmp_path), Path(tmp_path) / "data", Path(tmp_path) / "evalbox"
        repo = Path(__file__).resolve().parents[2]
        conf = derive(repo / "configs" / "base.yaml", self.tmp / "conf", [
            "inference.standard.max_tokens=1000", "gate.items_per_domain=4", "gate.seeds_per_item=2",
            "strategy.select.min_experiences=1", "eval.adapter.rank=2", f"eval.isolation.home={self.home}",
            f"eval.isolation.enabled={'true' if isolated else 'false'}", *overrides])
        self.config, self.strategy = load_config(conf, str(self.root))
        reg, art = Registry(self.root), ArtifactStore(self.root)
        self.sv = Services(self.config, reg, art, StrategyStore(self.root), Lineage(reg))
        self.spec = AdapterSpec(rank=2, layers=2, modules=(("wk_dv", 4, 2), ("wq_du", 4, 6)))
        self.replica = FakeReplica(self.config.base_model)
        self.wrong, self.answers = wrong, {}
        self.pool = ModelPool(self._answer)
        self.rt = Runtime.from_services(
            self.sv, urls=("http://fake/v1",), ckpt_dir=self.tmp / "ckpt", client_factory=self.pool,
            list_models=self.replica.list_models, load_adapter=self.replica.load,
            unload_adapter=self.replica.unload, max_loras=max_loras)
        self.store = ProtectedStore(self.home, create=True)
        self.serving = BoxServing(("http://fake/v1",), self.tmp / "ckpt" / "evalbox", "/ckpt/evalbox",
                                  max_loras=max_loras, list_models=self.replica.list_models,
                                  load_adapter=self.replica.load, unload_adapter=self.replica.unload)
        fake = FakeStages(art, self.sv.strategies).bundle()
        self.stages = dataclasses.replace(
            fake, train=self._train, build=Build(self.rt),
            eval=BoxEvaluate(self.rt) if isolated else Evaluate(self.rt), promote=promoter_for(self.rt))
        self.runner = GenerationRunner(config=self.config, strategy=self.strategy, stages=self.stages,
                                       registry=reg, artifacts=art, version="test")
        self.base = self.runner.bootstrap_base()

    # the fake model
    def _answer(self, call: dict):
        tid = call["task_id"]
        if tid not in self.answers:
            for p in (self.store.root / "gates").glob("*/gen_*/items.jsonl"):
                for line in p.read_text().splitlines():
                    t = json.loads(line)
                    self.answers[t["task_id"]] = t["verifier_spec"]["answer"]
        a = self.answers[tid]
        if isinstance(a, int):
            return f"work...\n{a + 1 if self.wrong(call) else a}"
        return "no idea" if self.wrong(call) else a

    # TRAIN stand-in: an adapter that is a function of the generation
    def _train(self, ctx: StageContext, inp):
        return self.install_adapter(float(ctx.gen + 1))

    def install_adapter(self, fill: float):
        """Write a PEFT-named adapter of `spec` to its content-addressed place; returns a `TrainOutput`."""
        import shutil

        from rsi.eval.adapter_check import synthesize
        from rsi.orchestrator.stages import TrainOutput
        from rsi.pipeline.runtime import adapter_rel
        from rsi.train import _runtime as trt

        tmp = self.tmp / f"train-{fill}"
        synthesize(tmp, self.spec, fill=fill, naming="peft")
        sha = trt.tensors_sha256(tmp)
        dst = self.rt.ckpt_dir / adapter_rel(sha) / "peft"
        if not dst.is_dir():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(tmp, dst)
        return TrainOutput(adapter_hash=sha, adapter_path=f"{adapter_rel(sha)}/peft", n_steps=1, final_loss=0.5)

    def served_adapter(self, fill: float) -> Path:
        """A vLLM-named adapter of `spec` somewhere a request can point to (not via the state machine)."""
        from rsi.eval.adapter_check import synthesize

        return synthesize(self.tmp / "cands" / f"fill-{fill}", self.spec, fill=fill)

    def box(self, request: dict, **kw) -> dict:
        from rsi.pipeline.evaluate import box_run

        return box_run(self.store, request, serving=self.serving, client_factory=self.pool, spec=self.spec, **kw)


# ------------------------------------------------- the owner's benchmarks (docs/BENCHMARKS.md)

BENCH_CATEGORIES = ("algebra", "geometry", "counting")


def bench_statement(name: str, i: int) -> str:
    """An invented problem statement of benchmark `name` (words that occur nowhere else)."""
    return (f"[{name}] Exercise {i}: a quarry logbook records {i + 3} slate blocks of {7 * i + 11} kilograms and "
            f"{i + 5} granite blocks of {13 * i + 2} kilograms; give the total mass once the {i % 7 + 2} lightest "
            f"slate blocks have left yard number {4000 + i}.")


def write_benchmark(directory: Path, name: str, *, n: int = 120, **spec: Any) -> tuple[Path, dict[str, str]]:
    """A small `exact`-format benchmark as a spec file plus data (`plugins.register_spec` / `benchmarks[].spec`).

    Item i has the id `<name>/q<i>`, category `BENCH_CATEGORIES[i % 3]` and answer 900000 + i.
    Returns (spec file, {item id: a correct answer text}). `spec` adds keys (use, roles, ...)."""
    import yaml

    d = Path(directory) / f"src_{name}"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"q{i}", "prompt": bench_statement(name, i), "answer": 900000 + i,
             "category": BENCH_CATEGORIES[i % 3], "difficulty": ("easy", "hard")[i % 2]} for i in range(n)]
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, "format": "exact", "data": "items.jsonl", **spec}))
    return d / f"{name}.yaml", {f"{name}/q{i}": f"Answer: {900000 + i}" for i in range(n)}


def benchmarks_override(*entries: dict) -> str:
    """`benchmarks=[...]` for `rsi.pipeline.runconfig.derive`."""
    return "benchmarks=" + json.dumps([{k: str(v) if isinstance(v, Path) else v for k, v in e.items()}
                                       for e in entries])


# ------------------------------------------- fake round trainers and gradient selection (TRAIN)

class FakeRoundTrainer:
    """Stands in for `rsi.train.opsd.train_opsd` and `rsi.train.grpo.train_grpo` (pass it to
    `rsi.pipeline.train.Train(rt, trainers={"opsd": ..., "grpo": ...})`). Reads the rollouts file
    and writes an adapter that depends on it and on the adapter it continues. `fail_at` maps
    a 1-based call number to an exception raised by that call, after the call was recorded."""

    def __init__(self, kind: str = "opsd", fail_at: dict[int, BaseException] | None = None):
        self.kind, self.fail_at = kind, dict(fail_at or {})
        self.calls: list[dict] = []

    def __call__(self, rollouts_path, out_dir, *, steps, lr, seed, init_adapter=None, rank=16, **kw) -> dict:
        from rsi.train import _runtime as rt

        lines = [json.loads(x) for x in Path(rollouts_path).read_text(encoding="utf-8").splitlines() if x.strip()]
        self.calls.append(dict(rollouts_path=str(rollouts_path), out_dir=str(out_dir), steps=steps, lr=lr, seed=seed,
                               init_adapter=init_adapter, rank=rank, rollouts=lines, **kw))
        fail = self.fail_at.get(len(self.calls))
        if fail is not None:
            raise fail
        adapter = Path(out_dir) / "adapter"
        fill = (len(lines) * 31 + seed + (int(rt.tensors_sha256(init_adapter)[:8], 16) if init_adapter else 0)) % 9973
        write_adapter(adapter, fill=fill, rank=rank)
        return {"kind": self.kind, "adapter_dir": str(adapter), "adapter_sha256": rt.tensors_sha256(adapter),
                "servable": rt.is_servable(adapter), "steps": steps, "loss_first": 1.0, "loss_last": 0.25,
                "wall_s": 1.0, "n_rollouts": len(lines), "loss_curve": [{"step": 1}]}


class FakeGradSelect:
    """Stands in for `rsi.pipeline.train.gradient_select`: `align` is 1 for the candidates whose
    id is in the reference file, else 0, and the best `top_fraction` of the candidates is selected."""

    def __init__(self):
        self.calls: list[dict] = []

    def __call__(self, candidates_path, reference_path, retain_path, *, select_params, train_gpu_s, **kw) -> dict:
        def ids(path):
            return [json.loads(x)["id"] for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]

        cands, reference = ids(candidates_path), set(ids(reference_path))
        self.calls.append(dict(candidates=cands, reference=sorted(reference), retain=ids(retain_path),
                               select_params=dict(select_params), train_gpu_s=train_gpu_s, **kw))
        align = [float(c in reference) for c in cands]
        order = sorted(range(len(cands)), key=lambda i: (-align[i], i))
        order = order[:max(1, round(select_params["top_fraction"] * len(cands)))]
        rank = [order.index(i) if i in order else None for i in range(len(cands))]
        return {"ids": cands, "scores": [{"align": a, "harm": 0.0, "select": a} for a in align],
                "selected": [r is not None for r in rank], "rank": rank, "order": order,
                "report": {"used_mode": select_params["mode"], "fallback": "none",
                           "budget_gpu_s": select_params["max_train_fraction"] * train_gpu_s}}


# ------------------------------------------------------------------- META trials

META_PROPOSAL = json.dumps({"candidates": [{"changes": {"train.learning_rate": 0.0002}},
                                           {"changes": {"teacher.l2_samples": 8, "teacher.max_level": 4}},
                                           {"changes": {"train.learning_rate": 5}}]})
"""A model's answer to the META proposal prompt: two valid candidates and one out of range."""


def synthetic_results(accuracy: float, n: int = 120) -> list:
    """Per-item results on a fixed synthetic task set: item i is solved iff its fixed
    difficulty is below `accuracy`, so a better model solves a superset (a clean paired signal)."""
    import random

    from rsi.eval.harness import ItemResult

    rng = random.Random(0)
    return [ItemResult(task_id=f"d-{dom}-{i}", domain=dom, cluster=f"{dom}.t{i % 12}", difficulty=i % 3, ckpt="t",
                       seed=1, correct=rng.random() < accuracy, out_tokens=50, wall_s=1.0)
            for dom in ("alpha", "beta") for i in range(n // 2)]


def finish_meta_trials(root: Path, gen: int, accuracy_of: Callable[[dict], float], failed: tuple = ()) -> dict:
    """Stands in for scripts/run_meta_trials.sh: writes, for every planned trial, the files
    `rsi.pipeline.meta.collect_trial` leaves, with synthetic results of accuracy
    `accuracy_of(trial)`; trials listed in `failed` are recorded as failed. Returns the plan."""
    from rsi.orchestrator.promoter import dump_results
    from rsi.pipeline.meta import load_plan, trial_dir

    plan = load_plan(root, gen)
    for t in plan["trials"]:
        d = trial_dir(root, gen, t["trial_id"])
        status = {"trial_id": t["trial_id"], "subrun": t["subrun"], "spent": {"gpu_s": 100.0, "tokens": 1000}}
        if t["trial_id"] in failed:
            status |= {"ok": False, "error": "budget_exceeded"}
        else:
            (d / "results.jsonl").write_bytes(dump_results(synthetic_results(accuracy_of(t))))
            status |= {"ok": True, "ckpt": "c"}
        (d / "status.json").write_text(json.dumps(status))
    return plan
