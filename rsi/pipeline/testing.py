"""Scripted stand-ins for the model server and the trainer, for tests of the real stages.

`FakeModel` answers the prompts the pipeline really sends: proposal requests, the three
kinds of AZR tasks (it knows the programs it "proposed", so it can answer them correctly
or wrongly on demand) and gate tasks. `fake_train_sft` has the signature of
`rsi.train.sft.train_sft` and writes a tiny but well-formed attention-only adapter.
"""
from __future__ import annotations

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
             generation: Allotment = Allotment(), replay: bool = False) -> StageContext:
    """A `StageContext` like the state machine builds, with a real ledger under `root`."""
    work = Path(root) / "work" / f"gen_{gen:04d}" / f"{state.value}-{input_hash}"
    work.mkdir(parents=True, exist_ok=True)
    ledger = BudgetLedger(Path(root) / "orchestrator" / f"gen_{gen:04d}" / "budget.jsonl")
    budget = GenerationBudget(generation, {state.value: stage}, ledger).open(state.value, input_hash)
    return StageContext(gen=gen, state=state, track=Track.a, parent_ckpt=parent, best_ancestor_ckpt=best or parent,
                        strategy_id=strategy_id, seed=derive_seed(gen, state.value, key), code_version="test",
                        input_hash=input_hash, work_dir=work, budget=budget, replay=replay)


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
