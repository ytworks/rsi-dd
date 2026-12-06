"""Fixtures for testing `rsi.edit` without the real model: a tiny CPU transformer with
Inkling's module names, a toy task whose grading is a real forward pass, and scripted
"model replies" (a known-good edit program, useless ones, a harmful one).

The tiny model
--------------
`base_model.model.model.language_model.layers.N.self_attn.{q,k,v}_proj.linear`,
`.o_proj.linear` and `.o_proj.gate_proj` exist under exactly those names once the
model is wrapped by PEFT, with different shapes per kind (q: d -> 2d... see `TinyDims`),
layer 1 is executed twice per forward pass (a "loop"), and the last layer's attention
output IS the final hidden state (no residual, and its gate path is closed: `gate_up`
is zero there).

The toy task
------------
An item is a token sequence; the answer is "yes" for every item, and the model says
"yes" iff  s = mean_t(logit_yes - logit_no) > 0. By construction s = r . y - tau with
y the mean-pooled output of the LAST layer's `o_proj.linear` and r, tau fixed, so:

- an item is correct iff r . y > tau, hence r . (mean y of correct - mean y of
  incorrect) > 0 whenever both groups exist;
- the rank-1 edit dW = eta * (ybar_c - ybar_i) xbar_i^T / |xbar_i|^2 on that module
  adds eta * r.(ybar_c - ybar_i) * (xbar_i . x_j) / |xbar_i|^2 to the score of item j,
  which is positive for every item whose pooled input x_j has a positive component
  along xbar_i (all of them here: the embeddings share a dominant offset).

So `GOOD_PROGRAM` provably raises every score and can only turn wrong answers right;
`HARMFUL_PROGRAM` (eta < 0) lowers them; `NEUTRAL_PROGRAM` edits the closed gate of
the last layer and changes no output at all (a tie); `USELESS_PROGRAM` registers
nothing.

torch / peft are imported inside the functions.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.edit.compose import INKLING_KEY_PREFIX

YES, NO = 1, 0
TARGET_MODULES = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"]


@dataclass(frozen=True)
class TinyDims:
    d: int = 16          # hidden size
    heads: int = 2       # query heads; one shared key / value head
    head_dim: int = 8
    gate_rank: int = 4
    n_layers: int = 3
    loop_layer: int = 1  # executed `n_passes` times per forward
    n_passes: int = 2
    vocab: int = 40
    seq_len: int = 6


def build_base(dims: TinyDims = TinyDims(), seed: int = 0) -> Any:
    """The tiny model without any adapter, deterministically initialised on the CPU."""
    import torch
    from torch import nn

    class Proj(nn.Module):
        def __init__(self, i: int, o: int):
            super().__init__()
            self.linear = nn.Linear(i, o, bias=False)

        def forward(self, x):
            return self.linear(x)

    class OProj(nn.Module):
        def __init__(self, i: int, o: int, g: int):
            super().__init__()
            self.linear = nn.Linear(i, o, bias=False)
            self.gate_proj = nn.Linear(i, g, bias=False)
            self.gate_up = nn.Linear(g, o, bias=False)

        def forward(self, x):
            return self.linear(x) + self.gate_up(torch.tanh(self.gate_proj(x)))

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = Proj(dims.d, dims.heads * dims.head_dim)
            self.k_proj = Proj(dims.d, dims.head_dim)
            self.v_proj = Proj(dims.d, dims.head_dim)
            self.o_proj = OProj(dims.heads * dims.head_dim, dims.d, dims.gate_rank)

        def forward(self, h):
            b, t, _ = h.shape
            q = self.q_proj(h).view(b, t, dims.heads, dims.head_dim).transpose(1, 2)
            k = self.k_proj(h).unsqueeze(1)
            v = self.v_proj(h).unsqueeze(1)
            att = (q @ k.transpose(-1, -2)) / dims.head_dim ** 0.5
            causal = torch.ones(t, t, dtype=torch.bool).tril()
            att = att.masked_fill(~causal, float("-inf")).softmax(dim=-1)
            mixed = (att @ v).transpose(1, 2).reshape(b, t, dims.heads * dims.head_dim)
            return self.o_proj(mixed)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(dims.vocab, dims.d)
            self.layers = nn.ModuleList(Layer() for _ in range(dims.n_layers))

        def forward(self, ids):
            h = self.embed(ids)
            for i, layer in enumerate(self.layers[:-1]):
                for _ in range(dims.n_passes if i == dims.loop_layer else 1):
                    h = h + layer.self_attn(h)
            return self.layers[-1].self_attn(h)  # the last attention output is the final state

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = LM()

    class Out:
        def __init__(self, logits):
            self.logits = logits

    class Root(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(dims.d, dims.vocab, bias=True)

        def forward(self, input_ids, attention_mask=None):
            return Out(self.lm_head(self.model.language_model(input_ids)))

    gen = torch.Generator().manual_seed(seed)
    root = Root()
    with torch.no_grad():
        for p in root.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) / max(p.shape[-1], 1) ** 0.5)
        lm = root.model.language_model
        # a dominant offset shared by all token embeddings: pooled activations of different
        # items then have a positive inner product
        lm.embed.weight.mul_(0.3).add_(torch.randn(dims.d, generator=gen))
        lm.layers[-1].self_attn.o_proj.gate_up.weight.zero_()  # closed gate on the last layer
        root.lm_head.bias.zero_()
    return root.eval()


def items(n: int, seed: int, dims: TinyDims = TinyDims()) -> Any:
    """`n` toy items: a LongTensor [n, seq_len] of token ids >= 2 (0 / 1 are the answers)."""
    import torch

    return torch.randint(2, dims.vocab, (n, dims.seq_len), generator=torch.Generator().manual_seed(seed))


def scores(model: Any, ids: Any) -> Any:
    """s per item: mean over positions of (logit_yes - logit_no). "yes" (correct) iff s > 0."""
    import torch

    with torch.no_grad():
        logits = model(input_ids=ids).logits
    return (logits[:, :, YES] - logits[:, :, NO]).mean(dim=1)


def calibrate(base: Any, ids: Any) -> float:
    """Set the answer bias so that the median item of `ids` sits at s = 0 (about half of
    the items are answered correctly). Returns tau, the shift that was applied."""
    import torch

    tau = float(scores(base, ids).median())
    with torch.no_grad():
        base.lm_head.bias[YES] -= tau
    return tau


def with_adapter(base: Any, adapter_dir: str | Path | None = None, rank: int = 1) -> Any:
    """A PEFT LoRA wrapper around a deep copy of `base`, with the attention-only layout of
    a trained Inkling adapter. With `adapter_dir` the saved weights are loaded through
    `rsi.train._runtime.load_adapter_weights` (the path a real parent takes); without, the
    fresh adapter has B = 0, so the model behaves like the base."""
    import copy

    from peft import LoraConfig, get_peft_model

    from rsi.train import _runtime as rt

    alpha = rank
    if adapter_dir is not None:
        cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
        rank, alpha = int(cfg["r"]), cfg["lora_alpha"]
    model = get_peft_model(copy.deepcopy(base), LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                                                           target_modules=list(TARGET_MODULES)))
    if adapter_dir is not None:
        rt.load_adapter_weights(model, adapter_dir, rt.STUDENT_ADAPTER)
    return model.eval()


def last_o_proj(dims: TinyDims = TinyDims()) -> str:
    return f"layers.{dims.n_layers - 1}.self_attn.o_proj.linear"


def review_batches(model: Any, ids: Any, batch_size: int = 8) -> list[Any]:
    """Batches for `rsi.edit.extract`: every token is pooled; the label is the model's own
    result on the item."""
    import torch

    from rsi.edit.extract import Batch

    s = scores(model, ids)
    out = []
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size]
        labels = ["correct" if float(x) > 0 else "incorrect" for x in s[start:start + batch_size]]
        meta = [{"task_id": f"toy-{start + i}", "domain": "toy", "difficulty": int(chunk[i, 0]) % 3}
                for i in range(len(chunk))]
        out.append(Batch({"input_ids": chunk}, torch.ones(chunk.shape, dtype=torch.float32), labels, meta))
    return out


def forward(model: Any, inputs: dict[str, Any]) -> Any:
    return model(input_ids=inputs["input_ids"])


def item_results(model: Any, ids: Any, ckpt: str) -> list[Any]:
    """`rsi.eval.harness.ItemResult`s of the toy task (one seed; the cluster is a function
    of the first token so the paired bootstrap has several templates to resample)."""
    from rsi.eval.harness import ItemResult

    s = scores(model, ids)
    return [ItemResult(task_id=f"toy-{i}", domain="toy", cluster=f"t{int(ids[i, 0]) % 5}", difficulty=None, ckpt=ckpt,
                       seed=0, correct=bool(float(s[i]) > 0), out_tokens=1, wall_s=0.0) for i in range(len(ids))]


def toy_review_summary(model: Any, ids: Any) -> dict[str, Any]:
    n_ok = int((scores(model, ids) > 0).sum())
    n = len(ids)
    return {"n": n, "n_correct": n_ok, "n_incorrect": n - n_ok, "accuracy": round(n_ok / n, 4),
            "by_domain": {"toy": {"n": n, "accuracy": round(n_ok / n, 4)}}, "by_difficulty": {},
            "incorrect_breakdown": {"truncated": 0, "failed": 0, "wrong_answer": n - n_ok},
            "mean_out_tokens": {"correct": 1, "incorrect": 1}, "examples": []}


# ------------------------------------------------------------------ scripted replies

def good_program(eta: float = 1.0) -> str:
    """Steer the last output projection: the mean incorrect input is mapped `eta` of the way
    to the mean correct output. See the module docstring for why this helps."""
    return f'''\
import numpy as np
import edit_api as E

target = [m for m in E.modules() if m.endswith("o_proj.linear")][-1]
x_i = E.acts(target, "in", "incorrect").mean(axis=0, dtype="float64")
d_out = E.contrast(target, "out")
E.add_rank1(target, d_out, x_i / float(x_i @ x_i), scale={eta!r})
print("registered", E.pending())
'''


GOOD_PROGRAM = good_program(1.0)
HARMFUL_PROGRAM = good_program(-1.0)
USELESS_PROGRAM = '''\
import edit_api as E

print("modules:", len(E.modules()))
'''
NEUTRAL_PROGRAM = '''\
import numpy as np
import edit_api as E

target = [m for m in E.modules() if m.endswith("o_proj.gate_proj")][-1]
info = E.info(target)
rng = np.random.default_rng(0)
E.add_update(target, 0.01 * rng.standard_normal((info["out"], 2)), rng.standard_normal((2, info["in"])))
'''


# ------------------------------------------------------------------ inputs without numpy

def write_npy(path: str | Path, rows: list[list[float]]) -> None:
    """A float32 .npy (format 1.0) file written with the standard library only."""
    import struct

    n, m = len(rows), len(rows[0])
    head = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({n}, {m}), }}"
    head += " " * (-(10 + len(head) + 1) % 64) + "\n"
    blob = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head)) + head.encode("latin1")
    Path(path).write_bytes(blob + b"".join(struct.pack(f"<{m}f", *r) for r in rows))


def minimal_inputs(inputs_dir: str | Path, modules: tuple[tuple[str, int, int], ...] = (
        ("layers.0.self_attn.q_proj.linear", 4, 6), ("layers.0.self_attn.o_proj.linear", 6, 4)),
        caps: dict[str, Any] | None = None) -> Path:
    """An extraction directory with weights but no activations, written without numpy or
    torch (weights are 1 on the diagonal, 0.5 elsewhere). For tests in the dev image."""
    from rsi.edit import api

    inputs_dir = Path(inputs_dir)
    inputs_dir.mkdir(parents=True)
    entries = []
    for i, (mid, out, inn) in enumerate(modules):
        rows = [[1.0 if r == c else 0.5 for c in range(inn)] for r in range(out)]
        write_npy(inputs_dir / api.weight_file(i), rows)
        fro = sum(x * x for row in rows for x in row) ** 0.5
        entries.append({"id": mid, "index": i, "out": out, "in": inn, "fro_norm": fro,
                        "weight": api.weight_file(i), "calls_per_forward": None, "acts": None, "stats": None})
    manifest = {"format": api.FORMAT_VERSION, "caps": caps or api.Caps().to_dict(), "key_prefix": INKLING_KEY_PREFIX,
                "layout": [{"id": mid, "out": out, "in": inn} for mid, out, inn in modules], "modules": entries,
                "review": {"n_correct": 0, "n_incorrect": 0, "pool": "mean", "items": {"correct": [], "incorrect": []}},
                "source": {"parent_adapter_sha256": None}}
    (inputs_dir / api.MANIFEST_NAME).write_text(json.dumps(manifest, sort_keys=True))
    return inputs_dir


def raw_container(header: Any, data: bytes = b"", header_bytes: bytes | None = None) -> bytes:
    """An output container with an arbitrary header (for forged-output tests)."""
    head = header_bytes if header_bytes is not None else json.dumps(header).encode()
    return len(head).to_bytes(8, "little") + head + data


def make_container(tensors: dict[str, Any]) -> bytes:
    """A well-formed output container from {tensor name: 2-D torch tensor}."""
    import torch

    header, data = {}, b""
    for name, t in tensors.items():
        blob = t.detach().to(torch.float32).contiguous().numpy().tobytes()
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    return raw_container(header, data)


def edit_container(factors: dict[str, tuple[Any, Any]]) -> bytes:
    """`make_container` for {module id: (B, A)}."""
    from rsi.edit.api import A_SUFFIX, B_SUFFIX

    return make_container({f"{m}{suffix}": t for m, (B, A) in factors.items() for suffix, t in ((B_SUFFIX, B), (A_SUFFIX, A))})


def reply(program: str, chatter: bool = True) -> str:
    """A model reply that carries `program` the way the prompt asks for it."""
    lead = "I will steer one projection using the recorded contrasts.\n\n" if chatter else ""
    return f"{lead}```python\n{program}```\n"


def key_prefix() -> str:
    return INKLING_KEY_PREFIX
