"""In-process generation for looped checkpoints with Transformers (Track B; runs in the
training image). Two decoding modes over one loaded copy of the weights:

    "passes"   plain decoding at `passes` passes: a "more passes" teacher without a server
    "loopcd"   LoopCD (docs/PLAN.md §2, 2610.02185): every step combines the logits of the
               first and of the last loop,

                   z' = z_R + ω (z_R - z_1)                     (`loop_utils.loopcd_logits`)

               with a fixed ω, or the adaptive ω of the paper computed per step and per row
               from the LAST-pass distribution p_R = softmax(z_R) (no temperature):

                   ω = ω_max [1 - (p_top1 - p_top2)]

               so a confident last pass is left almost alone and an undecided one gets the
               full contrast. `plausibility` (0 = off, not part of the formula above) masks
               tokens whose last-pass probability is below `plausibility * max p_R`, the
               usual guard of contrastive decoding against promoting implausible tokens.

"Pass-r logits" are the output of the same model run with `loop_num_passes = r`
(`rsi.train.loop_utils`, module docstring): pass r restarts from the prelude state, so
there is no cheaper read-out. The pass count is model state (it is read from the config on
every forward), so a runner generates one batch at a time (`LoopRunner.generate` holds a
lock) and always restores the count.

KV cache. A cache is tied to the pass count it was created with: every pass has its own
cache layers for the core, and the coda layers' entries are computed from the last pass's
state. A cache is therefore NEVER shared between pass counts here. Two settings:

    cache="none"      (default) no cache at all: every step is a full forward over the whole
                      sequence, once per pass count. Correct by construction, quadratic in
                      the length.
    cache="per_pass"  one independent cache per pass count, each used only with forwards at
                      the pass count that created it: for the model this is ordinary
                      incremental decoding of a forced token sequence, run once per pass
                      count. At the steps in `cache_check_steps` (counted in generated
                      tokens, 1 = the first) the cached logits are compared with a no-cache
                      forward of the same sequence; a difference above `cache_check_tol`
                      raises `CacheMismatch`. The check costs one full forward per pass
                      count and step listed.

Batches hold prompts of ONE token length (no padding: untested with this model's sliding
windows and convolution states, as in `rsi.train.loop_sd.generate_rollouts`). A row that has
finished is fed `pad_token_id` until the batch ends; rows never see each other.

Sampling is per row from its own seeded CPU generator, so a row's tokens depend on its seed
and its logits only, not on the rows it shares a batch with (up to the floating-point noise
batching adds to the logits on a GPU).

NOT EXECUTED ON THE REAL MODEL: everything here was only run on a tiny CPU module with the
call signature of `Inkling2LoopForConditionalGeneration.forward` (transformers 5.25.1:
`input_ids, attention_mask, cache, use_cache, logits_to_keep` -> `.logits`, `.cache`).
`cache_check_tol` in particular is a guess for bf16 logits.

torch is imported inside functions: this module imports in the GPU-free dev image.
"""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rsi.train import loop_utils as lu
from rsi.train.data import EOS_TOKEN_ID, PAD_TOKEN_ID, make_encoder, render_prompt

MODES = ("passes", "loopcd")
CACHE_MODES = ("none", "per_pass")
# generated-token counts at which a cached decode is compared with a no-cache forward; 1100 lies
# past the 1,024-token sliding window whatever the prompt length
DEFAULT_CACHE_CHECK_STEPS = (1, 16, 256, 1100)


class CacheMismatch(RuntimeError):
    """Cached and uncached logits of the same sequence differ by more than the tolerance."""


@dataclass(frozen=True)
class DecodeConfig:
    mode: str = "passes"
    passes: int = 3                 # the pass count decoded ("passes"), or the last loop R of LoopCD
    first_passes: int = 1           # LoopCD: the loop contrasted against
    omega: float = 1.0              # LoopCD: ω, or ω_max with `adaptive`
    adaptive: bool = False
    plausibility: float = 0.0       # LoopCD: 0 = off
    temperature: float = 1.0        # 0 = greedy
    top_k: int = 0                  # 0 = off
    top_p: float = 1.0              # 1 = off
    max_new_tokens: int = 512
    stop_token_ids: tuple[int, ...] = (EOS_TOKEN_ID,)
    pad_token_id: int = PAD_TOKEN_ID
    cache: str = "none"
    cache_check_steps: tuple[int, ...] = DEFAULT_CACHE_CHECK_STEPS
    cache_check_tol: float = 0.25   # max |logit difference|; the model's logits lie in (-30, 30)
    use_adapter: bool = False       # False: base weights (an attached adapter is disabled)
    max_passes: int | None = lu.MAX_PASSES

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.cache not in CACHE_MODES:
            raise ValueError(f"cache must be one of {CACHE_MODES}, got {self.cache!r}")
        lu.check_passes(self.passes, self.max_passes)
        if self.mode == "loopcd":
            lu.check_passes(self.first_passes, self.max_passes)
            if self.first_passes >= self.passes:
                raise ValueError(f"LoopCD contrasts an earlier loop with a later one; got first_passes="
                                 f"{self.first_passes}, passes={self.passes}")
            if not (math.isfinite(self.omega) and self.omega >= 0):
                raise ValueError("omega must be a finite number >= 0")
            if not 0 <= self.plausibility < 1:
                raise ValueError("plausibility must be in [0, 1)")
        if not (math.isfinite(self.temperature) and self.temperature >= 0):
            raise ValueError("temperature must be a finite number >= 0")
        if self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("need top_k >= 0 and 0 < top_p <= 1")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.cache_check_tol < 0 or any(s < 1 for s in self.cache_check_steps):
            raise ValueError("cache_check_tol must be >= 0 and cache_check_steps >= 1")

    @property
    def pass_counts(self) -> tuple[int, ...]:
        """The pass counts a step runs, first loop first."""
        return (self.first_passes, self.passes) if self.mode == "loopcd" else (self.passes,)


@dataclass(frozen=True)
class GenRequest:
    prompt_ids: tuple[int, ...]
    seed: int
    max_new_tokens: int | None = None  # None: the config's

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_ids", tuple(int(t) for t in self.prompt_ids))
        if not self.prompt_ids:
            raise ValueError("empty prompt")
        if self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")


@dataclass(frozen=True)
class Generation:
    token_ids: tuple[int, ...]      # generated tokens, the stop token included
    finish_reason: str              # "stop" | "length"
    n_prompt_tokens: int
    wall_s: float                   # of the batch the request was decoded in
    batch_rows: int
    omega_mean: float | None = None  # LoopCD: mean ω over the generated tokens
    cache_check_max_diff: float | None = None  # cache="per_pass": largest difference a check saw


# ---------------------------------------------------------------- step math (tensors)

def adaptive_omega(z_last: Any, omega_max: float) -> Any:
    """ω = ω_max [1 - (p_top1 - p_top2)] per row, from p = softmax(z_last)."""
    import torch

    top2 = torch.softmax(z_last.float(), dim=-1).topk(2, dim=-1).values
    return omega_max * (1.0 - (top2[..., 0] - top2[..., 1]))


def loopcd_step(z_last: Any, z_first: Any, omega: float, *, adaptive: bool = False,
                plausibility: float = 0.0) -> tuple[Any, Any]:
    """LoopCD logits of one step for a batch: (z', ω used per row).

    `omega` is ω, or ω_max with `adaptive`. With `plausibility` > 0 tokens whose last-pass
    probability is below `plausibility * max p_R` get -inf (the top token always survives).
    """
    import torch

    z_last, z_first = z_last.float(), z_first.float()
    if adaptive:
        w = adaptive_omega(z_last, omega)
    else:
        w = torch.full(z_last.shape[:-1], float(omega), dtype=z_last.dtype, device=z_last.device)
    z = lu.loopcd_logits(z_last, z_first, w.unsqueeze(-1))
    if plausibility > 0:
        logp = torch.log_softmax(z_last, dim=-1)
        keep = logp >= logp.max(dim=-1, keepdim=True).values + math.log(plausibility)
        z = z.masked_fill(~keep, float("-inf"))
    return z, w


def sampling_probs(logits: Any, *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> Any:
    """Next-token probabilities after temperature, top-k and nucleus filtering (`temperature` > 0).
    Top-k keeps ties with the k-th logit; the nucleus is the smallest set of most probable tokens
    whose mass reaches `top_p`."""
    import torch

    if temperature <= 0:
        raise ValueError("sampling needs temperature > 0 (0 is greedy: use argmax)")
    z = logits.float() / temperature
    if top_k and top_k < z.shape[-1]:
        kth = z.topk(top_k, dim=-1).values[..., -1:]
        z = z.masked_fill(z < kth, float("-inf"))
    if top_p < 1.0:
        p_sorted, order = torch.softmax(z, dim=-1).sort(dim=-1, descending=True)
        drop_sorted = p_sorted.cumsum(dim=-1) - p_sorted >= top_p  # mass BEFORE the token already reaches top_p
        drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)
        z = z.masked_fill(drop, float("-inf"))
    return torch.softmax(z, dim=-1)


def pick_tokens(logits: Any, generators: Sequence[Any], rows: Sequence[int], *, temperature: float = 1.0,
                top_k: int = 0, top_p: float = 1.0) -> dict[int, int]:
    """One token for each row in `rows`: argmax when `temperature` is 0 (the lowest id on a tie),
    else a draw from `sampling_probs` with the row's own generator (on the CPU)."""
    import torch

    if not rows:
        return {}
    idx = torch.as_tensor(list(rows), device=logits.device)
    if temperature <= 0:
        return dict(zip(rows, logits.index_select(0, idx).argmax(dim=-1).tolist()))
    probs = sampling_probs(logits.index_select(0, idx), temperature=temperature, top_k=top_k, top_p=top_p).cpu()
    return {r: int(torch.multinomial(probs[n], 1, generator=generators[r])) for n, r in enumerate(rows)}


# ---------------------------------------------------------------- decoding

class _PassDecoder:
    """Next-token logits of `model` at ONE pass count along a growing batch of sequences.
    Its cache (if any) is created by its own first forward and never leaves this object."""

    def __init__(self, model: Any, passes: int, *, cached: bool, max_passes: int | None):
        self.model, self.passes, self.cached, self.max_passes = model, passes, cached, max_passes
        self.ids: Any = None
        self.cache: Any = None

    def _forward(self, input_ids: Any, **kw: Any) -> Any:
        import torch

        with lu.loop_passes(self.model, self.passes, max_passes=self.max_passes):
            return self.model(input_ids=input_ids, attention_mask=torch.ones_like(self.ids),
                              logits_to_keep=1, **kw)

    def uncached(self) -> Any:
        """Logits after the current sequence from a full forward without a cache."""
        return self._forward(self.ids, use_cache=False).logits[:, -1].float()

    def start(self, prompt_ids: Any) -> Any:
        self.ids = prompt_ids
        if not self.cached:
            return self.uncached()
        out = self._forward(self.ids, use_cache=True)
        self.cache = out.cache
        if self.cache is None:
            raise RuntimeError("the model returned no cache with use_cache=True; use cache='none'")
        return out.logits[:, -1].float()

    def push(self, tokens: Any) -> Any:
        """Append one token per row and return the logits after it."""
        import torch

        self.ids = torch.cat([self.ids, tokens.unsqueeze(1)], dim=1)
        if not self.cached:
            return self.uncached()
        out = self._forward(self.ids[:, -1:], cache=self.cache, use_cache=True)
        self.cache = out.cache
        return out.logits[:, -1].float()


def decode_batch(model: Any, prompt_ids: Any, seeds: Sequence[int], cfg: DecodeConfig, *,
                 max_new_tokens: Sequence[int] | None = None) -> list[Generation]:
    """Decode one batch of equal-length prompts (`prompt_ids`: LongTensor [rows, tokens] on the
    model's device). The caller provides `no_grad`, eval mode and the adapter state."""
    import torch

    n_rows, n_prompt = prompt_ids.shape
    if len(seeds) != n_rows:
        raise ValueError("one seed per row is needed")
    limits = [cfg.max_new_tokens] * n_rows if max_new_tokens is None else [int(m) for m in max_new_tokens]
    if len(limits) != n_rows or min(limits) < 1:
        raise ValueError("one positive max_new_tokens per row is needed")
    generators = [torch.Generator().manual_seed(int(s)) for s in seeds]
    stop = set(cfg.stop_token_ids)
    cached = cfg.cache == "per_pass"
    checks = set(cfg.cache_check_steps) if cached else set()

    t0 = time.perf_counter()
    decoders = [_PassDecoder(model, p, cached=cached, max_passes=cfg.max_passes) for p in cfg.pass_counts]
    logits = [d.start(prompt_ids) for d in decoders]
    out: list[list[int]] = [[] for _ in range(n_rows)]
    finish: list[str | None] = [None] * n_rows
    omega_sum = [0.0] * n_rows
    max_diff: float | None = None
    step = 0
    while True:
        step += 1
        if step in checks:
            for d, z in zip(decoders, logits):
                diff = float((d.uncached() - z).abs().max())
                max_diff = diff if max_diff is None else max(max_diff, diff)
                if not diff <= cfg.cache_check_tol:  # also catches NaN
                    raise CacheMismatch(
                        f"{d.passes}-pass logits from the cache differ from a no-cache forward by {diff:.4g} "
                        f"(tolerance {cfg.cache_check_tol:g}) at generated token {step}, sequence length "
                        f"{d.ids.shape[1]}; decode with cache='none'")
        if cfg.mode == "loopcd":
            z, w = loopcd_step(logits[1], logits[0], cfg.omega, adaptive=cfg.adaptive,
                               plausibility=cfg.plausibility)
            w = w.tolist()
        else:
            z, w = logits[0], None
        active = [i for i in range(n_rows) if finish[i] is None]
        picked = pick_tokens(z, generators, active, temperature=cfg.temperature, top_k=cfg.top_k,
                             top_p=cfg.top_p)
        for i, tok in picked.items():
            out[i].append(tok)
            if w is not None:
                omega_sum[i] += w[i]
            if tok in stop:
                finish[i] = "stop"
            elif len(out[i]) >= limits[i]:
                finish[i] = "length"
        if all(f is not None for f in finish):
            break
        feed = torch.tensor([picked[i] if finish[i] is None else cfg.pad_token_id for i in range(n_rows)],
                            dtype=prompt_ids.dtype, device=prompt_ids.device)
        logits = [d.push(feed) for d in decoders]
    wall = time.perf_counter() - t0
    return [Generation(token_ids=tuple(out[i]), finish_reason=str(finish[i]), n_prompt_tokens=n_prompt,
                       wall_s=wall, batch_rows=n_rows,
                       omega_mean=omega_sum[i] / len(out[i]) if cfg.mode == "loopcd" else None,
                       cache_check_max_diff=max_diff)
            for i in range(n_rows)]


def length_batches(lengths: Sequence[int], batch_rows: int) -> list[list[int]]:
    """Batches of request indices: one prompt length per batch, at most `batch_rows` rows.
    Requests keep their order inside a length; lengths are ordered by first appearance."""
    if batch_rows < 1:
        raise ValueError("batch_rows must be >= 1")
    groups: dict[int, list[int]] = {}
    for i, n in enumerate(lengths):
        groups.setdefault(n, []).append(i)
    return [g[s:s + batch_rows] for g in groups.values() for s in range(0, len(g), batch_rows)]


class LoopRunner:
    """One loaded looped model that generates batches at chosen pass counts."""

    def __init__(self, model: Any, tokenizer: Any = None, *, batch_rows: int = 16,
                 varloop: bool | None = None, trained_passes: int | None = None, info: dict | None = None):
        """`varloop` / `trained_passes`: what the checkpoint's config says (`load` fills them in);
        with `varloop=False` only `trained_passes` is accepted, as vLLM does."""
        if batch_rows < 1:
            raise ValueError("batch_rows must be >= 1")
        lu.loop_config(model)  # raises TypeError for a model without loops
        self.model, self.tokenizer, self.batch_rows = model, tokenizer, batch_rows
        self.varloop, self.trained_passes = varloop, trained_passes
        self.info = dict(info or {})
        self._lock = threading.Lock()

    @classmethod
    def load(cls, base: str = lu.VARLOOP_BASE, *, adapter: str | Path | None = None, max_seq_len: int = 8192,
             rank: int = 16, batch_rows: int = 16, seed: int = 0) -> LoopRunner:
        """Load the BF16 base with `rsi.train._runtime.load_model` (the loader the trainers use;
        it attaches a LoRA adapter, zero-initialised unless `adapter` names a saved PEFT adapter,
        whose rank is then used). `DecodeConfig.use_adapter` chooses per call whether it is active."""
        import json

        from rsi.train import _runtime as rt
        from rsi.train import loop_sd as ls

        config = ls._read_checkpoint_config(base)
        loop = (config.get("text_config") or {}).get("loop_config")
        if not loop:
            raise ValueError(f"{base} has no text_config.loop_config: not a looped model")
        if adapter is not None:
            rank = int(json.loads((Path(adapter) / "adapter_config.json").read_text())["r"])
        model, tok, info = rt.load_model(base, max_seq_len=max_seq_len, rank=rank, attention_only=True,
                                         seed=seed, init_adapter=adapter)
        info["loop"] = lu.loop_info(model)
        return cls(model, tok, batch_rows=batch_rows, varloop=ls.is_varloop_config(config),
                   trained_passes=loop.get("num_passes"), info=info)

    def check(self, cfg: DecodeConfig) -> None:
        """Reject pass counts the checkpoint was not trained for (a fixed-loop model would run
        them silently out of distribution) and an adapter request the model cannot honour."""
        if self.varloop is False:
            bad = [p for p in cfg.pass_counts if p != self.trained_passes]
            if bad:
                raise ValueError(f"the checkpoint is a fixed-loop model trained with {self.trained_passes} "
                                 f"passes; pass counts {bad} are untrained")
        if cfg.use_adapter and not hasattr(self.model, "disable_adapter"):
            raise ValueError("use_adapter=True, but no adapter is attached to the model")

    def encode(self, messages: Sequence[dict[str, Any]], reasoning_effort: str | float | None = None) -> list[int]:
        """Token ids of the prompt the server would build for these messages (`rsi.train.data`)."""
        if self.tokenizer is None:
            raise ValueError("the runner was built without a tokenizer")
        return make_encoder(self.tokenizer)(render_prompt(messages, reasoning_effort))

    def decode(self, token_ids: Sequence[int]) -> str:
        """Text of generated tokens with the special tokens kept (`rsi.teacher.loopcd.parse_turn` reads it)."""
        if self.tokenizer is None:
            raise ValueError("the runner was built without a tokenizer")
        tk = getattr(self.tokenizer, "tokenizer", self.tokenizer)
        return tk.decode(list(token_ids), skip_special_tokens=False)

    def generate(self, requests: Sequence[GenRequest], cfg: DecodeConfig, *,
                 log: Callable[[str], None] | None = None) -> list[Generation]:
        """Decode every request; results are in request order. Blocking; one call at a time."""
        import torch

        self.check(cfg)
        if not requests:
            return []
        from rsi.train import loop_sd as ls

        model = self.model
        out: list[Generation | None] = [None] * len(requests)
        with self._lock:
            was_training, passes_before = model.training, lu.get_passes(model)
            model.eval()
            try:
                for batch in length_batches([len(r.prompt_ids) for r in requests], self.batch_rows):
                    ids = torch.tensor([requests[i].prompt_ids for i in batch], device=_device(model))
                    limits = [requests[i].max_new_tokens or cfg.max_new_tokens for i in batch]
                    with torch.no_grad():
                        if hasattr(model, "disable_adapter"):
                            with ls.teacher_weights(model, "live" if cfg.use_adapter else "base"):
                                got = decode_batch(model, ids, [requests[i].seed for i in batch], cfg,
                                                   max_new_tokens=limits)
                        else:
                            got = decode_batch(model, ids, [requests[i].seed for i in batch], cfg,
                                               max_new_tokens=limits)
                    for i, g in zip(batch, got):
                        out[i] = g
                    if log is not None:
                        n_tok = sum(len(g.token_ids) for g in got)
                        log(f"{cfg.mode} at {'/'.join(map(str, cfg.pass_counts))} pass(es): {len(batch)} rows, "
                            f"{n_tok} tokens in {got[0].wall_s:.1f}s")
            finally:
                model.train(was_training)
            if lu.get_passes(model) != passes_before:
                raise RuntimeError("pass count was not restored")
        return out  # type: ignore[return-value]


def _device(model: Any) -> Any:
    dev = getattr(model, "device", None)
    return dev if dev is not None else next(model.parameters()).device
