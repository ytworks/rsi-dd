"""PROPOSE: the proposer checkpoint writes tasks; validated ones enter the generation.

The proposer is `roles.proposer` of the run config, else the generation's parent. The
proposal calls of a round are divided among the task families of the strategy
(`curriculum.params.families`, name -> weight; default only "azr") in proportion to their
weights. Every family gets the difficulty the profile holds for it (the per-family knob that
ANALYZE moved after the previous generation; the strategy's `difficulty` for a family without
one, and never more than the fallback difficulty on the retry after a low valid rate) and
the capability hint written for it.

AZR (code triples) is proposed here through `rsi.curriculum.proposer`, as before the other
families existed: the reference buffer a call sees is a pure function of what is already
recorded - the hand-written starters, plus the buffer left by the last PROPOSE of the
closest earlier generation, plus the references accepted in earlier rounds of this
generation. Each task-set artifact carries the buffer *after* its own batch (`buffer_ref`),
so nothing mutable is shared and a rerun of an interrupted PROPOSE sees the same buffer.
Every other family proposes through its own `propose` of `rsi.curriculum.registry`; those
keep their deduplication state in `<data root>/curriculum/state/<family>.json`, tagged by
generation and seed so that a rerun starts from the state the first run saw.

`curriculum.params` of the strategy:

    families ({azr: 1})        task family -> weight of the proposal calls
    n_proposals                proposal calls per round (default: the strategy's `n_tasks`)
    adaptive_difficulty (true) use the per-family difficulty of the profile
    reasoning_effort, max_tokens    of a proposal call (default: the standard config)
    AZR only: kinds, mix_deduction / mix_abduction / mix_induction (relative weight of each kind
    among the tasks derived from a program), n_refs (3), n_inputs (6), max_similarity (0.85)

One limit, stated plainly: every accepted AZR program enters the buffer, not only those that
survive the frontier filter. What a proposal prompt shows of the buffer is checked like training
text first (`shown_buffer`): a reference near a benchmark item or a target domain's evaluation
item is not shown, silently.

The task set records, besides the tasks: the family of every task (`task_family`), what each
proposal call led to (`records`, the unit of the proposer reward), the prompt of every
accepted proposal (`prompts_ref`, so that SELECT can build proposer training examples) and
the profile the round works with (`profile_ref`: TEACH finds the cost policy and the
unsolved pool there).

Target domain (`domain:` of the run configuration, docs/DOMAINS.md). The families are the
profile's (`families` of configs/domains/<id>.yaml) unless the strategy names its own
(`curriculum.params.families`, e.g. to mix general families in for retention). A domain family
gets the profile, the imported data manifest, the `train` role's materials (never gate, sealed or a
protected steer role) and the per-skill quotas ANALYZE left in the profile (`skill_quotas`: family
-> skill -> minimum calls; unlearned, rare and hard skills first). Its per-skill statistics
(generated, duplicate rate, verifiable rate, accepted) and the counted exclusions (tasks whose
correctness cannot be determined) go into the task set (`families.<name>.skill_stats`, `excluded`).
Without a domain nothing of this happens.

The owner's benchmarks (docs/BENCHMARKS.md, `benchmarks` of the run configuration) reach this
stage through two channels only. (1) The capability hint: ANALYZE merged the weak areas measured
on their steer role into the profile's `hint` and every per-family `hints` entry, so every family
gets them with its hint. (2) Style references, opt-in per benchmark (`allow_style_references`,
default false): `benchmark_eval.style_references` steer items of each such benchmark, as one
block (`rsi.eval.benchmarks.target.style_block`) shown in every proposal prompt of the round -
to AZR through `ProposerConfig.style_block`, to the other families in front of their own prompt.
The block is cut out of the prompts kept for training (`prompts_ref`), so no benchmark text
becomes training data; the task set records only how many references were shown and from which
benchmarks. With no benchmark opting in, the prompts are exactly what they were.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path
from typing import Any

from rsi.curriculum.azr_tasks import KINDS, render, render_call
from rsi.curriculum.proposer import (
    ProposerConfig,
    Reference,
    TripleBuffer,
    program_hash,
    proposal_kinds,
    propose,
)
from rsi.orchestrator.stages import (
    ProposeInput,
    ProposeOutput,
    StageContext,
    StageFailure,
    State,
)
from rsi.pipeline.runtime import RecordingClient, Runtime, get_family
from rsi.store.schemas import Attempt, InferenceConfig, derive_seed

AZR = "azr"
DEFAULT_FAMILIES: dict[str, float] = {AZR: 1.0}
ACCEPTED = "accepted"

# (program, calls, description, difficulty). Hand-written and trusted: the examples shown to the
# model are computed by running them in-process (model-written code only ever runs in the sandbox).
_STARTERS: tuple[tuple[str, tuple[tuple, ...], str, float], ...] = (
    ("def f(s):\n"
     "    out = []\n"
     "    i = 0\n"
     "    while i < len(s):\n"
     "        j = i\n"
     "        while j < len(s) and s[j] == s[i]:\n"
     "            j += 1\n"
     "        out.append((s[i], j - i))\n"
     "        i = j\n"
     "    return out\n",
     (("aaabcc",), ("",), ("abab",)), "Run-length encodes a string into (character, count) pairs.", 0.3),
    ("def f(n):\n"
     "    steps = 0\n"
     "    while n != 1:\n"
     "        n = n // 2 if n % 2 == 0 else 3 * n + 1\n"
     "        steps += 1\n"
     "    return steps\n",
     ((6,), (1,), (27,)), "Counts the Collatz steps needed to reach 1.", 0.4),
    ("def f(words):\n"
     "    groups = {}\n"
     "    for w in words:\n"
     "        groups.setdefault(len(w), []).append(w)\n"
     "    return {k: sorted(v) for k, v in sorted(groups.items())}\n",
     ((["pear", "fig", "kiwi", "plum", "yam"],), ([],), (["a", "bb", "a"],)),
     "Groups words by length, with the groups and their members sorted.", 0.3),
    ("def f(n, b):\n"
     "    digits = []\n"
     "    while n > 0:\n"
     "        digits.append(n % b)\n"
     "        n //= b\n"
     "    return sum(d * d for d in digits), digits[::-1]\n",
     ((255, 16), (10, 2), (0, 7)), "Returns the sum of squared base-b digits of n and the digits themselves.", 0.5),
    ("def f(xs):\n"
     "    best = cur = 0\n"
     "    start = 0\n"
     "    span = (0, 0)\n"
     "    for i, x in enumerate(xs):\n"
     "        if cur <= 0:\n"
     "            cur, start = x, i\n"
     "        else:\n"
     "            cur += x\n"
     "        if cur > best:\n"
     "            best, span = cur, (start, i + 1)\n"
     "    return best, span\n",
     (([2, -3, 4, -1, 2, -5, 3],), ([-1, -2],), ([1, 2, 3],)),
     "Finds the largest sum of a contiguous run and the half-open index range where it occurs.", 0.6),
)


def starter_references() -> tuple[Reference, ...]:
    refs = []
    for program, calls, description, difficulty in _STARTERS:
        ns: dict[str, Any] = {}
        exec(program, ns)
        examples = tuple((render_call(args), render(ns["f"](*args))) for args in calls)
        refs.append(Reference(program_hash(program), program, examples, description, difficulty))
    return tuple(refs)


def _last_propose_buffer(rt: Runtime, gen: int) -> str | None:
    """`buffer_ref` left by the last completed PROPOSE of the closest earlier generation."""
    from rsi.orchestrator.state_machine import read_envelope

    for g in range(gen - 1, -1, -1):
        refs = [ref for state, _, ref in rt.registry.done_states(g) if state == State.PROPOSE.value]
        if refs:
            out = read_envelope(rt.artifacts, refs[-1])["output"]
            return rt.get_json(out["task_set_ref"])["buffer_ref"]
    return None


def load_buffer(rt: Runtime, gen: int, prior_task_set_refs: tuple[str, ...]) -> TripleBuffer:
    ref = (rt.get_json(prior_task_set_refs[-1])["buffer_ref"] if prior_task_set_refs
           else _last_propose_buffer(rt, gen))
    if ref is None:
        return TripleBuffer(starter_references())
    return TripleBuffer.from_json(rt.artifacts.get_bytes(ref).decode())


def reference_text(ref: Any) -> str:
    """Everything of a buffer reference a proposal prompt shows: program, worked examples, description."""
    return "\n".join([ref.program, *(f"{call} -> {out}" for call, out in ref.examples), ref.description])


def shown_buffer(rt: Runtime, buffer: TripleBuffer) -> TripleBuffer:
    """The buffer without the references that are near a benchmark item or a target domain's evaluation
    item (or carry a canary): the same silent check as every training example (`rsi.pipeline.select.
    trainable`, with the domain's exclusion index), applied to what the proposer is shown. A pure function
    of the recorded buffer and the run's registered benchmarks, so a rerun sees the same references."""
    from rsi.pipeline.select import trainable

    refs = list(buffer)
    kept = trainable(refs, text_of=reference_text, stage="PROPOSE", extra=rt.domain_exclusion())
    return buffer if len(kept) == len(refs) else TripleBuffer(kept, ngram=buffer.ngram)


def family_weights(params: dict, default: dict[str, float] | None = None) -> dict[str, float]:
    """`curriculum.params.families` (name -> weight) without the families of weight 0. Default: the
    target domain's families when the run has one (`default`), else only AZR."""
    raw = params.get("families", default or DEFAULT_FAMILIES)
    if not isinstance(raw, dict) or not raw:
        raise StageFailure("curriculum.params.families must be a non-empty mapping of family name to weight")
    out = {}
    for name, w in raw.items():
        if isinstance(w, bool) or not isinstance(w, (int, float)) or w < 0:
            raise StageFailure(f"curriculum.params.families.{name}: the weight must be a number >= 0, got {w!r}")
        if w > 0:
            out[str(name)] = float(w)
    if not out:
        raise StageFailure("curriculum.params.families: at least one family needs a weight above 0")
    return dict(sorted(out.items()))


def split_calls(n: int, weights: dict[str, float]) -> dict[str, int]:
    """`n` proposal calls divided in proportion to the weights (largest remainders; ties by name).
    The parts sum to `n`; a family whose share rounds to nothing gets no call."""
    total = sum(weights.values())
    exact = {name: n * w / total for name, w in weights.items()}
    parts = {name: int(x) for name, x in exact.items()}
    rest = n - sum(parts.values())
    for name in sorted(exact, key=lambda k: (-(exact[k] - parts[k]), k))[:rest]:
        parts[name] += 1
    return parts


def family_state_dir(rt: Runtime, ctx: StageContext) -> Path:
    """Where the registry's families keep their proposal state between generations. A replay
    works on a private copy, so it leaves the real state alone."""
    main = rt.root / "curriculum" / "state"
    if not ctx.replay:
        return main
    scratch = ctx.work_dir / "family_state"
    if not scratch.is_dir():
        import shutil

        if main.is_dir():
            shutil.copytree(main, scratch)
        else:
            scratch.mkdir(parents=True)
    return scratch


class PromptTap:
    """Client wrapper that remembers what each request showed the model, by attempt id (the
    prompt is not part of the `Attempt` record). `redact` (the round's style block) is cut out of
    what is remembered: those prompts become proposer training examples, benchmark text must not."""

    def __init__(self, inner: Any, redact: str = ""):
        self.inner = inner
        self.redact = redact.strip()
        self.messages: dict[str, list[dict]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _clean(self, text: Any) -> Any:
        if not self.redact or not isinstance(text, str):
            return text
        return text.replace(f"\n\n{self.redact}", "").replace(f"{self.redact}\n\n", "").replace(self.redact, "")

    def _kept(self, m: dict) -> dict:
        out = dict(m)
        if self.redact and "content" in out:
            out["content"] = self._clean(out["content"])
        return out

    async def complete(self, *, prompt: str, messages: list[dict] | None = None, **kw) -> Attempt:
        att = await self.inner.complete(prompt=prompt, messages=messages, **kw)
        self.messages[att.attempt_id] = ([self._kept(m) for m in messages] if messages
                                         else [{"role": "user", "content": self._clean(prompt)}])
        return att


class StyleBlock:
    """Client wrapper for the task families that build their own proposal prompts: puts the round's
    style block in front of every single-prompt request. A no-op without a block."""

    def __init__(self, inner: Any, block: str):
        self.inner, self.block = inner, block.strip()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    async def complete(self, *, prompt: str, messages: list[dict] | None = None, **kw) -> Attempt:
        if self.block and messages is None:
            prompt = f"{self.block}\n\n{prompt}"
        return await self.inner.complete(prompt=prompt, messages=messages, **kw)


def style_references(rt: Runtime, seed: int) -> tuple[str, dict[str, int]]:
    """The round's style block and how many references of each benchmark it holds.

    Only configured benchmarks whose policy has `allow_style_references` contribute, each
    `benchmark_eval.style_references` steer items (`rsi.eval.benchmarks.target.style_references`, a
    pure function of the seed). ("", {}) when none opts in, which is the default.
    """
    k = rt.config.benchmark_eval.style_references if rt.benchmark_names else 0
    if k <= 0:
        return "", {}
    from rsi.eval.benchmarks import plugins, target

    refs: list[str] = []
    counts: dict[str, int] = {}
    for name in rt.benchmark_names:
        if not plugins.policy(name).allow_style_references:
            continue
        try:
            got = target.style_references(name, k, seed)
        except (OSError, plugins.PluginError) as e:
            raise StageFailure(f"benchmark {name!r} allows style references, but its steer items cannot be read "
                               f"here: {e}") from e
        refs += got
        counts[name] = len(got)
    return target.style_block(refs), counts


def azr_config(rt: Runtime, params: dict, inference: InferenceConfig, hint: str,
               style_block: str = "") -> ProposerConfig:
    kinds = tuple(params.get("kinds", KINDS))
    mix = {k: params[f"mix_{k}"] for k in kinds if f"mix_{k}" in params}
    weights = {k: float(mix.get(k, 1)) for k in kinds} if mix else None
    try:
        proposal_kinds(kinds, weights, 0)
    except ValueError as e:
        raise StageFailure(f"curriculum.params of the strategy give no valid mix of task kinds: {e}") from e
    return ProposerConfig(
        inference=inference, n_refs=int(params.get("n_refs", 3)), capability_hint=hint, kinds=kinds,
        n_inputs=int(params.get("n_inputs", 6)), max_similarity=float(params.get("max_similarity", 0.85)),
        validate_concurrency=rt.verify_concurrency, kind_weights=weights, style_block=style_block)


class Propose:
    def __init__(self, rt: Runtime):
        self.rt = rt

    def __call__(self, ctx: StageContext, inp: ProposeInput) -> ProposeOutput:
        rt = self.rt
        p = rt.strategy(ctx).curriculum.params
        std = rt.standard
        profile = rt.get_json(inp.profile_ref)
        proposer = rt.role_ckpt(ctx, "proposer")
        dom = rt.domain()  # (profile, manifest) of the target domain, or None
        weights = family_weights(p, dict(dom[0].families) if dom is not None else None)
        n = int(p.get("n_proposals", inp.n_tasks))  # one model call per proposal; each gives one or more tasks
        calls = {name: k for name, k in split_calls(n, weights).items() if k > 0}
        others = {name: get_family(name) for name in calls if name != AZR}  # unknown names fail before any request
        knobs = ((profile.get("state") or {}).get("difficulty") or {}).get("knobs") or {}
        if not p.get("adaptive_difficulty", True):
            knobs = {}

        def difficulty(family: str) -> float:
            d = float(knobs.get(family, inp.difficulty))
            return min(d, inp.difficulty) if inp.relaxed else d

        def hint(family: str) -> str:
            return (profile.get("hints") or {}).get(family) or profile.get("hint", "")

        inference = InferenceConfig(reasoning_effort=float(p.get("reasoning_effort", std.reasoning_effort)),
                                    max_tokens=int(p.get("max_tokens", std.max_tokens)))
        buffer = shown_buffer(rt, load_buffer(rt, ctx.gen, inp.prior_task_set_refs))
        block, style_counts = style_references(rt, ctx.seed)
        cfg = azr_config(rt, p, inference, hint(AZR), block)
        state_dir = family_state_dir(rt, ctx)
        domain_kw: dict[str, dict] = {}
        if dom is not None:
            train_materials = rt.domain_materials("train")
            quotas = profile.get("skill_quotas") or {}
            for name, fam in others.items():
                if name in dom[0].families:  # a domain family of this profile
                    domain_kw[name] = {"profile": dom[0], "manifest": dom[1], "materials": train_materials,
                                       "skill_quotas": dict(quotas.get(name) or {}) or None}
        rt.ensure_served([proposer])

        async def main():
            client = RecordingClient(rt, ctx, rt.client_factory(rt.model_name(proposer)))
            tap = PromptTap(client, redact=block)
            styled = StyleBlock(tap, block)

            async def one(name: str):
                if name == AZR:
                    return await propose(tap, calls[name], gen=ctx.gen, ckpt=proposer, seed=ctx.seed, buffer=buffer,
                                         difficulty=difficulty(name), config=cfg)
                return await others[name].propose(
                    styled, calls[name], gen=ctx.gen, ckpt=proposer, seed=derive_seed(ctx.seed, "family", name),
                    difficulty=difficulty(name), state_dir=state_dir, inference=inference,
                    capability_hint=hint(name), **domain_kw.get(name, {}))

            try:
                batches = await asyncio.gather(*[one(name) for name in calls])
            finally:
                await client.aclose()
            client.raise_if_exceeded()
            return dict(zip(calls, batches)), tap.messages

        batches, prompts = asyncio.run(main())
        tasks, records, task_family = [], [], {}
        families: dict[str, dict] = {}
        rejections: Counter = Counter()
        for name, batch in batches.items():
            if name == AZR:
                recs = [{"family": name, "index": r.index, "status": r.status, "program_hash": r.program_hash,
                         "attempt_id": r.attempt.attempt_id if r.attempt else None,
                         "out_tokens": r.attempt.out_tokens if r.attempt else None,
                         "redundancy": r.redundancy, "task_ids": list(r.task_ids), "flags": list(r.flags)}
                        for r in batch.records]
            else:
                recs = [{"family": name, **r} for r in batch.records]
            tasks += batch.tasks
            records += recs
            task_family.update({t.task_id: name for t in batch.tasks})
            rejections.update(batch.rejections)
            families[name] = {"weight": weights[name], "n_calls": calls[name], "difficulty": difficulty(name),
                              "n_tasks": len(batch.tasks), "n_accepted": sum(r["status"] == ACCEPTED for r in recs),
                              "rejections": dict(batch.rejections)}
            if getattr(batch, "skill_stats", None) is not None:  # a domain family: per skill, and what it left out
                families[name]["skill_stats"] = batch.skill_stats
                families[name]["excluded"] = dict(getattr(batch, "excluded", {}) or {})
        failed = rejections.get("request_failed", 0)
        if n and failed > n / 2:
            raise StageFailure(f"{failed} of {n} proposal requests failed; is the server at {rt.urls} up? "
                               "Rerun to retry only the failed requests.")
        for t in tasks:
            rt.put_task(ctx, t)
        after = TripleBuffer(buffer, ngram=buffer.ngram)
        if AZR in batches:
            after.extend(batches[AZR].references)
        n_accepted = sum(f["n_accepted"] for f in families.values())
        accepted_ids = {r["attempt_id"] for r in records if r["status"] == ACCEPTED}
        task_set = {
            "gen": ctx.gen, "round": inp.round, "relaxed": inp.relaxed, "difficulty": inp.difficulty,
            "proposer_ckpt": proposer, "task_ids": [t.task_id for t in tasks],
            "n_proposed": len(records), "n_accepted": n_accepted, "rejections": dict(sorted(rejections.items())),
            "records": records,
            "buffer_size": len(after),
            "buffer_ref": rt.put_blob(ctx, "buffer.json", after.to_json().encode()),
            "families": families, "task_family": task_family, "profile_ref": inp.profile_ref,
            "prompts_ref": rt.put_json(ctx, "proposal_prompts.json",
                                       {aid: m for aid, m in prompts.items() if aid in accepted_ids}),
        }
        if style_counts:  # counts only: which benchmarks showed how many style references (never their text)
            task_set["style_references"] = dict(sorted(style_counts.items()))
        if dom is not None:
            task_set["domain"] = dom[1].pin()
        return ProposeOutput(task_set_ref=rt.put_json(ctx, "task_set.json", task_set),
                             n_proposed=len(records), n_valid=n_accepted)
