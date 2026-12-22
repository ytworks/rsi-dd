"""Lean 4 propositions (docs/PLAN.md §4.3 "数学 ... Lean 4 で型検査できる命題").

The model proposes a theorem together with its own proof:

    ```lean
    theorem add_zero_twice (n : Nat) : n + 0 + 0 = n := by
      simp
    ```

A proposal becomes a task only if ``rsi.verify.lean_check.check_proof`` accepts that proof
(type-checks in the sandbox, no ``sorry``, standard axioms only), so every task is known to be
provable. The task shows the theorem without the proof; an answer is verified by checking the
solver's proof against the *task's* signature (a signature restated by the solver is ignored).

The family needs a ``lean`` binary (see ``lean_check``). Without one it stays registered but
``propose`` returns an empty batch whose records carry the reason ``lean_unavailable``, and
``verify`` returns a failed verdict with that flag. Lean is not installed on the development
machine: the code paths are exercised with a fake binary only.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    ProposalFamily,
    Reject,
    difficulty_word,
    fenced_blocks,
    make_verdict,
)
from rsi.store.schemas import Task, Verdict, content_hash
from rsi.verify import lean_check
from rsi.verify.sandbox import SandboxLimits

KIND = "lean_proof"
TYPE = "lean.proof"
VERSION = "1.0.0"
MAX_DESCRIPTION_CHARS = 400


@dataclass(frozen=True)
class ParsedTheorem:
    name: str
    signature: str
    proof: str
    description: str


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_'.]{0,79}$")
_DESC = re.compile(r"^[#*\s>-]*description[*\s]*:?[*\s]*(.*)$", re.IGNORECASE)


def _lean_blocks(text: str) -> list[str]:
    blocks = fenced_blocks(text)
    tagged = [body for tag, body in blocks if tag in ("lean", "lean4")]
    return tagged or [body for _, body in blocks]


def parse_proposal(text: str) -> ParsedTheorem | str:
    """Parse a proposal, or return the reason it cannot be used."""
    for body in _lean_blocks(text):
        split = lean_check.split_theorem(body)
        if split is not None:
            break
    else:
        return "no_theorem"
    name, signature, proof = split
    if not _IDENT.match(name):
        return "bad_name"
    if not signature or not proof:
        return "no_proof"
    description = ""
    lines = text.splitlines()
    for i, raw in enumerate(lines):
        m = _DESC.match(raw)
        if m:
            tail = m.group(1).strip() or next((ln.strip() for ln in lines[i + 1:] if ln.strip()
                                               and not ln.strip().startswith("```")), "")
            description = " ".join(tail.strip("*_` ").split())[:MAX_DESCRIPTION_CHARS]
            break
    return ParsedTheorem(name, " ".join(signature.split()), proof, description)


def extract_proof(answer: str) -> str | None:
    """The proof in a solver's answer: the part after ``:=`` of a restated theorem, else the last code block."""
    blocks = _lean_blocks(answer)
    if not blocks:
        return None
    for body in reversed(blocks):
        split = lean_check.split_theorem(body)
        if split is not None:
            return split[2] or None
    return blocks[-1].strip() or None


def build_prompt(*, difficulty: float, capability_hint: str = "", examples: Sequence[Any] = (),
                 preamble: str = "") -> str:
    parts = [
        "You are writing theorem-proving exercises for yourself in Lean 4. Write ONE theorem together with a "
        "complete proof. The proof is checked by Lean; a theorem whose proof does not check is discarded.\n\n"
        "Rules:\n"
        "- One `theorem` with a full proof; no `sorry`, no `admit`, no new axioms, no other declarations, no "
        "`#` commands, no comments between `/-` and `-/`.\n"
        + ("- Available context (already placed before your theorem):\n" + preamble.strip() + "\n" if preamble.strip()
           else "- Only core Lean 4 is available: no `import`.\n")
        + "- The statement must be a genuine mathematical or logical fact that needs an argument, not `True` or "
        "a restated hypothesis.\n"
        "- The theorem must differ in idea from the examples below.\n\n"
        f"Target difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}): harder "
        "theorems need induction, case analysis or several rewriting steps instead of one automatic tactic.",
    ]
    if capability_hint.strip():
        parts.append(f"\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("signature")]
    if shown:
        parts.append("\n\nTheorems that already exist (do not repeat them):")
        for e in shown:
            parts.append(f"\n- theorem {e.get('name', 't')} {e['signature'][:300]}")
    parts.append(
        "\n\nReply in exactly this format and nothing after it:\n"
        "```lean\ntheorem <name> <statement> := by\n  <proof>\n```\n"
        "### Description\n"
        "One sentence saying what the theorem states."
    )
    return "".join(parts)


def task_prompt(name: str, signature: str, description: str, preamble: str = "") -> str:
    context = f"The following is already in scope:\n```lean\n{preamble.strip()}\n```\n\n" if preamble.strip() else ""
    about = f"In words: {description}\n\n" if description else ""
    return (
        "Prove the following Lean 4 theorem.\n\n"
        f"```lean\ntheorem {name} {signature} := by\n  -- your proof\n```\n\n"
        f"{about}{context}"
        "Your proof is checked by Lean. It must not use `sorry`, `admit` or new axioms, and must not add other "
        "declarations or `#` commands.\n\n"
        "Finish with the complete theorem, statement and proof, in a single ```lean code block."
    )


class LeanFamily(ProposalFamily):
    name = "lean"
    domain = "lean"
    kinds = (KIND,)
    flag_text: ClassVar[Mapping[str, str]] = {
        "lean_unavailable": "The proof checker is not available.",
        "lean_error": "Lean reported an error: the proof does not type-check.",
        "sorry": "The proof uses `sorry`; give a complete proof.",
        "forbidden_axiom": "The proof depends on an axiom that is not allowed.",
        "axioms_not_reported": "Lean did not finish checking the theorem.",
        "forbidden_command": "The proof contains a `#` command, which is not allowed.",
        "block_comment": "The proof contains a block comment, which is not allowed.",
        "no_proof": "No Lean code block with a proof was found in your answer.",
        "too_long": "The proof is too long.",
        "empty": "The proof is empty.",
        "lean_not_runnable": "The proof checker could not be started.",
    }
    prefix_text: ClassVar[Mapping[str, str]] = {"forbidden_word": "The proof contains a word that is not allowed: {}."}

    def __init__(self, *, lean_bin: str | None = None, preamble: str = "", timeout_s: float = 60.0,
                 limits: SandboxLimits = lean_check.LEAN_LIMITS):
        self.lean_bin = lean_bin
        self.preamble = preamble
        self.timeout_s = timeout_s
        self.limits = limits

    def unavailable(self) -> str | None:
        return None if lean_check.lean_available(self.lean_bin) else lean_check.UNAVAILABLE

    def _check(self, attempt_id: str, signature: str, proof: str, preamble: str) -> Verdict:
        return lean_check.check_proof(attempt_id, signature, proof, preamble=preamble, timeout_s=self.timeout_s,
                                      lean_bin=self.lean_bin, limits=self.limits)

    # -- proposal ------------------------------------------------------------
    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        return build_prompt(difficulty=difficulty, capability_hint=capability_hint, examples=examples,
                            preamble=self.preamble)

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        return Candidate(parsed.signature, parsed)

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedTheorem = cand.payload
        verdict = self._check("", p.signature, p.proof, self.preamble)
        if not verdict.passed:
            head = verdict.flags[0].split(":")[0] if verdict.flags else "unknown"
            return Reject(f"invalid:{head}", verdict.flags)
        spec = {"type": TYPE, "version": VERSION, "name": p.name, "signature": p.signature,
                "preamble": self.preamble, "reference_proof": p.proof}
        task = Task(
            task_id="lean-" + content_hash({"kind": KIND, "spec": spec}), gen=ctx.gen, domain=self.domain, kind=KIND,
            prompt=task_prompt(p.name, p.signature, p.description, self.preamble), verifier_spec=spec,
            proposer_ckpt=ctx.ckpt, seed=ctx.seed, novelty=ctx.novelty, est_difficulty=ctx.difficulty,
        )
        return Built([task], {"name": p.name, "signature": p.signature})

    # -- answers -------------------------------------------------------------
    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "") -> Verdict:
        spec = self._spec(task, TYPE)
        proof = extract_proof(attempt_text)
        if proof is None and self.unavailable() is None:
            return make_verdict(attempt_id, lean_check.VERIFIER_ID, lean_check.VERSION, False,
                                {"answer": content_hash(attempt_text)}, ["no_proof"])
        # without a binary this is the failed verdict flagged ``lean_unavailable``
        return self._check(attempt_id, spec["signature"], proof or "", spec.get("preamble", ""))
