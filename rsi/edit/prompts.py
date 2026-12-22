"""The prompt that asks the model for an edit program, and the defensive parser that
takes a program out of its reply. Pure Python.

Nothing here executes model output: `extract_program` only checks that the chosen
text is syntactically valid Python (`ast.parse`); running it is the sandbox's job.
"""
from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rsi.edit import api
from rsi.edit.api import Caps, ModuleInfo

PROMPT_VERSION = "1.0.0"
MAX_PROGRAM_BYTES = 64_000
_API_CALLS = ("add_update", "add_rank1")


@dataclass(frozen=True)
class HistoryEntry:
    """One earlier candidate as the prompt shows it."""

    gen: int
    index: int
    status: str                 # graded | no_program | program_error | timeout | invalid_edit | no_op | ...
    accepted: bool = False
    delta: float | None = None  # candidate minus the then-current model on the hidden set
    acc_candidate: float | None = None
    acc_parent: float | None = None
    reason: str = ""            # why it was discarded / what failed (short)
    program: str = ""
    stdout_tail: str = ""       # end of what the program printed
    stderr_tail: str = ""       # end of its error output (shown for candidates that were not graded)


@dataclass(frozen=True)
class PromptContext:
    caps: Caps
    modules: Sequence[ModuleInfo]
    review: dict[str, Any]                 # `rsi.edit.grading.review_summary`
    history: Sequence[HistoryEntry] = ()
    k_candidates: int = 8
    cpu_s: int = 600
    wall_s: float = 900.0
    memory_mb: int = 32768
    torch_available: bool = True
    model_name: str = "Inkling 2 Mini"
    max_history_programs: int = 8          # earlier programs shown with their code
    max_history_lines: int = 40            # further ones shown as one line each
    max_program_chars: int = 6000


_EXAMPLE = '''\
import numpy as np
import edit_api as E

m = E.modules()[0]
d_in = E.contrast(m, "in")          # mean input on correct minus mean input on incorrect problems
d_out = E.contrast(m, "out")
v = d_in / (np.linalg.norm(d_in) + 1e-12)
E.add_rank1(m, d_out, v, scale=0.05)   # W' = W + 0.05 * outer(d_out, v)
print(E.pending())                     # ranks and relative norms registered so far
'''


def _fmt(x: Any, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}g}" if isinstance(x, float) else str(x)


def _module_table(modules: Sequence[ModuleInfo]) -> str:
    lines = ["id | W [out x in] | ||W||_F | calls/forward | input contrast | output contrast"]
    for m in modules:
        st = m.stats or {}
        cin = (st.get("in") or {}).get("contrast_rel") if m.has_acts else None
        cout = (st.get("out") or {}).get("contrast_rel") if m.has_acts else None
        lines.append(f"{m.id} | {m.out_features} x {m.in_features} | {_fmt(m.fro_norm)} | "
                     f"{_fmt(m.calls_per_forward)} | {_fmt(cin)} | {_fmt(cout)}"
                     + ("" if m.has_acts else " | no activations recorded"))
    return "\n".join(lines)


def _review_section(review: dict[str, Any]) -> str:
    out = [(f"Problems: {review.get('n')}, correct: {review.get('n_correct')}, incorrect: "
            f"{review.get('n_incorrect')} (accuracy {_fmt(review.get('accuracy'))}).")]
    for title, key in (("By domain", "by_domain"), ("By difficulty", "by_difficulty")):
        groups = review.get(key) or {}
        if groups:
            out.append(f"{title}: " + ", ".join(f"{k}: {_fmt(v['accuracy'])} (n={v['n']})" for k, v in groups.items()))
    br = review.get("incorrect_breakdown") or {}
    if br:
        out.append(f"Incorrect answers: {br.get('wrong_answer', 0)} with a wrong final answer, "
                   f"{br.get('truncated', 0)} cut off at the output limit, {br.get('failed', 0)} failed requests.")
    mt = review.get("mean_out_tokens") or {}
    if mt:
        out.append(f"Mean output tokens: {_fmt(mt.get('correct'))} when correct, {_fmt(mt.get('incorrect'))} when incorrect.")
    for i, ex in enumerate(review.get("examples") or [], 1):
        out.append(f"\nExample {i} ({ex.get('outcome')}; domain {ex.get('domain')}, difficulty {ex.get('difficulty')}; "
                   f"expected answer {ex.get('expected')!r}):\nProblem: {ex.get('problem')}\nYour answer: {ex.get('your_answer')}")
    return "\n".join(out)


def _verdict(h: HistoryEntry) -> str:
    if h.status == "graded":
        score = f"delta {h.delta:+.4f}" if h.delta is not None else "delta n/a"
        if h.acc_candidate is not None and h.acc_parent is not None:
            score += f" (edited {h.acc_candidate:.4f} vs current {h.acc_parent:.4f})"
        return f"{'ACCEPTED and merged' if h.accepted else 'rejected'}, {score}" + (
            f"; {h.reason}" if h.reason and not h.accepted else "")
    return f"not graded: {h.status}" + (f" ({h.reason})" if h.reason else "")


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"\n# [... {len(text) - n} more characters not shown]"


def _tail(text: str, n: int) -> str:
    return text if len(text) <= n else "[...]" + text[-n:]


def order_history(history: Sequence[HistoryEntry]) -> list[HistoryEntry]:
    """Accepted programs first (newest first), then the rest: newest generation first,
    graded before failed, higher delta first."""
    acc = sorted((h for h in history if h.accepted), key=lambda h: (-h.gen, h.index))
    rest = sorted((h for h in history if not h.accepted),
                  key=lambda h: (-h.gen, h.status != "graded", -(h.delta if h.delta is not None else -1e9), h.index))
    return acc + rest


def _history_section(ctx: PromptContext) -> str:
    if not ctx.history:
        return "None yet: this is the first generation."
    ordered = order_history(ctx.history)
    out = []
    for h in ordered[:ctx.max_history_programs]:
        head = f"### Generation {h.gen}, candidate {h.index}: {_verdict(h)}"
        body = f"```python\n{_clip(h.program.rstrip(), ctx.max_program_chars)}\n```" if h.program else "(no program)"
        tail = ""
        if h.stdout_tail.strip():
            tail += f"\nEnd of what it printed:\n{_tail(h.stdout_tail.strip(), 600)}"
        if h.stderr_tail.strip() and h.status != "graded":
            tail += f"\nEnd of its error output:\n{_tail(h.stderr_tail.strip(), 800)}"
        out.append(f"{head}\n{body}{tail}")
    more = ordered[ctx.max_history_programs:]
    if more:
        out.append("Further earlier candidates (code not shown):\n" + "\n".join(
            f"- generation {h.gen}, candidate {h.index}: {_verdict(h)}" for h in more[:ctx.max_history_lines]))
        if len(more) > ctx.max_history_lines:
            out.append(f"(and {len(more) - ctx.max_history_lines} more)")
    return "\n\n".join(out)


def build_prompt(ctx: PromptContext) -> str:
    """The full request for one edit program."""
    caps = ctx.caps
    over = ("An update over a limit is not discarded: it is truncated to the rank limit by SVD and / or scaled "
            "down onto the norm limit, and the truncated / scaled update is what gets graded."
            if caps.on_violation == "project" else
            "A program with any update over a limit is discarded without being graded.")
    libs = "numpy and torch (CPU only)" if ctx.torch_available else "numpy"
    return f"""\
You are {ctx.model_name}. This is a self-editing step: you will change your own weights, without gradients, by writing a Python program that constructs a low-rank weight edit.

## How it works

1. You recently answered a set of review problems. For every editable module of your network (each is a linear map y = W @ x inside an attention block), the activations on those problems were recorded, split by whether your answer was correct.
2. Your program runs once, offline, in a sandbox: CPU only, no network, no files except through the API below, {libs} available, at most {ctx.cpu_s} s of CPU time, {ctx.wall_s:.0f} s of wall-clock time and {ctx.memory_mb} MB of memory. It registers low-rank updates W' = W + B @ A for any of the editable modules.
3. After it ends the updates are checked. Per module: rank(B @ A) <= {caps.max_rank} and ||B @ A||_F <= {caps.max_rel_fro} * ||W||_F. {over} Wrong shapes, NaN or infinity discard the program.
4. The edited model is graded once against the current model on hidden problems (never the review problems). {ctx.k_candidates} candidate programs are graded in this generation; the best one that scores strictly higher than the current model is merged into your weights, and all others are dropped. A program that changes nothing cannot be merged.

## API

Inside the program: `import edit_api as E`.

{api.api_reference()}

Mechanics only (not a recommendation of what to edit):

```python
{_EXAMPLE}```

## Editable modules

"contrast" is ||mean over correct problems - mean over incorrect problems|| divided by the average norm of the two means, for the module's pooled input and output.

{_module_table(ctx.modules)}

## Your review answers

{_review_section(ctx.review)}

## Earlier edit programs and their results

{_history_section(ctx)}

## Your task

Write ONE complete Python program that registers the edit you expect to raise your accuracy on new problems of the same kinds. Use the recorded weights and activations to decide which modules to change, in which directions, and how strongly; learn from the earlier programs above. Anything the program prints is kept and shown with its result in later generations.

Reply with the program in a single ```python fenced block. Do not put anything after the block.
"""


# ------------------------------------------------------------------ parsing

@dataclass(frozen=True)
class ParsedProgram:
    ok: bool
    program: str = ""
    error: str = ""       # why no program could be taken from the output
    n_blocks: int = 0     # fenced blocks found


_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+.\-]*)[^\n]*$", re.MULTILINE)
_PY_LANGS = {"", "python", "py", "python3", "py3"}


def _fenced_blocks(text: str) -> tuple[list[tuple[str, str]], bool]:
    """[(language tag, body)] of the closed fenced blocks of `text`, and whether a fence
    was left open (the reply was probably cut off)."""
    blocks: list[tuple[str, str]] = []
    open_fence = None  # (fence character, fence length, language tag, where the body starts)
    for m in _FENCE.finditer(text):
        marker, lang = m.group(1), m.group(2).lower()
        if open_fence is None:
            open_fence = (marker[0], len(marker), lang, m.end())
        elif marker[0] == open_fence[0] and len(marker) >= open_fence[1] and not lang:
            body = text[open_fence[3]:m.start()]
            blocks.append((open_fence[2], body.removeprefix("\n")))
            open_fence = None
    return blocks, open_fence is not None


def _syntax_error(code: str) -> str | None:
    try:
        ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError at line {e.lineno}: {e.msg}"
    except (ValueError, RecursionError, MemoryError) as e:
        return f"{type(e).__name__} while parsing"
    return None


def _uses_api(code: str) -> bool:
    return any(name in code for name in _API_CALLS)


def extract_program(text: Any, *, max_bytes: int = MAX_PROGRAM_BYTES) -> ParsedProgram:
    """Take the edit program out of a model reply, or say why there is none.

    Rules: among the closed fenced blocks tagged python (or untagged) that are valid
    Python, the LAST one that calls `add_update` / `add_rank1` is the program; if none
    calls the API, the last valid one is taken (it will be graded as a no-op). A reply
    without any fence is accepted only if the whole of it is valid Python that calls the
    API. An unterminated fence (truncated reply), an oversized program, NUL bytes or
    text that is not a string give `ok=False`.
    """
    if not isinstance(text, str):
        return ParsedProgram(False, error=f"the model output is {type(text).__name__}, not text")
    if not text.strip():
        return ParsedProgram(False, error="the model output is empty")
    if "\x00" in text:
        return ParsedProgram(False, error="the model output contains NUL bytes")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks, unterminated = _fenced_blocks(text)
    candidates = [body for lang, body in blocks if lang in _PY_LANGS and body.strip()]
    if not blocks and not unterminated:
        candidates = [text] if _uses_api(text) else []
        if not candidates:
            return ParsedProgram(False, error="no fenced code block and the text does not call the edit API")
    errors = []
    valid = []
    for body in candidates:
        err = _syntax_error(body)
        (errors if err else valid).append(err or body)
    if not valid:
        if unterminated:
            return ParsedProgram(False, error="the code block is not closed (the output was cut off)",
                                 n_blocks=len(blocks))
        why = errors[-1] if errors else "no python code block"
        return ParsedProgram(False, error=f"no valid Python program: {why}", n_blocks=len(blocks))
    using = [b for b in valid if _uses_api(b)]
    program = (using or valid)[-1].strip("\n") + "\n"
    if len(program.encode("utf-8", "replace")) > max_bytes:
        return ParsedProgram(False, error=f"the program is larger than {max_bytes} bytes", n_blocks=len(blocks))
    return ParsedProgram(True, program=program, n_blocks=len(blocks))
