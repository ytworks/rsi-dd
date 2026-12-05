"""Questions about a simulated world that must be answered through tool calls (docs/PLAN.md §4.3).

The simulator is ``rsi.verify.toolsim``: a file tree, a key-value store, a calculator and a
document search, all generated from seeds. The model proposes a question together with a
reference tool program

    def solve(tools):
        rows = tools.read_file("/inventory/north.csv").splitlines()[1:]
        return sum(int(r.split(",")[1]) for r in rows)

and the true answer is what that program returns when it is executed against the world. The
proposer is shown only the *outline* of the world (paths, key names, document titles); values
exist only behind the tools.

How the program is run (``run_tool_program``): inside the sandbox a trusted parent process
forks the program into a child, and only afterwards reads the world's seeds from its stdin and
builds the world. The child holds nothing but two pipes to the parent, which serves the tool
calls. A program therefore cannot read the world directly; every piece of information it uses
went through a tool call that is in the trace.

A proposal becomes a task only if

- the program passes the static policy (allow-listed imports, no private attributes, ...),
- it returns an integer, a short text or a short list of those (no booleans: a coin flip
  would pass half the time),
- every tool call it made succeeded and it made at least ``min_calls`` of them,
- the answer changes in at least one sibling world (same structure, other values): a program
  that returns a constant, or something the outline already shows, is rejected.

``attempt`` runs the function-calling loop: the model is offered ``toolsim.TOOL_SPECS``, each
tool call is executed by the simulator in this process (no model-written code runs), at most
``config.max_tool_calls`` calls are executed and the turns share ``config.max_tokens``. A call
the simulator rejects (malformed, or beyond the budget) ends the episode without an answer, so
an answer that verifies always comes from a clean trace; ``Attempt.tool_calls`` records every call.

What the model sees at every turn is the episode so far as ONE conversation, the one the training
records render (``rsi.train.data``: SFT examples, OPSD and GRPO rollouts): the tools are declared
on every request (also once the call budget is spent: a call beyond it is rejected), and every
earlier model turn goes back with its reasoning, its text and its calls as the server returned
them (``turn_message``). Both renderers of the model keep an earlier assistant turn's reasoning
when the request carries it (the chat template renders ``reasoning_content``; vLLM's native
Inkling renderer takes it as ``reasoning``), so turn k's input is exactly the prefix of the
episode's training sequence before turn k. Each trace record carries ``turn_sha256``, the digest
(``turn_digest``) of its turn's message as it was sent back: who rebuilds the episode from the
stored requests checks it, and leaves out an episode whose model saw other inputs (one recorded
before turns were sent back with their reasoning has no digest).

Verification is an exact match of the final answer with the reference program's result; when a
trace is supplied (``verify(..., tool_calls=...)`` or ``verify_attempt``) a rejected call fails it.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from rsi.curriculum import azr_tasks
from rsi.curriculum.families.base import (
    Built,
    Candidate,
    ProposalContext,
    ProposalFamily,
    Reject,
    difficulty_word,
    fenced_blocks,
    final_answer,
    make_verdict,
    scale,
)
from rsi.curriculum.proposer import normalized_source
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import (
    Attempt,
    InferenceConfig,
    Role,
    Task,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.verify import _canon, toolsim
from rsi.verify.sandbox import DEFAULT_LIMITS, SandboxLimits, run_python
from rsi.verify.static import SAFE_MODULES, StaticPolicy, static_check

KIND = "tool_use"
TYPE = "tool_use.answer"
VERIFIER_ID = "tool_use.answer"
VERSION = "1.0.0"
ENTRY_POINT = "solve"

MAX_QUESTION_CHARS = 600
MIN_QUESTION_CHARS = 15
MAX_ANSWER_TEXT = 200
MAX_ANSWER_ITEMS = 20
MIN_TURN_TOKENS = 16
MAX_TOOL_CONTENT_CHARS = 8_000

PROGRAM_POLICY = StaticPolicy(max_chars=4_000, max_lines=150, max_nodes=2_500, allowed_modules=SAFE_MODULES,
                              definitions_only=True, forbid_private_attrs=True, required_functions=(ENTRY_POINT,))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


# --- running a reference program in the sandbox ------------------------------

_PROGRAM_MAIN = r'''
class ToolError(Exception):
    """Raised inside a tool program when a tool call fails."""


def _read_line(fd):
    import os
    out = bytearray()
    while True:
        b = os.read(fd, 1)
        if not b or b == b"\n":
            return bytes(out)
        out += b
        if len(out) > 1 << 20:
            raise ValueError("line too long")


def _make_tools(send, recv):
    def call(name, arguments):
        send({"t": "call", "tool": name, "arguments": arguments})
        reply = recv()
        if reply["status"] != "ok":
            raise ToolError(reply["error"])
        return reply["value"]

    class Tools:
        __slots__ = ()

        def list_dir(self, path):
            return call("list_dir", {"path": path})

        def read_file(self, path):
            return call("read_file", {"path": path})

        def kv_keys(self, prefix=""):
            return call("kv_keys", {"prefix": prefix})

        def kv_get(self, key):
            return call("kv_get", {"key": key})

        def calc(self, expression):
            return call("calc", {"expression": expression})

        def search(self, query, limit=3):
            return call("search", {"query": query, "limit": limit})

    return Tools()


def _child(src, entry, to_parent, from_parent):
    import json, os

    def send(msg):
        view = memoryview((json.dumps(msg) + "\n").encode())
        while len(view):
            view = view[os.write(to_parent, view):]

    def recv():
        line = _read_line(from_parent)
        if not line:
            raise ToolError("simulator closed")
        return json.loads(line)

    ns = {"__name__": "program", "ToolError": ToolError}
    try:
        exec(compile(src, "program.py", "exec"), ns)
        fn = ns[entry]
    except BaseException as e:
        out = {"status": "load_error", "error": str(type(e).__name__)[:80]}
    else:
        try:
            out = {"status": "ok", "value": encode(fn(_make_tools(send, recv)))}
        except BaseException as e:
            out = {"status": "runtime_error", "error": str(type(e).__name__)[:80]}
    send({"t": "result", "out": out})


def _main():
    import json, os, select, signal, sys, time
    nonce, entry = sys.argv[1], sys.argv[2]
    n_runs, max_calls, per_s = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    sys.argv = sys.argv[:1]
    signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    out_fd = os.dup(1)
    os.dup2(os.open("/dev/null", os.O_WRONLY), 1)
    sys.stdout = open("/dev/null", "w")
    with open("/sandbox/program.py") as f:
        src = f.read()
    report = []
    for _ in range(n_runs):
        if report and report[0]["status"] != "ok":      # the first world is the task's: without it nothing counts
            report.append({"status": "skipped", "out": None, "trace": []})
            continue
        c2p_r, c2p_w = os.pipe()
        p2c_r, p2c_w = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(0)          # the seeds of this run are still unread on stdin
                os.close(out_fd)
                os.close(c2p_r)
                os.close(p2c_w)
                _child(src, entry, c2p_w, p2c_r)
            except BaseException:
                pass
            finally:
                os._exit(0)
        os.close(c2p_w)
        os.close(p2c_r)
        # Only now, with the program already running elsewhere, learn which world this run uses.
        seeds = json.loads(_read_line(0))
        sim = ToolSim(World(seeds["seed"], seeds["value_seed"]))
        deadline = time.monotonic() + per_s
        buf, status, result, n_calls = b"", None, None, 0
        while status is None and result is None:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([c2p_r], [], [], left)[0]:
                status = "timeout"
                break
            block = os.read(c2p_r, 1 << 16)
            if not block:
                status = "crash"
                break
            buf += block
            if len(buf) > 1 << 20:
                status = "crash"
                break
            while b"\n" in buf and status is None and result is None:
                line, buf = buf.split(b"\n", 1)
                try:
                    msg = json.loads(line)
                    kind = msg.get("t")
                except (ValueError, AttributeError):
                    status = "crash"
                    break
                if kind == "result":
                    result = msg.get("out")
                elif kind == "call":
                    n_calls += 1
                    if n_calls > max_calls:
                        sim.trace.append((str(msg.get("tool"))[:40], "rejected"))
                        res = ToolResult("rejected", error="too many tool calls")
                    else:
                        res = sim.call(msg.get("tool"), msg.get("arguments"))
                    reply = {"status": res.status, "value": res.value, "error": res.error}
                    try:
                        os.write(p2c_w, (json.dumps(reply) + "\n").encode())
                    except OSError:
                        status = "crash"
                else:
                    status = "crash"
        os.close(c2p_r)
        os.close(p2c_w)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)
        ok = status is None and isinstance(result, dict)
        report.append({"status": "ok" if ok else (status or "crash"), "out": result if ok else None,
                       "trace": [[str(n)[:40], s] for n, s in sim.trace]})
    os.write(out_fd, (nonce + json.dumps(report) + "\n").encode())


_main()
'''
_PROGRAM_HARNESS = inspect.getsource(_canon) + "\n" + inspect.getsource(toolsim) + _PROGRAM_MAIN
_RUN_STATUSES = ("ok", "load_error", "runtime_error", "timeout", "crash", "skipped")


@dataclass(frozen=True)
class ToolRun:
    status: str                                  # ok | load_error | runtime_error | timeout | crash | skipped
    value: Any = None                            # canonical encoding of the returned value when ok
    trace: tuple[tuple[str, str], ...] = ()      # (tool name, ok | error | rejected) per call
    error: str = ""

    @property
    def clean(self) -> bool:
        return self.status == "ok" and all(s == "ok" for _, s in self.trace)


@dataclass(frozen=True)
class ToolBatch:
    flags: tuple[str, ...]                       # non-empty: the sandbox run itself failed
    runs: tuple[ToolRun, ...] = ()


def run_tool_program(program: str, worlds: Sequence[tuple[int, int]], *, entry_point: str = ENTRY_POINT,
                     max_calls: int = 40, per_run_s: float = 3.0,
                     limits: SandboxLimits = DEFAULT_LIMITS) -> ToolBatch:
    """Run ``entry_point(tools)`` of ``program`` once per ``(seed, value_seed)`` world, in the sandbox.

    Each run happens in a fresh child process that is forked before the parent learns the
    world's seeds, so the program can reach the world only through tool calls. The first world
    is the one that matters: if the run on it does not end normally, the others are ``skipped``.
    ``SandboxUnavailable`` propagates.
    """
    if not entry_point.isidentifier():
        raise ValueError(f"entry_point must be an identifier: {entry_point!r}")
    if not worlds:
        return ToolBatch(())
    nonce = secrets.token_hex(16)
    stdin = "".join(json.dumps({"seed": int(s), "value_seed": int(v)}) + "\n" for s, v in worlds).encode()
    res = run_python(
        _PROGRAM_HARNESS,
        limits=replace(limits, wall_s=max(limits.wall_s, len(worlds) * per_run_s + 5.0)),
        files={"program.py": program},
        argv=[nonce, entry_point, str(len(worlds)), str(max_calls), repr(float(per_run_s))],
        stdin=stdin,
    )
    flags: list[str] = []
    if res.timed_out:
        flags.append("timeout")
    if res.killed_by:
        flags.append(f"killed:{res.killed_by}")
    if res.exit_status != 0:
        flags.append("sandbox_crash")
    if flags:
        return ToolBatch(tuple(flags))
    lines = [ln for ln in res.stdout.split("\n") if ln.startswith(nonce)]
    report: Any = None
    if len(lines) == 1 and not res.truncated:
        try:
            report = json.loads(lines[0][len(nonce):])
        except ValueError:
            report = None
    if not isinstance(report, list) or len(report) != len(worlds):
        return ToolBatch(("protocol_violation",))
    runs = []
    for rec in report:
        try:
            trace = tuple((str(n), str(s)) for n, s in rec["trace"])
            out, status = rec["out"], rec["status"]
        except (TypeError, KeyError, ValueError):
            return ToolBatch(("protocol_violation",))
        if status != "ok" or not isinstance(out, dict):
            runs.append(ToolRun(status if status in _RUN_STATUSES and status != "ok" else "crash", trace=trace))
        elif out.get("status") == "ok" and "value" in out:
            runs.append(ToolRun("ok", out["value"], trace))
        elif out.get("status") in ("load_error", "runtime_error"):
            runs.append(ToolRun(out["status"], trace=trace, error=str(out.get("error", ""))[:80]))
        else:
            runs.append(ToolRun("crash", trace=trace))
    return ToolBatch((), tuple(runs))


# --- answers -----------------------------------------------------------------

def answer_type(value: Any) -> str | None:
    """"int", "str" or "list" if ``value`` is an acceptable answer, else None."""
    def scalar(x: Any) -> bool:
        if type(x) is int:
            return abs(x) < 10 ** 30
        return type(x) is str and 0 < len(x) <= MAX_ANSWER_TEXT and x == x.strip() and "\n" not in x

    if scalar(value):
        return "int" if type(value) is int else "str"
    if type(value) in (list, tuple) and 0 < len(value) <= MAX_ANSWER_ITEMS and all(scalar(x) for x in value):
        return "list"
    return None


_INT = re.compile(r"^[-+]?\d{1,40}$")


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'`":
        s = s[1:-1].strip()
    return s


def parse_answer(text: str, kind: str) -> tuple[bool, Any]:
    """``(True, value)`` if ``text`` is an answer of the given type (``int`` / ``str`` / ``list``)."""
    s = text.strip()
    if kind == "int":
        s = _unquote(s)
        if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+", s):       # 1,234,567
            s = s.replace(",", "")
        return (True, int(s)) if _INT.match(s) else (False, None)
    if kind == "str":
        s = _unquote(s)
        return (True, s) if s else (False, None)
    if len(s) > 20_000:
        return False, None
    try:
        value = json.loads(s)
    except (ValueError, RecursionError):
        ok, value = azr_tasks.parse_literal(s)
        if not ok:
            return False, None
    if type(value) not in (list, tuple):
        return False, None
    items = [x.strip() if type(x) is str else x for x in value]
    if any(type(x) not in (int, str) for x in items):
        return False, None
    return True, items


_FORMAT_HINT = {
    "int": "an integer",
    "str": "the exact text, without quotes",
    "list": 'a JSON list in the right order, such as ["a", "b"] or [1, 2]',
}


def task_prompt(question: str, kind: str) -> str:
    return (
        "You can call tools that operate on a small simulated environment: a read-only file tree (`list_dir`, "
        "`read_file`), a key-value store (`kv_keys`, `kv_get`), a calculator (`calc`) and a search over the "
        "documents in /docs (`search`). The file /README.txt describes the layout. Use the tools to look up "
        "everything you need; do not guess values.\n\n"
        f"Question: {question.strip()}\n\n"
        "When you know the answer, reply without calling a tool and put it on the last line in the form "
        f"`Answer: <value>` ({_FORMAT_HINT[kind]})."
    )


# --- proposals ---------------------------------------------------------------

@dataclass(frozen=True)
class ParsedToolProposal:
    question: str
    program: str


_HEADER = re.compile(r"^\s{0,3}#{1,6}\s*\**\s*([A-Za-z ]+?)\s*\**\s*:?\s*$")
_QUESTION_INLINE = re.compile(r"^[#*\s>-]*question[*\s]*:[*\s]*(.+)$", re.IGNORECASE)


def parse_proposal(text: str, entry_point: str = ENTRY_POINT) -> ParsedToolProposal | str:
    """Parse a proposal, or return the reason it cannot be used."""
    program = next((code for _, code in fenced_blocks(text) if azr_tasks.defines_function(code, entry_point)), None)
    if program is None:
        if "```" in text and not fenced_blocks(text):
            return "unclosed_code_block"
        return "no_program"
    lines = text.replace(program, "\n", 1).splitlines()
    question: list[str] = []
    capture = False
    for raw in lines:
        m = _QUESTION_INLINE.match(raw)
        if m:
            question, capture = [m.group(1).strip()], True
            continue
        h = _HEADER.match(raw)
        if h:
            capture = h.group(1).strip().lower() == "question"
            if capture:
                question = []
            continue
        if raw.strip().startswith("```"):
            capture = False
            continue
        if capture and raw.strip():
            question.append(raw.strip())
    q = " ".join(" ".join(question).split()).strip("*_` ")
    if len(q) < MIN_QUESTION_CHARS:
        return "no_question"
    return ParsedToolProposal(q[:MAX_QUESTION_CHARS], program.strip("\n") + "\n")


_API = (
    "tools.list_dir(path) -> list of names in a directory (directories end with '/')\n"
    "tools.read_file(path) -> text of a file\n"
    "tools.kv_keys(prefix='') -> list of keys of the key-value store\n"
    "tools.kv_get(key) -> text stored under a key\n"
    "tools.calc(expression) -> number; arithmetic on numbers only (+ - * / // % **, abs, min, max, round)\n"
    "tools.search(query, limit=3) -> list of {'path', 'title', 'score'} for the documents under /docs"
)


def build_prompt(outline: str, *, difficulty: float, capability_hint: str = "", examples: Sequence[Any] = (),
                 min_calls: int = 2, entry_point: str = ENTRY_POINT) -> str:
    parts = [
        "You are writing tool-use exercises for yourself. A solver will get a question and a set of tools, and "
        "must find the answer by calling the tools several times. You write the question and a reference program "
        "that computes the answer with the same tools; the program is run to obtain the true answer.\n\n"
        "The tools work on the simulated environment outlined below. You see only its structure: every "
        "quantity, price, city, supplier, role, year and all document texts are hidden and can be learnt only "
        "through tool calls.\n\n"
        f"{outline}\n\n"
        "Inside the program the tools are methods of the argument `tools`:\n"
        f"{_API}\n"
        "A failing call raises `ToolError`.\n\n"
        "Rules:\n"
        f"- The program defines `{entry_point}(tools)` and returns the answer: an integer, a short text, or a list "
        "of integers / texts. No booleans, no floats (round or format them), no None.\n"
        f"- It must make at least {min_calls} tool calls, all of which succeed, and the answer must depend on the "
        "hidden values, not only on names shown above.\n"
        "- It must be deterministic. Allowed imports: math, itertools, functools, collections, re, string, json. "
        "No files, no network, no printing; do not touch anything of `tools` other than the six methods.\n"
        "- The question must be self-contained, have exactly one correct answer, and say in which form to give "
        "it when that is not obvious (unit, rounding, order of a list).\n"
        "- The question must ask for exactly what the program computes, and differ in idea from the examples.\n\n"
        f"Target difficulty: {difficulty:.2f} on a scale from 0 to 1 ({difficulty_word(difficulty)}): harder "
        "questions combine more sources (several files, the key-value store, a document found by search) and "
        "more steps (filtering, joining, aggregating, a final calculation).",
    ]
    if capability_hint.strip():
        parts.append(f"\nWhat is known about the solver: {capability_hint.strip()}")
    shown = [e for e in examples if isinstance(e, dict) and e.get("question")]
    if shown:
        parts.append("\n\nQuestions that already exist (do not repeat their idea):")
        for e in shown:
            parts.append(f"\n- {e['question'][:300]}")
    parts.append(
        "\n\nReply in exactly this format and nothing after it:\n"
        "### Question\n"
        "The question, in one to three sentences.\n"
        "### Program\n"
        f"```python\ndef {entry_point}(tools):\n    ...\n    return answer\n```"
    )
    return "".join(parts)


def world_seed(call_seed: int) -> int:
    return derive_seed(call_seed, "tool-world")


# --- what a turn puts into the conversation -----------------------------------

def turn_message(text: str | None, reasoning: str | None, tool_calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The assistant message of a model turn that called tools, as the loop sends it back with every
    later request of the episode: its text, its reasoning when the server returned one, and its
    calls as the server returned them (OpenAI format)."""
    msg: dict[str, Any] = {"role": "assistant", "content": text or ""}
    if reasoning:
        msg["reasoning_content"] = reasoning
    msg["tool_calls"] = [dict(c) for c in tool_calls]
    return msg


def _call_parts(call: Any) -> dict[str, Any]:
    fn = call.get("function") if isinstance(call, Mapping) else None
    fn = fn if isinstance(fn, Mapping) else {}
    args = fn.get("arguments")
    if isinstance(args, str):  # the wire format: the JSON text of an object; the renderers parse it
        try:
            args = json.loads(args) if args.strip() else {}
        except (ValueError, RecursionError):
            pass  # rendered by nobody; kept as the text it is
    return {"id": (call.get("id") if isinstance(call, Mapping) else None) or "", "name": fn.get("name"),
            "arguments": {} if args is None else args}


def turn_digest(message: Mapping[str, Any]) -> str:
    """Digest of what the renderers use of an assistant turn: its text, its reasoning and, per
    call, its id, name and arguments (the JSON text of the arguments and the object it encodes
    are the same). `turn_message(...)` of a turn and the same turn rebuilt from its stored parts
    have the same digest exactly when they render alike."""
    return _sha(json.dumps({"content": message.get("content") or "", "reasoning": message.get("reasoning_content") or "",
                            "calls": [_call_parts(c) for c in message.get("tool_calls") or ()]},
                           sort_keys=True, ensure_ascii=False, separators=(",", ":")))


async def _request(client: Any, **kw: Any) -> tuple[Attempt, str]:
    """One request of the loop: (its attempt, the reasoning the server returned with it). A client
    without `complete_full` does not report reasoning ("")."""
    full = getattr(client, "complete_full", None)
    if full is None:
        return await client.complete(**kw), ""
    got = await full(**kw)
    return got.attempt, got.reasoning or ""


# --- the family --------------------------------------------------------------

class ToolUseFamily(ProposalFamily):
    name = "tool_use"
    domain = "tool_use"
    kinds = (KIND,)
    flag_text: ClassVar[Mapping[str, str]] = {
        "rejected_tool_call": "A tool call was not valid (unknown tool, or missing, unknown or wrongly typed "
                              "arguments). Call only the listed tools with exactly their parameters.",
        "no_answer": "No final answer was found. Finish with a reply that calls no tool and ends with "
                     "`Answer: <value>`.",
        "parse_error": "The final answer is not in the required form.",
    }

    def __init__(self, *, min_calls: int = 2, max_min_calls: int = 5, n_siblings: int = 3,
                 max_program_calls: int = 40, per_run_s: float = 3.0, limits: SandboxLimits = DEFAULT_LIMITS,
                 stop_on_rejected_call: bool = True):
        self.min_calls = min_calls
        self.max_min_calls = max_min_calls
        self.n_siblings = n_siblings
        self.max_program_calls = max_program_calls
        self.per_run_s = per_run_s
        self.limits = limits
        self.stop_on_rejected_call = stop_on_rejected_call

    def required_calls(self, difficulty: float) -> int:
        return scale(difficulty, self.min_calls, self.max_min_calls)

    # -- proposal ------------------------------------------------------------
    def build_prompt(self, *, difficulty: float, capability_hint: str, examples: Sequence[Any],
                     call_seed: int) -> str:
        outline = toolsim.World(world_seed(call_seed)).outline()
        return build_prompt(outline, difficulty=difficulty, capability_hint=capability_hint, examples=examples,
                            min_calls=self.required_calls(difficulty))

    def parse(self, text: str, *, call_seed: int) -> Candidate | str:
        parsed = parse_proposal(text)
        if isinstance(parsed, str):
            return parsed
        norm = normalized_source(parsed.program)
        if norm is None:
            return "no_program"
        return Candidate(norm, parsed)

    def build(self, cand: Candidate, ctx: ProposalContext) -> Built | Reject:
        p: ParsedToolProposal = cand.payload
        flags = static_check(p.program, PROGRAM_POLICY)
        if flags:
            return Reject("invalid:" + flags[0].split(":")[0], flags)
        seed = world_seed(ctx.seed)
        worlds = [(seed, seed)] + [(seed, derive_seed(seed, "sibling", j)) for j in range(self.n_siblings)]
        batch = run_tool_program(p.program, worlds, max_calls=self.max_program_calls, per_run_s=self.per_run_s,
                                 limits=self.limits)
        if batch.flags:
            return Reject("invalid:" + batch.flags[0].split(":")[0], batch.flags)
        main, siblings = batch.runs[0], batch.runs[1:]
        calls = tuple(f"{n}:{s}" for n, s in main.trace)
        if main.status != "ok":
            return Reject(f"invalid:{main.status}", ((main.error,) if main.error else ()) + calls)
        if not main.clean:
            return Reject("invalid:tool_call_failed", calls)
        need = self.required_calls(ctx.difficulty)
        if len(main.trace) < need:
            return Reject("invalid:too_few_tool_calls", (f"calls={len(main.trace)}", f"required={need}"))
        if _canon.has_opaque(main.value):
            return Reject("invalid:answer_type")
        value = _canon.decode(main.value)
        kind = answer_type(value)
        if kind is None:
            return Reject("invalid:answer_type", (type(value).__name__,))
        if not any(s.clean and not _canon.equal(s.value, main.value) for s in siblings):
            return Reject("invalid:answer_independent_of_world",
                          (f"siblings_ok={sum(s.clean for s in siblings)}",))
        expected = list(value) if kind == "list" else value
        spec = {
            "type": TYPE, "version": VERSION, "world": {"seed": seed, "value_seed": seed,
                                                        "generator": toolsim.VERSION},
            "answer_type": kind, "expected": expected, "reference_program": p.program,
            "reference_calls": [n for n, _ in main.trace],
        }
        task = Task(
            task_id="tool-" + content_hash({"kind": KIND, "spec": spec}), gen=ctx.gen, domain=self.domain, kind=KIND,
            prompt=task_prompt(p.question, kind), verifier_spec=spec, proposer_ckpt=ctx.ckpt, seed=ctx.seed,
            novelty=ctx.novelty, est_difficulty=ctx.difficulty,
        )
        return Built([task], {"question": p.question}, (f"calls={len(main.trace)}",))

    # -- attempts ------------------------------------------------------------
    async def attempt(self, client: Any, task: Task, *, config: InferenceConfig, seed: int, ckpt: str,
                      role: Role = Role.student, level: int = 0,
                      messages: list[dict] | None = None) -> Attempt:
        """One episode of the function-calling loop, returned as a single ``Attempt``.

        Every model turn is a ``client.complete`` (``client.complete_full`` when the client has it:
        the turn's reasoning goes back with it) with ``task_id = "<task id>/turn<k>"`` and a seed
        derived from ``seed``, so the turns have their own deterministic attempt ids. Every request
        declares the tools when ``config.max_tool_calls > 0`` (none otherwise), and carries the
        conversation so far: ``messages`` (default: the task prompt), then per earlier turn its
        ``turn_message`` and its tool results. The returned attempt has the id
        ``client.complete(task_id=task.task_id, ...)`` would have; its ``text`` is the final reply
        ("" if the episode ended without one), ``out_tokens`` the sum over the turns (they share
        ``config.max_tokens``), and ``tool_calls`` one record per executed call:
        ``{"turn", "attempt_id", "id", "name", "arguments", "status", "content", "turn_sha256"}``
        (``turn_sha256``: ``turn_digest`` of the turn's message as it was sent back).
        """
        spec = self._spec(task, TYPE)
        if spec["world"].get("generator") != toolsim.VERSION:
            raise ValueError(f"task {task.task_id} was made for tool simulator {spec['world'].get('generator')!r}, "
                             f"this is {toolsim.VERSION!r}")
        sim = toolsim.ToolSim(toolsim.World(spec["world"]["seed"], spec["world"]["value_seed"]))
        convo: list[dict] = [dict(m) for m in messages] if messages is not None \
            else [{"role": "user", "content": task.prompt}]
        trace: list[dict[str, Any]] = []
        used = n_api = 0
        wall = gpu = 0.0
        text = ""
        calls_left = config.max_tool_calls
        # declared on every turn, as the training records declare them: the declaration opens the
        # conversation, so a request without it would not be a prefix of the episode's sequence
        offered = toolsim.TOOL_SPECS if config.max_tool_calls > 0 else None
        for turn in range(config.max_tool_calls + 1):
            remaining = config.max_tokens - used
            if remaining < min(MIN_TURN_TOKENS, config.max_tokens):
                break
            turn_cfg = config if remaining == config.max_tokens else \
                InferenceConfig(**{**config.model_dump(), "max_tokens": remaining})
            att, reasoning = await _request(
                client, task_id=f"{task.task_id}/turn{turn}", prompt=task.prompt, config=turn_cfg,
                seed=derive_seed(seed, task.task_id, "turn", turn), role=role, level=level, ckpt=ckpt,
                messages=convo, tools=offered)
            n_api += att.n_api_calls
            used += att.out_tokens
            wall += att.wall_s
            gpu += att.gpu_s
            if not att.tool_calls:
                text = att.text
                break
            sent = turn_message(att.text, reasoning, att.tool_calls)
            digest = turn_digest(sent)
            convo = convo + [sent]
            stop = False
            for raw in att.tool_calls:
                call_id, name, arguments, problem = toolsim.parse_openai_call(raw)
                if calls_left <= 0:
                    result = toolsim.ToolResult("rejected", error="no tool calls left")
                elif problem:
                    result = toolsim.ToolResult("rejected", error=problem)
                else:
                    result = sim.call(name, arguments)
                calls_left -= 1
                content = result.content()
                if len(content) > MAX_TOOL_CONTENT_CHARS:
                    content = json.dumps({"error": "the result is too long to show"})
                raw_args = raw.get("function", {}).get("arguments") if isinstance(raw, dict) \
                    and isinstance(raw.get("function"), dict) else None
                trace.append({"turn": turn, "attempt_id": att.attempt_id, "id": call_id, "name": name,
                              "arguments": raw_args if isinstance(raw_args, (str, dict)) else None,
                              "status": result.status, "content": content, "turn_sha256": digest})
                convo.append({"role": "tool", "tool_call_id": call_id, "content": content})
                stop = stop or result.status == "rejected"
            if stop and self.stop_on_rejected_call:
                break
        return Attempt(
            attempt_id=attempt_id_for(task_id=task.task_id, ckpt=ckpt, role=role, config=config, level=level,
                                      seed=seed),
            task_id=task.task_id, ckpt=ckpt, role=role, config=config, level=level, text=text,
            tool_calls=tuple(trace), n_api_calls=n_api, out_tokens=min(used, config.max_tokens), wall_s=wall,
            gpu_s=gpu, seed=seed,
        )

    # -- verification --------------------------------------------------------
    def verify(self, task: Task, attempt_text: str, *, attempt_id: str = "",
               tool_calls: Sequence[dict[str, Any]] | None = None) -> Verdict:
        """Exact match of the final answer. With ``tool_calls`` (the trace of ``attempt``) a rejected
        call fails the attempt whatever the answer is."""
        spec = self._spec(task, TYPE)
        kind = spec["answer_type"]
        line = final_answer(attempt_text)
        evidence: dict[str, Any] = {"expected": content_hash(spec["expected"]), "answer": line}
        flags: list[str] = []
        if tool_calls is not None:
            statuses = [str(c.get("status")) for c in tool_calls]
            evidence["trace"] = statuses
            if "rejected" in statuses:
                flags.append("rejected_tool_call")
        if line is None:
            return make_verdict(attempt_id, VERIFIER_ID, VERSION, False, evidence, [*flags, "no_answer"])
        ok, value = parse_answer(line, kind)
        if not ok:
            return make_verdict(attempt_id, VERIFIER_ID, VERSION, False, evidence, [*flags, "parse_error"])
        if value != spec["expected"] or type(value) is not type(spec["expected"]):
            flags.append("wrong_answer")
        return make_verdict(attempt_id, VERIFIER_ID, VERSION, not flags, evidence, flags)

    def verify_attempt(self, task: Task, attempt: Attempt) -> Verdict:
        return self.verify(task, attempt.text, attempt_id=attempt.attempt_id, tool_calls=attempt.tool_calls)
