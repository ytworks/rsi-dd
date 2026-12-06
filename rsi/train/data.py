"""Training data for LoRA training: record formats, prompt rendering, tokenisation
and batching. Pure Python (no torch, no tokenizer library), so it imports and is
tested in the dev image.

Rendering reproduces the chat template that vLLM serves
(`thinkingmachines/Inkling-2-Mini/chat_template.jinja`) for text conversations,
with or without tools:

    <|message_system|>tool_declare<|content_xml|>[TOOL SPECS AS JSON]<|end_message|>   (with tools)
    <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>
    <|message_user|><|content_text|>QUESTION<|end_message|>
    <|message_model|><|content_thinking|>REASONING<|end_message|>      (optional)
    <|message_model|><|content_text|>ANSWER<|end_message|>
    <|content_model_end_sampling|>

and, for a turn in which the model calls tools, and the results it gets back:

    <|message_model|><|content_thinking|>REASONING<|end_message|>      (optional)
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>   (per call)
    <|content_model_end_sampling|>
    <|message_tool|>NAME<|content_text|>RESULT<|end_message|>          (per call)

(no newlines between the pieces). The served template has NO generation prompt:
the prompt ends after the last `<|end_message|>` and the model itself emits
`<|message_model|>` first. A model turn — everything from that
`<|message_model|>` to `<|content_model_end_sampling|>` inclusive — is what the
loss is computed on: the last turn of an example; with `train_turns: "all"`
every earlier assistant turn too (the tool-call turns of a verified episode);
with `train_turns: "episode"` the assistant turns after the last user message
(the episode that ends in the answer, and not an earlier answer it revises).
Tool declarations, tool results and everything else the model did not write are
never in the loss. `check_against_template` compares this renderer with the real
template; the trainers call it before training.

A rollout of a function-calling episode (`Rollout.turns`) is one sequence on
each side: the prompt, every model turn with the tool results after it, and the
final reply. Student and teacher see the same tools and the same turns; only
the prompt differs (the teacher's carries the privileged context). On the
student's side this is what the model saw while sampling: the tool-use family's
loop declares the tools on every request and sends every earlier turn back with
its reasoning (`rsi.curriculum.families.tool_use.turn_message`), so the input of
turn k is this sequence up to turn k, in an SFT example of an episode too. The loss
positions are the tokens of the model turns and of the final reply
(`EncodedRollout.student_pos` / `teacher_pos`); tool results are context.

Two renderers exist for this model: the Jinja template, and the native Inkling
renderer of vLLM that the replicas use (`vllm/renderers/inkling_encoding.py`).
They agree except in corners, and this module refuses to render what they would
spell differently (`RenderError`): a number in tool arguments or tool specs that
needs an exponent or does not fit 64 bits, and a tool result whose
`tool_call_id` does not name exactly one earlier call.

JSONL formats (one object per line):

SFT example
    {"id": "...", "messages": [{"role": "user", "content": "..."}],
     "answer": "...", "reasoning": "..." | null,
     "reasoning_effort": "low" | 0.2 | null, "weight": 1.0,
     "tools": [{"type": "function", "function": {...}}],   # optional: the tools that were offered
     "train_turns": "all"}                                 # optional: loss on every assistant turn
    `messages` may hold assistant turns with `reasoning_content` and `tool_calls`
    (OpenAI format; `arguments` as an object or as the JSON string of one) and
    `tool` results (`tool_call_id`, or `name`).

OPSD rollout
    {"id": "...", "messages": [...],            # what the student saw
     "teacher_messages": [...],                # same task plus privileged context
     "answer": "...", "reasoning": "..." | null, "complete": true,
     "output_token_ids": [...] | null,         # student's sampled tokens of the final turn, if kept
     "reasoning_effort": ..., "teacher_reasoning_effort": ... | null, "weight": 1.0,
     "tools": [...],                           # optional: the tools that were offered (both sides)
     "turns": [...]}                           # optional: the episode before the final reply (both sides)
    `turns` alternates assistant messages with `tool_calls` and the `tool` results of
    those calls, and ends with results. With turns, a rollout without `answer`,
    `reasoning` and `output_token_ids` is an episode that ended after its last tool
    results (no final reply). A rollout without the two optional fields is written
    as before they existed.
"""
from __future__ import annotations

import dataclasses

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

Encode = Callable[[str], list[int]]

IGNORE_INDEX = -100
PAD_TOKEN_ID = 199999  # <|endoftext|>
EOS_TOKEN_ID = 200006  # <|content_model_end_sampling|>

MESSAGE_MODEL = "<|message_model|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_INVOKE_TOOL = "<|content_invoke_tool_json|>"
TOOL_DECLARE = "<|message_system|>tool_declare<|content_xml|>"
END_MESSAGE = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ROLE_TOKEN = {
    "user": "<|message_user|>",
    "assistant": MESSAGE_MODEL,
    "system": "<|message_system|>",
    "tool": "<|message_tool|>",
}
# Same table as the chat template. vLLM only accepts the names.
EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7,
              "high": 0.9, "xhigh": 0.99, "max": 0.99}
DEFAULT_EFFORT = 0.9  # what the template uses when reasoning_effort is absent
# which model turns of an SFT example are in the loss besides the last one: none, every assistant
# message of `messages`, or those after the last user message
TRAIN_TURNS = ("last", "all", "episode")


class RenderError(ValueError):
    pass


# ---------------------------------------------------------------- rendering

def effort_value(effort: str | float | None) -> float:
    """Numeric effort the template would print for this `reasoning_effort`."""
    if effort is None:
        return DEFAULT_EFFORT
    if isinstance(effort, str):
        key = effort.strip()
        if key not in EFFORT_MAP:
            raise RenderError(f"Unknown reasoning_effort: {effort}")
        num = EFFORT_MAP[key]
    else:
        num = float(effort)
    if num < 0.0 or num > 0.99:
        raise RenderError("reasoning_effort must be in [0.0, 0.99]")
    return num


def served_effort_name(effort: float) -> str:
    """Name of the level the serving client sends for a numeric effort (nearest
    level, ties to the lower one). Mirrors `rsi.serve.client.effort_level`; use it
    to render training prompts for a float `InferenceConfig.reasoning_effort`."""
    levels = [(n, v) for n, v in EFFORT_MAP.items() if n != "max"]
    best = min(range(len(levels)), key=lambda i: (round(abs(levels[i][1] - effort), 9), i))
    return levels[best][0]


def render_effort(effort: str | float | None) -> str:
    num = effort_value(effort)
    return ROLE_TOKEN["system"] + CONTENT_TEXT + "Thinking effort level: " + (
        "0" if num == 0.0 else str(num)) + END_MESSAGE


# -- JSON as the template writes it

def _check_json(value: Any, what: str) -> None:
    """Refuse the JSON values that the chat template and the server's renderer spell differently
    (and what neither can write)."""
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        if not -(1 << 63) <= value < (1 << 64):
            raise RenderError(f"{what}: an integer outside the 64-bit range cannot be rendered faithfully")
    elif isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")) or "e" in repr(value):
            raise RenderError(f"{what}: the number {value!r} cannot be rendered faithfully "
                              "(the template and the server spell it differently)")
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise RenderError(f"{what}: JSON object keys must be strings")
            _check_json(v, what)
    elif isinstance(value, (list, tuple)):
        for v in value:
            _check_json(v, what)
    else:
        raise RenderError(f"{what}: {type(value).__name__} is not a JSON value")


def _tojson(value: Any, **kw: Any) -> str:
    """The template's `tojson` filter (transformers: `json.dumps(..., ensure_ascii=False)`)."""
    return json.dumps(value, ensure_ascii=False, **kw)


def render_tools(tools: Sequence[Mapping[str, Any]] | None) -> str:
    """The declaration of the offered tools, which goes in front of everything else ("" without tools)."""
    if not tools:
        return ""
    specs = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
            raise RenderError("a tool needs a 'function' object with a string 'name'")
        params = fn.get("parameters") or {}
        if not isinstance(params, Mapping):
            raise RenderError(f"tool {fn['name']}: 'parameters' must be an object")
        description = fn.get("description") or ""
        kind = tool.get("type") or "function"
        if not isinstance(description, str) or not isinstance(kind, str):
            raise RenderError(f"tool {fn['name']}: 'description' and 'type' must be strings")
        _check_json(params, f"tool {fn['name']}")
        specs.append({"description": description, "name": fn["name"], "parameters": params, "type": kind})
    return TOOL_DECLARE + _tojson(specs, sort_keys=True, separators=(",", ":")) + END_MESSAGE


def _call_function(tc: Any) -> Mapping[str, Any]:
    fn = tc.get("function") if isinstance(tc, Mapping) else None
    if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
        raise RenderError("tool call function name must be a string")
    return fn


def canonical_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Messages as the server hands them to the template. The arguments of a tool call arrive as
    a JSON string (the OpenAI wire format) and are rendered as the object they decode to: they
    are parsed here, absent or empty arguments become {}, an empty `tool_calls` list is
    dropped. The input is not modified."""
    out = []
    for m in messages:
        if not isinstance(m, Mapping):
            raise RenderError("a message must be an object")
        m = dict(m)
        if m.get("role") == "assistant" and "tool_calls" in m:
            calls = m.pop("tool_calls")
            if calls is not None and not isinstance(calls, (list, tuple)):
                raise RenderError("tool_calls must be a list")
            parsed = []
            for tc in calls or ():
                fn = dict(_call_function(tc))
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except (ValueError, RecursionError):
                        raise RenderError(f"tool call {fn['name']}: the arguments are not valid JSON") from None
                fn["arguments"] = args or {}
                if not isinstance(fn["arguments"], Mapping):
                    raise RenderError("tool call arguments must be an object")
                parsed.append({**tc, "function": fn})
            if parsed:
                m["tool_calls"] = parsed
        out.append(m)
    return out


def _tool_result_name(m: Mapping[str, Any], history: Sequence[Mapping[str, Any]], index: int) -> str:
    """Name in the header of a tool result that has no `name`: the function its `tool_call_id` was
    issued for, "" when no call has that id."""
    call_id = m.get("tool_call_id")
    if not call_id:
        return ""
    if not isinstance(call_id, str):
        raise RenderError("tool_call_id must be a string")
    found = [(i, _call_function(tc)["name"]) for i, prev in enumerate(history) if prev.get("role") == "assistant"
             for tc in prev.get("tool_calls") or () if isinstance(tc, Mapping) and tc.get("id") == call_id]
    if not found:
        return ""
    if len(found) > 1 or found[0][0] > index:
        raise RenderError(f"tool_call_id {call_id!r} does not name exactly one earlier tool call")
    return found[0][1]


def _render_tool_call(tc: Any, message_name: Any) -> str:
    fn = _call_function(tc)
    name = fn["name"]
    if message_name and message_name != name:
        raise RenderError(f"assistant name {message_name} does not match its tool call {name}")
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        raise RenderError("tool call arguments must be a parsed object, not a JSON string; canonicalize upstream")
    if not isinstance(args, Mapping):
        raise RenderError("tool call arguments must be an object")
    _check_json(args, f"tool call {name}")
    body = ",".join(_tojson(k) + ":" + _tojson(v, separators=(",", ":")) for k, v in sorted(args.items()))
    return (MESSAGE_MODEL + name + CONTENT_INVOKE_TOOL + '{"name":' + _tojson(name) + ',"args":{' + body + "}}"
            + END_MESSAGE)


def _render_message(m: Mapping[str, Any], history: Sequence[Mapping[str, Any]] = (), index: int = 0) -> str:
    """One message. `history` is the conversation it is message `index` of (a tool result looks up
    the name of its call there)."""
    role = m.get("role")
    if role not in ROLE_TOKEN:
        raise RenderError(f"Unknown message role: {role}")
    calls = (m.get("tool_calls") or ()) if role == "assistant" else ()
    rtok = ROLE_TOKEN[role]
    if m.get("name") and role in ("tool", "assistant"):
        if not isinstance(m["name"], str):
            raise RenderError("a message name must be a string")
        rtok += m["name"]
    elif role == "tool":
        rtok += _tool_result_name(m, history, index)
    out = ""
    reasoning = m.get("reasoning_content") if role == "assistant" else None
    if reasoning:
        out += rtok + CONTENT_THINKING + reasoning + END_MESSAGE
    content = m.get("content")
    if isinstance(content, str):
        if content or not (reasoning or calls):
            out += rtok + CONTENT_TEXT + content + END_MESSAGE
    elif content:
        for part in content:
            if isinstance(part, str):
                text = part
            elif part.get("type", "text") in ("text", "input_text"):
                text = part["text"] if isinstance(part.get("text"), str) else ""
            else:
                raise RenderError(f"Unsupported content part type: {part.get('type')}")
            out += rtok + CONTENT_TEXT + text + END_MESSAGE
    for tc in calls:
        out += _render_tool_call(tc, m.get("name"))
    if role == "assistant":
        out += END_SAMPLING
    return out


def _pieces(messages: Sequence[Mapping[str, Any]], reasoning_effort: str | float | None,
            tools: Sequence[Mapping[str, Any]] | None) -> tuple[list[tuple[str, int | None]], list[dict[str, Any]]]:
    """(the rendered conversation in pieces, the canonical messages): `(text, index of the message
    it renders)`, None for the tool declaration and the effort line. The effort line goes
    before the first non-system message (after leading system messages)."""
    msgs = canonical_messages(messages)
    out: list[tuple[str, int | None]] = [(render_tools(tools), None)] if tools else []
    emitted = False
    for i, m in enumerate(msgs):
        if not emitted and m.get("role") != "system":
            out.append((render_effort(reasoning_effort), None))
            emitted = True
        out.append((_render_message(m, msgs, i), i))
    if not emitted:
        out.append((render_effort(reasoning_effort), None))
    return out, msgs


def _model_pieces(pieces: Sequence[tuple[str, int | None]], msgs: Sequence[Mapping[str, Any]],
                  first: int) -> list[tuple[str, bool]]:
    """`(text, in the loss)`: the assistant messages from message index `first` on are."""
    return [(text, i is not None and i >= first and msgs[i].get("role") == "assistant") for text, i in pieces]


def render_segments(messages: Sequence[Mapping[str, Any]], reasoning_effort: str | float | None = None,
                    tools: Sequence[Mapping[str, Any]] | None = None) -> list[tuple[str, bool]]:
    """The rendered conversation in pieces, in order: `(text, written by the model)`. One piece
    per assistant message (True); the tool declaration, the effort line and every other
    message are False. The effort line goes before the first non-system message (after
    leading system messages)."""
    pieces, msgs = _pieces(messages, reasoning_effort, tools)
    return _model_pieces(pieces, msgs, 0)


def render_prompt(messages: Sequence[Mapping[str, Any]], reasoning_effort: str | float | None = None,
                  tools: Sequence[Mapping[str, Any]] | None = None) -> str:
    """Exactly the prompt the server builds for these messages (and offered tools)."""
    return "".join(text for text, _ in render_segments(messages, reasoning_effort, tools))


def render_target(answer: str, reasoning: str | None = None, *, complete: bool = True) -> str:
    """The model's turn as the model emits it. `complete=False` renders a rollout
    that was cut off by the token limit: the last block is left open."""
    out = _render_message({"role": "assistant", "content": answer, "reasoning_content": reasoning})
    if complete:
        return out
    out = out[: -len(END_SAMPLING)]
    return out[: -len(END_MESSAGE)]


# ---------------------------------------------------------------- records

def _check_messages(messages: Any, what: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError(f"{what} must be a non-empty list")
    if not all(isinstance(m, Mapping) for m in messages):
        raise ValueError(f"{what} must be a list of message objects")
    if messages[-1].get("role") == "assistant":
        raise ValueError(f"{what} must not end with an assistant message; "
                         "the model's turn goes in 'answer'/'reasoning'")
    return tuple(canonical_messages(messages))


def _check_turns(turns: Any) -> tuple[dict[str, Any], ...]:
    """The episode before a rollout's final reply: assistant messages with tool calls, each followed
    by the tool results of its calls; it ends with results. Canonical, as `messages`."""
    if turns is None or (isinstance(turns, (list, tuple)) and not turns):
        return ()
    if not isinstance(turns, (list, tuple)) or not all(isinstance(m, Mapping) for m in turns):
        raise ValueError("turns must be a list of message objects")
    msgs = canonical_messages(turns)
    if msgs[0].get("role") != "assistant":
        raise ValueError("turns must start with a model turn")
    for m in msgs:
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            raise ValueError("every model turn in 'turns' calls a tool; a reply without calls is the final "
                             "reply and goes in 'answer'/'reasoning'")
        if m.get("role") not in ("assistant", "tool"):
            raise ValueError(f"turns hold model turns and tool results only, not {m.get('role')!r} messages")
    if msgs[-1].get("role") != "tool":
        raise ValueError("turns must end with the tool results of the last model turn")
    return tuple(msgs)


def _check_tools(tools: Any) -> tuple[dict[str, Any], ...] | None:
    if tools is None:
        return None
    if not isinstance(tools, (list, tuple)) or not all(isinstance(t, Mapping) for t in tools):
        raise ValueError("tools must be a list of tool objects")
    return tuple(dict(t) for t in tools) or None


def _merged(pieces: Iterable[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Neighbouring pieces with the same flag joined, empty ones dropped."""
    out: list[tuple[str, bool]] = []
    for text, flag in pieces:
        if not text:
            continue
        if out and out[-1][1] == flag:
            out[-1] = (out[-1][0] + text, flag)
        else:
            out.append((text, flag))
    return out


@dataclass(frozen=True)
class SFTExample:
    messages: tuple[dict[str, Any], ...]
    answer: str
    reasoning: str | None = None
    reasoning_effort: str | float | None = None
    weight: float = 1.0
    id: str = ""
    tools: tuple[dict[str, Any], ...] | None = None  # the tools that were offered (OpenAI function specs)
    # "all": the loss also covers the assistant turns inside `messages`; "episode": those after the
    # last user message (a revision example: the episode, not the failed answer it revises)
    train_turns: str = "last"

    def __post_init__(self):
        object.__setattr__(self, "messages", _check_messages(self.messages, "messages"))
        if not isinstance(self.answer, str) or not (self.answer or self.reasoning):
            raise ValueError("example needs a non-empty 'answer' (or 'reasoning')")
        if not self.weight >= 0:
            raise ValueError("weight must be >= 0")
        effort_value(self.reasoning_effort)
        if self.train_turns not in TRAIN_TURNS:
            raise ValueError(f"train_turns must be one of {TRAIN_TURNS}")
        object.__setattr__(self, "tools", _check_tools(self.tools))
        if self.tools or any(m.get("tool_calls") or m.get("role") == "tool" for m in self.messages):
            self.prompt_text()  # a tool conversation that cannot be rendered is refused here, not in the trainer

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SFTExample:
        unknown = set(d) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        """The record as it is written. `tools` and `train_turns` appear only when set, so an
        example without them is written as before they existed."""
        d = asdict(self)
        d["messages"] = list(self.messages)
        if self.tools is None:
            del d["tools"]
        else:
            d["tools"] = list(self.tools)
        if self.train_turns == "last":
            del d["train_turns"]
        return d

    def prompt_text(self) -> str:
        """What the server sends to the model before the last turn."""
        return render_prompt(self.messages, self.reasoning_effort, self.tools)

    def target_text(self) -> str:
        """The last model turn."""
        return render_target(self.answer, self.reasoning)

    def segments(self) -> list[tuple[str, bool]]:
        """The whole example in pieces, `(text, in the loss)`, alternating; their concatenation
        is `prompt_text() + target_text()`. In the loss: the last turn; with
        `train_turns == "all"` every assistant message of `messages`; with "episode" the
        assistant messages after the last user message."""
        pieces, msgs = _pieces(self.messages, self.reasoning_effort, self.tools)
        if self.train_turns == "all":
            first = 0
        elif self.train_turns == "episode":
            first = 1 + max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
        else:
            first = len(msgs)
        return _merged([*_model_pieces(pieces, msgs, first), (self.target_text(), True)])


@dataclass(frozen=True)
class Rollout:
    messages: tuple[dict[str, Any], ...]
    teacher_messages: tuple[dict[str, Any], ...]
    answer: str = ""
    reasoning: str | None = None
    complete: bool = True  # False: the final reply was cut off at the token limit
    output_token_ids: tuple[int, ...] | None = None  # the sampled tokens of the final reply
    reasoning_effort: str | float | None = None
    teacher_reasoning_effort: str | float | None = None  # None: same as the student's
    weight: float = 1.0
    id: str = ""
    tools: tuple[dict[str, Any], ...] | None = None  # the tools that were offered, declared on both sides
    turns: tuple[dict[str, Any], ...] = ()  # the episode before the final reply, the same on both sides

    def __post_init__(self):
        object.__setattr__(self, "messages", _check_messages(self.messages, "messages"))
        object.__setattr__(self, "teacher_messages",
                           _check_messages(self.teacher_messages, "teacher_messages"))
        object.__setattr__(self, "turns", _check_turns(self.turns))
        object.__setattr__(self, "tools", _check_tools(self.tools))
        if self.output_token_ids is not None:
            object.__setattr__(self, "output_token_ids", tuple(int(t) for t in self.output_token_ids))
        if not (self.has_final or self.turns):
            raise ValueError("rollout needs 'output_token_ids' or 'answer'/'reasoning'")
        if not self.weight >= 0:
            raise ValueError("weight must be >= 0")
        effort_value(self.reasoning_effort)
        effort_value(self.teacher_reasoning_effort)
        if self.tools or self.turns:  # an episode that cannot be rendered is refused here, not in the trainer
            self.segments()
            self.teacher_segments()

    @property
    def has_final(self) -> bool:
        """Whether the rollout ends with a final reply (always, without `turns`)."""
        return bool(self.output_token_ids or self.answer or self.reasoning)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Rollout:
        unknown = set(d) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict[str, Any]:
        """The record as it is written; `tools` and `turns` only when set."""
        d = asdict(self)
        d["messages"], d["teacher_messages"] = list(self.messages), list(self.teacher_messages)
        if self.output_token_ids is not None:
            d["output_token_ids"] = list(self.output_token_ids)
        if self.tools is None:
            del d["tools"]
        else:
            d["tools"] = list(self.tools)
        if self.turns:
            d["turns"] = list(self.turns)
        else:
            del d["turns"]
        return d

    def prompt_text(self) -> str:
        """What the student was sent before its first model turn."""
        return render_prompt(self.messages, self.reasoning_effort, self.tools)

    def _teacher_effort(self) -> str | float | None:
        effort = self.teacher_reasoning_effort
        return self.reasoning_effort if effort is None else effort

    def teacher_prompt_text(self) -> str:
        return render_prompt(self.teacher_messages, self._teacher_effort(), self.tools)

    def output_text(self) -> str:
        """The final reply ("" for an episode that ended without one)."""
        if not self.has_final:
            return ""
        return render_target(self.answer, self.reasoning, complete=self.complete)

    def _side(self, messages: Sequence[Mapping[str, Any]], effort: str | float | None,
              final: bool) -> list[tuple[str, bool]]:
        pieces, msgs = _pieces([*messages, *self.turns], effort, self.tools)
        out = _model_pieces(pieces, msgs, len(messages))  # the model turns of the episode, not the prompt
        return _merged([*out, (self.output_text(), True)] if final else out)

    def segments(self, final: bool = True) -> list[tuple[str, bool]]:
        """The student's whole sequence in pieces, `(text, in the loss)`: the prompt, the model
        turns of `turns` (in the loss) with the tool results after them, then the final reply
        (in the loss; left out with `final=False`)."""
        return self._side(self.messages, self.reasoning_effort, final)

    def teacher_segments(self, final: bool = True) -> list[tuple[str, bool]]:
        """The same for the teacher: its own prompt, then the same turns and final reply."""
        return self._side(self.teacher_messages, self._teacher_effort(), final)


def read_jsonl(path: str | Path, cls):
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(cls.from_dict(json.loads(line)))
            except (ValueError, TypeError) as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return out


def write_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r.to_dict(), ensure_ascii=False) + "\n" for r in records)


def load_examples(path: str | Path) -> list[SFTExample]:
    return read_jsonl(path, SFTExample)


def load_rollouts(path: str | Path) -> list[Rollout]:
    return read_jsonl(path, Rollout)


# ---------------------------------------------------------------- tokenisation

def make_encoder(tokenizer: Any) -> Encode:
    """`str -> token ids` from a Hugging Face tokenizer (or a processor holding one),
    without adding special tokens: the rendered text already carries them."""
    tk = getattr(tokenizer, "tokenizer", tokenizer)
    return lambda text: list(tk(text, add_special_tokens=False)["input_ids"])


def label_mask(n_prompt: int, n_total: int) -> list[bool]:
    """True where the token belongs to the model's turn (loss is computed there)."""
    if not 0 <= n_prompt <= n_total:
        raise ValueError("need 0 <= n_prompt <= n_total")
    return [False] * n_prompt + [True] * (n_total - n_prompt)


def make_labels(input_ids: Sequence[int], n_prompt: int) -> list[int]:
    mask = label_mask(n_prompt, len(input_ids))
    return [t if m else IGNORE_INDEX for t, m in zip(input_ids, mask)]


@dataclass(frozen=True)
class EncodedExample:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]  # the token on the model's turns, IGNORE_INDEX everywhere else
    n_prompt: int  # tokens before the first one in the loss
    weight: float = 1.0
    id: str = ""

    def __len__(self) -> int:
        return len(self.input_ids)

    @property
    def n_target(self) -> int:
        """Tokens in the loss."""
        return sum(t != IGNORE_INDEX for t in self.labels)


def encode_example(ex: SFTExample, encode: Encode) -> EncodedExample:
    """The pieces of `ex.segments()` are tokenised separately and concatenated; the labels are
    the tokens of the pieces in the loss. Every boundary sits between two special tokens, so
    this equals tokenising the whole text."""
    ids: list[int] = []
    labels: list[int] = []
    n_prompt = None
    for text, trained in ex.segments():
        piece = encode(text)
        if trained and n_prompt is None:
            n_prompt = len(ids)
        ids += piece
        labels += piece if trained else [IGNORE_INDEX] * len(piece)
    return EncodedExample(tuple(ids), tuple(labels), len(ids) if n_prompt is None else n_prompt, ex.weight, ex.id)


@dataclass(frozen=True)
class EncodedRollout:
    """Student and teacher inputs for one rollout. Both end with the rollout tokens
    minus the last one; `*_pos` are the positions whose next-token distribution
    predicts rollout token t (identical count on both sides). `output_ids` are the
    tokens the model wrote: of a single reply they follow the prompt without a gap; of
    an episode they are those of its model turns and final reply, with the tool results
    in between (`student_positions` / `teacher_positions` then list the positions)."""
    student_ids: tuple[int, ...]
    teacher_ids: tuple[int, ...]
    n_student_prompt: int  # tokens before the first output token
    n_teacher_prompt: int
    output_ids: tuple[int, ...]
    weight: float = 1.0
    id: str = ""
    student_positions: tuple[int, ...] | None = None  # None: the output follows the prompt without a gap
    teacher_positions: tuple[int, ...] | None = None

    def __len__(self) -> int:  # the longer of the two inputs, for length bucketing
        return max(len(self.student_ids), len(self.teacher_ids))

    @property
    def n_output(self) -> int:
        return len(self.output_ids)

    @property
    def student_pos(self) -> Sequence[int]:
        if self.student_positions is not None:
            return self.student_positions
        return range(self.n_student_prompt - 1, self.n_student_prompt - 1 + self.n_output)

    @property
    def teacher_pos(self) -> Sequence[int]:
        if self.teacher_positions is not None:
            return self.teacher_positions
        return range(self.n_teacher_prompt - 1, self.n_teacher_prompt - 1 + self.n_output)


def episode_tokens(r: Rollout, encode: Encode, *, teacher: bool = False) -> tuple[list[int], list[int]]:
    """(the token ids of one side of a rollout's whole sequence, the indices of the tokens the
    model wrote): the pieces of `Rollout.segments` (`teacher_segments`) tokenised one by one,
    the final reply as `output_token_ids` when those are given. Every piece boundary sits
    between two special tokens, so this equals tokenising the whole text."""
    pieces = (r.teacher_segments if teacher else r.segments)(final=False)
    ids: list[int] = []
    idx: list[int] = []
    final = list(r.output_token_ids) if r.output_token_ids else encode(r.output_text()) if r.has_final else []
    for piece, trained in [*((encode(text), trained) for text, trained in pieces), (final, True)]:
        if trained:
            idx += range(len(ids), len(ids) + len(piece))
        ids += piece
    return ids, idx


def encode_rollout(r: Rollout, encode: Encode, *, max_output_tokens: int | None = None) -> EncodedRollout:
    """The student's and the teacher's input. `max_output_tokens` keeps the first that many
    tokens the model wrote (and the input up to them)."""
    if r.turns:
        return _encode_episode(r, encode, max_output_tokens)
    out = list(r.output_token_ids) if r.output_token_ids else encode(r.output_text())
    if max_output_tokens is not None:
        out = out[:max_output_tokens]
    sp, tp = encode(r.prompt_text()), encode(r.teacher_prompt_text())
    if not sp or not tp:
        raise ValueError("empty prompt")
    return EncodedRollout(tuple(sp + out[:-1]), tuple(tp + out[:-1]), len(sp), len(tp),
                          tuple(out), r.weight, r.id)


def _encode_episode(r: Rollout, encode: Encode, max_output_tokens: int | None) -> EncodedRollout:
    s_ids, s_idx = episode_tokens(r, encode)
    t_ids, t_idx = episode_tokens(r, encode, teacher=True)
    out = [s_ids[j] for j in s_idx]
    if out != [t_ids[j] for j in t_idx]:
        raise ValueError(f"rollout {r.id!r}: the model's turns tokenise differently on the two sides")
    keep = len(out) if max_output_tokens is None else min(len(out), max_output_tokens)
    if keep < 1 or s_idx[0] < 1 or t_idx[0] < 1:
        raise ValueError(f"rollout {r.id!r}: empty prompt or no output token")
    s_idx, t_idx = s_idx[:keep], t_idx[:keep]
    # the input ends before the last kept output token; position j - 1 predicts the token at j
    return EncodedRollout(tuple(s_ids[:s_idx[-1]]), tuple(t_ids[:t_idx[-1]]), s_idx[0], t_idx[0],
                          tuple(out[:keep]), r.weight, r.id,
                          student_positions=tuple(j - 1 for j in s_idx),
                          teacher_positions=tuple(j - 1 for j in t_idx))


def drop_too_long(items: Sequence[Any], max_seq_len: int | None) -> tuple[list[Any], int]:
    """Examples longer than `max_seq_len` are dropped, not truncated: a truncated
    target would teach the model to stop mid-answer. Returns (kept, n_dropped)."""
    if max_seq_len is None:
        return list(items), 0
    kept = [x for x in items if len(x) <= max_seq_len]
    return kept, len(items) - len(kept)


def fit_rollouts(items: Sequence[EncodedRollout], max_seq_len: int | None
                 ) -> tuple[list[EncodedRollout], int, int]:
    """On-policy rollouts (OPSD, loop self-distillation) cut to `max_seq_len`: a rollout whose input is
    longer keeps the first output tokens that fit, on both sides. The loss compares the student's and the
    teacher's next-token distributions at the tokens the student wrote, so a cut rollout is a shorter
    sample of the same thing, not a target that stops mid-answer (as a cut SFT example would be); a long
    rollout is the typical one (outputs of 6,000+ tokens against a 4,096-token training length), and
    dropping them left rounds with no rollout at all. A rollout whose prompt alone does not fit is dropped.
    Returns (kept, n_cut, n_dropped)."""
    if max_seq_len is None:
        return list(items), 0, 0
    kept: list[EncodedRollout] = []
    n_cut = n_dropped = 0
    for r in items:
        if len(r) <= max_seq_len:
            kept.append(r)
            continue
        s_pos, t_pos = list(r.student_pos), list(r.teacher_pos)
        # the input of a rollout keeping k output tokens ends right after position pos[k - 1]
        keep = 0
        while keep < len(s_pos) and max(s_pos[keep], t_pos[keep]) + 1 <= max_seq_len:
            keep += 1
        if keep < 1:
            n_dropped += 1
            continue
        end_s, end_t = s_pos[keep - 1] + 1, t_pos[keep - 1] + 1
        kept.append(dataclasses.replace(
            r, student_ids=r.student_ids[:end_s], teacher_ids=r.teacher_ids[:end_t], output_ids=r.output_ids[:keep],
            student_positions=None if r.student_positions is None else r.student_positions[:keep],
            teacher_positions=None if r.teacher_positions is None else r.teacher_positions[:keep]))
        n_cut += 1
    return kept, n_cut, n_dropped


# ---------------------------------------------------------------- batching

def bucket_batches(lengths: Sequence[int], batch_size: int, *, seed: int,
                   max_batch_tokens: int | None = None, bucket_mult: int = 50,
                   shuffle: bool = True) -> list[list[int]]:
    """Length-bucketed batches of example indices, deterministic in `seed`.

    Indices are shuffled, cut into buckets of `batch_size * bucket_mult`, sorted by
    length inside each bucket and split into batches, so a batch holds similar
    lengths and little padding. A batch is closed early when its padded size
    (`n * longest`) would exceed `max_batch_tokens`. Batch order is then shuffled.
    Every index appears exactly once.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    rng = random.Random(seed)
    idx = list(range(len(lengths)))
    if shuffle:
        rng.shuffle(idx)
    batches: list[list[int]] = []
    bucket = batch_size * max(1, bucket_mult)
    for s in range(0, len(idx), bucket):
        chunk = sorted(idx[s:s + bucket], key=lambda i: (lengths[i], i))
        cur: list[int] = []
        for i in chunk:  # ascending length, so lengths[i] is the longest so far
            if cur and (len(cur) == batch_size or (
                    max_batch_tokens is not None and (len(cur) + 1) * lengths[i] > max_batch_tokens)):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def epoch_batches(lengths: Sequence[int], batch_size: int, *, seed: int, n_batches: int,
                  max_batch_tokens: int | None = None) -> list[list[int]]:
    """`n_batches` batches, re-bucketing with a new seed for every pass over the data."""
    out: list[list[int]] = []
    epoch = 0
    while len(out) < n_batches:
        b = bucket_batches(lengths, batch_size, seed=seed * 1_000_003 + epoch,
                           max_batch_tokens=max_batch_tokens)
        if not b:
            raise ValueError("no examples to batch")
        out.extend(b)
        epoch += 1
    return out[:n_batches]


def pad_batch(seqs: Sequence[Sequence[int]], pad_value: int) -> list[list[int]]:
    """Right-pad to the longest sequence. Attention is causal, so right padding
    cannot change the logits at real positions."""
    n = max(len(s) for s in seqs)
    return [list(s) + [pad_value] * (n - len(s)) for s in seqs]


# ---------------------------------------------------------------- packing

def pack_batches(lengths: Sequence[int], max_tokens: int, *, seed: int) -> list[list[int]]:
    """Packs of example indices whose lengths add up to at most `max_tokens`, deterministic in
    `seed`: first-fit in order of decreasing length (ties in a seeded random order), then the packs
    in a seeded random order; inside a pack the examples keep the order they were placed in. Every
    index appears exactly once. An example longer than `max_tokens` is an error (drop it first)."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    long = [i for i, n in enumerate(lengths) if n > max_tokens]
    if long:
        raise ValueError(f"{len(long)} examples are longer than max_tokens={max_tokens}")
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    order.sort(key=lambda i: -lengths[i])  # stable: equal lengths keep the shuffled order
    packs: list[list[int]] = []
    room: list[int] = []
    for i in order:
        for k, free in enumerate(room):
            if lengths[i] <= free:
                packs[k].append(i)
                room[k] -= lengths[i]
                break
        else:
            packs.append([i])
            room.append(max_tokens - lengths[i])
    rng.shuffle(packs)
    return packs


def epoch_packs(lengths: Sequence[int], max_tokens: int, *, seed: int, n_batches: int) -> list[list[int]]:
    """`n_batches` packs, re-packing with a new seed for every pass over the data (as `epoch_batches`)."""
    out: list[list[int]] = []
    epoch = 0
    while len(out) < n_batches:
        b = pack_batches(lengths, max_tokens, seed=seed * 1_000_003 + epoch)
        if not b:
            raise ValueError("no examples to pack")
        out.extend(b)
        epoch += 1
    return out[:n_batches]


@dataclass(frozen=True)
class PackedRow:
    """Several encoded examples in one row. Each keeps its own positions (0, 1, ... from its first
    token) and its index in `seq_idx`, so a model that separates packed sequences by their
    positions sees every example as if alone. A label is never the first token of an example, so no
    position predicts across a boundary."""
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    position_ids: tuple[int, ...]
    seq_idx: tuple[int, ...]
    weights: tuple[float, ...]  # per token, the weight of its example

    def __len__(self) -> int:
        return len(self.input_ids)


def pack_examples(batch: Sequence[EncodedExample]) -> PackedRow:
    ids: list[int] = []
    labels: list[int] = []
    pos: list[int] = []
    seq: list[int] = []
    w: list[float] = []
    for k, e in enumerate(batch):
        ids += e.input_ids
        labels += [IGNORE_INDEX, *e.labels[1:]]
        pos += range(len(e))
        seq += [k] * len(e)
        w += [e.weight] * len(e)
    return PackedRow(tuple(ids), tuple(labels), tuple(pos), tuple(seq), tuple(w))


# ---------------------------------------------------------------- diagnostic sample

def _allocate(totals: Sequence[float], caps: Sequence[int], n: int) -> list[int]:
    """`n` draws over strata in proportion to `totals` (largest remainder), at least one per stratum
    when `n` allows it, at most `caps[h]` in stratum h."""
    k = len(totals)
    alloc = [min(1, caps[h]) for h in range(k)] if n >= k else [0] * k
    left = n - sum(alloc)
    while left > 0:
        open_ = [h for h in range(k) if alloc[h] < caps[h]]
        if not open_:
            break
        mass = sum(totals[h] for h in open_) or float(len(open_))
        share = {h: left * ((totals[h] / mass) if mass else 1.0 / len(open_)) for h in open_}
        add = {h: min(caps[h] - alloc[h], int(share[h])) for h in open_}
        if sum(add.values()) == 0:  # hand out the remainder one by one, largest fraction first
            h = max(open_, key=lambda j: (share[j] - int(share[j]), totals[j], -j))
            add = {h: 1}
        for h, a in add.items():
            alloc[h] += a
            left -= a
    return alloc


def stratified_sample(sizes: Sequence[int], n: int | None, *, seed: int, keys: Sequence[str] | None = None,
                      n_strata: int = 4) -> tuple[list[int], list[float]]:
    """A fixed sample of at most `n` items for a token-weighted diagnostic, and each sampled item's
    expansion weight N_h / n_h (the stratum's item count over its draws).

    The items are sorted by size (a rollout's output tokens) and cut into `n_strata` strata of
    nearly equal count; the draws go to the strata in proportion to their total size (the long
    rollouts carry most of a token mean), at least one per stratum. Inside a stratum the items with
    the smallest sha256(seed, key) are drawn, `key` being `keys[i]` when the keys are unique and
    non-empty and the index otherwise: the same rollouts for the same seed. `n` None or >= the
    number of items: every item, weight 1. Returns (sorted indices, weights in that order)."""
    import hashlib

    m = len(sizes)
    if n is None or n >= m:
        return list(range(m)), [1.0] * m
    if n < 1:
        raise ValueError("n must be >= 1 or None")
    use_keys = keys is not None and len(set(keys)) == len(keys) and all(keys)
    names = [str(keys[i]) if use_keys else str(i) for i in range(m)]
    order = sorted(range(m), key=lambda i: (sizes[i], names[i]))
    h_count = max(1, min(n_strata, n))
    strata = [order[(h * m) // h_count:((h + 1) * m) // h_count] for h in range(h_count)]
    alloc = _allocate([float(sum(sizes[i] for i in s)) for s in strata], [len(s) for s in strata], n)
    picked: list[tuple[int, float]] = []
    for s, a in zip(strata, alloc):
        if a == 0:
            continue
        draw = sorted(s, key=lambda i: hashlib.sha256(f"{seed}\0{names[i]}".encode()).hexdigest())[:a]
        picked += [(i, len(s) / a) for i in draw]
    picked.sort()
    return [i for i, _ in picked], [w for _, w in picked]


# ---------------------------------------------------------------- template check

@dataclass
class TemplateCheck:
    n_checked: int = 0
    mismatches: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.mismatches


def _has_tool_turns(ex: Any) -> bool:
    return bool(getattr(ex, "tools", None) or getattr(ex, "turns", None)) or any(
        m.get("tool_calls") or m.get("role") == "tool" for m in ex.messages)


def _check_episode(tk: Any, encode: Encode, r: Rollout, kw: dict[str, Any]) -> str | None:
    """Both sides of a rollout with `turns` against the chat template: the whole sequence (the
    final reply too, when it is complete and given as text), and its split tokenisation.
    The mismatch, or None."""
    final = r.has_final and r.complete and not r.output_token_ids
    turn = [{"role": "assistant", "content": r.answer, **({"reasoning_content": r.reasoning} if r.reasoning else {})}]
    for side, messages, effort, pieces in (
            ("student", r.messages, r.reasoning_effort, r.segments(final)),
            ("teacher", r.teacher_messages, r._teacher_effort(), r.teacher_segments(final))):
        args = {k: v for k, v in kw.items() if k != "reasoning_effort"}
        if effort is not None:
            args["reasoning_effort"] = effort
        msgs = [dict(m) for m in (*messages, *r.turns)] + (turn if final else [])
        try:
            want = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **args)
        except Exception as e:  # noqa: BLE001 - the template raises its own error type for what it refuses
            return f"{r.id}: the chat template refuses the {side}'s episode ({e})"
        if want != "".join(text for text, _ in pieces):
            return f"{r.id}: the {side}'s episode differs from the chat template"
        if encode(want) != [t for text, _ in pieces for t in encode(text)]:
            return f"{r.id}: split tokenisation of the {side}'s episode differs from joint tokenisation"
    return None


def check_against_template(tokenizer: Any, examples: Sequence[SFTExample | Rollout],
                           limit: int = 8) -> TemplateCheck:
    """Compare this module's rendering and split tokenisation with the tokenizer's
    own chat template (needs transformers + jinja2, i.e. the training image).

    Checked: the first `limit` examples, and the first `limit` examples with tool turns
    wherever they are in the list, so a file that holds a few of them is not passed on the
    strength of its plain examples."""
    tk = getattr(tokenizer, "tokenizer", tokenizer)
    encode = make_encoder(tokenizer)
    res = TemplateCheck()
    examples = list(examples)
    picked = examples[:limit] + [ex for ex in examples[limit:] if _has_tool_turns(ex)][:limit]
    for ex in picked:
        res.n_checked += 1
        kw: dict[str, Any] = {} if ex.reasoning_effort is None else {"reasoning_effort": ex.reasoning_effort}
        if getattr(ex, "tools", None):
            kw["tools"] = [dict(t) for t in ex.tools]
        msgs = [dict(m) for m in ex.messages]
        try:
            want_prompt = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, **kw)
        except Exception as e:  # noqa: BLE001 - the template raises its own error type for what it refuses
            res.mismatches.append(f"{ex.id}: the chat template refuses the conversation ({e})")
            continue
        if want_prompt != ex.prompt_text():
            res.mismatches.append(f"{ex.id}: prompt differs from the chat template")
            continue
        if isinstance(ex, Rollout) and ex.turns:
            why = _check_episode(tk, encode, ex, kw)
            if why is not None:
                res.mismatches.append(why)
            continue
        if isinstance(ex, Rollout) and (ex.output_token_ids or not ex.complete):
            continue
        target = ex.target_text() if isinstance(ex, SFTExample) else ex.output_text()
        turn = {"role": "assistant", "content": ex.answer}
        if ex.reasoning:
            turn["reasoning_content"] = ex.reasoning
        want_full = tk.apply_chat_template(msgs + [turn], tokenize=False,
                                           add_generation_prompt=False, **kw)
        pieces = [text for text, _ in ex.segments()] if isinstance(ex, SFTExample) else [want_prompt, target]
        if want_full != want_prompt + target:
            res.mismatches.append(f"{ex.id}: target differs from the chat template")
        elif encode(want_full) != [t for piece in pieces for t in encode(piece)]:
            res.mismatches.append(f"{ex.id}: split tokenisation differs from joint tokenisation")
    return res
