"""Scripted stand-in for ``rsi.serve.client.Client``, for tests of the task families.

``ScriptedClient(script)`` answers call ``i`` with ``script[i]``:

``"text"``                      a plain reply
``("text", n_tokens)``          a reply that reports ``n_tokens`` output tokens
``{"text": ..., "tool_calls": [...], "tokens": n}``   a reply with OpenAI-format tool calls
``Exception``                   the request fails
``callable(call) -> any of the above``   decided from the request (``call`` is the keyword dict)

``tool_call(name, **arguments)`` builds one OpenAI-format tool call.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, InferenceConfig, Role


def tool_call(name: str, _id: str | None = None, **arguments: Any) -> dict[str, Any]:
    return {"id": _id or f"call_{name}_{abs(hash(json.dumps(arguments, sort_keys=True))) % 10_000}",
            "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class ScriptedClient:
    def __init__(self, script: Sequence[Any] | Callable[[dict[str, Any]], Any]):
        self.script = script
        self.calls: list[dict[str, Any]] = []

    async def complete(self, *, task_id: str, prompt: str, config: InferenceConfig, seed: int,
                       role: Role = Role.student, level: int = 0, ckpt: str = "",
                       messages: list[dict] | None = None, tools: list[dict] | None = None) -> Attempt:
        call = dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, level=level, ckpt=ckpt,
                    messages=None if messages is None else [dict(m) for m in messages], tools=tools)
        i = len(self.calls)
        self.calls.append(call)
        item = self.script(call) if callable(self.script) else self.script[i]
        if callable(item):
            item = item(call)
        if isinstance(item, BaseException):
            raise item
        text, tokens, calls = item, 50, ()
        if isinstance(item, tuple):
            text, tokens = item
        elif isinstance(item, dict):
            text, tokens, calls = item.get("text", ""), item.get("tokens", 50), tuple(item.get("tool_calls", ()))
        return Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, tool_calls=calls,
            n_api_calls=1, out_tokens=min(tokens, config.max_tokens), wall_s=0.01, gpu_s=0.01, seed=seed,
        )
