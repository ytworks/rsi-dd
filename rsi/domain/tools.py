"""Registry of local tool implementations a domain may allow (docs/DOMAINS.md).

A profile lists tool NAMES (``tools: [lookup_code]``); what a tool does is code registered here.
``spec`` is the function declaration offered to the model (OpenAI style: ``name``,
``description``, ``parameters`` as a JSON Schema); ``run`` executes one call (None for a tool that
only a simulator or the scorer executes). A ``tool_spec`` source of a profile documents a tool for
the proposer and must name a tool listed in the profile's ``tools``.
"""
from __future__ import annotations

import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["TOOLS", "ToolError", "ToolImpl", "get_tool", "register_tool", "unregister_tool"]

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")


class ToolError(ValueError):
    pass


@dataclass(frozen=True)
class ToolImpl:
    name: str
    spec: Mapping[str, Any] = field(default_factory=dict)
    run: Callable[..., Any] | None = None
    version: str = "1"


TOOLS: dict[str, ToolImpl] = {}
_LOCK = threading.Lock()


def register_tool(tool: ToolImpl, *, replace: bool = False) -> ToolImpl:
    if not isinstance(tool, ToolImpl):
        raise ToolError(f"register_tool takes a ToolImpl, got {type(tool).__name__}")
    if not _NAME.match(tool.name):
        raise ToolError(f"tool name {tool.name!r} is not an identifier of at most 64 characters")
    with _LOCK:
        if tool.name in TOOLS and TOOLS[tool.name] is not tool and not replace:
            raise ToolError(f"tool {tool.name!r} is already registered; pass replace=True to replace it")
        TOOLS[tool.name] = tool
    return tool


def unregister_tool(name: str) -> None:
    with _LOCK:
        if TOOLS.pop(name, None) is None:
            raise ToolError(f"no tool {name!r} is registered")


def get_tool(name: str) -> ToolImpl:
    from rsi.domain.registry import ensure_loaded

    ensure_loaded()
    try:
        return TOOLS[name]
    except KeyError:
        raise ToolError(f"unknown tool {name!r}; registered: {sorted(TOOLS) or 'none'}") from None
