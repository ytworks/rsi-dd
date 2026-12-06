"""Pull code and final answers out of a model's text output."""
from __future__ import annotations

import ast
import re
import threading
import warnings

from rsi.eval.harness import _clean, _last_boxed, extract_int

_FENCE = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_+.-]*)[^\n]*\n(.*?)^[ \t]*```", re.DOTALL | re.MULTILINE)
_PYTHON_TAGS = frozenset({"python", "python3", "py", "py3"})
_INT = re.compile(r"-?\d+")


def code_blocks(text: str) -> list[tuple[str, str]]:
    """(language tag, body) of every closed fenced block, in order."""
    return [(m.group(1).lower(), m.group(2)) for m in _FENCE.finditer(text)]


_PARSE_LOCK = threading.Lock()


def _parse(code: str) -> ast.Module | None:
    """AST of model-written code, or None. Its SyntaxWarnings (e.g. invalid escapes) are not ours to print."""
    with _PARSE_LOCK, warnings.catch_warnings():  # catch_warnings is not thread-safe: one parse at a time
        warnings.simplefilter("ignore")
        try:
            return ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None


def _parses(code: str) -> bool:
    return _parse(code) is not None


def defines(code: str, name: str) -> bool:
    """True if ``code`` binds ``name`` at module level with a def, a class or an assignment."""
    tree = _parse(code)
    if tree is None:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return True
    return False


def extract_code(text: str, *, must_define: str | None = None) -> str | None:
    """The solution in a model output, or None if there is none.

    Takes the last fenced block tagged as Python, or the last untagged block
    when none is tagged (the LiveCodeBench runner also takes the last block);
    with ``must_define`` the last block that defines that name is preferred.
    Text without any fence counts as code only if it parses as Python. An
    unclosed final fence (a truncated answer) is not a block.
    """
    blocks = code_blocks(text)
    tagged = [body for tag, body in blocks if tag in _PYTHON_TAGS]
    plain = [body for tag, body in blocks if tag == ""]
    if must_define is not None:
        for body in list(reversed(tagged)) + list(reversed(plain)):
            if defines(body, must_define):
                return body
    pool = tagged or plain
    if pool:
        return pool[-1]
    if "```" in text:
        return None
    stripped = text.strip("\n")
    if stripped.strip() and _parses(stripped):
        return stripped
    return None


def extract_final_int(text: str) -> int | None:
    """Final integer answer: the last ``\\boxed{...}`` anywhere in the text, else the harness rule (last line)."""
    boxed = _last_boxed(text)
    if boxed is not None:
        nums = _INT.findall(_clean(boxed))
        if len(nums) == 1 and "." not in _clean(boxed):
            return int(nums[0])
        return None
    return extract_int(text)
