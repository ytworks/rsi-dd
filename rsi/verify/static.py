"""Cheap static pre-check for model-written Python, shared by the code families.

``static_check(code, policy)`` returns flags (empty tuple = clean) for

- size: characters, lines, AST nodes, nesting depth, long literals, huge integer literals;
- syntax errors;
- forbidden imports / names / attributes (the sets of ``rsi.verify.exec_check``), optionally an
  import allow-list and a ban on every ``_private`` attribute;
- structure: required top-level functions, optionally "definitions only" at module level.

It is a first filter and an explicit rule ("code that reaches for the OS or for interpreter
internals is rejected"); containment is the sandbox's job. Flags have the form of
``exec_check.static_scan`` (``forbidden_import:os`` ...), so both can be mixed.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass

from rsi.verify.exec_check import (
    DEFAULT_FORBIDDEN_MODULES,
    FORBIDDEN_ATTRS,
    FORBIDDEN_NAMES,
)

# Pure standard-library modules a small deterministic function may reasonably use.
SAFE_MODULES: frozenset[str] = frozenset({
    "math", "cmath", "itertools", "functools", "collections", "re", "string", "heapq", "bisect",
    "fractions", "decimal", "operator", "statistics", "copy", "json", "textwrap", "enum", "dataclasses",
    "typing", "array", "numbers",
})


@dataclass(frozen=True)
class StaticPolicy:
    max_chars: int = 8_000
    max_lines: int = 300
    max_nodes: int = 4_000
    max_depth: int = 60                 # AST nesting
    max_literal_chars: int = 2_000      # longest str/bytes constant
    max_int_digits: int = 40            # longest integer literal
    forbidden_modules: frozenset[str] = DEFAULT_FORBIDDEN_MODULES
    allowed_modules: frozenset[str] | None = None   # when set, nothing else may be imported
    forbidden_names: frozenset[str] = FORBIDDEN_NAMES
    forbidden_attrs: frozenset[str] = FORBIDDEN_ATTRS
    forbid_private_attrs: bool = False  # any attribute or name starting with "_"
    required_functions: tuple[str, ...] = ()
    definitions_only: bool = False      # module level: imports, defs, classes and constant tables only
    allow_async: bool = False
    allow_global: bool = False          # ``global`` / ``nonlocal`` statements


DEFAULT_POLICY = StaticPolicy()
# For functions that become tasks: no module-level side effects, only harmless imports.
STRICT_POLICY = StaticPolicy(max_chars=4_000, max_lines=150, max_nodes=2_500, allowed_modules=SAFE_MODULES,
                             definitions_only=True)

_MODULE_LEVEL = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
_ASYNC = (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)


def _depth_ok(tree: ast.AST, limit: int) -> bool:
    stack = [(tree, 0)]
    while stack:
        node, d = stack.pop()
        if d > limit:
            return False
        stack.extend((c, d + 1) for c in ast.iter_child_nodes(node))
    return True


# Constructors a module-level table may be built with, e.g. ``VOWELS = frozenset("aeiou")``.
_TABLE_CALLS = frozenset({"set", "frozenset", "tuple", "list", "dict", "range", "sorted", "str", "int", "float",
                          "bool", "len", "min", "max", "sum", "abs"})


def _is_constant_expr(node: ast.AST) -> bool:
    """Literal data, possibly wrapped in a plain constructor: what a module-level table may contain."""
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            if not (isinstance(n.func, ast.Name) and n.func.id in _TABLE_CALLS) or n.keywords:
                return False
        elif isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Await,
                            ast.Yield, ast.YieldFrom, ast.NamedExpr)):
            return False
    return True


def static_check(code: str, policy: StaticPolicy = DEFAULT_POLICY) -> tuple[str, ...]:
    """Flags for everything in ``code`` that violates ``policy`` (empty tuple = clean)."""
    if not isinstance(code, str) or len(code) > policy.max_chars:
        return ("code_too_long",)
    if code.count("\n") + 1 > policy.max_lines:
        return ("too_many_lines",)
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ("syntax_error",)
    if not _depth_ok(tree, policy.max_depth):
        return ("too_deep",)

    flags: set[str] = set()
    n_nodes = 0
    for node in ast.walk(tree):
        n_nodes += 1
        if n_nodes > policy.max_nodes:
            return ("too_many_nodes",)
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = ["rsi"] if node.level else [node.module or ""]
        else:
            mods = []
        for m in mods:
            top = m.split(".")[0]
            if top in policy.forbidden_modules or (policy.allowed_modules is not None
                                                   and top not in policy.allowed_modules):
                flags.add(f"forbidden_import:{top}")
        if isinstance(node, ast.Name):
            if node.id in policy.forbidden_names:
                flags.add(f"forbidden_name:{node.id}")
            elif policy.forbid_private_attrs and node.id.startswith("__"):
                flags.add(f"forbidden_name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in policy.forbidden_attrs:
                flags.add(f"forbidden_attr:{node.attr}")
            elif policy.forbid_private_attrs and node.attr.startswith("_"):
                flags.add(f"forbidden_attr:{node.attr}")
        elif isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, (str, bytes)) and len(v) > policy.max_literal_chars:
                flags.add("literal_too_long")
            elif type(v) is int and abs(v) >= 10 ** policy.max_int_digits:
                flags.add("int_too_large")
        elif isinstance(node, _ASYNC) and not policy.allow_async:
            flags.add("async_not_allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)) and not policy.allow_global:
            flags.add("global_not_allowed")

    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in policy.required_functions:
        if name not in defined:
            flags.add(f"missing_function:{name}")
    if policy.definitions_only:
        for i, stmt in enumerate(tree.body):
            docstring = (i == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                         and isinstance(stmt.value.value, str))
            if docstring:
                continue
            if not isinstance(stmt, _MODULE_LEVEL):
                flags.add("top_level_statement")
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None \
                    and not _is_constant_expr(stmt.value):
                flags.add("top_level_statement")
    return tuple(sorted(flags))


def is_clean(code: str, policy: StaticPolicy = DEFAULT_POLICY) -> bool:
    return not static_check(code, policy)
