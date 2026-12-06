from rsi.verify.static import (
    DEFAULT_POLICY,
    STRICT_POLICY,
    StaticPolicy,
    is_clean,
    static_check,
)

GOOD = '''import math
from collections import Counter

TABLE = {"a": 1, "b": 2}


def helper(x):
    return math.gcd(x, 12)


def solve(xs):
    """Counts things."""
    return sorted(Counter(helper(x) for x in xs).items())
'''


def test_clean_program_passes_both_policies():
    assert static_check(GOOD) == ()
    assert static_check(GOOD, STRICT_POLICY) == ()
    assert is_clean(GOOD, StaticPolicy(required_functions=("solve", "helper")))


def test_syntax_and_size_limits():
    assert static_check("def f(:\n  pass") == ("syntax_error",)
    assert static_check("x = 1\n" * 10, StaticPolicy(max_lines=5)) == ("too_many_lines",)
    assert static_check("x = 1  " + "#" * 9000) == ("code_too_long",)
    assert static_check("x = [" + "1," * 3000 + "]", StaticPolicy(max_nodes=500, max_chars=100_000)) == ("too_many_nodes",)
    deep = "x = " + "(" * 80 + "1" + ")" * 80
    assert static_check("def f(x):\n    return " + "-" * 100 + "x\n", StaticPolicy(max_depth=30)) == ("too_deep",)
    assert static_check(deep) == ()  # parentheses alone do not nest the tree
    assert static_check(f"s = '{'a' * 3000}'") == ("literal_too_long",)
    assert static_check(f"n = {10 ** 50}") == ("int_too_large",)
    assert static_check(12345) == ("code_too_long",)  # not a string


def test_forbidden_imports_names_and_attributes():
    flags = static_check("import os, math\nfrom subprocess import run\nfrom . import x\n")
    assert flags == ("forbidden_import:os", "forbidden_import:rsi", "forbidden_import:subprocess")
    assert static_check("def f(s):\n    return eval(s)\n") == ("forbidden_name:eval",)
    assert static_check("def f(o):\n    return o.__class__.__mro__\n") == ("forbidden_attr:__class__",
                                                                          "forbidden_attr:__mro__")
    assert static_check("f = open\n") == ("forbidden_name:open",)


def test_import_allow_list_blocks_everything_else():
    assert static_check("import numpy\n", DEFAULT_POLICY) == ()            # not on the deny-list
    assert static_check("import numpy\n", STRICT_POLICY) == ("forbidden_import:numpy",)
    assert static_check("import itertools, re\n", STRICT_POLICY) == ()


def test_private_attributes_can_be_forbidden():
    policy = StaticPolicy(forbid_private_attrs=True)
    assert static_check("def solve(tools):\n    return tools._world\n", policy) == ("forbidden_attr:_world",)
    assert static_check("def solve(tools):\n    return __debug__\n", policy) == ("forbidden_name:__debug__",)
    assert static_check("def solve(tools):\n    return tools.read_file('/a')\n", policy) == ()
    assert static_check("def solve(tools):\n    return tools._world\n") == ()   # off by default


def test_required_functions_and_definitions_only():
    assert static_check("def g():\n    pass\n", StaticPolicy(required_functions=("solve",))) == ("missing_function:solve",)
    # a nested or class-level definition does not count
    nested = "def g():\n    def solve():\n        pass\n"
    assert static_check(nested, StaticPolicy(required_functions=("solve",))) == ("missing_function:solve",)
    assert static_check("def solve():\n    return 1\nprint(solve())\n", STRICT_POLICY) == ("top_level_statement",)
    assert static_check("X = compute()\ndef solve():\n    return X\n", STRICT_POLICY) == ("top_level_statement",)
    assert static_check("for i in range(3):\n    pass\n", STRICT_POLICY) == ("top_level_statement",)
    assert static_check('"""Module docstring."""\nX = [1, 2]\ndef solve():\n    return X\n', STRICT_POLICY) == ()
    assert static_check('V = frozenset("aeiou")\nN = len(V) + 1\ndef solve():\n    return V\n', STRICT_POLICY) == ()
    assert static_check("X = [i for i in range(3)]\ndef solve():\n    return X\n", STRICT_POLICY) == (
        "top_level_statement",)
    assert static_check("X = sorted([3, 1], key=abs)\ndef solve():\n    return X\n", STRICT_POLICY) == (
        "top_level_statement",)


def test_async_and_global_are_rejected_by_default():
    assert static_check("async def f():\n    pass\n") == ("async_not_allowed",)
    assert static_check("def f():\n    global x\n    x = 1\n") == ("global_not_allowed",)
    assert static_check("def f():\n    global x\n    x = 1\n", StaticPolicy(allow_global=True)) == ()
