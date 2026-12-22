import json

import pytest

from rsi.verify import toolsim as ts


def test_world_is_a_function_of_its_seeds():
    a, b = ts.World(5), ts.World(5)
    assert a.files == b.files and a.kv == b.kv and a.titles == b.titles
    other = ts.World(6)
    assert set(other.files) != set(a.files) or other.kv != a.kv
    assert ts.World(5, 5).files == a.files            # value_seed defaults to seed


def test_sibling_worlds_share_structure_but_not_values():
    a, b = ts.World(5), ts.World(5, value_seed=99)
    assert set(a.files) == set(b.files) and set(a.kv) == set(b.kv) and a.titles == b.titles
    assert a.outline() == b.outline()
    inventory = [p for p in a.files if p.startswith("/inventory/")]
    assert inventory and any(a.files[p] != b.files[p] for p in inventory)
    assert a.kv != b.kv
    assert a.files["/README.txt"] == b.files["/README.txt"]
    # the header rows (structure) agree line by line, the numbers do not
    for p in inventory:
        rows_a, rows_b = a.files[p].splitlines(), b.files[p].splitlines()
        assert [r.split(",")[0] for r in rows_a] == [r.split(",")[0] for r in rows_b]


def test_outline_shows_names_and_no_values():
    w = ts.World(11)
    outline = w.outline()
    for path in w.files:
        assert path in outline
    for key, value in w.kv.items():
        assert key in outline
        if not key.startswith("config:"):
            assert value not in outline
    quantities = {row.split(",")[1] for p in w.files if p.startswith("/inventory/")
                  for row in w.files[p].splitlines()[1:]}
    numbers_in_outline = set(__import__("re").findall(r"\d+", outline))
    assert not {q for q in quantities if len(q) >= 3} & numbers_in_outline


def test_file_tools():
    w = ts.World(5)
    sim = ts.ToolSim(w)
    root = sim.call("list_dir", {"path": "/"})
    assert root.ok and root.value == ["README.txt", "docs/", "inventory/", "staff/"]
    inv = sim.call("list_dir", {"path": "/inventory/"}).value
    assert inv and all(n.endswith(".csv") for n in inv)
    content = sim.call("read_file", {"path": f"/inventory/{inv[0]}"})
    assert content.ok and content.value.startswith("item,quantity,unit_price_cents\n")
    assert sim.call("read_file", {"path": f"//inventory/./{inv[0]}"}).value == content.value
    assert sim.call("read_file", {"path": "/inventory"}).error == "is a directory"
    assert sim.call("read_file", {"path": "/nope.txt"}).status == "error"
    assert sim.call("list_dir", {"path": "/README.txt"}).error == "not a directory"
    assert sim.call("list_dir", {"path": "/nope"}).error == "no such directory"
    for bad in ("inventory", "/inventory/../README.txt", "../etc/passwd", ""):
        assert sim.call("read_file", {"path": bad}).status == "error", bad
        assert sim.call("list_dir", {"path": bad}).status == "error", bad
    assert [s for _, s in sim.trace].count("ok") == 4


def test_key_value_tools():
    w = ts.World(5)
    sim = ts.ToolSim(w)
    keys = sim.call("kv_keys", {}).value
    assert keys == sorted(w.kv) and sim.call("kv_keys", {"prefix": "config:"}).value == [
        "config:reorder_level", "config:tax_percent"]
    assert sim.call("kv_keys", {"prefix": "zzz"}).value == []
    assert sim.call("kv_get", {"key": keys[0]}).value == w.kv[keys[0]]
    missing = sim.call("kv_get", {"key": "nope"})
    assert missing.status == "error" and json.loads(missing.content()) == {"error": "no such key"}


def test_calculator_evaluates_arithmetic_only():
    for expr, value in {"1 + 2 * 3": 7, "(1 + 2) * 3": 9, "7 // 2": 3, "7 % 4": 3, "2 ** 10": 1024, "-3 + +5": 2,
                        "10 / 4": 2.5, "abs(-3)": 3, "min(4, 2, 8)": 2, "max(1.5, 2)": 2, "round(2.567, 2)": 2.57,
                        "round(7 / 2)": 4, " 120 * 35 ": 4200}.items():
        assert ts.calc_eval(expr) == value, expr
    for bad in ["__import__('os')", "open('/etc/passwd')", "x + 1", "'a' * 3", "[1, 2]", "1 if 1 else 2",
                "lambda: 1", "1 < 2", "True + 1", "(1).real", "9 ** 999", "2 ** 0.5 ** -9999", "1 / 0", "5 % 0",
                "10 ** 40", "(-8) ** 0.5", "abs()", "round(1.5, 99)", "sum([1])", "min(*[1, 2])", "1 +" * 200 + "1",
                "", "1; 2", "max(1, key=abs)", 12]:
        with pytest.raises(ts.CalcError):
            ts.calc_eval(bad)
    sim = ts.ToolSim(ts.World(1))
    assert sim.call("calc", {"expression": "6 * 7"}).value == 42
    assert sim.call("calc", {"expression": "1 / 0"}).error == "division by zero"


def test_search_ranks_documents_by_word_counts():
    w = ts.World(5)
    sim = ts.ToolSim(w)
    path, title = sorted(w.titles.items())[0]
    hits = sim.call("search", {"query": title, "limit": 2}).value
    assert len(hits) <= 2 and hits[0]["path"] == path and hits[0]["title"] == title
    assert all(set(h) == {"path", "title", "score"} for h in hits)
    assert hits == sorted(hits, key=lambda h: (-h["score"], h["path"]))
    assert sim.call("search", {"query": "zebra xylophone"}).value == []
    assert sim.call("search", {"query": "?!"}).status == "error"
    assert sim.call("search", {"query": "warehouse", "limit": 0}).status == "rejected"
    assert len(sim.call("search", {"query": "warehouse", "limit": 10}).value) == len(w.titles)


def test_malformed_calls_are_rejected_not_executed():
    sim = ts.ToolSim(ts.World(5))
    for name, args in [("delete_file", {"path": "/"}), (None, {}), ("read_file", {}), ("read_file", {"path": 3}),
                       ("read_file", {"path": "/README.txt", "mode": "w"}), ("read_file", ["/README.txt"]),
                       ("read_file", "/README.txt"), ("search", {"query": "x", "limit": "3"}),
                       ("search", {"query": "x", "limit": True}), ("kv_get", {"key": "k" * 501}),
                       ("_call", {}), ("__init__", {}), ("world", {})]:
        res = sim.call(name, args)
        assert res.status == "rejected" and not res.ok, (name, args)
        assert json.loads(res.content())["error"].startswith("invalid call: ")
    assert [s for _, s in sim.trace] == ["rejected"] * 13
    assert sim.call("kv_keys", None).ok                      # no arguments at all is fine when none is required


def test_tool_specs_follow_the_openai_format():
    assert [s["function"]["name"] for s in ts.TOOL_SPECS] == list(ts.TOOL_NAMES)
    for spec in ts.TOOL_SPECS:
        fn = spec["function"]
        assert spec["type"] == "function" and fn["description"] and fn["parameters"]["type"] == "object"
        assert set(fn["parameters"]["required"]) <= set(fn["parameters"]["properties"])
    json.dumps(ts.TOOL_SPECS)
    search = next(s for s in ts.TOOL_SPECS if s["function"]["name"] == "search")["function"]["parameters"]
    assert search["required"] == ["query"] and search["properties"]["limit"]["type"] == "integer"


def test_parse_openai_call():
    ok = {"id": "c1", "type": "function", "function": {"name": "kv_get", "arguments": '{"key": "a"}'}}
    assert ts.parse_openai_call(ok) == ("c1", "kv_get", {"key": "a"}, "")
    assert ts.parse_openai_call({"function": {"name": "kv_keys", "arguments": ""}}) == ("", "kv_keys", {}, "")
    assert ts.parse_openai_call({"function": {"name": "kv_keys", "arguments": {"prefix": "x"}}})[2] == {"prefix": "x"}
    assert ts.parse_openai_call({"id": "c", "function": {"name": "kv_get", "arguments": "{oops"}})[3] \
        == "arguments are not valid JSON"
    assert ts.parse_openai_call({"function": {"name": "kv_get", "arguments": "[1]"}})[3] \
        == "arguments are not a JSON object"
    assert ts.parse_openai_call({"function": {"arguments": "{}"}})[1:] == ("?", None, "malformed tool call")
    assert ts.parse_openai_call("kv_get")[3] == "malformed tool call"


def test_module_is_self_contained_for_injection_into_the_sandbox():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(ts))
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"ast", "json", "random", "re"}
    assert not any(isinstance(n, ast.ImportFrom) for n in ast.walk(tree))
