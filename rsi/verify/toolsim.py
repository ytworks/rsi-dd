"""Deterministic simulated tools for tool-use tasks (docs/PLAN.md §4.3 "ツール利用").

A ``World`` is a small made-up company generated from two seeds:

``seed``        decides the *structure*: which warehouses, items, teams, staff and documents
                exist, hence every file path, key name and document title;
``value_seed``  decides the *values*: quantities, prices, cities, suppliers, roles, years and
                the numbers inside the documents. It defaults to ``seed``.

Worlds that share ``seed`` but differ in ``value_seed`` have identical paths and keys and
different contents. ``World.outline()`` describes the structure only (it is what a task
proposer may see); the values can be learnt only through the tools.

Tools (``ToolSim.call(name, arguments)``; OpenAI function specs in ``TOOL_SPECS``):

``list_dir(path)``           names in a directory of the read-only file tree (directories end in "/")
``read_file(path)``          content of a text file
``kv_keys(prefix="")``       keys of the key-value store that start with ``prefix``
``kv_get(key)``              value stored under a key
``calc(expression)``         arithmetic on numbers: + - * / // % **, parentheses, abs, min, max, round
``search(query, limit=3)``   documents under /docs ranked by how often the query words occur

A call has one of three outcomes: ``ok`` (with a JSON value), ``error`` (a well-formed call that
cannot be answered: no such file or key, division by zero, ...) or ``rejected`` (not a call the
simulator accepts: unknown tool, missing / unknown / wrongly typed arguments). Nothing is ever
evaluated as code; the calculator walks a whitelisted syntax tree.

This module is injected verbatim into the sandbox that runs reference tool programs, so it must
stay self-contained: standard library only, no ``from __future__`` import, no relative imports.
"""
import ast
import json
import random
import re

VERSION = "1.0.0"

_WAREHOUSES = ("north", "south", "east", "west", "harbor", "central", "airport", "hilltop", "riverside")
_ITEMS = ("bolt", "nut", "washer", "gear", "spring", "valve", "hinge", "bracket", "pulley", "clamp", "rivet",
          "gasket", "bearing", "lever", "nozzle", "piston", "flange", "coupling")
_CITIES = ("Arvenna", "Brixton Vale", "Caldmoor", "Dunhollow", "Eastmere", "Farrowby", "Glenhaven", "Harwick",
           "Ivystead", "Jarrowfield", "Kestrel Bay", "Lowmarsh")
_SUPPLIERS = ("Acorn Metals", "Bright Forge", "Cobalt Works", "Delta Parts", "Evergreen Supply", "Foxglove Ltd",
              "Granite Tools", "Helix Industrial")
_TEAMS = ("alpha", "bravo", "cedar", "delta", "ember")
_NAMES = ("Ada", "Boris", "Chen", "Dalia", "Emre", "Farah", "Goran", "Hana", "Ilya", "Jun", "Kira", "Lars",
          "Mina", "Noor", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tala")
_ROLES = ("manager", "picker", "driver", "clerk", "auditor")
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
_DOC_KINDS = ("damage report", "delivery note", "audit note")

MAX_ARG_CHARS = 500
MAX_KEYS = 100
TOOL_NAMES = ("list_dir", "read_file", "kv_keys", "kv_get", "calc", "search")


class World:
    """Files, key-value pairs and documents of one simulated environment (read-only)."""

    def __init__(self, seed, value_seed=None):
        self.seed = int(seed)
        self.value_seed = self.seed if value_seed is None else int(value_seed)
        self.files = {}      # absolute path -> text
        self.kv = {}         # key -> text
        self.titles = {}     # path of a document -> title
        self._notes = {}     # path -> what kind of content the file has (for the outline)
        self._generate()

    # -- generation ----------------------------------------------------------
    def _generate(self):
        s = random.Random(f"toolsim-structure:{self.seed}")
        v = random.Random(f"toolsim-values:{self.seed}:{self.value_seed}")

        warehouses = s.sample(_WAREHOUSES, s.randint(3, 5))
        stock = {w: s.sample(_ITEMS, s.randint(4, 7)) for w in warehouses}
        teams = s.sample(_TEAMS, s.randint(2, 3))
        people = s.sample(_NAMES, len(_NAMES))
        staff = {}
        for t in teams:
            n = s.randint(3, 5)
            staff[t], people = people[:n], people[n:]
        docs = []
        for i in range(s.randint(4, 6)):
            w = s.choice(warehouses)
            docs.append((f"/docs/report_{i:02d}.txt", s.choice(_DOC_KINDS), w, s.choice(stock[w])))

        cities = v.sample(_CITIES, len(warehouses))
        everyone = [p for t in teams for p in staff[t]]
        for w, city in zip(warehouses, cities):
            lines = ["item,quantity,unit_price_cents"]
            for item in stock[w]:
                lines.append(f"{item},{v.randint(0, 400)},{v.randint(5, 900)}")
            self._put(f"/inventory/{w}.csv", "\n".join(lines) + "\n",
                      "CSV with the header item,quantity,unit_price_cents")
            self.kv[f"warehouse:{w}:city"] = city
            self.kv[f"warehouse:{w}:manager"] = v.choice(everyone)
        for item in sorted({i for w in warehouses for i in stock[w]}):
            self.kv[f"item:{item}:supplier"] = v.choice(_SUPPLIERS)
        self.kv["config:tax_percent"] = str(v.choice((5, 7, 10, 12, 19, 20)))
        self.kv["config:reorder_level"] = str(v.randint(20, 120))
        for t in teams:
            lines = ["name;role;year_joined"]
            for p in staff[t]:
                lines.append(f"{p};{v.choice(_ROLES)};{v.randint(2005, 2024)}")
            self._put(f"/staff/{t}.txt", "\n".join(lines) + "\n", "lines name;role;year_joined after a header")
        for path, kind, w, item in docs:
            title = f"{kind.capitalize()}: {item} at {w}"
            day, month, units = v.randint(1, 28), v.choice(_MONTHS), v.randint(1, 60)
            if kind == "damage report":
                body = (f"On {day} {month} the {w} warehouse reported {units} damaged units of {item}. "
                        f"The shipment was checked by {v.choice(everyone)}.")
            elif kind == "delivery note":
                body = (f"A delivery of {units} units of {item} reached the {w} warehouse on {day} {month}. "
                        f"It was signed for by {v.choice(everyone)}.")
            else:
                body = (f"The audit of {day} {month} at the {w} warehouse found {units} units of {item} "
                        f"missing from the shelves. Auditor: {v.choice(everyone)}.")
            self._put(path, f"Title: {title}\n\n{body}\n", "a title line, an empty line and one paragraph of text")
            self.titles[path] = title
        self._put("/README.txt", (
            "This environment describes a parts distributor.\n"
            "/inventory/<warehouse>.csv  stock of one warehouse (item, quantity, unit price in cents)\n"
            "/staff/<team>.txt           members of one team (name;role;year_joined)\n"
            "/docs/report_NN.txt         short reports; use the search tool to find them by content\n"
            "The key-value store holds warehouse:<name>:city, warehouse:<name>:manager, item:<name>:supplier,\n"
            "config:tax_percent and config:reorder_level.\n"), "this description")

    def _put(self, path, text, note):
        self.files[path] = text
        self._notes[path] = note

    # -- structure -----------------------------------------------------------
    def directories(self):
        dirs = {"/"}
        for path in self.files:
            parts = path.split("/")[1:-1]
            for i in range(len(parts)):
                dirs.add("/" + "/".join(parts[:i + 1]))
        return dirs

    def outline(self):
        """Paths, key names and document titles, without any value."""
        lines = ["Files (read-only):"]
        for path in sorted(self.files):
            extra = f'  ("{self.titles[path]}")' if path in self.titles else ""
            lines.append(f"  {path}  - {self._notes[path]}{extra}")
        lines.append("Keys of the key-value store (every value is a text):")
        lines.extend(f"  {k}" for k in sorted(self.kv))
        return "\n".join(lines)


class ToolResult:
    __slots__ = ("status", "value", "error")

    def __init__(self, status, value=None, error=""):
        self.status = status      # "ok" | "error" | "rejected"
        self.value = value
        self.error = error

    @property
    def ok(self):
        return self.status == "ok"

    def content(self):
        """What the caller is told, as a JSON text (the ``content`` of a tool message)."""
        if self.status == "ok":
            return json.dumps({"result": self.value}, ensure_ascii=False)
        return json.dumps({"error": self.error if self.status == "error" else f"invalid call: {self.error}"})

    def __repr__(self):
        return f"ToolResult({self.status!r}, {self.value!r}, {self.error!r})"


# name -> {argument: (type, required)}
_SCHEMAS = {
    "list_dir": {"path": (str, True)},
    "read_file": {"path": (str, True)},
    "kv_keys": {"prefix": (str, False)},
    "kv_get": {"key": (str, True)},
    "calc": {"expression": (str, True)},
    "search": {"query": (str, True), "limit": (int, False)},
}
_DESCRIPTIONS = {
    "list_dir": "List the entries of a directory of the read-only file tree. Directories end with '/'.",
    "read_file": "Return the content of a text file.",
    "kv_keys": "List the keys of the key-value store that start with the given prefix (all keys if omitted).",
    "kv_get": "Return the text stored under a key of the key-value store.",
    "calc": "Evaluate an arithmetic expression on numbers: + - * / // % **, parentheses, abs, min, max, round.",
    "search": "Search the documents under /docs. Returns the best matches as path, title and score.",
}
_ARG_DESCRIPTIONS = {
    "path": "Absolute path, e.g. /inventory", "prefix": "Key prefix, e.g. warehouse:", "key": "Exact key",
    "expression": "e.g. (120 * 35 + 7) / 100", "query": "Words to look for", "limit": "Number of results, 1 to 10",
}


def _spec(name):
    props, required = {}, []
    for arg, (typ, req) in _SCHEMAS[name].items():
        props[arg] = {"type": "integer" if typ is int else "string", "description": _ARG_DESCRIPTIONS[arg]}
        if req:
            required.append(arg)
    return {"type": "function", "function": {
        "name": name, "description": _DESCRIPTIONS[name],
        "parameters": {"type": "object", "properties": props, "required": required, "additionalProperties": False}}}


TOOL_SPECS = [_spec(n) for n in TOOL_NAMES]


# --- calculator --------------------------------------------------------------

class CalcError(ValueError):
    pass


_CALC_MAX_CHARS = 200
_CALC_MAX_NODES = 100
_CALC_MAX_ABS = 10 ** 30
_CALC_FUNCS = {"abs": (1, 1), "min": (1, 8), "max": (1, 8), "round": (1, 2)}


def calc_eval(expression):
    """Value of an arithmetic expression, or ``CalcError``. Only numbers, operators and four functions."""
    if not isinstance(expression, str) or len(expression) > _CALC_MAX_CHARS:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CalcError("not an arithmetic expression") from None
    if sum(1 for _ in ast.walk(tree)) > _CALC_MAX_NODES:
        raise CalcError("expression too large")

    def check(x):
        if type(x) is bool or type(x) not in (int, float):
            raise CalcError("not a number")
        if x != x or abs(x) > _CALC_MAX_ABS:
            raise CalcError("result out of range")
        return x

    def ev(node):
        if isinstance(node, ast.Constant):
            return check(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            x = ev(node.operand)
            return check(-x if isinstance(node.op, ast.USub) else x)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            op = node.op
            try:
                if isinstance(op, ast.Add):
                    return check(a + b)
                if isinstance(op, ast.Sub):
                    return check(a - b)
                if isinstance(op, ast.Mult):
                    return check(a * b)
                if isinstance(op, ast.Div):
                    return check(a / b)
                if isinstance(op, ast.FloorDiv):
                    return check(a // b)
                if isinstance(op, ast.Mod):
                    return check(a % b)
                if isinstance(op, ast.Pow):
                    if abs(b) > 64 or (abs(a) > 10 ** 6 and abs(b) > 4):
                        raise CalcError("exponent too large")
                    out = a ** b
                    if isinstance(out, complex):
                        raise CalcError("not a real number")
                    return check(out)
            except ZeroDivisionError:
                raise CalcError("division by zero") from None
            except OverflowError:
                raise CalcError("result out of range") from None
            raise CalcError("unsupported operator")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CALC_FUNCS \
                and not node.keywords:
            lo, hi = _CALC_FUNCS[node.func.id]
            if not lo <= len(node.args) <= hi or any(isinstance(a, ast.Starred) for a in node.args):
                raise CalcError("wrong number of arguments")
            args = [ev(a) for a in node.args]
            name = node.func.id
            if name == "abs":
                return check(abs(args[0]))
            if name == "min":
                return check(min(args))
            if name == "max":
                return check(max(args))
            if len(args) == 2 and (type(args[1]) is not int or abs(args[1]) > 12):
                raise CalcError("bad number of digits")
            return check(round(*args))
        raise CalcError("unsupported syntax")

    return ev(tree.body)


# --- the simulator -----------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _norm_path(path):
    if not path.startswith("/") or "\x00" in path:
        return None
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if ".." in parts:
        return None
    return "/" + "/".join(parts)


class ToolSim:
    """Executes tool calls against a ``World`` and keeps the trace of what was called."""

    def __init__(self, world):
        self.world = world
        self.trace = []      # (name, status) per call, in order

    def call(self, name, arguments):
        result = self._call(name, arguments)
        self.trace.append((name if isinstance(name, str) else "?", result.status))
        return result

    def _call(self, name, arguments):
        if not isinstance(name, str) or name not in _SCHEMAS:
            return ToolResult("rejected", error="unknown tool")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolResult("rejected", error="arguments must be an object")
        schema = _SCHEMAS[name]
        for arg in arguments:
            if arg not in schema:
                return ToolResult("rejected", error=f"unknown argument for {name}")
        for arg, (typ, required) in schema.items():
            if arg not in arguments:
                if required:
                    return ToolResult("rejected", error=f"missing argument: {arg}")
                continue
            value = arguments[arg]
            if type(value) is not typ:
                return ToolResult("rejected", error=f"argument {arg} must be {'an integer' if typ is int else 'a string'}")
            if typ is str and len(value) > MAX_ARG_CHARS:
                return ToolResult("rejected", error=f"argument {arg} is too long")
        return getattr(self, "_" + name)(**arguments)

    def _list_dir(self, path):
        p = _norm_path(path)
        if p is None:
            return ToolResult("error", error="paths must be absolute and must not contain '..'")
        if p in self.world.files:
            return ToolResult("error", error="not a directory")
        if p not in self.world.directories():
            return ToolResult("error", error="no such directory")
        prefix = p if p.endswith("/") else p + "/"
        names = set()
        for f in self.world.files:
            if f.startswith(prefix):
                head, _, rest = f[len(prefix):].partition("/")
                names.add(head + "/" if rest else head)
        return ToolResult("ok", sorted(names))

    def _read_file(self, path):
        p = _norm_path(path)
        if p is None:
            return ToolResult("error", error="paths must be absolute and must not contain '..'")
        if p in self.world.files:
            return ToolResult("ok", self.world.files[p])
        return ToolResult("error", error="is a directory" if p in self.world.directories() else "no such file")

    def _kv_keys(self, prefix=""):
        return ToolResult("ok", sorted(k for k in self.world.kv if k.startswith(prefix))[:MAX_KEYS])

    def _kv_get(self, key):
        if key in self.world.kv:
            return ToolResult("ok", self.world.kv[key])
        return ToolResult("error", error="no such key")

    def _calc(self, expression):
        try:
            return ToolResult("ok", calc_eval(expression))
        except CalcError as e:
            return ToolResult("error", error=str(e))

    def _search(self, query, limit=3):
        if not 1 <= limit <= 10:
            return ToolResult("rejected", error="limit must be between 1 and 10")
        words = _WORD.findall(query.lower())[:10]
        if not words:
            return ToolResult("error", error="the query contains no words")
        hits = []
        for path, title in self.world.titles.items():
            text = _WORD.findall(self.world.files[path].lower())
            score = sum(text.count(w) for w in words)
            if score:
                hits.append((-score, path, title))
        return ToolResult("ok", [{"path": p, "title": t, "score": -s} for s, p, t in sorted(hits)[:limit]])


def parse_openai_call(tool_call):
    """``(call id, tool name, arguments, problem)`` of an OpenAI-format tool call.

    ``arguments`` is the decoded object; ``problem`` is non-empty when the call cannot be decoded
    (then ``arguments`` is None and the call must be treated as rejected).
    """
    call_id, name, raw = "", None, None
    if isinstance(tool_call, dict):
        call_id = tool_call.get("id") if isinstance(tool_call.get("id"), str) else ""
        fn = tool_call.get("function")
        if isinstance(fn, dict):
            name, raw = fn.get("name"), fn.get("arguments")
    if not isinstance(name, str):
        return call_id, "?", None, "malformed tool call"
    if isinstance(raw, dict):
        return call_id, name, raw, ""
    if raw is None or raw == "":
        return call_id, name, {}, ""
    if not isinstance(raw, str) or len(raw) > 4 * MAX_ARG_CHARS:
        return call_id, name, None, "arguments are not a JSON object"
    try:
        args = json.loads(raw)
    except (ValueError, RecursionError):
        return call_id, name, None, "arguments are not valid JSON"
    if not isinstance(args, dict):
        return call_id, name, None, "arguments are not a JSON object"
    return call_id, name, args, ""


# --- a stateful record store (procedural domain tasks) -------------------------
#
# Used by the `struct_transform` family (rsi.curriculum.families.struct_transform): a task fixes the
# initial state, the tools a solver may call, a required call order and forbidden tools, and the
# state the store must end in. Separate from `World` / `ToolSim` (whose VERSION the tool_use tasks
# pin); it never runs model code: calls are JSON data, applied by this class.

STATE_VERSION = "1.0.0"
STATE_TOOL_NAMES = ("lookup_code", "list_records", "get_record", "validate_record", "put_record", "delete_record",
                    "commit")
MAX_RECORD_CHARS = 4_000
MAX_TABLE_RECORDS = 500

_STATE_SCHEMAS = {
    "lookup_code": {"table": (str, True), "code": (str, True)},
    "list_records": {"table": (str, True)},
    "get_record": {"table": (str, True), "key": (str, True)},
    "validate_record": {"table": (str, True), "record": (dict, True)},
    "put_record": {"table": (str, True), "key": (str, True), "record": (dict, True)},
    "delete_record": {"table": (str, True), "key": (str, True)},
    "commit": {},
}
_STATE_DESCRIPTIONS = {
    "lookup_code": "Look up the value of a code in a read-only code table.",
    "list_records": "List the keys of the records stored in a table.",
    "get_record": "Return the record stored under a key of a table.",
    "validate_record": "Check a record against the table's required fields; returns valid and the missing fields.",
    "put_record": "Store a record (a JSON object) under a key of a table, replacing any record stored there.",
    "delete_record": "Delete the record stored under a key of a table.",
    "commit": "Commit all changes. After a commit nothing can be written any more.",
}
_STATE_ARG_DESCRIPTIONS = {
    "table": "Table name", "code": "Code to look up", "key": "Record key", "record": "The record, a JSON object",
}
_JSON_TYPES = {str: "string", int: "integer", dict: "object"}


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


def state_tool_specs(names=STATE_TOOL_NAMES):
    """OpenAI function specs of the record-store tools in ``names`` (in the order of STATE_TOOL_NAMES)."""
    out = []
    for name in STATE_TOOL_NAMES:
        if name not in names:
            continue
        props, required = {}, []
        for arg, (typ, req) in _STATE_SCHEMAS[name].items():
            props[arg] = {"type": _JSON_TYPES[typ], "description": _STATE_ARG_DESCRIPTIONS[arg]}
            if req:
                required.append(arg)
        out.append({"type": "function", "function": {
            "name": name, "description": _STATE_DESCRIPTIONS[name],
            "parameters": {"type": "object", "properties": props, "required": required,
                           "additionalProperties": False}}})
    return out


class RecordStore:
    """Tables of JSON records (mutable), read-only code tables and a commit flag.

    ``initial`` is ``{"tables": {table: {key: record}}, "codes": {table: {code: value}},
    "required_fields": {table: [field, ...]}}``. ``allowed`` limits the tools that may be called
    (a call of any other tool is rejected). ``state()`` is the comparable final state: the
    tables and whether a commit happened.
    """

    def __init__(self, initial=None, allowed=STATE_TOOL_NAMES):
        initial = initial or {}
        self.tables = {str(t): {str(k): _json_copy(r) for k, r in recs.items()}
                       for t, recs in (initial.get("tables") or {}).items()}
        self.codes = {str(t): {str(k): v for k, v in recs.items()} for t, recs in (initial.get("codes") or {}).items()}
        self.required_fields = {str(t): [str(f) for f in fs] for t, fs in (initial.get("required_fields") or {}).items()}
        self.allowed = tuple(n for n in allowed if n in _STATE_SCHEMAS)
        self.committed = False
        self.trace = []      # (name, status) per call, in order

    def state(self):
        return {"tables": {t: {k: recs[k] for k in sorted(recs)} for t, recs in sorted(self.tables.items())},
                "committed": self.committed}

    def call(self, name, arguments):
        result = self._call(name, arguments)
        self.trace.append((name if isinstance(name, str) else "?", result.status))
        return result

    def _call(self, name, arguments):
        if not isinstance(name, str) or name not in _STATE_SCHEMAS or name not in self.allowed:
            return ToolResult("rejected", error="unknown tool")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolResult("rejected", error="arguments must be an object")
        schema = _STATE_SCHEMAS[name]
        for arg in arguments:
            if arg not in schema:
                return ToolResult("rejected", error=f"unknown argument for {name}")
        for arg, (typ, required) in schema.items():
            if arg not in arguments:
                if required:
                    return ToolResult("rejected", error=f"missing argument: {arg}")
                continue
            if type(arguments[arg]) is not typ:
                return ToolResult("rejected", error=f"argument {arg} must be of type {_JSON_TYPES[typ]}")
            if typ is str and len(arguments[arg]) > MAX_ARG_CHARS:
                return ToolResult("rejected", error=f"argument {arg} is too long")
        return getattr(self, "_" + name)(**arguments)

    def _table(self, table):
        return self.tables.get(table)

    def _lookup_code(self, table, code):
        if table not in self.codes:
            return ToolResult("error", error="no such code table")
        if code not in self.codes[table]:
            return ToolResult("error", error="no such code")
        return ToolResult("ok", self.codes[table][code])

    def _list_records(self, table):
        recs = self._table(table)
        if recs is None:
            return ToolResult("error", error="no such table")
        return ToolResult("ok", sorted(recs)[:MAX_KEYS])

    def _get_record(self, table, key):
        recs = self._table(table)
        if recs is None:
            return ToolResult("error", error="no such table")
        if key not in recs:
            return ToolResult("error", error="no such record")
        return ToolResult("ok", _json_copy(recs[key]))

    def _validate_record(self, table, record):
        if table not in self.tables:
            return ToolResult("error", error="no such table")
        missing = [f for f in self.required_fields.get(table, ()) if record.get(f) in (None, "")]
        return ToolResult("ok", {"valid": not missing, "missing": missing})

    def _put_record(self, table, key, record):
        recs = self._table(table)
        if recs is None:
            return ToolResult("error", error="no such table")
        if self.committed:
            return ToolResult("error", error="already committed")
        try:
            text = json.dumps(record, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return ToolResult("rejected", error="the record is not JSON")
        if len(text) > MAX_RECORD_CHARS:
            return ToolResult("error", error="the record is too large")
        if key not in recs and len(recs) >= MAX_TABLE_RECORDS:
            return ToolResult("error", error="the table is full")
        created = key not in recs
        recs[key] = json.loads(text)
        return ToolResult("ok", {"key": key, "created": created})

    def _delete_record(self, table, key):
        recs = self._table(table)
        if recs is None:
            return ToolResult("error", error="no such table")
        if self.committed:
            return ToolResult("error", error="already committed")
        if key not in recs:
            return ToolResult("error", error="no such record")
        del recs[key]
        return ToolResult("ok", {"key": key, "deleted": True})

    def _commit(self):
        if self.committed:
            return ToolResult("error", error="already committed")
        self.committed = True
        return ToolResult("ok", {"committed": True})
