"""A small, strict JSON Schema checker (the image has no ``jsonschema`` package).

``check_schema(schema)`` lists what is wrong with a schema: an unknown keyword is an error (a typo
such as ``requried`` would otherwise make every instance valid), as are wrong value types, invalid
regular expressions and ``$ref`` targets that do not resolve. ``validate(instance, schema)`` lists
where an instance breaks the schema, each message starting with a JSON pointer.

Supported (drafts 7 / 2019-09 / 2020-12 core): boolean schemas, ``type``, ``enum``, ``const``, the
numeric, string, array and object keywords, ``allOf`` / ``anyOf`` / ``oneOf`` / ``not``,
``if`` / ``then`` / ``else``, ``format`` (``date`` and ``date-time`` are checked, other formats are
annotations) and local ``$ref`` (``#``, ``#/$defs/...``, ``#/definitions/...``).
"""
from __future__ import annotations

import datetime
import math
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

__all__ = ["check_schema", "validate"]

TYPES = ("null", "boolean", "object", "array", "number", "integer", "string")
_ANNOTATIONS = {"$schema", "$id", "$comment", "title", "description", "default", "examples", "deprecated",
                "readOnly", "writeOnly", "$defs", "definitions", "$anchor"}
_SCHEMA_KEYS = {"not", "if", "then", "else", "additionalProperties", "propertyNames", "contains", "items"}
_SCHEMA_LISTS = {"allOf", "anyOf", "oneOf", "prefixItems"}
_SCHEMA_MAPS = {"properties", "patternProperties", "$defs", "definitions"}
_NONNEG_INT = {"minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"}
_NUMBERS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
_KNOWN = (_ANNOTATIONS | _SCHEMA_KEYS | _SCHEMA_LISTS | _SCHEMA_MAPS | _NONNEG_INT | _NUMBERS
          | {"type", "enum", "const", "pattern", "format", "required", "uniqueItems", "$ref"})


def _is_number(v: Any) -> bool:
    return type(v) is int or (type(v) is float and math.isfinite(v))


def _resolve(root: Any, ref: str) -> Any:
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise KeyError(f"only local references are supported, got {ref!r}")
    node = root
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            raise KeyError(f"$ref {ref!r} does not resolve")
        node = node[part]
    return node


def check_schema(schema: Any) -> list[str]:
    """Problems of ``schema`` (empty: usable)."""
    out: list[str] = []

    def walk(node: Any, where: str) -> None:
        if isinstance(node, bool):
            return
        if not isinstance(node, Mapping):
            out.append(f"{where or '/'}: a schema is an object or a boolean, got {type(node).__name__}")
            return
        for key, val in node.items():
            at = f"{where}/{key}"
            if key not in _KNOWN:
                out.append(f"{at}: unknown keyword")
            elif key == "type":
                names = [val] if isinstance(val, str) else val
                if not isinstance(names, list) or not names or any(n not in TYPES for n in names):
                    out.append(f"{at}: must be one of {TYPES} or a non-empty list of them")
            elif key == "enum":
                if not isinstance(val, list) or not val:
                    out.append(f"{at}: must be a non-empty list")
            elif key in _NONNEG_INT:
                if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                    out.append(f"{at}: must be a non-negative integer")
            elif key in _NUMBERS:
                if not _is_number(val) or (key == "multipleOf" and val <= 0):
                    out.append(f"{at}: must be a number" + (" > 0" if key == "multipleOf" else ""))
            elif key == "pattern":
                try:
                    re.compile(val)
                except (re.error, TypeError) as e:
                    out.append(f"{at}: not a regular expression ({e})")
            elif key == "format" or key == "$ref":
                if not isinstance(val, str):
                    out.append(f"{at}: must be a string")
                elif key == "$ref":
                    try:
                        _resolve(schema, val)
                    except KeyError as e:
                        out.append(f"{at}: {e.args[0]}")
            elif key == "required":
                if not isinstance(val, list) or any(not isinstance(v, str) for v in val) or len(set(val)) != len(val):
                    out.append(f"{at}: must be a list of distinct strings")
            elif key == "uniqueItems":
                if not isinstance(val, bool):
                    out.append(f"{at}: must be true or false")
            elif key in _SCHEMA_KEYS:
                if key == "items" and isinstance(val, list):  # draft 7 tuple form
                    for i, sub in enumerate(val):
                        walk(sub, f"{at}/{i}")
                else:
                    walk(val, at)
            elif key in _SCHEMA_LISTS:
                if not isinstance(val, list) or not val:
                    out.append(f"{at}: must be a non-empty list of schemas")
                else:
                    for i, sub in enumerate(val):
                        walk(sub, f"{at}/{i}")
            elif key in _SCHEMA_MAPS:
                if not isinstance(val, Mapping):
                    out.append(f"{at}: must be an object of schemas")
                else:
                    for name, sub in val.items():
                        if key == "patternProperties":
                            try:
                                re.compile(name)
                            except re.error as e:
                                out.append(f"{at}/{name}: not a regular expression ({e})")
                        walk(sub, f"{at}/{name}")

    walk(schema, "")
    return out


def _type_ok(value: Any, name: str) -> bool:
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "object":
        return isinstance(value, Mapping)
    if name == "array":
        return isinstance(value, list | tuple)
    if name == "string":
        return isinstance(value, str)
    if name == "number":
        return _is_number(value)
    if name == "integer":
        return _is_number(value) and (isinstance(value, int) or (math.isfinite(value) and float(value).is_integer()))
    return False


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if _is_number(a) and _is_number(b):
        return a == b
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _format_ok(value: Any, fmt: str) -> bool:
    if not isinstance(value, str):
        return True
    try:
        if fmt == "date":
            datetime.date.fromisoformat(value)
            return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", value))
        if fmt == "date-time":
            datetime.datetime.fromisoformat(value)
            return "T" in value or " " in value
    except ValueError:
        return False
    return True


def validate(instance: Any, schema: Any) -> list[str]:
    """Where ``instance`` breaks ``schema`` (empty: valid). Assumes ``check_schema(schema) == []``."""
    out: list[str] = []

    # json.loads can return infinities even for a syntactically valid
    # number (e.g. 1e400). Check unrestricted and extra properties too.
    todo = [(instance, "")]
    while todo:
        val, path = todo.pop()
        if isinstance(val, float) and not math.isfinite(val):
            return [f"{path or '/'}: not a finite JSON number"]
        if isinstance(val, Mapping):
            todo.extend((v, f"{path}/{k}") for k, v in val.items())
        elif isinstance(val, list | tuple):
            todo.extend((v, f"{path}/{k}") for k, v in enumerate(val))

    def _walk(value: Any, node: Any, where: str, errs: list[str]) -> None:
        here = where or "/"
        if node is True:
            return
        if node is False:
            errs.append(f"{here}: no value is allowed here")
            return
        if "$ref" in node:
            _walk(value, _resolve(schema, node["$ref"]), where, errs)
        if "type" in node:
            names = [node["type"]] if isinstance(node["type"], str) else node["type"]
            if not any(_type_ok(value, n) for n in names):
                errs.append(f"{here}: expected {' or '.join(names)}, got {type(value).__name__}")
                return
        if "enum" in node and not any(_equal(value, e) for e in node["enum"]):
            errs.append(f"{here}: not one of the allowed values")
        if "const" in node and not _equal(value, node["const"]):
            errs.append(f"{here}: not the required constant")
        if _is_number(value):
            if "minimum" in node and value < node["minimum"]:
                errs.append(f"{here}: below the minimum {node['minimum']}")
            if "maximum" in node and value > node["maximum"]:
                errs.append(f"{here}: above the maximum {node['maximum']}")
            if "exclusiveMinimum" in node and value <= node["exclusiveMinimum"]:
                errs.append(f"{here}: not above {node['exclusiveMinimum']}")
            if "exclusiveMaximum" in node and value >= node["exclusiveMaximum"]:
                errs.append(f"{here}: not below {node['exclusiveMaximum']}")
            if "multipleOf" in node:
                q = Fraction(value) / Fraction(node["multipleOf"])
                if abs(q - round(q)) > 1e-9:
                    errs.append(f"{here}: not a multiple of {node['multipleOf']}")
        if isinstance(value, str):
            if "minLength" in node and len(value) < node["minLength"]:
                errs.append(f"{here}: shorter than {node['minLength']}")
            if "maxLength" in node and len(value) > node["maxLength"]:
                errs.append(f"{here}: longer than {node['maxLength']}")
            if "pattern" in node and re.search(node["pattern"], value) is None:
                errs.append(f"{here}: does not match the pattern")
            if "format" in node and not _format_ok(value, node["format"]):
                errs.append(f"{here}: not a valid {node['format']}")
        if isinstance(value, list | tuple):
            items = list(value)
            prefix = node.get("prefixItems") or (node["items"] if isinstance(node.get("items"), list) else [])
            for i, sub in enumerate(prefix[:len(items)]):
                _walk(items[i], sub, f"{where}/{i}", errs)
            rest = node.get("items") if not isinstance(node.get("items"), list) else None
            if rest is not None:
                for i in range(len(prefix), len(items)):
                    _walk(items[i], rest, f"{where}/{i}", errs)
            if "minItems" in node and len(items) < node["minItems"]:
                errs.append(f"{here}: fewer than {node['minItems']} items")
            if "maxItems" in node and len(items) > node["maxItems"]:
                errs.append(f"{here}: more than {node['maxItems']} items")
            if node.get("uniqueItems"):
                for i in range(len(items)):
                    if any(_equal(items[i], items[j]) for j in range(i)):
                        errs.append(f"{here}: items are not unique")
                        break
            if "contains" in node and not any(not _probe(x, node["contains"]) for x in items):
                errs.append(f"{here}: no item matches 'contains'")
        if isinstance(value, Mapping):
            props = node.get("properties", {})
            pats = node.get("patternProperties", {})
            for key in node.get("required", ()):
                if key not in value:
                    errs.append(f"{where}/{key}: required property is missing")
            for key, val in value.items():
                at = f"{where}/{key}"
                matched = False
                if key in props:
                    matched = True
                    _walk(val, props[key], at, errs)
                for pat, sub in pats.items():
                    if re.search(pat, key):
                        matched = True
                        _walk(val, sub, at, errs)
                if not matched and "additionalProperties" in node:
                    if node["additionalProperties"] is False:
                        errs.append(f"{at}: property is not allowed")
                    else:
                        _walk(val, node["additionalProperties"], at, errs)
                if "propertyNames" in node:
                    _walk(key, node["propertyNames"], at, errs)
            if "minProperties" in node and len(value) < node["minProperties"]:
                errs.append(f"{here}: fewer than {node['minProperties']} properties")
            if "maxProperties" in node and len(value) > node["maxProperties"]:
                errs.append(f"{here}: more than {node['maxProperties']} properties")
        for sub in node.get("allOf", ()):
            _walk(value, sub, where, errs)
        if "anyOf" in node and all(_probe(value, s) for s in node["anyOf"]):
            errs.append(f"{here}: matches none of 'anyOf'")
        if "oneOf" in node and sum(not _probe(value, s) for s in node["oneOf"]) != 1:
            errs.append(f"{here}: does not match exactly one of 'oneOf'")
        if "not" in node and not _probe(value, node["not"]):
            errs.append(f"{here}: matches 'not'")
        if "if" in node:
            branch = node.get("then") if not _probe(value, node["if"]) else node.get("else")
            if branch is not None:
                _walk(value, branch, where, errs)

    def _probe(value: Any, node: Any) -> list[str]:
        errs: list[str] = []
        _walk(value, node, "", errs)
        return errs

    _walk(instance, schema, "", out)
    return out
