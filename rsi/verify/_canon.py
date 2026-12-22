"""Type-tagged canonical encoding of plain Python values.

The source of this module is also injected into the sandbox harness, so it
must stay self-contained (standard library only, no relative imports).

Only exact built-in types are encoded; anything else (including subclasses
and objects with a custom ``__eq__``) becomes ``{"__x__": <type name>}``,
which never compares equal to an expected value.
"""
import json as _json
import math as _math

_MAX_DEPTH = 64


def encode(v, _depth=0):
    if _depth > _MAX_DEPTH:
        return {"__x__": "too_deep"}
    t = type(v)
    if v is None or t is bool or t is str:
        return v
    if t is int:
        return {"__i__": str(v)}
    if t is float:
        return {"__f__": repr(v)}
    if t is list:
        return [encode(x, _depth + 1) for x in v]
    if t is tuple:
        return {"__t__": [encode(x, _depth + 1) for x in v]}
    if t is set or t is frozenset:
        items = [encode(x, _depth + 1) for x in v]
        return {"__s__": sorted(items, key=_key)}
    if t is dict:
        pairs = [[encode(k, _depth + 1), encode(x, _depth + 1)] for k, x in v.items()]
        return {"__d__": sorted(pairs, key=lambda p: _key(p[0]))}
    return {"__x__": str(getattr(t, "__name__", "?"))[:80]}


def _key(e):
    return _json.dumps(e, sort_keys=True)


def decode(e):
    if e is None or type(e) in (bool, str):
        return e
    if type(e) is list:
        return [decode(x) for x in e]
    if type(e) is dict and len(e) == 1:
        (tag, body), = e.items()
        if tag == "__i__":
            return int(body)
        if tag == "__f__":
            return float(body)
        if tag == "__t__":
            return tuple(decode(x) for x in body)
        if tag == "__s__":
            return frozenset(decode(x) for x in body)
        if tag == "__d__":
            return {decode(k): decode(x) for k, x in body}
    raise ValueError("not a canonical encoding")


def has_opaque(e):
    """True if the encoding contains a value of an unsupported type."""
    if type(e) is list:
        return any(has_opaque(x) for x in e)
    if type(e) is dict:
        if "__x__" in e:
            return True
        return any(has_opaque(x) for x in e.values())
    return False


def _num(e):
    if type(e) is dict and len(e) == 1:
        if "__i__" in e:
            return int(e["__i__"])
        if "__f__" in e:
            return float(e["__f__"])
    return None


def equal(a, b, float_tol=0.0):
    """Compare two encodings. Numbers follow Python ``==`` (2 == 2.0); bool is strict."""
    na, nb = _num(a), _num(b)
    if na is not None or nb is not None:
        if na is None or nb is None:
            return False
        if type(na) is int and type(nb) is int:
            return na == nb
        if _math.isnan(na) or _math.isnan(nb):
            return False
        if float_tol > 0:
            try:
                return _math.isclose(na, nb, rel_tol=float_tol, abs_tol=float_tol)
            except OverflowError:
                return False
        return na == nb
    if type(a) is not type(b):
        return False
    if type(a) is list:
        return len(a) == len(b) and all(equal(x, y, float_tol) for x, y in zip(a, b))
    if type(a) is dict:
        if a.keys() != b.keys() or "__x__" in a:
            return False
        return all(equal(a[k], b[k], float_tol) for k in a)
    return a == b
