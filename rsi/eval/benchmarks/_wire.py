"""Tagged JSON encoding of Python values, shared by the host and the sandbox harness.

The source of this module is injected into the sandbox harness, so it must
stay self-contained (standard library only, no relative imports).

Unlike ``rsi.verify._canon`` this encoding follows the semantics of the public
benchmarks, whose reference checkers compare with Python ``==``: subclasses of
built-in containers are encoded as their base type (a ``Counter`` equals a
``dict`` there), integers have no size limit, and lazy iterables are recorded
with their items so that set-equality oracles can read them. Only *data* is
encoded: an object's own ``__eq__`` is never consulted, and everything that is
not built-in data becomes an opaque marker that equals nothing.
"""
import hashlib as _hashlib
import json as _json

_MAX_DEPTH = 200
_MAX_LAZY_ITEMS = 1_000_000
_LAZY_TYPES = frozenset({
    "generator", "map", "filter", "zip", "range", "reversed", "enumerate", "dict_keys", "dict_values",
    "dict_items", "list_iterator", "list_reverseiterator", "tuple_iterator", "set_iterator", "str_iterator",
    "dict_keyiterator", "dict_valueiterator", "dict_itemiterator", "range_iterator", "deque",
})


class Opaque:
    """A value that is not built-in data. Never equal to anything, itself included."""

    __hash__ = None

    def __init__(self, type_name):
        self.type_name = type_name

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    def __repr__(self):
        return "Opaque(%r)" % (self.type_name,)


class Lazy(Opaque):
    """Items of a lazy iterable (generator, map, range, ...). Equal to nothing; oracles may read ``items``."""

    def __init__(self, type_name, items):
        Opaque.__init__(self, type_name)
        self.items = items

    def __iter__(self):
        return iter(self.items)


def _key(e):
    return _json.dumps(e, sort_keys=True)


class TooBig(Exception):
    """Raised by ``encode`` when the value needs more than the given size budget."""


def _spend(budget, amount):
    budget[0] -= amount
    if budget[0] < 0:
        raise TooBig()


def encode(v, _depth=0, budget=None, lazies=None):
    """Tagged JSON value for ``v``.

    ``budget`` is None or a one-element list holding the (approximate) number
    of bytes the encoding may take; ``TooBig`` is raised once it is used up.
    ``lazies`` (a dict) keeps the items of lazy iterables that were consumed,
    keyed by ``id``, so that ``digest`` can still see them afterwards.
    """
    if _depth > _MAX_DEPTH:
        return {"__x__": "too_deep"}
    if budget is not None:
        _spend(budget, 12)
    if v is None or v is True or v is False:
        return v
    d = _depth + 1
    if isinstance(v, int):
        v = int(v)
        if budget is not None:
            _spend(budget, v.bit_length() >> 2)
        return {"__i__": hex(v)}
    if isinstance(v, float):
        return {"__f__": repr(float(v))}
    if isinstance(v, complex):
        return {"__c__": [repr(float(v.real)), repr(float(v.imag))]}
    if isinstance(v, str):
        if budget is not None:
            _spend(budget, len(v))
        return str(v)
    if isinstance(v, (bytes, bytearray)):
        if budget is not None:
            _spend(budget, 2 * len(v))
        return {"__b__": bytes(v).hex()}
    if isinstance(v, list):
        return [encode(x, d, budget, lazies) for x in list.__iter__(v)]
    if isinstance(v, tuple):
        return {"__t__": [encode(x, d, budget, lazies) for x in tuple.__iter__(v)]}
    if isinstance(v, frozenset):
        return {"__fs__": sorted((encode(x, d, budget, lazies) for x in frozenset.__iter__(v)), key=_key)}
    if isinstance(v, set):
        return {"__s__": sorted((encode(x, d, budget, lazies) for x in set.__iter__(v)), key=_key)}
    if isinstance(v, dict):
        return {"__d__": [[encode(k, d, budget, lazies), encode(x, d, budget, lazies)] for k, x in dict.items(v)]}
    name = _lazy_name(v)
    if name is not None:
        items = _lazy_items(v, lazies)
        if items is None:
            return {"__x__": name}
        return {"__l__": [name, [encode(x, d, budget, lazies) for x in items]]}
    return {"__x__": str(getattr(type(v), "__name__", "?"))[:80]}


def _lazy_name(v):
    name = str(getattr(type(v), "__name__", "?"))[:80]
    if name in _LAZY_TYPES and type(v).__module__ in ("builtins", "collections"):
        return name
    return None


def _lazy_items(v, lazies):
    """Items of a lazy iterable (consumed once, remembered in ``lazies``); None if there are too many."""
    if lazies is not None and id(v) in lazies:
        return lazies[id(v)][1]
    items = []
    for x in v:
        if len(items) >= _MAX_LAZY_ITEMS:
            items = None
            break
        items.append(x)
    if lazies is not None:
        lazies[id(v)] = (v, items)  # keeping ``v`` alive keeps its id unique
    return items


def decode(e):
    if e is None or e is True or e is False or type(e) is str:
        return e
    if type(e) is list:
        return [decode(x) for x in e]
    if type(e) is dict and len(e) == 1:
        (tag, body), = e.items()
        if tag == "__i__":
            return int(body, 16)
        if tag == "__f__":
            return float(body)
        if tag == "__c__":
            return complex(float(body[0]), float(body[1]))
        if tag == "__b__":
            return bytes.fromhex(body)
        if tag == "__t__":
            return tuple(decode(x) for x in body)
        if tag == "__fs__":
            return frozenset(decode(x) for x in body)
        if tag == "__s__":
            return set(decode(x) for x in body)
        if tag == "__d__":
            return {decode(k): decode(x) for k, x in body}
        if tag == "__l__":
            return Lazy(str(body[0]), [decode(x) for x in body[1]])
        if tag == "__x__":
            return Opaque(str(body))
    raise ValueError("not a wire encoding")


def has_opaque(e):
    """True if the encoding contains a value that is not plain data (lazy iterables count)."""
    if type(e) is list:
        return any(has_opaque(x) for x in e)
    if type(e) is dict:
        if "__x__" in e or "__l__" in e:
            return True
        return any(has_opaque(x) for x in e.values())
    return False


class _NoDigest(Exception):
    pass


def _sub(v, depth):
    h = _hashlib.sha256()
    _feed(v, h.update, depth)
    return h.digest()


def _feed(v, up, depth):
    if depth > _MAX_DEPTH:
        raise _NoDigest()
    if v is None:
        up(b"N")
        return
    d = depth + 1
    if isinstance(v, complex) and not isinstance(v, (int, float)):
        if v.imag != 0:
            up(b"C" + repr(complex(v)).encode() + b";")
            return
        v = v.real
    if isinstance(v, float):
        f = float(v)
        if f != f:
            raise _NoDigest()  # NaN equals nothing
        if f in (float("inf"), float("-inf")) or f != int(f):
            up(b"F" + repr(f).encode() + b";")
            return
        v = int(f)
    if isinstance(v, int):  # bool included: True == 1 == 1.0
        up(b"I" + hex(int(v)).encode() + b";")
        return
    if isinstance(v, str):
        raw = str(v).encode("utf-8", "surrogatepass")
        up(b"S%d:" % len(raw))
        up(raw)
        return
    if isinstance(v, (bytes, bytearray)):
        up(b"B%d:" % len(v))
        up(bytes(v))
        return
    if isinstance(v, list):
        up(b"[")
        for x in list.__iter__(v):
            _feed(x, up, d)
        up(b"]")
        return
    if isinstance(v, tuple):
        up(b"(")
        for x in tuple.__iter__(v):
            _feed(x, up, d)
        up(b")")
        return
    if isinstance(v, (set, frozenset)):
        subs = sorted(_sub(x, d) for x in v)
        up(b"{%d:" % len(subs))
        for sdig in subs:
            up(sdig)
        return
    if isinstance(v, dict):
        pairs = sorted((_sub(k, d), _sub(x, d)) for k, x in dict.items(v))
        up(b"<%d:" % len(pairs))
        for kd, xd in pairs:
            up(kd)
            up(xd)
        return
    raise _NoDigest()


def digest(v):
    """Hex SHA-256 of a canonical form of plain data, or None if ``v`` holds anything else.

    Two plain values get the same digest exactly when Python ``==`` holds for
    them: numbers by value (``True``, ``1`` and ``1.0`` agree), dicts and sets
    regardless of order, lists and tuples kept apart. Values that equal
    nothing (NaN, opaque objects, lazy iterables) have no digest.
    """
    h = _hashlib.sha256()
    try:
        _feed(v, h.update, 0)
    except (_NoDigest, RecursionError, OverflowError):
        return None
    return h.hexdigest()


def encode_or_digest(v, limit):
    """``{"v": encoding}`` when the encoding fits in about ``limit`` bytes, else ``{"h": digest or None}``."""
    if limit is None:
        return {"v": encode(v)}
    lazies = {}
    try:
        return {"v": encode(v, 0, [limit], lazies)}
    except TooBig:
        return {"h": None if lazies else digest(v)}
