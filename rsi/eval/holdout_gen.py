"""Frozen procedural task generator for evaluation (docs/PLAN.md §4.9).

The model under training never takes part in generation: every problem is drawn
from a fixed template with a seeded RNG and its answer is computed here.

- A template has three difficulty levels (0, 1, 2), so an ability scale can be
  fitted later. The template id is the bootstrap cluster.
- Each template has a primary `answer` method and, where feasible, an
  independent `check` method (used by the self-check tests, not at generation).
- `generate(split, seed, ...)` is deterministic. Splits are disjoint in content,
  not only in seed: a problem belongs to exactly one split, decided by a hash of
  its prompt, so no seed of one split can reproduce a problem of another.
- Template families in `RESERVED_FAMILIES` appear only in gate and sealed.

Do not edit templates after G0: bump `GENERATOR_VERSION` and add new ones instead.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import random
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from typing import Any

from rsi.store.schemas import Task, content_hash, derive_seed

GENERATOR_VERSION = "holdout-v1"
SPLITS: tuple[str, ...] = ("diag", "meta_dev", "dev", "gate", "sealed")
RESERVED_SPLITS: frozenset[str] = frozenset({"gate", "sealed"})
RESERVED_FAMILIES: frozenset[str] = frozenset(
    {"multiplicative_order", "blocked_paths", "lattice_points", "integer_roots", "elimination", "dp_trace"}
)
N_DIFFICULTIES = 3
TAIL = "\n\nAnswer with only the final integer on the last line."

Params = dict[str, Any]


@dataclass(frozen=True)
class Template:
    id: str
    domain: str
    family: str
    params: Callable[[random.Random, int], Params]
    prompt: Callable[[Params], str]
    answer: Callable[[Params], int]
    check: Callable[[Params], int | None] | None = None  # None result = infeasible for these params


TEMPLATES: dict[str, Template] = {}


def _reg(id: str, domain: str, family: str, params, prompt, answer, check=None) -> None:
    if id in TEMPLATES:
        raise ValueError(f"duplicate template {id}")
    TEMPLATES[id] = Template(id, domain, family, params, prompt, answer, check)


# ---------------------------------------------------------------- helpers

_SMALL_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % q for q in range(2, math.isqrt(n) + 1))


def _sieve(n: int) -> list[bool]:
    """flags[i] is True iff i is prime, for 0 <= i <= n."""
    flags = [True] * (n + 1)
    flags[0:2] = [False] * min(2, n + 1)
    for i in range(2, math.isqrt(n) + 1):
        if flags[i]:
            flags[i * i :: i] = [False] * len(range(i * i, n + 1, i))
    return flags


def _rand_digits(r: random.Random, k: int) -> int:
    return r.randrange(10 ** (k - 1), 10**k)


def _lvl(d: int, a, b, c):
    return (a, b, c)[d]


def _digits_mul(a: list[int], m: int) -> list[int]:
    """Multiply a little-endian decimal digit list by a non-negative int."""
    out, carry = [], 0
    for x in a:
        carry += x * m
        out.append(carry % 10)
        carry //= 10
    while carry:
        out.append(carry % 10)
        carry //= 10
    return out


def _schoolbook(a: int, b: int) -> int:
    """Digit-by-digit product of non-negative ints, without big-int multiplication."""
    da = [int(c) for c in reversed(str(a))]
    db = [int(c) for c in reversed(str(b))]
    cells = [0] * (len(da) + len(db))
    for i, x in enumerate(da):
        for j, y in enumerate(db):
            cells[i + j] += x * y
    carry = 0
    for i in range(len(cells)):
        carry += cells[i]
        cells[i] = carry % 10
        carry //= 10
    return int("".join(map(str, reversed(cells))))


def _mat_mul(a, b, m):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) % m for j in range(n)] for i in range(n)]


def _mat_pow(a, e, m):
    n = len(a)
    out = [[int(i == j) for j in range(n)] for i in range(n)]
    while e:
        if e & 1:
            out = _mat_mul(out, a, m)
        a = _mat_mul(a, a, m)
        e >>= 1
    return out


# ---------------------------------------------------------------- number theory


def _coprime_params(r, d):
    m = math.prod(r.sample(_SMALL_PRIMES[:8], 3 + d))
    lo = r.randrange(1, _lvl(d, 500, 5000, 50000))
    return {"m": m, "lo": lo, "hi": lo + r.randrange(*_lvl(d, (300, 3000), (3000, 30000), (30000, 200000)))}


def _coprime_upto(n: int, primes: list[int]) -> int:
    total = 0
    for k in range(len(primes) + 1):
        for sub in combinations(primes, k):
            total += (-1) ** k * (n // math.prod(sub))
    return total


def _coprime_answer(p):
    primes = [q for q in _SMALL_PRIMES if p["m"] % q == 0]
    return _coprime_upto(p["hi"], primes) - _coprime_upto(p["lo"] - 1, primes)


_reg(
    "nt.coprime_count", "number_theory", "coprime_count", _coprime_params,
    lambda p: f"How many integers n with {p['lo']} <= n <= {p['hi']} satisfy gcd(n, {p['m']}) = 1?",
    _coprime_answer,
    lambda p: sum(1 for n in range(p["lo"], p["hi"] + 1) if math.gcd(n, p["m"]) == 1),
)


def _tower_params(r, d):
    return {
        "a": r.randrange(2, 100), "b": r.randrange(2, 13), "c": r.randrange(2, 5 + 2 * d),
        "m": r.randrange(*_lvl(d, (100, 1000), (1000, 100000), (100000, 10**7))),
    }


def _tower_check(p):
    e, base, out = p["b"] ** p["c"], p["a"] % p["m"], 1 % p["m"]
    while e:
        if e & 1:
            out = out * base % p["m"]
        base = base * base % p["m"]
        e >>= 1
    return out


_reg(
    "nt.power_tower_mod", "number_theory", "modular_power", _tower_params,
    lambda p: f"What is the remainder when {p['a']}^({p['b']}^{p['c']}) is divided by {p['m']}?",
    lambda p: pow(p["a"], p["b"] ** p["c"], p["m"]),
    _tower_check,
)


def _prime_res_params(r, d):
    q = r.randrange(3, 21)
    res = r.choice([x for x in range(1, q) if math.gcd(x, q) == 1])
    lo = r.randrange(2, _lvl(d, 500, 5000, 20000))
    return {"q": q, "r": res, "lo": lo, "hi": lo + r.randrange(*_lvl(d, (500, 2000), (4000, 20000), (30000, 100000)))}


def _prime_res_answer(p):
    flags = _sieve(p["hi"])
    return sum(1 for n in range(p["lo"], p["hi"] + 1) if flags[n] and n % p["q"] == p["r"])


_reg(
    "nt.prime_residue_count", "number_theory", "prime_counting", _prime_res_params,
    lambda p: f"How many primes p with {p['lo']} <= p <= {p['hi']} satisfy p mod {p['q']} = {p['r']}?",
    _prime_res_answer,
    lambda p: sum(1 for n in range(p["lo"], p["hi"] + 1) if n % p["q"] == p["r"] and _is_prime(n)),
)


def _range_params(bounds):
    def f(r, d):
        lo = r.randrange(1, bounds[d][0])
        return {"lo": lo, "hi": lo + r.randrange(*bounds[d][1])}

    return f


def _sigma_upto(n: int) -> int:
    return sum(dv * (n // dv) for dv in range(1, n + 1))


def _sigma_brute(n: int) -> int:
    total = 0
    for dv in range(1, math.isqrt(n) + 1):
        if n % dv == 0:
            total += dv + (n // dv if dv * dv != n else 0)
    return total


_reg(
    "nt.divisor_sum_range", "number_theory", "divisor_functions",
    _range_params([(100, (30, 120)), (1000, (200, 1500)), (10000, (2000, 12000))]),
    lambda p: "Let s(n) be the sum of the positive divisors of n. "
    f"Compute the sum of s(n) over all integers n with {p['lo']} <= n <= {p['hi']}.",
    lambda p: _sigma_upto(p["hi"]) - _sigma_upto(p["lo"] - 1),
    lambda p: sum(_sigma_brute(n) for n in range(p["lo"], p["hi"] + 1)),
)


def _phi_answer(p):
    hi = p["hi"]
    phi = list(range(hi + 1))
    for i in range(2, hi + 1):
        if phi[i] == i:
            for j in range(i, hi + 1, i):
                phi[j] -= phi[j] // i
    return sum(phi[p["lo"] :])


def _phi_one(n: int) -> int:
    out, q = n, 2
    while q * q <= n:
        if n % q == 0:
            out -= out // q
            while n % q == 0:
                n //= q
        q += 1
    if n > 1:
        out -= out // n
    return out


_reg(
    "nt.totient_sum", "number_theory", "divisor_functions",
    _range_params([(200, (40, 150)), (2000, (300, 2000)), (20000, (3000, 15000))]),
    lambda p: "Let phi(n) be Euler's totient function. "
    f"Compute the sum of phi(n) over all integers n with {p['lo']} <= n <= {p['hi']}.",
    _phi_answer,
    lambda p: sum(_phi_one(n) for n in range(p["lo"], p["hi"] + 1)),
)


def _order_params(r, d):
    q = r.randrange(*_lvl(d, (100, 1000), (1000, 20000), (20000, 300000)))
    while not _is_prime(q):
        q += 1
    return {"p": q, "a": r.randrange(2, q - 1)}


def _order_answer(p):
    x, k = p["a"] % p["p"], 1
    while x != 1:
        x = x * p["a"] % p["p"]
        k += 1
    return k


def _order_check(p):
    n = p["p"] - 1
    divs = sorted({dv for i in range(1, math.isqrt(n) + 1) if n % i == 0 for dv in (i, n // i)})
    return next(dv for dv in divs if pow(p["a"], dv, p["p"]) == 1)


_reg(
    "nt.multiplicative_order", "number_theory", "multiplicative_order", _order_params,
    lambda p: f"What is the multiplicative order of {p['a']} modulo the prime {p['p']}, "
    f"i.e. the smallest positive integer k with {p['a']}^k = 1 (mod {p['p']})?",
    _order_answer, _order_check,
)


def _crt_params(r, d):
    k = 2 + d
    while True:
        mods = sorted(r.sample(range(_lvl(d, 7, 7, 11), _lvl(d, 60, 70, 90)), k))
        if all(math.gcd(a, b) == 1 for a, b in combinations(mods, 2)):
            return {"mods": mods, "res": [r.randrange(m) for m in mods], "lo": r.randrange(0, 10 ** (3 + 2 * d))}


def _crt_base(p) -> tuple[int, int]:
    big = math.prod(p["mods"])
    x = sum(a * (big // m) * pow(big // m, -1, m) for a, m in zip(p["res"], p["mods"])) % big
    return x, big


def _crt_answer(p):
    x, big = _crt_base(p)
    return x + -(-(p["lo"] - x) // big) * big if x < p["lo"] else x


def _crt_check(p):
    x, step = 0, 1
    for a, m in zip(p["res"], p["mods"]):
        while x % m != a:
            x += step
        step *= m
    while x < p["lo"]:
        x += step
    return x


_reg(
    "nt.crt_smallest", "number_theory", "congruences", _crt_params,
    lambda p: f"Find the smallest integer x >= {p['lo']} such that "
    + " and ".join(f"x mod {m} = {a}" for a, m in zip(p["res"], p["mods"])) + ".",
    _crt_answer, _crt_check,
)


def _squarefree_answer(p):
    hi = p["hi"]
    free = [True] * (hi + 1)
    for q in range(2, math.isqrt(hi) + 1):
        free[q * q :: q * q] = [False] * len(range(q * q, hi + 1, q * q))
    return sum(free[p["lo"] :])


def _squarefree_upto(n: int) -> int:
    lim = math.isqrt(n)
    mu = [1] * (lim + 1)
    for q in range(2, lim + 1):
        if _is_prime(q):
            for j in range(q, lim + 1, q):
                mu[j] = -mu[j]
            for j in range(q * q, lim + 1, q * q):
                mu[j] = 0
    return sum(mu[k] * (n // (k * k)) for k in range(1, lim + 1))


_reg(
    "nt.squarefree_count", "number_theory", "squarefree",
    _range_params([(1000, (100, 900)), (10000, (1000, 9000)), (100000, (10000, 90000))]),
    lambda p: f"How many integers n with {p['lo']} <= n <= {p['hi']} are squarefree "
    "(not divisible by the square of any prime)?",
    _squarefree_answer,
    lambda p: _squarefree_upto(p["hi"]) - _squarefree_upto(p["lo"] - 1),
)

# ---------------------------------------------------------------- combinatorics


def _avoid_params(r, d):
    q = r.choice(_lvl(d, (2, 3), (2, 3), (3, 4)))
    letters = "abcd"[:q]
    return {
        "q": q, "L": r.randrange(*_lvl(d, (8, 15), (15, 25), (25, 41))),
        "w": "".join(r.choice(letters) for _ in range(r.randrange(3, 6))),
    }


def _avoid_answer(p):
    w, letters = p["w"], "abcd"[: p["q"]]
    m = len(w)

    def step(state: int, ch: str) -> int:  # longest prefix of w that is a suffix of w[:state] + ch
        s = w[:state] + ch
        for k in range(min(m, len(s)), -1, -1):
            if s.endswith(w[:k]):
                return k
        return 0

    counts = [1] + [0] * (m - 1)
    for _ in range(p["L"]):
        new = [0] * m
        for state, c in enumerate(counts):
            if c:
                for ch in letters:
                    t = step(state, ch)
                    if t < m:
                        new[t] += c
        counts = new
    return sum(counts)


def _avoid_check(p):
    w, letters, length = p["w"], "abcd"[: p["q"]], p["L"]
    m = len(w)
    if length < m:
        return p["q"] ** length
    # states = the last m-1 characters; all of them are reachable without w
    counts = {"".join(t): 1 for t in product(letters, repeat=m - 1)}
    for _ in range(length - (m - 1)):
        new: dict[str, int] = {}
        for s, c in counts.items():
            for ch in letters:
                if s + ch != w:
                    key = (s + ch)[1:]
                    new[key] = new.get(key, 0) + c
        counts = new
    return sum(counts.values())


_reg(
    "cb.avoid_word", "combinatorics", "string_avoidance", _avoid_params,
    lambda p: f"How many strings of length {p['L']} over the alphabet {{{', '.join('abcd'[: p['q']])}}} "
    f'do not contain "{p["w"]}" as a contiguous substring?',
    _avoid_answer, _avoid_check,
)


def _bounded_params(r, d):
    caps = [r.randrange(*_lvl(d, (4, 13), (5, 15), (6, 18))) for _ in range(3 + d)]
    return {"caps": caps, "total": r.randrange(sum(caps) // 3, 2 * sum(caps) // 3 + 1)}


def _bounded_answer(p):
    ways = [1] + [0] * p["total"]
    for cap in p["caps"]:
        ways = [sum(ways[max(0, t - cap) : t + 1]) for t in range(p["total"] + 1)]
    return ways[p["total"]]


def _bounded_check(p):
    k, total, out = len(p["caps"]), p["total"], 0
    for j in range(k + 1):
        for sub in combinations(p["caps"], j):
            rest = total - sum(c + 1 for c in sub)
            if rest >= 0:
                out += (-1) ** j * math.comb(rest + k - 1, k - 1)
    return out


_reg(
    "cb.bounded_solutions", "combinatorics", "bounded_compositions", _bounded_params,
    lambda p: f"How many integer solutions ({', '.join(f'x{i + 1}' for i in range(len(p['caps'])))}) are there to "
    + " + ".join(f"x{i + 1}" for i in range(len(p["caps"]))) + f" = {p['total']} with "
    + ", ".join(f"0 <= x{i + 1} <= {c}" for i, c in enumerate(p["caps"])) + "?",
    _bounded_answer, _bounded_check,
)


def _poly_params(r, d):
    hi = _lvl(d, 5, 6, 6)
    n = r.randrange(*_lvl(d, (4, 8), (8, 13), (13, 21)))
    return {"c": [r.randrange(1, hi) for _ in range(3)], "n": n, "k": r.randrange(n // 2, 3 * n // 2 + 1)}


def _poly_answer(p):
    poly = [1]
    for _ in range(p["n"]):
        new = [0] * (len(poly) + 2)
        for i, v in enumerate(poly):
            for j, c in enumerate(p["c"]):
                new[i + j] += v * c
        poly = new
    return poly[p["k"]]


def _poly_check(p):
    (a, b, c), n, k = p["c"], p["n"], p["k"]
    out = 0
    for two in range(k // 2 + 1):
        one = k - 2 * two
        zero = n - one - two
        if zero >= 0:
            out += math.factorial(n) // (math.factorial(zero) * math.factorial(one) * math.factorial(two)) \
                * a**zero * b**one * c**two
    return out


def _poly_str(c):
    def term(v, x):
        return (str(v) if v != 1 or not x else "") + x

    return f"{term(c[0], '')} + {term(c[1], 'x')} + {term(c[2], 'x^2')}"


_reg(
    "cb.poly_coefficient", "combinatorics", "polynomial_coefficients", _poly_params,
    lambda p: f"What is the coefficient of x^{p['k']} in the expansion of ({_poly_str(p['c'])})^{p['n']}?",
    _poly_answer, _poly_check,
)


def _paths_params(r, d):
    m, n = (r.randrange(*_lvl(d, (4, 7), (6, 10), (9, 14))) for _ in range(2))
    cells = [(x, y) for x in range(m + 1) for y in range(n + 1) if (x, y) not in ((0, 0), (m, n))]
    return {"m": m, "n": n, "blocked": sorted(r.sample(cells, 2 + d))}


def _paths_answer(p):
    blocked = set(p["blocked"])
    row = [0] * (p["n"] + 1)
    for x in range(p["m"] + 1):
        for y in range(p["n"] + 1):
            if (x, y) in blocked:
                row[y] = 0
            elif x == 0 and y == 0:
                row[y] = 1
            else:
                row[y] = (row[y] if x else 0) + (row[y - 1] if y else 0)
    return row[p["n"]]


def _paths_check(p):
    out = 0
    for j in range(len(p["blocked"]) + 1):
        for sub in combinations(p["blocked"], j):  # blocked is sorted, so sub is too
            chain = [(0, 0), *sub, (p["m"], p["n"])]
            ways = 1
            for (x0, y0), (x1, y1) in zip(chain, chain[1:]):
                ways *= math.comb(x1 - x0 + y1 - y0, x1 - x0) if x1 >= x0 and y1 >= y0 else 0
            out += (-1) ** j * ways
    return out


_reg(
    "cb.blocked_lattice_paths", "combinatorics", "blocked_paths", _paths_params,
    lambda p: f"A path goes from (0, 0) to ({p['m']}, {p['n']}) using unit steps right (+1, 0) or up (0, +1). "
    "How many such paths avoid all of the points " + ", ".join(f"({x}, {y})" for x, y in p["blocked"]) + "?",
    _paths_answer, _paths_check,
)


def _subset_params(r, d):
    n = r.randrange(*_lvl(d, (8, 11), (12, 15), (16, 19)))
    return {"xs": sorted(r.sample(range(1, _lvl(d, 60, 200, 500)), n)), "m": r.randrange(3, _lvl(d, 8, 12, 18))}


def _subset_answer(p):
    ways = [1] + [0] * (p["m"] - 1)
    for v in p["xs"]:
        ways = [ways[i] + ways[(i - v) % p["m"]] for i in range(p["m"])]
    return ways[0]


def _subset_check(p):
    sums = [0]
    for v in p["xs"]:
        sums += [s + v for s in sums]
    return sum(1 for s in sums if s % p["m"] == 0)


_reg(
    "cb.subset_sum_divisible", "combinatorics", "subset_sums", _subset_params,
    lambda p: f"Consider the set S = {{{', '.join(map(str, p['xs']))}}}. How many subsets of S "
    f"(including the empty set) have a sum of elements divisible by {p['m']}?",
    _subset_answer, _subset_check,
)


def _arrange_params(r, d):
    return {"a": r.randrange(2, 7), "others": [r.randrange(1, _lvl(d, 10, 7, 7)) for _ in range(3 + d)]}


def _arrange_answer(p):
    rest = sum(p["others"])
    multi = math.factorial(rest)
    for c in p["others"]:
        multi //= math.factorial(c)
    return multi * math.comb(rest + 1, p["a"])


def _arrange_check(p):
    @lru_cache(maxsize=None)
    def go(a: int, others: tuple[int, ...], last_a: bool) -> int:
        if a == 0 and not any(others):
            return 1
        total = go(a - 1, others, True) if a and not last_a else 0
        for i, c in enumerate(others):
            if c:
                total += go(a, others[:i] + (c - 1,) + others[i + 1 :], False)
        return total

    return go(p["a"], tuple(p["others"]), False)


_reg(
    "cb.no_adjacent_arrangements", "combinatorics", "restricted_arrangements", _arrange_params,
    lambda p: "How many distinct arrangements in a row are there of "
    + ", ".join(f"{c} copies of the letter {ch}" for ch, c in zip("ABCDEF", [p["a"], *p["others"]]))
    + " (copies of a letter are indistinguishable) such that no two A's are adjacent?",
    _arrange_answer, _arrange_check,
)


def _digitsum_params(r, d):
    k = _lvl(d, 4, 6, 9)
    lo = r.randrange(1, 10**k // 2)
    hi = r.randrange(lo + 10 ** (k - 1), 10**k)
    return {"lo": lo, "hi": hi, "s": r.randrange(k * 3, k * 6)}


def _digitsum_upto(n: int, s: int) -> int:
    """Count integers in [0, n] with digit sum s."""
    if n < 0:
        return 0
    digits = [int(c) for c in str(n)]

    @lru_cache(maxsize=None)
    def free(k: int, rem: int) -> int:
        if rem < 0:
            return 0
        if k == 0:
            return int(rem == 0)
        return sum(free(k - 1, rem - x) for x in range(10))

    total, rem = 0, s
    for i, dg in enumerate(digits):
        total += sum(free(len(digits) - i - 1, rem - x) for x in range(dg))
        rem -= dg
    return total + int(rem == 0)


_reg(
    "cb.digit_sum_count", "combinatorics", "digit_counting", _digitsum_params,
    lambda p: f"How many integers n with {p['lo']} <= n <= {p['hi']} have decimal digit sum exactly {p['s']}?",
    lambda p: _digitsum_upto(p["hi"], p["s"]) - _digitsum_upto(p["lo"] - 1, p["s"]),
    lambda p: None if p["hi"] - p["lo"] > 10**6
    else sum(1 for n in range(p["lo"], p["hi"] + 1) if sum(map(int, str(n))) == p["s"]),
)


def _ellipse_params(r, d):
    return {"a": r.randrange(1, 6), "b": r.randrange(1, 6),
            "R": r.randrange(*_lvl(d, (100, 1000), (1000, 10000), (10000, 100000)))}


def _ellipse_answer(p):
    total = 0
    xmax = math.isqrt(p["R"] // p["a"])
    for x in range(-xmax, xmax + 1):
        total += 2 * math.isqrt((p["R"] - p["a"] * x * x) // p["b"]) + 1
    return total


def _ellipse_check(p):
    s = math.isqrt(p["R"]) + 1
    return sum(1 for x in range(-s, s + 1) for y in range(-s, s + 1) if p["a"] * x * x + p["b"] * y * y <= p["R"])


def _quad(c, v):
    return f"{c if c != 1 else ''}{v}^2"


_reg(
    "cb.lattice_points_ellipse", "combinatorics", "lattice_points", _ellipse_params,
    lambda p: f"How many integer lattice points (x, y) satisfy {_quad(p['a'], 'x')} + {_quad(p['b'], 'y')} <= {p['R']}?",
    _ellipse_answer, _ellipse_check,
)

# ---------------------------------------------------------------- big arithmetic

_reg(
    "ar.multiply", "big_arithmetic", "multiplication",
    lambda r, d: {"a": _rand_digits(r, r.randrange(*_lvl(d, (5, 8), (9, 14), (16, 25)))),
                  "b": _rand_digits(r, r.randrange(*_lvl(d, (5, 8), (9, 14), (16, 25))))},
    lambda p: f"Compute {p['a']} * {p['b']} exactly.",
    lambda p: p["a"] * p["b"],
    lambda p: _schoolbook(p["a"], p["b"]),
)


def _expr_params(r, d):
    return {"v": [_rand_digits(r, r.randrange(*_lvl(d, (3, 5), (5, 8), (8, 12)))) for _ in range(6)]}


_reg(
    "ar.mixed_expression", "big_arithmetic", "multiplication", _expr_params,
    lambda p: "Compute {} * {} + {} * {} - {} * {} exactly.".format(*p["v"]),
    lambda p: p["v"][0] * p["v"][1] + p["v"][2] * p["v"][3] - p["v"][4] * p["v"][5],
    lambda p: _schoolbook(p["v"][0], p["v"][1]) + _schoolbook(p["v"][2], p["v"][3]) - _schoolbook(p["v"][4], p["v"][5]),
)

_reg(
    "ar.power_digit_sum", "big_arithmetic", "digit_sums",
    lambda r, d: {"a": r.choice([x for x in range(2, 100) if x % 10]),
                  "e": r.randrange(*_lvl(d, (10, 40), (40, 90), (90, 200)))},
    lambda p: f"What is the sum of the decimal digits of {p['a']}^{p['e']}?",
    lambda p: sum(map(int, str(p["a"] ** p["e"]))),
    lambda p: sum(_digit_product([p["a"]] * p["e"])),
)


def _digit_product(factors: list[int]) -> list[int]:
    digits = [1]
    for f in factors:
        digits = _digits_mul(digits, f)
    return digits


def _rangeprod_params(r, d):
    a = r.randrange(2, 1000)
    return {"a": a, "b": a + r.randrange(*_lvl(d, (4, 8), (8, 16), (16, 30)))}


_reg(
    "ar.range_product_digit_sum", "big_arithmetic", "digit_sums", _rangeprod_params,
    lambda p: f"Let P be the product of all integers from {p['a']} to {p['b']} inclusive. "
    "What is the sum of the decimal digits of P?",
    lambda p: sum(map(int, str(math.prod(range(p["a"], p["b"] + 1))))),
    lambda p: sum(_digit_product(list(range(p["a"], p["b"] + 1)))),
)


def _bigmod_check(p):
    rem = 0
    for ch in str(p["n"]):
        rem = (rem * 10 + int(ch)) % p["m"]
    return rem


_reg(
    "ar.big_remainder", "big_arithmetic", "division",
    lambda r, d: {"n": _rand_digits(r, r.randrange(*_lvl(d, (16, 22), (30, 40), (50, 65)))),
                  "m": _rand_digits(r, _lvl(d, 3, 5, 8))},
    lambda p: f"What is the remainder when {p['n']} is divided by {p['m']}?",
    lambda p: p["n"] % p["m"],
    _bigmod_check,
)


def _floordiv_check(p):
    q, rem = 0, 0
    for ch in str(p["a"]):
        rem = rem * 10 + int(ch)
        digit = 0
        while rem >= p["b"]:
            rem -= p["b"]
            digit += 1
        q = q * 10 + digit
    return q


_reg(
    "ar.floor_division", "big_arithmetic", "division",
    lambda r, d: {"a": _rand_digits(r, r.randrange(*_lvl(d, (11, 14), (20, 25), (33, 40)))),
                  "b": _rand_digits(r, r.randrange(*_lvl(d, (4, 6), (8, 11), (14, 18))))},
    lambda p: f"What is the integer quotient floor({p['a']} / {p['b']})?",
    lambda p: p["a"] // p["b"],
    _floordiv_check,
)


def _isqrt_check(p):
    lo, hi = 0, p["n"] + 1  # invariant: lo^2 <= n < hi^2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid * mid <= p["n"]:
            lo = mid
        else:
            hi = mid
    return lo


_reg(
    "ar.integer_sqrt", "big_arithmetic", "integer_roots",
    lambda r, d: {"n": _rand_digits(r, r.randrange(*_lvl(d, (9, 12), (16, 21), (28, 35))))},
    lambda p: f"What is the largest integer r such that r^2 <= {p['n']}?",
    lambda p: math.isqrt(p["n"]),
    _isqrt_check,
)


def _basesum_answer(p):
    n, total = p["n"], 0
    while n:
        n, rem = divmod(n, p["b"])
        total += rem
    return total


def _basesum_check(p):  # Legendre: s_b(n) = n - (b - 1) * sum_{k>=1} floor(n / b^k)
    n, b = p["n"], p["b"]
    acc, power = 0, b
    while power <= n:
        acc += n // power
        power *= b
    return n - (b - 1) * acc


_reg(
    "ar.base_digit_sum", "big_arithmetic", "base_conversion",
    lambda r, d: {"n": _rand_digits(r, r.randrange(*_lvl(d, (7, 10), (13, 18), (22, 30)))), "b": r.randrange(2, 10)},
    lambda p: f"What is the sum of the digits of {p['n']} when it is written in base {p['b']}?",
    _basesum_answer, _basesum_check,
)

# ---------------------------------------------------------------- sequences


def _rec2_params(r, d):
    return {
        "p": r.randrange(1, 6), "q": r.randrange(1, 6), "r": r.randrange(0, 10),
        "a0": r.randrange(0, 10), "a1": r.randrange(0, 10),
        "n": r.randrange(*_lvl(d, (12, 26), (30, 81), (100, 401))), "m": r.randrange(1000, 100000),
    }


def _rec2_answer(p):
    a, b = p["a0"], p["a1"]
    for _ in range(p["n"] - 1):
        a, b = b, (p["p"] * b + p["q"] * a + p["r"]) % p["m"]
    return b % p["m"]


def _rec2_check(p):
    mat = [[p["p"], p["q"], p["r"]], [1, 0, 0], [0, 0, 1]]
    t = _mat_pow(mat, p["n"] - 1, p["m"])
    return (t[0][0] * p["a1"] + t[0][1] * p["a0"] + t[0][2]) % p["m"]


_reg(
    "sq.linear_recurrence2_mod", "sequences", "linear_recurrence", _rec2_params,
    lambda p: f"A sequence is defined by a(0) = {p['a0']}, a(1) = {p['a1']} and "
    f"a(n) = {p['p']}*a(n-1) + {p['q']}*a(n-2) + {p['r']} for n >= 2. "
    f"What is the remainder when a({p['n']}) is divided by {p['m']}?",
    _rec2_answer, _rec2_check,
)


def _rec3_params(r, d):
    return {
        "c": [r.choice([-3, -2, -1, 1, 2, 3]) for _ in range(3)], "init": [r.randrange(0, 8) for _ in range(3)],
        "n": r.randrange(*_lvl(d, (10, 21), (25, 61), (80, 301))), "m": r.randrange(1000, 100000),
    }


def _rec3_answer(p):
    a, b, c = p["init"]
    c1, c2, c3 = p["c"]
    for _ in range(p["n"] - 2):
        a, b, c = b, c, c1 * c + c2 * b + c3 * a
    return c % p["m"]


def _rec3_check(p):
    t = _mat_pow([p["c"], [1, 0, 0], [0, 1, 0]], p["n"] - 2, p["m"])
    a0, a1, a2 = p["init"]
    return (t[0][0] * a2 + t[0][1] * a1 + t[0][2] * a0) % p["m"]


def _signed(c: int, body: str) -> str:
    return f"{'-' if c < 0 else '+'} {abs(c)}*{body}"


_reg(
    "sq.linear_recurrence3_mod", "sequences", "linear_recurrence", _rec3_params,
    lambda p: "A sequence is defined by a(0) = {}, a(1) = {}, a(2) = {} and ".format(*p["init"])
    + f"a(n) = {p['c'][0]}*a(n-1) {_signed(p['c'][1], 'a(n-2)')} {_signed(p['c'][2], 'a(n-3)')} for n >= 3. "
    f"What is a({p['n']}) mod {p['m']}? Give the least non-negative residue (between 0 and {p['m'] - 1}).",
    _rec3_answer, _rec3_check,
)


def _lcg_params(r, d):
    m = r.randrange(*_lvl(d, (100, 1000), (1000, 10000), (10000, 10**6)))
    return {"m": m, "a": r.randrange(2, m), "c": r.randrange(1, m), "x0": r.randrange(m),
            "n": r.randrange(*_lvl(d, (8, 16), (20, 41), (50, 121)))}


def _lcg_answer(p):
    x = p["x0"]
    for _ in range(p["n"]):
        x = (p["a"] * x + p["c"]) % p["m"]
    return x


def _lcg_check(p):  # x_n = a^n x0 + c (a^n - 1) / (a - 1); the division is exact modulo m (a - 1)
    a, m, n = p["a"], p["m"], p["n"]
    big = m * (a - 1)
    an = pow(a, n, big)
    return (an * p["x0"] + p["c"] * ((an - 1) // (a - 1))) % m


_reg(
    "sq.lcg_iterate", "sequences", "iterated_maps", _lcg_params,
    lambda p: f"Let x(0) = {p['x0']} and x(k+1) = ({p['a']} * x(k) + {p['c']}) mod {p['m']}. What is x({p['n']})?",
    _lcg_answer, _lcg_check,
)


def _collatz_answer(p):
    n, steps = p["n"], 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


def _collatz_check(p):
    n, steps = p["n"], 0
    while n != 1:
        if n & 1:
            n, steps = (3 * n + 1) >> 1, steps + 2  # an odd step is always followed by a halving
        else:
            low = (n & -n).bit_length() - 1
            n, steps = n >> low, steps + low
    return steps


_reg(
    "sq.collatz_steps", "sequences", "iterated_maps",
    lambda r, d: {"n": r.randrange(*_lvl(d, (10, 10**4), (10**4, 10**6), (10**6, 10**8)))},
    lambda p: "Starting from n, repeatedly replace n by n/2 if n is even and by 3n+1 if n is odd. "
    f"How many steps does it take to reach 1 for the first time starting from n = {p['n']}?",
    _collatz_answer, _collatz_check,
)


def _floorsum_params(r, d):
    m = r.randrange(*_lvl(d, (3, 30), (30, 1000), (1000, 100000)))
    return {"m": m, "a": r.randrange(1, 3 * m), "b": r.randrange(0, 3 * m),
            "n": r.randrange(*_lvl(d, (20, 100), (1000, 10000), (20000, 200000)))}


def _floor_sum(n: int, m: int, a: int, b: int) -> int:
    """sum_{k=0}^{n-1} floor((a*k + b) / m), by the Euclidean reduction."""
    total = 0
    while True:
        if a >= m:
            total += (n - 1) * n // 2 * (a // m)
            a %= m
        if b >= m:
            total += n * (b // m)
            b %= m
        y = a * n + b
        if y < m:
            return total
        n, b, m, a = y // m, y % m, a, m


_reg(
    "sq.floor_sum", "sequences", "floor_sums", _floorsum_params,
    lambda p: f"Compute the sum of floor(({p['a']}*k + {p['b']}) / {p['m']}) over all integers k with 1 <= k <= {p['n']}.",
    lambda p: _floor_sum(p["n"] + 1, p["m"], p["a"], p["b"]) - p["b"] // p["m"],
    lambda p: sum((p["a"] * k + p["b"]) // p["m"] for k in range(1, p["n"] + 1)),
)


def _josephus_params(r, d):
    return {"n": r.randrange(*_lvl(d, (20, 200), (200, 2000), (2000, 20000))), "k": r.randrange(2, _lvl(d, 16, 40, 100))}


def _josephus_answer(p):
    pos = 0
    for size in range(2, p["n"] + 1):
        pos = (pos + p["k"]) % size
    return pos + 1


def _josephus_check(p):
    people, idx = list(range(1, p["n"] + 1)), 0
    while len(people) > 1:
        idx = (idx + p["k"] - 1) % len(people)
        people.pop(idx)
    return people[0]


_reg(
    "sq.josephus", "sequences", "elimination", _josephus_params,
    lambda p: f"{p['n']} people numbered 1 to {p['n']} stand in a circle. Counting starts at person 1 and proceeds "
    f"in increasing order; every {p['k']}-th person counted is removed (so the first person removed is number "
    f"{(p['k'] - 1) % p['n'] + 1}), and counting continues from the next remaining person. "
    "What is the number of the last person remaining?",
    _josephus_answer, _josephus_check,
)


def _powsum_params(r, d):
    lo = r.randrange(1, _lvl(d, 50, 5000, 100000))
    return {"lo": lo, "hi": lo + r.randrange(*_lvl(d, (20, 100), (1000, 10000), (20000, 200000))),
            "e": r.randrange(2, 6), "m": r.randrange(1000, 10**6)}


def _faulhaber(n: int, e: int) -> int:
    if e == 2:
        return n * (n + 1) * (2 * n + 1) // 6
    if e == 3:
        return (n * (n + 1) // 2) ** 2
    if e == 4:
        return n * (n + 1) * (2 * n + 1) * (3 * n * n + 3 * n - 1) // 30
    return n * n * (n + 1) ** 2 * (2 * n * n + 2 * n - 1) // 12


_reg(
    "sq.power_sum_mod", "sequences", "power_sums", _powsum_params,
    lambda p: f"Let S be the sum of k^{p['e']} over all integers k with {p['lo']} <= k <= {p['hi']}. "
    f"What is the remainder when S is divided by {p['m']}?",
    lambda p: (_faulhaber(p["hi"], p["e"]) - _faulhaber(p["lo"] - 1, p["e"])) % p["m"],
    lambda p: sum(pow(k, p["e"], p["m"]) for k in range(p["lo"], p["hi"] + 1)) % p["m"],
)

# ---------------------------------------------------------------- algorithm tracing
# The functions below are shown to the model verbatim (renamed to `f`) and the
# answer is whatever they return here.


def _tr_mix(n, a, b):
    x = a
    for i in range(1, n + 1):
        if x % 3 == 0:
            x = x // 3 + i
        elif x % 2 == 0:
            x = x + b * i
        else:
            x = 3 * x + 1
    return x


def _tr_euclid(a, b):
    total = 0
    steps = 0
    while b:
        total += (a // b) * (steps + 1)
        a, b = b, a % b
        steps += 1
    return total + a


def _tr_bits(x, rounds):
    for _ in range(rounds):
        x ^= (x << 3) & 0xFFFF
        x ^= x >> 5
        x = (x + 0x9E37) & 0xFFFF
    return x


def _tr_stack(xs):
    stack = []
    for v in xs:
        while stack and stack[-1] < v:
            v += stack.pop() % 7
        stack.append(v)
    return sum(i * s for i, s in enumerate(stack, 1))


def _tr_pairs(xs, m):
    count = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if (xs[i] * xs[j] + i) % m == j % m:
                count += xs[j] - xs[i]
    return count


def _tr_string(s, k):
    total = 0
    run = 1
    for i, ch in enumerate(s):
        if i > 0 and s[i - 1] == ch:
            run += 1
        else:
            run = 1
        code = (ord(ch) - ord("a") + k * i) % 26
        total = (total * 31 + code * run) % 10007
    return total


def _tr_flags(n, steps):
    flags = [False] * n
    for s in steps:
        for j in range(s % 4, n, s):
            flags[j] = not flags[j]
    return sum(i for i in range(n) if flags[i])


def _tr_lis(xs):
    best = [1] * len(xs)
    for i in range(len(xs)):
        for j in range(i):
            if xs[j] < xs[i] and best[j] + 1 > best[i]:
                best[i] = best[j] + 1
    return sum(best)


def _tr_edit(s, t):
    prev = [2 * j for j in range(len(t) + 1)]
    for i in range(1, len(s) + 1):
        cur = [2 * i]
        for j in range(1, len(t) + 1):
            sub = prev[j - 1] + abs(ord(s[i - 1]) - ord(t[j - 1]))
            cur.append(min(sub, prev[j] + 2, cur[j - 1] + 2))
        prev = cur
    return prev[-1]


def _source(func: Callable) -> str:
    src = textwrap.dedent(inspect.getsource(func))
    return src.replace(f"def {func.__name__}(", "def f(", 1).rstrip()


def _trace(id: str, family: str, func: Callable, params, check=None) -> None:
    def prompt(p: Params) -> str:
        return (
            f"Consider this Python function:\n\n```python\n{_source(func)}\n```\n\n"
            f"What does f({', '.join(repr(a) for a in p['args'])}) return?"
        )

    _reg(id, "algo_trace", family, params, prompt, lambda p: func(*p["args"]), check)


def _ints(r, n, lo, hi):
    return [r.randrange(lo, hi) for _ in range(n)]


def _word(r, n, letters):
    return "".join(r.choice(letters) for _ in range(n))


def _lis_check(p):
    xs = p["args"][0]

    @lru_cache(maxsize=None)
    def ending(i: int) -> int:
        return 1 + max((ending(j) for j in range(i) if xs[j] < xs[i]), default=0)

    return sum(ending(i) for i in range(len(xs)))


def _edit_check(p):
    s, t = p["args"]

    @lru_cache(maxsize=None)
    def go(i: int, j: int) -> int:
        if i == len(s):
            return 2 * (len(t) - j)
        if j == len(t):
            return 2 * (len(s) - i)
        return min(go(i + 1, j + 1) + abs(ord(s[i]) - ord(t[j])), go(i + 1, j) + 2, go(i, j + 1) + 2)

    return go(0, 0)


def _euclid_check(p):  # the quotients are the continued-fraction terms of a / b
    a, b = p["args"]
    terms = []
    while b:
        terms.append(a // b)
        a, b = b, a - (a // b) * b
    return sum(q * i for i, q in enumerate(terms, 1)) + a


_trace("tr.branch_loop", "loop_trace",
       _tr_mix, lambda r, d: {"args": [r.randrange(*_lvl(d, (8, 13), (15, 26), (30, 51))), r.randrange(2, 1000),
                                       r.randrange(1, 20)]})
_trace("tr.euclid_weighted", "loop_trace", _tr_euclid,
       lambda r, d: {"args": [r.randrange(*_lvl(d, (100, 1000), (10**4, 10**6), (10**8, 10**11))),
                              r.randrange(*_lvl(d, (10, 100), (10**3, 10**4), (10**6, 10**8)))]},
       _euclid_check)
_trace("tr.bit_mixer", "bit_trace", _tr_bits,
       lambda r, d: {"args": [r.randrange(1, 0x10000), r.randrange(*_lvl(d, (2, 4), (4, 7), (8, 13)))]})
_trace("tr.stack_merge", "list_trace", _tr_stack,
       lambda r, d: {"args": [_ints(r, r.randrange(*_lvl(d, (6, 9), (10, 15), (18, 27))), 1, 60)]})
_trace("tr.pair_scan", "list_trace", _tr_pairs,
       lambda r, d: {"args": [sorted(_ints(r, r.randrange(*_lvl(d, (6, 8), (9, 13), (14, 19))), 1, 50)),
                              r.randrange(2, 6)]})
_trace("tr.string_hash", "string_trace", _tr_string,
       lambda r, d: {"args": [_word(r, r.randrange(*_lvl(d, (5, 8), (9, 14), (16, 25))), "abcxyz"),
                              r.randrange(1, 9)]})
_trace("tr.toggle_flags", "loop_trace", _tr_flags,
       lambda r, d: {"args": [r.randrange(*_lvl(d, (12, 21), (25, 46), (60, 101))),
                              _ints(r, r.randrange(*_lvl(d, (3, 5), (5, 7), (7, 10))), 2, 13)]})
_trace("tr.lis_table", "dp_trace", _tr_lis,
       lambda r, d: {"args": [_ints(r, r.randrange(*_lvl(d, (7, 10), (11, 16), (18, 26))), 1, 100)]},
       _lis_check)
_trace("tr.weighted_edit_distance", "dp_trace", _tr_edit,
       lambda r, d: {"args": [_word(r, r.randrange(*_lvl(d, (4, 6), (7, 10), (11, 15))), "abcdef"),
                              _word(r, r.randrange(*_lvl(d, (4, 6), (7, 10), (11, 15))), "abcdef")]},
       _edit_check)

DOMAINS: tuple[str, ...] = tuple(sorted({t.domain for t in TEMPLATES.values()}))

# ---------------------------------------------------------------- generation


def split_of(prompt: str) -> str:
    """The one split a problem text may appear in."""
    h = int(hashlib.sha256(f"{GENERATOR_VERSION}|{prompt}".encode()).hexdigest()[:12], 16)
    return SPLITS[h % len(SPLITS)]


def templates_for(
    split: str, domains: list[str] | None = None, reserved: frozenset[str] = RESERVED_FAMILIES
) -> list[Template]:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if domains is not None:
        unknown = set(domains) - set(DOMAINS)
        if unknown:
            raise ValueError(f"unknown domains {sorted(unknown)}; expected a subset of {DOMAINS}")
    return [
        t for t in TEMPLATES.values()
        if (domains is None or t.domain in domains) and (split in RESERVED_SPLITS or t.family not in reserved)
    ]


def instantiate(template: Template, rng: random.Random, difficulty: int) -> tuple[Params, str]:
    params = template.params(rng, difficulty)
    return params, template.prompt(params) + TAIL


def generate(
    split: str,
    seed: int,
    n_per_template: int,
    domains: list[str] | None = None,
    *,
    reserved: frozenset[str] = RESERVED_FAMILIES,
    max_tries_per_task: int = 400,
) -> list[Task]:
    """Draw `n_per_template` distinct tasks from every template allowed in `split`.

    Difficulty levels are cycled so each gets a third of a template's tasks.
    Raises RuntimeError if a template cannot supply enough distinct problems
    (its parameter space at some level is too small for the request).
    """
    if n_per_template < 0:
        raise ValueError("n_per_template must be >= 0")
    tasks: list[Task] = []
    for tpl in templates_for(split, domains, reserved):
        rng = random.Random(derive_seed(GENERATOR_VERSION, split, seed, tpl.id))
        seen: set[str] = set()
        for i in range(n_per_template):
            difficulty = i % N_DIFFICULTIES
            for _ in range(max_tries_per_task):
                params, prompt = instantiate(tpl, rng, difficulty)
                if prompt not in seen and split_of(prompt) == split:
                    break
            else:
                raise RuntimeError(
                    f"template {tpl.id} difficulty {difficulty} ran out of distinct problems for split {split}"
                )
            seen.add(prompt)
            tasks.append(
                Task(
                    task_id=f"{split}-{content_hash([GENERATOR_VERSION, tpl.id, prompt])}",
                    gen=0,
                    domain=tpl.domain,
                    kind=tpl.id,
                    prompt=prompt,
                    verifier_spec={
                        "type": "exact", "answer": tpl.answer(params), "template": tpl.id, "difficulty": difficulty,
                    },
                    proposer_ckpt=GENERATOR_VERSION,
                    seed=seed,
                )
            )
    return tasks
