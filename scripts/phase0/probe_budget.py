"""Phase 0: accuracy and cost versus inference budget on generated integer-answer problems.

Answers are computed by brute force, so no model output is trusted.

    python scripts/phase0/probe_budget.py --base http://localhost:8000/v1 --effort none,medium,max
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import time
from itertools import product

import httpx

TAIL = " Answer with only the integer on the last line."


def problems(seed: int = 0, per_kind: int = 5):
    r = random.Random(seed)
    out = []
    for _ in range(per_kind):
        n, m = r.randrange(3000, 9000), r.choice([2310, 30030, 1155, 3003])
        out.append(("coprime", f"How many integers n with 1 <= n <= {n} satisfy gcd(n, {m}) = 1?",
                    sum(1 for k in range(1, n + 1) if math.gcd(k, m) == 1)))
        a, b, c, mod = r.randrange(3, 30), r.randrange(5, 12), r.randrange(5, 9), r.choice([1000, 10007, 2025])
        out.append(("powmod", f"What is the remainder when {a}^({b}^{c}) is divided by {mod}?", pow(a, b**c, mod)))
        e = r.randrange(120, 260)
        out.append(("digitsum", f"What is the sum of the decimal digits of 2^{e}?", sum(map(int, str(2**e)))))
        f = r.randrange(25, 45)
        out.append(("factdigits", f"What is the sum of the decimal digits of {f}! (factorial)?",
                    sum(map(int, str(math.factorial(f))))))
        L, k = r.randrange(12, 18), r.choice([3, 4])
        cnt = sum(1 for x in range(2**L)
                  if "0" * k not in format(x, f"0{L}b") and "1" * k not in format(x, f"0{L}b"))
        out.append(("runs", f"How many binary strings of length {L} contain no {k} consecutive equal digits?", cnt))
        R = r.randrange(300, 900)
        s = math.isqrt(R) + 1
        out.append(("lattice", f"How many integer lattice points (x, y) satisfy x^2 + y^2 <= {R}?",
                    sum(1 for x in range(-s, s + 1) for y in range(-s, s + 1) if x * x + y * y <= R)))
        n2, k2 = r.randrange(8, 13), r.randrange(6, 11)
        poly = [1]
        for _i in range(n2):
            new = [0] * (len(poly) + 2)
            for i, v in enumerate(poly):
                for d in range(3):
                    new[i + d] += v
            poly = new
        out.append(("trinomial", f"What is the coefficient of x^{k2} in the expansion of (1 + x + x^2)^{n2}?", poly[k2]))
        N, lim = r.randrange(2000, 6000), r.choice([(7, 3), (11, 5), (13, 2), (9, 4)])
        pr = [p for p in range(2, N) if all(p % q for q in range(2, math.isqrt(p) + 1))]
        out.append(("primes", f"How many primes p < {N} satisfy p mod {lim[0]} = {lim[1]}?",
                    sum(1 for p in pr if p % lim[0] == lim[1])))
        tot, caps = r.randrange(15, 30), [r.randrange(6, 14) for _ in range(4)]
        out.append(("bounded", f"How many integer solutions (w, x, y, z) are there to w + x + y + z = {tot} with "
                    + ", ".join(f"0 <= {v} <= {c_}" for v, c_ in zip("wxyz", caps)) + "?",
                    sum(1 for t in product(*[range(c_ + 1) for c_ in caps]) if sum(t) == tot)))
        q = r.randrange(40, 120)
        out.append(("divsum", f"Let f(n) be the sum of the positive divisors of n. Compute the sum of f(n) for n from 1 to {q}.",
                    sum(d for n in range(1, q + 1) for d in range(1, n + 1) if n % d == 0)))
    return out


async def one(c, base, model, prompt, ans, effort, seed, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt + TAIL}],
            "max_tokens": max_tokens, "seed": seed}
    if effort:
        body["reasoning_effort"] = effort
    j = (await c.post(f"{base}/chat/completions", json=body)).json()
    txt = (j["choices"][0]["message"].get("content") or "").replace(",", "")
    nums = re.findall(r"-?\d+", txt.strip().splitlines()[-1]) if txt.strip() else []
    return bool(nums) and int(nums[-1]) == ans, j["usage"]["completion_tokens"], j["choices"][0]["finish_reason"]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000/v1")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=24000)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    probs = problems()
    async with httpx.AsyncClient(timeout=7200, limits=httpx.Limits(max_connections=600)) as c:
        model = (await c.get(f"{a.base}/models")).json()["data"][0]["id"]
        for e in a.effort.split(","):
            t0 = time.perf_counter()
            rs = await asyncio.gather(*[one(c, a.base, model, p, ans, e, s, a.max_tokens)
                                        for _k, p, ans in probs for s in range(a.seeds)])
            dt = time.perf_counter() - t0
            kinds: dict[str, list[bool]] = {}
            for (k, _p, _a), i in zip(probs, range(len(probs))):
                kinds.setdefault(k, []).extend(x[0] for x in rs[i * a.seeds:(i + 1) * a.seeds])
            toks = sum(x[1] for x in rs)
            print(json.dumps({
                "label": a.label, "model": model, "effort": e, "n": len(rs),
                "acc": round(sum(x[0] for x in rs) / len(rs), 4),
                "mean_tokens": round(toks / len(rs)), "truncated": sum(x[2] == "length" for x in rs),
                "wall_s": round(dt, 1), "tok_per_s": round(toks / dt),
                "acc_by_kind": {k: round(sum(v) / len(v), 2) for k, v in kinds.items()},
            }), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
