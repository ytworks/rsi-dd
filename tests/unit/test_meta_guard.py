"""meta_dev access guard: rounding, the query cap and its persistence."""
import json
import random

import pytest

from rsi.eval.harness import ItemResult
from rsi.meta.guard import (
    DEFAULT_MAX_QUERIES, STEP_PP, AggregateComparison, AggregateScore, MetaDevGuard, QueryLimitExceeded, round_pp,
)


def results(p, *, n=200, seed=0, domains=("a", "b"), seeds=(1,), tag="item"):
    """n items per domain; item i of every call is the same task, solved with probability p."""
    rng = random.Random(seed)
    return [ItemResult(f"{tag}-{d}-{i}", d, f"{d}.t{i % 20}", None, "m", s, rng.random() < p, 50, 1.0)
            for d in domains for i in range(n) for s in seeds]


def exact(rs):
    by = {}
    for r in rs:
        by.setdefault(r.domain, []).append(r.correct)
    return sum(sum(v) / len(v) for v in by.values()) / len(by)


def test_round_pp_is_the_half_point_grid():
    assert STEP_PP == 0.5
    assert [round_pp(x) for x in (0.0, 0.0024, 0.0026, 0.5, 0.6149, 0.6151, 1.0, -0.0026, -0.012)] == \
        [0.0, 0.0, 0.5, 50.0, 61.5, 61.5, 100.0, -0.5, -1.0]
    rng = random.Random(0)
    for _ in range(2000):
        x = rng.uniform(-1, 1)
        r = round_pp(x)
        assert (r * 2) == int(r * 2) and abs(r - 100 * x) <= 0.25 + 1e-9


def test_scores_are_macro_averaged_and_rounded(tmp_path):
    g = MetaDevGuard(tmp_path, 3)
    rs = results(0.613, n=317) + results(0.2, n=40, domains=("small",))
    s = g.run_trial("t1", lambda: rs)
    assert isinstance(s, AggregateScore) and s.n_items == 2 * 317 + 40
    assert (s.score_pp * 2) == int(s.score_pp * 2) and abs(s.score_pp - 100 * exact(rs)) <= 0.25 + 1e-9
    micro = 100 * sum(r.correct for r in rs) / len(rs)
    assert abs(s.score_pp - micro) > 5  # the small domain counts as much as the large ones
    # several seeds per item: an item's score is its mean over seeds
    two = [ItemResult("x", "d", "c", None, "m", 1, True, 1, 1.0), ItemResult("x", "d", "c", None, "m", 2, False, 1, 1.0)]
    assert g.run_trial("t2", lambda: two) == AggregateScore(1, 50.0)


def test_compare_is_paired_and_rounded(tmp_path):
    g = MetaDevGuard(tmp_path, 0)
    base = results(0.5, n=150, seed=1)  # 2 x 150 items: no difference lands exactly between two grid points
    better = [r if r.correct or i % 5 else ItemResult(r.task_id, r.domain, r.cluster, None, "m", r.seed, True, 50, 1.0)
              for i, r in enumerate(base)]
    g.run_trial("base", lambda: base)
    g.run_trial("better", lambda: better)
    c = g.compare("better", "base", alpha=0.05, n_boot=300, seed=1)
    assert isinstance(c, AggregateComparison) and c.n_items == 300 and c.alpha == 0.05
    assert c.estimate_pp == round_pp(exact(better) - exact(base)) and 0 < c.lower_pp < c.estimate_pp
    assert all((v * 2) == int(v * 2) for v in (c.estimate_pp, c.lower_pp))
    back = g.compare("base", "better", alpha=0.05, n_boot=300, seed=1)
    assert back.estimate_pp == -c.estimate_pp and back.lower_pp < 0
    # results that do not cover the same items and seeds cannot be compared
    g.run_trial("other", lambda: results(0.5, tag="other"))
    with pytest.raises(ValueError, match="same tasks"):
        g.compare("other", "base", alpha=0.05, n_boot=50)
    with pytest.raises(LookupError):
        g.compare("never-run", "base", alpha=0.05)


def test_bad_results_fail_the_trial_without_using_a_query(tmp_path):
    g = MetaDevGuard(tmp_path, 0)
    r = results(0.5, n=2)
    for bad, why in (([], "no results"), ([{"task_id": "x", "correct": True}], "ItemResult"), (r + r[:1], "duplicate")):
        with pytest.raises(ValueError, match=why):
            g.run_trial("t", lambda bad=bad: bad)
    with pytest.raises(RuntimeError, match="boom"):
        g.run_trial("t", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert g.n_queries == 0 and not g.has_score("t")


def test_cap_raises_and_the_trial_is_not_even_run(tmp_path):
    g = MetaDevGuard(tmp_path, 1, max_queries=3)
    assert (g.cap, g.n_queries, g.remaining) == (3, 0, 3)
    for i in range(3):
        g.run_trial(f"t{i}", lambda i=i: results(0.5, seed=i))
    assert (g.n_queries, g.remaining) == (3, 0)
    ran = []
    with pytest.raises(QueryLimitExceeded, match="generation 1") as e:
        g.run_trial("t3", lambda: ran.append(1) or results(0.5))
    assert not ran and e.value.cap == 3 and e.value.gen == 1
    with pytest.raises(QueryLimitExceeded):
        g.compare("t0", "t1", alpha=0.05, n_boot=50)
    assert g.n_queries == 3
    assert DEFAULT_MAX_QUERIES == 16
    with pytest.raises(ValueError):
        MetaDevGuard(tmp_path, 1, max_queries=0)


def test_count_survives_restart_and_the_cap_cannot_be_raised(tmp_path):
    g = MetaDevGuard(tmp_path, 2, max_queries=4)
    first = g.run_trial("t0", lambda: results(0.6, seed=0))
    g.run_trial("t1", lambda: results(0.6, seed=1))
    cmp = g.compare("t0", "t1", alpha=0.05, n_boot=50)
    del g

    g2 = MetaDevGuard(tmp_path, 2, max_queries=1000)  # "restart" asking for a bigger cap
    assert (g2.cap, g2.n_queries, g2.remaining) == (4, 3, 1)
    # the same questions get the stored answers, cost nothing, and do not reveal a fresh draw
    assert g2.run_trial("t0", lambda: results(0.9, seed=99)) == first
    g2.run_trial("t1", lambda: results(0.1, seed=98))
    assert g2.compare("t0", "t1", alpha=0.05, n_boot=50) == cmp
    assert g2.n_queries == 3
    # other test settings are a new question
    g2.compare("t0", "t1", alpha=0.01, n_boot=50)
    with pytest.raises(QueryLimitExceeded):
        g2.run_trial("t2", lambda: results(0.5))
    with pytest.raises(QueryLimitExceeded):
        MetaDevGuard(tmp_path, 2, max_queries=1000).run_trial("t3", lambda: results(0.5))

    # a lower cap takes effect and stays
    assert MetaDevGuard(tmp_path, 2, max_queries=2).cap == 2
    assert MetaDevGuard(tmp_path, 2, max_queries=50).cap == 2
    # generations are counted separately
    other = MetaDevGuard(tmp_path, 3, max_queries=4)
    assert other.n_queries == 0 and other.run_trial("t0", lambda: results(0.5)).n_items == 400


def test_ledger_holds_aggregates_only_and_damage_never_frees_queries(tmp_path):
    g = MetaDevGuard(tmp_path, 0, max_queries=5)
    rs = results(0.5, tag="SECRETITEM")
    g.run_trial("t0", lambda: rs)
    g.run_trial("t1", lambda: results(0.55, tag="SECRETITEM", seed=4))
    g.compare("t1", "t0", alpha=0.05, n_boot=50)
    text = g.path.read_text()
    assert "SECRETITEM" not in text and "SECRETITEM" not in repr(g)
    rows = [json.loads(line) for line in text.splitlines()]
    assert [r["kind"] for r in rows] == ["cap", "score", "score", "compare"]
    assert set(rows[1]["answer"]) == {"n_items", "score_pp"}
    assert set(rows[3]["answer"]) == {"n_items", "estimate_pp", "lower_pp", "alpha"}

    with open(g.path, "ab") as f:  # a torn write and a junk line
        f.write(b'{"kind":"score","key":"score:t9","answ')
    assert MetaDevGuard(tmp_path, 0, max_queries=5).n_queries == 4
    g.run_trial("t2", lambda: results(0.5, seed=5))  # appended on a fresh line
    assert g.n_queries == 5 and g.has_score("t2") and not g.has_score("t9")
    with pytest.raises(QueryLimitExceeded):
        g.run_trial("t3", lambda: results(0.5))
    # a forged cap line cannot raise the cap, and removing nothing but appending garbage only costs
    with open(g.path, "ab") as f:
        f.write(b'{"kind":"cap","cap":100000}\n{"kind":"cap","cap":"many"}\n')
    g3 = MetaDevGuard(tmp_path, 0, max_queries=5)
    assert g3.cap == 5 and g3.n_queries == 6 and g3.remaining == 0


def test_read_only_serves_stored_answers_and_never_writes(tmp_path):
    g = MetaDevGuard(tmp_path, 0, max_queries=8)
    a = g.run_trial("t0", lambda: results(0.5))
    before = g.path.read_bytes()

    ro = MetaDevGuard(tmp_path, 0, max_queries=8, read_only=True)
    assert ro.remaining == 0 and ro.run_trial("t0", lambda: results(0.7, seed=3)) == a
    with pytest.raises(QueryLimitExceeded, match="read-only"):
        ro.run_trial("new", lambda: results(0.5))
    ro.run_trial("t0", lambda: results(0.5))
    with pytest.raises(QueryLimitExceeded, match="read-only"):
        ro.compare("t0", "t0", alpha=0.05)
    assert g.path.read_bytes() == before
    fresh = MetaDevGuard(tmp_path / "nowhere", 0, read_only=True)
    with pytest.raises(QueryLimitExceeded):
        fresh.run_trial("t0", lambda: results(0.5))
    assert not (tmp_path / "nowhere").exists()


def test_forget_drops_the_per_item_results(tmp_path):
    g = MetaDevGuard(tmp_path, 0)
    g.run_trial("t0", lambda: results(0.5))
    g.run_trial("t1", lambda: results(0.5, seed=1))
    g.forget()
    with pytest.raises(LookupError):
        g.compare("t0", "t1", alpha=0.05)
