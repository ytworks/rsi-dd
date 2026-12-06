import pytest

from rsi.select import redundancy as R


def test_ngram_set_and_jaccard():
    a = R.ngram_set([1, 2, 3, 4, 5], 2)
    assert a == {(1, 2), (2, 3), (3, 4), (4, 5)}
    assert R.ngram_set([1, 2], 4) == {(1, 2)}          # shorter than n: one short gram
    assert R.ngram_set([], 4) == frozenset()
    with pytest.raises(ValueError):
        R.ngram_set([1], 0)
    b = R.ngram_set([1, 2, 3, 9, 9], 2)                # shares (1,2), (2,3) of 6 distinct grams
    assert R.jaccard(a, b) == pytest.approx(2 / 6)
    assert R.jaccard(a, a) == 1.0
    assert R.jaccard(a, frozenset()) == 0.0 and R.jaccard(frozenset(), frozenset()) == 0.0


def test_novelty_is_distance_to_the_closest_used_example():
    used = [R.ngram_set(range(50), 3), R.ngram_set(range(100, 150), 3)]
    same = R.ngram_set(range(50), 3)
    half = R.ngram_set(list(range(26)) + list(range(500, 524)), 3)
    fresh = R.ngram_set(range(1000, 1050), 3)
    assert R.novelty(same, used) == 0.0
    assert R.novelty(fresh, used) == 1.0
    assert 0.0 < R.novelty(half, used) < 1.0
    assert R.novelty(same, []) == 1.0                  # nothing trained on yet
    assert R.novelty_scores([same, fresh], used) == [0.0, 1.0]


def test_brevity_is_shortest_over_own_length():
    assert R.brevity(200, 100) == 0.5
    assert R.brevity(100, 100) == 1.0
    assert R.brevity(50, 100) == 1.0                   # capped
    assert R.brevity(0, 100) == 0.0 and R.brevity(100, 0) == 0.0
    got = R.brevity_scores(["t1", "t1", "t2", "t3"], [100, 250, 80, 0])
    assert got == [1.0, 0.4, 1.0, 0.0]
    # a shorter verified solution exists outside the candidates
    got = R.brevity_scores(["t1", "t1", "t2"], [100, 250, 80], known_shortest={"t1": 50, "zz": 1})
    assert got == [0.5, 0.2, 1.0]
    with pytest.raises(ValueError):
        R.brevity_scores(["t1"], [1, 2])


def test_greedy_select_penalises_redundant_candidates():
    # 0 and 1 are near-duplicates with the two best base scores; 2 is distinct but lower
    base = [1.0, 0.95, 0.7, 0.1]
    sim = [[1.0, 0.9, 0.0, 0.0], [0.9, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.2], [0.0, 0.0, 0.2, 1.0]]
    plain = R.greedy_select(base, None, 2, 0.5)
    assert plain.order == (0, 1) and plain.redundancy == (0.0, 0.0, 0.0, 0.0)
    res = R.greedy_select(base, lambda j: sim[j], 2, 0.5)
    assert res.order == (0, 2)                         # 0.95 - 0.5*0.9 = 0.5 < 0.7
    # redundancy: picked -> value when picked; others -> highest similarity to the selection
    assert res.redundancy == pytest.approx((0.0, 0.9, 0.0, 0.2))
    assert res.score == pytest.approx((1.0, 0.95 - 0.45, 0.7, 0.1 - 0.1))
    # a weak penalty keeps the duplicate
    assert R.greedy_select(base, lambda j: sim[j], 2, 0.1).order == (0, 1)
    assert R.greedy_select(base, lambda j: sim[j], 2, 0.1).redundancy[1] == pytest.approx(0.9)


def test_greedy_select_limits_ties_and_eligibility():
    base = [0.5, 0.5, 0.5, -1.0]
    assert R.greedy_select(base, None, 2, 1.0).order == (0, 1)          # ties: lower index
    assert R.greedy_select(base, None, 10, 1.0).order == (0, 1, 2, 3)   # k larger than n
    assert R.greedy_select(base, None, 0, 1.0).order == ()
    assert R.greedy_select(base, None, 4, 1.0, min_score=0.0).order == (0, 1, 2)
    res = R.greedy_select(base, None, 2, 1.0, eligible=[False, True, True, True])
    assert res.order == (1, 2) and len(res.score) == 4
    assert R.greedy_select([], None, 3, 1.0).order == ()
    # min_score applies to the penalised score
    sim = [[1.0, 1.0], [1.0, 1.0]]
    assert R.greedy_select([1.0, 0.9], lambda j: sim[j], 2, 1.0, min_score=0.0).order == (0,)


def test_combined_sim_row_takes_the_maximum_and_clips():
    grad = [[1.0, -0.4, 0.3], [-0.4, 1.0, 0.1], [0.3, 0.1, 1.0]]
    sets = [R.ngram_set([1, 2, 3, 4], 2), R.ngram_set([1, 2, 3, 4], 2), R.ngram_set([7, 8, 9], 2)]
    row = R.combined_sim_row(grad, R.ngram_sim_row(sets), None)
    assert row(0) == pytest.approx([1.0, 1.0, 0.3])    # n-gram duplicate beats the negative cosine
    assert R.combined_sim_row(grad)(1) == pytest.approx([0.0, 1.0, 0.1])
    with pytest.raises(ValueError):
        R.combined_sim_row(None)


def test_pick_representatives_covers_the_clusters():
    fam = [list(range(s, s + 40)) for s in (0, 1000, 2000)]
    seqs = [fam[0], fam[0][:-1] + [5], fam[1], fam[1][:-2] + [6, 7], fam[2], fam[0][1:] + [8]]
    sets = [R.ngram_set(s, 3) for s in seqs]
    cl = R.pick_representatives(sets, 3)
    assert cl == R.pick_representatives(sets, 3)       # deterministic
    assert len(cl.representatives) == 3
    groups = {tuple(sorted(i for i in range(6) if cl.assignment[i] == r)) for r in cl.representatives}
    assert groups == {(0, 1, 5), (2, 3), (4,)}
    assert all(cl.assignment[r] == r and cl.similarity[r] == 1.0 for r in cl.representatives)
    assert all(0.5 < cl.similarity[i] <= 1.0 for i in range(6))
    # the starting point follows the priority; k is capped at n; k = 0 assigns nothing
    assert R.pick_representatives(sets, 1, priority=[0, 0, 0, 0, 9, 0]).representatives == (4,)
    assert sorted(R.pick_representatives(sets, 99).representatives) == list(range(6))
    assert R.pick_representatives(sets, 0).assignment == (-1,) * 6
