import pytest

from rsi.curriculum import frontier as fr
from rsi.curriculum.frontier import Decision, TaskStats


def test_pass_rate():
    assert fr.pass_rate([True, False, False, True]) == 0.5
    with pytest.raises(ValueError):
        fr.pass_rate([])


def test_frontier_score():
    assert fr.frontier_score(0.25, 1.0) == 0.75
    assert fr.frontier_score(1.0, 1.0) == 0.0
    assert fr.frontier_score(0.0, 0.0) == 0.0
    assert fr.frontier_score(0.5, 0.5) == 0.25
    with pytest.raises(ValueError):
        fr.frontier_score(1.2, 1.0)


def test_proposer_reward():
    assert fr.proposer_reward(True, 0.25, 1.0) == 0.75
    assert fr.proposer_reward(True, 0.25, 0.3) == 0.75                  # indicator, not the rate
    assert fr.proposer_reward(True, 0.25, 0.0) == 0.0                   # teacher failed too
    assert fr.proposer_reward(False, 0.0, 1.0) == 0.0                   # invalid proposal
    assert fr.proposer_reward(True, 1.0, 1.0) == 0.0                    # trivial for the student
    assert fr.proposer_reward(True, 0.25, 1.0, redundancy=0.5, lam=0.4) == pytest.approx(0.55)
    assert fr.proposer_reward(False, 0.0, 0.0, redundancy=1.0) == -fr.DEFAULT_LAMBDA


def test_decide():
    assert fr.decide(1.0, 1.0) is Decision.drop
    assert fr.decide(1.0, None) is Decision.drop
    assert fr.decide(1.0, 0.0) is Decision.drop
    assert fr.decide(0.5, 1.0) is Decision.keep
    assert fr.decide(0.0, 1.0) is Decision.keep
    assert fr.decide(0.875, 0.0) is Decision.hold
    assert fr.decide(0.0, 0.0) is Decision.hold
    with pytest.raises(ValueError):
        fr.decide(0.5, None)


def test_partition_ranks_kept_tasks_by_frontier_score():
    stats = [
        TaskStats("easy", "code", 1.0, None),
        TaskStats("mid", "code", 0.5, 1.0),
        TaskStats("hard", "code", 0.0, 1.0, redundancy=0.2),
        TaskStats("unsolved", "code", 0.0, 0.0),
        TaskStats("nearly", "code", 0.875, 1.0),
    ]
    part = fr.partition(stats, lam=0.5)
    assert [a.stats.task_id for a in part.keep] == ["hard", "mid", "nearly"]
    assert [a.score for a in part.keep] == [1.0, 0.5, 0.125]
    assert part.keep[0].reward == pytest.approx(0.9)
    assert [a.stats.task_id for a in part.drop] == ["easy"]
    assert [a.stats.task_id for a in part.hold] == ["unsolved"]
    assert part.hold[0].score == 0.0 and part.hold[0].reward == 0.0


def test_controller_direction():
    c = fr.DifficultyController(initial=0.5)
    assert c.band == (0.2, 0.6) and c.difficulty("code") == 0.5
    assert c.update("code", 0.9) > 0.5                 # students pass too often -> harder
    assert c.update("math", 0.05) < 0.5                # too hard -> easier
    assert c.update("logic", 0.4) == 0.5               # inside the band -> unchanged
    assert c.update("logic", 0.2) == 0.5 and c.update("logic", 0.6) == 0.5
    assert c.difficulty("code") > 0.5 > c.difficulty("math")       # domains are independent
    far, near = fr.DifficultyController(initial=0.5), fr.DifficultyController(initial=0.5)
    assert far.update("d", 1.0) > near.update("d", 0.65) > 0.5     # larger miss, larger step


def test_controller_clamps_and_converges_into_band():
    c = fr.DifficultyController(initial=0.95)
    for _ in range(20):
        c.update("code", 1.0)
    assert c.difficulty("code") == 1.0
    for _ in range(100):
        c.update("code", 0.0)
    assert c.difficulty("code") == 0.0

    # simulated student: pass rate falls linearly with difficulty
    c = fr.DifficultyController(initial=0.0)
    p = lambda d: 1.0 - d
    for _ in range(50):
        c.update("code", p(c.difficulty("code")))
    assert 0.2 <= p(c.difficulty("code")) <= 0.6


def test_controller_update_from_stats_and_json():
    c = fr.DifficultyController(initial=0.5, min_tasks=3)
    stats = [TaskStats(f"c{i}", "code", 1.0) for i in range(3)]
    stats += [TaskStats("bad", "code", 0.0, valid=False)]          # invalid proposals do not count
    stats += [TaskStats(f"m{i}", "math", 0.0, 0.0) for i in range(2)]      # below min_tasks
    updated = c.update_from(stats)
    assert set(updated) == {"code"} and updated["code"] > 0.5 and c.difficulty("math") == 0.5
    again = fr.DifficultyController.from_json(c.to_json())
    assert again.knobs == c.knobs and again.band == c.band and again.min_tasks == 3
    with pytest.raises(ValueError):
        fr.DifficultyController(band=(0.6, 0.2))
