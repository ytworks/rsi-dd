import random
from types import SimpleNamespace

import pytest

from rsi.teacher.cost_policy import CostPolicy


def simulate(policy, env, domain="code", difficulty=0.5, rounds=400, env_seed=0):
    """env: level -> (solve probability, mean tokens). Returns the chosen levels."""
    rng = random.Random(env_seed)
    chosen = []
    for _ in range(rounds):
        lv = policy.choose(domain, difficulty)
        p, cost = env[lv]
        policy.update(domain, difficulty, lv, solved=rng.random() < p, tokens=cost * rng.uniform(0.7, 1.3))
        chosen.append(lv)
    return chosen


# Easy band: L1 nearly always suffices; higher levels only add cost.
EASY = {1: (0.85, 1000), 2: (0.90, 4000), 3: (0.92, 7000)}
# Hard band: starting at L1 mostly wastes a sample before escalating; L2 is the cheapest sufficient start.
HARD = {1: (0.10, 2000), 2: (0.80, 5000), 3: (0.85, 12000)}


def test_converges_to_cheapest_sufficient_level():
    pol = CostPolicy(seed=1)
    chosen = simulate(pol, EASY)
    assert chosen[-100:].count(1) >= 85 and pol.best("code", 0.5) == 1
    assert len(set(chosen)) == 3                       # every arm was explored

    pol = CostPolicy(seed=1)
    chosen = simulate(pol, HARD)
    assert chosen[-100:].count(2) >= 85 and pol.best("code", 0.5) == 2
    rates = pol.expected_rate("code", 0.5)
    assert rates[2] > rates[3] > rates[1]


def test_bands_and_domains_learn_independently():
    pol = CostPolicy(seed=3)
    simulate(pol, EASY, difficulty=0.1)
    simulate(pol, HARD, difficulty=0.9)
    assert pol.best("code", 0.1) == 1 and pol.best("code", 0.9) == 2
    assert pol.band(0.1) == "0" and pol.band(0.5) == "1" and pol.band(1.0) == "2" and pol.band(None) == "na"
    assert pol.band(-5) == "0" and pol.band(7) == "2"
    assert pol.stats("math", 0.1)[1].n == 0            # untouched domain


def test_reproducible_given_seed():
    a, b = CostPolicy(seed=11), CostPolicy(seed=11)
    assert simulate(a, HARD, rounds=150) == simulate(b, HARD, rounds=150)
    assert a.to_json() == b.to_json()
    c = CostPolicy(seed=12)
    assert simulate(c, HARD, rounds=150) != simulate(CostPolicy(seed=11), HARD, rounds=150)


def test_explicit_seed_makes_choice_independent_of_call_order():
    pol = CostPolicy(seed=5)
    first = [pol.choose("code", 0.5, seed=s) for s in range(30)]
    again = [pol.choose("code", 0.5, seed=s) for s in reversed(range(30))][::-1]
    assert first == again and len(set(first)) > 1      # prior alone: all arms get picked
    assert pol.to_dict()["n_choices"] == {}            # no internal counter consumed


def test_json_roundtrip_continues_identically(tmp_path):
    pol = CostPolicy(levels=(1, 2, 3), seed=4, n_bands=2, prior_tokens=3000.0)
    simulate(pol, HARD, rounds=60)
    path = tmp_path / "policy.json"
    pol.save(path)
    loaded = CostPolicy.load(path)
    assert loaded.to_dict() == pol.to_dict()
    assert simulate(loaded, HARD, rounds=40, env_seed=9) == simulate(pol, HARD, rounds=40, env_seed=9)


def test_update_from_result_and_validation():
    pol = CostPolicy()
    task = SimpleNamespace(domain="code", est_difficulty=0.2)
    pol.update_from_result(task, SimpleNamespace(start_level=2, solved=True, total_tokens=1234))
    arm = pol.stats("code", 0.2)[2]
    assert (arm.n, arm.solved, arm.tokens) == (1, 1, 1234.0)
    with pytest.raises(ValueError):
        pol.update("code", 0.2, 7, solved=True, tokens=1)
    with pytest.raises(ValueError):
        pol.update("code", 0.2, 1, solved=True, tokens=-1)
    with pytest.raises(ValueError):
        CostPolicy(levels=())


def test_cold_start_uses_the_default_until_a_band_has_runs():
    pol = CostPolicy((2, 3), seed=4)
    assert pol.n_runs("azr", 0.9) == 0
    assert {pol.choose("azr", 0.9, seed=s, default=2, min_runs=3) for s in range(40)} == {2}
    for _ in range(2):
        pol.update("azr", 0.9, 2, solved=False, tokens=20_000)
    assert pol.n_runs("azr", 0.9) == 2 and pol.choose("azr", 0.9, seed=1, default=2, min_runs=3) == 2
    pol.update("azr", 0.9, 2, solved=False, tokens=20_000)
    # enough evidence: Thompson sampling takes over and tries the other level too
    assert {pol.choose("azr", 0.9, seed=s, default=2, min_runs=3) for s in range(40)} == {2, 3}
    assert {pol.choose("azr", 0.1, seed=s, default=3, min_runs=3) for s in range(40)} == {3}   # another band
    with pytest.raises(ValueError):
        pol.choose("azr", 0.9, default=1)


def test_with_levels_keeps_the_statistics_of_shared_levels():
    pol = CostPolicy((2, 3), seed=4)
    pol.update("azr", 0.5, 2, solved=True, tokens=100)
    pol.update("azr", 0.5, 3, solved=False, tokens=900)
    wider = pol.with_levels((2, 3, 4))
    assert wider.levels == (2, 3, 4) and wider.seed == 4
    assert wider.stats("azr", 0.5)[2].solved == 1 and wider.stats("azr", 0.5)[3].tokens == 900
    assert wider.stats("azr", 0.5)[4].n == 0 and wider.n_runs("azr", 0.5) == 2
    narrower = CostPolicy.from_dict(wider.to_dict()).with_levels((3,))
    assert narrower.levels == (3,) and narrower.n_runs("azr", 0.5) == 1
    assert pol.stats("azr", 0.5)[2].n == 1                       # the original is untouched
