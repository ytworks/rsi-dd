"""The optional bandit behind the random-search baseline."""
import json
import random
from collections import Counter

import pytest

from rsi.meta.bandit import MAX_OBSERVATIONS, ChoiceBandit
from rsi.meta.strategy_schema import SPACE

ARMS = SPACE.discrete_fields()


def test_arms_are_the_fields_with_few_values():
    assert ARMS["train.loss"] == ("sft", "opsd", "sft_then_opsd", "srt", "grpo")
    assert ARMS["teacher.start_level"] == (1, 2, 3) and ARMS["teacher.max_level"] == (1, 2, 3, 4)
    assert ARMS["train.top_k"] == (64, 128, 256, 512) and len(ARMS["curriculum.mix_deduction"]) == 11
    assert ARMS["select.gradient_mode"][0] == "none" and "train.lora_rank" not in ARMS
    assert "train.learning_rate" not in ARMS and "curriculum.n_proposals" not in ARMS


def test_without_observations_the_draw_is_uniform():
    choose, rng = ChoiceBandit(ARMS).chooser(), random.Random(0)
    counts = Counter(choose("train.loss", ARMS["train.loss"], rng) for _ in range(5000))
    assert set(counts) == set(ARMS["train.loss"]) and all(abs(c - 1000) < 120 for c in counts.values())
    assert choose("not.an.arm", ("x", "y"), rng) in ("x", "y")


def test_observations_bias_the_draw_and_are_counted_once():
    b = ChoiceBandit(ARMS)
    for i in range(12):
        assert b.observe(f"win{i}", 3, {"train.loss": "opsd", "train.learning_rate": 3e-4}, True) is True
        b.observe(f"loss{i}", 3, {"train.loss": "sft_then_opsd", "nonsense.field": 1, "train.top_k": 99}, False)
    assert b.observe("win3", 3, {"train.loss": "opsd"}, True) is False  # a rerun of the same trial
    assert len(b) == 24
    assert b.counts("train.loss") == {"sft": (0, 0), "opsd": (12, 0), "sft_then_opsd": (0, 12), "srt": (0, 0),
                                      "grpo": (0, 0)}
    assert b.counts("train.top_k") == {k: (0, 0) for k in ARMS["train.top_k"]}
    rng = random.Random(1)
    choose = b.chooser()
    counts = Counter(choose("train.loss", ARMS["train.loss"], rng) for _ in range(2000))
    assert counts["opsd"] > counts["sft"] > counts["sft_then_opsd"] and counts["opsd"] > 1200
    assert counts["sft"] > 60  # still explores the untried value
    # as the sampling hook of the schema: valid strategies, and the bias shows
    drawn = Counter(SPACE.sample(rng, choose=choose)["train.loss"] for _ in range(300))
    assert drawn["opsd"] > 180


def test_a_generation_does_not_see_its_own_observations():
    b = ChoiceBandit(ARMS)
    for i in range(60):
        b.observe(f"g3-{i}", 3, {"train.loss": "opsd"}, True)
    assert b.counts("train.loss", before_gen=3)["opsd"] == (0, 0) and b.counts("train.loss", before_gen=4)["opsd"] == (60, 0)
    empty = ChoiceBandit(ARMS).chooser()
    r1, r2, r3 = random.Random(9), random.Random(9), random.Random(9)
    same = [b.chooser(before_gen=3)("train.loss", ARMS["train.loss"], r1) for _ in range(40)]
    assert same == [empty("train.loss", ARMS["train.loss"], r2) for _ in range(40)]
    later = [b.chooser(before_gen=4)("train.loss", ARMS["train.loss"], r3) for _ in range(40)]
    assert later != same and later.count("opsd") > 30


def test_round_trip_size_and_tolerance_to_a_changed_schema(tmp_path):
    b = ChoiceBandit(ARMS, prior=0.5)
    b.observe("t1", 1, {"train.loss": "opsd", "teacher.start_level": 1}, True)
    b.observe("t2", 2, {"train.top_k": 64}, False)
    path = tmp_path / "meta" / "bandit.json"
    b.save(path)
    assert len(path.read_bytes()) < 400 and not list(path.parent.glob("*.tmp"))
    c = ChoiceBandit.load(path, ARMS)
    assert c.to_dict() == b.to_dict() == json.loads(path.read_text()) and c.prior == 0.5
    assert c.observe("t1", 1, {"train.loss": "opsd"}, True) is False
    r1, r2 = random.Random(5), random.Random(5)
    assert [b.chooser()("train.loss", ARMS["train.loss"], r1) for _ in range(50)] == \
        [c.chooser()("train.loss", ARMS["train.loss"], r2) for _ in range(50)]

    # an arm that no longer exists is dropped, a new one starts empty
    fewer = {"train.loss": ("sft", "sft_then_opsd"), "train.new_choice": ("x", "y"), "train.top_k": (64, 128)}
    d = ChoiceBandit.load(path, fewer)
    assert d.counts("train.loss") == {"sft": (0, 0), "sft_then_opsd": (0, 0)}
    assert d.counts("train.new_choice")["x"] == (0, 0) and d.counts("train.top_k")[64] == (0, 1)
    assert len(ChoiceBandit.load(tmp_path / "missing.json", ARMS)) == 0
    # the state stays small: the oldest observations go first
    for i in range(MAX_OBSERVATIONS + 50):
        b.observe(f"n{i}", 5, {"train.loss": "sft"}, False)
    assert len(b) == MAX_OBSERVATIONS and b.counts("train.loss")["opsd"] == (0, 0)
    assert b.counts("train.loss")["sft"] == (0, MAX_OBSERVATIONS)

    with pytest.raises(ValueError):
        ChoiceBandit.from_dict({"v": 2}, ARMS)
    for bad_row in (["t", "1", True, {}], ["t", 1, 1, {}], ["t", 1, True, ["train.loss"]], [3, 1, True, {}]):
        with pytest.raises(ValueError, match="bad bandit observation"):
            ChoiceBandit.from_dict({"v": 1, "prior": 1.0, "observations": [bad_row]}, ARMS)
    with pytest.raises(ValueError):
        ChoiceBandit(ARMS, prior=0)
