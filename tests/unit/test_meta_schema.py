"""The strategy whitelist: accept/reject matrix, canonical form, hashing, sampling."""
import random

import pytest

from rsi.curriculum.azr_tasks import KINDS
from rsi.meta.strategy_schema import SECTIONS, SPACE, TASK_KINDS, WHITELIST, SchemaError, Strategy
from rsi.pipeline import train as train_stage
from rsi.teacher.ladder import LadderPolicy

DEFAULT = SPACE.default()


def test_whitelist_covers_the_five_sections_and_nothing_else():
    assert {name.split(".")[0] for name in WHITELIST} == set(SECTIONS) == {"curriculum", "teacher", "select",
                                                                           "train", "stop"}
    assert TASK_KINDS == KINDS
    assert DEFAULT["train.loss"] == "sft" and SPACE.fields["train.loss"].choices == train_stage.LOSSES
    # what TRAIN does when the strategy says nothing is the whitelist default: "none" can be named and switched
    assert DEFAULT["select.gradient_mode"] == "none"
    assert SPACE.fields["select.gradient_mode"].choices == tuple(train_stage.GRADIENT_MODES)
    # the ladder has four levels on this track (rsi.teacher.ladder); the last one is opt-in
    assert (SPACE.fields["teacher.max_level"].hi, DEFAULT["teacher.max_level"]) == (4, 3)
    LadderPolicy(start_level=DEFAULT["teacher.start_level"], max_level=4)
    # the LoRA rank belongs to the lineage (TRAIN cannot change the rank of a continued adapter): not searchable
    assert not any("rank" in name for name in WHITELIST)
    assert DEFAULT["train.learning_rate"] == 1e-4 and DEFAULT["curriculum.n_proposals"] == 4000
    assert (DEFAULT["curriculum.pass_rate_low"], DEFAULT["curriculum.pass_rate_high"]) == (0.2, 0.6)
    rows = SPACE.table(DEFAULT)
    assert [r["field"] for r in rows] == list(WHITELIST) and all(r["current"] == r["default"] for r in rows)
    # every field is a bounded number or a closed choice: no field can hold free text or a nested value
    for f in WHITELIST.values():
        assert f.kind in ("int", "float", "choice")
        assert (f.choices and all(type(c) in (int, str) for c in f.choices)) or (f.lo is not None and f.hi is not None)


@pytest.mark.parametrize("name", [
    "promotion.main_margin", "promotion.config", "promotion.alpha_family", "gate.items_per_domain", "gate.seed",
    "gate.seeds_per_item", "eval.seed", "eval.inference_seeds", "meta_dev.seed", "meta_dev.max_queries",
    "verifier.timeout", "verify.hidden_tests", "verifier_spec", "budgets.generation.gpu_s", "budgets.stages.META",
    "budget.gpu_s", "train.est_gpu_s", "train.base", "train.seed", "teacher.reasoning_effort", "teacher.max_parallel",
    "inference.standard.max_tokens", "replicas.urls", "data_root", "strategy", "parent_id", "student.n_attempts",
    "select.min_experiences", "curriculum.difficulty", "train.params", "train", "", "train.", ".learning_rate",
    "train.learning_rate ", "Train.Learning_Rate", "train.learning_rate\n", "train.learning_rate.value",
    "__class__", "__proto__", 0, None, ("train", "loss"),
    "train.lora_rank", "train.rank",  # the rank belongs to the lineage, not to a strategy
])
def test_everything_outside_the_whitelist_is_unknown(name):
    with pytest.raises(SchemaError, match="unknown field"):
        SPACE.check_value(name, 1)
    if isinstance(name, str):
        with pytest.raises(SchemaError, match="unknown field"):
            SPACE.apply(DEFAULT, {name: 1})
        with pytest.raises(SchemaError, match="unknown field"):
            SPACE.validate({**DEFAULT.values, name: 1})


ACCEPT = [
    ({"train.learning_rate": 1e-6}, None), ({"train.learning_rate": 1e-3}, None),
    ({"train.learning_rate": 2e-4}, None), ({"train.loss": "opsd"}, None), ({"train.loss": "sft_then_opsd"}, None),
    ({"train.loss": "srt"}, None), ({"train.loss": "grpo"}, None), ({"train.top_k": 512}, None),
    ({"train.steps_per_round": 50}, None), ({"train.steps_per_round": 1000}, None), ({"train.rounds": 16}, None),
    ({"stop.patience": 1}, None), ({"stop.patience": 10}, None),
    ({"teacher.start_level": 1}, None), ({"teacher.start_level": 3}, None),
    ({"teacher.start_level": 1, "teacher.max_level": 1}, None), ({"teacher.l2_samples": 32}, None),
    ({"teacher.max_level": 4}, None), ({"teacher.start_level": 3, "teacher.max_level": 4}, None),
    ({"teacher.l3_revisions": 5}, None), ({"teacher.max_tokens_per_task": 20_000}, None),
    ({"teacher.max_tokens_per_task": 400_000}, None),
    ({"curriculum.n_proposals": 250}, None), ({"curriculum.n_proposals": 16000}, None),
    ({"curriculum.pass_rate_low": 0.05}, None), ({"curriculum.pass_rate_high": 0.95}, None),
    ({"curriculum.pass_rate_low": 0.5}, None),  # band [0.5, 0.6] is exactly the minimum width
    ({"curriculum.mix_deduction": 0}, None), ({"curriculum.mix_abduction": 10}, None),
    ({"select.w_align": 0}, {"select.w_align": 0.0}),  # an integer is a number: stored as float
    ({"select.w_novelty": 1}, {"select.w_novelty": 1.0}), ({"select.fraction": 0.05}, None),
    ({"select.gradient_mode": "random_projection"}, None), ({"select.gradient_mode": "lora"}, None),
    ({"select.w_align": 0.0, "select.w_novelty": 0.0}, None),  # brevity still positive
    ({"train.learning_rate": 0.00012345678}, {"train.learning_rate": 0.000123457}),  # 6 significant digits
]


@pytest.mark.parametrize("changes,expected", ACCEPT)
def test_accepts(changes, expected):
    s = SPACE.apply(DEFAULT, changes)
    assert s.diff_from(DEFAULT) == (expected or changes)
    assert SPACE.validate(s.values) == s and s.strategy_id != DEFAULT.strategy_id
    for name, value in s.items:  # canonical types
        f = WHITELIST[name]
        assert type(value) is (int if f.kind == "int" else float if f.kind == "float" else type(f.choices[0]))


REJECT = [
    # out of range
    ({"train.learning_rate": 0.0011}, "above the maximum"), ({"train.learning_rate": 9e-7}, "below the minimum"),
    ({"train.learning_rate": 0}, "below the minimum"), ({"train.learning_rate": -1e-4}, "below the minimum"),
    ({"train.learning_rate": 1e308}, "above the maximum"), ({"train.learning_rate": 10**400}, "above the maximum"),
    ({"train.learning_rate": float("inf")}, "not a finite"), ({"train.learning_rate": float("nan")}, "not a finite"),
    ({"train.learning_rate": float("-inf")}, "not a finite"),
    ({"train.steps_per_round": 49}, "below the minimum"), ({"train.steps_per_round": 1001}, "above the maximum"),
    ({"train.rounds": 0}, "below the minimum"), ({"train.rounds": 17}, "above the maximum"),
    ({"train.rounds": 10**30}, "above the maximum"), ({"train.rounds": -(10**30)}, "below the minimum"),
    ({"train.rounds": 10**5000}, "above the maximum"),
    ({"teacher.max_tokens_per_task": 400_001}, "above the maximum"),
    ({"teacher.max_tokens_per_task": 10**12}, "above the maximum"),
    ({"teacher.max_tokens_per_task": 19_999}, "below the minimum"),
    ({"teacher.max_level": 5}, "above the maximum"), ({"teacher.start_level": 0}, "below the minimum"),
    ({"teacher.start_level": 4, "teacher.max_level": 4}, "above the maximum"),
    ({"curriculum.n_proposals": 16001}, "above the maximum"), ({"curriculum.n_proposals": 0}, "below the minimum"),
    ({"curriculum.mix_induction": 11}, "above the maximum"), ({"curriculum.mix_induction": -1}, "below the minimum"),
    ({"curriculum.pass_rate_low": 0.0}, "below the minimum"), ({"curriculum.pass_rate_high": 1.0}, "above the maximum"),
    ({"select.fraction": 0.0}, "below the minimum"), ({"select.fraction": 1.01}, "above the maximum"),
    ({"select.w_harm": -0.1}, "below the minimum"), ({"select.w_harm": 1.5}, "above the maximum"),
    ({"stop.patience": 0}, "below the minimum"), ({"stop.patience": 11}, "above the maximum"),
    # wrong type: nothing is coerced
    ({"train.rounds": 3.0}, "expected an integer, got float"), ({"train.rounds": "3"}, "expected an integer, got str"),
    ({"train.rounds": True}, "expected an integer, got bool"), ({"train.rounds": None}, "expected an integer"),
    ({"train.rounds": [3]}, "expected an integer, got list"), ({"train.rounds": {"value": 3}}, "got dict"),
    ({"train.learning_rate": "1e-4"}, "expected a number, got str"),
    ({"train.learning_rate": True}, "expected a number, got bool"),
    ({"train.learning_rate": None}, "expected a number"), ({"train.learning_rate": [1e-4]}, "got list"),
    ({"train.learning_rate": {"value": 1e-4}}, "got dict"), ({"train.learning_rate": 1e-4 + 0j}, "got complex"),
    # choices: exact value and type
    ({"train.loss": "loop_sd"}, "is not one of"), ({"train.loss": "SFT"}, "is not one of"),
    ({"train.loss": "sft "}, "is not one of"), ({"train.loss": ""}, "is not one of"),
    ({"train.loss": 0}, "is not one of"), ({"train.loss": None}, "is not one of"),
    ({"train.loss": ["sft"]}, "is not one of"), ({"train.loss": "sft" * 100_000}, "is not one of"),
    ({"train.top_k": 12}, "is not one of"), ({"train.top_k": "256"}, "is not one of"),
    ({"train.top_k": 256.0}, "is not one of"), ({"train.top_k": True}, "is not one of"),
    ({"train.top_k": 1024}, "is not one of"), ({"teacher.l2_samples": 5}, "is not one of"),
    ({"select.gradient_mode": "full"}, "is not one of"), ({"select.gradient_mode": None}, "is not one of"),
    # rules across fields
    ({"teacher.start_level": 3, "teacher.max_level": 2}, "above teacher.max_level"),
    ({"teacher.max_level": 1}, "above teacher.max_level"),  # start_level stays 2
    ({"curriculum.pass_rate_low": 0.55}, "narrower than"),
    ({"curriculum.pass_rate_low": 0.6, "curriculum.pass_rate_high": 0.2}, "narrower than"),
    ({"curriculum.mix_deduction": 0, "curriculum.mix_abduction": 0, "curriculum.mix_induction": 0}, "at least one"),
    ({"select.w_align": 0.0, "select.w_novelty": 0.0, "select.w_brevity": 0.0}, "cannot all be 0"),
    # the change set itself
    ({}, "empty"), ([("train.rounds", 4)], "expected an object, got list"), ("train.rounds=4", "expected an object"),
    (None, "expected an object"), (4, "expected an object"),
    ({**{f"x{i}": 1 for i in range(30)}}, "entries, the schema has"),
]


@pytest.mark.parametrize("changes,why", REJECT)
def test_rejects_with_a_precise_error(changes, why):
    with pytest.raises(SchemaError, match=why) as e:
        SPACE.apply(DEFAULT, changes)
    assert len(str(e.value)) < 200  # the message never echoes a long untrusted value
    across_fields = why in ("above teacher.max_level", "narrower than", "at least one", "cannot all be 0")
    if isinstance(changes, dict) and len(changes) == 1 and not across_fields:
        (name,) = changes
        assert e.value.field == name and str(e.value).startswith(name + ": ")


def test_one_bad_field_rejects_the_whole_change():
    with pytest.raises(SchemaError, match="train.rounds"):
        SPACE.apply(DEFAULT, {"train.learning_rate": 2e-4, "train.rounds": 99})


def test_validate_needs_every_field_and_only_those():
    values = DEFAULT.values
    assert SPACE.validate(values) == DEFAULT
    values.pop("stop.patience")
    with pytest.raises(SchemaError, match="stop.patience: missing field"):
        SPACE.validate(values)
    with pytest.raises(SchemaError, match="expected an object"):
        SPACE.validate(list(DEFAULT.items))
    assert DEFAULT.values is not DEFAULT.values  # a copy: the strategy itself cannot be edited
    with pytest.raises(AttributeError):
        DEFAULT.items = ()


def test_strategy_id_is_stable_and_canonical():
    assert DEFAULT.strategy_id == SPACE.default().strategy_id == SPACE.validate(DEFAULT.values).strategy_id
    assert len(DEFAULT.strategy_id) == 16 and int(DEFAULT.strategy_id, 16) >= 0
    # key order does not matter
    shuffled = list(DEFAULT.values.items())
    random.Random(0).shuffle(shuffled)
    assert SPACE.validate(dict(shuffled)).strategy_id == DEFAULT.strategy_id
    # equal numbers written differently
    a = SPACE.apply(DEFAULT, {"train.learning_rate": 2e-4, "select.w_align": 1})
    b = SPACE.apply(DEFAULT, {"select.w_align": 1.0, "train.learning_rate": 0.0002})
    c = SPACE.apply(DEFAULT, {"train.learning_rate": 0.00020000000001})
    assert a == b == c and a.strategy_id == b.strategy_id == c.strategy_id and hash(a) == hash(b)
    # the mix is a ratio
    m1 = SPACE.apply(DEFAULT, {"curriculum.mix_deduction": 2})
    m2 = SPACE.apply(DEFAULT, {"curriculum.mix_deduction": 4, "curriculum.mix_abduction": 2,
                               "curriculum.mix_induction": 2})
    assert m1.strategy_id == m2.strategy_id and m2["curriculum.mix_deduction"] == 2
    assert SPACE.apply(DEFAULT, {m: 5 for m in DEFAULT.values if "mix_" in m}) == DEFAULT
    # different values, different ids
    ids = {SPACE.apply(DEFAULT, {"train.rounds": r}).strategy_id for r in range(1, 17)}
    assert len(ids) == 16 and DEFAULT.strategy_id in ids
    # a strategy built by hand has the id of its content, and validation is what makes it trustworthy
    forged = Strategy(tuple(sorted({**DEFAULT.values, "train.rounds": 10**6}.items())))
    assert forged.strategy_id != DEFAULT.strategy_id
    with pytest.raises(SchemaError):
        SPACE.validate(forged.values)


def test_default_strategy_id_is_pinned():
    """Changing the whitelist, a default or the canonical form changes every strategy id: do it on purpose."""
    assert DEFAULT.strategy_id == "cc8ed10ac3b89d17"


def test_sampling_is_seeded_valid_and_covers_the_space():
    a = [SPACE.sample(random.Random(7)) for _ in range(2)]
    assert a[0] == a[1] and SPACE.sample(random.Random(8)) != a[0]
    rng = random.Random(1)
    draws = [SPACE.sample(rng) for _ in range(400)]
    for s in draws:
        assert SPACE.validate(s.values) == s
    for name, f in WHITELIST.items():
        seen = {s[name] for s in draws}
        if f.kind == "choice":
            assert seen == set(f.choices)
        else:
            assert f.lo <= min(seen) and max(seen) <= f.hi and len(seen) > 2
    # uniform over a choice field
    many = [SPACE.sample(rng)["train.loss"] for _ in range(2000)]
    counts = {c: many.count(c) for c in SPACE.fields["train.loss"].choices}
    assert len(counts) == 5 and min(counts.values()) > 2000 / 5 * 0.85
    # log-uniform learning rate: about a third of the draws in each decade of [1e-6, 1e-3]
    low = sum(s["train.learning_rate"] < 1e-5 for s in draws)
    assert 400 / 3 * 0.7 < low < 400 / 3 * 1.3
    # the hook replaces the uniform draw for fields with few values, and only for those
    asked = []
    s = SPACE.sample(random.Random(3), choose=lambda name, values, r: asked.append(name) or values[-1])
    assert set(asked) == set(SPACE.discrete_fields()) and s["train.top_k"] == 512 and s["train.loss"] == "grpo"
    assert (s["teacher.max_level"], s["select.gradient_mode"]) == (4, "random_projection")
    assert "train.learning_rate" not in asked and "curriculum.n_proposals" not in asked
