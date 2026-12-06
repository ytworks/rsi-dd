import math
import random
from collections import Counter

import pytest

from rsi.eval import holdout_gen as g


def test_inventory():
    assert len(g.TEMPLATES) >= 25
    assert {"number_theory", "combinatorics", "big_arithmetic", "sequences", "algo_trace"} <= set(g.DOMAINS)
    per_domain = Counter(t.domain for t in g.TEMPLATES.values())
    assert min(per_domain.values()) >= 3
    reserved = [t for t in g.TEMPLATES.values() if t.family in g.RESERVED_FAMILIES]
    assert reserved and {t.family for t in reserved} == set(g.RESERVED_FAMILIES)
    # every domain still has unreserved templates, so diag covers all domains
    assert {t.domain for t in g.TEMPLATES.values() if t.family not in g.RESERVED_FAMILIES} == set(g.DOMAINS)


def test_deterministic_and_seed_dependent():
    a = g.generate("diag", 7, 6)
    b = g.generate("diag", 7, 6)
    assert [t.digest() for t in a] == [t.digest() for t in b]
    c = g.generate("diag", 8, 6)
    assert {t.prompt for t in a} != {t.prompt for t in c}
    assert len({t.task_id for t in a}) == len(a) == len({t.prompt for t in a})


def test_task_shape():
    tasks = g.generate("gate", 0, 6)
    assert len(tasks) == 6 * len(g.TEMPLATES)
    for t in tasks:
        spec = t.verifier_spec
        assert set(spec) == {"type", "answer", "template", "difficulty"}
        assert spec["type"] == "exact" and isinstance(spec["answer"], int) and not isinstance(spec["answer"], bool)
        assert spec["template"] == t.kind and g.TEMPLATES[t.kind].domain == t.domain
        assert t.prompt.endswith(g.TAIL)
    for tpl in g.TEMPLATES:
        levels = Counter(t.verifier_spec["difficulty"] for t in tasks if t.kind == tpl)
        assert levels == {0: 2, 1: 2, 2: 2}


def test_splits_are_disjoint_in_content():
    seen: dict[str, str] = {}
    for split in g.SPLITS:
        for seed in (0, 1):
            for t in g.generate(split, seed, 6):
                assert g.split_of(t.prompt) == split
                assert seen.setdefault(t.prompt, split) == split
                assert t.task_id.startswith(split + "-")
    assert set(seen.values()) == set(g.SPLITS)


def test_reserved_families_only_in_gate_and_sealed():
    for split in ("diag", "meta_dev", "dev"):
        fams = {g.TEMPLATES[t.kind].family for t in g.generate(split, 3, 3)}
        assert fams and not fams & g.RESERVED_FAMILIES
    for split in ("gate", "sealed"):
        fams = {g.TEMPLATES[t.kind].family for t in g.generate(split, 3, 3)}
        assert g.RESERVED_FAMILIES <= fams


def test_reserved_set_is_configurable_and_domains_filter():
    tasks = g.generate("diag", 0, 3, ["sequences"], reserved=frozenset({"linear_recurrence"}))
    assert {t.domain for t in tasks} == {"sequences"}
    kinds = {t.kind for t in tasks}
    assert "sq.josephus" in kinds and "sq.linear_recurrence2_mod" not in kinds
    with pytest.raises(ValueError):
        g.generate("train", 0, 1)
    with pytest.raises(ValueError):
        g.generate("diag", 0, 1, ["nope"])


def test_answers_agree_with_independent_method():
    checked = Counter()
    for tpl in g.TEMPLATES.values():
        if tpl.check is None:
            continue
        rng = random.Random(g.derive_seed("selfcheck", tpl.id))
        for i in range(9):
            params, _ = g.instantiate(tpl, rng, i % 3)
            second = tpl.check(params)
            if second is not None:
                assert tpl.answer(params) == second, (tpl.id, params)
                checked[tpl.id] += 1
    assert len(checked) >= 30
    assert all(n >= 3 for n in checked.values())


def test_trace_templates_show_the_function_that_is_run():
    tpl = g.TEMPLATES["tr.stack_merge"]
    params, prompt = g.instantiate(tpl, random.Random(0), 1)
    assert "def f(xs):" in prompt and "_tr_stack" not in prompt
    # the displayed source really computes the stored answer
    src = prompt.split("```python\n")[1].split("```")[0]
    ns: dict = {}
    exec(src, ns)  # test-only: the generator itself never execs text
    assert ns["f"](*params["args"]) == tpl.answer(params)


def test_naive_definitions_on_a_few_templates():
    rng = random.Random(5)
    p, _ = g.instantiate(g.TEMPLATES["nt.totient_sum"], rng, 0)
    naive = sum(sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1) for n in range(p["lo"], p["hi"] + 1))
    assert g.TEMPLATES["nt.totient_sum"].answer(p) == naive
    p = {"q": 2, "L": 10, "w": "aba"}
    naive = sum(1 for x in range(2**10) if "aba" not in format(x, "010b").replace("0", "a").replace("1", "b"))
    assert g.TEMPLATES["cb.avoid_word"].answer(p) == naive
    p = {"n": 41, "k": 3}
    assert g.TEMPLATES["sq.josephus"].answer(p) == 31
    p = {"m": 7, "n": 9, "blocked": []}
    assert g.TEMPLATES["cb.blocked_lattice_paths"].answer(p) == math.comb(16, 7)
