"""Gate/sealed split, stable sampling and the registry of the public benchmarks."""
import hashlib
from collections import Counter

import pytest

from rsi.eval.benchmarks import BENCHMARKS, SMALL_STRATUM
from rsi.eval.benchmarks.base import HALVES, SPLIT_SALT, BenchItem, bench_root, half_of, select_half, stable_sample


def item(bench: str, cluster: str, suffix: str = "") -> BenchItem:
    return BenchItem(item_id=f"{bench}/{cluster}{suffix}", benchmark=bench, cluster=cluster, prompt="p",
                     source_text="s", payload={"answer": 42})


def test_half_is_a_pure_function_of_benchmark_and_cluster():
    assert half_of("aime_2024", "2024-I-7") == half_of("aime_2024", "2024-I-7")
    digest = hashlib.sha256(f"{SPLIT_SALT}:aime_2024:2024-I-7".encode()).digest()
    assert half_of("aime_2024", "2024-I-7") == HALVES[digest[0] & 1]
    # The salt is part of the definition of the sealed half: changing it would leak sealed items into the gate.
    assert SPLIT_SALT == "rsi-public-split-v1"
    assert {half_of("b", str(i)) for i in range(50)} == set(HALVES)
    # the same cluster name in another benchmark is split independently
    assert any(half_of("a", str(i)) != half_of("b", str(i)) for i in range(50))


def test_split_is_close_to_even_and_a_partition():
    items = [item("livecodebench", f"contest{i}") for i in range(2000)]
    counts = Counter(it.half for it in items)
    assert 900 < counts["gate"] < 1100 and counts["gate"] + counts["sealed"] == 2000
    gate, sealed = select_half(items, "gate"), select_half(items, "sealed")
    assert {it.item_id for it in gate}.isdisjoint(it.item_id for it in sealed)
    assert len(gate) + len(sealed) == len(select_half(items, "all")) == len(select_half(items, None)) == 2000
    with pytest.raises(ValueError):
        select_half(items, "train")


def test_membership_does_not_depend_on_the_other_items():
    items = [item("mbpp_plus", f"Mbpp/{i}") for i in range(300)]
    full = {it.item_id for it in select_half(items, "sealed")}
    subset = {it.item_id for it in select_half(items[100:200], "sealed")}
    assert subset == full & {it.item_id for it in items[100:200]}


def test_items_of_one_cluster_share_a_half():
    items = [item("arc_agi_2", f"task{t}", f"/{k}") for t in range(100) for k in range(3)]
    for t in range(100):
        assert len({it.half for it in items if it.cluster == f"task{t}"}) == 1


def test_stable_sample_is_deterministic_and_order_preserving():
    items = [item("humaneval_plus", f"HumanEval/{i}") for i in range(100)]
    a, b = stable_sample(items, 20), stable_sample(list(reversed(items)), 20)
    assert len(a) == 20 and {it.item_id for it in a} == {it.item_id for it in b}
    assert [it.item_id for it in a] == [it.item_id for it in items if it in a]  # input order kept
    assert stable_sample(items, None) == items and stable_sample(items, 500) == items
    assert {it.item_id for it in stable_sample(items, 20, salt="x")} != {it.item_id for it in a}
    assert stable_sample(items, 0) == []


def test_to_task_carries_no_answer():
    task = item("aime_2024", "2024-I-7").to_task()
    assert task.domain == "aime_2024" and task.verifier_spec["template"] == "2024-I-7"
    assert "42" not in task.model_dump_json() and "answer" not in task.model_dump_json()
    assert "payload" not in repr(item("aime_2024", "2024-I-7"))


def test_registry():
    assert set(BENCHMARKS) == {"humaneval_plus", "mbpp_plus", "livecodebench", "aime_2024", "aime_2025",
                               "gpqa_diamond", "arc_agi_2"}
    assert {n for n, b in BENCHMARKS.items() if b.uses_sandbox} == {"humaneval_plus", "mbpp_plus", "livecodebench"}
    assert {n for n, b in BENCHMARKS.items() if b.stratum == SMALL_STRATUM} == {
        "aime_2024", "aime_2025", "gpqa_diamond", "arc_agi_2"}
    assert all(b.name == n and b.dirname == n for n, b in BENCHMARKS.items())


def test_bench_root(monkeypatch):
    monkeypatch.delenv("RSI_BENCH_ROOT", raising=False)
    monkeypatch.setenv("RSI_DATA_ROOT", "/somewhere")
    assert bench_root() == "/somewhere/bench" and bench_root("/x") == "/x"
    monkeypatch.setenv("RSI_BENCH_ROOT", "/elsewhere")
    assert bench_root() == "/elsewhere"
