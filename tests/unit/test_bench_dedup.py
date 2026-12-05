"""Near-duplicate detector for filtering self-generated training tasks against public benchmark prompts."""
import json

import pytest

from rsi.eval.benchmarks import dedup
from rsi.eval.benchmarks.dedup import PublicIndex, is_near_public, shingles, tokens

BOILER = "Write a python function to solve the task described below and return the result."
DOCS = [
    ("bench/a", BOILER + " Given a list of train departure times, compute how many platforms the station needs "
                "so that no train has to wait for another one to leave."),
    ("bench/b", BOILER + " Let $ABC$ be a triangle inscribed in circle $\\omega$ with tangents at $B$ and $C$ "
                "meeting at $D$; find $AP$ when $AB=5$, $BC=9$ and $AC=10$, as a reduced fraction."),
    ("bench/c", BOILER + " You are given a string consisting of lowercase letters; delete the minimum number of "
                "characters so that no two adjacent characters are equal and print the remaining length."),
    ("bench/d", BOILER + " Count the pairs of indices whose elements sum to a multiple of the given modulus."),
    ("bench/e", BOILER + " Rotate the matrix clockwise once and report the trace of the rotated matrix."),
    ("bench/grid", "0 0 3 3 0\n0 3 0 0 3\n3 3 3 0 0\n0 1 0 1 0\n4 4 0 4 4\n0 2 2 2 0\n5 0 5 0 5\n6 6 0 0 6"),
]


@pytest.fixture(scope="module")
def index():
    return PublicIndex.build(DOCS)


def test_tokens_normalise_case_punctuation_width_and_grid_rows():
    assert tokens("Hello,  WORLD!\nfoo_bar") == ["hello", "world", "foo", "bar"]
    assert tokens("ＡＢＣ １２") == ["abc", "12"]  # NFKC folds full-width forms
    assert tokens("[[0, 0, 3], [3, 0, 0]]") == ["003", "300"] == tokens("0 0 3\n3 0 0") == tokens("003|300")
    assert tokens("a 1 2 b") == ["a", "1", "2", "b"]  # short digit runs are left alone
    assert shingles("too short") == [] and len(shingles("one two three")) == 1
    assert len(shingles("a b c d e f g")) == 3


def test_copies_and_light_edits_are_near(index):
    text = DOCS[0][1]
    assert index.is_near(text)
    assert index.is_near(text.upper().replace(",", " ;").replace(" ", "  "))
    assert index.is_near(text[len(BOILER):])  # without the shared boilerplate
    assert index.is_near(DOCS[1][1].replace("as a reduced fraction", "as a fraction in lowest terms"))
    ov = index.overlap(text)
    assert ov.best_item == "bench/a" and ov.best_item_coverage == 1.0 and ov.containment > 0.6


def test_a_benchmark_problem_embedded_in_a_longer_task_is_near(index):
    wrapper = ("Here is a brand new exercise that I invented for practice today, with a long preamble about "
               "railway logistics, timetables, signalling and the history of the station building. ") * 4
    text = wrapper + DOCS[0][1][len(BOILER):] + " Also explain your reasoning in detail before answering."
    ov = index.overlap(text)
    assert ov.containment < 0.5 and ov.best_item == "bench/a" and ov.best_item_coverage >= 0.8
    assert index.is_near(text)


def test_unrelated_text_and_boilerplate_are_not_near(index):
    assert not index.is_near("Implement a queue with two stacks and analyse the amortised cost of each operation.")
    assert not index.is_near(BOILER)  # occurs in more than max_df items: carries no signal
    assert not index.is_near(BOILER + " Given two integers, return their greatest common divisor using recursion.")
    assert not index.is_near("") and not index.is_near("hi there")
    assert index.overlap("hi").n_shingles == 0


def test_grid_is_matched_in_any_rendering(index):
    rows = [[0, 0, 3, 3, 0], [0, 3, 0, 0, 3], [3, 3, 3, 0, 0], [0, 1, 0, 1, 0], [4, 4, 0, 4, 4], [0, 2, 2, 2, 0],
            [5, 0, 5, 0, 5], [6, 6, 0, 0, 6]]
    assert index.is_near("Solve this puzzle. Input grid:\n" + json.dumps(rows))
    assert index.is_near("\n".join("".join(map(str, r)) for r in rows))
    other = [[(c + 1) % 10 for c in r] for r in rows]
    assert not index.is_near(json.dumps(other))


def test_save_load_roundtrip_and_no_text_on_disk(index, tmp_path):
    path = tmp_path / "near.idx"
    index.save(path)
    blob = path.read_bytes()
    assert b"platforms" not in blob and b"triangle" not in blob and b"departure" not in blob
    assert b"bench/a" in blob  # item ids are stored, text is not
    loaded = PublicIndex.load(path)
    assert len(loaded) == len(index) == len(DOCS)
    for _, text in DOCS:
        assert loaded.overlap(text) == index.overlap(text)
    (tmp_path / "junk").write_bytes(b"not an index")
    with pytest.raises(ValueError):
        PublicIndex.load(tmp_path / "junk")


def test_threshold(index):
    half = " ".join(DOCS[2][1][len(BOILER):].split()[:14])
    ov = index.overlap(half)
    assert ov.containment == 1.0 and 0.2 < ov.best_item_coverage < 0.6
    assert index.is_near(half)  # everything it says is benchmark text
    padded = half + " " + " ".join(f"filler{i} word{i}" for i in range(40))
    assert not index.is_near(padded, threshold=0.9) or index.overlap(padded).best_item_coverage >= 0.9


def test_index_over_fetched_benchmarks(tmp_path, monkeypatch):
    # Two benchmarks on disk in their real formats; the others (not fetched) are skipped.
    (tmp_path / "aime_2025").mkdir()
    (tmp_path / "aime_2025" / "aime2025-I.jsonl").write_text(json.dumps({
        "question": "A toy sequence of positive integers satisfies a strange recurrence involving nine "
                    "consecutive terms; find the remainder when the hundredth term is divided by one thousand.",
        "answer": "123"}) + "\n")
    d = tmp_path / "arc_agi_2" / "evaluation"
    d.mkdir(parents=True)
    grid = [[1, 0, 0, 2, 0], [0, 3, 0, 0, 4], [5, 5, 0, 6, 6], [0, 7, 7, 7, 0], [8, 0, 9, 0, 8], [2, 2, 1, 1, 0]]
    task = {"train": [{"input": grid, "output": grid[::-1]}],
            "test": [{"input": grid[1:], "output": grid[:1]}, {"input": grid[2:], "output": grid[:2]}]}
    (d / "abcd1234.json").write_text(json.dumps(task))

    idx, counts = dedup.build_public_index(tmp_path)
    assert counts["aime_2025"] == 1 and counts["arc_agi_2"] == 2 and counts["gpqa_diamond"] == 0
    assert counts["livecodebench"] == 0 and counts["humaneval_plus"] == 0
    assert sorted(idx.item_ids) == ["aime_2025/I-1", "arc_agi_2/abcd1234"]  # one ARC document per task
    assert idx.is_near("find the remainder when the hundredth term is divided by one thousand, given that a toy "
                       "sequence of positive integers satisfies a strange recurrence involving nine consecutive terms")
    assert idx.is_near("My new puzzle:\n" + json.dumps(grid))
    assert not idx.is_near("Prove that the sum of two even integers is even.")

    monkeypatch.setattr(dedup, "_DEFAULT", {})
    assert is_near_public("puzzle " + json.dumps(grid), root=tmp_path)  # built in memory when no index file exists
    assert not is_near_public("Prove that the sum of two even integers is even.", root=tmp_path)
    idx.save(tmp_path / dedup.INDEX_FILE)
    monkeypatch.setattr(dedup, "_DEFAULT", {})
    assert is_near_public("puzzle " + json.dumps(grid), root=tmp_path)  # loaded from the file
    own = PublicIndex.build([("x/1", "Anything at all, really: it works here!")])
    assert is_near_public("anything at all really it works here", index=own)  # an explicit index wins
