"""AIME loader (both upstream file shapes) and integer exact-match scoring."""
import json

import pytest

from rsi.eval.benchmarks import aime

# Synthetic problems in the shape of simplescaling/aime24_figures (2024) and opencompass/AIME2025 (2025).
ROWS_2024 = [
    {"id": 60, "problem": "Find the number of toy widgets $n$ with $n + 1 = 74$.", "solution": "n = 73.",
     "answer": "073", "url": "https://artofproblemsolving.com/wiki/index.php/2024_AIME_I_Problems/Problem_2"},
    {"id": 61, "problem": "Compute the toy sum $100 + 4$. [asy] draw((0,0)--(1,1)); [/asy]", "solution": "104.",
     "answer": "104", "url": "https://artofproblemsolving.com/wiki/index.php/2024_AIME_II_Problems/Problem_15"},
    {"id": 62, "problem": "How many toy gears are there if there are $5^2$?", "solution": "25.",
     "answer": "025", "url": "https://artofproblemsolving.com/wiki/index.php/2024_AIME_I_Problems/Problem_10"},
]
ROWS_2025 = {
    "aime2025-I.jsonl": [{"question": "Toy problem one: what is $60+10$?", "answer": "70"},
                         {"question": "Toy problem two: what is $500+88$?", "answer": "588"}],
    "aime2025-II.jsonl": [{"question": "Toy angle: what is $300+36$ degrees?", "answer": "336^\\circ"}],
}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def root(tmp_path):
    write_jsonl(tmp_path / "aime_2024" / "aime24_figures.jsonl", ROWS_2024)
    for name, rows in ROWS_2025.items():
        write_jsonl(tmp_path / "aime_2025" / name, rows)
    return tmp_path


def test_load_2024(root):
    items = aime.load(root, 2024)
    assert [it.item_id for it in items] == ["aime_2024/I-2", "aime_2024/I-10", "aime_2024/II-15"]
    assert {it.benchmark for it in items} == {"aime_2024"}
    assert [it.cluster for it in items] == ["2024-I-2", "2024-I-10", "2024-II-15"]
    assert [it.payload for it in items] == [73, 25, 104]
    assert items[0].prompt.startswith("Find the number of toy widgets") and "\\boxed{N}" in items[0].prompt
    assert items[0].source_text == ROWS_2024[0]["problem"] and "[asy]" in items[2].prompt
    assert aime.load_2024(root) == items


def test_load_2025(root):
    items = aime.load_2025(root)
    assert [it.item_id for it in items] == ["aime_2025/I-1", "aime_2025/I-2", "aime_2025/II-1"]
    assert [it.payload for it in items] == [70, 588, 336]  # "336^\circ" is the integer 336
    assert items[2].meta == {"year": 2025, "paper": "II", "number": 1}


def test_wrong_year_and_bad_rows_are_rejected(tmp_path):
    write_jsonl(tmp_path / "aime_2025" / "x.jsonl", ROWS_2024[:1])
    with pytest.raises(ValueError, match="2024"):
        aime.load(tmp_path, 2025)
    write_jsonl(tmp_path / "aime_2023" / "x.jsonl", [{"question": "no way to tell the paper", "answer": "1"}])
    with pytest.raises(ValueError, match="paper"):
        aime.load(tmp_path, 2023)
    write_jsonl(tmp_path / "aime_2022" / "aime2022-I.jsonl", [{"question": "q", "answer": "3/4"}])
    with pytest.raises(ValueError, match="integer"):
        aime.load(tmp_path, 2022)


@pytest.mark.parametrize(
    "text,correct,violation",
    [
        ("Work...\n\\boxed{73}", True, False),
        ("Work...\n\\boxed{073}", True, False),
        ("so $n=\\boxed{73}$.\nHope that helps!", True, False),  # boxed answer need not be on the last line
        ("The answer is 73", True, False),
        ("**73**", True, False),
        ("\\boxed{74}", False, False),
        ("I first thought \\boxed{73} but it is \\boxed{12}", False, False),
        ("\\boxed{\\frac{73}{2}}", False, True),
        ("\\boxed{73.5}", False, True),
        ("I could not solve it.", False, True),
        ("", False, True),
    ],
)
def test_score(root, text, correct, violation):
    item = aime.load(root, 2024)[0]
    sc = aime.score(item, text)
    assert (sc.correct, sc.format_violation) == (correct, violation)
    assert bool(sc) is correct
    assert aime.score(item, [text]).correct is correct  # a list of attempts is accepted too
