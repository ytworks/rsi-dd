"""ARC-AGI-2 loader, grid parsing and the two-attempt exact-match rule."""
import json

import pytest

from rsi.eval.benchmarks import arc_agi2

# A synthetic task in the ARC file format: the output mirrors the input left-right.
TASK = {
    "train": [
        {"input": [[1, 0, 0], [0, 2, 0]], "output": [[0, 0, 1], [0, 2, 0]]},
        {"input": [[3, 3, 0], [0, 0, 4]], "output": [[0, 3, 3], [4, 0, 0]]},
    ],
    "test": [
        {"input": [[5, 0, 0], [0, 0, 6], [7, 0, 0]], "output": [[0, 0, 5], [6, 0, 0], [0, 0, 7]]},
        {"input": [[8, 9]], "output": [[9, 8]]},
    ],
}
ANSWER = "[[0, 0, 5], [6, 0, 0], [0, 0, 7]]"


@pytest.fixture
def items(tmp_path):
    d = tmp_path / "arc_agi_2" / "evaluation"
    d.mkdir(parents=True)
    (d / "0a1b2c3d.json").write_text(json.dumps(TASK))
    (d / "ffffffff.json").write_text(json.dumps({"train": TASK["train"], "test": TASK["test"][1:]}))
    return arc_agi2.load(tmp_path)


def test_load(items):
    assert [it.item_id for it in items] == ["arc_agi_2/0a1b2c3d/0", "arc_agi_2/0a1b2c3d/1", "arc_agi_2/ffffffff/0"]
    assert [it.cluster for it in items] == ["0a1b2c3d", "0a1b2c3d", "ffffffff"]
    assert items[0].half == items[1].half  # test inputs of one task are never split
    assert all(it.n_attempts == 2 and it.benchmark == "arc_agi_2" for it in items)
    assert items[0].payload == TASK["test"][0]["output"]
    p = items[0].prompt
    assert "[[5, 0, 0],\n [0, 0, 6],\n [7, 0, 0]]" in p and "--Example 1--" in p
    assert "[0, 0, 5]" not in p and "[6, 0, 0]" not in p  # the expected output is not in the prompt
    assert items[0].meta == {"task": "0a1b2c3d", "test_index": 0, "n_test": 2, "n_train": 2}


def test_malformed_grid_is_rejected(tmp_path):
    d = tmp_path / "arc_agi_2" / "evaluation"
    d.mkdir(parents=True)
    bad = {"train": [{"input": [[1, 2], [3]], "output": [[1]]}], "test": [{"input": [[1]], "output": [[1]]}]}
    (d / "bad.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="malformed"):
        arc_agi2.load(tmp_path)


@pytest.mark.parametrize(
    "text,grid",
    [
        (ANSWER, [[0, 0, 5], [6, 0, 0], [0, 0, 7]]),
        ("The rule is a mirror.\n```json\n[[0, 0, 5],\n [6, 0, 0],\n [0, 0, 7]]\n```", [[0, 0, 5], [6, 0, 0], [0, 0, 7]]),
        ("Input was [[5,0,0],[0,0,6],[7,0,0]] so the output is [[0,0,5],[6,0,0],[0,0,7]].",
         [[0, 0, 5], [6, 0, 0], [0, 0, 7]]),  # the last grid wins
        ("Answer:\n0 0 5\n6 0 0\n0 0 7", [[0, 0, 5], [6, 0, 0], [0, 0, 7]]),
        ("Answer:\n```\n005\n600\n007\n```", [[0, 0, 5], [6, 0, 0], [0, 0, 7]]),
        ("[[9, 8]]", [[9, 8]]),
        ("[[1, 2], [3]]", [[1, 2], [3]]),  # ragged grids parse; they just never match
        ("I do not know.", None),
        ("[1, 2, 3]", None),
        ("", None),
    ],
)
def test_parse_grid(text, grid):
    assert arc_agi2.parse_grid(text) == grid


def test_exact_match_and_format_violation(items):
    assert arc_agi2.score(items[0], ANSWER).correct
    sc = arc_agi2.score(items[0], "[[0, 0, 5], [6, 0, 0], [0, 0, 0]]")  # one wrong cell
    assert not sc.correct and not sc.format_violation and sc.flags == ()
    sc = arc_agi2.score(items[0], "no grid here")
    assert not sc.correct and sc.format_violation and sc.flags == ("no_grid",)


@pytest.mark.parametrize(
    "text",
    [
        "[[0, 0, 5], [6, 0, 0]]",  # a row is missing
        "[[0, 0, 5, 0], [6, 0, 0, 0], [0, 0, 7, 0]]",  # a column too many
        "[[0, 0, 5], [6, 0], [0, 0, 7]]",  # ragged
        "[[0, 0, 5], [6, 0, 0], [0, 0, 7], []]",
        "[[0, 0, 5, 6, 0, 0, 0, 0, 7]]",  # right cells, wrong shape
    ],
)
def test_wrong_shape_is_wrong_not_an_error(items, text):
    sc = arc_agi2.score(items[0], text)
    assert not sc.correct and not sc.format_violation
    assert sc.flags == ("wrong_shape",) and sc.detail["wrong_shape"] == 1


def test_two_attempts(items):
    wrong = "[[0, 0, 0], [0, 0, 0], [0, 0, 0]]"
    sc = arc_agi2.score(items[0], [wrong, ANSWER])
    assert sc.correct and sc.detail["solved_by_attempt"] == 2 and sc.detail["attempts"] == 2
    assert arc_agi2.score(items[0], [ANSWER, wrong]).detail["solved_by_attempt"] == 1
    assert not arc_agi2.score(items[0], [wrong, wrong]).correct
    assert not arc_agi2.score(items[0], [wrong, "garbage", ANSWER]).correct  # a third attempt does not count
    sc = arc_agi2.score(items[0], ["garbage", ANSWER])
    assert sc.correct and not sc.format_violation and sc.detail["parsed"] == 1
    assert arc_agi2.score(items[0], ["garbage", "more garbage"]).format_violation


def test_official_score(items):
    ids = [it.item_id for it in items]
    assert arc_agi2.official_score({ids[0]: True, ids[1]: True, ids[2]: True}, items) == 1.0
    assert arc_agi2.official_score({ids[0]: True, ids[1]: False, ids[2]: False}, items) == pytest.approx(0.25)
    assert arc_agi2.official_score({ids[2]: True}, items) == pytest.approx(0.5)  # missing verdicts are unsolved
    with pytest.raises(ValueError):
        arc_agi2.official_score({}, [])
