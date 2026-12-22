"""Extraction of code and final answers from model output."""
import pytest

from rsi.eval.benchmarks.extract import code_blocks, defines, extract_code, extract_final_int


def test_code_blocks():
    text = "intro\n```python\na = 1\n```\nmiddle\n```\nplain\n```\n  ```Py3\nb = 2\n  ```\ntrailing"
    assert code_blocks(text) == [("python", "a = 1\n"), ("", "plain\n"), ("py3", "b = 2\n")]
    assert code_blocks("```python\nunclosed = True\n") == []


@pytest.mark.parametrize(
    "text,code",
    [
        ("```python\nprint(1)\n```", "print(1)\n"),
        ("```python\nfirst = 1\n```\nbetter:\n```python\nsecond = 2\n```", "second = 2\n"),  # the last block
        ("```python\nprint(1)\n```\nSample run:\n```\n1\n```", "print(1)\n"),  # tagged beats a later untagged block
        ("```\nprint(1)\n```", "print(1)\n"),
        ("```python\nprint(1)\n``` and that is it", "print(1)\n"),
        ("def f(x):\n    return x\n", "def f(x):\n    return x"),  # bare code
        ("I think the answer is to loop.", None),
        ("```python\nprint(1)", None),  # cut off before the closing fence
        ("```javascript\nconsole.log(1)\n```", None),
        ("", None),
    ],
)
def test_extract_code(text, code):
    assert extract_code(text) == code


def test_extract_code_prefers_the_block_that_defines_the_entry_point():
    text = "```python\ndef solve(x):\n    return x\n```\nusage:\n```python\nprint(solve(3))\n```"
    assert extract_code(text, must_define="solve") == "def solve(x):\n    return x\n"
    assert extract_code(text, must_define="other") == "print(solve(3))\n"
    assert defines("x = 1\nclass Solution:\n    pass\n", "Solution") and defines("f = lambda: 1", "f")
    assert not defines("def g():\n    def f():\n        pass\n", "f") and not defines("def broken(:", "broken")


@pytest.mark.parametrize(
    "text,value",
    [
        ("work\n\\boxed{204}", 204),
        ("so \\boxed{073}\nand some closing words", 73),
        ("\\boxed{12} then later \\boxed{1{,}234}", 1234),
        ("The answer is 55", 55),
        ("\\boxed{\\dfrac{1}{2}}", None),
        ("\\boxed{3.5}", None),
        ("\\boxed{x}", None),
        ("nothing numeric at the end", None),
    ],
)
def test_extract_final_int(text, value):
    assert extract_final_int(text) == value
