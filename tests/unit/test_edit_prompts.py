"""Prompt construction and the defensive program parser (pure Python)."""
import pytest

from rsi.edit import api, prompts
from rsi.edit.api import Caps, ModuleInfo
from rsi.edit.prompts import HistoryEntry, PromptContext, build_prompt, extract_program

MODULES = [
    ModuleInfo("layers.0.self_attn.q_proj.linear", 0, 3072, 2304, 81.5, 1, True,
               {"in": {"contrast_rel": 0.0123, "cos": 0.99, "norm_correct": 1.0, "norm_incorrect": 1.1},
                "out": {"contrast_rel": 0.0456, "cos": 0.98, "norm_correct": 2.0, "norm_incorrect": 2.1}}),
    ModuleInfo("layers.6.self_attn.o_proj.gate_proj", 1, 64, 3072, 7.25, 3, False, None),
]
REVIEW = {"n": 10, "n_correct": 6, "n_incorrect": 4, "accuracy": 0.6,
          "by_domain": {"number_theory": {"n": 10, "accuracy": 0.6}}, "by_difficulty": {"0": {"n": 10, "accuracy": 0.6}},
          "incorrect_breakdown": {"truncated": 3, "failed": 0, "wrong_answer": 1},
          "mean_out_tokens": {"correct": 4000, "incorrect": 8000},
          "examples": [{"domain": "number_theory", "difficulty": 0, "problem": "What is 2+2?", "your_answer": "5",
                        "expected": "4", "outcome": "wrong"}]}


def ctx(**kw):
    return PromptContext(caps=Caps(), modules=MODULES, review=REVIEW, **kw)


# --- API text ------------------------------------------------------------------

def test_api_reference_is_generated_from_the_sandbox_module():
    ref = api.api_reference()
    names = api.api_function_names()
    assert set(names) == {"modules", "info", "caps", "review", "weight", "acts", "contrast", "add_update",
                          "add_rank1", "clear", "pending"}
    for name in names:
        assert f"E.{name}(" in ref
    assert "_finish" not in ref and "_updates" not in ref  # private helpers are not advertised
    assert "W' = W + B @ A" in ref


def test_sandbox_sources_are_self_contained():
    # the sandbox has no `rsi` package: the files copied into it must not import it
    for src in (api.sandbox_api_source(), api.harness_source()):
        assert "import rsi" not in src and "from rsi" not in src
        compile(src, "<sandbox>", "exec")


# --- prompt --------------------------------------------------------------------

def test_prompt_shows_api_caps_modules_review_and_limits():
    p = build_prompt(ctx(k_candidates=8, cpu_s=123, wall_s=456.0, memory_mb=789))
    assert api.api_reference() in p
    assert "rank(B @ A) <= 64" in p and "<= 0.1 * ||W||_F" in p
    assert "truncated to the rank limit" in p  # project mode is explained
    assert "layers.0.self_attn.q_proj.linear | 3072 x 2304 | 81.5 | 1 | 0.0123 | 0.0456" in p
    assert "layers.6.self_attn.o_proj.gate_proj | 64 x 3072 | 7.25 | 3 | n/a | n/a | no activations recorded" in p
    assert "correct: 6, incorrect: 4 (accuracy 0.6)" in p
    assert "3 cut off at the output limit" in p and "number_theory: 0.6 (n=10)" in p
    assert "What is 2+2?" in p and "expected answer '4'" in p
    assert "123 s of CPU time" in p and "456 s of wall-clock" in p and "789 MB" in p
    assert "8 candidate programs" in p and "strictly higher" in p
    assert "None yet: this is the first generation." in p
    assert p.rstrip().endswith("Do not put anything after the block.")


def test_prompt_states_reject_mode_and_missing_torch():
    p = build_prompt(PromptContext(caps=Caps(max_rank=8, max_rel_fro=0.02, on_violation="reject"), modules=MODULES,
                                   review=REVIEW, torch_available=False))
    assert "rank(B @ A) <= 8" in p and "<= 0.02 * ||W||_F" in p
    assert "is discarded without being graded" in p and "truncated to the rank limit" not in p
    assert "numpy available" in p and "torch (CPU only)" not in p


def test_history_lists_accepted_first_then_recent_with_scores_and_failures():
    hist = [
        HistoryEntry(0, 0, "graded", accepted=False, delta=-0.01, acc_candidate=0.70, acc_parent=0.71, program="print('a0')\n"),
        HistoryEntry(0, 1, "graded", accepted=True, delta=0.02, acc_candidate=0.73, acc_parent=0.71, program="print('ACC')\n",
                     stdout_tail="registered 3 modules"),
        HistoryEntry(1, 0, "program_error", program="1/0\n", stderr_tail="ZeroDivisionError: division by zero"),
        HistoryEntry(1, 1, "invalid_edit", reason="norm_cap: m: 0.5 > 0.1", program="print('big')\n"),
        HistoryEntry(1, 2, "graded", delta=0.0, acc_candidate=0.73, acc_parent=0.73, program="print('tie')\n",
                     reason="the caps were applied to 2 module(s)"),
        HistoryEntry(1, 3, "no_program", reason="the code block is not closed (the output was cut off)"),
    ]
    assert [(h.gen, h.index) for h in prompts.order_history(hist)] == [(0, 1), (1, 2), (1, 0), (1, 1), (1, 3), (0, 0)]
    p = build_prompt(ctx(history=hist))
    acc = p.index("Generation 0, candidate 1: ACCEPTED and merged, delta +0.0200 (edited 0.7300 vs current 0.7100)")
    tie = p.index("Generation 1, candidate 2: rejected, delta +0.0000 (edited 0.7300 vs current 0.7300); "
                  "the caps were applied to 2 module(s)")
    err = p.index("Generation 1, candidate 0: not graded: program_error")
    assert acc < tie < err
    assert "print('ACC')" in p and "registered 3 modules" in p
    assert "ZeroDivisionError: division by zero" in p
    assert "not graded: invalid_edit (norm_cap: m: 0.5 > 0.1)" in p
    assert "not graded: no_program (the code block is not closed" in p and "(no program)" in p


def test_history_is_budgeted():
    hist = [HistoryEntry(g, i, "graded", delta=-0.001 * i, program=f"# program {g}-{i}\n" + "x = 1\n" * 500)
            for g in range(4) for i in range(8)]
    p = build_prompt(ctx(history=hist, max_history_programs=3, max_history_lines=5, max_program_chars=200))
    assert p.count("```python\n# program") == 3  # only three earlier programs are shown with code
    assert "more characters not shown" in p
    assert p.count("- generation ") == 5 and "(and 24 more)" in p
    assert len(p) < 30_000


# --- parsing -------------------------------------------------------------------

GOOD = "import edit_api as E\nE.add_rank1('m', [1.0], [1.0])\n"


def test_extracts_the_fenced_program():
    r = extract_program(f"Here is my edit.\n\n```python\n{GOOD}```\nThat should help.")
    assert r.ok and r.program == GOOD and r.n_blocks == 1


@pytest.mark.parametrize("fence", ["```py", "```", "~~~python", "````python", "   ```python", "```Python"])
def test_fence_variants(fence):
    close = "~~~" if "~" in fence else "`" * fence.count("`")
    r = extract_program(f"text\n{fence}\n{GOOD}{close}\n")
    assert r.ok and r.program == GOOD


def test_crlf_and_missing_final_newline():
    r = extract_program("```python\r\nimport edit_api as E\r\nE.add_update('m', [[1]], [[1]])\r\n```")
    assert r.ok and "\r" not in r.program and r.program.endswith(")\n")


def test_last_block_that_uses_the_api_wins():
    text = ("First a sketch:\n```python\nimport edit_api as E\nE.add_rank1('a', [1], [1])\n```\n"
            "Final version:\n```python\nimport edit_api as E\nE.add_rank1('b', [1], [1])\n```\n"
            "Run it like this:\n```bash\npython program.py\n```\n"
            "and check with\n```python\nprint('done')\n```\n")
    r = extract_program(text)
    assert r.ok and "'b'" in r.program and "done" not in r.program and r.n_blocks == 4


def test_block_without_api_call_is_still_a_program():
    # it will run and be recorded as a no-op; refusing it here would hide what the model wrote
    r = extract_program("```python\nprint('hello')\n```")
    assert r.ok and r.program == "print('hello')\n"


def test_invalid_python_blocks_are_skipped_or_reported():
    r = extract_program(f"```python\nthis is not python\n```\n```python\n{GOOD}```")
    assert r.ok and r.program == GOOD
    r = extract_program("```python\ndef f(:\n    pass\n```")
    assert not r.ok and "SyntaxError" in r.error and r.n_blocks == 1


def test_non_python_blocks_are_not_programs():
    r = extract_program("```json\n{\"a\": 1}\n```")
    assert not r.ok and "no python code block" in r.error


def test_unfenced_reply_needs_api_calls():
    assert extract_program(GOOD).ok
    r = extract_program("I think we should edit layer 3.")
    assert not r.ok and "no fenced code block" in r.error
    r = extract_program("print('hello')")
    assert not r.ok


def test_truncated_reply_is_rejected_even_if_the_prefix_parses():
    r = extract_program(f"Sure.\n```python\n{GOOD}E.add_rank1('m', [2.0], ")
    assert not r.ok and "cut off" in r.error
    r = extract_program(f"```python\n{GOOD}")  # valid Python so far, but the fence never closes
    assert not r.ok and "cut off" in r.error


def test_closed_block_survives_a_later_unterminated_one():
    r = extract_program(f"```python\n{GOOD}```\nAnd also:\n```python\nx = (1,")
    assert r.ok and r.program == GOOD


@pytest.mark.parametrize("bad", [None, 3, b"```python\nprint(1)\n```", ["x"], "", "   \n\t "])
def test_non_text_and_empty_outputs(bad):
    r = extract_program(bad)
    assert not r.ok and r.error


def test_hostile_text_does_not_break_the_parser():
    assert not extract_program("```python\nx = 1\x00\n```").ok
    r = extract_program("```python\n" + "x = 1\n" * 20_000 + "```")
    assert not r.ok and "larger than" in r.error
    deep = "```python\nx = " + "(" * 5000 + "1" + ")" * 5000 + "\n```"
    r = extract_program(deep)  # the parser's recursion limit must surface as a rejection, not a crash
    assert not r.ok
    r = extract_program("```python\nimport edit_api as E\nE.add_rank1('\ud800', [1], [1])\n```")
    assert not r.ok  # lone surrogate: cannot be written to a file, cannot be a program
    # a program is never executed by the parser
    r = extract_program("```python\nimport os\nos.system('touch /tmp/pwned-by-parser')\n```")
    assert r.ok
    import os
    assert not os.path.exists("/tmp/pwned-by-parser")
