import random

from rsi.curriculum import azr_tasks as az
from rsi.curriculum import proposer as pr
from rsi.serve.client import attempt_id_for
from rsi.store.schemas import Attempt, InferenceConfig, Role
from rsi.verify.sandbox import SandboxLimits

FAST = SandboxLimits(cpu_s=2, wall_s=6.0, memory_mb=256)
CFG = pr.ProposerConfig(inference=InferenceConfig(reasoning_effort=0.7, max_tokens=1000), limits=FAST)


class FakeClient:
    """Scripted stand-in for rsi.serve.client.Client: reply i is script[i] = text | (text, tokens) | Exception."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                       messages=None, tools=None):
        i = len(self.calls)
        self.calls.append(dict(task_id=task_id, prompt=prompt, config=config, seed=seed, role=role, level=level,
                               ckpt=ckpt, messages=messages))
        item = self.script[i]
        if isinstance(item, Exception):
            raise item
        text, tokens = item if isinstance(item, tuple) else (item, 50)
        return Attempt(
            attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
            out_tokens=min(tokens, config.max_tokens), wall_s=0.01, gpu_s=0.01, seed=seed,
        )


def proposal(program, calls, description="Does a thing."):
    return (f"### Program\n```python\n{program}```\n### Inputs\n" + "\n".join(calls)
            + f"\n### Description\n{description}\n")


RUNLEN = '''def f(s):
    out = []
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append((s[i], j - i))
        i = j
    return out
'''
RUNLEN_RENAMED = '''def f(text):
    """Run-length encode."""
    result = []   # collected runs
    pos = 0
    while pos < len(text):
        end = pos
        while end < len(text) and text[end] == text[pos]:
            end += 1
        result.append((text[pos], end - pos))
        pos = end
    return result
'''
# RUNLEN with one constant changed: not hash-equal, but almost all n-grams shared
RUNLEN_TWEAK = RUNLEN.replace("j - i))", "j - i + 1))")
DIGITS = '''def f(n, base):
    digits = []
    while n:
        n, r = divmod(n, base)
        digits.append(r)
    return digits[::-1] or [0]
'''
RUN_CALLS = ["f('aabccc')", "f('')", "f('zzzz')", "f('abab')", "f('xxy')", "f('q')"]
DIGIT_CALLS = ["f(10, 2)", "f(255, 16)", "f(0, 7)", "f(81, 3)", "f(12345, 10)"]


# --- normalisation -----------------------------------------------------------

def test_program_hash_ignores_names_comments_docstrings_annotations():
    assert pr.program_hash(RUNLEN) == pr.program_hash(RUNLEN_RENAMED)
    assert pr.program_hash("def f(x: int) -> int:\n    y: int = x\n    return y\n") == \
        pr.program_hash("def f(a):\n    b = a\n    return b\n")
    assert pr.program_hash(RUNLEN) != pr.program_hash(RUNLEN_TWEAK)
    assert pr.program_hash("def f(x):\n    return len(x)\n") != pr.program_hash("def f(x):\n    return sum(x)\n")
    assert pr.program_hash("def f(:") is None


def test_ngram_similarity():
    g = lambda code: pr.ngram_set(pr.normalized_source(code))
    assert pr.jaccard(g(RUNLEN), g(RUNLEN_RENAMED)) == 1.0
    assert pr.jaccard(g(RUNLEN), g(RUNLEN_TWEAK)) > 0.85
    assert pr.jaccard(g(RUNLEN), g(DIGITS)) < 0.5
    assert pr.jaccard(frozenset(), g(RUNLEN)) == 0.0


# --- buffer ------------------------------------------------------------------

def _ref(code, calls):
    chk = az.validate_program(code, [az.parse_call(c) for c in calls], limits=FAST)
    return pr.Reference.from_program(chk.program, 0.3)


def test_buffer_add_sample_json():
    buf = pr.TripleBuffer()
    ref = _ref(DIGITS, DIGIT_CALLS[:2])
    assert ref.examples == (("f(10, 2)", "[1, 0, 1, 0]"), ("f(255, 16)", "[15, 15]"))
    assert buf.add(ref) and not buf.add(ref) and len(buf) == 1 and ref.ref_id in buf
    assert buf.sample(3, random.Random(0)) == [ref]
    again = pr.TripleBuffer.from_json(buf.to_json())
    assert list(again) == [ref]
    assert again.similarity(pr.ngram_set(pr.normalized_source(DIGITS))) == 1.0
    assert pr.TripleBuffer().similarity(pr.ngram_set("a b c d e")) == 0.0


# --- prompt ------------------------------------------------------------------

def test_build_prompt_conditions_on_refs_difficulty_and_hint():
    ref = pr.Reference("r1", DIGITS, (("f(10, 2)", "[1, 0, 1, 0]"),), "Digits of n in a base.")
    p = pr.build_prompt([ref], difficulty=0.7, capability_hint="fails on off-by-one in nested loops", n_inputs=5)
    assert "divmod(n, base)" in p and "f(10, 2) -> [1, 0, 1, 0]" in p and "Digits of n in a base." in p
    assert "0.70" in p and "hard:" in p
    assert "fails on off-by-one in nested loops" in p
    assert "### Program" in p and "### Inputs" in p and "### Description" in p and "5 lines" in p
    easy = pr.build_prompt([], difficulty=-1, n_inputs=5)
    assert "0.00" in easy and "very easy" in easy and "Reference examples" not in easy
    assert "very hard" in pr.build_prompt([], difficulty=1.0)


# --- parsing -----------------------------------------------------------------

def test_parse_clean_proposal():
    p = pr.parse_proposal(proposal(DIGITS, DIGIT_CALLS, "Digits of n in the given base."))
    assert p.program == DIGITS
    assert p.inputs == ((10, 2), (255, 16), (0, 7), (81, 3), (12345, 10))
    assert p.description == "Digits of n in the given base."


def test_parse_messy_proposal():
    text = (
        "Sure! Here is a new problem for you.\n\n"
        "**Program**\n\n```py\n" + DIGITS + "```\n\n"
        "**Inputs**\n\n"
        "1. `f(10, 2)`\n"
        "2. f(255, 16) -> [15, 15]\n"
        "- f(0, 7)   # zero\n"
        "* f(10, 2)\n"                      # duplicate
        "f(n, 2)\n"                         # not literal
        "f(...)\n"
        "for example this line mentions f(1, 1) in prose\n"
        "```\nf(81, 3)\n```\n\n"
        "**Description:** Converts `n` to its digits in a base.\n\n"
        "Hope this helps!"
    )
    p = pr.parse_proposal(text)
    assert p.program == DIGITS
    assert p.inputs == ((10, 2), (255, 16), (0, 7), (81, 3))
    assert p.description == "Converts `n` to its digits in a base."


def test_parse_unfenced_program_and_calls_in_program_block_ignored():
    text = "def f(x):\n    return x * 2\n\nf(1)\nf(2)\nDescription: doubles\n"
    p = pr.parse_proposal(text)
    assert p.program == "def f(x):\n    return x * 2\n" and p.inputs == ((1,), (2,)) and p.description == "doubles"
    fenced = "```python\ndef f(x):\n    return x * 2\n\nprint(f(99))\n```\nf(3)\n"
    assert pr.parse_proposal(fenced).inputs == ((3,),)


def test_parse_failures():
    assert pr.parse_proposal("I cannot think of anything.") == "no_program"
    assert pr.parse_proposal("```python\ndef g(x):\n    return x\n```\ng(1)") == "no_program"
    assert pr.parse_proposal("```python\ndef f(x):\n    return x\n") == "unclosed_code_block"
    assert pr.parse_proposal("```python\ndef f(x):\n    return x\n```\nno calls") == "no_inputs"
    assert pr.parse_proposal("") == "no_program"


# --- propose -----------------------------------------------------------------

SCRIPT = [
    proposal(RUNLEN, RUN_CALLS, "Run-length encodes a string."),              # 0 accepted
    proposal(RUNLEN_RENAMED, RUN_CALLS),                                      # 1 duplicate (AST hash)
    "I'd rather chat about the weather.",                                     # 2 parse:no_program
    proposal("import os\ndef f(x):\n    return os.getpid() + x\n", ["f(1)", "f(2)"]),   # 3 invalid:forbidden_import
    proposal(RUNLEN_TWEAK, RUN_CALLS),                                        # 4 near_duplicate
    proposal("def f(xs):\n    return list(set(xs))\n", [f"f({[str(i) for i in range(40)]})"]),  # 5 nondeterministic
    proposal(DIGITS, DIGIT_CALLS + ["f(5, 0)"], "Digits of n in a base."),    # 6 accepted, one input dropped
    (proposal("def f(x):\n    return x + 100\n", ["f(1)"]), 1000),            # 7 truncated
    RuntimeError("connection reset"),                                         # 8 request_failed
    proposal("def f(x):\n    return 1 // x\n", ["f(0)"]),                     # 9 invalid:runtime_error
]


async def _run(buffer=None, script=SCRIPT, **kw):
    client = FakeClient(script)
    batch = await pr.propose(client, len(script), gen=2, ckpt="ckptA", seed=7,
                             buffer=buffer if buffer is not None else pr.TripleBuffer(),
                             difficulty=0.4, config=CFG, **kw)
    return client, batch


async def test_propose_validates_dedups_and_counts():
    client, batch = await _run()
    assert [r.status for r in batch.records] == [
        "accepted", "duplicate", "parse:no_program", "invalid:forbidden_import", "near_duplicate",
        "invalid:nondeterministic", "accepted", "truncated", "request_failed", "invalid:runtime_error",
    ]
    assert batch.rejections == {
        "duplicate": 1, "invalid:forbidden_import": 1, "invalid:nondeterministic": 1, "invalid:runtime_error": 1,
        "near_duplicate": 1, "parse:no_program": 1, "request_failed": 1, "truncated": 1,
    }
    assert batch.n_proposed == 10 and batch.n_accepted == 2 and batch.valid_rate == 0.2
    assert [t.kind for t in batch.tasks] == ["deduction", "abduction", "induction"] * 2
    assert batch.records[0].task_ids == tuple(t.task_id for t in batch.tasks[:3])
    assert batch.records[6].flags == ("runtime_error",)            # f(5, 0) loops on divmod by zero -> dropped
    assert batch.records[4].redundancy > 0.85 and batch.records[1].redundancy == 1.0
    assert batch.records[8].attempt is None and batch.records[2].attempt is not None

    for t in batch.tasks:
        assert t.gen == 2 and t.proposer_ckpt == "ckptA" and t.domain == "code" and t.est_difficulty == 0.4
        assert 0.0 <= t.novelty <= 1.0 and t.parent_ids == ("seed-identity", "seed-pairs")
    # outputs come from execution, never from the model's text
    ded, abd, ind = batch.tasks[:3]
    assert az.verify(ded, "[('a', 2), ('b', 1), ('c', 3)]").passed
    assert az.verify(abd, "f('q')", limits=FAST).passed            # abduction uses the last valid call
    assert not az.verify(abd, "f('z')", limits=FAST).passed
    assert az.verify(ind, f"```python\n{RUNLEN}```", limits=FAST).passed
    assert not az.verify(ind, "```python\ndef f(s):\n    return []\n```", limits=FAST).passed

    # the request itself
    assert len(client.calls) == 10 and len({c["seed"] for c in client.calls}) == 10
    c0 = client.calls[0]
    assert c0["config"] == CFG.inference and c0["ckpt"] == "ckptA" and c0["role"] is Role.teacher
    assert "0.40" in c0["prompt"] and "def f(x):\n    return x\n" in c0["prompt"]    # seed reference shown


async def test_propose_is_deterministic_and_respects_buffer():
    _, a = await _run()
    _, b = await _run()
    assert a.tasks == b.tasks and a.records == b.records

    buf = pr.TripleBuffer()
    assert buf.extend(a.references) == 2
    client, again = await _run(buffer=buf)
    assert again.tasks == () and again.n_accepted == 0
    assert again.records[0].status == "duplicate" and again.records[6].status == "duplicate"
    assert "divmod(n, base)" in client.calls[0]["prompt"]          # references now come from the buffer
    assert len(buf) == 2                                            # propose does not mutate the buffer


async def test_propose_config_variants():
    script = [proposal(DIGITS, DIGIT_CALLS[:2])]
    cfg = pr.ProposerConfig(inference=CFG.inference, limits=FAST, kinds=("deduction",), capability_hint="weak at bases")
    client = FakeClient(script)
    batch = await pr.propose(client, 1, gen=0, ckpt="c", seed=1, buffer=pr.TripleBuffer(), difficulty=0.9, config=cfg)
    assert [t.kind for t in batch.tasks] == ["deduction"] and "weak at bases" in client.calls[0]["prompt"]
    # a bare InferenceConfig is accepted; too few pairs for induction -> only two tasks
    client = FakeClient(script)
    batch = await pr.propose(client, 1, gen=0, ckpt="c", seed=1, buffer=pr.TripleBuffer(), difficulty=0.9,
                             config=CFG.inference)
    assert [t.kind for t in batch.tasks] == ["deduction", "abduction"]
    empty = await pr.propose(FakeClient([]), 0, gen=0, ckpt="c", seed=1, buffer=pr.TripleBuffer(), difficulty=0.5)
    assert empty.tasks == () and empty.valid_rate == 0.0
