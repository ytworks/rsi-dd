"""End to end on the tiny CPU model: real extraction, real sandbox, real validation and
composition, real forward passes for grading; only the "model that writes programs" is
scripted. Train image (torch + peft + bubblewrap); no GPU memory is touched.

The toy task and why `good_program` must help are described in rsi/edit/testing.py.
"""
import json
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("peft")

from rsi.edit import api
from rsi.edit import extract as X
from rsi.edit import testing as T
from rsi.edit.api import Caps
from rsi.edit.build import build_candidate
from rsi.edit.compose import AdapterFormatError, read_adapter, write_adapter
from rsi.edit.grading import grade_pair
from rsi.edit.loop import LoopConfig, ParentRef, Prepared, SelfWriteLoop
from rsi.edit.runner import EditLimits
from rsi.train import _runtime as rt
from rsi.train.adapter_convert import convert_key

FAST = EditLimits(cpu_s=60, wall_s=120.0, memory_mb=8192, threads=2, tmp_mb=64, max_output_mb=16)
TARGET = T.last_o_proj()
CRASH = "import edit_api as E\nE.add_rank1(E.modules()[0], [1.0], [1.0])\n"  # wrong vector lengths
GARBAGE = "I would rather not change my weights today."
BIG_NEUTRAL = T.NEUTRAL_PROGRAM.replace("0.01 *", "1000.0 *")  # 100x over the norm cap, on a module without effect


class World:
    """The real stages of the loop, on the tiny model."""

    def __init__(self, tmp_path, replies, caps=None):
        self.tmp, self.replies, self.caps = Path(tmp_path), replies, caps or Caps()
        self.base = T.build_base()
        T.calibrate(self.base, T.items(200, 1))
        self.gate = T.items(400, 2)      # hidden: never given to extraction
        self._models = {}
        self.prompts, self.graded, self.gen = [], [], -1

    def model(self, adapter_dir):
        if adapter_dir not in self._models:
            self._models[adapter_dir] = T.with_adapter(self.base, adapter_dir)
        return self._models[adapter_dir]

    def review_ids(self, gen):
        return T.items(120, 100 + gen)   # a fresh review set per generation

    def accuracy(self, adapter_dir):
        return float((T.scores(self.model(adapter_dir), self.gate) > 0).float().mean())

    def prepare(self, gen, parent, gen_dir):
        self.gen = gen
        model = self.model(parent.adapter_dir)
        ids = self.review_ids(gen)
        inputs = Path(gen_dir) / "inputs"
        if not inputs.exists():
            X.extract(model, X.find_adapter_modules(model), T.review_batches(model, ids), T.forward, inputs,
                      caps=self.caps, source={"parent_adapter_sha256": parent.sha256})
        return Prepared(str(inputs), T.toy_review_summary(model, ids))

    def propose(self, prompt, seeds):
        self.prompts.append(prompt)
        assert len(seeds) == len(self.replies[self.gen])
        return list(self.replies[self.gen])

    def build(self, req):
        return build_candidate(req.program, req.inputs_dir, req.work_dir, Path(req.work_dir) / "adapter",
                               parent_adapter=req.parent.adapter_dir, limits=FAST, base_model="tiny")

    def evaluate(self, req):
        self.graded.append(req.candidate_id)
        cand = T.item_results(self.model(req.adapter["peft_dir"]), self.gate, req.candidate_id)
        parent = T.item_results(self.model(req.parent.adapter_dir), self.gate, "parent")
        return grade_pair(cand, parent, n_boot=100)

    def loop(self, k):
        return SelfWriteLoop(self.tmp / "run", LoopConfig(k_candidates=k), prepare=self.prepare, propose=self.propose,
                             build=self.build, evaluate=self.evaluate, code_version="e2e",
                             prompt_options={"cpu_s": FAST.cpu_s, "wall_s": FAST.wall_s, "memory_mb": FAST.memory_mb})


def by_index(rec):
    return {c["index"]: c for c in rec["candidates"]}


# --- the scripted edit does what the derivation says ----------------------------

def test_good_edit_moves_outputs_exactly_as_derived(tmp_path):
    w = World(tmp_path, {})
    model0 = w.model(None)
    ids = w.review_ids(0)
    batches = T.review_batches(model0, ids)
    targets = X.find_adapter_modules(model0)
    man = X.extract(model0, targets, batches, T.forward, tmp_path / "inputs", caps=Caps(),
                    source={"parent_adapter_sha256": None})
    eta = 0.5
    out = build_candidate(T.good_program(eta), tmp_path / "inputs", tmp_path / "c", tmp_path / "c" / "adapter",
                          limits=FAST)
    assert out.ok, (out.status, out.reason, out.detail)
    rep = out.validation["modules"][TARGET]
    assert set(out.validation["modules"]) == {TARGET} and rep["rank"] == 1 and out.validation["projected"] == []
    assert rep["rel_fro"] < 0.1 and out.adapter["rank"] == 1 and "registered" in out.run["stdout_tail"]

    idx = man.module(TARGET).index
    load = lambda side, label: torch.from_numpy(
        np.load(tmp_path / "inputs" / api.acts_file(idx, side, label))).double()
    x_c, x_i, y_c, y_i = load("in", "correct"), load("in", "incorrect"), load("out", "correct"), load("out", "incorrect")
    xbar_i, d_out = x_i.mean(0), y_c.mean(0) - y_i.mean(0)

    # the merged adapter is exactly the rank-1 matrix the program described
    factors, cfg = read_adapter(out.adapter["peft_dir"])
    dW = factors[TARGET][0] @ factors[TARGET][1]
    assert torch.allclose(dW, eta * torch.outer(d_out, xbar_i) / (xbar_i @ xbar_i), atol=1e-6)
    assert all(B.shape[1] == 0 for m, (B, _) in factors.items() if m != TARGET) and cfg["r"] == 1
    assert rep["rel_fro"] == pytest.approx(float(torch.linalg.matrix_norm(dW)) / man.module(TARGET).fro_norm, rel=1e-4)

    # same items, same (old) labels, edited model: the recorded outputs moved as predicted
    model1 = w.model(out.adapter["peft_dir"])
    after = X.collect_activations(model1, {TARGET: X.find_adapter_modules(model1)[TARGET]}, batches, T.forward)
    y_i1, y_c1 = after.rows[TARGET]["out"]["incorrect"].double(), after.rows[TARGET]["out"]["correct"].double()
    assert torch.allclose(after.rows[TARGET]["in"]["incorrect"].double(), x_i, atol=1e-5)  # its input is upstream
    assert torch.allclose(y_i1.mean(0), y_i.mean(0) + eta * d_out, atol=1e-5)  # eta of the way to the correct mean
    gain = (x_c @ xbar_i) / (xbar_i @ xbar_i)
    assert torch.allclose(y_c1, y_c + eta * gain[:, None] * d_out[None, :], atol=1e-5)

    # ... and so did every score: s_j rises by eta * r.(ybar_c - ybar_i) * (xbar_i . x_j) / |xbar_i|^2 > 0
    r = (w.base.lm_head.weight[T.YES] - w.base.lm_head.weight[T.NO]).detach().double()
    assert float(r @ d_out) > 0
    s0, s1 = T.scores(model0, ids).double(), T.scores(model1, ids).double()
    order = [i for i in range(len(ids)) if s0[i] > 0] + [i for i in range(len(ids)) if not s0[i] > 0]
    x_all = torch.cat([x_c, x_i])
    predicted = eta * float(r @ d_out) * (x_all @ xbar_i) / (xbar_i @ xbar_i)
    assert torch.allclose((s1 - s0)[order], predicted, atol=1e-4) and bool((predicted > 0).all())
    assert int((s1 > 0).sum()) > int((s0 > 0).sum())            # wrong answers turned right ...
    assert bool((s1[s0 > 0] > 0).all())                         # ... and no right answer turned wrong
    assert w.accuracy(out.adapter["peft_dir"]) > w.accuracy(None)  # also on the hidden items

    # the adapter is servable exactly like a trained one
    assert rt.is_servable(out.adapter["peft_dir"]) and out.adapter["sha256"] == rt.tensors_sha256(out.adapter["peft_dir"])
    assert rt.adapter_tensor_names(out.adapter["vllm_dir"]) == sorted(
        convert_key(n) for n in rt.adapter_tensor_names(out.adapter["peft_dir"]))
    assert (tmp_path / "c" / "edit.bin").stat().st_size == out.run["output_bytes"] > 0


# --- the whole loop --------------------------------------------------------------

def test_loop_accepts_good_edits_composes_them_and_stops_when_barren(tmp_path):
    barren = [T.reply(T.NEUTRAL_PROGRAM), T.reply(T.NEUTRAL_PROGRAM), T.reply(T.USELESS_PROGRAM), GARBAGE,
              T.reply(CRASH), T.reply(BIG_NEUTRAL)]
    replies = {
        0: [T.reply(T.good_program(0.15)), T.reply(T.HARMFUL_PROGRAM), T.reply(T.good_program(0.3)),
            T.reply(T.USELESS_PROGRAM), T.reply(T.NEUTRAL_PROGRAM), GARBAGE],
        1: [T.reply(T.HARMFUL_PROGRAM), T.reply(T.good_program(1.0), chatter=False), T.reply(CRASH),
            T.reply(BIG_NEUTRAL), "```python\ndef broken(:\n```", T.reply(T.good_program(0.2))],
        2: barren, 3: barren, 4: barren,
    }
    w = World(tmp_path, replies)
    loop = w.loop(k=6)
    st = loop.run()

    assert st.stopped and st.next_gen == 5 and st.barren == 3
    assert st.stop_reason == "3 generations in a row without an accepted edit"
    assert [a["candidate_id"] for a in st.accepted] == ["g000c2", "g001c1"]
    recs = loop.records()
    assert [r["decision"]["accepted"] for r in recs] == ["g000c2", "g001c1", None, None, None]
    assert [r["decision"]["barren_after"] for r in recs] == [0, 0, 1, 2, 3]

    # generation 0: every kind of candidate ends where it should
    c = by_index(recs[0])
    assert [c[i]["status"] for i in range(6)] == ["graded", "graded", "graded", "no_op", "graded", "no_program"]
    assert c[2]["grade"]["delta"] > c[0]["grade"]["delta"] > 0 and c[2]["decision"] == "accepted"
    assert c[0]["decision_reason"] == "not the best candidate"
    assert c[1]["grade"]["delta"] < 0 and c[1]["decision_reason"] == "not strictly positive"   # harmful
    assert c[4]["grade"]["delta"] == 0.0 and c[4]["grade"]["lower"] == 0.0                      # no effect: a tie
    assert c[4]["decision_reason"] == "not strictly positive"
    assert c[3]["build"]["reason"] == "no_op" and c[3]["decision_reason"] == "not graded: no_op"
    assert c[5]["parse"]["ok"] is False and c[5]["build"] is None
    assert c[2]["grade"]["acc_candidate"] == pytest.approx(w.accuracy(c[2]["build"]["adapter"]["peft_dir"]))
    assert c[2]["grade"]["acc_parent"] == pytest.approx(w.accuracy(None))

    # generation 1 was built on the accepted edit of generation 0
    c1 = by_index(recs[1])
    a0, a1 = c[2]["build"]["adapter"], c1[1]["build"]["adapter"]
    assert recs[1]["parent"]["sha256"] == a0["sha256"] and recs[1]["parent"]["candidate_id"] == "g000c2"
    man1 = api.load_manifest(recs[1]["prepared"]["inputs_dir"])
    assert man1.source["parent_adapter_sha256"] == a0["sha256"]
    f0, _ = read_adapter(a0["peft_dir"])
    base_w = X.find_adapter_modules(w.model(None))[TARGET].base_layer.weight.detach().double()
    seen_w = torch.from_numpy(np.load(Path(recs[1]["prepared"]["inputs_dir"]) / api.weight_file(man1.module(TARGET).index)))
    assert torch.allclose(seen_w.double(), base_w + f0[TARGET][0] @ f0[TARGET][1], atol=1e-6)
    assert [c1[i]["status"] for i in range(6)] == ["graded", "graded", "program_error", "graded", "no_program", "graded"]
    assert c1[1]["decision"] == "accepted" and c1[1]["grade"]["delta"] > c1[5]["grade"]["delta"] > 0
    assert "ValueError" in c1[2]["build"]["run"]["stderr_tail"]
    assert "SyntaxError" in c1[4]["parse"]["error"]
    # the over-sized edit was scaled onto the cap before grading, and still changed nothing
    big = c1[3]["build"]["validation"]
    assert big["projected"] == ["layers.2.self_attn.o_proj.gate_proj"] and big["max_rel_fro"] <= 0.1
    assert big["modules"]["layers.2.self_attn.o_proj.gate_proj"]["rel_fro_in"] > 10
    assert c1[3]["grade"]["delta"] == 0.0 and c1[3]["decision"] == "rejected"

    # composition: the child adapter is parent + edit, exactly, in one rank-2 adapter
    f1, cfg1 = read_adapter(a1["peft_dir"])
    assert a1["rank"] == 2 and cfg1["r"] == 2 and cfg1["lora_alpha"] == 2
    comp = c1[1]["build"]["composition"]["modules"][TARGET]
    assert (comp["rank_parent"], comp["rank_edit"], comp["rank"], comp["recompressed"]) == (1, 1, 2, False)
    edit1 = f1[TARGET][0] @ f1[TARGET][1] - f0[TARGET][0] @ f0[TARGET][1]
    assert int(torch.linalg.matrix_rank(edit1, atol=1e-7)) == 1
    assert c1[1]["build"]["validation"]["modules"][TARGET]["rel_fro"] == pytest.approx(
        float(torch.linalg.matrix_norm(edit1) / torch.linalg.matrix_norm(seen_w.double())), rel=1e-4)
    acc = [w.accuracy(None), w.accuracy(a0["peft_dir"]), w.accuracy(a1["peft_dir"])]
    assert acc[0] < acc[1] < acc[2] and acc[2] > 0.9
    assert st.parent.adapter_dir == a1["peft_dir"] and st.parent.sha256 == a1["sha256"]
    assert rt.is_servable(a1["peft_dir"]) and Path(a1["vllm_dir"], "adapter_model.safetensors").is_file()

    # barren generations: identical replies are not rebuilt or regraded
    for rec in recs[2:]:
        cb = by_index(rec)
        assert cb[1]["status"] == "duplicate" and cb[1]["duplicate_of"] == cb[0]["candidate_id"]
        assert cb[0]["grade"]["delta"] == 0.0 and cb[2]["status"] == "no_op" and cb[3]["status"] == "no_program"
        assert cb[4]["status"] == "program_error" and cb[5]["status"] == "graded" and cb[5]["grade"]["delta"] == 0.0
        assert rec["parent"]["sha256"] == a1["sha256"] and all(x["decision"] == "rejected" for x in rec["candidates"])

    # graded once, and only what was built
    assert max(Counter(w.graded).values()) == 1
    assert sorted(w.graded) == sorted(x["candidate_id"] for r in recs for x in r["candidates"] if x["status"] == "graded")

    # the prompt of generation 1 shows generation 0 with scores, code and printed output
    p1 = w.prompts[1]
    assert "Generation 0, candidate 2: ACCEPTED and merged, delta +" in p1 and "scale=0.3" in p1
    assert "Generation 0, candidate 1: rejected, delta -" in p1 and "registered {" in p1
    assert "Generation 0, candidate 3: not graded: no_op" in p1
    assert TARGET in p1 and "E.add_rank1(module: str, u, v, scale: float=1.0)" in p1
    assert "None yet: this is the first generation." in w.prompts[0]

    # provenance on disk for every candidate, also the rejected ones
    for rec in recs:
        assert json.loads((tmp_path / "run" / f"gen_{rec['gen']:03d}" / "record.json").read_text()) == rec
        assert rec["code_version"] == "e2e" and len(rec["prepared"]["manifest_sha256"]) == 64
        for x in rec["candidates"]:
            assert Path(x["raw_output_path"]).is_file() and x["decision"] in ("accepted", "rejected")
            if x["build"] and x["build"]["run"]:
                assert x["build"]["run"]["status"] in ("ok", "program_error") and "wall_s" in x["build"]["run"]
            if x["status"] == "graded":
                a = x["build"]["adapter"]
                assert a["sha256"] == rt.tensors_sha256(a["peft_dir"]) and len(a["edit_container_sha256"]) == 64
                assert Path(x["program_path"]).read_text() and x["grade"]["n_items"] == 400


# --- build-level behaviour ---------------------------------------------------------

@pytest.fixture
def prepared(tmp_path):
    w = World(tmp_path, {})
    model = w.model(None)
    targets = X.find_adapter_modules(model)
    X.extract(model, targets, T.review_batches(model, w.review_ids(0)), T.forward, tmp_path / "inputs", caps=Caps(),
              source={"parent_adapter_sha256": None})
    return w, [X.module_shape(mid, mod) for mid, mod in targets.items()]


def test_reject_mode_discards_an_oversized_edit(tmp_path):
    w = World(tmp_path, {}, caps=Caps(on_violation="reject"))
    w.prepare(0, ParentRef(), tmp_path / "g")
    out = build_candidate(T.good_program(50.0), tmp_path / "g" / "inputs", tmp_path / "c", tmp_path / "c" / "adapter",
                          limits=FAST)
    assert (out.status, out.reason) == ("invalid_edit", "norm_cap") and TARGET in out.detail
    assert out.adapter is None and not (tmp_path / "c" / "adapter").exists()
    ok = build_candidate(T.good_program(0.5), tmp_path / "g" / "inputs", tmp_path / "c2", tmp_path / "c2" / "adapter",
                         limits=FAST)
    assert ok.ok and ok.validation["caps"]["on_violation"] == "reject"


def test_build_refuses_a_parent_that_is_not_the_extractions(prepared, tmp_path):
    w, layout = prepared
    other = write_adapter(tmp_path / "other", {TARGET: (torch.ones(16, 1) * 0.01, torch.ones(1, 16))}, layout)
    with pytest.raises(AdapterFormatError, match="made without a parent adapter"):
        build_candidate(T.GOOD_PROGRAM, tmp_path / "inputs", tmp_path / "c", tmp_path / "c" / "adapter",
                        parent_adapter=other["adapter_dir"], limits=FAST)

    # an extraction made WITH a parent cannot be built on without it, or on a different one
    model = w.model(other["adapter_dir"])
    X.extract(model, X.find_adapter_modules(model), T.review_batches(model, w.review_ids(1)), T.forward,
              tmp_path / "inputs2", caps=Caps(), source={"parent_adapter_sha256": other["sha256"]})
    with pytest.raises(AdapterFormatError, match="none was given"):
        build_candidate(T.GOOD_PROGRAM, tmp_path / "inputs2", tmp_path / "c", tmp_path / "c" / "adapter", limits=FAST)
    third = write_adapter(tmp_path / "third", {TARGET: (torch.ones(16, 1) * 0.02, torch.ones(1, 16))}, layout)
    with pytest.raises(AdapterFormatError, match="not the one"):
        build_candidate(T.GOOD_PROGRAM, tmp_path / "inputs2", tmp_path / "c", tmp_path / "c" / "adapter",
                        parent_adapter=third["adapter_dir"], limits=FAST)
    ok = build_candidate(T.GOOD_PROGRAM, tmp_path / "inputs2", tmp_path / "c", tmp_path / "c" / "adapter",
                         parent_adapter=other["adapter_dir"], limits=FAST)
    assert ok.ok and ok.adapter["rank"] == 2


def test_rank_beyond_the_adapter_limit_is_recompressed_and_reported(prepared, tmp_path):
    w, layout = prepared
    g = torch.Generator().manual_seed(0)
    parent = write_adapter(tmp_path / "parent", {TARGET: (torch.randn(16, 3, generator=g) * 0.01,
                                                          torch.randn(3, 16, generator=g))}, layout)
    model = w.model(parent["adapter_dir"])
    X.extract(model, X.find_adapter_modules(model), T.review_batches(model, w.review_ids(2)), T.forward,
              tmp_path / "in3", caps=Caps(), source={"parent_adapter_sha256": parent["sha256"]})
    program = ("import numpy as np\nimport edit_api as E\n"
               f"rng = np.random.default_rng(1)\nE.add_update({TARGET!r}, 0.005 * rng.standard_normal((16, 2)), "
               "rng.standard_normal((2, 16)))\n")
    out = build_candidate(program, tmp_path / "in3", tmp_path / "c", tmp_path / "c" / "adapter",
                          parent_adapter=parent["adapter_dir"], limits=FAST, max_adapter_rank=4)
    assert out.ok and out.adapter["rank"] == 4
    comp = out.composition
    assert comp["recompressed"] == [TARGET] and 0 < comp["max_discarded_rel"] < 1
    assert comp["modules"][TARGET]["rank_parent"] == 3 and comp["modules"][TARGET]["rank_edit"] == 2
    # what is graded is the truncated adapter: parent + edit minus the reported remainder
    fp, _ = read_adapter(parent["adapter_dir"])
    fc, _ = read_adapter(out.adapter["peft_dir"])
    rng = np.random.default_rng(1)
    eB, eA = 0.005 * rng.standard_normal((16, 2)), rng.standard_normal((2, 16))
    want = fp[TARGET][0] @ fp[TARGET][1] + torch.from_numpy(eB).float().double() @ torch.from_numpy(eA).float().double()
    got = fc[TARGET][0] @ fc[TARGET][1]
    assert float(torch.linalg.matrix_norm(got - want) / torch.linalg.matrix_norm(want)) == pytest.approx(
        comp["max_discarded_rel"], rel=1e-3)
    assert int(torch.linalg.matrix_rank(got, atol=1e-9)) == 4
