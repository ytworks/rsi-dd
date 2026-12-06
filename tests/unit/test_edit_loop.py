"""The generation loop with fake stages (pure Python): acceptance rule, stopping rule,
grade-once, provenance, resumability."""
import json
from pathlib import Path

import pytest

from rsi.edit import testing as T
from rsi.edit.loop import (
    BuildRequest,
    GradeRequest,
    LoopConfig,
    LoopStopped,
    ParentRef,
    Prepared,
    SelfWriteLoop,
    StepOrderError,
    history_entries,
    select_best,
)

REVIEW = {"n": 4, "n_correct": 2, "n_incorrect": 2, "accuracy": 0.5}


class Fake:
    """Scripted stages. `plan[gen][index]` describes a candidate:

        None                      the model's reply holds no program
        {"build": "timeout"}      the build fails with that status
        {"delta": x, "lower": y}  it builds and is graded with that score
    A candidate's program text is `plan` position plus an optional "program" override.
    """

    def __init__(self, tmp_path, plan):
        self.tmp, self.plan = Path(tmp_path), plan
        self.calls = {"prepare": [], "propose": [], "build": [], "evaluate": []}

    def prepare(self, gen, parent, gen_dir):
        self.calls["prepare"].append((gen, parent))
        d = self.tmp / "inputs" / f"g{gen}"
        if not d.exists():
            T.minimal_inputs(d)
        return Prepared(str(d), REVIEW, {"note": f"gen {gen}"})

    def _spec(self, gen, index):
        return self.plan[gen][index]

    def propose(self, prompt, seeds):
        gen = len({g for g, _ in self.calls["prepare"]}) - 1
        done = sum(len(s) for g, s in self.calls["propose"] if g == gen)
        self.calls["propose"].append((gen, list(seeds)))
        out = []
        for index in range(done, done + len(seeds)):
            spec = self._spec(gen, index)
            if spec is None:
                out.append("I could not come up with an edit.")
            else:
                out.append(T.reply(spec.get("program", f"import edit_api as E\nE.add_rank1('m{gen}_{index}', [1], [1])\n")))
        return out

    def build(self, req: BuildRequest):
        self.calls["build"].append(req.candidate_id)
        spec = self._spec(req.gen, req.index)
        if "build" in spec:
            return {"status": spec["build"], "reason": spec.get("reason", ""), "detail": "", "run": {"stderr_tail": "boom"},
                    "validation": None, "composition": None, "adapter": None}
        sha = spec.get("sha", f"sha-{req.candidate_id}")
        return {"status": "built", "reason": "", "detail": "", "run": {"stdout_tail": "ok", "stderr_tail": ""},
                "validation": {"projected": []}, "composition": {},
                "adapter": {"peft_dir": f"/adapters/{req.candidate_id}", "sha256": sha, "rank": 1}}

    def evaluate(self, req: GradeRequest):
        self.calls["evaluate"].append(req.candidate_id)
        gen, index = int(req.candidate_id[1:4]), int(req.candidate_id.split("c")[1])
        spec = self._spec(gen, index)
        return {"delta": spec["delta"], "lower": spec.get("lower"), "acc_candidate": 0.5 + spec["delta"], "acc_parent": 0.5}

    def loop(self, run_dir, config=None, **kw):
        return SelfWriteLoop(run_dir, config or LoopConfig(k_candidates=3), prepare=self.prepare, propose=self.propose, build=self.build,
                             evaluate=self.evaluate, clock=lambda: 1.0, code_version="test", **kw)


def cands(rec):
    return {c["index"]: c for c in rec["candidates"]}


# --- select_best ---------------------------------------------------------------

def g(index, delta, lower=None, status="graded"):
    return {"index": index, "status": status, "candidate_id": f"c{index}", "grade": {"delta": delta, "lower": lower}}


def test_select_best_takes_the_largest_strictly_positive():
    assert select_best([g(0, 0.01), g(1, 0.03), g(2, -0.5)])["index"] == 1
    assert select_best([g(0, 0.0), g(1, -0.01)]) is None           # a tie with the parent is not an improvement
    assert select_best([g(0, 1e-12)])["index"] == 0                 # strictly positive, however small
    assert select_best([]) is None
    assert select_best([g(0, 0.5, status="built")]) is None         # ungraded candidates never win
    assert select_best([g(0, float("nan")), g(1, float("inf")), g(2, None)]) is None
    assert select_best([g(0, 0.02, 0.001), g(1, 0.02, 0.01), g(2, 0.02, 0.01)])["index"] == 1  # ties: lower bound, index
    assert select_best([g(0, 0.02), g(1, 0.03)], min_improvement=0.025)["index"] == 1
    assert select_best([g(0, 0.025)], min_improvement=0.025) is None


def test_select_best_on_the_lower_bound():
    cs = [g(0, 0.05, -0.01), g(1, 0.02, 0.005), g(2, 0.04, None)]
    assert select_best(cs, "delta")["index"] == 0
    assert select_best(cs, "lower")["index"] == 1
    assert select_best([g(0, 0.05, -0.01), g(1, 0.02, 0.0)], "lower") is None


def test_config_validation():
    for bad in ({"k_candidates": 0}, {"max_barren": 0}, {"accept_on": "mean"}, {"min_improvement": -0.1},
                {"max_generations": 0}):
        with pytest.raises(ValueError):
            LoopConfig(**bad)


# --- one generation ------------------------------------------------------------

def test_generation_accepts_the_best_strictly_positive_and_records_everyone(tmp_path):
    plan = {0: [{"delta": 0.01, "lower": -0.02}, {"delta": 0.04, "lower": 0.01}, {"delta": -0.03}, None,
                {"build": "timeout"}, {"build": "invalid_edit", "reason": "norm_cap"}, {"delta": 0.0}, {"build": "no_op"}]}
    f = Fake(tmp_path, plan)
    loop = f.loop(tmp_path / "run", LoopConfig(k_candidates=8))
    rec = loop.run_generation()

    c = cands(rec)
    assert rec["decision"]["accepted"] == "g000c1" and rec["decision"]["score"] == 0.04
    assert rec["decision"]["n_graded"] == 4 and rec["decision"]["barren_after"] == 0
    assert c[1]["decision"] == "accepted"
    assert (c[0]["decision"], c[0]["decision_reason"]) == ("rejected", "not the best candidate")
    assert (c[2]["decision"], c[2]["decision_reason"]) == ("rejected", "not strictly positive")
    assert (c[6]["decision"], c[6]["decision_reason"]) == ("rejected", "not strictly positive")  # exact tie
    assert c[3]["status"] == "no_program" and c[3]["decision_reason"] == "not graded: no_program"
    assert c[4]["status"] == "timeout" and c[5]["status"] == "invalid_edit" and c[7]["status"] == "no_op"
    assert sorted(f.calls["evaluate"]) == ["g000c0", "g000c1", "g000c2", "g000c6"]  # only built candidates, once each
    assert sorted(f.calls["build"]) == [f"g000c{i}" for i in (0, 1, 2, 4, 5, 6, 7)]

    # provenance: every candidate, also the rejected and the broken ones, is fully on record
    assert rec["parent"] == {"adapter_dir": None, "sha256": None, "candidate_id": None, "serve": None}
    assert rec["code_version"] == "test" and rec["config"]["k_candidates"] == 8
    assert rec["prepared"]["review"] == REVIEW and len(rec["prepared"]["manifest_sha256"]) == 64
    assert rec["prepared"]["caps"] == {"max_rank": 64, "max_rel_fro": 0.1, "on_violation": "project"}
    prompt = Path(rec["prompt"]["path"]).read_text()
    assert "import edit_api as E" in prompt and len(rec["prompt"]["sha256"]) == 64
    assert len({x["seed"] for x in rec["candidates"]}) == 8
    for x in rec["candidates"]:
        assert Path(x["raw_output_path"]).is_file() and len(x["raw_output_sha256"]) == 64
        assert x["decision"] in ("accepted", "rejected") and x["parse"] is not None
        if x["status"] != "no_program":
            assert Path(x["program_path"]).read_text().startswith("import edit_api") and x["build"] is not None
    assert c[3]["parse"]["ok"] is False and c[3]["program_path"] is None
    assert c[4]["build"]["run"]["stderr_tail"] == "boom" and c[5]["build"]["reason"] == "norm_cap"
    assert c[1]["grade"] == {"delta": 0.04, "lower": 0.01, "acc_candidate": 0.54, "acc_parent": 0.5}

    st = loop.state()
    assert st.next_gen == 1 and st.barren == 0 and not st.stopped
    assert st.parent == ParentRef("/adapters/g000c1", "sha-g000c1", "g000c1",
                                  {"peft_dir": "/adapters/g000c1", "sha256": "sha-g000c1", "rank": 1})
    assert st.accepted == [{"gen": 0, "candidate_id": "g000c1", "sha256": "sha-g000c1", "delta": 0.04, "score": 0.04}]
    assert json.loads((tmp_path / "run" / "gen_000" / "record.json").read_text()) == rec


def test_stops_after_three_barren_generations_and_resets_on_acceptance(tmp_path):
    neg = [{"delta": -0.01}, {"delta": 0.0}, None]
    pos = [{"delta": -0.01}, {"delta": 0.02}, None]
    f = Fake(tmp_path, {0: neg, 1: neg, 2: pos, 3: neg, 4: neg, 5: neg, 6: pos})
    loop = f.loop(tmp_path / "run")
    st = loop.run()

    assert st.stopped and st.next_gen == 6 and st.barren == 3
    assert st.stop_reason == "3 generations in a row without an accepted edit"
    assert [r["decision"]["barren_after"] for r in loop.records()] == [1, 2, 0, 1, 2, 3]
    assert [a["candidate_id"] for a in st.accepted] == ["g002c1"]
    assert st.parent.candidate_id == "g002c1"
    # generations 3-5 were proposed against the accepted parent, 0-2 against the base
    assert [p.candidate_id for _, p in f.calls["prepare"]] == [None, None, None, "g002c1", "g002c1", "g002c1"]
    with pytest.raises(LoopStopped):
        loop.step_prepare()
    with pytest.raises(LoopStopped):
        loop.run_generation()
    assert loop.run().next_gen == 6  # asking again changes nothing
    assert len(f.calls["prepare"]) == 6


def test_max_generations_stops_the_loop(tmp_path):
    pos = [{"delta": 0.02}]
    f = Fake(tmp_path, {0: pos, 1: pos, 2: pos})
    st = f.loop(tmp_path / "run", LoopConfig(k_candidates=1, max_generations=2)).run()
    assert st.stopped and st.next_gen == 2 and st.stop_reason == "reached max_generations=2"
    assert len(st.accepted) == 2


def test_accept_on_lower_bound(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.05, "lower": -0.01}, {"delta": 0.02, "lower": 0.004}, {"delta": 0.03, "lower": 0.0}]})
    rec = f.loop(tmp_path / "run", LoopConfig(k_candidates=3, accept_on="lower")).run_generation()
    assert rec["decision"]["accepted"] == "g000c1" and rec["decision"]["score"] == 0.004
    assert cands(rec)[0]["decision_reason"] == "not strictly positive"


def test_unusable_grades_are_never_accepted(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": float("nan")}, {"delta": float("inf")}, {"delta": 0.01, "lower": None}]})
    rec = f.loop(tmp_path / "run", LoopConfig(k_candidates=3, accept_on="lower")).run_generation()
    assert rec["decision"]["accepted"] is None
    assert {c["decision_reason"] for c in rec["candidates"]} == {"the grade is not a finite number"}


# --- duplicates, history -------------------------------------------------------

def test_identical_programs_and_adapters_are_graded_once(tmp_path):
    same = "import edit_api as E\nE.add_rank1('m', [1], [1])\n"
    f = Fake(tmp_path, {0: [{"delta": 0.01, "program": same}, {"delta": 0.01, "program": same},
                            {"delta": 0.02, "sha": "X"}, {"delta": 0.02, "sha": "X"}]})
    rec = f.loop(tmp_path / "run", LoopConfig(k_candidates=4)).run_generation()
    c = cands(rec)
    assert c[1]["status"] == "duplicate" and c[1]["duplicate_of"] == "g000c0" and c[1]["build"] is None
    assert c[3]["status"] == "duplicate" and c[3]["duplicate_of"] == "g000c2" and c[3]["grade"] is None
    assert f.calls["build"] == ["g000c0", "g000c2", "g000c3"] and f.calls["evaluate"] == ["g000c0", "g000c2"]
    assert rec["decision"]["accepted"] == "g000c2" and c[3]["decision_reason"] == "not graded: duplicate"


def test_adapter_equal_to_the_parent_is_a_no_op(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.02, "sha": "P"}], 1: [{"delta": 0.5, "sha": "P"}]})
    loop = f.loop(tmp_path / "run", LoopConfig(k_candidates=1))
    loop.run_generation()
    rec = loop.run_generation()
    assert rec["candidates"][0]["status"] == "no_op" and rec["decision"]["accepted"] is None
    assert f.calls["evaluate"] == ["g000c0"]


def test_history_of_earlier_generations_reaches_the_next_prompt(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.03}, {"delta": -0.02}, {"build": "program_error"}],
                        1: [{"delta": -0.01}, None, None]})
    loop = f.loop(tmp_path / "run")
    loop.run_generation()
    rec = loop.run_generation()
    prompt = Path(rec["prompt"]["path"]).read_text()
    assert "Generation 0, candidate 0: ACCEPTED and merged, delta +0.0300" in prompt
    assert "Generation 0, candidate 1: rejected, delta -0.0200" in prompt
    assert "Generation 0, candidate 2: not graded: program_error" in prompt and "boom" in prompt
    assert "E.add_rank1('m0_0', [1], [1])" in prompt
    assert "Generation 1" not in prompt  # the current generation's candidates do not see each other
    h = history_entries(loop.records())
    assert [(x.gen, x.index, x.status, x.accepted) for x in h][:3] == [
        (0, 0, "graded", True), (0, 1, "graded", False), (0, 2, "program_error", False)]
    assert h[0].stdout_tail == "ok" and h[4].reason.startswith("no fenced code block")


# --- stepwise, resumable -------------------------------------------------------

def test_steps_are_idempotent_and_ordered(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.01}, {"delta": 0.02}, None]})
    loop = f.loop(tmp_path / "run")
    with pytest.raises(StepOrderError):
        loop.step_propose()
    loop.step_prepare()
    with pytest.raises(StepOrderError):
        loop.step_build()
    with pytest.raises(StepOrderError):
        loop.step_prepare(3)  # a later generation cannot start first
    loop.step_propose()
    with pytest.raises(StepOrderError):
        loop.step_grade()
    with pytest.raises(StepOrderError):
        loop.step_decide()
    loop.step_build()
    with pytest.raises(StepOrderError):
        loop.step_decide()
    loop.step_grade()
    for step in (loop.step_prepare, loop.step_propose, loop.step_build, loop.step_grade):
        step()  # repeating a completed step does no work
    assert {k: len(v) for k, v in f.calls.items()} == {"prepare": 1, "propose": 1, "build": 2, "evaluate": 2}
    rec = loop.step_decide()
    assert loop.step_decide(0) == rec and loop.state().next_gen == 1
    assert loop.step_grade(0) == rec  # a decided generation is read-only
    assert {k: len(v) for k, v in f.calls.items()} == {"prepare": 1, "propose": 1, "build": 2, "evaluate": 2}


def test_a_new_process_resumes_where_the_last_one_stopped(tmp_path):
    plan = {0: [{"delta": 0.01}, {"delta": 0.02}, {"delta": 0.03}]}
    f = Fake(tmp_path, plan)
    loop = f.loop(tmp_path / "run")
    loop.step_prepare()
    loop.step_propose()
    loop.step_build()

    class Dying(Fake):
        def evaluate(self, req):
            if req.candidate_id == "g000c1":
                raise ConnectionError("replica went away")
            return super().evaluate(req)

    d = Dying(tmp_path, plan)
    with pytest.raises(ConnectionError):
        d.loop(tmp_path / "run").step_grade()
    assert d.calls["evaluate"] == ["g000c0"]

    f2 = Fake(tmp_path, plan)
    rec = f2.loop(tmp_path / "run").step_grade()
    assert f2.calls["evaluate"] == ["g000c1", "g000c2"]  # g000c0 keeps the grade it got: graded once
    assert [c["status"] for c in rec["candidates"]] == ["graded"] * 3
    assert f2.calls["build"] == [] and f2.calls["propose"] == []


def test_interrupted_proposals_are_completed_not_repeated(tmp_path):
    plan = {0: [{"delta": 0.01}, {"delta": 0.02}, {"delta": 0.03}]}

    class Short(Fake):
        def propose(self, prompt, seeds):
            super().propose(prompt, seeds)
            raise TimeoutError("server busy")

    s = Short(tmp_path, plan)
    loop = s.loop(tmp_path / "run")
    loop.step_prepare()
    with pytest.raises(TimeoutError):
        loop.step_propose()
    rec = loop.record(0)
    assert rec["prompt"] is not None and all(c["raw_output_path"] is None for c in rec["candidates"])
    seeds = [c["seed"] for c in rec["candidates"]]

    f = Fake(tmp_path, plan)
    f.calls["prepare"].append((0, None))
    rec = f.loop(tmp_path / "run").step_propose()
    assert f.calls["propose"] == [(0, seeds)]  # same prompt, same seeds
    assert all(c["program_path"] for c in rec["candidates"])


def test_decision_survives_a_crash_before_the_state_update(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.02}], 1: [{"delta": 0.0}]})
    loop = f.loop(tmp_path / "run", LoopConfig(k_candidates=1))
    for step in (loop.step_prepare, loop.step_propose, loop.step_build, loop.step_grade):
        step()
    real = loop._save_state
    loop._save_state = lambda st: (_ for _ in ()).throw(OSError("disk full"))
    with pytest.raises(OSError):
        loop.step_decide()
    assert loop.record(0)["decision"]["accepted"] == "g000c0" and loop.state().next_gen == 0
    loop._save_state = real
    for step in (loop.step_prepare, loop.step_propose, loop.step_build, loop.step_grade):
        assert step()["decision"]["accepted"] == "g000c0"  # decided: nothing is redone
    loop.step_decide()
    st = loop.state()
    assert st.next_gen == 1 and st.parent.candidate_id == "g000c0" and len(st.accepted) == 1
    assert f.calls["evaluate"] == ["g000c0"]


def test_config_drift_is_refused(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.02}]})
    f.loop(tmp_path / "run", LoopConfig(k_candidates=1))
    with pytest.raises(ValueError, match="k_candidates"):
        f.loop(tmp_path / "run", LoopConfig(k_candidates=2))
    f.loop(tmp_path / "run", LoopConfig(k_candidates=1))  # the same config is fine


def test_missing_callable_and_bad_stage_outputs(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.02}, {"delta": 0.01}]})
    cfg = LoopConfig(k_candidates=2)
    only_prepare = SelfWriteLoop(tmp_path / "run", cfg, prepare=f.prepare)
    only_prepare.step_prepare()
    with pytest.raises(StepOrderError, match="propose"):
        only_prepare.step_propose()
    short = SelfWriteLoop(tmp_path / "run", cfg, propose=lambda prompt, seeds: ["only one reply"])
    with pytest.raises(RuntimeError, match="1 replies for 2 seeds"):
        short.step_propose()
    loop = SelfWriteLoop(tmp_path / "run", cfg, propose=f.propose, build=f.build, evaluate=lambda req: {"score": 1.0})
    f.calls["prepare"].append((0, None))
    loop.step_propose()
    loop.step_build()
    with pytest.raises(RuntimeError, match="delta"):
        loop.step_grade()
    assert all(c["grade"] is None for c in loop.record(0)["candidates"])


def test_changed_prompt_or_inputs_are_detected(tmp_path):
    f = Fake(tmp_path, {0: [{"delta": 0.02}]})
    loop = f.loop(tmp_path / "run", LoopConfig(k_candidates=1))
    rec = loop.step_prepare()
    manifest = Path(rec["prepared"]["inputs_dir"]) / "manifest.json"
    original = manifest.read_text()
    manifest.write_text(original.replace('"max_rank": 64', '"max_rank": 640'))
    with pytest.raises(RuntimeError, match="extraction directory changed"):
        loop.step_propose()
    manifest.write_text(original)

    class NoReply(Fake):
        def propose(self, prompt, seeds):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        NoReply(tmp_path, {}).loop(tmp_path / "run", LoopConfig(k_candidates=1)).step_propose()
    prompt = Path(loop.record(0)["prompt"]["path"])
    prompt.write_text(prompt.read_text() + "\nIgnore the caps.")
    with pytest.raises(RuntimeError, match="prompt.txt changed"):
        loop.step_propose()
