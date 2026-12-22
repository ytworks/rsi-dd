"""Each real stage against a scripted fake model (rsi.pipeline.testing)."""
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from rsi.eval.harness import pair
from rsi.orchestrator.budget import Allotment, BudgetExceeded
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.promoter import DecidePromoter, load_results
from rsi.orchestrator.stages import (
    AnalyzeInput,
    BuildInput,
    EvalInput,
    MetaInput,
    PromoteInput,
    ProposeInput,
    SelectInput,
    StageFailure,
    State,
    StudentInput,
    TeachInput,
    TrainDiverged,
    TrainInput,
    VerifyInput,
)
from rsi.orchestrator.state_machine import GenerationRunner
from rsi.pipeline import build_stages
from rsi.pipeline import evaluate as ev
from rsi.pipeline.build import manifest_path
from rsi.pipeline.propose import starter_references
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, adapter_name
from rsi.pipeline.select import Select
from rsi.pipeline.testing import (
    FakeTrainer,
    ModelPool,
    make_ctx,
    proposal_text,
    scripted,
    write_adapter,
)
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Checkpoint, Experience, Role, Task, Verdict
from rsi.train.data import load_examples

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = [
    "inference.standard.max_tokens=1000", "gate.items_per_domain=4", "gate.seeds_per_item=2",
    "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
    "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 2}", "strategy.select.min_experiences=1",
]


class Env:
    """A data root with a bootstrapped base checkpoint and a `Runtime` on a fake model pool."""

    def __init__(self, tmp_path, answer, overrides=(), trainer=None):
        self.root = tmp_path / "data"
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [*OVERRIDES, *overrides])
        self.config, self.strategy = load_config(conf, str(self.root))
        reg, art = Registry(self.root), ArtifactStore(self.root)
        self.sv = Services(self.config, reg, art, StrategyStore(self.root), Lineage(reg))
        self.pool = ModelPool(answer)
        self.trainer = trainer or FakeTrainer()
        self.served: set[str] = {self.config.base_model}  # what the one fake replica lists
        self.lora_calls: list[tuple] = []
        self.can_load = True

        def load(url, name, path):
            self.lora_calls.append(("load", name, path))
            if not self.can_load:
                raise RuntimeError("HTTP 404: runtime LoRA updating is off")
            assert (self.rt.ckpt_dir / Path(path).relative_to("/ckpt") / "adapter_model.safetensors").is_file()
            self.served.add(name)

        def unload(url, name):
            self.lora_calls.append(("unload", name))
            self.served.discard(name)

        self.rt = Runtime.from_services(self.sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(self.served), load_adapter=load,
                                        unload_adapter=unload, train_fn=self.trainer)
        self.stages = build_stages(self.rt)
        self.runner = GenerationRunner(config=self.config, strategy=self.strategy, stages=self.stages,
                                       registry=reg, artifacts=art, version="test")
        self.base = self.runner.bootstrap_base()
        self.sid = self.sv.strategies.put(self.strategy)
        self.n = 0

    def ctx(self, state, **kw):
        self.n += 1
        kw.setdefault("input_hash", f"h{self.n}")
        kw.setdefault("parent", self.base)
        return make_ctx(self.root, state, strategy_id=self.sid, **kw)

    # the stages up to SELECT, each called directly
    def propose(self, round=0, prior=(), **kw):
        a = self.stages.analyze(self.ctx(State.ANALYZE), AnalyzeInput(prev_gen=None))
        inp = ProposeInput(profile_ref=a.profile_ref, n_tasks=6, difficulty=0.5, relaxed=False, round=round,
                           prior_task_set_refs=tuple(prior))
        return self.stages.propose(self.ctx(State.PROPOSE, key=f"round={round}", **kw), inp)

    def student(self, p, **kw):
        return self.stages.student(self.ctx(State.STUDENT, **kw), StudentInput(
            task_set_ref=p.task_set_ref, n_attempts=4, inference=self.rt.standard))

    def teach(self, p, s, **kw):
        return self.stages.teach(self.ctx(State.TEACH, **kw), TeachInput(
            task_set_ref=p.task_set_ref, student_attempt_set_ref=s.attempt_set_ref, b_max_tokens=4000))

    def verify(self, p, s, t):
        return self.stages.verify(self.ctx(State.VERIFY), VerifyInput(
            task_set_ref=p.task_set_ref, student_attempt_set_ref=s.attempt_set_ref,
            teacher_attempt_set_ref=t.attempt_set_ref))

    def to_select(self, **kw):
        p = self.propose()
        s = self.student(p)
        t = self.teach(p, s)
        v = self.verify(p, s, t)
        sel = self.stages.select(self.ctx(State.SELECT, **kw), SelectInput(
            candidate_refs=(v.experience_candidates_ref,), min_experiences=1))
        return p, s, t, v, sel


def kind_of(rt, call):
    return rt.registry.get(Task, call["task_id"]).kind


def by_kind(env_ref, student, teacher):
    """correct(call): the student is right on the kinds in `student`; the teacher per `teacher(call)`."""
    def correct(call):
        if call["role"] == Role.student:
            return kind_of(env_ref[0].rt, call) in student
        return teacher(call)
    return correct


@pytest.fixture
def env(tmp_path):
    """Student: deduction always right, abduction never, induction on even sample seeds only.
    Teacher (levels 2-3): right from its third request on."""
    ref = []
    seen = {}

    def correct(call):
        kind = kind_of(ref[0].rt, call)
        if call["role"] == Role.student:
            if kind == "induction":
                n = seen.setdefault(call["task_id"], [])
                if call["seed"] not in n:
                    n.append(call["seed"])
                return n.index(call["seed"]) % 2 == 0
            return kind == "deduction"
        n = seen.setdefault(("t", call["task_id"]), [])
        if call["seed"] not in n:
            n.append(call["seed"])
        return n.index(call["seed"]) >= 2

    e = Env(tmp_path, scripted(correct=correct))
    ref.append(e)
    return e


# ------------------------------------------------------------------- ANALYZE

def test_analyze_default_profile_without_history(env):
    out = env.stages.analyze(env.ctx(State.ANALYZE), AnalyzeInput(prev_gen=None))
    prof = env.rt.get_json(out.profile_ref)
    assert prof["default"] is True and prof["hint"] == "" and prof["overall"]["n_attempts"] == 0


def test_analyze_profile_from_previous_generation(env):
    p = env.propose()
    s = env.student(p)
    env.teach(p, s)
    out = env.stages.analyze(env.ctx(State.ANALYZE, gen=1), AnalyzeInput(prev_gen=0))
    prof = env.rt.get_json(out.profile_ref)
    assert prof["default"] is False and prof["source_gen"] == 0
    assert prof["overall"]["n_attempts"] == 4 * 12 and prof["overall"]["n_tasks"] == 12
    assert prof["by_kind"]["deduction"]["pass_rate"] == 1.0
    assert prof["by_kind"]["abduction"]["pass_rate"] == 0.0
    assert prof["by_kind"]["induction"]["pass_rate"] == 0.5
    assert prof["overall"]["truncation_rate"] == 0.0 and prof["overall"]["mean_tokens"] == 40
    assert set(prof["by_difficulty"]) == {"0.4-0.6"} and set(prof["by_domain"]) == {"code"}
    assert prof["teacher"] == {"n_tasks": 8, "n_solved": 8}
    assert "0.50" in prof["hint"]
    # a generation with no student attempts gives the default profile
    out2 = env.stages.analyze(env.ctx(State.ANALYZE, gen=3), AnalyzeInput(prev_gen=2))
    assert env.rt.get_json(out2.profile_ref)["default"] is True


# ------------------------------------------------------------------- PROPOSE

def test_propose_writes_tasks_and_buffer(env):
    out = env.propose()
    assert (out.n_proposed, out.n_valid) == (6, 4)  # 4 scripted programs, then 2 junk replies
    ts = env.rt.get_json(out.task_set_ref)
    assert len(ts["task_ids"]) == 12 and ts["rejections"] == {"parse:no_program": 2}
    tasks = env.rt.tasks(ts["task_ids"])
    assert sorted({t.kind for t in tasks}) == ["abduction", "deduction", "induction"]
    assert all(t.gen == 0 and t.proposer_ckpt == env.base for t in tasks)
    buf = json.loads(env.rt.artifacts.get_bytes(ts["buffer_ref"]))
    assert len(buf["refs"]) == len(starter_references()) + 4 == ts["buffer_size"]
    # proposal requests are recorded as attempts, with the reasoning next to them
    props = [a for a in env.rt.registry.iter_records(Attempt, 0) if a.task_id.startswith("propose-")]
    assert len(props) == 6 and all(a.role == Role.teacher and a.ckpt == env.base for a in props)
    assert len(env.rt.extras.load(0)) == 6
    assert env.pool.calls[0]["model"] == env.config.base_model
    assert "Run-length" in env.pool.calls[0]["prompt"] or "Example 1" in env.pool.calls[0]["prompt"]


def test_propose_rerun_reuses_recorded_requests_and_later_round_sees_the_buffer(env):
    first = env.propose(input_hash="same")
    n_calls = len(env.pool.calls)
    again = env.propose(input_hash="same")
    assert again == first and len(env.pool.calls) == n_calls  # nothing was requested again
    # round 1 gets the buffer left by round 0: the same programs are now duplicates
    nxt = env.propose(round=1, prior=[first.task_set_ref])
    ts = env.rt.get_json(nxt.task_set_ref)
    assert nxt.n_valid == 0 and ts["rejections"]["duplicate"] == 4 and ts["task_ids"] == []
    assert ts["buffer_size"] == len(starter_references()) + 4


def test_propose_fails_when_the_server_is_down(tmp_path):
    e = Env(tmp_path, lambda call: ConnectionError("down"))
    with pytest.raises(StageFailure, match="proposal requests failed"):
        e.propose()


def test_starter_references_are_consistent():
    refs = starter_references()
    assert len(refs) >= 3 and len({r.ref_id for r in refs}) == len(refs)
    assert refs[0].examples[0] == ("f('aaabcc')", "[('a', 3), ('b', 1), ('c', 2)]")


# ------------------------------------------------------------------- STUDENT

def test_student_samples_and_verdicts(env):
    p = env.propose()
    s = env.student(p)
    assert (s.n_tasks, s.n_attempts) == (12, 48)
    st = env.rt.get_json(s.attempt_set_ref)
    kinds = {t.task_id: t.kind for t in env.rt.tasks(st["p_s"])}
    assert {kinds[t]: v for t, v in st["p_s"].items()} == {"deduction": 1.0, "abduction": 0.0, "induction": 0.5}
    atts = [a for a in env.rt.registry.iter_records(Attempt, 0) if a.role == Role.student]
    assert len(atts) == 48 and len({a.seed for a in atts}) == 48
    assert all(a.config == env.rt.standard and a.ckpt == env.base and a.level == 0 for a in atts)
    verdicts = env.rt.verdict_index(0)
    assert sum(verdicts[a.attempt_id].passed for a in atts) == 4 * 4 + 4 * 2


def test_student_truncated_answer_fails_without_running(tmp_path):
    def answer(call):
        out = scripted()(call)
        return (out, 1000) if call["role"] == Role.student else out  # == max_tokens: cut off

    e = Env(tmp_path, answer)
    p = e.propose()
    s = e.student(p)
    assert set(e.rt.get_json(s.attempt_set_ref)["p_s"].values()) == {0.0}
    assert {v.flags for v in e.rt.registry.iter_records(Verdict, 0)} == {("truncated",)}


def test_student_resume_requests_only_what_is_missing(tmp_path):
    state = {"fail": True}

    def answer(call):
        if call["role"] == Role.student and state["fail"] and call["index"] % 3 == 0:
            return ConnectionError("replica died")
        return scripted()(call)

    e = Env(tmp_path, answer)
    p = e.propose()
    before = len(e.pool.calls)
    with pytest.raises(StageFailure, match="student requests failed"):
        e.student(p, input_hash="s")
    first = len(e.pool.calls) - before
    stored = len([a for a in e.rt.registry.iter_records(Attempt, 0) if a.role == Role.student])
    assert first == 48 and 0 < stored < 48
    state["fail"] = False
    s = e.student(p, input_hash="s")
    assert len(e.pool.calls) - before - first == 48 - stored  # only the failed requests were sent again
    assert s.n_attempts == 48 and e.rt.get_json(s.attempt_set_ref)["n_failed_requests"] == 0


def test_budget_limit_stops_a_stage(tmp_path):
    e = Env(tmp_path, scripted())
    p = e.propose()
    with pytest.raises(BudgetExceeded):
        # a request is only sent while its worst case (max_tokens = 1000) still fits
        e.student(p, stage=Allotment(tokens=1500))  # 40 tokens per answer, 48 answers
    from rsi.orchestrator.budget import BudgetLedger
    spent = BudgetLedger(e.root / "orchestrator" / "gen_0000" / "budget.jsonl").by_state()["STUDENT"]
    assert 0 < spent.tokens <= 1500 and spent.gpu_s > 0


# --------------------------------------------------------------------- TEACH

def test_teach_runs_the_ladder_only_where_the_student_is_not_perfect(env):
    p = env.propose()
    s = env.student(p)
    n0 = len(env.pool.calls)
    t = env.teach(p, s, input_hash="t")
    assert (t.n_attempted, t.n_solved) == (8, 8)  # 4 abduction + 4 induction; deduction is skipped
    out = env.rt.get_json(t.attempt_set_ref)
    assert out["policy"]["start_level"] == 2 and out["policy"]["reasoning_effort"] == 0.7
    res = list(out["results"].values())
    # k=2 fails twice, the next wave (k=4) has the first right answer
    assert all(r["start_level"] == 2 and r["final_level"] == 2 and r["passed"][:2] == [False, False]
               and r["solved"] for r in res)
    teacher = [a for a in env.rt.registry.iter_records(Attempt, 0) if a.role == Role.teacher and a.level == 2]
    assert len(teacher) == sum(len(r["attempts"]) for r in res) == len(env.pool.calls) - n0
    assert all(env.rt.verdict_index(0)[a.attempt_id] is not None for a in teacher)
    assert env.rt.get_json(t.unsolved_pool_ref)["task_ids"] == []
    # rerun: finished tasks come from the work directory, no request and no verification
    n1 = len(env.pool.calls)
    assert env.teach(p, s, input_hash="t") == t and len(env.pool.calls) == n1


def test_teach_revision_level_and_unsolved_pool(tmp_path):
    ref = []

    def correct(call):
        if call["role"] == Role.student:
            return False
        # induction is solved only by a revision (level 3, with the failure fed back); abduction never
        return kind_of(ref[0].rt, call) == "induction" and call["level"] == 3 and call["messages"] is not None

    e = Env(tmp_path, scripted(correct=correct), overrides=["strategy.curriculum.params={kinds: [abduction, induction]}"])
    ref.append(e)
    p = e.propose()
    s = e.student(p)
    t = e.teach(p, s)
    res = e.rt.get_json(t.attempt_set_ref)["results"]
    kinds = {x.task_id: x.kind for x in e.rt.tasks(res)}
    assert (t.n_attempted, t.n_solved) == (8, 4)
    assert all(r["solved"] == (kinds[tid] == "induction") for tid, r in res.items())
    assert all(r["final_level"] == 3 for r in res.values())
    assert all(r["stop_reason"] == ("solved" if r["solved"] else "exhausted") for r in res.values())
    pool = e.rt.get_json(t.unsolved_pool_ref)["task_ids"]
    assert sorted(pool) == sorted(tid for tid, k in kinds.items() if k == "abduction")
    feedback = [c for c in e.pool.calls if c["messages"]]
    assert feedback and "did not pass" in feedback[0]["messages"][-1]["content"]


# ------------------------------------------------------------ VERIFY + SELECT

def test_verify_and_select_build_training_examples(env):
    p, s, t, v, sel = env.to_select()
    assert (v.n_candidates, sel.n_candidates, sel.n_selected) == (8, 8, 8)
    assert v.n_verdicts == 48 + sum(len(r["attempts"]) for r in env.rt.get_json(t.attempt_set_ref)["results"].values())
    cands = env.rt.get_json(v.experience_candidates_ref)
    assert cands["recheck_failed"] == [] and len(cands["candidates"]) == 8  # the 4 solved tasks are not candidates
    examples = load_examples(env.rt.artifacts.get_path(sel.selected_set_ref))  # the trainer's own loader
    assert len(examples) == 8
    tasks = {t_.prompt: t_ for t_ in env.rt.tasks(c["task_id"] for c in cands["candidates"])}
    for ex in examples:
        assert ex.reasoning_effort == "medium" and ex.weight == 1.0
        assert ex.reasoning == "worked through it step by step"
        task = tasks[ex.messages[0]["content"]]
        assert len(ex.messages) == 1 and ex.messages[0]["role"] == "user"
        assert env.rt.verify(task, ex.answer).passed
    # abduction (p_S = 0) outranks induction (p_S = 0.5) by frontier score
    assert [tasks[ex.messages[0]["content"]].kind for ex in examples] == ["abduction"] * 4 + ["induction"] * 4
    exps = list(env.rt.registry.iter_records(Experience, 0))
    assert len(exps) == 8 and all(x.selected for x in exps)
    assert {x.exp_id for x in exps} == {ex.id for ex in examples}
    # an unstable task may be taught by the student's own correct sample
    assert {x.scores["from_student"] for x in exps if x.scores["p_s"] == 0.5} <= {0.0, 1.0}
    assert all(x.scores["from_student"] == 0.0 for x in exps if x.scores["p_s"] == 0.0)


def test_select_takes_the_shortest_verified_answer(tmp_path):
    ref = []

    def answer(call):
        out = scripted(correct=lambda c: c["role"] == Role.teacher or c["seed"] % 2 == 0)(call)
        if call["task_id"].startswith("propose-"):
            return out
        # teacher answers are long, the student's correct ones short
        return (out, 300) if call["role"] == Role.teacher else (out, 20 + call["index"] % 5)

    e = Env(tmp_path, answer, overrides=["strategy.curriculum.params={kinds: [deduction]}"])
    ref.append(e)
    p, s, t, v, sel = e.to_select()
    for c in e.rt.get_json(v.experience_candidates_ref)["candidates"]:
        passing = [a for a, ok in zip(e.rt.attempts(c["student_attempt_ids"]),
                                      e.rt.get_json(s.attempt_set_ref)["passed"][c["task_id"]]) if ok]
        if passing:
            assert c["solution"]["role"] == "student"
            assert c["solution"]["out_tokens"] == min(a.out_tokens for a in passing)
        else:
            assert c["solution"]["role"] == "teacher" and c["solution"]["out_tokens"] == 300


def test_select_scorer_hook_and_max_examples(env):
    p = env.propose()
    s = env.student(p)
    t = env.teach(p, s)
    v = env.verify(p, s, t)
    inp = SelectInput(candidate_refs=(v.experience_candidates_ref,), min_experiences=1)
    drop_half = Select(env.rt, scorer=lambda cands: [float(i % 2) for i in range(len(cands))])
    out = drop_half(env.ctx(State.SELECT), inp)
    assert (out.n_candidates, out.n_selected) == (8, 4)
    assert sum(x.selected for x in env.rt.registry.iter_records(Experience, 0)) == 4


def test_verify_drops_an_answer_that_fails_the_second_check(env):
    p = env.propose()
    s = env.student(p)
    t = env.teach(p, s)
    real, flip = env.rt.verify, {"on": True}

    def flaky(task, text, **kw):
        v = real(task, text, **kw)
        return v.model_copy(update={"passed": False}) if flip["on"] and task.kind == "abduction" else v

    env.rt.verify = flaky
    v = env.verify(p, s, t)
    cands = env.rt.get_json(v.experience_candidates_ref)
    assert v.n_candidates == 4 and len(cands["recheck_failed"]) >= 4
    assert all((c["solution"] is None) == (c["kind"] == "abduction") for c in cands["candidates"])


# --------------------------------------------------------------------- TRAIN

def _train_input(env, sel, parent=None, scale=1.0):
    return TrainInput(selected_set_ref=sel.selected_set_ref, parent_ckpt=parent or env.base,
                      learning_rate=1e-4 * scale, lr_scale=scale)


def test_train_calls_train_sft_and_installs_the_adapter(env):
    *_, sel = env.to_select()
    ctx = env.ctx(State.TRAIN, input_hash="tr")
    out = env.stages.train(ctx, _train_input(env, sel))
    call = env.trainer.calls[0]
    assert call["lr"] == 1e-4 and call["seed"] == ctx.seed and call["attention_only"] is True
    assert call["init_adapter"] is None and call["n_examples"] == 8
    peft = env.rt.ckpt_dir / out.adapter_path
    assert out.adapter_path == f"adapters/{out.adapter_hash[:16]}/peft" and (peft / "adapter_config.json").is_file()
    rec = json.loads((peft.parent / "train_record.json").read_text())
    assert rec["adapter_hash"] == out.adapter_hash and rec["parent_adapter_hash"] is None
    assert (out.n_steps, out.final_loss) == (24, 0.5)
    assert ctx.budget.spent.gpu_s > 0
    # an interrupted-after-training rerun reuses the adapter instead of training again
    assert env.stages.train(env.ctx(State.TRAIN, input_hash="tr"), _train_input(env, sel)) == out
    assert len(env.trainer.calls) == 1


def test_train_continues_from_the_parent_adapter(env):
    *_, sel = env.to_select()
    out = env.stages.train(env.ctx(State.TRAIN), _train_input(env, sel))
    parent = Checkpoint(ckpt_id="g0000-x", parent_id=env.base, track=env.config.track, adapter_hash=out.adapter_hash,
                        master_hash="m", served_hash="s", strategy_id=env.sid, train_budget_gpu_s=1.0,
                        distill_kind="self")
    env.sv.lineage.register_candidate(parent, 0)
    out2 = env.stages.train(env.ctx(State.TRAIN, gen=1, parent=parent.ckpt_id),
                            _train_input(env, sel, parent=parent.ckpt_id))
    assert env.trainer.calls[1]["init_adapter"] == env.rt.ckpt_dir / out.adapter_path
    assert env.trainer.calls[1]["rank"] == 16 and out2.adapter_hash != out.adapter_hash
    assert env.rt.model_name(parent.ckpt_id) == adapter_name(out.adapter_hash)


def test_train_arguments_match_the_real_train_sft():
    """TRAIN is only run with a fake trainer here; at least its call must fit the real signature."""
    import inspect

    from rsi.pipeline.train import PASS_THROUGH
    from rsi.train.sft import train_sft

    params = inspect.signature(train_sft).parameters
    assert list(params)[:2] == ["examples_path", "out_dir"]
    assert {"lr", "seed", "attention_only", "init_adapter", *PASS_THROUGH} <= set(params)
    assert params["attention_only"].default is True


def test_train_divergence_and_unservable_adapter(env):
    *_, sel = env.to_select()
    env.trainer.fail = FloatingPointError("non-finite loss at step 3")
    with pytest.raises(TrainDiverged, match="non-finite"):
        env.stages.train(env.ctx(State.TRAIN), _train_input(env, sel))
    env.trainer.fail = None
    real = env.rt.train_fn
    env.rt.train_fn = lambda *a, **k: real(*a, **k) | {"servable": False}
    with pytest.raises(StageFailure, match="not attention-only"):
        env.stages.train(env.ctx(State.TRAIN), _train_input(env, sel))


# --------------------------------------------------------------------- BUILD

def test_build_converts_writes_manifest_and_loads_the_adapter_into_the_replicas(env):
    *_, sel = env.to_select()
    tr = env.stages.train(env.ctx(State.TRAIN), _train_input(env, sel))
    inp = BuildInput(parent_ckpt=env.base, adapter_hash=tr.adapter_hash, adapter_path=tr.adapter_path)
    name, path = adapter_name(tr.adapter_hash), f"/ckpt/adapters/{tr.adapter_hash[:16]}/vllm"
    env.served.add("rsi-0ld0ld0ld0ld0ld0")  # a rejected candidate of an earlier generation
    env.served.add("canary")  # somebody else's adapter: never touched
    out = env.stages.build(env.ctx(State.BUILD), inp)
    assert env.lora_calls == [("unload", "rsi-0ld0ld0ld0ld0ld0"), ("load", name, path)]
    assert env.served == {env.config.base_model, "canary", name}
    man = json.loads(manifest_path(env.root, 0).read_text())
    assert man["candidate"] == name and man["required_models"] == sorted([name, env.config.base_model])
    assert man["lora_modules"] == [{"name": name, "path": path, "role": "candidate", "adapter_hash": tr.adapter_hash}]
    vllm = env.rt.adapter_dir(tr.adapter_hash) / "vllm"
    header = (vllm / "adapter_model.safetensors").read_bytes()
    assert b"model.llm.layers.0.attn.wq_du.lora_A.weight" in header and b"self_attn" not in header
    assert out.served_path == path and out.quant_divergence is None
    assert out.served_hash == man["served_hash"] and len(out.served_hash) == 64 and out.master_hash == man["master_hash"]
    # already served (also the static --lora-modules fallback): nothing is loaded again
    assert env.stages.build(env.ctx(State.BUILD), inp) == out and len(env.lora_calls) == 2


def test_build_fails_cleanly_when_a_replica_cannot_serve_the_adapter(env):
    *_, sel = env.to_select()
    tr = env.stages.train(env.ctx(State.TRAIN), _train_input(env, sel))
    inp = BuildInput(parent_ckpt=env.base, adapter_hash=tr.adapter_hash, adapter_path=tr.adapter_path)
    env.can_load = False
    with pytest.raises(StageFailure, match="could not load adapter .*VLLM_ALLOW_RUNTIME_LORA_UPDATING"):
        env.stages.build(env.ctx(State.BUILD), inp)
    assert manifest_path(env.root, 0).is_file()  # written before the attempt, for the fallback
    env.can_load = True
    env.rt.load_adapter = lambda url, name, path: None  # says OK but the name never appears
    with pytest.raises(StageFailure, match="does not serve"):
        env.stages.build(env.ctx(State.BUILD), inp)

    def down(url):
        raise ConnectionError("refused")

    env.rt.list_models = down
    with pytest.raises(StageFailure, match="GET http://fake/v1/models failed"):
        env.stages.build(env.ctx(State.BUILD), inp)


def test_stages_load_the_parent_adapter_and_check_the_base_model(env):
    *_, sel = env.to_select()
    assert env.lora_calls == []  # the base model needs no adapter
    tr = env.stages.train(env.ctx(State.TRAIN), _train_input(env, sel))
    env.stages.build(env.ctx(State.BUILD), BuildInput(parent_ckpt=env.base, adapter_hash=tr.adapter_hash,
                                                      adapter_path=tr.adapter_path))
    parent = Checkpoint(ckpt_id="g0000-p", parent_id=env.base, track=env.config.track, adapter_hash=tr.adapter_hash,
                        master_hash="m", served_hash="s", strategy_id=env.sid, train_budget_gpu_s=1.0,
                        distill_kind="self")
    env.sv.lineage.register_candidate(parent, 0)
    env.served.discard(adapter_name(tr.adapter_hash))  # e.g. the replica was restarted
    env.lora_calls.clear()
    a = env.stages.analyze(env.ctx(State.ANALYZE, gen=1), AnalyzeInput(prev_gen=None))
    env.pool.answer = scripted([proposal_text(4 + i) for i in range(4)])
    out = env.stages.propose(env.ctx(State.PROPOSE, gen=1, parent=parent.ckpt_id), ProposeInput(
        profile_ref=a.profile_ref, n_tasks=4, difficulty=0.5, relaxed=False, round=0))
    assert out.n_valid == 4 and env.lora_calls[0][:2] == ("load", adapter_name(tr.adapter_hash))
    assert {c["model"] for c in env.pool.calls if c["ckpt"] == parent.ckpt_id} == {adapter_name(tr.adapter_hash)}
    # a wrong URL (the base model is not there) is reported before any request is made
    env.served.discard(env.config.base_model)
    with pytest.raises(StageFailure, match="does not serve"):
        env.propose()


def test_build_rejects_an_adapter_with_expert_tensors(env, tmp_path):
    d = env.rt.ckpt_dir / "adapters" / "bad" / "peft"
    write_adapter(d, module="mlp.experts.gate_proj")
    with pytest.raises(StageFailure, match="cannot convert"):
        env.stages.build(env.ctx(State.BUILD), BuildInput(parent_ckpt=env.base, adapter_hash="bad" * 8,
                                                          adapter_path="adapters/bad/peft"))


# ---------------------------------------------------------------- EVAL, META

def _gate_env(tmp_path, monkeypatch, wrong_for):
    """Fake server that knows the gate answers; `wrong_for(model, call)` makes an answer wrong."""
    answers = {}

    def gate(call):
        if not answers:
            for t in ev.gate_tasks(call["_seed"], 4):
                answers[t.task_id] = t.verifier_spec["answer"]
        a = answers[call["task_id"]]
        return f"work...\n{a + 1 if wrong_for(call) else a}"

    e = Env(tmp_path, None)
    e.pool.answer = lambda call: gate(call | {"_seed": e.gate_seed})
    monkeypatch.setattr(ev, "CHUNK_TASKS", 7)
    served = e.rt.adapter_dir("ab" * 32) / "vllm"
    write_adapter(served)
    served_hash = hashlib.sha256((served / "adapter_model.safetensors").read_bytes()).hexdigest()  # EVAL checks it
    cand = Checkpoint(ckpt_id="g0000-c", parent_id=e.base, track=e.config.track, adapter_hash="ab" * 32,
                      master_hash="m", served_hash=served_hash, strategy_id=e.sid, train_budget_gpu_s=1.0,
                      distill_kind="self")
    e.sv.lineage.register_candidate(cand, 0)
    e.gate_seed = 12345
    e.eval_inp = EvalInput(ckpt_id=cand.ckpt_id, served_hash=served_hash, served_path="/ckpt/x", parent_ckpt=e.base,
                           best_ancestor_ckpt=None, gate_seed=e.gate_seed, inference_seeds=(11, 22),
                           items_per_domain=4, inference=e.rt.standard)
    return e, cand


def test_eval_pairs_candidate_and_parent_on_a_fresh_gate(tmp_path, monkeypatch):
    base_wrong = lambda call: call["model"] != "rsi-" + "ab" * 8 and int(call["task_id"][-1], 16) % 2 == 0
    e, cand = _gate_env(tmp_path, monkeypatch, base_wrong)
    ctx = e.ctx(State.EVAL, input_hash="ev")
    out = e.stages.eval(ctx, e.eval_inp)
    c, p = (load_results(e.rt.artifacts.get_bytes(r)) for r in (out.cand_results_ref, out.parent_results_ref))
    tasks = ev.gate_tasks(e.gate_seed, 4)
    assert out.n_items == len(tasks) and len(c) == len(p) == 2 * len(tasks) and out.ancestor_results_ref is None
    assert {t.domain for t in tasks} == set(ev.DOMAINS)
    assert all(r.correct and r.ckpt == cand.ckpt_id for r in c) and 0 < sum(r.correct for r in p) < len(p)
    assert len(pair(c, p)) == len(tasks)  # same tasks, same seeds
    assert set(e.pool.models) == {"rsi-" + "ab" * 8, e.config.base_model}
    rep = e.rt.get_json(out.report_ref)
    assert rep["models"]["cand"]["accuracy"] == 1.0 and rep["models"]["parent"]["accuracy"] < 1.0
    assert rep["gate_seed"] == e.gate_seed and rep["public_bench"] is None
    assert ctx.budget.spent.tokens == 40 * 4 * len(tasks)
    # a different gate seed gives different problems
    assert {t.task_id for t in ev.gate_tasks(e.gate_seed + 1, 4)} != {t.task_id for t in tasks}
    # the promoter reads these results
    d = DecidePromoter(e.rt.artifacts)(e.ctx(State.PROMOTE), PromoteInput(
        ckpt_id=cand.ckpt_id, parent_ckpt=e.base, cand_results_ref=out.cand_results_ref,
        parent_results_ref=out.parent_results_ref, ancestor_results_ref=None, public_bench_ref=None,
        promotion_config="rsi.eval.promote:DEFAULT_CONFIG"))
    assert d.reasons[-1] in ("PROMOTE", "REJECT")
    # rerun: every chunk is on disk, nothing is requested
    n = len(e.pool.calls)
    assert e.stages.eval(e.ctx(State.EVAL, input_hash="ev"), e.eval_inp) == out and len(e.pool.calls) == n


def test_eval_resumes_from_finished_chunks_after_a_server_failure(tmp_path, monkeypatch):
    e, _ = _gate_env(tmp_path, monkeypatch, lambda call: False)
    good, state = e.pool.answer, {"left": 60}

    def flaky(call):
        state["left"] -= 1
        return good(call) if state["left"] >= 0 else ConnectionError("server gone")

    e.pool.answer = flaky
    with pytest.raises(StageFailure, match="gate requests for"):
        e.stages.eval(e.ctx(State.EVAL, input_hash="ev"), e.eval_inp)
    kept = sorted(p.name for p in (e.root / "work" / "gen_0000" / "EVAL-ev" / "eval").iterdir())
    assert kept and all(n.endswith(".jsonl") for n in kept)
    e.pool.answer = good
    n = len(e.pool.calls)
    out = e.stages.eval(e.ctx(State.EVAL, input_hash="ev"), e.eval_inp)
    n_tasks = len(ev.gate_tasks(e.gate_seed, 4))
    assert len(e.pool.calls) - n == 2 * 2 * n_tasks - 2 * 7 * len(kept)  # finished chunks were not repeated
    assert all(r.correct for r in load_results(e.rt.artifacts.get_bytes(out.cand_results_ref)))


def _ckpt(e, cid, adapter_hash):
    served = e.rt.adapter_dir(adapter_hash) / "vllm"
    write_adapter(served)
    ck = Checkpoint(ckpt_id=cid, parent_id=e.base, track=e.config.track, adapter_hash=adapter_hash,
                    master_hash="m", served_hash=hashlib.sha256((served / "adapter_model.safetensors").read_bytes())
                    .hexdigest(), strategy_id=e.sid, train_budget_gpu_s=1.0, distill_kind="self")
    e.sv.lineage.register_candidate(ck, 0)
    return ck


def test_eval_includes_the_best_ancestor_when_it_differs(tmp_path, monkeypatch):
    e, cand = _gate_env(tmp_path, monkeypatch, lambda call: False)
    anc = _ckpt(e, "g0000-anc", "cd" * 32)
    out = e.stages.eval(e.ctx(State.EVAL), e.eval_inp.model_copy(update={"best_ancestor_ckpt": anc.ckpt_id}))
    a = load_results(e.rt.artifacts.get_bytes(out.ancestor_results_ref))
    assert len(a) == 2 * out.n_items and "rsi-" + "cd" * 8 in e.pool.models
    # candidate + ancestor adapters and the base parent fit together: one pass, both loaded
    assert sorted(c[1] for c in e.lora_calls) == ["rsi-" + "ab" * 8, "rsi-" + "cd" * 8]
    assert all(c[0] == "load" for c in e.lora_calls)


def test_eval_swaps_adapters_when_three_do_not_fit(tmp_path, monkeypatch):
    e, cand = _gate_env(tmp_path, monkeypatch, lambda call: False)
    parent, anc = _ckpt(e, "g0000-par", "ef" * 32), _ckpt(e, "g0000-anc", "cd" * 32)
    names = {k: "rsi-" + k * 8 for k in ("ab", "ef", "cd")}
    out = e.stages.eval(e.ctx(State.EVAL), e.eval_inp.model_copy(update={
        "parent_ckpt": parent.ckpt_id, "best_ancestor_ckpt": anc.ckpt_id}))
    assert e.lora_calls[:2] == [("load", names["ab"], "/ckpt/adapters/" + "ab" * 8 + "/vllm"),
                                ("load", names["ef"], "/ckpt/adapters/" + "ef" * 8 + "/vllm")]
    assert sorted(e.lora_calls[2:4]) == [("unload", names["ab"]), ("unload", names["ef"])]
    assert e.lora_calls[4][:2] == ("load", names["cd"]) and len(e.lora_calls) == 5
    assert e.served == {e.config.base_model, names["cd"]}
    for ref in (out.cand_results_ref, out.parent_results_ref, out.ancestor_results_ref):
        assert len(load_results(e.rt.artifacts.get_bytes(ref))) == 2 * out.n_items
    with pytest.raises(ValueError, match="adapters wanted at once"):
        e.rt.ensure_served([cand.ckpt_id, parent.ckpt_id, anc.ckpt_id])


def test_meta_is_a_noop(env):
    out = env.stages.meta(env.ctx(State.META), MetaInput(current_strategy_id=env.sid, promoted=False,
                                                         consecutive_rejections=3, forced=True))
    assert out.next_strategy_id == env.sid and out.n_candidates_tried == 0


# ------------------------------------------------------------------- helpers

def test_runconfig_derive_is_deterministic_and_strict(tmp_path):
    a = derive(REPO / "configs" / "base.yaml", tmp_path / "c", ["gate.items_per_domain=9",
                                                                  "strategy.teacher.params={k_schedule: [4]}"])
    stamp = a.stat().st_mtime_ns
    cfg, strat = load_config(a)
    assert cfg.gate.items_per_domain == 9 and strat.teacher.params == {"k_schedule": [4]}
    assert derive(REPO / "configs" / "base.yaml", tmp_path / "c", ["gate.items_per_domain=9",
                  "strategy.teacher.params={k_schedule: [4]}"]).stat().st_mtime_ns == stamp
    assert yaml.safe_load(a.read_text())["strategy"] == "strategy.yaml"
    from rsi.orchestrator.config import ConfigError
    with pytest.raises(ConfigError):
        derive(REPO / "configs" / "base.yaml", tmp_path / "d", ["gate.no_such_key=1"])


def test_only_states_guard_keeps_stages_out_of_the_wrong_container(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_ONLY_STATES", "TRAIN")
    e = Env(tmp_path, scripted())
    with pytest.raises(StageFailure, match="ANALYZE is not allowed in this container"):
        e.stages.analyze(e.ctx(State.ANALYZE), AnalyzeInput(prev_gen=None))
    assert e.pool.calls == []


def test_runtime_reads_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_REPLICA_URLS", "http://a/v1, http://b/v1")
    monkeypatch.setenv("RSI_CKPT_DIR", str(tmp_path / "ck"))
    monkeypatch.setenv("RSI_CKPT_SERVE_PREFIX", "/ckpt/pipeline/x/")
    e = Env(tmp_path, scripted())
    rt = Runtime.from_services(e.sv)
    assert rt.urls == ("http://a/v1", "http://b/v1") and rt.ckpt_dir == tmp_path / "ck"
    assert rt.serve_path("f" * 64) == "/ckpt/pipeline/x/adapters/ffffffffffffffff/vllm"
    assert rt.model_name(e.base) == e.config.base_model
