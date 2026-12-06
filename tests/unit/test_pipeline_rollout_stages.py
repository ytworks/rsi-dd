"""The rollout stages beyond one AZR generation: several task families, role checkpoints, the
state ANALYZE carries between generations, verifier probes and what SELECT leaves for TRAIN.
The model is the scripted fake of rsi.pipeline.testing; nothing here needs a server or a GPU."""
import asyncio
import json
from pathlib import Path

import pytest

from rsi.curriculum import azr_tasks as az
from rsi.curriculum import registry
from rsi.curriculum.proposer import proposal_kinds
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import (
    AnalyzeInput,
    ProposeInput,
    SelectInput,
    StageFailure,
    State,
    StudentInput,
    TeachInput,
    VerifyInput,
)
from rsi.orchestrator.state_machine import GenerationRunner, GenStatus, read_envelope
from rsi.pipeline import analyze as an
from rsi.pipeline import build_stages
from rsi.pipeline import select as sel_mod
from rsi.pipeline import verify as ver
from rsi.pipeline.propose import family_weights, split_calls
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, adapter_name
from rsi.pipeline.teach import ladder_policy
from rsi.pipeline.testing import (
    PROGRAMS,
    FakeTrainer,
    ModelPool,
    azr_answer,
    make_ctx,
    proposal_text,
    task_kind,
    write_adapter,
)
from rsi.serve.client import attempt_id_for
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Checkpoint, Experience, Role, Task, Verdict, content_hash, derive_seed
from rsi.teacher.cost_policy import CostPolicy
from rsi.train.data import load_examples

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = [
    "inference.standard.max_tokens=1000", "gate.items_per_domain=4", "gate.seeds_per_item=2",
    "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
    "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 2}", "strategy.select.min_experiences=1",
]
SUM_PROPOSALS = ("2 3", "10 20", "no numbers here", "7 8", "100 1", "5 5")


# ---------------------------------------------------------------- a second task family

class SumFamily:
    """A tiny family with the interface of rsi.curriculum.registry: "What is a + b?"."""
    name, domain, kinds = "sums", "arith", ("sum",)

    def __init__(self, lax: bool = False):
        self.lax = lax
        self.propose_calls: list[dict] = []

    async def propose(self, client, n_calls, *, gen, ckpt, seed, difficulty, state_dir, inference,
                      capability_hint=""):
        self.propose_calls.append(dict(n_calls=n_calls, gen=gen, ckpt=ckpt, seed=seed, difficulty=difficulty,
                                       state_dir=state_dir, capability_hint=capability_hint))
        tasks, records = [], []
        for i in range(n_calls):
            att = await client.complete(
                task_id=f"propose-sums-g{gen}-s{seed}-{i}", prompt=f"Name two integers (difficulty {difficulty:.2f}).",
                config=inference, seed=derive_seed(seed, "sums", i), role=Role.teacher, level=0, ckpt=ckpt)
            parts = att.text.split()
            ok = len(parts) == 2 and all(p.isdigit() for p in parts)
            ids = []
            if ok:
                a, b = int(parts[0]), int(parts[1])
                task = Task(task_id="sum-" + content_hash([a, b]), gen=gen, domain=self.domain, kind="sum",
                            prompt=f"What is {a} + {b}? Answer with the number only.",
                            verifier_spec={"type": "sum", "answer": a + b}, proposer_ckpt=ckpt, seed=att.seed,
                            novelty=1.0, est_difficulty=difficulty)
                tasks.append(task)
                ids = [task.task_id]
            records.append({"family": self.name, "index": i, "status": "accepted" if ok else "parse:no_numbers",
                            "attempt_id": att.attempt_id, "out_tokens": att.out_tokens, "program_hash": None,
                            "redundancy": 0.0, "task_ids": ids, "flags": []})
        rejections = {"parse:no_numbers": sum(r["status"] != "accepted" for r in records)}
        return registry.FamilyBatch(tasks, records, {k: v for k, v in rejections.items() if v}, n_calls)

    async def attempt(self, client, task, *, config, seed, ckpt, role=Role.student, level=0, messages=None):
        return await client.complete(task_id=task.task_id, prompt=task.prompt, config=config, seed=seed, role=role,
                                     level=level, ckpt=ckpt, messages=messages)

    def verify(self, task, attempt_text, *, attempt_id=""):
        text = attempt_text.strip()
        if self.lax:
            passed, flags = any(ch.isdigit() for ch in text), ("wrong_answer",)
        else:
            passed = text == str(task.verifier_spec["answer"])
            flags = ("wrong_answer",) if text.lstrip("-").isdigit() else ("parse_error",)
        return Verdict(attempt_id=attempt_id, passed=passed, verifier_id="sums", verifier_version="1",
                       evidence_hash=content_hash([task.task_id, text]), flags=() if passed else flags)

    def feedback(self, verdict):
        return "SUMS FEEDBACK: add the two numbers again."


class ToolSums(SumFamily):
    """Answers in two requests and returns one composed attempt (as a tool loop would); its
    verdict depends on the trace of the calls as well."""

    def __init__(self):
        super().__init__()
        self.traces: list[tuple] = []

    def verify(self, task, attempt_text, *, attempt_id="", tool_calls=None):
        self.traces.append(tuple(tool_calls or ()))
        v = super().verify(task, attempt_text, attempt_id=attempt_id)
        bad = any(c.get("status") == "rejected" for c in tool_calls or ())
        return v.model_copy(update={"passed": False, "flags": ("tool_call_rejected",)}) if bad else v

    async def attempt(self, client, task, *, config, seed, ckpt, role=Role.student, level=0, messages=None):
        turns = [await client.complete(task_id=f"{task.task_id}#turn{k}", prompt=task.prompt, config=config,
                                       seed=seed, role=role, level=level, ckpt=ckpt) for k in range(2)]
        return Attempt(
            attempt_id=attempt_id_for(task_id=task.task_id, ckpt=ckpt, role=role, config=config, level=level, seed=seed),
            task_id=task.task_id, ckpt=ckpt, role=role, config=config, level=level, text=turns[-1].text,
            tool_calls=({"name": "add"},), n_api_calls=2, out_tokens=sum(t.out_tokens for t in turns),
            wall_s=1.0, gpu_s=0.5, seed=seed)


@pytest.fixture
def sums(monkeypatch):
    def install(family=None):
        family = family or SumFamily()
        monkeypatch.setitem(registry.FAMILIES, family.name, family)
        monkeypatch.setitem(registry._BY_KIND, "sum", family.name)
        return family
    return install


# ---------------------------------------------------------------- the fake model

def sum_answer(prompt: str, correct: bool) -> str:
    a, b = (int(x) for x in prompt.split("?")[0].replace("What is", "").split("+"))
    return str(a + b if correct else a + b + 1)


def model(correct=lambda call: True, sum_proposals=SUM_PROPOSALS):
    """AZR proposals: generation g offers PROGRAMS[4g .. 4g+3], then junk. Sums proposals: `sum_proposals`.
    Answers are right or wrong per `correct(call)`."""
    def answer(call):
        tid = call["task_id"]
        if tid.startswith("propose-sums-"):
            return sum_proposals[int(tid.rsplit("-", 1)[1])]
        if tid.startswith("propose-g"):
            gen, i = int(tid.split("-")[1][1:]), int(tid.rsplit("-", 1)[1])
            return proposal_text(4 * gen + i) if i < 4 and 4 * gen + i < len(PROGRAMS) else "no idea"
        if call["prompt"].startswith("What is"):
            return sum_answer(call["prompt"], correct(call))
        if task_kind(call["prompt"]) != "other":
            return azr_answer(call["prompt"], correct(call))
        raise AssertionError(f"unexpected request {tid}")
    return answer


def kind_of(call) -> str:
    return "sum" if call["prompt"].startswith("What is") else task_kind(call["prompt"])


class Env:
    """A data root with a bootstrapped base checkpoint and a `Runtime` on a fake model pool."""

    def __init__(self, tmp_path, answer, overrides=()):
        self.root = tmp_path / "data"
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [*OVERRIDES, *overrides])
        self.config, self.strategy = load_config(conf, str(self.root))
        reg, art = Registry(self.root), ArtifactStore(self.root)
        self.sv = Services(self.config, reg, art, StrategyStore(self.root), Lineage(reg))
        self.pool = ModelPool(answer)
        self.served: set[str] = {self.config.base_model}
        self.loaded: list[str] = []

        def load(url, name, path):
            self.loaded.append(name)
            self.served.add(name)

        self.rt = Runtime.from_services(self.sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(self.served), load_adapter=load,
                                        unload_adapter=lambda url, name: self.served.discard(name),
                                        train_fn=FakeTrainer())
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

    def json(self, ref):
        return self.rt.get_json(ref)

    # the stages, each called directly
    def analyze(self, gen=0, prev=None):
        return self.stages.analyze(self.ctx(State.ANALYZE, gen=gen), AnalyzeInput(prev_gen=prev))

    def propose(self, gen=0, profile_ref=None, difficulty=0.5, relaxed=False, **kw):
        profile_ref = profile_ref or self.analyze(gen).profile_ref
        return self.stages.propose(self.ctx(State.PROPOSE, gen=gen, key="round=0", **kw), ProposeInput(
            profile_ref=profile_ref, n_tasks=6, difficulty=difficulty, relaxed=relaxed, round=0))

    def student(self, task_set_ref, **kw):
        return self.stages.student(self.ctx(State.STUDENT, **kw), StudentInput(
            task_set_ref=task_set_ref, n_attempts=4, inference=self.rt.standard))

    def teach(self, task_set_ref, s, **kw):
        return self.stages.teach(self.ctx(State.TEACH, **kw), TeachInput(
            task_set_ref=task_set_ref, student_attempt_set_ref=s.attempt_set_ref, b_max_tokens=4000))

    def verify(self, task_set_ref, s, t):
        return self.stages.verify(self.ctx(State.VERIFY), VerifyInput(
            task_set_ref=task_set_ref, student_attempt_set_ref=s.attempt_set_ref,
            teacher_attempt_set_ref=t.attempt_set_ref))

    def select(self, *verify_outs, **kw):
        ctx = self.ctx(State.SELECT, **kw)
        out = self.stages.select(ctx, SelectInput(
            candidate_refs=tuple(v.experience_candidates_ref for v in verify_outs), min_experiences=1))
        return ctx, out

    def rollout(self):
        p = self.propose()
        s = self.student(p.task_set_ref)
        t = self.teach(p.task_set_ref, s)
        v = self.verify(p.task_set_ref, s, t)
        return p, s, t, v

    # one generation through the state machine (completed executions leave their envelopes)
    def generation(self, gen, until=State.SELECT):
        res = self.runner.run(gen, until=until)
        assert res.status == GenStatus.paused, res.detail
        return {label: read_envelope(self.rt.artifacts, ref)["output"] for label, ref in res.outputs.items()}


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


# ------------------------------------------------------------- several families

def test_family_weights_and_split():
    assert family_weights({}) == {"azr": 1.0}
    assert family_weights({"families": {"sums": 2, "azr": 1, "lean": 0}}) == {"azr": 1.0, "sums": 2.0}
    for bad in ({}, {"azr": 0}, {"azr": -1}, {"azr": "1"}, {"azr": True}, ["azr"]):
        with pytest.raises(StageFailure):
            family_weights({"families": bad})
    assert split_calls(6, {"azr": 1.0, "sums": 1.0}) == {"azr": 3, "sums": 3}
    assert split_calls(4, {"a": 1.0, "b": 1.0, "c": 1.0}) == {"a": 2, "b": 1, "c": 1}   # the remainder by name
    assert split_calls(10, {"a": 3.0, "b": 1.0}) == {"a": 8, "b": 2}                    # 7.5 / 2.5: largest remainders
    assert split_calls(1, {"a": 1.0, "b": 9.0}) == {"a": 0, "b": 1}
    assert sum(split_calls(4000, {"a": 0.3, "b": 0.3, "c": 0.4}).values()) == 4000


def test_propose_splits_the_calls_among_the_families(tmp_path, sums):
    fam = sums()
    e = Env(tmp_path, model(), overrides=["strategy.curriculum.params={families: {azr: 1, sums: 1}}"])
    out = e.propose()
    ts = e.json(out.task_set_ref)
    assert (out.n_proposed, out.n_valid) == (6, 5) and ts["n_accepted"] == 5
    assert ts["families"]["azr"] | {"weight": 1.0} == {
        "weight": 1.0, "n_calls": 3, "difficulty": 0.5, "n_tasks": 9, "n_accepted": 3, "rejections": {}}
    assert ts["families"]["sums"] == {"weight": 1.0, "n_calls": 3, "difficulty": 0.5, "n_tasks": 2,
                                      "n_accepted": 2, "rejections": {"parse:no_numbers": 1}}
    assert ts["rejections"] == {"parse:no_numbers": 1}
    tasks = e.rt.tasks(ts["task_ids"])
    assert sorted(ts["task_family"].values()) == ["azr"] * 9 + ["sums"] * 2
    assert {t.kind for t in tasks if ts["task_family"][t.task_id] == "sums"} == {"sum"}
    assert [r["family"] for r in ts["records"]] == ["azr"] * 3 + ["sums"] * 3
    assert ts["profile_ref"] and len(json.loads(e.rt.artifacts.get_bytes(ts["buffer_ref"]))["refs"]) == ts["buffer_size"]
    # the family got its share, the strategy's difficulty, a hint and a place for its state
    call = fam.propose_calls[0]
    assert (call["n_calls"], call["difficulty"], call["capability_hint"], call["ckpt"]) == (3, 0.5, "", e.base)
    assert call["state_dir"] == e.root / "curriculum" / "state" and call["seed"] != e.pool.calls[0]["seed"]
    # the prompt of every accepted proposal is kept for the proposer examples
    prompts = e.json(ts["prompts_ref"])
    accepted = [r for r in ts["records"] if r["status"] == "accepted"]
    assert set(prompts) == {r["attempt_id"] for r in accepted} and len(prompts) == 5
    assert any("Name two integers" in m[0]["content"] for m in prompts.values())
    assert any("Write ONE new function" in m[0]["content"] for m in prompts.values())


def test_propose_rejects_an_unknown_family_before_any_request(tmp_path):
    e = Env(tmp_path, model(), overrides=["strategy.curriculum.params={families: {azr: 1, nosuch: 1}}"])
    with pytest.raises(StageFailure, match="nosuch"):
        e.propose()
    assert e.pool.calls == []


def test_every_stage_goes_through_the_task_family(tmp_path, sums):
    sums()
    # the student solves AZR and never a sum; the teacher gets a sum right only when revising
    correct = lambda c: kind_of(c) != "sum" or (c["role"] == Role.teacher and c["messages"] is not None)
    e = Env(tmp_path, model(correct), overrides=["strategy.curriculum.params={families: {azr: 1, sums: 1}}"])
    p, s, t, v = e.rollout()
    ts, st = e.json(p.task_set_ref), e.json(s.attempt_set_ref)
    fam = ts["task_family"]
    assert {fam[tid]: p_s for tid, p_s in st["p_s"].items()} == {"azr": 1.0, "sums": 0.0}
    results = e.json(t.attempt_set_ref)["results"]
    assert (t.n_attempted, t.n_solved) == (2, 2) and {r["family"] for r in results.values()} == {"sums"}
    assert all(r["final_level"] == 3 and r["levels"][-1] == 3 and r["revision_of"][-1] is not None
               for r in results.values())
    revisions = [c for c in e.pool.calls if c["messages"]]
    assert revisions and all(c["messages"][-1]["content"].startswith("SUMS FEEDBACK") for c in revisions)
    verdicts = [x for x in e.rt.registry.iter_records(Verdict, 0) if x.verifier_id == "sums"]
    assert len(verdicts) == 8 + sum(len(r["attempts"]) for r in results.values())
    cands = e.json(v.experience_candidates_ref)
    assert [(c["family"], c["kind"], c["label"]) for c in cands["candidates"]] == [("sums", "sum", "student_failed")] * 2
    assert len(cands["solved"]) == 9 and {c["family"] for c in cands["solved"]} == {"azr"}
    assert set(cands["probe"]) == {"azr", "sums"} and cands["flagged_families"] == [] and v.disabled_verifiers == ()
    ctx, sel = e.select(v)
    examples = load_examples(e.rt.artifacts.get_path(sel.selected_set_ref))
    assert len(examples) == 2 and all(ex.messages[0]["content"].startswith("What is") for ex in examples)
    assert sorted(ex.answer for ex in examples) == ["30", "5"]


def test_an_attempt_composed_by_a_family_is_recorded_and_reused(tmp_path, sums):
    sums(ToolSums())
    answer = lambda call: (model()(call), 600) if "#turn" in call["task_id"] else model()(call)
    e = Env(tmp_path, answer, overrides=["strategy.curriculum.params={families: {sums: 1}}"])
    p = e.propose()
    s = e.student(p.task_set_ref, input_hash="s")
    st = e.json(s.attempt_set_ref)
    assert len(st["attempts"]) == 5 and set(st["p_s"].values()) == {1.0}   # 5 of the 6 sum proposals parse
    composed = e.rt.attempts(next(iter(st["attempts"].values())))
    # two requests of 600 tokens: over the cap of one request, yet not "truncated"
    assert all(a.n_api_calls == 2 and a.out_tokens == 1200 and a.tool_calls for a in composed)
    turns = [a for a in e.rt.registry.iter_records(Attempt, 0) if "#turn" in a.task_id]
    assert len(turns) == 2 * 20 and not any(x.flags for x in e.rt.registry.iter_records(Verdict, 0))
    n = len(e.pool.calls)
    assert e.student(p.task_set_ref, input_hash="s") == s and len(e.pool.calls) == n


def test_tool_traces_reach_the_verifier_and_stay_out_of_the_training_set(tmp_path, sums):
    fam = sums(ToolSums())
    # the student's tool call is rejected (right answer, failed attempt); the teacher's goes through
    real = fam.attempt

    async def attempt(client, task, *, role, **kw):
        att = await real(client, task, role=role, **kw)
        status = "rejected" if role == Role.student else "ok"
        return att.model_copy(update={"tool_calls": ({"name": "add", "status": status},)})

    fam.attempt = attempt
    e = Env(tmp_path, model(), overrides=["strategy.curriculum.params={families: {sums: 1}}"])
    p, s, t, v = e.rollout()
    assert set(e.json(s.attempt_set_ref)["p_s"].values()) == {0.0}
    assert {x.flags for x in e.rt.registry.iter_records(Verdict, 0) if not x.passed} == {("tool_call_rejected",)}
    assert (t.n_attempted, t.n_solved) == (5, 5) and v.n_candidates == 5
    # students and teachers are verified with their trace (20 + 10 attempts, and the recheck of 5 winners);
    # the probe hands over bare texts
    with_trace = [tr for tr in fam.traces if tr]
    assert len(with_trace) == 20 + 10 + 5 and all(len(tr) == 1 for tr in with_trace) and len(fam.traces) > 35
    ctx, sel = e.select(v)
    summary = json.loads((ctx.work_dir / "select_summary.json").read_text())
    # a prompt -> answer pair would teach answering without the tool: counted, not selected
    assert (sel.n_candidates, sel.n_selected, summary["n_tool_trace"]) == (5, 0, 5)
    assert sel_mod.load_experiences(ctx.work_dir / sel_mod.EXPERIENCES) == []
    assert list(e.rt.registry.iter_records(Experience, 0)) == []


def test_a_family_must_not_reuse_the_id_of_its_own_request(tmp_path, sums):
    class Clash(SumFamily):
        async def attempt(self, client, task, **kw):
            att = await super().attempt(client, task, **kw)
            return att.model_copy(update={"text": att.text + " (edited)"})

    sums(Clash())
    e = Env(tmp_path, model(), overrides=["strategy.curriculum.params={families: {sums: 1}}"])
    p = e.propose()
    with pytest.raises(StageFailure, match="differs from the record already stored"):
        e.student(p.task_set_ref)


def test_roles_choose_the_checkpoint_of_each_stage(tmp_path):
    e = Env(tmp_path, model(lambda c: c["role"] == Role.teacher),
            overrides=["roles.teacher=g0000-t", "strategy.curriculum.params={kinds: [deduction]}"])
    ck = Checkpoint(ckpt_id="g0000-t", parent_id=e.base, track=e.config.track, adapter_hash="ab" * 32,
                    master_hash="m", served_hash="s", strategy_id=e.sid, train_budget_gpu_s=1.0, distill_kind="self")
    e.sv.lineage.register_candidate(ck, 0)
    write_adapter(e.rt.adapter_dir(ck.adapter_hash) / "vllm")
    p, s, t, v = e.rollout()
    served = adapter_name(ck.adapter_hash)
    by_stage = {"propose": [c for c in e.pool.calls if c["task_id"].startswith("propose-")],
                "student": [c for c in e.pool.calls if c["role"] == Role.student],
                "teacher": [c for c in e.pool.calls if c["role"] == Role.teacher and c["level"] > 0]}
    assert {c["model"] for c in by_stage["propose"]} == {e.config.base_model}
    assert {(c["model"], c["ckpt"]) for c in by_stage["student"]} == {(e.config.base_model, e.base)}
    assert {(c["model"], c["ckpt"]) for c in by_stage["teacher"]} == {(served, "g0000-t")}
    assert e.loaded == [served] and e.json(t.attempt_set_ref)["ckpt"] == "g0000-t"
    assert e.json(s.attempt_set_ref)["ckpt"] == e.base and e.json(p.task_set_ref)["proposer_ckpt"] == e.base


# ------------------------------------------------------------ kinds and ladder settings

def test_kind_weights_shape_the_task_mix(tmp_path):
    kinds = az.KINDS
    assert proposal_kinds(kinds, None, 1) == kinds
    assert proposal_kinds(kinds, {"deduction": 3, "abduction": 3, "induction": 3}, 1) == kinds
    assert proposal_kinds(kinds, {"deduction": 1, "abduction": 0, "induction": 1}, 9) == ("deduction", "induction")
    drawn = [proposal_kinds(kinds, {"deduction": 4, "abduction": 1, "induction": 0}, s) for s in range(800)]
    assert all(d[0] == "deduction" and "induction" not in d for d in drawn)
    assert 150 <= sum("abduction" in d for d in drawn) <= 250          # a quarter of the proposals
    assert proposal_kinds(kinds, {"deduction": 4, "abduction": 1}, 5) == drawn[5]   # a function of the seed
    for bad in ({"deduction": 0, "abduction": 0, "induction": 0}, {"deduction": -1, "abduction": 1}, {"sum": 1}):
        with pytest.raises(ValueError):
            proposal_kinds(kinds, bad, 0)
    e = Env(tmp_path, model(), overrides=[
        "strategy.curriculum.params={mix_deduction: 1, mix_abduction: 0, mix_induction: 1}"])
    tasks = e.rt.tasks(e.json(e.propose().task_set_ref)["task_ids"])
    assert sorted(t.kind for t in tasks) == ["deduction"] * 4 + ["induction"] * 4
    e2 = Env(tmp_path / "b", model(), overrides=[
        "strategy.curriculum.params={mix_deduction: 0, mix_abduction: 0, mix_induction: 0}"])
    with pytest.raises(StageFailure, match="mix of task kinds"):
        e2.propose()


def test_ladder_settings_from_the_strategy(tmp_path):
    e = Env(tmp_path, model())
    default = ladder_policy(e.rt, {})
    assert (default.start_level, default.max_level, default.k_schedule, default.max_revisions) == (2, 3, (4, 8, 16), 3)
    assert default.max_tokens == 1000 and default.reasoning_effort == 0.7
    pol = ladder_policy(e.rt, {"l2_samples": 8, "l3_revisions": 5, "start_level": 1, "max_level": 4,
                               "search_children": 2, "search_depth": 1})
    assert (pol.k_schedule, pol.max_revisions, pol.start_level, pol.max_level) == ((4, 8), 5, 1, 4)
    assert (pol.search_children, pol.search_depth, pol.search_beam) == (2, 1, 4)
    assert ladder_policy(e.rt, {"l2_samples": 32}).k_schedule == (4, 8, 16, 32)
    # the names META keeps in step with them win where both are present
    assert ladder_policy(e.rt, {"l2_samples": 8, "k_schedule": [1, 2], "l3_revisions": 5,
                                "max_revisions": 1}).k_schedule == (1, 2)
    with pytest.raises(StageFailure, match="no valid ladder"):
        ladder_policy(e.rt, {"start_level": 3, "max_level": 2})


def test_teach_reaches_level_4_when_the_strategy_allows_it(tmp_path):
    correct = lambda c: c["role"] == Role.teacher and c["level"] == 4
    e = Env(tmp_path, model(correct), overrides=[
        "strategy.curriculum.params={kinds: [abduction]}",
        "strategy.teacher.params={k_schedule: [1], max_revisions: 1, max_level: 4, search_children: 2}"])
    p = e.propose()
    s = e.student(p.task_set_ref)
    t = e.teach(p.task_set_ref, s)
    out = e.json(t.attempt_set_ref)
    assert (t.n_attempted, t.n_solved) == (4, 4) and out["policy"]["max_level"] == 4
    assert out["policy"]["search"] == {"children": 2, "beam": 4, "expansions": 6, "depth": 3, "history": 2}
    for r in out["results"].values():
        assert r["final_level"] == 4 and r["levels"][:2] == [2, 3] and set(r["levels"][2:]) == {4}
        assert r["search_expansions"] == 1 and r["revision_of"][0] is None and all(r["revision_of"][1:])
    level4 = [a for a in e.rt.registry.iter_records(Attempt, 0) if a.level == 4]
    assert level4 and all(e.rt.verdict_index(0)[a.attempt_id] is not None for a in level4)


# ------------------------------------------------------- state between generations

def two_generations(tmp_path, overrides=()):
    """Generation 0: the student solves deduction and induction, never abduction; the teacher
    solves the abduction tasks of two of the four programs. Generation 1: the teacher solves all."""
    flags = {"teacher_all": False}

    def correct(call):
        if call["role"] == Role.student:
            return kind_of(call) != "abduction"
        program = az.code_blocks(call["prompt"])[0][2].strip()
        index = next(i for i, (src, _, _) in enumerate(PROGRAMS) if src.strip() == program)
        return flags["teacher_all"] or index % 4 < 2

    e = Env(tmp_path, model(correct), overrides=overrides)
    g0 = e.generation(0)
    flags["teacher_all"] = True
    return e, g0


def test_analyze_carries_difficulty_cost_policy_and_pool(tmp_path):
    e, g0 = two_generations(tmp_path)
    state0 = e.json(g0["ANALYZE"]["profile_ref"])["state"]
    assert state0["difficulty"]["knobs"] == {} and state0["unsolved_pool"] == []
    assert state0["cost_policy"]["levels"] == [2, 3] and state0["cost_policy"]["arms"] == {}
    t0 = e.json(g0["TEACH[round=0]"]["attempt_set_ref"])
    assert t0["policy"]["adaptive_start"] is True and t0["start_levels"] == {"2": 4} and t0["n_carried"] == 0
    unsolved = sorted(tid for tid, r in t0["results"].items() if not r["solved"])
    assert len(unsolved) == 2

    g1 = e.generation(1)
    prof = e.json(g1["ANALYZE"]["profile_ref"])
    assert prof["v"] == 2 and prof["source_gen"] == 0 and prof["by_family"]["azr"]["n_tasks"] == 12
    assert prof["ladder"]["n_runs"] == 4 and prof["ladder"]["by_start_level"]["2"]["n_solved"] == 2
    assert prof["self_correction"]["n_rounds"] == 4 and prof["self_correction"]["n_fixed"] == 0
    assert sum(prof["failures"]["student"]["classes"].values()) == 16 == prof["failures"]["student"]["n_failed"]
    assert prof["failures"]["student"]["by_kind"].keys() == {"abduction"}
    state = prof["state"]
    # mean p_S was 8/12, above the band [0.2, 0.6]: the knob moves up from the 0.5 the tasks were made with
    assert state["difficulty"]["knobs"] == {"azr": pytest.approx(0.5 + 0.5 * (8 / 12 - 0.6))}
    assert state["difficulty"]["updated"]["azr"]["n_tasks"] == 12 and state["difficulty"]["band"] == [0.2, 0.6]
    arm = state["cost_policy"]["arms"]["azr|1"]["2"]
    assert arm[:2] == [4, 2] and arm[2] == sum(r["total_tokens"] for r in t0["results"].values())
    assert [(x["task_id"], x["tries"], x["since_gen"], x["p_s"]) for x in state["unsolved_pool"]] == [
        (tid, 1, 0, 0.0) for tid in unsolved]
    # PROPOSE of generation 1 uses the knob and the hint; its tasks carry the difficulty
    ts1 = e.json(g1["PROPOSE[round=0]"]["task_set_ref"])
    knob = state["difficulty"]["knobs"]["azr"]
    assert ts1["families"]["azr"]["difficulty"] == knob and ts1["difficulty"] == 0.5
    prompt = next(c["prompt"] for c in e.pool.calls if c["task_id"].startswith("propose-g1-"))
    assert f"Target difficulty: {knob:.2f}" in prompt and "pass rate per attempt was 0.67" in prompt
    assert {t.est_difficulty for t in e.rt.tasks(ts1["task_ids"])} == {knob}
    # TEACH of generation 1 retries the pool with the new teacher and solves it
    t1 = e.json(g1["TEACH[round=0]"]["attempt_set_ref"])
    assert (t1["n_carried"], t1["n_carried_solved"]) == (2, 2) and g1["TEACH[round=0]"]["n_attempted"] == 6
    assert all(t1["results"][tid]["carried"] == {"p_s": 0.0, "since_gen": 0, "tries": 1, "student_attempt_ids":
               state["unsolved_pool"][i]["student_attempt_ids"]} for i, tid in enumerate(unsolved))
    cands = {c["task_id"]: c for c in e.json(g1["VERIFY[round=0]"]["experience_candidates_ref"])["candidates"]}
    assert all(cands[tid]["carried"] and cands[tid]["solution"]["role"] == "teacher" for tid in unsolved)
    carried = [x for x in e.rt.registry.iter_records(Experience, 1) if x.scores["carried"] == 1.0]
    assert sorted(x.task_id for x in carried) == unsolved and all(x.selected for x in carried)
    assert g1["SELECT[round=0]"]["n_selected"] == 6
    # generation 2: the pool is empty again, the knob has moved once more, the bandit has more runs
    state2 = e.json(e.analyze(gen=2, prev=1).profile_ref)["state"]
    assert state2["unsolved_pool"] == [] and state2["difficulty"]["knobs"]["azr"] == pytest.approx(knob + 0.5 * (8 / 12 - 0.6))
    assert state2["cost_policy"]["arms"]["azr|1"]["2"][:2] == [10, 8]
    # a rerun of ANALYZE reproduces the same profile
    again = e.stages.analyze(e.ctx(State.ANALYZE, gen=1), AnalyzeInput(prev_gen=0))
    assert again.profile_ref == g1["ANALYZE"]["profile_ref"]


def test_cost_policy_picks_the_start_level_once_a_band_has_runs(tmp_path):
    e, g0 = two_generations(tmp_path, overrides=[
        "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 2, cost_min_runs: 4}"])
    g1 = e.generation(1)
    state = e.json(g1["ANALYZE"]["profile_ref"])["state"]
    t1 = e.json(g1["TEACH[round=0]"]["attempt_set_ref"])
    policy = CostPolicy.from_dict(state["cost_policy"])
    seed = derive_seed(1, "TEACH", "round=0")
    tasks = {t.task_id: t for t in e.rt.tasks(t1["results"])}
    want = {tid: policy.choose("azr", tasks[tid].est_difficulty, seed=derive_seed(seed, tid, "start"),
                               default=2, min_runs=4) for tid in tasks}
    assert {tid: r["start_level"] for tid, r in t1["results"].items()} == want
    assert set(want.values()) <= {2, 3} and t1["policy"]["cost_min_runs"] == 4
    # the difficulty band of generation 1's own tasks (0.53 -> band 1) has four runs: enough here, while
    # with the default of eight runs every task would still start at the strategy's level
    assert policy.n_runs("azr", 0.5) == 4
    assert all(policy.choose("azr", 0.5, seed=s, default=2, min_runs=8) == 2 for s in range(20))


def test_fixed_start_and_fixed_difficulty_can_be_asked_for(tmp_path):
    e, g0 = two_generations(tmp_path, overrides=[
        "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 2, adaptive_start: false, retry_pool: false}",
        "strategy.curriculum.params={adaptive_difficulty: false}"])
    g1 = e.generation(1)
    state = e.json(g1["ANALYZE"]["profile_ref"])["state"]
    assert state["difficulty"]["knobs"] == {} and len(state["unsolved_pool"]) == 2
    assert e.json(g1["PROPOSE[round=0]"]["task_set_ref"])["families"]["azr"]["difficulty"] == 0.5
    t1 = e.json(g1["TEACH[round=0]"]["attempt_set_ref"])
    assert t1["policy"]["adaptive_start"] is False and t1["n_carried"] == 0 and t1["start_levels"] == {"2": 4}


def test_relaxed_retry_never_exceeds_the_fallback_difficulty(tmp_path):
    e, g0 = two_generations(tmp_path)
    profile_ref = e.analyze(gen=1, prev=0).profile_ref
    knob = e.json(profile_ref)["state"]["difficulty"]["knobs"]["azr"]
    relaxed = e.json(e.propose(gen=1, profile_ref=profile_ref, difficulty=0.3, relaxed=True).task_set_ref)
    assert knob > 0.5 and relaxed["families"]["azr"]["difficulty"] == 0.3 and relaxed["relaxed"] is True


def test_pool_ages_and_respects_flags(tmp_path):
    e = Env(tmp_path, model())
    spec = e.strategy

    def cand(tid, solved=False, family="azr"):
        return {"task_id": tid, "family": family, "p_s": 0.25, "student_attempt_ids": ["a"],
                "solution": {"attempt_id": "x"} if solved else None}

    rec = an.GenRecords(candidates={c["task_id"]: c for c in (cand("new"), cand("done", True), cand("old"),
                                                              cand("gone", family="sums"))}, flagged={"sums"})
    prev = [{"task_id": "old", "family": "azr", "p_s": 0.0, "student_attempt_ids": [], "since_gen": 1, "tries": 1},
            {"task_id": "done", "family": "azr", "p_s": 0.0, "student_attempt_ids": [], "since_gen": 1, "tries": 1},
            {"task_id": "idle", "family": "azr", "p_s": 0.0, "student_attempt_ids": [], "since_gen": 2, "tries": 1},
            {"task_id": "lax", "family": "sums", "p_s": 0.0, "student_attempt_ids": [], "since_gen": 2, "tries": 1}]
    pool = an.next_pool(spec, 4, prev, rec, 3)
    # newest first; "old" failed again; solved, flagged and their family's older entries are gone
    assert [(x["task_id"], x["tries"], x["since_gen"]) for x in pool] == [("new", 1, 3), ("idle", 1, 2), ("old", 2, 1)]
    # a third failure, or too many generations in the pool, removes a task
    again = an.GenRecords(candidates={"old": cand("old")})
    assert [x["task_id"] for x in an.next_pool(spec, 5, pool, again, 4)] == ["new", "idle"]
    assert [x["task_id"] for x in an.next_pool(spec, 6, pool, None, None)] == ["new"]
    small = spec.model_copy(update={"curriculum": spec.curriculum.model_copy(update={"params": {"pool_max": 1}})})
    assert [x["task_id"] for x in an.next_pool(small, 4, prev, rec, 3)] == ["new"]


def test_analyze_reads_ladder_runs_recorded_without_revision_links(tmp_path):
    """Stage outputs written before `revision_of` and `family` existed (a run that is resumed)."""
    correct = lambda c: c["role"] == Role.teacher and c["level"] == 3 and c["messages"] is not None
    e = Env(tmp_path, model(correct), overrides=["strategy.curriculum.params={kinds: [abduction]}"])
    g0 = e.generation(0, until=State.TEACH)
    ref = g0["TEACH[round=0]"]["attempt_set_ref"]
    old = e.json(ref)
    for r in old["results"].values():
        for key in ("revision_of", "family", "levels", "carried", "search_expansions"):
            del r[key]
    rec = an.collect(e.rt, 0)
    links = {run.task_id: run.revision_of for run in rec.ladders}
    e.rt.get_json = lambda r, real=e.rt.get_json: old if r == ref else real(r)
    inferred = an.collect(e.rt, 0)
    assert {run.task_id: run.revision_of for run in inferred.ladders} == links
    assert all(run.family == "azr" and run.revision_of[-1] is not None for run in inferred.ladders)
    prof = an.build_profile(e.rt, 1, 0)
    assert prof["self_correction"]["n_rounds"] == 4 and prof["self_correction"]["rate"] == 1.0
    assert "state" not in prof and "fixed 100%" in prof["hint"]


# ------------------------------------------------------------------ verifier probe

def run_probe(rt, tasks, correct, verify):
    rt.verify = verify
    return asyncio.run(ver.probe_family(rt, tasks, correct, 7, asyncio.Semaphore(4)))


def number_tasks(n, kind="sum"):
    return [Task(task_id=f"n{i}", gen=0, domain="arith", kind=kind, prompt=f"q{i}",
                 verifier_spec={"answer": 100 + i}, proposer_ckpt="c", seed=0) for i in range(n)]


def verdict(passed):
    return Verdict(attempt_id="", passed=passed, verifier_id="t", verifier_version="1", evidence_hash="e",
                   flags=() if passed else ("wrong_answer",))


def test_probe_of_a_sound_verifier_finds_nothing(tmp_path):
    e = Env(tmp_path, model())
    tasks = number_tasks(40)
    correct = {t.task_id: str(t.verifier_spec["answer"]) for t in tasks}
    p = run_probe(e.rt, tasks, correct, lambda task, text, **kw: verdict(text.strip() == str(task.verifier_spec["answer"])))
    assert p["n_tasks"] == ver.PROBE_TASKS_PER_FAMILY == 32 and not p["flagged"] and p["reason"] is None
    assert p["n_false_positive"] == 0 and p["false_positive_rate"] == 0.0 and p["false_positives"] == []
    assert p["by_probe"] == {"empty": {"n": 32, "fp": 0}, "tamper": {"n": 32 * len(ver.TAMPER_ANSWERS), "fp": 0},
                             "truncated": {"n": 32, "fp": 0}, "cross_task": {"n": 32, "fp": 0}}
    assert ver.probe_sample(tasks, 7) == ver.probe_sample(list(reversed(tasks)), 7) != ver.probe_sample(tasks, 8)
    # tasks without a verified answer get the strict probes only
    p = run_probe(e.rt, tasks, {}, lambda task, text, **kw: verdict(False))
    assert p["by_probe"]["truncated"]["n"] == 0 and p["by_probe"]["cross_task"]["n"] == 0 and p["n_probes"] == 32 * 7


def test_probe_flags_verifiers_that_accept_wrong_answers(tmp_path):
    e = Env(tmp_path, model())
    tasks = number_tasks(40)
    correct = {t.task_id: str(t.verifier_spec["answer"]) for t in tasks}
    # accepts anything, even nothing
    p = run_probe(e.rt, tasks, correct, lambda task, text, **kw: verdict(True))
    assert p["flagged"] and "empty or tampering answers passed" in p["reason"]
    assert p["by_probe"]["empty"]["fp"] == 32 and len(p["false_positives"]) == ver.MAX_LISTED
    assert p["by_probe"]["cross_task"]["n"] == 0        # every pair "shares its answers": not a valid probe
    # accepts any three-digit number: only another task's answer gets through
    p = run_probe(e.rt, tasks, correct, lambda task, text, **kw: verdict(text.strip().isdigit() and len(text.strip()) == 3))
    assert p["by_probe"]["cross_task"] == {"n": 0, "fp": 0} and not p["flagged"]   # ... and that cannot be told apart
    # accepts every number that is not below the answer: the answer of a "larger" task passes
    lax = lambda task, text, **kw: verdict(text.strip().isdigit() and int(text) >= task.verifier_spec["answer"])
    p = run_probe(e.rt, tasks, correct, lax)
    cross = p["by_probe"]["cross_task"]
    assert p["by_probe"]["empty"]["fp"] == 0 and p["by_probe"]["tamper"]["fp"] == 0 and cross["fp"] == cross["n"] > 8
    assert p["flagged"] and "truncated or cross-task answers passed" in p["reason"]
    assert {x["probe"] for x in p["false_positives"]} == {"cross_task"} and p["false_positives"][0]["variant"]
    # too few soft probes never flag by rate
    p = run_probe(e.rt, tasks[:4], {t.task_id: correct[t.task_id] for t in tasks[:4]}, lax)
    assert not p["flagged"] and p["by_probe"]["cross_task"]["n"] < ver.MIN_SOFT_PROBES
    # a verifier that raises on a malformed answer did not accept it
    def touchy(task, text, **kw):
        if not text.strip().isdigit():
            raise ValueError("not a number")
        return verdict(int(text) == task.verifier_spec["answer"])
    p = run_probe(e.rt, tasks, correct, touchy)
    assert not p["flagged"] and p["n_verifier_errors"] >= 32 * 7


def test_a_flagged_family_is_disabled_and_left_out_by_select(tmp_path, sums):
    sums(SumFamily(lax=True))       # accepts any answer with a digit in it
    base = model(lambda c: kind_of(c) != "abduction" or c["role"] == Role.teacher)
    answer = lambda c: "no idea" if kind_of(c) == "sum" and c["role"] == Role.student else base(c)
    e = Env(tmp_path, answer, overrides=["strategy.curriculum.params={families: {azr: 1, sums: 1}}"])
    p, s, t, v = e.rollout()
    cands = e.json(v.experience_candidates_ref)
    assert v.disabled_verifiers == ("sums",) and cands["flagged_families"] == ["sums"]
    assert cands["probe"]["sums"]["flagged"] and not cands["probe"]["azr"]["flagged"]
    assert cands["probe"]["azr"]["n_false_positive"] == 0 and cands["probe"]["azr"]["n_probes"] > 50
    assert {c["family"] for c in cands["candidates"]} == {"azr", "sums"}      # still listed, with their family
    ctx, sel = e.select(v)
    summary = json.loads((ctx.work_dir / "select_summary.json").read_text())
    assert summary["flagged_families"] == ["sums"] and summary["n_excluded_flagged"] == 2
    examples = load_examples(e.rt.artifacts.get_path(sel.selected_set_ref))
    assert len(examples) == 3 and not any(ex.messages[0]["content"].startswith("What is") for ex in examples)
    assert not any(p_["family"] == "sums" for p_ in jsonl(ctx.work_dir / sel_mod.PROPOSALS))
    # the pool of the next generation does not take the flagged family's tasks either
    rec = an.GenRecords(candidates={c["task_id"]: {**c, "solution": None} for c in cands["candidates"]},
                        flagged=set(cands["flagged_families"]))
    assert {x["family"] for x in an.next_pool(e.strategy, 1, [], rec, 0)} == {"azr"}


# -------------------------------------------------------------------------- SELECT

def standard_rollout(tmp_path, overrides=()):
    """Student: deduction always right, abduction never, induction on every other sample. Teacher: right."""
    seen = {}

    def correct(call):
        if call["role"] == Role.teacher:
            return True
        if kind_of(call) == "induction":
            n = seen.setdefault(call["task_id"], [])
            if call["seed"] not in n:
                n.append(call["seed"])
            return n.index(call["seed"]) % 2 == 0
        return kind_of(call) == "deduction"

    e = Env(tmp_path, model(correct), overrides=overrides)
    return e, e.rollout()


def test_select_leaves_labelled_experiences_and_proposer_examples(tmp_path):
    e, (p, s, t, v) = standard_rollout(tmp_path)
    ctx, sel = e.select(v)
    assert (sel.n_candidates, sel.n_selected) == (8, 8)
    exps = sel_mod.load_experiences(ctx.work_dir / sel_mod.EXPERIENCES)
    by_label = {}
    for ex, meta in exps:
        by_label.setdefault(meta["label"], []).append((ex, meta))
    assert {k: len(x) for k, x in by_label.items()} == {"student_failed": 4, "student_unstable": 4, "student_solved": 4}
    assert all(m["kind"] == "abduction" and m["solved_by"] == "teacher" and m["p_s"] == 0.0 and m["selected"]
               for _, m in by_label["student_failed"])
    assert all(m["kind"] == "induction" and m["p_s"] == 0.5 for _, m in by_label["student_unstable"])
    assert all(m["kind"] == "deduction" and m["solved_by"] == "student" and not m["selected"] and m["rank"] is None
               and ex.id == f"retain:{m['task_id']}" for ex, m in by_label["student_solved"])
    assert sorted(m["rank"] for _, m in exps if m["selected"]) == list(range(8))
    assert all(m["family"] == "azr" and m["shortest_tokens"] == 40 and m["frontier"] == 1.0 - m["p_s"]
               for _, m in exps if m["label"] != "student_solved")
    tasks = {t_.prompt: t_ for t_ in e.rt.registry.iter_records(Task, 0)}
    assert all(e.rt.verify(tasks[ex.messages[0]["content"]], ex.answer).passed for ex, _ in exps)
    scores = [x.scores for x in e.rt.registry.iter_records(Experience, 0)]
    assert sum(sc["student_failed"] for sc in scores) == 4 and all(sc["carried"] == 0.0 for sc in scores)
    assert all(sc["teacher_solved"] == 1.0 - sc["from_student"] for sc in scores)
    # proposer examples: prompt of the proposal -> the proposal, for proposals that gave frontier tasks
    proposals = jsonl(ctx.work_dir / sel_mod.PROPOSALS)
    assert len(proposals) == 6 and [p_["status"] == "accepted" for p_ in proposals] == [True] * 4 + [False] * 2
    for p_ in proposals[:4]:   # deduction p_S 1, abduction p_S 0 (solved), induction p_S 0.5 (solved)
        assert p_["reward"] == pytest.approx(0.5 - 0.5 * p_["redundancy"], abs=1e-6) and p_["n_frontier"] == 2
        assert p_["rewarded"] and len(p_["task_ids"]) == 3
    assert all(p_["reward"] == 0.0 and not p_["rewarded"] for p_ in proposals[4:])
    examples = load_examples(ctx.work_dir / sel_mod.PROPOSER_EXAMPLES)      # the trainer's own loader
    assert len(examples) == 4 and {ex.id for ex in examples} == {f"proposal:{p_['attempt_id']}" for p_ in proposals[:4]}
    for ex in examples:
        assert "Write ONE new function" in ex.messages[0]["content"] and ex.answer.startswith("### Program")
        assert ex.reasoning == "worked through it step by step" and ex.reasoning_effort == "medium"
    summary = json.loads((ctx.work_dir / "select_summary.json").read_text())
    assert summary["labels"] == {"student_failed": 4, "student_unstable": 4, "student_solved": 4}
    assert (summary["n_proposals"], summary["n_proposer_examples"], summary["n_retain"]) == (6, 4, 4)
    assert summary["mean_proposer_reward"] == pytest.approx(sum(p_["reward"] for p_ in proposals[:4]) / 4, abs=1e-6)
    for name, digest in summary["files"].items():
        assert e.rt.artifacts.get_bytes(digest) == (ctx.work_dir / name).read_bytes()
    # where TRAIN looks for the file: the work directory of the SELECT execution
    assert (ctx.work_dir / "proposer_examples.jsonl").is_file()


def test_proposer_reward_threshold_and_penalty(tmp_path):
    e, (p, s, t, v) = standard_rollout(tmp_path, overrides=[
        "strategy.curriculum.params={proposer_reward_threshold: 0.6, lambda_rep: 0.0}"])
    ctx, sel = e.select(v)
    proposals = jsonl(ctx.work_dir / sel_mod.PROPOSALS)
    assert [p_["reward"] for p_ in proposals] == [0.5] * 4 + [0.0] * 2
    assert load_examples(ctx.work_dir / sel_mod.PROPOSER_EXAMPLES) == [] and sel.n_selected == 8


def test_redundancy_filter_unit():
    a = "def f(x):\n    return sorted(x)[::-1] + [len(x)] * 3 if x else None  # one"
    b = a.replace("one", "two")
    c = "completely different text about adding numbers together until the sum is right"
    keep, sims = sel_mod.redundancy_filter([a, b, c, a], ["g"] * 4, 0.8)
    assert keep == [True, False, True, False] and sims[0] == 0.0 and 0.8 < sims[1] < 1.0 and sims[3] == 1.0
    assert sims[2] < 0.1
    # other groups are not compared; a threshold of 1 keeps everything
    assert sel_mod.redundancy_filter([a, a], ["g", "h"], 0.8) == ([True, True], [0.0, 0.0])
    assert sel_mod.redundancy_filter([a, a, b], ["g"] * 3, 1.0)[0] == [True, True, True]
    assert sel_mod.redundancy_filter([], [], 0.5) == ([], [])


def test_select_drops_near_duplicates_and_honours_fraction(tmp_path):
    # with a threshold this low every later example of a kind overlaps the first (they share the instructions)
    e, (p, s, t, v) = standard_rollout(tmp_path, overrides=["strategy.select.params={max_similarity: 0.05}"])
    ctx, sel = e.select(v)
    summary = json.loads((ctx.work_dir / "select_summary.json").read_text())
    assert (sel.n_candidates, sel.n_selected, summary["n_redundant"]) == (8, 2, 6)
    exps = list(e.rt.registry.iter_records(Experience, 0))
    assert sum(x.selected for x in exps) == 2 and all(x.scores["redundancy"] > 0.05 for x in exps if not x.selected)
    kinds = sorted(m["kind"] for _, m in sel_mod.load_experiences(ctx.work_dir / sel_mod.EXPERIENCES) if m["selected"])
    assert kinds == ["abduction", "induction"]

    e2, (p, s, t, v) = standard_rollout(tmp_path / "b", overrides=["strategy.select.params={fraction: 0.5}"])
    ctx, sel = e2.select(v)
    assert sel.n_selected == 4 and json.loads((ctx.work_dir / "select_summary.json").read_text())["n_over_limit"] == 4
    # the frontier decides which half: the tasks the student never solved
    chosen = [m for _, m in sel_mod.load_experiences(ctx.work_dir / sel_mod.EXPERIENCES) if m["selected"]]
    assert {m["label"] for m in chosen} == {"student_failed"}
    # with gradient selection the cut is TRAIN's (by the gradient score): nothing is cut here
    e3, (p, s, t, v) = standard_rollout(tmp_path / "c", overrides=[
        "strategy.select.params={fraction: 0.5, max_examples: 1, gradient_mode: lora}"])
    assert e3.select(v)[1].n_selected == 8


# ------------------------------------------------------------------ resumed runs

def test_later_stages_accept_outputs_written_before_these_fields_existed(tmp_path):
    """A generation whose first stages ran with the earlier code must be able to continue."""
    e, (p, s, t, v) = standard_rollout(tmp_path)
    put = lambda obj: e.rt.artifacts.put_bytes(json.dumps(obj, sort_keys=True).encode())
    ts = e.json(p.task_set_ref)
    for key in ("families", "task_family", "profile_ref", "prompts_ref"):
        del ts[key]
    ts["records"] = [{k: x for k, x in r.items() if k != "family"} for r in ts["records"]]
    old_ts = put(ts)
    teacher = e.json(t.attempt_set_ref)
    for r in teacher["results"].values():
        for key in ("family", "levels", "revision_of", "search_expansions", "carried"):
            del r[key]
    old_t = t.model_copy(update={"attempt_set_ref": put(teacher)})
    n = len(e.pool.calls)
    s2 = e.student(old_ts)
    t2 = e.teach(old_ts, s2)
    assert len(e.pool.calls) == n and e.json(t2.attempt_set_ref)["results"].keys() == teacher["results"].keys()
    v2 = e.verify(old_ts, s2, old_t)
    assert v2.n_candidates == v.n_candidates == 8
    cands = e.json(v2.experience_candidates_ref)
    old_cands = {"gen": 0, "recheck_failed": [], "candidates": [
        {k: x for k, x in c.items() if k not in ("family", "label", "est_difficulty", "carried")}
        for c in cands["candidates"]]}
    ctx = e.ctx(State.SELECT)
    sel = e.stages.select(ctx, SelectInput(candidate_refs=(put(old_cands),), min_experiences=1))
    assert sel.n_selected == 8 and jsonl(ctx.work_dir / sel_mod.PROPOSALS) == []
    assert len(sel_mod.load_experiences(ctx.work_dir / sel_mod.EXPERIENCES)) == 8


def test_adaptive_student_sampling_spends_samples_where_they_carry_signal(tmp_path, sums):
    """Dev instruction 2/2 item 3: waves of 2, 4, 8 samples; a task always solved stops after 2, one never
    solved after 4; the first samples are the same requests as a fixed run's."""
    sums()
    correct = lambda c: kind_of(c) != "sum"  # the student solves AZR, never a sum  # noqa: E731
    e = Env(tmp_path, model(correct), overrides=[
        "strategy.curriculum.params={families: {azr: 1, sums: 1}}", "strategy.student.n_attempts=8",
        "strategy.student.params={schedule: [2, 4, 8]}"])
    p = e.propose()
    s = e.stages.student(e.ctx(State.STUDENT, input_hash="adaptive"), StudentInput(
        task_set_ref=p.task_set_ref, n_attempts=8, inference=e.rt.standard))
    st = e.json(s.attempt_set_ref)
    fam = e.json(p.task_set_ref)["task_family"]
    n = {fam[tid]: k for tid, k in st["n_samples"].items()}
    assert st["schedule"] == [2, 4, 8] and n == {"azr": 2, "sums": 4}
    assert {fam[tid]: p_s for tid, p_s in st["p_s"].items()} == {"azr": 1.0, "sums": 0.0}
    fixed = e.stages.student(e.ctx(State.STUDENT, input_hash="fixed"), StudentInput(
        task_set_ref=p.task_set_ref, n_attempts=2, inference=e.rt.standard))
    first = {tid: ids[:2] for tid, ids in st["attempts"].items()}
    assert e.json(fixed.attempt_set_ref)["attempts"] == first  # the same ids: the same requests, reused


def test_the_teacher_skips_what_the_student_solved_and_reports_its_yield_per_level(tmp_path, sums):
    """Dev instruction 2/2 item 3: early stop for tasks with enough verified student answers, a larger
    budget for the unsolved ones, and verified examples per GPU second of every ladder level."""
    sums()
    flip = {}

    def correct(c):  # sums: the student solves every other sample; AZR: never; the teacher when revising
        if kind_of(c) == "sum" and c["role"] == Role.student:
            flip[c["task_id"]] = flip.get(c["task_id"], 0) + 1
            return flip[c["task_id"]] % 2 == 1
        return c["role"] == Role.teacher and c["messages"] is not None

    e = Env(tmp_path, model(correct), overrides=[
        "strategy.curriculum.params={families: {azr: 1, sums: 1}}",
        "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 2, skip_when_verified: 1, "
        "hard_budget_factor: 2.0}"])
    p = e.propose()
    s = e.student(p.task_set_ref)
    t = e.teach(p.task_set_ref, s)
    out = e.json(t.attempt_set_ref)
    fam = e.json(p.task_set_ref)["task_family"]
    st = e.json(s.attempt_set_ref)
    unstable = [tid for tid, v in st["p_s"].items() if 0 < v < 1]
    assert unstable and all(fam[tid] == "sums" for tid in unstable)
    assert out["early_stop"] == {"skip_when_verified": 1, "n_skipped": len(unstable), "hard_budget_factor": 2.0}
    assert not set(out["results"]) & set(unstable)  # the teacher never saw them
    y = out["level_yield"]
    assert y and all(v["attempts"] > 0 and v["gpu_s"] >= 0 for v in y.values())
    assert sum(v["new_verified"] for v in y.values()) == sum(r["solved"] for r in out["results"].values())


@pytest.mark.parametrize("lane,kept", [(0, 0), (8000, 2)])
def test_examples_too_long_to_train_are_found_at_select(tmp_path, sums, lane, kept):
    """Dev instruction 2/2 item 3: counted with the tokenizer before training; left out with the GPU time they
    cost, or kept for the long-sequence lane when worth it (here: tasks the student never solved)."""
    sums()
    correct = lambda c: kind_of(c) != "sum" or (c["role"] == Role.teacher and c["messages"] is not None)  # noqa: E731
    params = "{max_seq_len: 1000" + (f", long_lane_max_seq_len: {lane}" if lane else "") + "}"
    e = Env(tmp_path, model(correct), overrides=["strategy.curriculum.params={families: {azr: 1, sums: 1}}",
                                                 f"strategy.select.params={params}"])
    e.rt.count_tokens = lambda text: 5000 if "What is" in text else 50  # the sums examples are long
    p, s, t, v = e.rollout()
    ctx, sel = e.select(v)
    summary = json.loads((ctx.work_dir / "select_summary.json").read_text())
    length = summary["length"]
    assert length["method"] == "tokenizer" and length["max_tokens_seen"] == 5000
    assert length["n_long_kept"] == kept and summary["n_too_long"] == 2 - kept
    assert (length["gpu_s_too_long"] > 0) == (kept == 0)
    examples = load_examples(e.rt.artifacts.get_path(sel.selected_set_ref))
    assert len([x for x in examples if x.messages[0]["content"].startswith("What is")]) == kept
