"""rsi.pipeline.trackb against fake replicas, fake models and fake trainers (no torch, no server)."""
import asyncio
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from rsi.eval.promote import decide
from rsi.orchestrator.config import StrategyStore
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.promoter import load_results
from rsi.orchestrator.stages import (
    BuildInput,
    EvalInput,
    NeedsContainer,
    StageFailure,
    State,
    TrainInput,
)
from rsi.pipeline import trackb
from rsi.pipeline.build import convert_adapter
from rsi.pipeline.runtime import Runtime, adapter_name, adapter_rel
from rsi.pipeline.testing import (
    FakeModel,
    FakeReplica,
    FakeRoundTrainer,
    FakeTrainer,
    make_ctx,
    synthetic_results,
    write_adapter,
)
from rsi.serve.client import Completion, attempt_id_for
from rsi.serve.testing import FakeServers
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import (
    Attempt,
    Checkpoint,
    Role,
    Task,
    Track,
    Verdict,
    content_hash,
    derive_seed,
)
from rsi.teacher import ladder
from rsi.train import _runtime as trt
from rsi.train import loop_sd as ls
from rsi.train import loop_utils as lu

REPO = Path(__file__).resolve().parents[2]
BASE_MODEL = "thinkingmachines/TML-d24-varloop-research"
STUDENT_URLS = ("http://127.0.0.1:8010/v1", "http://127.0.0.1:8011/v1")
TEACHER_URLS = ("http://127.0.0.1:8012/v1", "http://127.0.0.1:8013/v1")


class Env:
    """A Track B data root: a bootstrapped base checkpoint, one fake replica per configured URL,
    and fake models that record which replica group and which served model a request went to."""

    def __init__(self, tmp_path, change=lambda d: None, strategy=lambda s: None, answer=None):
        self.root = tmp_path / "data"
        data = yaml.safe_load((REPO / "configs" / "track_b.yaml").read_text())
        data["inference"]["standard"]["max_tokens"] = 1000
        data["gate"] = {"items_per_domain": 4, "seeds_per_item": 2}
        change(data)
        spec = yaml.safe_load((REPO / "configs" / "strategy" / "default.yaml").read_text())
        spec["teacher"]["b_max_tokens"] = 4000
        strategy(spec)
        (tmp_path / "strategy").mkdir(parents=True, exist_ok=True)
        (tmp_path / "strategy" / "default.yaml").write_text(yaml.safe_dump(spec))
        (tmp_path / "track_b.yaml").write_text(yaml.safe_dump(data))
        setup = trackb.load_trackb_config(tmp_path / "track_b.yaml", str(self.root))
        self.config, self.spec, self.cfg = setup.run, setup.strategy, setup.track_b
        reg, art = Registry(self.root), ArtifactStore(self.root)
        self.sv = Services(self.config, reg, art, StrategyStore(self.root), Lineage(reg))
        self.replicas = {u: FakeReplica(BASE_MODEL) for g in self.cfg.replica_groups for u in g.urls}
        self.calls: list[dict] = []
        self.answer = answer or (lambda call: call["task_id"].upper())

        def reply(call, urls):
            call = {**call, "urls": urls}
            self.calls.append(call)
            return self.answer(call)

        self.client = lambda urls, model: FakeModel(lambda call: reply(call, tuple(urls)), model=model)
        self.rt = Runtime.from_services(
            self.sv, urls=self.cfg.urls(self.cfg.student_passes),
            client_factory=lambda model: self.client(self.cfg.urls(self.cfg.student_passes), model),
            list_models=lambda url: self.replicas[url].list_models(url),
            load_adapter=lambda url, name, path: self.replicas[url].load(url, name, path),
            unload_adapter=lambda url, name: self.replicas[url].unload(url, name),
            verify=lambda task, text, attempt_id="": Verdict(
                attempt_id=attempt_id, passed=text == task.verifier_spec["answer"], verifier_id="test",
                verifier_version="1", evidence_hash=content_hash([task.task_id, text]),
                flags=() if text == task.verifier_spec["answer"] else ("wrong_answer",)),
            train_fn=None)
        # the servers as started (scripts/serve_trackb.sh up), attested on the "host" (serve_trackb.sh verify)
        self.servers = FakeServers({u: g.passes for g in self.cfg.replica_groups for u in g.urls}, BASE_MODEL)
        self.serving_dir = tmp_path / "trackb"
        self.servers.attest({g.passes: g.urls for g in self.cfg.replica_groups}, self.serving_dir)
        self.tb = trackb.TrackB(self.rt, self.cfg, client_factory=self.client,
                                serving_check=self.servers.check(self.serving_dir))
        h = content_hash(["base", "B", BASE_MODEL])
        self.base = f"base-{h}"
        self.sv.lineage.bootstrap(Checkpoint(ckpt_id=self.base, parent_id=None, track=Track.b, adapter_hash=None,
                                             master_hash=h, served_hash=h, strategy_id="base",
                                             train_budget_gpu_s=0.0, distill_kind="self"))
        self.sid = self.sv.strategies.put(self.spec)
        self.n = 0

    def ctx(self, state, **kw):
        self.n += 1
        kw.setdefault("input_hash", f"h{self.n}")
        kw.setdefault("parent", self.base)
        return dataclasses.replace(make_ctx(self.root, state, strategy_id=self.sid, **kw), track=Track.b)

    def served(self, urls) -> list[set[str]]:
        return [self.replicas[u].served - {BASE_MODEL} for u in urls]

    def task(self, name: str) -> Task:
        t = Task(task_id=name, gen=0, domain="math", kind="deduction", prompt=f"What is {name}?",
                 verifier_spec={"type": "exact", "answer": name.upper(), "template": "tpl"},
                 proposer_ckpt=self.base, seed=0)
        self.rt.registry.put(t)
        return t

    def student_sample(self, task: Task, i: int, text: str, *, ckpt=None, tokens=40, finish="stop", n_calls=1,
                       reasoning="thinking"):
        """An attempt, its verdict and its reasoning, as the STUDENT stage leaves them, and a completed
        STUDENT execution that names it (`student_stage_output`)."""
        cfg, ckpt = self.rt.standard, ckpt or self.base
        seed = derive_seed(7, task.task_id, "student", i)
        att = Attempt(attempt_id=attempt_id_for(task_id=task.task_id, ckpt=ckpt, role=Role.student, config=cfg,
                                                level=0, seed=seed),
                      task_id=task.task_id, ckpt=ckpt, role=Role.student, config=cfg, level=0, text=text,
                      n_api_calls=n_calls, out_tokens=tokens, wall_s=1.0, gpu_s=0.5, seed=seed)
        self.rt.extras.append(0, att.attempt_id, reasoning, finish)
        self.rt.registry.put(att, gen=0)
        self.rt.registry.put(self.rt.verify(task, text, attempt_id=att.attempt_id), gen=0)
        self.student_stage_output({task.task_id: [att.attempt_id]}, ckpt=ckpt)
        return att

    def student_stage_output(self, attempts: dict[str, list[str]], *, ckpt=None, gen=0):
        """A completed STUDENT execution whose output names `attempts` (task id -> attempt ids)."""
        out = {"gen": gen, "ckpt": ckpt or self.base, "attempts": attempts}
        ref = self.rt.artifacts.put_bytes(json.dumps(out).encode())
        envelope = {"status": "ok", "input": {}, "output": {"attempt_set_ref": ref}}
        self.rt.registry.mark_done(gen, State.STUDENT.value, content_hash(out),
                                   self.rt.artifacts.put_bytes(json.dumps(envelope).encode()))

    def adapter_ckpt(self, fill: int, parent=None) -> tuple[str, str]:
        """A promoted checkpoint with an installed, converted adapter: (checkpoint id, adapter hash)."""
        tmp = self.root / "tmp" / f"a{fill}"
        write_adapter(tmp, fill=fill)
        sha = trt.tensors_sha256(tmp)
        peft = self.rt.ckpt_dir / adapter_rel(sha) / "peft"
        trackb.install_adapter(tmp, peft)
        convert_adapter(peft)
        ck = Checkpoint(ckpt_id=f"ck{fill}", parent_id=parent or self.base, track=Track.b, adapter_hash=sha,
                        master_hash=f"m{fill}", served_hash=f"s{fill}", strategy_id=self.sid,
                        train_budget_gpu_s=0.0, distill_kind="self")
        self.sv.lineage.register_candidate(ck, 0)
        self.sv.lineage.promote(ck.ckpt_id, 0, "test")
        return ck.ckpt_id, sha


# =============================================================================== replica groups

def test_roles_resolve_to_replica_groups(tmp_path):
    env = Env(tmp_path)
    ckpt, sha = env.adapter_ckpt(3)
    ctx = env.ctx(State.TEACH, parent=ckpt)
    student = env.tb.resolve(ctx, "student")
    assert student == trackb.Endpoint(role="student", level=0, passes=1, urls=STUDENT_URLS, model=adapter_name(sha),
                                      ckpt=ckpt, adapter_hash=sha)
    # the teacher's ordinary ladder levels are the same checkpoint on the same replicas
    for level in (1, 2, 3, 4):
        t = env.tb.resolve(ctx, Role.teacher, level)
        assert (t.passes, t.urls, t.model, t.ckpt) == (1, STUDENT_URLS, adapter_name(sha), ckpt)
    assert env.tb.resolve(ctx, "proposer").urls == STUDENT_URLS
    # level 5, "more passes": the teacher-pass replicas with the BASE weights by default
    l5 = env.tb.resolve(ctx, Role.teacher, trackb.MORE_PASSES_LEVEL)
    assert l5 == trackb.Endpoint(role="teacher", level=5, passes=3, urls=TEACHER_URLS, model=BASE_MODEL,
                                 ckpt=env.base, adapter_hash=None)
    with pytest.raises(ValueError):
        env.tb.resolve(ctx, "student", passes=3)
    with pytest.raises(StageFailure, match="no replica group serves 5"):
        env.tb.resolve(ctx, Role.teacher, 5, passes=5)
    # serving: the student group gets the adapter, the teacher group only has to list the base
    env.tb.serve(student, l5)
    assert env.served(STUDENT_URLS) == [{adapter_name(sha)}] * 2 and env.served(TEACHER_URLS) == [set(), set()]
    # a client of an endpoint talks to that group's URLs and asks for that model
    att = asyncio.run(env.tb.client(l5).complete(task_id="t", prompt="p", config=env.rt.standard, seed=1))
    assert att.text == "T" and env.calls[-1]["urls"] == TEACHER_URLS and env.calls[-1]["model"] == BASE_MODEL
    assert env.tb.group(1).urls == STUDENT_URLS and env.tb.group(3).urls == TEACHER_URLS
    assert env.tb.group(3).registry is env.rt.registry and env.tb.group(3) is env.tb.group(3)


def test_teacher_weights_adapter_and_other_pass_counts(tmp_path, monkeypatch):
    def change(d):
        d["track_b"]["teacher_weights"] = "adapter"
        d["track_b"]["replica_groups"].append({"passes": 5, "urls": ["http://127.0.0.1:8014/v1"]})

    env = Env(tmp_path, change)
    ckpt, sha = env.adapter_ckpt(3)
    ctx = env.ctx(State.TEACH, parent=ckpt)
    l5 = env.tb.resolve(ctx, Role.teacher, 5)
    assert (l5.passes, l5.urls, l5.model, l5.ckpt, l5.adapter_hash) == (3, TEACHER_URLS, adapter_name(sha), ckpt, sha)
    five = env.tb.resolve(ctx, Role.teacher, 5, passes=5)
    assert (five.passes, five.urls, five.model) == (5, ("http://127.0.0.1:8014/v1",), adapter_name(sha))
    env.tb.serve(l5)
    assert env.served(TEACHER_URLS) == [{adapter_name(sha)}] * 2 and env.served(STUDENT_URLS) == [set(), set()]
    # $RSI_TRACKB_TEACHER_URLS moves the teacher group, as $RSI_REPLICA_URLS moves the student group
    monkeypatch.setenv(trackb.TEACHER_URLS_ENV, "http://10.0.0.1:9/v1, http://10.0.0.2:9/v1")
    assert env.tb.resolve(ctx, Role.teacher, 5).urls == ("http://10.0.0.1:9/v1", "http://10.0.0.2:9/v1")
    assert env.tb.resolve(ctx, Role.teacher, 5, passes=5).urls == ("http://127.0.0.1:8014/v1",)
    assert env.tb.resolve(ctx, "student").urls == STUDENT_URLS


def test_open_needs_a_track_b_run_and_its_settings(tmp_path, monkeypatch):
    env = Env(tmp_path)
    monkeypatch.delenv(trackb.CONFIG_ENV, raising=False)
    if getattr(env.rt.config, "track_b", None) is None:
        with pytest.raises(StageFailure, match="track_b"):
            trackb.TrackB.open(env.rt)
    monkeypatch.setenv(trackb.CONFIG_ENV, str(tmp_path / "track_b.yaml"))
    tb = trackb.TrackB.open(env.rt)
    assert tb.cfg == env.cfg and tb.group(1) is env.rt  # the student group is the runtime itself
    track_a = dataclasses.replace(env.rt, config=env.rt.config.model_copy(update={"track": Track.a}))
    with pytest.raises(StageFailure, match="track A"):
        trackb.TrackB.open(track_a, env.cfg)


# =============================================================================== loop-SD data

def test_student_stage_samples_come_from_the_registry(tmp_path):
    env = Env(tmp_path)
    a, b = env.task("a"), env.task("b")
    other, _ = env.adapter_ckpt(5)
    env.student_sample(a, 0, "A")
    env.student_sample(a, 1, "wrong", tokens=1000, finish="length")  # hit the cap
    env.student_sample(b, 0, "nope", reasoning="")
    env.student_sample(b, 1, "B", ckpt=other)          # another checkpoint's sample
    env.student_sample(b, 2, "B", n_calls=3)           # composed from a tool loop
    teacher = env.student_sample(b, 3, "B")
    env.rt.registry.put(teacher.model_copy(update={"attempt_id": "x", "role": Role.teacher, "level": 2}), gen=0)
    got = trackb.student_stage_samples(env.rt, 0, env.base)
    assert [(s["task_id"], s["index"], s["answer"], s["passed"], s["complete"]) for s in got] == [
        ("a", 0, "A", True, True), ("a", 1, "wrong", False, False), ("b", 0, "nope", False, True),
        ("b", 1, "B", True, True)]
    assert got[0]["reasoning"] == "thinking" and got[2]["reasoning"] is None and got[0]["source"] == "student_stage"
    assert [s["answer"] for s in trackb.student_stage_samples(env.rt, 0, other)] == ["B"]
    assert trackb.student_stage_samples(env.rt, 1, env.base) == []
    strict = env.rt.standard.model_copy(update={"max_tokens": 5})
    assert trackb.student_stage_samples(env.rt, 0, env.base, strict) == []
    # an attempt in the registry that no STUDENT output names is no sample
    c = env.task("c")
    att = env.rt.registry.get(Attempt, env.student_sample(c, 0, "C").attempt_id)
    env.rt.registry.put(att.model_copy(update={"attempt_id": "loose", "seed": 99}), gen=0)
    assert [s["attempt_id"] for s in trackb.student_stage_samples(env.rt, 0, env.base) if s["task_id"] == "c"] == [
        att.attempt_id]


class LoopModel:
    """A served model that plays the tool-use family's loop: on a tool task one call, then an answer
    (or the answer at once when the question says "directly"); any other task is answered at once,
    wrongly."""

    def __init__(self, model):
        self.model = model

    async def complete_full(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="",
                            messages=None, tools=None, extra_body=None):
        from rsi.curriculum.families.testing import tool_call

        first = task_id.endswith("/turn0") and "directly" not in prompt
        calls = (tool_call("list_dir", "c0", path="/inventory"),) if tools and first else ()
        text = "" if calls else ("Answer: 1" if "/turn" in task_id else "wrong")
        att = Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                seed=seed),
                      task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, tool_calls=calls,
                      n_api_calls=1, out_tokens=40, wall_s=0.1, gpu_s=0.1, seed=seed)
        return Completion(attempt=att, reasoning="thinking", finish_reason="stop")

    async def complete(self, **kw):
        return (await self.complete_full(**kw)).attempt

    async def aclose(self):
        pass


def test_train_takes_its_tasks_from_the_student_output_not_from_a_tool_loops_requests(tmp_path):
    """The requests a tool loop makes on its own ("<task id>/turn<k>", the last one a single request
    without tool calls) are in the registry but are no tasks: TRAIN distils on the STUDENT stage's
    canonical samples of the plain tasks only (a tool task's request declared the tools)."""
    from rsi.curriculum.families import tool_use as tu
    from rsi.orchestrator.stages import StudentInput
    from rsi.pipeline.student import Student
    from rsi.verify import toolsim

    env, inp = train_env(tmp_path, n_tasks=0)
    plain = [env.task(f"p{i}") for i in range(3)]
    tools = []
    for q in ("What is the total quantity of all items in stock?", "Answer directly: how many files are there?"):
        spec = {"type": tu.TYPE, "version": tu.VERSION, "answer_type": "int", "expected": 1, "answer": "x",
                "world": {"seed": 5, "value_seed": 5, "generator": toolsim.VERSION}, "question": q}
        t = Task(task_id="tool-" + content_hash(spec), gen=0, domain="tool_use", kind=tu.KIND,
                 prompt=tu.task_prompt(q, "int"), verifier_spec=spec, proposer_ckpt=env.base, seed=1)
        env.rt.registry.put(t)
        tools.append(t)
    rt = dataclasses.replace(env.rt, client_factory=LoopModel)
    ctx = env.ctx(State.STUDENT)
    ids = [t.task_id for t in plain + tools]
    out = Student(rt)(ctx, StudentInput(task_set_ref=rt.put_json(ctx, "t.json", {"task_ids": ids}), n_attempts=2,
                                        inference=rt.standard))
    env.student_stage_output(rt.get_json(out.attempt_set_ref)["attempts"])  # as the state machine records it
    loose = [a for a in rt.registry.iter_records(Attempt, 0) if "/turn" in a.task_id]
    assert any(a.n_api_calls == 1 and not a.tool_calls for a in loose)  # what the old selection took for tasks
    samples = trackb.student_stage_samples(rt, 0, env.base)
    assert {s["task_id"] for s in samples} == {t.task_id for t in plain} | {"easy"} and len(samples) == 8
    trainer = LoopSD()
    trackb.train_trackb(rt, env.ctx(State.TRAIN), inp, tb=env.tb, trainers={"loop_sd": trainer})
    (call,) = trainer.calls
    held = {r.id.split(":")[0] for r in ls.load_loop_data(call["heldout_path"])}
    assert {r["id"].split(":")[0] for r in call["rollouts"]} | held == {t.task_id for t in plain}


# =============================================================================== TRAIN

class LoopSD(FakeRoundTrainer):
    """`train_loop_sd` stand-in: an adapter that depends on the rollouts and on the adapter continued."""

    def __init__(self, **kw):
        super().__init__(kind="loop_sd", **kw)

    def __call__(self, data_path, out_dir, **kw):
        m = super().__call__(data_path, out_dir, **kw)
        n = len(self.calls)
        return {**m, "heldout_kl_before": 0.07, "heldout_kl_after": 0.07 - 0.01 * n,
                "heldout_after": {"kl_teacher_adapter_to_base": 0.001 * n, "to_base_teacher": {"per_rollout": [1.0]}},
                "rounds": [{"round": 1, "loss_last": 0.25, "heldout": {"per_rollout": [0.1] * 50}}]}


def train_env(tmp_path, change=lambda d: None, strategy=lambda s: None, n_tasks=6):
    def small(d):
        d["track_b"]["train"].update(rounds=1, steps_per_round=7, heldout_tasks=2)
        change(d)

    env = Env(tmp_path, small, strategy)
    for i in range(n_tasks):
        t = env.task(f"t{i}")
        env.student_sample(t, 0, t.task_id.upper() if i % 3 == 0 else "wrong")  # every third task: one right answer
        env.student_sample(t, 1, "wrong")
    solved = env.task("easy")
    env.student_sample(solved, 0, "EASY")
    env.student_sample(solved, 1, "EASY")
    selected = env.rt.artifacts.put_bytes(b"")
    return env, TrainInput(selected_set_ref=selected, parent_ckpt=env.base, learning_rate=1e-4, lr_scale=1.0)


def test_train_one_round_of_loop_sd_on_student_rollouts(tmp_path):
    env, inp = train_env(tmp_path)
    trainer = LoopSD()
    ctx = env.ctx(State.TRAIN)
    out = trackb.train_trackb(env.rt, ctx, inp, tb=env.tb, trainers={"loop_sd": trainer})
    (call,) = trainer.calls
    # the trainer's arguments: 1-pass student, 3-pass BASE teacher, one round of the configured steps
    assert (call["student_passes"], call["teacher_passes"], call["teacher"], call["rounds"]) == (1, 3, "base", 1)
    assert call["steps"] == 7 and call["lr"] == 1e-4 and call["base"] == BASE_MODEL and call["init_adapter"] is None
    assert call["seed"] == derive_seed(ctx.seed, "round", 1)
    # data: the STUDENT stage's own samples of the frontier tasks (never the always-solved one), no request
    assert env.calls == []
    train_ids = {r["id"].split(":")[0] for r in call["rollouts"]}
    held = ls.load_loop_data(call["heldout_path"])
    held_ids = {r.id.split(":")[0] for r in held}
    assert len(held_ids) == 2 and len(train_ids) == 4 and not train_ids & held_ids
    assert train_ids | held_ids == {f"t{i}" for i in range(6)}
    assert len(call["rollouts"]) == 8 and all(r["reasoning_effort"] == "medium" for r in call["rollouts"])
    assert all(isinstance(r, ls.Rollout) for r in ls.load_loop_data(call["rollouts_path"]))
    # result: installed under its hash, converted, hashes as BUILD computes them
    sha = out.adapter_hash
    assert out.adapter_path == f"{adapter_rel(sha)}/peft" and out.n_steps == 7 and out.final_loss == 0.25
    assert (env.rt.ckpt_dir / out.adapter_path / "adapter_model.safetensors").is_file()
    assert (env.rt.adapter_dir(sha) / "vllm" / "convert.json").is_file()
    assert out.served_hash and out.master_hash == content_hash({"base": BASE_MODEL, "adapter": sha})
    rec = json.loads((env.rt.adapter_dir(sha) / "train_record.json").read_text())
    assert (rec["track"], rec["loss"], rec["loop_teacher"], rec["student_passes"], rec["teacher_passes"]) == (
        "B", "loop_sd", "base", 1, 3)
    assert rec["substeps"] == ["tasks", "r1.rollouts", "r1.train"]
    assert rec["rounds"]["rounds"][0]["rollouts"]["source"] == "student_stage"
    assert rec["rounds"]["rounds"][0]["heldout_kl_after"] == pytest.approx(0.06)
    assert "per_rollout" not in json.dumps(rec)  # the sub-step keeps scalars only
    # a rerun repeats nothing
    again = trackb.train_trackb(env.rt, ctx, inp, tb=env.tb, trainers={"loop_sd": trainer})
    assert again == out and len(trainer.calls) == 1


def test_train_rounds_resample_from_the_student_replicas_and_go_on_to_the_last_round(tmp_path):
    """Review of 2026-12-07: the rounds do not stop on a probe plateau; the latest weights are the result and the
    best-probe round is recorded beside it. Stopping on a plateau is an explicit choice (stop.params.early_stop)."""
    def strategy(s, early=False):
        s["train"]["params"] = {"rounds": 3, "rollouts_per_task": 1, "loss": "sft", "loop_teacher": "snapshot",
                                "top_k": 64, "loop_sd": {"max_output_tokens": 99}}
        s["stop"]["params"] = {"patience": 1, **({"early_stop": True} if early else {})}

    def run(root, early):
        env, inp = train_env(root, strategy=lambda s: strategy(s, early))
        from rsi.pipeline import rollout as ro

        ctx = env.ctx(State.TRAIN)
        probe = {t.task_id: t.verifier_spec["answer"] for t in ro.probe_tasks(derive_seed(ctx.seed, "probe"), 2)}
        probed: list[str] = []

        def answer(call):
            if call["task_id"] in probe:  # the first adapter probed is the good one
                if call["model"] not in probed:
                    probed.append(call["model"])
                return str(probe[call["task_id"]]) if call["model"] == probed[0] else "-987654321"
            return "resampled"

        env.answer = answer
        trainer = LoopSD()
        out = trackb.train_trackb(env.rt, ctx, inp, tb=env.tb, trainers={"loop_sd": trainer})
        return env, trainer, out, probe, probed

    env, trainer, out, probe, probed = run(tmp_path, early=False)
    # the strategy overrides the section; a Track A loss in it is ignored and noted
    assert len(trainer.calls) == 3  # rounds 2 and 3 probed worse than round 1: every round runs all the same
    r1, r2, r3 = trainer.calls
    assert (r1["teacher"], r1["top_k"], r1["max_output_tokens"]) == ("snapshot", 64, 99)
    sha1 = trt.tensors_sha256(Path(r1["out_dir"]) / "adapter")
    sha2 = trt.tensors_sha256(Path(r2["out_dir"]) / "adapter")
    sha3 = trt.tensors_sha256(Path(r3["out_dir"]) / "adapter")
    assert r2["init_adapter"] == env.rt.ckpt_dir / adapter_rel(sha1) / "peft"  # continues from round 1
    assert r3["init_adapter"] == env.rt.ckpt_dir / adapter_rel(sha2) / "peft"  # ... and round 3 from round 2
    assert r1["heldout_path"] == r2["heldout_path"] == r3["heldout_path"]  # the same held-out rollouts every round
    assert {r["answer"] for r in r2["rollouts"]} == {"resampled"} and len(r2["rollouts"]) == 4
    assert {r["id"].split(":")[1] for r in r2["rollouts"]} == {"r2"}
    # rounds 2 and 3 were sampled from the adapter before them on the STUDENT-pass replicas, at the standard config
    sampled = [c for c in env.calls if c["task_id"] not in probe]
    assert {c["urls"] for c in env.calls} == {STUDENT_URLS}
    assert {c["model"] for c in sampled} == {adapter_name(sha1), adapter_name(sha2)} and len(sampled) == 8
    assert {c["config"] for c in sampled} == {env.rt.standard}
    assert probed == [adapter_name(sha1), adapter_name(sha2), adapter_name(sha3)]
    for url in STUDENT_URLS:  # ... after that adapter was loaded into them
        assert ("load", adapter_name(sha1), f"/ckpt/{adapter_rel(sha1)}/vllm") in env.replicas[url].calls
    assert env.served(TEACHER_URLS) == [set(), set()]  # TRAIN never touches the teacher-pass replicas
    assert out.adapter_hash == sha3  # the latest weights, not the best-probe round
    rec = json.loads((env.rt.adapter_dir(sha3) / "train_record.json").read_text())
    first, second, third = rec["rounds"]["probe_scores"]
    assert first > second == third == 0.0 and rec["rounds"]["stopped"] == "all rounds done"
    assert rec["rounds"]["best_probe_adapter"] == sha1 and rec["rounds"]["last_adapter"] == sha3
    assert rec["loss"] == "loop_sd" and "not a Track B loss" in rec["notes"][0]
    # with early_stop the rounds stop after round 2 (patience 1); the result is still the latest weights
    env_e, trainer_e, out_e, _, _ = run(tmp_path / "early", early=True)
    assert len(trainer_e.calls) == 2
    assert out_e.adapter_hash == trt.tensors_sha256(Path(trainer_e.calls[1]["out_dir"]) / "adapter")
    assert rec["substeps"] == ["tasks"] + [f"r{r}.{s}" for r in (1, 2, 3) for s in ("rollouts", "train", "probe")]


def test_train_hands_over_between_the_containers(tmp_path):
    env, inp = train_env(tmp_path, lambda d: d["track_b"]["train"].update(rounds=2))
    trainer = LoopSD()
    run = lambda container: trackb.train_trackb(  # noqa: E731
        env.rt, dataclasses.replace(ctx, container=container), inp, tb=env.tb, trainers={"loop_sd": trainer})
    ctx = env.ctx(State.TRAIN)
    with pytest.raises(NeedsContainer) as e:  # the data comes from the registry; training needs torch
        run("dev")
    assert e.value.container == "train" and trainer.calls == []
    with pytest.raises(NeedsContainer) as e:  # trained; the probe needs the servers
        run("train")
    assert e.value.container == "dev" and len(trainer.calls) == 1
    with pytest.raises(NeedsContainer) as e:  # probed and re-sampled; round 2 trains
        run("dev")
    assert e.value.container == "train" and len(trainer.calls) == 1
    with pytest.raises(NeedsContainer):
        run("train")
    out = run("dev")
    assert len(trainer.calls) == 2 and out.n_steps == 14


def test_train_then_sft_at_the_student_pass_count(tmp_path):
    def strategy(s):
        s["train"]["params"] = {"epochs": 2, "sft": {"lr": 5e-5}}

    env, inp = train_env(tmp_path, lambda d: d["track_b"]["train"].update(loss="loop_sd_then_sft"), strategy)
    examples = [{"id": "e1", "messages": [{"role": "user", "content": "q"}], "answer": "a"}]
    inp = inp.model_copy(update={"selected_set_ref": env.rt.artifacts.put_bytes(
        "".join(json.dumps(e) + "\n" for e in examples).encode()), "lr_scale": 0.5})
    loop, sft = LoopSD(), FakeTrainer()
    out = trackb.train_trackb(env.rt, env.ctx(State.TRAIN), inp, tb=env.tb, trainers={"loop_sd": loop, "sft": sft})
    (call,) = sft.calls
    sha_loop = trt.tensors_sha256(Path(loop.calls[0]["out_dir"]) / "adapter")
    assert call["passes"] == 1 and call["base"] == BASE_MODEL and call["epochs"] == 2
    assert call["init_adapter"] == env.rt.ckpt_dir / adapter_rel(sha_loop) / "peft"  # SFT continues the distilled adapter
    assert call["lr"] == pytest.approx(2.5e-5) and call["n_examples"] == 1  # the trainer's own lr, scaled for the retry
    assert out.adapter_hash != sha_loop and out.n_steps == 7 + 3
    rec = json.loads((env.rt.adapter_dir(out.adapter_hash) / "train_record.json").read_text())
    assert [p["name"] for p in rec["phases"]] == ["r1", "sft"]
    # an empty selected set: the distilled adapter is the result, and the record says why
    env2, inp2 = train_env(tmp_path / "second", lambda d: d["track_b"]["train"].update(loss="loop_sd_then_sft"))
    sft2 = FakeTrainer()
    out2 = trackb.train_trackb(env2.rt, env2.ctx(State.TRAIN), inp2, tb=env2.tb,
                               trainers={"loop_sd": LoopSD(), "sft": sft2})
    rec2 = json.loads((env2.rt.adapter_dir(out2.adapter_hash) / "train_record.json").read_text())
    assert sft2.calls == [] and "SFT phase was skipped" in rec2["notes"][0]


def test_train_continues_the_parent_adapter_and_fails_without_rollouts(tmp_path):
    env, inp = train_env(tmp_path)
    ckpt, sha = env.adapter_ckpt(9)
    t = env.task("later")
    env.student_sample(t, 0, "wrong", ckpt=ckpt)
    env.student_sample(t, 1, "wrong", ckpt=ckpt)
    trainer = LoopSD()
    ctx = env.ctx(State.TRAIN, parent=ckpt)
    out = trackb.train_trackb(env.rt, ctx, inp.model_copy(update={"parent_ckpt": ckpt}), tb=env.tb,
                              trainers={"loop_sd": trainer})
    (call,) = trainer.calls
    assert call["init_adapter"] == env.rt.adapter_dir(sha) / "peft" and call["rank"] == 16
    assert {r["id"].split(":")[0] for r in call["rollouts"]} == {"later"}  # only that checkpoint's own rollouts
    assert call["heldout_path"] is None  # a single task: nothing is held out
    assert out.adapter_hash != sha
    # nothing to distil on: a clear failure, before any training
    empty = Env(tmp_path / "empty")
    with pytest.raises(StageFailure, match="no student rollout"):
        trackb.train_trackb(empty.rt, empty.ctx(State.TRAIN), inp.model_copy(update={"parent_ckpt": empty.base}),
                            tb=empty.tb, trainers={"loop_sd": LoopSD()})
    # an adapter keeps its rank between generations
    other, inp3 = train_env(tmp_path / "rank", strategy=lambda s: s["train"].update(params={"rank": 8}))
    ck, _ = other.adapter_ckpt(4)
    with pytest.raises(StageFailure, match="rank"):
        trackb.train_trackb(other.rt, other.ctx(State.TRAIN, parent=ck), inp3.model_copy(update={"parent_ckpt": ck}),
                            tb=other.tb, trainers={"loop_sd": LoopSD()})


def test_train_plan_merges_section_and_strategy(tmp_path):
    env = Env(tmp_path)
    plan = trackb.train_plan(env.cfg, env.spec, BASE_MODEL)
    assert (plan.loss, plan.loop_teacher, plan.rounds, plan.steps_per_round) == ("loop_sd", "base", 3, 200)
    assert plan.shared == {"base": BASE_MODEL} and plan.rank is None and plan.top_k is None and plan.notes == ()
    spec = env.spec.model_copy(update={"train": env.spec.train.model_copy(update={"params": {
        "loss": "loop_sd_then_sft", "rounds": 5, "steps_per_round": 50, "lora_rank": 32, "max_seq_len": 2048,
        "batch_size": 2, "est_gpu_s": 600}})})
    plan = trackb.train_plan(env.cfg, spec, BASE_MODEL)
    assert (plan.loss, plan.rounds, plan.steps_per_round, plan.rank, plan.est_gpu_s) == (
        "loop_sd_then_sft", 5, 50, 32, 600.0)
    assert plan.shared == {"base": BASE_MODEL, "max_seq_len": 2048} and plan.sft == {"batch_size": 2}
    for bad in ({"rounds": 0}, {"rounds": "3"}, {"loop_teacher": "ema"}, {"rank": 8, "lora_rank": 16},
                {"loop_sd": [1]}, {"top_k": 0}):
        with pytest.raises(StageFailure):
            trackb.train_plan(env.cfg, env.spec.model_copy(update={"train": env.spec.train.model_copy(
                update={"params": bad})}), BASE_MODEL)


def test_sft_at_passes_sets_the_count_for_the_whole_training(monkeypatch, tmp_path):
    from rsi.train import sft

    class Inkling2LoopTextModel:  # found by class name
        def __init__(self):
            self.config = SimpleNamespace(loop_num_passes=3)

        def modules(self):
            yield self

    seen = {}

    def load_model(base, **kw):
        return Inkling2LoopTextModel(), "tok", {"base": base}

    def train_sft(examples_path, out_dir, *, base, **kw):
        model, _, info = trt.load_model(base, max_seq_len=64, rank=16)
        seen.update(passes=lu.get_passes(model), info=info, kw=kw)
        return {"kind": "sft", "steps": 3}

    monkeypatch.setattr(trt, "load_model", load_model)
    monkeypatch.setattr(sft, "train_sft", train_sft)
    m = trackb.train_sft_at_passes("ex.jsonl", tmp_path, passes=1, base="b", lr=1e-4)
    assert seen["passes"] == 1 and seen["info"]["loop_num_passes_default"] == 3 and seen["kw"] == {"lr": 1e-4}
    assert m == {"kind": "sft", "steps": 3, "loop_num_passes": 1}
    assert trt.load_model is load_model  # the wrapper is gone afterwards
    # a trainer that does not load through the runtime would train at the default count: refused
    monkeypatch.setattr(sft, "train_sft", lambda *a, **k: {"kind": "sft"})
    with pytest.raises(RuntimeError, match="was not applied"):
        trackb.train_sft_at_passes("ex.jsonl", tmp_path, passes=1)

    def failing(*a, **k):
        raise FloatingPointError("nan")

    monkeypatch.setattr(sft, "train_sft", failing)
    with pytest.raises(FloatingPointError):
        trackb.train_sft_at_passes("ex.jsonl", tmp_path, passes=1)
    assert trt.load_model is load_model
    with pytest.raises(ValueError):
        trackb.train_sft_at_passes("ex.jsonl", tmp_path, passes=0)


# =============================================================================== BUILD

def trained_adapter(env, fill=21) -> tuple[str, str]:
    tmp = env.root / "tmp" / f"cand{fill}"
    write_adapter(tmp, fill=fill)
    sha = trt.tensors_sha256(tmp)
    trackb.install_adapter(tmp, env.rt.ckpt_dir / adapter_rel(sha) / "peft")
    return sha, f"{adapter_rel(sha)}/peft"


def test_build_loads_the_candidate_into_both_groups(tmp_path):
    env = Env(tmp_path)
    parent, parent_sha = env.adapter_ckpt(3)
    sha, path = trained_adapter(env)
    ctx = env.ctx(State.BUILD, parent=parent)
    out = trackb.build_trackb(env.rt, ctx, BuildInput(parent_ckpt=parent, adapter_hash=sha, adapter_path=path),
                              tb=env.tb)
    want = {adapter_name(sha), adapter_name(parent_sha)}
    assert env.served(STUDENT_URLS) == [want, want] and env.served(TEACHER_URLS) == [want, want]
    assert out.served_path == f"/ckpt/{adapter_rel(sha)}/vllm" and out.master_hash and out.served_hash
    for replica in env.replicas.values():  # loaded from the converted directory
        assert ("load", adapter_name(sha), out.served_path) in replica.calls
    assert trackb.build_groups(env.cfg) == [1, 3]


def test_build_leaves_the_teacher_group_alone_when_nothing_there_needs_the_adapter(tmp_path):
    env = Env(tmp_path, lambda d: d["track_b"]["eval"].update(teacher_passes_check=False))
    sha, path = trained_adapter(env)
    assert trackb.build_groups(env.cfg) == [1]
    trackb.build_trackb(env.rt, env.ctx(State.BUILD), BuildInput(parent_ckpt=env.base, adapter_hash=sha,
                                                                 adapter_path=path), tb=env.tb)
    assert env.served(STUDENT_URLS) == [{adapter_name(sha)}] * 2 and env.served(TEACHER_URLS) == [set(), set()]
    assert trackb.build_groups(env.cfg.model_copy(update={"teacher_weights": "adapter"})) == [1, 3]
    with pytest.raises(StageFailure, match="cannot convert"):
        trackb.build_trackb(env.rt, env.ctx(State.BUILD), BuildInput(
            parent_ckpt=env.base, adapter_hash="f" * 64, adapter_path="adapters/ffffffffffffffff/peft"), tb=env.tb)


# =============================================================================== TEACH: level 5

class Scripted:
    """A completion client that answers from a list and records its requests."""

    def __init__(self, answers, tokens=50):
        self.answers, self.tokens, self.calls = list(answers), tokens, []

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", messages=None,
                       tools=None):
        self.calls.append(dict(config=config, seed=seed, role=role, level=level, ckpt=ckpt))
        text = self.answers.pop(0) if self.answers else "wrong"
        return Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                 seed=seed),
                       task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
                       out_tokens=min(self.tokens, config.max_tokens), wall_s=1.0, gpu_s=1.0, seed=seed)


TASK = Task(task_id="q", gen=0, domain="math", kind="deduction", prompt="What is q?",
            verifier_spec={"type": "exact", "answer": "Q"}, proposer_ckpt="g0", seed=0)


def verify(task, text):
    ok = text == task.verifier_spec["answer"]
    return Verdict(attempt_id="", passed=ok, verifier_id="t", verifier_version="1", evidence_hash=text,
                   flags=() if ok else ("wrong_answer",))


def l5(steps, **kw):
    kw = {"seed": 5, "budget_tokens": 10_000, "reasoning_effort": 0.7, "max_tokens": 200, **kw}
    return asyncio.run(trackb.more_passes(steps, TASK, verify, **kw))


def test_more_passes_runs_the_steps_in_order_until_one_is_verified():
    three, five, cd = Scripted(["wrong", "wrong"]), Scripted(["wrong", "Q", "never"]), Scripted(["Q"])
    steps = [trackb.PassStep("passes3", three, "base", 3, samples=2), trackb.PassStep("passes5", five, "base", 5, 3),
             trackb.PassStep("loopcd", cd, "base", 3)]
    res = l5(steps)
    assert res.solved and res.winner.text == "Q" and res.stop_reason == "solved"
    assert (res.start_level, res.final_level) == (5, 5)
    assert len(three.calls) == 2 and len(five.calls) == 3 and cd.calls == []  # stops at the first verified step
    assert [v.passed for v in res.verdicts] == [False, False, False, True, False]
    assert res.total_tokens == 250 and len(res.revision_of) == 5
    # every attempt: teacher role, level 5, the step's pass count in its config, the step's checkpoint
    for a, passes in zip(res.attempts, (3, 3, 5, 5, 5)):
        assert (a.role, a.level, a.ckpt, a.config.loop_num_passes) == (Role.teacher, 5, "base", passes)
        assert a.config.reasoning_effort == 0.7 and a.config.max_tokens == 200
    # the steps draw different seeds, so two steps at the same pass count never share an attempt id
    assert not {c["seed"] for c in three.calls} & {c["seed"] for c in five.calls}
    same = [trackb.PassStep("passes3", Scripted([]), "base", 3), trackb.PassStep("loopcd", Scripted([]), "base", 3)]
    res = l5(same)
    assert not res.solved and res.stop_reason == "exhausted" and len({a.attempt_id for a in res.attempts}) == 2
    assert l5(same).attempts[0].attempt_id == res.attempts[0].attempt_id  # ... and are reproducible
    with pytest.raises(ValueError, match="distinct names"):
        l5([same[0], same[0]])
    with pytest.raises(ValueError):
        l5([])


def test_more_passes_keeps_the_token_budget_and_fails_cut_off_answers():
    client = Scripted(["Q"] * 9, tokens=200)  # every answer hits the cap: failed without verification
    res = l5([trackb.PassStep("passes3", client, "base", 3, samples=4)], budget_tokens=700)
    assert not res.solved and res.stop_reason == "budget" and res.total_tokens <= 700
    assert all(v.flags == ("truncated",) for v in res.verdicts)
    later = Scripted(["Q"])
    res = l5([trackb.PassStep("passes3", Scripted([], tokens=150), "base", 3, samples=2),
              trackb.PassStep("passes5", later, "base", 5)], budget_tokens=400)
    assert res.stop_reason == "budget" and later.calls == []  # 100 tokens left: below the smallest request
    assert l5([trackb.PassStep("passes3", later, "base", 3)], budget_tokens=0).stop_reason == "budget"


def test_merge_results_continues_a_ladder_result():
    first = asyncio.run(ladder.solve(Scripted(["wrong"] * 4), TASK, verify, ckpt="g1", seed=1, budget_tokens=5000,
                                     policy=ladder.LadderPolicy(start_level=2, max_level=2, k_schedule=(2,),
                                                                max_tokens=200)))
    more = l5([trackb.PassStep("passes3", Scripted(["Q"]), "base", 3)])
    merged = trackb.merge_results(first, more)
    assert merged.solved and merged.winner is more.winner and merged.stop_reason == "solved"
    assert (merged.start_level, merged.final_level) == (2, 5)
    assert merged.attempts == first.attempts + more.attempts and merged.total_tokens == 150
    assert [a.level for a in merged.attempts] == [2, 2, 5] and len(merged.revision_of) == 3
    assert [v.passed for v in merged.verdicts] == [False, False, True]


def test_stage_level_five_asks_the_teacher_pass_replicas_with_base_weights(tmp_path):
    env = Env(tmp_path, lambda d: d["track_b"]["teach"].update(more_passes=[{"passes": 3, "samples": 2}]))
    ckpt, sha = env.adapter_ckpt(3)
    t = env.task("hard")
    ctx = env.ctx(State.TEACH, parent=ckpt)
    env.answer = lambda call: "HARD" if call["index"] == 1 else "wrong"  # the second request of a client is right
    more = trackb.MorePasses(env.tb, ctx)
    more.prepare()
    assert env.served(TEACHER_URLS) == [set(), set()] and more.enabled
    unsolved = dataclasses.replace(trackb._no_attempt("hard", "exhausted"), start_level=2, final_level=3,
                                   total_tokens=1000)

    async def main():
        try:
            return await more.extend(unsolved, t, lambda task, text: env.rt.verify(task, text), seed=ctx.seed,
                                     budget_tokens=4000)
        finally:
            await more.aclose()

    res = asyncio.run(main())
    more.raise_if_exceeded()
    assert res.solved and res.winner.text == "HARD" and (res.start_level, res.final_level) == (2, 5)
    assert res.total_tokens == 1000 + 80
    assert {(c["urls"], c["model"], c["ckpt"], c["level"]) for c in env.calls} == {(TEACHER_URLS, BASE_MODEL, env.base, 5)}
    assert {c["config"].loop_num_passes for c in env.calls} == {3}
    # the attempts are records of the generation, under the base checkpoint that produced them
    stored = [env.rt.registry.get(Attempt, a.attempt_id) for a in res.attempts]
    assert stored == list(res.attempts) and {a.ckpt for a in stored} == {env.base}
    # a solved result, or one out of budget, is not touched
    solved = dataclasses.replace(unsolved, solved=True)
    assert asyncio.run(more.extend(solved, t, verify, seed=1, budget_tokens=4000)) is solved
    spent = dataclasses.replace(unsolved, stop_reason="budget")
    assert asyncio.run(more.extend(spent, t, verify, seed=1, budget_tokens=4000)) is spent


def test_stage_level_five_with_the_adapter_and_without_steps(tmp_path):
    env = Env(tmp_path, lambda d: d["track_b"].update(teacher_weights="adapter"))
    ckpt, sha = env.adapter_ckpt(3)
    ctx = env.ctx(State.TEACH, parent=ckpt)
    env.answer = lambda call: "wrong"
    more = trackb.MorePasses(env.tb, ctx, params={"max_tokens": 300, "reasoning_effort": 0.9})
    more.prepare()
    assert env.served(TEACHER_URLS) == [{adapter_name(sha)}] * 2  # the adapter is loaded there too
    t = env.task("hard")
    res = asyncio.run(more.extend(trackb._no_attempt("hard", "exhausted"), t, verify, seed=1, budget_tokens=4000))
    assert not res.solved and len(res.attempts) == 1
    (call,) = env.calls
    assert (call["urls"], call["model"], call["ckpt"]) == (TEACHER_URLS, adapter_name(sha), ckpt)
    assert (call["config"].max_tokens, call["config"].reasoning_effort) == (300, 0.9)
    off = Env(tmp_path / "off", lambda d: d["track_b"]["teach"].update(more_passes=[]))
    none = trackb.MorePasses(off.tb, off.ctx(State.TEACH))
    none.prepare()
    start = trackb._no_attempt("hard", "exhausted")
    assert not none.enabled and asyncio.run(none.extend(start, t, verify, seed=1, budget_tokens=9)) is start


# =============================================================================== TEACH: LoopCD

class FakeLoopCD:
    """Stands in for `rsi.teacher.loopcd.LoopCDClient`: answers from `answer(task_id, seed)`."""

    made: list = []

    def __init__(self, decode, adapter, answer):
        self.decode, self.adapter, self.answer, self.calls, self.closed = decode, adapter, answer, [], False
        FakeLoopCD.made.append(self)

    async def complete_full(self, *, task_id, prompt, config, seed, role, level, ckpt, **kw):
        self.calls.append(dict(task_id=task_id, prompt=prompt, config=config, seed=seed))
        text = self.answer(task_id, len(self.calls))
        if isinstance(text, Exception):
            raise text
        att = Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                seed=seed),
                      task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
                      out_tokens=60, wall_s=2.0, gpu_s=1.0, seed=seed)
        return Completion(attempt=att, reasoning="contrast", finish_reason="stop", usage={"omega_mean": 1.5})

    async def aclose(self):
        self.closed = True


def summary(solved=False, tokens=1000):
    return {"solved": solved, "winner": "w" if solved else None, "attempts": ["a1"], "passed": [solved],
            "total_tokens": tokens, "start_level": 2, "final_level": 3, "stop_reason": "solved" if solved else "exhausted",
            "n_errors": 0, "levels": [2], "revision_of": [None], "family": "azr"}


def loopcd_env(tmp_path, **settings):
    env = Env(tmp_path, lambda d: d["track_b"]["teach"]["loopcd"].update(enabled=True, samples=2, omega=1.5,
                                                                         **settings))
    tasks = [env.task(n) for n in ("one", "two", "done", "broke")]
    results = {"one": summary(), "two": summary(), "done": summary(solved=True), "broke": summary(tokens=3900)}
    FakeLoopCD.made = []
    return env, tasks, results


def test_loopcd_teach_generates_for_the_unsolved_and_verifies(tmp_path):
    env, tasks, results = loopcd_env(tmp_path)
    ctx = env.ctx(State.TEACH)
    factory = lambda decode, adapter: FakeLoopCD(decode, adapter, lambda tid, n: "ONE" if tid == "one" else "bad")  # noqa: E731
    before = json.dumps(results, sort_keys=True)
    out = trackb.loopcd_teach(env.rt, ctx, tasks, results, b_max_tokens=4000, tb=env.tb, client_factory=factory)
    assert json.dumps(results, sort_keys=True) == before  # the input is not modified
    (client,) = FakeLoopCD.made
    # only the unsolved tasks with budget left: "done" is solved, "broke" has 100 tokens for 2 samples
    assert sorted(c["task_id"] for c in client.calls) == ["one", "one", "two", "two"] and client.closed
    assert (client.decode.mode, client.decode.pass_counts, client.decode.omega) == ("loopcd", (1, 3), 1.5)
    assert client.decode.use_adapter is False and client.adapter is None and client.decode.cache == "none"
    cfg = client.calls[0]["config"]
    assert (cfg.loop_num_passes, cfg.max_tokens, cfg.reasoning_effort) == (3, 1000, 0.7)
    assert len({c["seed"] for c in client.calls}) == 4 and client.calls[0]["prompt"] == "What is one?"
    one, two = out["one"], out["two"]
    assert one["solved"] and one["stop_reason"] == "solved" and one["final_level"] == 5
    assert one["winner"] == one["attempts"][1] and one["passed"] == [False, True, True]
    assert one["levels"] == [2, 5, 5] and one["revision_of"] == [None, None, None] and one["total_tokens"] == 1120
    assert one["loopcd"]["attempts"] == one["attempts"][1:] and one["loopcd"]["omega"] == 1.5
    assert not two["solved"] and two["passed"] == [False, False, False] and two["winner"] is None
    assert out["done"] == results["done"] and out["broke"] == results["broke"] and one["family"] == "azr"
    # the attempts, their reasoning and their verdicts are records of the generation
    att = env.rt.registry.get(Attempt, one["winner"])
    assert (att.role, att.level, att.ckpt, att.text) == (Role.teacher, 5, env.base, "ONE")
    assert env.rt.extras.load(0, [att.attempt_id])[att.attempt_id]["reasoning"] == "contrast"
    assert env.rt.verdict_index(0)[att.attempt_id].passed
    # a rerun generates nothing again
    again = trackb.loopcd_teach(env.rt, ctx, tasks, results, b_max_tokens=4000, tb=env.tb, client_factory=factory)
    assert again == out and len(FakeLoopCD.made) == 1


def test_loopcd_teach_is_split_between_the_containers(tmp_path):
    env, tasks, results = loopcd_env(tmp_path)
    ctx = env.ctx(State.TEACH)
    factory = lambda decode, adapter: FakeLoopCD(decode, adapter, lambda tid, n: "TWO")  # noqa: E731
    run = lambda container: trackb.loopcd_teach(  # noqa: E731
        env.rt, dataclasses.replace(ctx, container=container), tasks, results, b_max_tokens=4000, tb=env.tb,
        client_factory=factory)
    with pytest.raises(NeedsContainer) as e:
        run("dev")
    assert e.value.container == "train" and FakeLoopCD.made == []
    with pytest.raises(NeedsContainer) as e:  # generated; the sandbox is in the dev image
        run("train")
    assert e.value.container == "dev" and len(FakeLoopCD.made) == 1
    assert [a for a in env.rt.registry.iter_records(Attempt, 0) if a.level == 5] == []  # nothing recorded yet
    out = run("dev")
    assert out["two"]["solved"] and len(FakeLoopCD.made) == 1


def test_loopcd_teach_disabled_adapter_weights_and_failures(tmp_path):
    off = Env(tmp_path / "off")
    results = {"x": summary()}
    assert trackb.loopcd_teach(off.rt, off.ctx(State.TEACH), [off.task("x")], results, b_max_tokens=4000,
                               tb=off.tb) == results
    env = Env(tmp_path / "adapter", lambda d: (d["track_b"].update(teacher_weights="adapter"),
                                               d["track_b"]["teach"]["loopcd"].update(enabled=True)))
    ckpt, sha = env.adapter_ckpt(3)
    FakeLoopCD.made = []
    out = trackb.loopcd_teach(
        env.rt, env.ctx(State.TEACH, parent=ckpt), [env.task("x")], results, b_max_tokens=4000, tb=env.tb,
        client_factory=lambda decode, adapter: FakeLoopCD(decode, adapter, lambda tid, n: "X"))
    (client,) = FakeLoopCD.made
    assert client.decode.use_adapter and client.adapter == env.rt.adapter_dir(sha) / "peft"
    assert env.rt.registry.get(Attempt, out["x"]["winner"]).ckpt == ckpt
    with pytest.raises(StageFailure, match="every LoopCD generation failed"):
        trackb.loopcd_teach(
            env.rt, env.ctx(State.TEACH, parent=ckpt), [env.task("y")], {"y": summary()}, b_max_tokens=4000,
            tb=env.tb, client_factory=lambda d, a: FakeLoopCD(d, a, lambda tid, n: RuntimeError("out of memory")))


# =============================================================================== EVAL and PROMOTE

def gate_tasks(n=6):
    return [Task(task_id=f"g{i}", gen=0, domain="alpha" if i % 2 else "beta", kind="exact", prompt=f"gate {i}",
                 verifier_spec={"type": "exact", "answer": i, "template": f"tpl{i % 3}"}, proposer_ckpt="gen",
                 seed=i) for i in range(n)]


def eval_env(tmp_path, change=lambda d: None, cand_right=lambda i: True, parent_right=lambda i: True,
             base_right=lambda i: True, parent_is_base=False):
    env = Env(tmp_path, change)
    parent, parent_sha = (env.base, None) if parent_is_base else env.adapter_ckpt(3)
    cand, cand_sha = env.adapter_ckpt(8, parent=parent)
    right = {adapter_name(cand_sha): cand_right, BASE_MODEL: base_right}
    if not parent_is_base:
        right[adapter_name(parent_sha)] = parent_right
    env.answer = lambda call: str(int(call["task_id"][1:]) if right[call["model"]](int(call["task_id"][1:])) else -1)
    inp = EvalInput(ckpt_id=cand, served_hash="s8", served_path="/ckpt/x", parent_ckpt=parent,
                    best_ancestor_ckpt=None, gate_seed=1, inference_seeds=(11, 12), items_per_domain=3,
                    inference=env.rt.standard)
    return env, inp, (cand_sha, parent_sha)


def test_eval_at_the_teacher_pass_count(tmp_path):
    env, inp, (cand_sha, parent_sha) = eval_env(tmp_path, cand_right=lambda i: i != 0)
    ctx = env.ctx(State.EVAL, parent=inp.parent_ckpt)
    side = trackb.eval_teacher_passes(env.rt, ctx, inp, gate_tasks(), cand_results_ref="c" * 64, tb=env.tb)
    assert (side["passes"], side["student_passes"], side["required"]) == (3, 1, True)
    assert side["models"]["cand"]["accuracy"] == pytest.approx(5 / 6) and side["models"]["parent"]["accuracy"] == 1.0
    assert side["models"]["cand"]["model"] == adapter_name(cand_sha) and side["models"]["cand"]["n"] == 12
    # candidate, parent and the base weights (the anchor: the parent has an adapter) were asked on the
    # TEACHER-pass replicas, same tasks and seeds, config marked with the count
    assert {c["urls"] for c in env.calls} == {TEACHER_URLS} and len(env.calls) == 36
    assert {c["model"] for c in env.calls} == {adapter_name(cand_sha), adapter_name(parent_sha), BASE_MODEL}
    assert side["models"]["base"]["ckpt"] == env.base and side["models"]["base"]["model"] == BASE_MODEL
    assert {c["config"] for c in env.calls} == {trackb.inference_at(env.rt.standard, 3)}
    assert {c["seed"] for c in env.calls} == {11, 12}
    assert env.served(TEACHER_URLS) == [{adapter_name(cand_sha), adapter_name(parent_sha)}] * 2
    assert env.served(STUDENT_URLS) == [set(), set()]
    # the pointer PROMOTE reads, and the results behind it
    path = trackb.teacher_eval_path(env.rt.artifacts, "c" * 64)
    assert json.loads(path.read_text()) == side
    cand = load_results(env.rt.artifacts.get_bytes(side["models"]["cand"]["results_ref"]))
    assert len(cand) == 12 and sum(r.correct for r in cand) == 10 and {r.ckpt for r in cand} == {inp.ckpt_id}
    # a rerun asks nothing again
    n = len(env.calls)
    assert trackb.eval_teacher_passes(env.rt, ctx, inp, gate_tasks(), cand_results_ref="c" * 64, tb=env.tb) == side
    assert len(env.calls) == n


def test_eval_check_can_be_switched_off_and_failed_requests_stop_it(tmp_path):
    env, inp, _ = eval_env(tmp_path, lambda d: d["track_b"]["eval"].update(teacher_passes_check=False))
    side = trackb.eval_teacher_passes(env.rt, env.ctx(State.EVAL, parent=inp.parent_ckpt), inp, gate_tasks(),
                                      cand_results_ref="d" * 64, tb=env.tb)
    assert side["required"] is False and "models" not in side and env.calls == []
    d = decide(synthetic_results(0.7), synthetic_results(0.5))
    guarded = trackb.guard_promotion(env.rt.artifacts, d, "d" * 64)
    assert guarded.promote == d.promote and guarded.check(trackb.TEACHER_CHECK).passed
    assert "disabled" in guarded.check(trackb.TEACHER_CHECK).note

    broken, inp2, _ = eval_env(tmp_path / "broken")
    broken.answer = lambda call: RuntimeError("connection refused")
    with pytest.raises(StageFailure, match="at 3 passes"):
        trackb.eval_teacher_passes(broken.rt, broken.ctx(State.EVAL, parent=inp2.parent_ckpt), inp2, gate_tasks(),
                                   cand_results_ref="e" * 64, tb=broken.tb)
    assert not trackb.teacher_eval_path(broken.rt.artifacts, "e" * 64).exists()


def test_promotion_needs_non_inferiority_at_the_teacher_pass_count(tmp_path):
    better, same, worse = synthetic_results(0.7), synthetic_results(0.5), synthetic_results(0.3)
    plain = decide(better, same)
    assert plain.promote and plain.branch == "main"  # the student-pass half of E5
    ok = trackb.decide_trackb(better, same, same, same, teacher_passes=3)
    assert ok.promote and ok.branch == "main" and ok.reasons[-1] == "PROMOTE"
    check = ok.check(trackb.TEACHER_CHECK)
    assert check.passed and check.threshold == plain.config.efficiency_acc_margin and "3 passes" in check.note
    assert ok.checks[:-1] == plain.checks
    # better at one pass, but the adapter damaged the three-pass model: rejected
    bad = trackb.decide_trackb(better, same, worse, same, teacher_passes=3)
    assert not bad.promote and bad.reasons[-1] == "REJECT" and not bad.check(trackb.TEACHER_CHECK).passed
    assert any(r.startswith(f"guard failed: {trackb.TEACHER_CHECK}") for r in bad.reasons)
    assert bad.reasons.count("PROMOTE") == 0
    # the guard cannot rescue a candidate the gate rejects
    assert not trackb.decide_trackb(same, better, better, same, teacher_passes=3).promote


def test_guard_promotion_reads_what_eval_left_and_fails_closed(tmp_path):
    env, inp, _ = eval_env(tmp_path, cand_right=lambda i: False)  # the candidate fails everything at 3 passes
    ctx = env.ctx(State.EVAL, parent=inp.parent_ckpt)
    tasks = gate_tasks(24)
    trackb.eval_teacher_passes(env.rt, ctx, inp, tasks, cand_results_ref="a" * 64, tb=env.tb)
    plain = decide(synthetic_results(0.7), synthetic_results(0.5))
    guarded = trackb.guard_promotion(env.rt.artifacts, plain, "a" * 64)
    assert plain.promote and not guarded.promote and guarded.check(trackb.TEACHER_CHECK).estimate == -1.0
    # no pointer for this candidate (EVAL did not run the check): the guard does not pass
    missing = trackb.guard_promotion(env.rt.artifacts, plain, "b" * 64)
    assert not missing.promote and "no teacher-pass results" in missing.check(trackb.TEACHER_CHECK).note
    # a candidate that holds its accuracy at 3 passes passes, with both checks on record
    good, inp2, _ = eval_env(tmp_path / "good")
    trackb.eval_teacher_passes(good.rt, good.ctx(State.EVAL, parent=inp2.parent_ckpt), inp2, tasks,
                               cand_results_ref="a" * 64, tb=good.tb)
    passed = trackb.guard_promotion(good.rt.artifacts, plain, "a" * 64)
    assert passed.promote and passed.check(trackb.TEACHER_CHECK).passed
    assert passed.check(trackb.TEACHER_BASE_CHECK).passed


def test_the_base_weights_anchor_the_teacher_pass_accuracy(tmp_path):
    """Each generation may be within the margin of its parent and the chain still drift: the
    candidate is also held against the base weights at the teacher pass count."""
    tasks = gate_tasks(24)
    plain = decide(synthetic_results(0.7), synthetic_results(0.5))
    # as good as its parent, but both have lost a quarter of the tasks the base weights solve
    env, inp, _ = eval_env(tmp_path, cand_right=lambda i: i % 4 != 0, parent_right=lambda i: i % 4 != 0)
    side = trackb.eval_teacher_passes(env.rt, env.ctx(State.EVAL, parent=inp.parent_ckpt), inp, tasks,
                                      cand_results_ref="a" * 64, tb=env.tb)
    assert (side["models"]["cand"]["accuracy"], side["models"]["base"]["accuracy"]) == (0.75, 1.0)
    d = trackb.guard_promotion(env.rt.artifacts, plain, "a" * 64)
    assert d.check(trackb.TEACHER_CHECK).passed and not d.check(trackb.TEACHER_BASE_CHECK).passed
    assert not d.promote and d.reasons[-1] == "REJECT" and d.reasons.count("REJECT") == 1
    assert d.check(trackb.TEACHER_BASE_CHECK).threshold == plain.config.ancestor_margin
    # a first generation: the parent IS the base, one comparison says it all
    first, inp1, _ = eval_env(tmp_path / "first", parent_is_base=True)
    side = trackb.eval_teacher_passes(first.rt, first.ctx(State.EVAL), inp1, tasks, cand_results_ref="a" * 64,
                                      tb=first.tb)
    assert sorted(side["models"]) == ["cand", "parent"] and side["models"]["parent"]["model"] == BASE_MODEL
    d = trackb.guard_promotion(first.rt.artifacts, plain, "a" * 64)
    assert d.promote and [c.name for c in d.checks if c.name.startswith("trackb.")] == [trackb.TEACHER_CHECK]
    # the pure form of the same decision
    better, same, worse = synthetic_results(0.7), synthetic_results(0.5), synthetic_results(0.3)
    assert trackb.decide_trackb(better, same, same, same, teacher_passes=3, teacher_base=same).promote
    drifted = trackb.decide_trackb(better, same, worse, worse, teacher_passes=3, teacher_base=same)
    assert not drifted.promote and drifted.check(trackb.TEACHER_CHECK).passed


# =============================================================================== serving: the pass counts on the servers
#
# vLLM fixes a replica's pass count at start; the stages verify it on the servers before they compute
# (`TrackB.verify_serving`: the host's attestation from start arguments and a probe, probed again -
# rsi.serve.passcheck, here against `FakeServers`).

def five_passes(d):
    """The configuration of E5's teacher5 arm: a 5-pass teacher group on the teacher ports."""
    d["track_b"].update(teacher_passes=5, replica_groups=[{"passes": 1, "urls": list(STUDENT_URLS)},
                                                          {"passes": 5, "urls": list(TEACHER_URLS)}])


def as_the_three_pass_arm_left_them(env):
    """The teacher replicas still at 3 passes, attested so by the previous (3-pass) arm."""
    env.servers.started.update({u: 3 for u in TEACHER_URLS})
    env.servers.attest({1: STUDENT_URLS, 3: TEACHER_URLS}, env.serving_dir)


def test_level_five_refuses_teacher_replicas_of_another_pass_count(tmp_path):
    """Review 4810811479: E5's 5-pass arm on the default 3-pass servers computes nothing and says why."""
    env = Env(tmp_path, five_passes)
    as_the_three_pass_arm_left_them(env)
    ctx = env.ctx(State.TEACH)
    t = env.task("hard")
    env.answer = lambda call: "HARD"
    more = trackb.MorePasses(env.tb, ctx)
    with pytest.raises(StageFailure, match="attested at 3 passes.*5 are needed"):
        more.prepare()
    assert env.calls == [] and env.served(TEACHER_URLS) == [set(), set()]

    async def extend(m):
        try:
            return await m.extend(trackb._no_attempt("hard", "exhausted"), t, verify, seed=1, budget_tokens=4000)
        finally:
            await m.aclose()

    with pytest.raises(StageFailure, match="before the replicas were verified"):
        asyncio.run(extend(more))
    assert env.calls == []
    # switched to 5 passes (scripts/serve_trackb.sh ensure): verified, recorded with the TEACH execution,
    # and every level-5 attempt carries the verified count
    env.servers.started.update({u: 5 for u in TEACHER_URLS})
    env.servers.attest({1: STUDENT_URLS, 5: TEACHER_URLS}, env.serving_dir)
    more = trackb.MorePasses(env.tb, ctx)
    more.prepare()
    assert {p: r["verified_passes"] for p, r in more.serving.items()} == {"1": 1, "5": 5}
    rec = json.loads(trackb.serving_record_path(env.rt.artifacts, ctx.gen, "TEACH", ctx.input_hash).read_text())
    assert rec["checks"][-1]["serving"]["5"]["verified_passes"] == 5
    assert rec["checks"][-1]["serving"]["5"]["urls"] == list(TEACHER_URLS)
    res = asyncio.run(extend(more))
    assert res.solved and {a.config.loop_num_passes for a in res.attempts} == {5}
    assert {c["urls"] for c in env.calls} == {TEACHER_URLS}
    # a teacher replica restarted at 3 passes after the switch: the next TEACH stops before computing
    env.servers.started[TEACHER_URLS[1]] = 3
    n = len(env.calls)
    fresh = trackb.TrackB(env.rt, env.cfg, client_factory=env.client, serving_check=env.servers.check(env.serving_dir))
    with pytest.raises(StageFailure, match="probe moved"):
        trackb.MorePasses(fresh, env.ctx(State.TEACH)).prepare()
    assert len(env.calls) == n


def test_eval_verifies_both_groups_and_promote_needs_the_record(tmp_path):
    env, inp, _ = eval_env(tmp_path)
    ctx = env.ctx(State.EVAL, parent=inp.parent_ckpt)
    side = trackb.eval_teacher_passes(env.rt, ctx, inp, gate_tasks(), cand_results_ref="c" * 64, tb=env.tb)
    assert {p: r["verified_passes"] for p, r in side["serving"].items()} == {"1": 1, "3": 3}
    assert json.loads(trackb.teacher_eval_path(env.rt.artifacts, "c" * 64).read_text())["serving"] == side["serving"]
    plain = decide(synthetic_results(0.7), synthetic_results(0.5))
    assert trackb.guard_promotion(env.rt.artifacts, plain, "c" * 64).promote
    # a pointer without the record: the guard does not pass
    path = trackb.teacher_eval_path(env.rt.artifacts, "c" * 64)
    path.write_text(json.dumps({k: v for k, v in side.items() if k != "serving"}))
    d = trackb.guard_promotion(env.rt.artifacts, plain, "c" * 64)
    assert not d.promote and "not verified" in d.check(trackb.TEACHER_CHECK).note
    # the teacher replicas were restarted at 5 passes before EVAL: nothing is evaluated, no pointer is left
    moved, inp2, _ = eval_env(tmp_path / "moved")
    moved.servers.started.update({u: 5 for u in TEACHER_URLS})
    with pytest.raises(StageFailure, match="probe moved"):
        trackb.eval_teacher_passes(moved.rt, moved.ctx(State.EVAL, parent=inp2.parent_ckpt), inp2, gate_tasks(),
                                   cand_results_ref="d" * 64, tb=moved.tb)
    assert moved.calls == [] and not trackb.teacher_eval_path(moved.rt.artifacts, "d" * 64).exists()
    # with the check off, the gate's student group is still verified and recorded
    off, inp3, _ = eval_env(tmp_path / "off", lambda d: d["track_b"]["eval"].update(teacher_passes_check=False))
    side = trackb.eval_teacher_passes(off.rt, off.ctx(State.EVAL, parent=inp3.parent_ckpt), inp3, gate_tasks(),
                                      cand_results_ref="e" * 64, tb=off.tb)
    assert list(side["serving"]) == ["1"] and side["serving"]["1"]["verified_passes"] == 1


def test_train_samples_only_on_verified_student_replicas(tmp_path):
    env, inp = train_env(tmp_path, lambda d: d["track_b"]["train"].update(rounds=2))
    env.answer = lambda call: "resampled"
    env.servers.started.update({u: 3 for u in STUDENT_URLS})  # restarted at 3 passes after the attestation
    with pytest.raises(StageFailure, match="probe moved"):
        trackb.train_trackb(env.rt, env.ctx(State.TRAIN), inp, tb=env.tb, trainers={"loop_sd": LoopSD()})
    assert env.calls == []  # round 1 trained on STUDENT's samples; nothing was probed or sampled
    env.servers.started.update({u: 1 for u in STUDENT_URLS})
    tb = trackb.TrackB(env.rt, env.cfg, client_factory=env.client, serving_check=env.servers.check(env.serving_dir))
    out = trackb.train_trackb(env.rt, env.ctx(State.TRAIN), inp, tb=tb, trainers={"loop_sd": LoopSD()})
    rounds = json.loads((env.rt.adapter_dir(out.adapter_hash) / "train_record.json").read_text())["rounds"]["rounds"]
    r1, r2 = (r["rollouts"] for r in rounds)
    assert r1["source"] == "student_stage" and r1["serving"] is None
    assert r2["source"] == "sampled" and r2["serving"]["1"]["verified_passes"] == 1
