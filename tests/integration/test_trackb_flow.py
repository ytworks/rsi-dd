"""A Track B generation through every stage of the state machine - the real stages, the Track B
call sites in TEACH / TRAIN / BUILD / PROMOTE, fake replicas of both pass counts, a fake LoopCD
model and a fake loop-SD trainer - driven as the host script drives it (dev and train "container"
in turn). And the other half: a Track A generation never reaches Track B code."""
import dataclasses
import json
from pathlib import Path

import pytest

from rsi.orchestrator.config import ConfigError, StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.promoter import DecidePromoter, dump_results
from rsi.orchestrator.stages import PromoteInput, State
from rsi.orchestrator.state_machine import (
    ContainerHandoff,
    GenerationRunner,
    GenStatus,
    pending_container,
    read_envelope,
)
from rsi.pipeline import build_stages, trackb
from rsi.pipeline import evaluate as ev
from rsi.pipeline import runtime as runtime_mod
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, adapter_name
from rsi.pipeline.teach import Teach
from rsi.pipeline.testing import (
    FakeModel,
    FakeReplica,
    FakeRoundTrainer,
    FakeTrainer,
    ModelPool,
    azr_answer,
    make_ctx,
    proposal_text,
    scripted,
    synthetic_results,
    task_kind,
)
from rsi.pipeline.train import Train
from rsi.serve.client import Completion, attempt_id_for
from rsi.serve.testing import FakeServers
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Attempt, Role, Track
from rsi.teacher import loopcd

REPO = Path(__file__).resolve().parents[2]
STUDENT_URLS = ("http://127.0.0.1:8010/v1", "http://127.0.0.1:8011/v1")
TEACHER_URLS = ("http://127.0.0.1:8012/v1", "http://127.0.0.1:8013/v1")
SIZES = [
    "inference.standard.max_tokens=1000", "gate.items_per_domain=6", "gate.seeds_per_item=2",
    "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
    "strategy.teacher.params={k_schedule: [2], start_level: 2, max_level: 2, adaptive_start: false}",
    "strategy.select.min_experiences=2",
]
TRACK_B = [*SIZES, "strategy.train.params={rounds: 1, steps_per_round: 5}", "track_b.train.heldout_tasks=1",
           "track_b.teach.loopcd.enabled=true"]


class FakeLoopCD:
    """Stands in for `rsi.teacher.loopcd.LoopCDClient` (torch, training image)."""

    def __init__(self, world, decode, adapter):
        self.world, self.decode, self.adapter = world, decode, adapter

    async def complete_full(self, *, task_id, prompt, config, seed, role, level, ckpt, **kw):
        self.world.loopcd_calls.append({"task_id": task_id, "config": config, "level": level, "ckpt": ckpt})
        text = azr_answer(prompt, task_kind(prompt) == "induction")  # LoopCD gets the induction tasks right
        att = Attempt(attempt_id=attempt_id_for(task_id=task_id, ckpt=ckpt, role=role, config=config, level=level,
                                                seed=seed),
                      task_id=task_id, ckpt=ckpt, role=role, config=config, level=level, text=text, n_api_calls=1,
                      out_tokens=60, wall_s=2.0, gpu_s=1.0, seed=seed)
        return Completion(attempt=att, reasoning="contrast", finish_reason="stop", usage={"omega_mean": 1.0})

    async def aclose(self):
        pass


class World:
    """One data root with fake servers. Track B: the runtime's own client factory is the student-pass
    group; every other group gets its clients from `rsi.pipeline.runtime._default_client`, which is
    replaced here, so the stages are called exactly as in production (no test-only argument)."""

    def __init__(self, tmp_path, monkeypatch, base="track_b.yaml", overrides=TRACK_B):
        self.root = tmp_path / "data"
        self.conf = derive(REPO / "configs" / base, tmp_path / "conf", list(overrides))
        self.config, self.strategy = load_config(self.conf, str(self.root))
        self.reg, self.art = Registry(self.root), ArtifactStore(self.root)
        sv = Services(self.config, self.reg, self.art, StrategyStore(self.root), Lineage(self.reg))
        self.answers: dict[str, int] = {}  # gate tasks
        self.seen: dict = {}
        self.calls: list[dict] = []        # every model request, with the replica group it went to
        self.loopcd_calls: list[dict] = []
        self.server_urls: list[str] = []   # GET /models and adapter loads, by replica
        self.replicas = {u: FakeReplica(self.config.base_model) for u in (*self.config.replicas.urls, *TEACHER_URLS)}
        self.loop_sd, self.sft = FakeRoundTrainer(kind="loop_sd"), FakeTrainer()
        # the replicas' pass counts as started and attested on the host (scripts/serve_trackb.sh up / verify);
        # the stages check them through `trackb.default_serving_check`, as in production
        self.servers = FakeServers({**{u: 1 for u in self.config.replicas.urls}, **{u: 3 for u in TEACHER_URLS}},
                                   self.config.base_model)
        self.servers.attest({1: tuple(self.config.replicas.urls), 3: TEACHER_URLS}, tmp_path / "trackb")
        monkeypatch.setattr(trackb, "default_serving_check", lambda rt: self.servers.check(tmp_path / "trackb"))

        def client(urls):
            return lambda model: FakeModel(lambda call: self.answer({**call, "urls": tuple(urls)}), model=model)

        def served(fn):
            def call(url, *a):
                self.server_urls.append(url)
                return getattr(self.replicas[url], fn)(url, *a)
            return call

        monkeypatch.setattr(runtime_mod, "_default_client", lambda urls, concurrency: client(urls))
        monkeypatch.setattr(loopcd.LoopCDClient, "load", classmethod(
            lambda cls, base, decode, *, adapter=None, **kw: FakeLoopCD(self, decode, adapter)))
        self.rt = Runtime.from_services(
            sv, urls=tuple(self.config.replicas.urls), client_factory=client(self.config.replicas.urls),
            list_models=served("list_models"), load_adapter=served("load"), unload_adapter=served("unload"),
            train_fn=self.sft)
        stages = build_stages(self.rt)
        self.stages = dataclasses.replace(
            stages, train=Train(self.rt, trainers={"loop_sd": self.loop_sd}), eval=self.eval_stage(stages.eval))
        self.base = self.runner(None).bootstrap_base()
        real_gate = ev.gate_tasks

        def gate(seed, n):
            tasks = real_gate(seed, n)
            self.answers.update({t.task_id: t.verifier_spec["answer"] for t in tasks})
            return tasks

        monkeypatch.setattr(ev, "gate_tasks", gate)

    def eval_stage(self, inner):
        """EVAL as rsi/pipeline/evaluate.py does it for Track B. Its call site of
        `trackb.eval_teacher_passes` belongs to another change; where it is not in yet, the same
        call (see the "EVAL and PROMOTE" section of rsi.pipeline.trackb) is made here."""
        def stage(ctx, inp):
            out = inner(ctx, inp)
            if ctx.track == Track.b and not trackb.teacher_eval_path(self.art, out.cand_results_ref).is_file():
                trackb.eval_teacher_passes(self.rt, ctx, inp, ev.gate_tasks(inp.gate_seed, inp.items_per_domain),
                                           cand_results_ref=out.cand_results_ref)
            return out
        return stage

    def runner(self, container):
        return GenerationRunner(config=self.config, strategy=self.strategy, stages=self.stages, registry=self.reg,
                                artifacts=self.art, version="itest", container=container)

    def answer(self, call):
        """Student: deduction right, abduction wrong, induction every other sample. Teacher: wrong on
        the student-pass replicas (ladder level 2); at more passes (level 5) right on abduction only.
        Gate: an adapter is always right, the base weights on about half of the tasks."""
        self.calls.append(call)
        tid = call["task_id"]
        if tid in self.answers:
            wrong = not call["model"].startswith("rsi-") and int(tid[-1], 16) % 2 == 0
            return f"so the result is\n{self.answers[tid] + (1 if wrong else 0)}"

        def correct(c):
            kind = task_kind(c["prompt"])
            if c["role"] != Role.student:
                return c["level"] >= 5 and kind == "abduction"
            order = self.seen.setdefault(c["task_id"], [])
            if c["seed"] not in order:
                order.append(c["seed"])
            return kind == "deduction" or (kind == "induction" and order.index(c["seed"]) % 2 == 0)

        return scripted([proposal_text(i) for i in range(4)], correct=correct)(call)

    def drive(self, start, until=None, max_hops=10):
        """scripts/run_generation.sh's `run_span`. Returns (result, hops, what each container asked of
        the servers: (container, model requests, server calls) per process)."""
        container, hops, asked = start, [], []
        for _ in range(max_hops):
            n_calls, n_server = len(self.calls), len(self.server_urls)
            try:
                res = self.runner(container).run(0, until=until)
            except ContainerHandoff as h:
                asked.append((container, len(self.calls) - n_calls, len(self.server_urls) - n_server))
                assert pending_container(self.reg, 0) == h.container != container
                hops.append((container, h.container))
                container = h.container
                continue
            asked.append((container, len(self.calls) - n_calls, len(self.server_urls) - n_server))
            return res, hops, asked
        raise AssertionError("the containers kept handing over")

    def out(self, res, label):
        return read_envelope(self.art, res.outputs[label])["output"]

    def substeps(self, state):
        work = next((self.root / "work" / "gen_0000").glob(f"{state}-*"))
        recs = sorted((json.loads(p.read_text()) for p in (work / "substeps").glob("*.json")), key=lambda r: r["seq"])
        return [(r["name"], r["container"]) for r in recs]


def test_a_track_b_generation_flows_through_every_stage(tmp_path, monkeypatch):
    w = World(tmp_path, monkeypatch)
    assert w.config.track == Track.b and w.config.track_b["teach"]["loopcd"]["enabled"] is True
    assert trackb.trackb_config(w.config).urls(3) == TEACHER_URLS  # the settings travel in the run config

    # ---- step 1 of the driver: ANALYZE .. SELECT. TEACH goes to the train container for LoopCD and back.
    res, hops, asked = w.drive("dev", until=State.SELECT)
    assert res.status == GenStatus.paused, res.detail
    assert hops == [("dev", "train"), ("train", "dev")]
    assert asked[1] == ("train", 0, 0)  # the train container generates only: no request, no server call
    assert w.substeps("TEACH") == [("ladder", "dev"), ("loopcd.generate", "train")]
    teach = w.rt.get_json(w.out(res, "TEACH[round=0]")["attempt_set_ref"])
    results = teach["results"]
    assert len(results) == 8 and all(r["solved"] for r in results.values())
    by_step = {"passes": [r for r in results.values() if "loopcd" not in r], "loopcd": [r for r in results.values()
                                                                                       if "loopcd" in r]}
    assert len(by_step["passes"]) == len(by_step["loopcd"]) == 4
    assert all(r["levels"] == [2, 2, 5] and r["final_level"] == 5 for r in by_step["passes"])       # L2, then 3 passes
    assert all(r["levels"] == [2, 2, 5, 5] and r["winner"] == r["loopcd"]["attempts"][0] for r in by_step["loopcd"])
    assert teach["track_b"] == {"student_passes": 1, "teacher_passes": 3, "teacher_weights": "base",
                                "more_passes": [{"passes": 3, "samples": 1}], "loopcd": True, "n_solved_at_level_5": 8,
                                "serving": None}  # the fake servers are not checked (rsi.serve.passcheck)
    # who was asked: the ladder's own levels on the student-pass replicas, level 5 on the teacher-pass ones
    teacher_calls = [c for c in w.calls if c["role"] == Role.teacher and c["level"] > 0]  # level 0: the proposer
    assert {(c["level"], c["urls"], c["config"].loop_num_passes) for c in teacher_calls} == {
        (2, STUDENT_URLS, None), (5, TEACHER_URLS, 3)}
    assert {c["urls"] for c in w.calls if c["role"] == Role.student} == {STUDENT_URLS}
    assert len(w.loopcd_calls) == 4 and {c["config"].loop_num_passes for c in w.loopcd_calls} == {3}
    winners = [w.reg.get(Attempt, r["winner"]) for r in results.values()]
    assert {a.level for a in winners} == {5} and {a.ckpt for a in winners} == {w.base}

    # ---- step 2: TRAIN is loop self-distillation on the student's own rollouts, in the train container
    res, hops, asked = w.drive("train", until=State.TRAIN)
    assert res.status == GenStatus.paused and hops == [] and asked == [("train", 0, 0)], res.detail
    (call,) = w.loop_sd.calls
    assert (call["student_passes"], call["teacher_passes"], call["teacher"], call["rounds"]) == (1, 3, "base", 1)
    assert call["steps"] == 5 and call["init_adapter"] is None and not w.sft.calls
    assert call["rollouts"] and all(":r1:" in r["id"] for r in call["rollouts"])
    assert w.substeps("TRAIN") == [("tasks", "train"), ("r1.rollouts", "train"), ("r1.train", "train")]
    train = w.out(res, "TRAIN[lr_scale=1]")
    cand = w.rt.lineage.checkpoint(res.candidate_ckpt)
    record = json.loads((w.rt.adapter_dir(cand.adapter_hash) / "train_record.json").read_text())
    assert cand.track == Track.b and cand.adapter_hash == train["adapter_hash"]
    assert (record["track"], record["loss"], record["student_passes"], record["teacher_passes"]) == ("B", "loop_sd", 1, 3)

    # ---- step 3: BUILD loads the candidate into both replica groups, EVAL compares at both pass
    # counts, PROMOTE needs the gate at the student passes AND non-inferiority at the teacher passes
    res, hops, _ = w.drive("dev")
    assert res.status == GenStatus.promoted and hops == [], res.detail
    name = adapter_name(cand.adapter_hash)
    assert all(name in w.replicas[u].served for u in (*STUDENT_URLS, *TEACHER_URLS))
    gate = [c for c in w.calls if c["task_id"] in w.answers]
    assert {(c["urls"], c["config"].loop_num_passes) for c in gate} == {(STUDENT_URLS, None), (TEACHER_URLS, 3)}
    assert {c["model"] for c in gate} == {name, w.config.base_model}
    side = json.loads(trackb.teacher_eval_path(w.art, w.out(res, "EVAL")["cand_results_ref"]).read_text())
    assert side["passes"] == 3 and set(side["models"]) == {"cand", "parent"} and side["required"] is True
    decision = w.rt.get_json(w.out(res, "PROMOTE")["decision_ref"])
    guard = next(c for c in decision["checks"] if c["name"] == trackb.TEACHER_CHECK)
    assert decision["promote"] and guard["passed"] and guard["bound"] is not None
    assert w.rt.lineage.current(Track.b) == res.candidate_ckpt
    assert [e.label for e in res.executions if e.ran] == ["BUILD", "EVAL", "PROMOTE", "META"]


def test_track_b_promotion_fails_closed_and_track_a_is_decided_as_before(tmp_path):
    root = tmp_path / "data"
    art = ArtifactStore(root)
    better, base = synthetic_results(0.8), synthetic_results(0.5)
    refs = {k: art.put_bytes(dump_results(v)) for k, v in (("cand", better), ("parent", base))}
    inp = PromoteInput(ckpt_id="c", parent_ckpt="p", cand_results_ref=refs["cand"], parent_results_ref=refs["parent"],
                       ancestor_results_ref=None, public_bench_ref=None,
                       promotion_config="rsi.eval.promote:DEFAULT_CONFIG")
    promote = DecidePromoter(art)

    def decision(track, n):
        ctx = dataclasses.replace(make_ctx(root, State.PROMOTE, parent="p", strategy_id="s", input_hash=f"h{n}"),
                                  track=track)
        out = promote(ctx, inp)
        return out, json.loads(art.get_bytes(out.decision_ref))

    out_a, d_a = decision(Track.a, 0)
    assert out_a.promote and not any(c["name"].startswith("trackb") for c in d_a["checks"])
    # Track B without the teacher-pass results of this candidate: the same evidence is not enough
    out_b, d_b = decision(Track.b, 1)
    assert not out_b.promote and out_b.reasons[-1] == "REJECT"
    assert any("guard failed" in r and "no teacher-pass results" in r for r in out_b.reasons)
    assert [c["name"] for c in d_b["checks"]] == [*(c["name"] for c in d_a["checks"]), trackb.TEACHER_CHECK]
    # with them (the candidate is no worse than its parent at the teacher passes) the guard passes
    side = {"gen": 0, "cand_results_ref": refs["cand"], "passes": 3, "student_passes": 1, "required": True,
            "models": {k: {"results_ref": refs[k]} for k in ("cand", "parent")}}
    path = trackb.teacher_eval_path(art, refs["cand"])
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(side))
    # results whose pass counts were not verified on the replicas do not count
    out_b, _ = decision(Track.b, 4)
    assert not out_b.promote and any("not verified" in r for r in out_b.reasons)
    side["serving"] = {str(p): {"passes": p, "verified_passes": p} for p in (1, 3)}  # as EVAL records it
    path.write_text(json.dumps(side))
    out_b, d_b = decision(Track.b, 2)
    assert out_b.promote and d_b["checks"][-1]["name"] == trackb.TEACHER_CHECK and d_b["checks"][-1]["passed"]
    # ... and a candidate that got worse there is rejected although the student-pass gate passes
    side["models"] = {"cand": {"results_ref": refs["parent"]}, "parent": {"results_ref": refs["cand"]}}
    path.write_text(json.dumps(side))
    out_b, _ = decision(Track.b, 3)
    assert not out_b.promote and any(trackb.TEACHER_CHECK in r for r in out_b.reasons)


def test_a_track_a_generation_never_reaches_track_b_code(tmp_path, monkeypatch):
    """Track A is unchanged: no Track B function is called, TEACH has no sub-steps and no level 5,
    and the stage outputs carry no Track B field."""
    def forbidden(name):
        def fn(*a, **kw):
            raise AssertionError(f"trackb.{name} was called in a Track A run")
        return fn

    w = World(tmp_path, monkeypatch, base="base.yaml", overrides=[
        *SIZES, "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 1}", "strategy.select.min_experiences=4"])
    for name in ("train_trackb", "build_trackb", "loopcd_teach", "guard_promotion", "eval_teacher_passes",
                 "trackb_config", "MorePasses"):
        monkeypatch.setattr(trackb, name, forbidden(name))
    monkeypatch.setattr(trackb.TrackB, "open", forbidden("TrackB.open"))
    # the teacher of the existing Track A tests: right from its third request on a task
    student = w.answer

    def answer(call):
        if call["role"] == Role.teacher and call["level"] > 0:  # a ladder request (level 0: the proposer)
            w.calls.append(call)
            order = w.seen.setdefault(("teacher", call["task_id"]), [])
            if call["seed"] not in order:
                order.append(call["seed"])
            return azr_answer(call["prompt"], order.index(call["seed"]) >= 2)
        return student(call)

    w.answer = answer
    assert w.config.track == Track.a and w.config.track_b is None
    res, hops, _ = w.drive("dev", until=State.SELECT)
    assert res.status == GenStatus.paused and hops == [], res.detail
    teach = w.rt.get_json(w.out(res, "TEACH[round=0]")["attempt_set_ref"])
    assert "track_b" not in teach and teach["results"] and all(max(r["levels"]) <= 3 for r in teach["results"].values())
    assert not (next((w.root / "work" / "gen_0000").glob("TEACH-*")) / "substeps").exists()
    res, hops, _ = w.drive("train", until=State.TRAIN)
    assert res.status == GenStatus.paused and hops == [] and len(w.sft.calls) == 1 and not w.loop_sd.calls
    res, hops, _ = w.drive("dev")
    assert res.status == GenStatus.promoted and hops == [], res.detail
    assert {c["urls"] for c in w.calls} == {tuple(w.config.replicas.urls)}
    assert all(c["config"].loop_num_passes is None for c in w.calls) and not w.loopcd_calls
    decision = w.rt.get_json(w.out(res, "PROMOTE")["decision_ref"])
    assert not any(c["name"].startswith("trackb") for c in decision["checks"])
    assert not trackb.teacher_eval_path(w.art, w.out(res, "EVAL")["cand_results_ref"]).parent.exists()
    assert set(w.server_urls) == set(w.config.replicas.urls)  # and no other replica group was touched


def test_track_b_settings_are_checked_when_the_configuration_is_loaded(tmp_path, monkeypatch):
    base = REPO / "configs" / "track_b.yaml"
    cfg, _ = load_config(derive(base, tmp_path / "ok", []))
    plain, _ = load_config(REPO / "configs" / "base.yaml")
    assert cfg.track_b is not None and plain.track_b is None
    # the Track B settings are part of the pinned result configuration, the replica URLs are not
    moved = "track_b.replica_groups=[{passes: 1, urls: [http://127.0.0.1:8010/v1, http://127.0.0.1:8011/v1]}, " \
            "{passes: 3, urls: [http://10.0.0.9:1/v1]}]"
    assert load_config(derive(base, tmp_path / "urls", [moved]))[0].result_hash() == cfg.result_hash()
    assert load_config(derive(base, tmp_path / "w", ["track_b.teacher_weights=adapter"]))[0].result_hash() \
        != cfg.result_hash()
    for bad, message in ((["track_b.teacher_passes=5"], "no group for teacher_passes = 5"),
                         (["track=A"], "needs `track: B`"),
                         (["replicas.urls=[http://127.0.0.1:8000/v1]"], "student-pass group"),
                         (["track_b.train.loss=opsd"], "loop_sd")):
        with pytest.raises((ConfigError, SystemExit), match=message):
            derive(base, tmp_path / "bad", bad)
    # what cannot be honoured is refused with the reason, not ignored: the eval box has no teacher-pass guard
    with pytest.raises(NotImplementedError, match="teacher-pass non-inferiority guard"):
        derive(base, tmp_path / "iso", ["eval.isolation.enabled=true"])
    derive(base, tmp_path / "iso2", ["eval.isolation.enabled=true", "track_b.eval.teacher_passes_check=false"])
    # a Track B run without its settings stops when the stages are built, before any of them runs
    monkeypatch.delenv(trackb.CONFIG_ENV, raising=False)
    no_section, _ = load_config(derive(REPO / "configs" / "base.yaml", tmp_path / "b", ["track=B"]))
    reg = Registry(tmp_path / "data")
    sv = Services(no_section, reg, ArtifactStore(tmp_path / "data"), StrategyStore(tmp_path / "data"), Lineage(reg))
    with pytest.raises(ConfigError, match="RSI_TRACKB_CONFIG"):
        Teach(Runtime.from_services(sv, client_factory=ModelPool(lambda call: "x")))
