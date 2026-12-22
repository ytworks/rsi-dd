"""The target domain in the generation stages (docs/DOMAINS.md, review 2 instruction 1 step 3).

ANALYZE: per-skill table of the previous generation and the skill quotas it derives (unlearned,
rare and new skills first, capped, shared by family weight). PROPOSE: a domain family receives the
profile, the imported manifest, the `train` role's materials and its quotas, and the task set
records the per-skill statistics and the pinned domain.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from rsi.curriculum import registry
from rsi.curriculum.families.domain_common import DomainBatch, skill_stats
from rsi.domain import bench, data
from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import AnalyzeInput, ProposeInput, StageFailure, State
from rsi.orchestrator.state_machine import GenerationRunner
from rsi.pipeline import analyze as an
from rsi.pipeline import build_stages
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime
from rsi.pipeline.testing import FakeTrainer, ModelPool, make_ctx
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import Experience, Role, Task, content_hash

REPO = Path(__file__).resolve().parents[2]


def strategy_with(**params):
    from rsi.orchestrator.config import StrategySpec

    base = load_config(REPO / "configs" / "base.yaml")[1]
    cur = base.curriculum.model_copy(update={"params": {**base.curriculum.params, **params}, "n_tasks": 100})
    return StrategySpec.model_validate({**base.model_dump(mode="json"), "curriculum": cur.model_dump(mode="json")})


def profile_of(name: str):
    from rsi.domain.profile import load_profile

    return load_profile(REPO / "configs" / "domains" / f"{name}.yaml")


# ---------------------------------------------------------------- skill quotas (pure)

def table(profile, **rows):
    t = {sk.id: {"requested": 0, "accepted": 0, "tasks": 0, "p_s": None, "selected": 0} for sk in profile.skills}
    for k, v in rows.items():
        t[k].update(v)
    return t


def test_learned_skills_get_no_quota_and_unlearned_rare_new_ones_do():
    prof = profile_of("struct_convert")  # field_mapping 20, value_normalization 20, aggregation 10, tool_procedure 10
    st = strategy_with(n_proposals=100, pass_rate_low=0.2)
    t = table(prof,
              field_mapping={"tasks": 30, "p_s": 0.7, "selected": 25, "requested": 10, "accepted": 10},  # learned
              value_normalization={"tasks": 30, "p_s": 0.1, "selected": 25, "requested": 10, "accepted": 5},  # unlearned
              aggregation={"tasks": 12, "p_s": 0.6, "selected": 4, "requested": 10, "accepted": 4})  # rare
    q = an.skill_quotas(prof, t, st)
    assert set(q) == {"struct_transform"}
    got = q["struct_transform"]
    assert "field_mapping" not in got
    assert got["value_normalization"] == 2      # nothing missing but unlearned: one example's worth at rate 0.5
    assert got["aggregation"] == 15             # 6 more examples at an accept rate of 0.4
    assert got["tool_procedure"] == 20          # new: 10 examples at the default rate 0.5


def test_quotas_are_capped_and_shared_by_family_weight():
    prof = profile_of("struct_convert").model_copy(update={"families": {"struct_transform": 0.75, "doc_qa": 0.25}})
    st = strategy_with(n_proposals=40, skill_quota_fraction=0.5)
    q = an.skill_quotas(prof, table(prof), st)  # every skill new: 40 + 40 + 20 + 20 = 120 wanted, cap 20
    assert sum(q["struct_transform"].values()) + sum(q["doc_qa"].values()) == 6 + 6 + 3 + 3
    assert (q["struct_transform"]["field_mapping"], q["doc_qa"]["field_mapping"]) == (5, 1)  # 6 calls, 3:1
    assert (q["struct_transform"]["aggregation"], q["doc_qa"]["aggregation"]) == (2, 1)
    assert an.skill_quotas(prof, table(prof), strategy_with(n_proposals=40, skill_quota_fraction=0.0)) == {}
    with pytest.raises(StageFailure, match="skill_quota_fraction"):
        an.skill_quotas(prof, table(prof), strategy_with(skill_quota_fraction=1.5))


def test_a_skill_that_yielded_nothing_still_gets_bounded_calls():
    prof = profile_of("struct_convert")
    t = table(prof, tool_procedure={"tasks": 1, "requested": 50, "accepted": 0, "selected": 0, "p_s": 0.5})
    q = an.skill_quotas(prof, t, strategy_with(n_proposals=1000))
    assert q["struct_transform"]["tool_procedure"] == 200  # 10 examples at the floor rate 0.05


# ---------------------------------------------------------------- the stages on a fake model

class RecordingDomainFamily:
    """Stands in for struct_transform: records what PROPOSE passes and makes one task per call."""
    name, domain, kinds = "struct_transform", "struct_convert", ("struct_transform",)

    def __init__(self):
        self.calls: list[dict] = []

    async def propose(self, client, n_calls, *, gen, ckpt, seed, difficulty, state_dir, inference,
                      capability_hint="", profile=None, manifest=None, materials=None, skill_quotas=None):
        self.calls.append(dict(n_calls=n_calls, profile=profile, manifest=manifest, materials=materials,
                               skill_quotas=skill_quotas))
        skills = list(skill_quotas or {}) or [profile.skills[0].id]
        tasks, records = [], []
        for i in range(n_calls):
            skill = skills[i % len(skills)]
            att = await client.complete(task_id=f"propose-dom-g{gen}-{i}", prompt="propose", config=inference,
                                        seed=seed + i, role=Role.teacher, level=0, ckpt=ckpt)
            task = Task(task_id="dom-" + content_hash([gen, i]), gen=gen, domain=profile.id, kind="struct_transform",
                        prompt=f"convert {i}", verifier_spec={"skill": skill, "answer": i}, proposer_ckpt=ckpt,
                        seed=seed + i, novelty=1.0, est_difficulty=difficulty)
            tasks.append(task)
            records.append({"family": self.name, "index": i, "status": "accepted", "attempt_id": att.attempt_id,
                            "out_tokens": att.out_tokens, "program_hash": None, "redundancy": 0.0,
                            "task_ids": [task.task_id], "flags": ["validated"], "skill": skill,
                            "material_ids": [], "variant": "standard", "verifiable": True})
        return DomainBatch(tasks, records, {}, n_calls, skill_stats(records), {"ambiguous:float_precision": 1})


class Env:
    def __init__(self, tmp_path, monkeypatch):
        src = tmp_path / "prof"
        shutil.copytree(REPO / "configs" / "domains" / "struct_convert", src / "struct_convert")
        shutil.copy(REPO / "configs" / "domains" / "struct_convert.yaml", src / "struct_convert.yaml")
        self.root = tmp_path / "data"
        conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", [
            "inference.standard.max_tokens=1000", "gate.items_per_domain=4", "gate.seeds_per_item=2",
            "strategy.curriculum.n_tasks=6", "strategy.curriculum.params={n_proposals: 6}",
            "benchmark_eval.gate.insufficient=continue",  # the sample data is far below the required evidence
            f"domain={src / 'struct_convert.yaml'}"])
        self.config, self.strategy = load_config(conf, str(self.root))
        self.profile = self.config.domain_profile()
        self.manifest = data.import_domain(self.profile, self.root)
        reg, art = Registry(self.root), ArtifactStore(self.root)
        self.sv = Services(self.config, reg, art, StrategyStore(self.root), Lineage(reg))
        self.pool = ModelPool(lambda call: "ok")
        served = {self.config.base_model}
        self.rt = Runtime.from_services(self.sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(served),
                                        load_adapter=lambda url, name, path: served.add(name),
                                        unload_adapter=lambda url, name: served.discard(name),
                                        train_fn=FakeTrainer())
        # the runtime registered the domain's evaluation package with the real family; PROPOSE gets the fake
        assert self.rt.benchmark_names == ("domain-struct_convert",)
        self.family = RecordingDomainFamily()
        monkeypatch.setitem(registry.FAMILIES, self.family.name, self.family)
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

    def analyze(self, gen=0, prev=None):
        return self.stages.analyze(self.ctx(State.ANALYZE, gen=gen), AnalyzeInput(prev_gen=prev))

    def propose(self, gen=0):
        ref = self.analyze(gen, prev=gen - 1 if gen else None).profile_ref
        inp = ProposeInput(profile_ref=ref, n_tasks=6, difficulty=0.5, relaxed=False, round=0)
        out = self.stages.propose(self.ctx(State.PROPOSE, gen=gen, key="round=0"), inp)
        self.record(gen, State.PROPOSE, inp, out)
        return ref, out

    def record(self, gen, state, inp, out):
        """What the runner leaves behind for a completed stage (read by the next generation's ANALYZE)."""
        env = {"v": 1, "gen": gen, "state": state.value, "status": "ok", "input": inp.model_dump(mode="json"),
               "output": out.model_dump(mode="json")}
        ref = self.rt.artifacts.put_bytes(json.dumps(env, sort_keys=True).encode())
        self.rt.registry.mark_done(gen, state.value, f"rec{self.n}", ref)


@pytest.fixture
def env(tmp_path, monkeypatch):
    yield Env(tmp_path, monkeypatch)
    for b in bench.registered_all():
        bench.forget(b.name)


def test_propose_hands_the_domain_family_its_profile_manifest_train_materials_and_quotas(env):
    profile_ref, out = env.propose()
    prof = env.rt.get_json(profile_ref)
    assert set(prof["domain_skills"]) == {s.id for s in env.profile.skills}
    assert all(row["tasks"] == 0 for row in prof["domain_skills"].values())  # generation 0: every skill is new
    quotas = prof["skill_quotas"]["struct_transform"]
    assert set(quotas) == {s.id for s in env.profile.skills}

    call = env.family.calls[-1]
    assert call["profile"].id == "struct_convert" and call["manifest"].data_version == env.manifest.data_version
    assert call["skill_quotas"] == quotas
    roles = {m.meta.get("role") for m in call["materials"]}
    assert roles == {"train"}  # never gate, sealed or a protected role
    task_set = env.rt.get_json(out.task_set_ref)
    fam = task_set["families"]["struct_transform"]
    assert sum(st["accepted"] for st in fam["skill_stats"].values()) == call["n_calls"]
    assert fam["excluded"] == {"ambiguous:float_precision": 1}
    assert task_set["domain"]["data_version"] == env.manifest.data_version
    assert task_set["domain"]["id"] == "struct_convert"


def test_a_gate_below_the_required_evidence_stops_the_generation_before_anything_is_spent(env):
    short = env.manifest.data["evidence_shortfalls"]
    assert short["(all)"] == {"gate_groups": 2, "min_clusters": 20} and short["tool_procedure"]["min_eval_items"] == 30
    assert env.manifest.data["gate_evidence"]["items"] == 2
    prof = env.rt.get_json(env.analyze().profile_ref)
    assert prof["evidence_shortfalls"] == dict(sorted(short.items()))  # continue: recorded, the generation runs
    stop = env.config.model_copy(update={"benchmark_eval": env.config.benchmark_eval.model_copy(update={
        "gate": env.config.benchmark_eval.gate.model_copy(update={"insufficient": "stop"})})})
    env.rt.config = stop
    with pytest.raises(StageFailure, match="could only end as insufficient_evidence"):
        env.analyze(gen=0)
    assert env.pool.calls == []


def test_a_domain_whose_evaluation_package_is_only_in_the_box_stops_a_run_that_evaluates_outside(env):
    """Found on the real host: after an import into the box, a run without the box ran its gate without the
    designated target and PROMOTE failed at the end. It now stops before anything is spent."""
    import shutil

    from rsi.domain import bench as dbench

    d = dbench.local_package_dir(env.config.domain_root(), env.profile.id, env.manifest.data_version)
    shutil.rmtree(d)
    with pytest.raises(StageFailure, match="its evaluation package is not here.*--local"):
        env.analyze(gen=0)
    boxed = env.config.model_copy(update={"eval": env.config.eval.model_copy(update={
        "isolation": env.config.eval.isolation.model_copy(update={"enabled": True})})})
    env.rt.config = boxed  # the box evaluates from its own copy: nothing to check here
    assert env.analyze(gen=0).profile_ref
    assert env.pool.calls == []


def test_analyze_reads_the_previous_generation_per_skill(env):
    env.propose(gen=0)
    tasks = [t for t in env.rt.registry.iter_records(Task, 0)]
    assert tasks and all(t.domain == "struct_convert" for t in tasks)
    first = tasks[0]
    env.rt.registry.put(Experience(exp_id="e0", task_id=first.task_id, student_attempt_ids=(), teacher_attempt_id="t",
                                   teacher_cost_tokens=1, selected=True), gen=0)
    prof = env.rt.get_json(env.analyze(gen=1, prev=0).profile_ref)
    rows = prof["domain_skills"]
    skill = first.verifier_spec["skill"]
    assert rows[skill]["selected"] == 1
    assert sum(r["tasks"] for r in rows.values()) == len(tasks)
    assert sum(r["requested"] for r in rows.values()) == 6
    assert sum(r["accepted"] for r in rows.values()) == 6


# ---------------------------------------------------------------- SELECT: repetition cap, skill floors, retention

def test_no_material_serves_more_than_the_cap_and_every_skill_keeps_its_floor():
    from rsi.pipeline import select as sel

    order = list(range(8))
    materials = ["a", "a", "a", "b", None, "a", "b", "c"]
    kept, dropped = sel.repetition_cap(order, materials, 2)
    assert kept == [0, 1, 3, 4, 6, 7] and dropped == [2, 5]
    assert sel.repetition_cap(order, materials, 0) == (order, [])
    skills = ["x", "x", "x", "x", "y", "y", "z", None]
    # limit 3 alone would keep 0, 1, 2 (all x); within the same limit the floors keep one y and one z
    assert sel.with_floors(order, skills, {"y": 1, "z": 1}, 3) == [0, 4, 6]
    assert sel.with_floors(order, skills, {"y": 1, "z": 1}, 4) == [0, 1, 4, 6]
    assert sel.with_floors(order, skills, {"y": 2, "z": 1}, 2, max_examples=3) == [4, 5, 6]
    assert sel.with_floors(order, skills, {}, 3) == [0, 1, 2]


def test_skill_floors_default_to_the_profiles_min_train_items():
    from rsi.pipeline import select as sel

    prof = profile_of("struct_convert")
    assert sel.skill_floors(prof, {}) == {"field_mapping": 20, "value_normalization": 20, "aggregation": 10,
                                          "tool_procedure": 10}
    assert sel.skill_floors(prof, {"skill_floors": False}) == {}
    assert sel.skill_floors(prof, {"skill_floors": {"aggregation": 3}}) == {"aggregation": 3}
    with pytest.raises(StageFailure, match="does not have"):
        sel.skill_floors(prof, {"skill_floors": {"nope": 1}})


def test_material_of_reads_both_domain_task_formats():
    from rsi.pipeline import select as sel

    def task(spec):
        return Task(task_id="t", gen=0, domain="d", kind="k", prompt="p", verifier_spec=spec, proposer_ckpt="",
                    seed=0)
    assert sel.material_of(task({"material_ids": ["records/r1"]})) == "records/r1"
    assert sel.material_of(task({"reference": {"source_aliases": ["manual/proc-001-r2"]}})) == "manual/proc-001-r2"
    assert sel.material_of(task({"reference": None, "shown": [{"material_id": "manual/x"}]})) == "manual/x"
    assert sel.material_of(task({"type": "azr"})) is None


def test_e11_retention_is_fixed_even_for_fresh_runs_and_fails_closed():
    from rsi.pipeline import select as sel

    params = {"retain_mix": 0.2, "retention_bank": "arithmetic_v1"}
    got, stats = sel.retention_mix(None, None, params, 20, set(), lambda xs: xs)
    assert len(got) == stats["n"] == stats["wanted"] == 5
    assert got == sel.retention_mix(None, None, params, 20, set(), lambda xs: xs)[0]
    with pytest.raises(StageFailure, match="insufficient retention data"):
        sel.retention_mix(None, None, params, 20, set(), lambda xs: xs[:4])


def test_the_retention_mix_takes_earlier_verified_examples_at_the_rate(env):
    from rsi.orchestrator.stages import SelectOutput
    from rsi.pipeline import select as sel
    from rsi.train.data import SFTExample

    def examples(gen, n):
        return [SFTExample(messages=({"role": "user", "content": f"q{gen}-{i}"},), answer=f"a{gen}-{i}",
                           id=f"e{gen}-{i}") for i in range(n)]
    for gen, n in ((0, 6), (1, 6)):
        blob = "".join(json.dumps(ex.to_dict()) + "\n" for ex in examples(gen, n)).encode()
        ref = env.rt.artifacts.put_bytes(blob)
        env.record(gen, State.SELECT, AnalyzeInput(prev_gen=None), SelectOutput(selected_set_ref=ref, n_candidates=n,
                                                                                 n_selected=n))
    ctx = env.ctx(State.SELECT, gen=2)
    picked, info = sel.retention_mix(env.rt, ctx, {"retain_mix": 0.5}, 4, set(), lambda xs: xs)
    assert info["wanted"] == 4 and info["n"] == 4 and info["pool"] == 12
    assert info["from_gens"] == {"1": 4} and all(ex.id.startswith("retain-mix:1:") for ex in picked)
    again, _ = sel.retention_mix(env.rt, ctx, {"retain_mix": 0.5}, 4, set(), lambda xs: xs)
    assert [x.id for x in again] == [x.id for x in picked]  # deterministic
    assert sel.retention_mix(env.rt, ctx, {}, 4, set(), lambda xs: xs) == ([], None)
    with pytest.raises(StageFailure, match="retain_mix"):
        sel.retention_mix(env.rt, ctx, {"retain_mix": 1.0}, 4, set(), lambda xs: xs)
    dropped, info = sel.retention_mix(env.rt, ctx, {"retain_mix": 0.5}, 4, set(), lambda xs: xs[:1])
    assert info["n"] == 1  # what the benchmark / domain check removes is not replaced beyond the pool drawn


def test_the_tools_of_a_struct_transform_task_are_its_procedures(tmp_path):
    """SELECT / rollouts declare per-task tools for a family whose tools differ per task."""
    from rsi.pipeline import select as sel
    from rsi.pipeline.rollout import task_tools
    from rsi.verify import toolsim

    profile = profile_of("struct_convert")
    manifest = data.import_domain(profile, tmp_path / "data")
    d = bench.local_package_dir(tmp_path / "data", profile.id, manifest.data_version)
    tasks = [it.payload for it in bench.build(profile, d).items]
    proc = next(t for t in tasks if t.verifier_spec["procedure"])
    plain = next(t for t in tasks if not t.verifier_spec["procedure"])
    want = tuple(toolsim.state_tool_specs(proc.verifier_spec["procedure"]["allowed"]))
    assert sel.offered_tools("struct_transform", proc) == want and task_tools(proc) == want
    assert sel.offered_tools("struct_transform", plain) is None and task_tools(plain) is None
    assert sel.offered_tools("struct_transform") is None


# ---------------------------------------------------------------- held-out sets: train_dev for rounds, meta_dev for META

def held_out(env, role):
    """The package's gate items re-roled as `role` (the sample data has no operator items in train_dev)."""
    from rsi.domain.data import SHARED, package_items

    d = bench.local_package_dir(env.root, env.profile.id, env.manifest.data_version)
    return [m.with_role(role) for m in package_items(d, "gate")] + package_items(d, SHARED)


def test_a_held_out_set_holds_the_operator_items_of_its_role_scored_through_the_family(env, monkeypatch):
    from rsi.pipeline import domain_dev
    from rsi.pipeline.meta import evaluate_domain_dev

    mats = held_out(env, "train_dev")
    monkeypatch.setattr(env.rt, "domain_materials", lambda role: mats if role == "train_dev" else [])
    monkeypatch.setitem(registry.FAMILIES, "struct_transform", registry.StructTransformFamily())
    path = env.root / "probe" / "train_dev_tasks.jsonl"
    built = domain_dev.build_tasks(env.rt, env.ctx(State.TRAIN), "train_dev", n_calls=0, proposer_ckpt=env.base,
                                   path=path, seed=1)
    tasks = domain_dev.load_tasks(path)
    assert built["n_tasks"] == built["operator_items"] == len(tasks) == 2 and not built["reused"]
    assert all(t.verifier_spec["held_out"] == "train_dev" for t in tasks)
    plain = {t.prompt: "```json\n" + json.dumps(t.verifier_spec["expected"], ensure_ascii=False) + "\n```"
             for t in tasks if not t.verifier_spec["procedure"]}
    env.pool.answer = lambda call: plain.get(call["prompt"], "```json\n{}\n```")
    res = domain_dev.evaluate(env.rt, env.ctx(State.TRAIN), model=env.config.base_model, ckpt=env.base, tasks=tasks,
                              seeds=[1, 2])
    s = domain_dev.summary(res)
    n_plain = len(plain)
    assert s["n"] == 4 and s["correct"] == 2 * n_plain and s["accuracy"] == round(n_plain / 2, 6)
    assert set(s["accuracy_by_skill"]) == {t.verifier_spec["skill"] for t in tasks}
    # the same set again (a resumed stage), and META's trial scoring on a frozen set
    assert domain_dev.build_tasks(env.rt, env.ctx(State.TRAIN), "train_dev", n_calls=0, proposer_ckpt=env.base,
                                  path=path, seed=1)["reused"]
    got = evaluate_domain_dev(env.rt, env.base, path, seed=3, n_seeds=1, out_dir=env.root / "trial")
    assert got["results"]["n"] == 2 and (env.root / "trial" / "results.jsonl").is_file()
    assert got["results"]["correct"] == n_plain


def test_held_out_proposals_never_use_gate_sealed_or_steer_material(env):
    from rsi.curriculum.families.domain_common import ProfileView, train_materials
    from rsi.pipeline import domain_dev

    pv = ProfileView.of(env.profile)
    gate = held_out(env, "gate")
    with pytest.raises(ValueError, match="not 'gate'"):
        train_materials(pv, env.profile, materials=gate, role="gate")
    with pytest.raises(ValueError, match="only use train_dev material"):
        train_materials(pv, env.profile, materials=gate, role="train_dev")
    with pytest.raises(ValueError, match="must be one of"):
        domain_dev.build_tasks(env.rt, env.ctx(State.TRAIN), "sealed", n_calls=0, proposer_ckpt=env.base,
                               path=env.root / "x.jsonl", seed=1)


def test_trainer_options_reach_the_trainers_only_when_servable():
    from rsi.pipeline import train as tr

    ok = tr.trainer_options({"lora_modules": ["self_attn.q_proj.linear", "self_attn.v_proj.linear"],
                             "lora_layers": [0, 5, 23], "head": "positions", "head_chunk": 4096,
                             "gradient_checkpointing": True, "reuse_base": True, "epochs": 2})
    assert set(ok) == set(tr.TRAINER_OPTIONS) and "epochs" not in ok
    for bad, match in (({"lora_modules": ["gate_proj"]}, "servable LoRA targets"),
                       ({"lora_layers": [24]}, "layer indices"), ({"lora_layers": [1, 1]}, "layer indices"),
                       ({"head": "last"}, "full or positions"), ({"head_chunk": 0}, "positive integer"),
                       ({"gradient_checkpointing": "always"}, "unsloth, true or false"),
                       ({"reuse_base": "yes"}, "true or false")):
        with pytest.raises(StageFailure, match=match):
            tr.trainer_options(bad)


# ---------------------------------------------------------------- DAPT: continued pretraining, then SFT

def test_dapt_reads_the_domains_train_documents_and_hands_its_adapter_on(env, monkeypatch):
    from rsi.orchestrator.stages import TrainInput
    from rsi.pipeline import train as tr
    from rsi.pipeline.testing import write_adapter
    from rsi.train import _runtime as rtr

    calls = []

    def fake_dapt(docs_path, out_dir, *, lr, seed, attention_only=True, init_adapter=None, rank=16, **kw):
        docs = [json.loads(line) for line in Path(docs_path).read_text(encoding="utf-8").splitlines()]
        calls.append({"ids": [d["id"] for d in docs], "lr": lr, "kw": kw, "init": init_adapter})
        adapter = Path(out_dir) / "adapter"
        write_adapter(adapter, fill=len(docs), rank=rank)
        return {"kind": "dapt", "adapter_dir": str(adapter), "adapter_sha256": rtr.tensors_sha256(adapter),
                "servable": rtr.is_servable(adapter), "steps": 5, "loss_first": 3.0, "loss_last": 2.0, "wall_s": 1.0}

    t = env.strategy.train
    spec = env.strategy.model_copy(update={"train": t.model_copy(update={"params": {
        **t.params, "loss": "dapt_then_sft", "dapt": {"lr": 3e-4, "max_seq_len": 1024, "est_gpu_s": 60}}})})
    sid = env.sv.strategies.put(spec)
    ctx = make_ctx(env.root, State.TRAIN, strategy_id=sid, input_hash="dapt", parent=env.base, container="train")
    ex = tr._Execution(tr.Train(env.rt, trainers={"dapt": fake_dapt}), ctx,
                       TrainInput(selected_set_ref="unused", parent_ckpt=env.base, learning_rate=1e-4, lr_scale=1.0))
    phases: list = []
    adapter = ex._dapt(None, phases)
    train_ids = {m.id for m in env.rt.domain_materials("train") if m.kind in ("document", "table")}
    assert calls and set(calls[0]["ids"]) == train_ids and calls[0]["init"] is None
    assert calls[0]["lr"] == 3e-4 and calls[0]["kw"]["max_seq_len"] == 1024 and "est_gpu_s" not in calls[0]["kw"]
    assert phases[0]["name"] == "dapt" and phases[0]["adapter_hash"] == adapter.sha
    assert tr.estimate_train_gpu_s(ex.cfg, ex.params, [100.0]) >= 60
    monkeypatch.setattr(env.rt, "domain", lambda: None)
    with pytest.raises(StageFailure, match="names no domain"):
        ex._dapt(None, [])


def test_document_windows_cover_every_token_once():
    from rsi.train.dapt import document_windows

    enc = lambda text: [ord(c) for c in text]  # noqa: E731 - one token per character
    w = document_windows([("a", "x" * 50), ("b", "y" * 10)], enc, max_seq_len=20, min_tokens=5)
    assert [len(x) for x in w] == [20, 20, 10, 10] and [x.id for x in w] == ["a#0", "a#1", "a#2", "b#0"]
    assert all(x.labels == x.input_ids and x.n_prompt == 0 for x in w)
    assert [len(x) for x in document_windows([("c", "z" * 23)], enc, 20, min_tokens=5)] == [20]


# ---------------------------------------------------------------- binding: an adapter belongs to its domain

def test_an_adapter_is_bound_to_its_domain_and_refused_elsewhere(env):
    from rsi.pipeline.evaluate import adapter_binding_problems
    from rsi.pipeline.testing import write_adapter
    from rsi.serve import binding
    from rsi.train import _runtime as rtr

    peft = env.rt.ckpt_dir / "adapters" / "x" / "peft"
    write_adapter(peft, fill=3)
    b = binding.write(peft.parent, env.config, peft)
    assert b["domain"]["id"] == "struct_convert" and b["domain"]["data_version"] == env.manifest.data_version
    assert b["adapter"]["sha256"] == rtr.tensors_sha256(peft) and b["base_model"] == env.config.base_model
    assert b["tools"] and b["standard_inference"]["max_tokens"] == 1000
    assert binding.read(peft.parent / "vllm") == b  # found from the served directory too
    here = {"domain": env.config.domain_pin(), "base_model": env.config.base_model}
    assert binding.problems(b, here) == [] and binding.notes(b, here) == []
    other = {**here, "domain": {**here["domain"], "id": "ja_procedures"}}
    assert "trained for domain 'struct_convert'" in binding.problems(b, other)[0]
    newer = {**here, "domain": {**here["domain"], "profile_hash": "f" * 64}}
    assert "another version of domain" in binding.problems(b, newer)[0]
    later = {**here, "domain": {**here["domain"], "data_version": "0" * 16}}
    assert binding.problems(b, later) == [] and "data version" in binding.notes(b, later)[0]
    assert binding.problems(None, here) and binding.problems(None, {"domain": None, "base_model": "m"}) == []
    # the serving image is the replicas' ($VLLM_IMAGE, set in every container by docker/compose.yaml); one
    # that was not known when the adapter was trained is reported, not refused
    img = {**here, "serving_image": "vllm/vllm-openai@sha256:" + "1" * 64}
    assert binding.problems({**b, "serving_image": None}, img) == []
    assert binding.notes({**b, "serving_image": None}, img) == ["serving_image was not recorded when the adapter "
                                                                "was trained"]
    assert binding.notes({**b, "serving_image": "other"}, img) == ["serving_image differs from the run's"]
    # the box refuses it for a request of another domain
    assert adapter_binding_problems(peft.parent / "vllm", {"domain": other["domain"]}, env.config.base_model)
    assert adapter_binding_problems(peft.parent / "vllm", {"domain": here["domain"]}, env.config.base_model) == []
    # serving: an adapter bound to another domain is refused before anything is loaded
    h = "ab" * 32
    (env.rt.adapter_dir(h)).mkdir(parents=True)
    (env.rt.adapter_dir(h) / binding.BINDING_FILE).write_text(json.dumps({**b, "domain": other["domain"]}))
    with pytest.raises(StageFailure, match="cannot be served in this run: trained for domain 'ja_procedures'"):
        env.rt.ensure_served(adapter_hashes=[h])
    # an adapter that is not where this process looks: said so, not reported as carrying no binding
    with pytest.raises(StageFailure, match="not under this run's checkpoint directory"):
        env.rt.check_bindings(["cd" * 32])
    with pytest.raises(binding.BindingError, match="already bound elsewhere"):
        write_adapter(env.rt.adapter_dir(h) / "peft", fill=4)
        binding.write(env.rt.adapter_dir(h), env.config, env.rt.adapter_dir(h) / "peft")


def test_the_proposer_is_not_shown_buffer_references_that_carry_evaluation_material(env):
    from rsi.curriculum.proposer import Reference, TripleBuffer
    from rsi.pipeline.propose import shown_buffer, starter_references

    clean = list(starter_references())
    leak = Reference(ref_id="leak", program="def f(x):\n    return x + 1\n",
                     examples=(("f(1)", "2"),), description="see RSI-CANARY-struct_convert-c41d02b8")
    buffer = TripleBuffer([*clean, leak])
    shown = shown_buffer(env.rt, buffer)
    assert "leak" not in shown and len(shown) == len(clean)
    assert shown_buffer(env.rt, TripleBuffer(clean)) is not None and len(shown_buffer(env.rt, TripleBuffer(clean))) == len(clean)
