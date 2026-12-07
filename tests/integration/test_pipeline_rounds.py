"""A generation whose TRAIN stage works in two containers (on-policy rounds), driven as the host
script drives it: the state machine in the dev and the train "container" in turn, on the real
stages with a scripted fake model and fake trainers; and the script's own hand-over loop."""
import dataclasses
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from rsi.orchestrator.config import StrategyStore, load_config
from rsi.orchestrator.factories import Services
from rsi.orchestrator.generation import Lineage
from rsi.orchestrator.stages import State
from rsi.orchestrator.state_machine import (
    EXIT_NEEDS_CONTAINER, ContainerHandoff, GenerationRunner, GenStatus, gen_dir, pending_container,
    read_envelope,
)
from rsi.pipeline import build as build_cli
from rsi.pipeline import build_stages
from rsi.pipeline import evaluate as ev
from rsi.pipeline import rollout as ro
from rsi.pipeline.build import next_phase
from rsi.pipeline.runconfig import derive
from rsi.pipeline.runtime import Runtime, adapter_name
from rsi.pipeline.testing import FakeRoundTrainer, FakeTrainer, ModelPool, proposal_text, scripted, task_kind
from rsi.pipeline.train import Train
from rsi.store.artifacts import ArtifactStore
from rsi.store.registry import Registry
from rsi.store.schemas import CkptStatus, Role

REPO = Path(__file__).resolve().parents[2]
OVERRIDES = [
    "inference.standard.max_tokens=1000", "gate.items_per_domain=6", "gate.seeds_per_item=2",
    "strategy.curriculum.n_tasks=6", "strategy.student.n_attempts=4", "strategy.teacher.b_max_tokens=4000",
    "strategy.teacher.params={k_schedule: [2, 4], max_revisions: 1}", "strategy.select.min_experiences=4",
    "strategy.train.params={loss: sft_then_opsd, rounds: 2, steps_per_round: 5, probe_items_per_template: 1}",
]


class World:
    """One data root, one set of fake servers and trainers, and a state machine per container."""

    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path / "data"
        self.conf = derive(REPO / "configs" / "base.yaml", tmp_path / "conf", OVERRIDES)
        self.config, self.strategy = load_config(self.conf, str(self.root))
        self.reg, self.art = Registry(self.root), ArtifactStore(self.root)
        sv = Services(self.config, self.reg, self.art, StrategyStore(self.root), Lineage(self.reg))
        self.answers: dict[str, int] = {}  # gate and probe tasks
        self.probe_ids: set[str] = set()
        self.probe_models: list[str] = []
        self.seen: dict = {}
        self.pool = ModelPool(self.answer)
        self.sft, self.rounds = FakeTrainer(), FakeRoundTrainer()
        self.served = {self.config.base_model}
        self.loads: list[str] = []

        def load(url, name, path):
            self.loads.append(name)
            self.served.add(name)

        self.rt = Runtime.from_services(sv, urls=("http://fake/v1",), client_factory=self.pool,
                                        list_models=lambda url: sorted(self.served), load_adapter=load,
                                        unload_adapter=lambda url, name: self.served.discard(name),
                                        train_fn=self.sft)
        self.stages = dataclasses.replace(build_stages(self.rt), train=Train(self.rt, trainers={"opsd": self.rounds}))
        self.base = self.runner(None).bootstrap_base()
        real_gate, real_probe = ev.gate_tasks, ro.probe_tasks

        def gate(seed, n):
            tasks = real_gate(seed, n)
            self.answers.update({t.task_id: t.verifier_spec["answer"] for t in tasks})
            return tasks

        def probe(seed, n, domains=None):
            tasks = real_probe(seed, n, domains)
            self.answers.update({t.task_id: t.verifier_spec["answer"] for t in tasks})
            self.probe_ids.update(t.task_id for t in tasks)
            return tasks

        monkeypatch.setattr(ev, "gate_tasks", gate)
        monkeypatch.setattr(ro, "probe_tasks", probe)

    def runner(self, container):
        return GenerationRunner(config=self.config, strategy=self.strategy, stages=self.stages, registry=self.reg,
                                artifacts=self.art, version="itest", container=container)

    def answer(self, call):
        """Student: deduction right, abduction wrong, induction every other sample; the teacher is right
        from its third request on. Probe: each newly probed model gets more right than the one before.
        Gate: an adapter is always right, the base model on about half of the tasks."""
        tid = call["task_id"]
        if tid in self.probe_ids:
            if call["model"] not in self.probe_models:
                self.probe_models.append(call["model"])
            ids = sorted(self.probe_ids)
            right = ids.index(tid) < (0.4 + 0.2 * self.probe_models.index(call["model"])) * len(ids)
            return f"so the result is\n{self.answers[tid] + (0 if right else 1)}"
        if tid in self.answers:
            wrong = not call["model"].startswith("rsi-") and int(tid[-1], 16) % 2 == 0
            return f"so the result is\n{self.answers[tid] + (1 if wrong else 0)}"

        def correct(c):
            kind = task_kind(c["prompt"])
            key = c["task_id"] if c["role"] == Role.student else ("teacher", c["task_id"])
            order = self.seen.setdefault(key, [])
            if c["seed"] not in order:
                order.append(c["seed"])
            if c["role"] != Role.student:
                return order.index(c["seed"]) >= 2
            return kind == "deduction" or (kind == "induction" and order.index(c["seed"]) % 2 == 0)

        return scripted([proposal_text(i) for i in range(4)], correct=correct)(call)

    def drive(self, start, until=None, max_hops=20):
        """scripts/run_generation.sh's `run_span`: the same command in the other container on a hand-over."""
        container, hops = start, []
        for _ in range(max_hops):
            try:
                return self.runner(container).run(0, until=until), hops
            except ContainerHandoff as h:
                assert h.code == EXIT_NEEDS_CONTAINER and h.container != container
                assert pending_container(self.reg, 0) == h.container
                hops.append((container, h.container))
                container = h.container
        raise AssertionError("the containers kept handing over")

    def log(self):
        return [json.loads(x) for x in (gen_dir(self.root, 0) / "run_log.jsonl").read_text().splitlines()]

    def phase(self, capsys):
        capsys.readouterr()
        assert build_cli.main(["--config", str(self.conf), "--data-root", str(self.root), "phase", "--gen", "0"]) == 0
        return capsys.readouterr().out.strip()


def test_generation_with_on_policy_rounds_in_two_containers(tmp_path, monkeypatch, capsys):
    w = World(tmp_path, monkeypatch)
    res, hops = w.drive("dev", until=State.SELECT)  # step 1 of the driver
    assert res.status == GenStatus.paused and hops == [] and w.phase(capsys) == "train"

    # step 2: TRAIN starts in the train container and moves as its sub-steps need
    with pytest.raises(ContainerHandoff):
        w.runner("train").run(0, until=State.TRAIN)
    assert w.phase(capsys) == "train:dev" and next_phase(w.rt, 0) == "train"  # an interrupted driver resumes in dev
    assert len(w.sft.calls) == 1 and not w.rounds.calls
    res, hops = w.drive("dev", until=State.TRAIN)
    assert hops == [("dev", "train"), ("train", "dev"), ("dev", "train"), ("train", "dev")]
    assert res.status == GenStatus.paused and w.phase(capsys) == "eval"
    assert len(w.sft.calls) == 1 and len(w.rounds.calls) == 2
    work = next((w.root / "work" / "gen_0000").glob("TRAIN-*"))
    steps = sorted((json.loads(p.read_text()) for p in (work / "substeps").glob("*.json")), key=lambda r: r["seq"])
    assert [(r["name"], r["container"]) for r in steps] == [
        ("sft", "train"), ("r0.probe", "dev"), ("r1.rollouts", "dev"), ("r1.train", "train"), ("r1.probe", "dev"),
        ("r2.rollouts", "dev"), ("r2.train", "train"), ("r2.probe", "dev")]

    # the candidate is registered when TRAIN completes, with the best round's adapter (the probe rises)
    out = read_envelope(w.art, res.outputs["TRAIN[lr_scale=1]"])
    cand = res.candidate_ckpt
    ck = w.rt.lineage.checkpoint(cand)
    assert w.rt.lineage.status(cand) == CkptStatus.candidate and ck.parent_id == w.base
    record = json.loads((w.rt.adapter_dir(ck.adapter_hash) / "train_record.json").read_text())
    assert ck.adapter_hash == out["output"]["adapter_hash"] == record["phases"][2]["adapter_hash"]
    assert (ck.master_hash, ck.served_hash) == (out["output"]["master_hash"], out["output"]["served_hash"])
    assert record["rounds"]["probe_scores"] == sorted(record["rounds"]["probe_scores"]) and record["loss"] == "sft_then_opsd"
    # every process that worked on TRAIN is in its usage; the checkpoint's budget is the ledger's
    ledger = [json.loads(x) for x in (gen_dir(w.root, 0) / "budget.jsonl").read_text().splitlines()]
    spent = sum(e["gpu_s"] for e in ledger if e["state"] == "TRAIN")
    assert ck.train_budget_gpu_s == pytest.approx(spent) and spent > 0
    assert out["usage"]["gpu_s"] == pytest.approx(spent) and out["usage"]["tokens"] > 0
    assert out["usage"]["gpu_s"] == pytest.approx(sum(r["usage"]["gpu_s"] for r in steps))
    # the rounds sampled with the adapters of the generation, never with a gate task
    names = [adapter_name(p["adapter_hash"]) for p in record["phases"]]
    assert w.probe_models == names and w.loads == names

    # step 3: BUILD .. META in the dev container
    n_events = len(w.rt.lineage.events())
    res, hops = w.drive("dev")
    assert res.status == GenStatus.promoted and hops == [] and res.current_ckpt == cand
    assert [e.label for e in res.executions if e.ran] == ["BUILD", "EVAL", "PROMOTE", "META"]
    assert w.phase(capsys) == "done" and pending_container(w.reg, 0) is None
    build = read_envelope(w.art, res.outputs["BUILD"])["output"]
    assert (build["master_hash"], build["served_hash"]) == (ck.master_hash, ck.served_hash)
    assert len(w.rt.lineage.events()) == n_events + 2  # inherited and promoted; the registration was TRAIN's
    report = w.rt.get_json(read_envelope(w.art, res.outputs["EVAL"])["output"]["report_ref"])
    assert report["models"]["cand"]["model"] == names[2] and report["models"]["cand"]["accuracy"] == 1.0

    events = w.log()
    order = [e["event"] for e in events]
    registered = order.index("candidate_registered")
    first_build = next(i for i, e in enumerate(events) if e["event"] == "start" and e["state"] == "BUILD")
    assert order.count("candidate_registered") == 1 and registered < first_build
    assert [(e["container"]) for e in events if e["event"] == "handoff"] == ["dev", "train", "dev", "train", "dev"]
    assert [s for s, _, _ in w.reg.done_states(0)].count("TRAIN") == 1


# ------------------------------------------------- the host script's hand-over loop

FAKE_DOCKER = r'''#!/usr/bin/env bash
# Stands in for `docker`: logs what the driver asked for and plays back scripted exit statuses.
state="$FAKE_DOCKER_STATE"
profile=""; args=("$@")
for i in "${!args[@]}"; do
  if [[ "${args[$i]}" == --profile ]]; then profile="${args[$((i + 1))]}"; fi
done
case " $* " in
  *" rsi.pipeline.runconfig "*)
    for i in "${!args[@]}"; do
      if [[ "${args[$i]}" == --base ]]; then echo "${args[$((i + 1))]}" > "$state/runconfig"; fi
    done
    exit 0 ;;
  *" rsi.pipeline.build "*) head -n 1 "$state/phases"; sed -i 1d "$state/phases"; exit 0 ;;
  *" rsi.cli "*)
    env_container=""; until_arg="-"
    for i in "${!args[@]}"; do
      if [[ "${args[$i]}" == RSI_CONTAINER=* ]]; then env_container="${args[$i]#RSI_CONTAINER=}"; fi
      if [[ "${args[$i]}" == --until ]]; then until_arg="${args[$((i + 1))]}"; fi
    done
    echo "$profile $env_container $until_arg" >> "$state/calls"
    rc="$(head -n 1 "$state/statuses")"; sed -i 1d "$state/statuses"
    exit "${rc:-0}" ;;
esac
echo "fake docker: unexpected call: $*" >&2; exit 99
'''


def run_driver(tmp_path, phases, statuses, *argv, **env):
    """scripts/run_generation.sh with a fake docker: (exit status, the `rsi run` calls it made, stderr)."""
    bindir, state = tmp_path / "bin", tmp_path / "state"
    bindir.mkdir(exist_ok=True)
    state.mkdir(exist_ok=True)
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(docker.stat().st_mode | stat.S_IXUSR)
    (state / "phases").write_text("".join(p + "\n" for p in phases))
    (state / "statuses").write_text("".join(f"{s}\n" for s in statuses))
    (state / "calls").write_text("")
    p = subprocess.run(
        ["bash", str(REPO / "scripts" / "run_generation.sh"), "--gen", "0", "--run", "t", *argv], cwd=REPO,
        env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FAKE_DOCKER_STATE": str(state), **env},
        capture_output=True, text=True, timeout=120, check=False)
    return p.returncode, (state / "calls").read_text().split("\n")[:-1], p.stderr


def test_driver_follows_a_stage_between_the_containers(tmp_path):
    # SELECT is done; TRAIN hands over four times, then the rest runs in the dev container
    rc, calls, err = run_driver(tmp_path, ["train"], [75, 75, 75, 75, 0, 0])
    assert rc == 0, err
    assert calls == ["train train TRAIN", "dev dev TRAIN", "train train TRAIN", "dev dev TRAIN", "train train TRAIN",
                     "dev dev -"]
    assert "the stage continues in the dev container (hand-over 1)" in err

    # a generation that was interrupted while TRAIN waited for the dev container resumes there
    rc, calls, err = run_driver(tmp_path, ["train:dev"], [75, 0], "--until", "TRAIN")
    assert rc == 0 and calls == ["dev dev TRAIN", "train train TRAIN"], err

    # from the start: step 1 in dev, TRAIN in one pass in the train container (the default strategy), step 3 in dev
    rc, calls, err = run_driver(tmp_path, ["pre", "train"], [0, 0, 0])
    assert rc == 0 and calls == ["dev dev SELECT", "train train TRAIN", "dev dev -"], err


def test_driver_passes_other_exit_statuses_on_and_stops_endless_handovers(tmp_path):
    rc, calls, err = run_driver(tmp_path, ["train"], [75, 2])
    assert rc == 2 and calls == ["train train TRAIN", "dev dev TRAIN"], err  # needs attention: no step 3
    rc, calls, err = run_driver(tmp_path, ["eval"], [3])
    assert rc == 3 and calls == ["dev dev -"], err  # META trials pending
    rc, calls, err = run_driver(tmp_path, ["train"], [75] * 10, RSI_MAX_HOPS="4")
    assert rc == 1 and len(calls) == 4 and "handed over between the containers 4 times" in err
    rc, calls, err = run_driver(tmp_path, ["done"], [])
    assert rc == 0 and calls == [] and "nothing to do" in err


def test_driver_keeps_the_contract_of_the_meta_trials(tmp_path):
    """scripts/run_lineage.sh and scripts/run_meta_trials.sh depend on it: hand-overs are consumed by the
    driver, status 3 (META planned trials) of the last container step is the driver's own status, and
    --config / --until work as before."""
    rc, calls, err = run_driver(tmp_path, ["train"], [75, 75, 0, 3])
    assert rc == 3, err
    assert calls == ["train train TRAIN", "dev dev TRAIN", "train train TRAIN", "dev dev -"]
    rc, calls, err = run_driver(tmp_path, ["eval:train"], [75, 3])  # also when the last step itself was handed over
    assert rc == 3 and calls == ["train train -", "dev dev -"], err

    # a trial of run_meta_trials.sh: its own config, until BUILD, TRAIN in two containers on the way
    rc, calls, err = run_driver(tmp_path, ["pre", "train"], [0, 75, 75, 0, 0], "--config", "x/trial.yaml",
                                "--until", "BUILD")
    assert rc == 0, err
    assert calls == ["dev dev SELECT", "train train TRAIN", "dev dev TRAIN", "train train TRAIN", "dev dev BUILD"]
    assert (tmp_path / "state" / "runconfig").read_text().strip() == "x/trial.yaml"
    rc, calls, err = run_driver(tmp_path, ["pre"], [0], "--until", "TEACH")
    assert rc == 0 and calls == ["dev dev TEACH"] and "stopped after TEACH as requested" in err
