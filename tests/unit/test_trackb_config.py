"""Track B configuration (configs/track_b.yaml), its replicas in docker/compose.yaml, and the
pure parts of the loop-SD data builder. No torch, no server."""
import copy
import json
import re
from pathlib import Path

import pytest
import yaml

from rsi.orchestrator.config import ConfigError, load_config
from rsi.pipeline import trackb
from rsi.store.schemas import InferenceConfig, Track
from rsi.train import loop_sd as ls

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "track_b.yaml"


def write_config(tmp_path, change=lambda data: None, name="track_b.yaml") -> Path:
    """A copy of the shipped configuration with `change(data)` applied, next to its strategy file."""
    data = yaml.safe_load(CONFIG.read_text())
    change(data)
    (tmp_path / "strategy").mkdir(exist_ok=True)
    (tmp_path / "strategy" / "default.yaml").write_text((REPO / "configs" / "strategy" / "default.yaml").read_text())
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data))
    return path


# ---------------------------------------------------------------- the shipped file

def test_shipped_configuration_loads():
    setup = trackb.load_trackb_config(CONFIG)
    run, tb = setup.run, setup.track_b
    assert run.track == Track.b and run.base_model == "thinkingmachines/TML-d24-varloop-research"
    assert (tb.student_passes, tb.teacher_passes) == (1, 3)
    assert tb.urls(1) == ("http://127.0.0.1:8010/v1", "http://127.0.0.1:8011/v1")
    assert tb.urls(3) == ("http://127.0.0.1:8012/v1", "http://127.0.0.1:8013/v1")
    assert run.replicas.urls == tb.urls(1)  # every stage's default replicas are the student group
    with pytest.raises(KeyError):
        tb.urls(5)
    std = run.inference.standard.to_inference_config()
    assert std == InferenceConfig(reasoning_effort=0.7, max_tokens=16000)
    assert trackb.inference_at(std, 3).loop_num_passes == 3 and std.loop_num_passes is None
    # defaults the task statement asks for
    assert tb.teacher_weights == "base"
    assert tb.train.loss == "loop_sd" and tb.train.loop_teacher == "base"
    assert [s.model_dump() for s in tb.steps()] == [{"passes": 3, "samples": 1}]
    assert tb.teach.loopcd.enabled is False and tb.loopcd_last == 3 and tb.teach.loopcd.cache == "none"
    assert tb.eval.teacher_passes_check is True
    assert setup.strategy.train.params == {}
    assert "replica_groups" not in tb.result_fields() and tb.result_fields()["teacher_passes"] == 3


def test_the_file_without_its_section_is_a_plain_run_config(tmp_path, monkeypatch):
    """What the orchestrator's own loader takes, with the section handed over by $RSI_TRACKB_CONFIG."""
    plain = write_config(tmp_path, lambda d: d.pop("track_b"), name="run.yaml")
    run, _ = load_config(plain)
    assert run.track == Track.b
    if getattr(run, "track_b", None) is None:  # until RunConfig has the field
        monkeypatch.delenv(trackb.CONFIG_ENV, raising=False)
        with pytest.raises(ConfigError, match="RSI_TRACKB_CONFIG"):
            trackb.trackb_config(run)
    monkeypatch.setenv(trackb.CONFIG_ENV, str(CONFIG))
    assert trackb.trackb_config(run) == trackb.load_trackb_config(CONFIG).track_b
    # a file that holds only the section works too
    only = tmp_path / "section.yaml"
    only.write_text(yaml.safe_dump(yaml.safe_load(CONFIG.read_text())["track_b"]))
    monkeypatch.setenv(trackb.CONFIG_ENV, str(only))
    assert trackb.trackb_config(run).teacher_passes == 3


def test_section_carried_by_the_run_config(monkeypatch):
    """Once `RunConfig` has a `track_b` field (a plain mapping), the settings come from there."""
    from types import SimpleNamespace

    monkeypatch.delenv(trackb.CONFIG_ENV, raising=False)
    section = yaml.safe_load(CONFIG.read_text())["track_b"]
    want = trackb.load_trackb_config(CONFIG).track_b
    assert trackb.trackb_config(SimpleNamespace(track_b=section)) == want
    assert trackb.trackb_config(SimpleNamespace(track_b=want)) is want
    with pytest.raises(ConfigError, match="teacher_passes"):
        trackb.trackb_config(SimpleNamespace(track_b={**section, "teacher_passes": 1}))


def test_cli_check(tmp_path, capsys):
    assert trackb.main(["check", str(CONFIG)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["replica_groups"] == {"1": ["http://127.0.0.1:8010/v1", "http://127.0.0.1:8011/v1"],
                                     "3": ["http://127.0.0.1:8012/v1", "http://127.0.0.1:8013/v1"]}
    bad = write_config(tmp_path, lambda d: d["track_b"].update(teacher_passes=1))
    assert trackb.main(["check", str(bad)]) == 2
    assert "teacher_passes" in capsys.readouterr().err


@pytest.mark.parametrize("change, message", [
    (lambda d: d["track_b"].update(teacher_passes=1), "must be above student_passes"),
    (lambda d: d["track_b"].update(teacher_passes=5), "no group for teacher_passes = 5"),
    (lambda d: d["track_b"].update(student_passes=2), "no group for student_passes = 2"),
    (lambda d: d["track_b"]["replica_groups"][1].update(urls=["http://127.0.0.1:8010/v1"]), "in two groups"),
    (lambda d: d["track_b"]["replica_groups"][1].update(passes=1), "one group per pass count"),
    (lambda d: d["track_b"]["replica_groups"][1].update(urls=["127.0.0.1:8012"]), "must be http"),
    (lambda d: d["track_b"]["replica_groups"][1].update(passes=6), "less than or equal to 5"),
    (lambda d: d["track_b"]["teach"].update(more_passes=[{"passes": 5}]), "no replica group serves 5"),
    (lambda d: d["track_b"]["teach"].update(more_passes=[{"passes": 1}]), "not more than the student"),
    (lambda d: d["track_b"]["teach"]["loopcd"].update(first_passes=3), "first_passes must be below"),
    (lambda d: d["track_b"]["teach"]["loopcd"].update(cache="shared"), "none"),
    (lambda d: d["track_b"]["train"].update(loss="opsd"), "loop_sd"),
    (lambda d: d["track_b"]["train"].update(loop_teacher="ema"), "snapshot"),
    (lambda d: d["track_b"].update(teacher_weights="merged"), "base"),
    (lambda d: d["track_b"].update(passes=3), "Extra inputs"),
    (lambda d: d.update(track="A"), "needs `track: B`"),
    (lambda d: d["replicas"].update(urls=["http://127.0.0.1:8000/v1"]), "student-pass group"),
    (lambda d: d.pop("track_b"), "no `track_b` section"),
    (lambda d: d.update(unknown_key=1), "unknown_key"),
])
def test_invalid_configurations_are_rejected(tmp_path, change, message):
    with pytest.raises(ConfigError, match=re.escape(message)):
        trackb.load_trackb_config(write_config(tmp_path, change))


def test_more_passes_schedule_and_loopcd_settings(tmp_path):
    def change(d):
        d["track_b"]["replica_groups"].append({"passes": 5, "urls": ["http://127.0.0.1:8014/v1"]})
        d["track_b"]["teach"]["more_passes"] = [{"passes": 3, "samples": 4}, {"passes": 5}]
        d["track_b"]["teach"]["loopcd"].update(enabled=True, last_passes=5, omega=1.5, adaptive=True, cache="per_pass")

    tb = trackb.load_trackb_config(write_config(tmp_path, change)).track_b
    assert [(s.passes, s.samples) for s in tb.steps()] == [(3, 4), (5, 1)]
    decode = trackb.loopcd_decode(tb, max_new_tokens=777, use_adapter=False)
    assert (decode.mode, decode.pass_counts, decode.omega, decode.adaptive) == ("loopcd", (1, 5), 1.5, True)
    assert decode.max_new_tokens == 777 and decode.cache == "per_pass" and decode.use_adapter is False
    off = trackb.load_trackb_config(write_config(tmp_path, lambda d: d["track_b"]["teach"].update(more_passes=[])))
    assert off.track_b.steps() == ()


# ---------------------------------------------------------------- docker/compose.yaml

def test_compose_replicas_match_the_configuration():
    compose = yaml.safe_load((REPO / "docker" / "compose.yaml").read_text())
    services = compose["services"]
    tb = trackb.load_trackb_config(CONFIG).track_b
    track_a_ports = {services[f"vllm{i}"]["ports"][0] for i in range(4)}
    by_port: dict[int, int] = {}
    for name in ("vllm-b-s0", "vllm-b-s1", "vllm-b-t0", "vllm-b-t1"):
        svc = services[name]
        assert svc["profiles"] == ["trackb"]  # not started or stopped by `make serve` / `make stop`
        (port,) = svc["ports"]
        assert port.startswith("127.0.0.1:") and port.endswith(":8000") and port not in track_a_ports
        cmd = svc["command"]
        assert "TML-d24-varloop-research" in cmd[0]
        # the same run-time LoRA settings as the Track A replicas
        assert svc["environment"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"
        assert {"--enable-lora", "--max-lora-rank=64"} <= set(cmd) and set(cmd) >= {
            c for c in services["vllm0"]["command"] if c.startswith("--")}
        assert any(v.endswith("/ckpt:/ckpt:ro") for v in svc["volumes"])
        overrides = cmd[cmd.index("--hf-overrides") + 1]
        default = re.sub(r"\$\{TRACKB_(?:STUDENT|TEACHER)_PASSES:-(\d)\}", r"\1", overrides)
        text = json.loads(default)["text_config"]
        assert text["loop_share_cache"] is True
        by_port[int(port.split(":")[1])] = text["loop_num_passes"]
        gpu = svc["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"][0]
        assert re.fullmatch(r"\$\{TRACKB_[ST][01]_GPU:-[4-7]\}", gpu)
    assert not {8000, 8001, 8002, 8003} & set(by_port)
    want = {int(u.split(":")[2].split("/")[0]): g.passes for g in tb.replica_groups for u in g.urls}
    assert by_port == want == {8010: 1, 8011: 1, 8012: 3, 8013: 3}


# ---------------------------------------------------------------- loop-SD data (pure)

def sample(task, index, passed, answer="ans", reasoning="think", complete=True, **kw):
    return {"task_id": task, "index": index, "answer": answer, "reasoning": reasoning, "out_tokens": 30,
            "complete": complete, "passed": passed, "flags": [], "source": "student_stage", **kw}


SAMPLES = [
    sample("solved", 0, True), sample("solved", 1, True),
    sample("unstable", 0, True), sample("unstable", 1, False), sample("unstable", 2, False),
    sample("failed", 0, False), sample("failed", 1, False, complete=False, answer="", reasoning="cut o"),
    sample("unjudged", 0, None),
    sample("empty", 0, False, answer="", reasoning=None),
]


def test_choose_tasks_frontier_all_and_holdout():
    train, held = trackb.choose_tasks(SAMPLES, which="frontier")
    assert sorted(train) == ["failed", "unjudged", "unstable"] and held == []  # not the always-solved task
    train_all, _ = trackb.choose_tasks(SAMPLES, which="all")
    assert sorted(train_all) == ["failed", "solved", "unjudged", "unstable"]  # never a task without any text
    # deterministic in the seed, and a cut keeps a prefix of the same order
    assert trackb.choose_tasks(SAMPLES, which="all", seed=3) == trackb.choose_tasks(SAMPLES, which="all", seed=3)
    order = trackb.choose_tasks(SAMPLES, which="all", seed=3)[0]
    assert trackb.choose_tasks(SAMPLES, which="all", seed=3, max_tasks=2)[0] == order[:2]
    assert {tuple(trackb.choose_tasks(SAMPLES, which="all", seed=s)[0]) for s in range(8)} != {tuple(order)}
    # held-out tasks are disjoint from the training tasks; one task always stays to train on
    train, held = trackb.choose_tasks(SAMPLES, which="all", heldout_tasks=1, seed=3)
    assert held == order[:1] and train == order[1:]
    train, held = trackb.choose_tasks(SAMPLES, which="all", heldout_tasks=99)
    assert len(train) == 1 and len(held) == 3 and not set(train) & set(held)
    assert trackb.choose_tasks([], which="all") == ([], [])
    with pytest.raises(ValueError):
        trackb.choose_tasks(SAMPLES, which="hard")


def test_loop_sd_records_are_what_the_trainer_reads(tmp_path):
    prompts = {t: f"Question about {t}?" for t in ("solved", "unstable", "failed", "unjudged", "empty")}
    records, counts = trackb.loop_sd_records(SAMPLES, prompts, ["unstable", "failed", "empty"], effort="medium",
                                             round_no=2, per_task=2)
    assert [r["id"] for r in records] == ["unstable:r2:0", "unstable:r2:1", "failed:r2:0", "failed:r2:1"]
    assert counts == {"n_records": 4, "n_tasks": 2, "n_tasks_without_sample": 1, "n_incomplete": 1,
                      "n_empty_samples": 1}
    cut = records[3]
    assert cut == {"id": "failed:r2:1", "messages": [{"role": "user", "content": "Question about failed?"}],
                   "answer": "", "reasoning": "cut o", "complete": False, "reasoning_effort": "medium"}
    # the file is exactly the trainer's input format: rollouts whose teacher sees the same prompt
    path = tmp_path / "rounds" / "r2" / "rollouts.jsonl"
    trackb.write_records(path, records)
    loaded = ls.load_loop_data(path)
    assert all(isinstance(r, ls.Rollout) for r in loaded) and len(loaded) == 4
    first = loaded[0]
    assert first.messages == first.teacher_messages == ({"role": "user", "content": "Question about unstable?"},)
    assert (first.answer, first.reasoning, first.complete, first.reasoning_effort) == ("ans", "think", True, "medium")
    assert loaded[3].complete is False and loaded[3].output_text().endswith("cut o")  # the block is left open
    assert len({r.id for r in loaded}) == 4
    ls.split_holdout([r.id for r in loaded], 1)  # unique ids: the trainer's own split works on them too
    # every usable sample when no limit is given; an unknown task id is a caller error
    assert trackb.loop_sd_records(SAMPLES, prompts, ["unstable"], effort=None)[1]["n_records"] == 3
    with pytest.raises(KeyError):
        trackb.loop_sd_records(SAMPLES, {}, ["unstable"], effort=None)


def test_copy_of_samples_is_not_modified():
    before = copy.deepcopy(SAMPLES)
    trackb.loop_sd_records(SAMPLES, {"failed": "q"}, ["failed"], effort="low")
    trackb.choose_tasks(SAMPLES)
    assert SAMPLES == before
