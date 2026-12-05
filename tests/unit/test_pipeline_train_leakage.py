"""No benchmark item and no canary reaches the input of any trainer (review 4810811444).

A benchmark is installed by the admin import (`plugins.install`: a keyed hashed index and its
canary) and is NOT registered in this process: only its index protects it. The student's failed
answers - never part of SELECT's examples - carry the benchmark's item (in another width and
spacing) or its canary; every verified answer is clean. So the strings pass SELECT and reach TRAIN
through what TRAIN adds: the failed answers of SRT's revision examples, the student's samples of
the OPSD / GRPO rounds (the STUDENT stage's, then new ones). After SELECT a second benchmark is
installed whose item is the prompt of one selected task: TRAIN must keep that one out as well.
Every file a trainer is given is read back and must hold none of them."""
import json
from pathlib import Path

import pytest
import yaml
from test_pipeline_train import Crash, World  # the TRAIN world of the stage tests

from rsi.eval.benchmarks import dedup, plugins
from rsi.orchestrator.stages import State
from rsi.pipeline import train as tr
from rsi.pipeline.testing import FakeRoundTrainer
from rsi.store.schemas import Attempt, Role, Task

ITEM = ("配送予定日の変更手順を教えてください。来週の火曜日から木曜日のいずれかに、"
        "午前中の時間帯で受け取れるように変更したいと考えています。")
CANARY = "MINE-CANARY-7c41d09e-keep-out-of-training"


def _wide(text):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in text)


LEAK_ITEM = " ".join(ITEM[i:i + 4] for i in range(0, len(ITEM), 4))  # the item, spaced out
LEAK_CANARY = _wide(CANARY.lower())  # the canary, full-width and lower case


def _install(root: Path, src: Path, name: str, prompts: list[str], canary: str | None = None) -> None:
    src.mkdir(parents=True)
    (src / "items.jsonl").write_text("".join(json.dumps({"id": f"q{i}", "prompt": p, "answer": i}) + "\n"
                                             for i, p in enumerate(prompts)), encoding="utf-8")
    spec = {"name": name, "format": "exact", "data": "items.jsonl", **({"canary": canary} if canary else {})}
    (src / f"{name}.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True), encoding="utf-8")
    plugins.install(plugins.load_spec(src / f"{name}.yaml"), src / "items.jsonl", root)


@pytest.fixture
def bench(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    monkeypatch.setenv("RSI_BENCH_ROOT", str(root))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    others = [f"A different question number {i} about shipping a parcel to an island post office." for i in range(5)]
    _install(root, tmp_path / "src_mine", "mine", [ITEM, *others], canary=CANARY)
    plugins.reset()  # installed, not registered here: the hashed index alone covers it
    assert not plugins.user_benchmarks() and (root / "user_index" / "mine.idx").is_file()
    yield root
    plugins.reset()


class LeakyWorld(World):
    """The stage tests' world, but the student's wrong answers to abduction tasks carry benchmark
    material (the item or the canary, by seed); its wrong induction answers stay clean."""

    def answer(self, call):
        out = super().answer(call)
        if call["role"] == Role.student and out == "f()":
            return out + "\n" + (LEAK_ITEM if call["seed"] % 2 else LEAK_CANARY)
        return out


def _strings(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _leaks(path, extra=()):
    """The records of a trainer's input file that hold the item, the canary or one of `extra`."""
    needles = [dedup.normalize(x) for x in (ITEM, *extra)]
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            text = "\n".join(_strings(json.loads(line)))
            if dedup.squeeze(CANARY) in dedup.squeeze(text) or any(n in dedup.normalize(text) for n in needles):
                out.append(line)
    return out


def _leaky_world(tmp_path, bench, overrides, monkeypatch=None):
    w = LeakyWorld(tmp_path, overrides, monkeypatch=monkeypatch)
    failed = [a.text for a in w.reg.iter_records(Attempt, 0) if a.role == Role.student and a.text.startswith("f()\n")]
    assert any(LEAK_ITEM in t for t in failed) and any(LEAK_CANARY in t for t in failed)  # the material is there
    late = w.examples[0].messages[0]["content"]  # after SELECT, a benchmark item: TRAIN alone can keep it out
    _install(bench, tmp_path / "src_late", "late", [late])
    return w, late


LOSSES = {
    "sft": "strategy.train.params={loss: sft}",
    "srt": "strategy.train.params={loss: srt}",
    "srt_then_opsd": "strategy.train.params={loss: srt_then_opsd, rounds: 1, steps_per_round: 3}",
    "opsd": "strategy.train.params={loss: opsd, rounds: 1, steps_per_round: 3}",
    "sft_then_opsd": "strategy.train.params={loss: sft_then_opsd, rounds: 1, steps_per_round: 3}",
    "grpo": "strategy.train.params={loss: grpo, rounds: 1, steps_per_round: 3, rollouts_per_task: 2}",
}


@pytest.mark.parametrize("loss", list(LOSSES))
def test_no_trainer_input_of_any_loss_holds_benchmark_material(tmp_path, bench, loss):
    w, late = _leaky_world(tmp_path, bench, LOSSES[loss])
    out, _ = w.drive()
    given = [c["examples_path"] for c in w.sft.calls] + [c["rollouts_path"] for c in w.rounds.calls]
    assert given and len(given) == (loss in tr.SFT_PHASE) + (loss in tr.ROUND_TRAINER)
    for path in given:
        assert _leaks(path, [late]) == [], (loss, path)
    work = w.root / "work" / "gen_0000" / f"{State.TRAIN.value}-tr"
    written = [*(work / "data").glob("*.jsonl"), *(work / "rounds").glob("r*/rollouts.jsonl")]
    assert len(written) >= len(given) - (loss == "sft")  # (sft: SELECT's file when nothing was left out)
    for path in written:  # what TRAIN wrote for a trainer (the sampled chunks are the model's raw output)
        assert _leaks(path, [late]) == [], path
    if loss in tr.SRT_PHASE:  # the revision examples of clean failed answers are trained on
        examples = [json.loads(x) for x in Path(w.sft.calls[0]["examples_path"]).read_text().splitlines()]
        rev = [e for e in examples if e["id"].endswith(":rev")]
        assert rev and all(not e["messages"][1]["content"].startswith("f()") for e in rev)
        assert w.ctx().steps.result("sft")["data"]["n_revision"] == len(rev)
    if loss in tr.ROUND_TRAINER:  # rollouts of the tasks whose samples are clean are trained on
        assert w.rounds.calls[0]["rollouts"]
    if loss == "grpo":  # the groups are judged on what is left
        (r1,) = w.record(out)["rounds"]["rounds"]
        groups = {}
        for line in w.rounds.calls[0]["rollouts"]:
            groups.setdefault(line["group"], set()).add(line["reward"])
        assert r1["rollouts"]["mixed_groups"] == sum(len(v) > 1 for v in groups.values()) > 0
        assert r1["rollouts"]["n_rollouts"] == len(w.rounds.calls[0]["rollouts"])
    # silent: nothing in the record names the check, a benchmark or what was left out because of it
    record = json.dumps(w.record(out)).lower()
    assert not any(word in record for word in ("bench", "canary", "filter", "near", "leak", "dropped"))


def test_without_the_check_the_material_would_reach_the_trainers(tmp_path, bench, monkeypatch):
    """The control: the same world with TRAIN's check switched off leaks into every kind of input."""
    monkeypatch.setattr(tr, "_clean_lines", lambda lines, rt: list(lines))
    w, _ = _leaky_world(tmp_path, bench, LOSSES["srt_then_opsd"])
    w.drive()
    assert _leaks(w.sft.calls[0]["examples_path"]) and _leaks(w.rounds.calls[0]["rollouts_path"])


def test_stored_rollouts_are_checked_again_before_they_are_trained_on(tmp_path, bench, monkeypatch):
    """A round whose rollouts were written before the check existed (or before a benchmark was
    installed) and whose training had not run yet: the file is checked when the stage resumes."""
    w, _ = _leaky_world(tmp_path, bench, LOSSES["grpo"])
    w.rounds.fail_at = {1: Crash()}
    with monkeypatch.context() as m:
        m.setattr(tr, "_clean_lines", lambda lines, rt: list(lines))  # an older version wrote the file
        with pytest.raises(Crash):
            w.drive()
    path = w.rounds.calls[0]["rollouts_path"]
    assert w.ctx().steps.names() == ["r1.rollouts"] and _leaks(path)
    n_before = len(w.rounds.calls[0]["rollouts"])
    w.rounds = FakeRoundTrainer()
    w.stage.trainers.update(grpo=w.rounds)
    out, _ = w.drive()
    (call,) = w.rounds.calls
    assert call["rollouts_path"] == path and _leaks(path) == [] and 0 < len(call["rollouts"]) < n_before
    (r1,) = w.record(out)["rounds"]["rounds"]
    assert r1["rollouts"]["n_rollouts"] == len(call["rollouts"]) and r1["rollouts"]["mixed_groups"] > 0


# ---------------------------------------------------------------- Track B (loop self-distillation)

def _track_b_world(tmp_path):
    from test_trackb_pipeline import train_env

    env, inp = train_env(tmp_path, n_tasks=0)
    for i in range(6):  # the first sample of every task is wrong, half of them carry benchmark material
        t = env.task(f"t{i}")
        env.student_sample(t, 0, "wrong" + ("" if i % 2 else "\n" + (LEAK_ITEM if i % 4 else LEAK_CANARY)))
        env.student_sample(t, 1, t.task_id.upper() if i % 3 == 0 else "wrong")
    return env, inp


def test_loop_sd_records_are_cleaned_by_the_shared_check(tmp_path, bench):
    """Loop self-distillation reads text (prompt, answer, reasoning of the student's samples):
    `select.clean_records` is the check its record writer needs (see the xfail below)."""
    from rsi.pipeline import trackb
    from rsi.pipeline.select import clean_records

    env, _ = _track_b_world(tmp_path)
    samples = trackb.student_stage_samples(env.rt, 0, env.base)
    ids = sorted({s["task_id"] for s in samples})
    records, _ = trackb.loop_sd_records(samples, {i: env.rt.registry.get(Task, i).prompt for i in ids}, ids,
                                        effort="medium")
    clean = clean_records(records)
    assert len(clean) == len(records) - 3 and all("wrong\n" not in r["answer"] for r in clean)
    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    assert len(_leaks(path)) == 3


def test_track_b_loop_sd_inputs_hold_no_benchmark_material(tmp_path, bench):
    from test_trackb_pipeline import LoopSD

    from rsi.pipeline import trackb

    env, inp = _track_b_world(tmp_path)
    trainer = LoopSD()
    trackb.train_trackb(env.rt, env.ctx(State.TRAIN), inp, tb=env.tb, trainers={"loop_sd": trainer})
    (call,) = trainer.calls
    assert _leaks(call["rollouts_path"]) == [] and _leaks(call["heldout_path"]) == []


def test_record_text_reads_what_every_trainer_reads():
    from rsi.pipeline.select import record_text, trained_text
    from rsi.train import data as D

    call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "/notes"}}}
    turns = [{"role": "assistant", "content": "looking", "reasoning_content": "first the notes",
              "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "the notes say 7"}]
    ex = D.SFTExample(messages=({"role": "user", "content": "q"}, *turns), answer="7", reasoning="so 7",
                      train_turns="all")
    assert record_text(ex.to_dict()) == trained_text(ex)
    ro = D.Rollout(messages=({"role": "user", "content": "q"},),
                   teacher_messages=({"role": "user", "content": "q [reference] 7"},), answer="7",
                   reasoning="so 7", turns=tuple(turns), id="e:r1:0")
    text = record_text({**ro.to_dict(), "group": "task-1", "reward": 0.5})
    for piece in ("q [reference] 7", "first the notes", "read_file", "/notes", "the notes say 7", "so 7"):
        assert piece in text
    assert "task-1" not in text and "e:r1:0" not in text
    assert "later field" in record_text({"answer": "a", "context": "a later field"})  # checked without a change
