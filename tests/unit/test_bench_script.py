"""scripts/run_public_bench.py end to end with a fake server: files written, GPQA hygiene, sealed guard."""
import csv
import importlib.util
import json
import pathlib

import pytest

from rsi.store.schemas import Attempt

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "run_public_bench.py"
SECRET = "INVENTED-QUESTION-TEXT-MUST-NOT-BE-WRITTEN"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("run_public_bench", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "bench"
    (r / "aime_2025").mkdir(parents=True)
    (r / "aime_2025" / "aime2025-I.jsonl").write_text(
        "".join(json.dumps({"question": f"Toy {k}: what is {k} + 200?", "answer": str(200 + k)}) + "\n"
                for k in range(1, 13)))
    (r / "gpqa_diamond").mkdir()
    with open(r / "gpqa_diamond" / "gpqa_diamond.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2",
                                          "Incorrect Answer 3", "Record ID"])
        w.writeheader()
        for k in range(12):
            w.writerow({"Question": f"{SECRET} {k}", "Correct Answer": f"right{k}", "Incorrect Answer 1": "w1",
                        "Incorrect Answer 2": "w2", "Incorrect Answer 3": "w3", "Record ID": f"rec{k:03d}"})
    return r


class FakeClient:
    """Echoes the prompt (as a model quoting the question would) and then answers."""

    calls = 0

    def __init__(self, *args, **kwargs):
        pass

    async def complete(self, *, task_id, prompt, config, seed, role, level, ckpt, **_):
        FakeClient.calls += 1
        answer = "Answer: A" if task_id.startswith("gpqa") else "\\boxed{201}"
        return Attempt(attempt_id=f"{task_id}:{seed}", task_id=task_id, ckpt=ckpt, role=role, config=config,
                       level=level, text=f"{prompt}\n{answer}", n_api_calls=1, out_tokens=7, wall_s=0.1, gpu_s=0.1,
                       seed=seed)

    async def aclose(self):
        pass


async def run(script, monkeypatch, root, out, *extra):
    monkeypatch.setattr(script, "Client", FakeClient)
    monkeypatch.setattr("sys.argv", ["run_public_bench.py", "--base", "http://fake/v1", "--root", str(root),
                                     "--out", str(out), "--seeds", "0,1", "--max-tokens", "100", *extra])
    return await script.main()


async def test_writes_results_and_never_gpqa_text(script, monkeypatch, root, tmp_path, capsys):
    out = tmp_path / "out"
    FakeClient.calls = 0
    assert await run(script, monkeypatch, root, out, "--benchmarks", "aime_2025,gpqa_diamond,arc_agi_2",
                     "--save-outputs", "--ckpt", "m0") == 0
    captured = capsys.readouterr()
    printed = json.loads(captured.out.strip().splitlines()[-1])
    assert printed["skipped"] == {"arc_agi_2": "not fetched (FileNotFoundError)"}
    assert SECRET not in captured.out and SECRET not in captured.err

    rows = [json.loads(line) for line in (out / "aime_2025.jsonl").read_text().splitlines()]
    assert rows and all(r["half"] == "gate" and r["ckpt"] == "m0" and r["domain"] == "aime_2025" for r in rows)
    assert {r["seed"] for r in rows} == {0, 1} and len(rows) == 2 * len({r["task_id"] for r in rows})
    assert all(r["correct"] == (r["task_id"] == "aime_2025/I-1") for r in rows)  # the fake always says 201
    summary = json.loads((out / "summary.json").read_text())
    assert summary["half"] == "gate" and summary["seeds"] == [0, 1] and summary["max_tokens"] == 100
    assert set(summary["benchmarks"]) == {"aime_2025", "gpqa_diamond"}
    assert summary["benchmarks"]["gpqa_diamond"]["results"] == len((out / "gpqa_diamond.jsonl").read_text().splitlines())

    # model outputs are saved for AIME, never for the gated benchmark, and no file contains question text
    assert (out / "aime_2025.outputs.jsonl").exists() and not (out / "gpqa_diamond.outputs.jsonl").exists()
    for path in out.iterdir():
        assert SECRET not in path.read_text(), path.name

    # a second run reuses the finished benchmarks instead of calling the server again
    n = FakeClient.calls
    assert await run(script, monkeypatch, root, out, "--benchmarks", "aime_2025,gpqa_diamond", "--ckpt", "m0") == 0
    assert FakeClient.calls == n
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["reused"] == ["aime_2025", "gpqa_diamond"]
    assert await run(script, monkeypatch, root, out, "--benchmarks", "aime_2025", "--ckpt", "other") == 0
    assert FakeClient.calls > n  # another checkpoint label: not reusable


async def test_sealed_half_needs_explicit_permission(script, monkeypatch, root, tmp_path):
    with pytest.raises(SystemExit):
        await run(script, monkeypatch, root, tmp_path / "o1", "--benchmarks", "aime_2025", "--half", "sealed")
    assert not (root / "sealed_uses.jsonl").exists()
    assert await run(script, monkeypatch, root, tmp_path / "o2", "--benchmarks", "aime_2025", "--half", "sealed",
                     "--allow-sealed", "--limit", "2") == 0
    uses = [json.loads(line) for line in (root / "sealed_uses.jsonl").read_text().splitlines()]
    assert len(uses) == 1 and uses[0]["half"] == "sealed" and uses[0]["benchmarks"] == ["aime_2025"]
    rows = [json.loads(line) for line in (tmp_path / "o2" / "aime_2025.jsonl").read_text().splitlines()]
    assert {r["half"] for r in rows} == {"sealed"} and len({r["task_id"] for r in rows}) == 2


async def test_unknown_benchmark_is_rejected(script, monkeypatch, root, tmp_path):
    with pytest.raises(SystemExit):
        await run(script, monkeypatch, root, tmp_path / "o", "--benchmarks", "imagenet")
