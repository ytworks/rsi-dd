"""scripts/run_selfwrite.py step by step, as the containers would run it, with a fake
server and the tiny model standing in for the real one. Real: review / grading tasks
(holdout generator), the harness scorer, extraction hooks, the sandbox, validation,
composition, adapter conversion, the loop. Fake: the replicas (what a model answers is
scripted per model name) and `extract_inkling`'s model loading. Train image.
"""
import hashlib
import importlib.util
import json
import pathlib
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("numpy")

from rsi.edit import extract as X
from rsi.edit import grading
from rsi.edit import testing as T
from rsi.store.schemas import Attempt
from rsi.train import _runtime as rt

SCRIPT = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "run_selfwrite.py"
BASE_NAME = "thinkingmachines/Inkling-2-Mini"
URLS = "http://r0/v1,http://r1/v1"

EDIT = '''\
import numpy as np
import edit_api as E

m = "layers.{layer}.self_attn.{kind}.linear"
E.add_rank1(m, E.contrast(m, "out"), E.contrast(m, "in"), scale={scale})
print("review:", E.review()["n_correct"], E.review()["n_incorrect"])
'''


def frac(*parts) -> float:
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:8], 16) / 2**32


class Server:
    """What the fake replicas know: which adapters are loaded, how good each model is, and
    what each proposal request is answered with."""

    def __init__(self):
        self.loaded = {"http://r0/v1": [BASE_NAME], "http://r1/v1": [BASE_NAME]}
        self.posts, self.requests = [], []
        self.quality = {BASE_NAME: 0.5}   # model name -> probability of a correct answer
        self.replies = []                 # replies to proposal requests, in request order
        self.answers = {}                 # prompt -> expected answer (filled from the generator)
        self.fail = set()                 # model names whose requests raise

    def models(self, url):
        return list(self.loaded[url])

    def post(self, url, endpoint, body):
        self.posts.append((url.rsplit("/", 2)[-2], endpoint.split("_")[0], body["lora_name"], body.get("lora_path")))
        if endpoint == "load_lora_adapter":
            self.loaded[url].append(body["lora_name"])
        else:
            self.loaded[url].remove(body["lora_name"])

    def text(self, model, task_id, prompt, seed):
        if model not in self.loaded["http://r0/v1"]:
            raise RuntimeError(f"model {model} is not loaded")
        if model in self.fail:
            raise RuntimeError("HTTP 500")
        self.requests.append((model, task_id, seed))
        if task_id.startswith("selfwrite-"):
            return self.replies.pop(0)
        answer = self.answers[prompt]
        return f"Let me think.\n{answer if frac(task_id, seed) < self.quality[model] else answer + 1}"


@pytest.fixture
def env(tmp_path, monkeypatch):
    server = Server()
    tiny = T.build_base()

    class Client:
        def __init__(self, urls, model=None, max_concurrency=256, **_):
            assert urls == URLS.split(",")
            self.model = model

        async def complete_full(self, *, task_id, prompt, config, seed, role, level=0, ckpt="", **_):
            att = Attempt(attempt_id=f"{task_id}-{seed}", task_id=task_id, ckpt=ckpt, role=role, config=config,
                          level=level, text=server.text(self.model, task_id, prompt, seed), n_api_calls=1,
                          out_tokens=20, wall_s=0.01, gpu_s=0.01, seed=seed)
            return SimpleNamespace(attempt=att, reasoning="short reasoning")

        async def complete(self, **kw):
            return (await self.complete_full(**kw)).attempt

        async def aclose(self):
            pass

    import rsi.eval.holdout_gen as hg
    import rsi.serve.client as client_mod

    real_generate = hg.generate

    def generate(split, seed, n, *a, **kw):
        tasks = real_generate(split, seed, n, *a, **kw)
        server.answers.update({t.prompt: t.verifier_spec["answer"] for t in tasks})
        server.generated = getattr(server, "generated", []) + [(split, seed, n)]
        return tasks

    def extract_inkling(*, review_path, out_dir, caps, base, parent_adapter, source, max_seq_len, span, pool,
                        max_per_label, layers, kinds, on_shape_mismatch):
        """The real function with the tiny model in place of Inkling 2 Mini."""
        model = T.with_adapter(tiny, parent_adapter)
        targets = X.find_adapter_modules(model)
        batches = X.review_batches(grading.load_review(review_path), lambda s: [ord(c) % 38 + 2 for c in s],
                                   max_seq_len=max_seq_len, span=span, batch_size=8, max_per_label=max_per_label,
                                   pad_token_id=2)
        src = {"base": base, "parent_adapter_sha256": None if parent_adapter is None else rt.tensors_sha256(parent_adapter),
               **source}
        return X.extract(model, targets, batches, lambda m, inp: m(input_ids=inp["input_ids"]), out_dir, caps=caps,
                         editable=X.select_modules(list(targets), layers, kinds), pool=pool, source=src)

    real_ra = grading.ReplicaAdapters
    monkeypatch.setattr(client_mod, "Client", Client)
    monkeypatch.setattr(hg, "generate", generate)
    monkeypatch.setattr(X, "extract_inkling", extract_inkling)
    monkeypatch.setattr(grading, "ReplicaAdapters", lambda urls: real_ra(urls, models=server.models, post=server.post))
    monkeypatch.setenv("RSI_CODE_VERSION", "test-version")

    spec = importlib.util.spec_from_file_location("run_selfwrite", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "run_selfwrite", mod)  # dataclasses look their module up while it is defined
    spec.loader.exec_module(mod)
    common = ["--run", "t1", "--data-root", str(tmp_path / "data")]
    return SimpleNamespace(mod=mod, server=server, common=common, root=tmp_path / "data", tiny=tiny,
                           run_dir=tmp_path / "data" / "selfwrite" / "t1",
                           ckpt=tmp_path / "data" / "ckpt" / "selfwrite" / "t1")


INIT = ["--k-candidates", "4", "--max-barren", "1", "--review-per-template", "1", "--grade-per-template", "2",
        "--grade-seeds", "0,1", "--n-boot", "100", "--max-seq-len", "300", "--span", "all", "--max-per-label", "12",
        "--cpu-s", "30", "--wall-s", "60", "--memory-mb", "8192", "--threads", "2", "--max-output-mb", "16",
        "--kinds", "q,o"]


def step(env, capsys, name, *extra, served=False):
    capsys.readouterr()
    rc = env.mod.main([name, *env.common, *(["--urls", URLS, "--concurrency", "16"] if served else []), *extra])
    assert rc == 0
    out = capsys.readouterr().out
    return json.loads(out) if out.lstrip().startswith("{") else out


def test_a_run_step_by_step(env, capsys):
    s = env.server
    # --- init: settings are fixed once
    out = step(env, capsys, "init", *INIT)
    assert out == {"run_dir": str(env.run_dir), "ckpt_dir": str(env.ckpt), "parent": None}
    settings = json.loads((env.run_dir / "run.json").read_text())
    assert settings["k_candidates"] == 4 and settings["max_rank"] == 64 and settings["kinds"] == ["q", "o"]
    assert step(env, capsys, "init", *INIT).startswith("run t1 already initialised")
    with pytest.raises(SystemExit, match="different settings"):
        env.mod.main(["init", *env.common, *INIT, "--max-rel-fro", "0.5"])

    # --- the order of the steps is enforced
    with pytest.raises(SystemExit, match="run `review` first"):
        env.mod.main(["extract", *env.common])
    with pytest.raises(SystemExit, match="has no review yet"):
        env.mod.main(["propose", *env.common, "--urls", URLS])
    with pytest.raises(SystemExit, match="--urls"):
        env.mod.main(["review", *env.common])

    # --- generation 0: review with the base model
    out = step(env, capsys, "review", served=True)
    assert out["gen"] == 0 and out["model"] == BASE_NAME and out["n"] == 33 and 0 < out["n_correct"] < 33
    review = grading.load_review(env.run_dir / "gen_000" / "review.jsonl")
    assert len(review) == 33 and all(it.task_id.startswith("diag-") for it in review)
    assert review[0].reasoning == "short reasoning" and review[0].answer.startswith("Let me think.")
    assert s.generated[0][0] == "diag" and s.posts == []  # the base model needs no adapter
    n_requests = len(s.requests)
    assert "exists; nothing to do" in step(env, capsys, "review", served=True) and len(s.requests) == n_requests
    with pytest.raises(SystemExit, match="has no extraction yet"):
        env.mod.main(["propose", *env.common, "--urls", URLS])

    # --- extract (training container)
    out = step(env, capsys, "extract")
    n_ok = sum(it.correct for it in review)
    assert out["editable_modules"] == 6  # --kinds q,o on three layers
    assert (out["n_correct"], out["n_incorrect"]) == (min(12, n_ok), min(12, 33 - n_ok))  # --max-per-label 12
    assert "exists; nothing to do" in step(env, capsys, "extract")
    prompt = step(env, capsys, "prompt")
    assert "layers.2.self_attn.o_proj.linear | 16 x 16" in prompt and "k_proj" not in prompt.split("## Editable modules")[1].split("##")[0]
    assert "30 s of CPU time" in prompt and "Problems: 33" in prompt

    # --- propose: K replies from the current model
    s.replies = [T.reply(EDIT.format(layer=2, kind="o_proj", scale=0.5)), T.reply(EDIT.format(layer=0, kind="q_proj", scale=0.2)),
                 "I have no idea.", T.reply(T.USELESS_PROGRAM)]
    out = step(env, capsys, "propose", served=True)
    assert out == {"gen": 0, "model": BASE_NAME, "prompt_chars": len(prompt) - 1, "programs": 3, "no_program": ["g000c2"]}
    assert [r[1] for r in s.requests[-4:]] == ["selfwrite-t1-g0"] * 4 and len({r[2] for r in s.requests[-4:]}) == 4
    step(env, capsys, "propose", served=True)
    assert len(s.requests) == n_requests + 4  # asked once
    with pytest.raises(Exception, match="needs every candidate of this generation to be built"):
        env.mod.main(["grade", *env.common, "--urls", URLS])

    # --- build (training container, sandbox)
    out = step(env, capsys, "build")
    assert out["status"] == {"g000c0": "built", "g000c1": "built", "g000c2": "no_program", "g000c3": "no_op"}
    rec = json.loads((env.run_dir / "gen_000" / "record.json").read_text())
    a0, a1 = (rec["candidates"][i]["build"]["adapter"] for i in (0, 1))
    assert a0["peft_dir"] == str(env.ckpt / "gen_000" / "c0" / "peft") and rt.is_servable(a0["peft_dir"])
    assert pathlib.Path(a0["vllm_dir"], "adapter_model.safetensors").is_file()
    assert "review: " in rec["candidates"][0]["build"]["run"]["stdout_tail"] and rec["code_version"] == "test-version"
    n0, n1 = grading.adapter_name(a0["sha256"]), grading.adapter_name(a1["sha256"])

    # --- grade: a server failure records nothing; afterwards each candidate is graded once
    s.quality.update({n0: 0.8, n1: 0.3})
    s.fail = {n0}
    with pytest.raises(SystemExit, match="requests failed for g000c0; no grade was recorded"):
        env.mod.main(["grade", *env.common, "--urls", URLS])
    assert json.loads((env.run_dir / "gen_000" / "record.json").read_text())["candidates"][0]["status"] == "built"
    assert all(n0 not in m for m in s.loaded.values())  # unloaded again after the failure
    s.fail = set()
    before = len(s.requests)
    out = step(env, capsys, "grade", served=True)
    assert out["grades"]["g000c0"] > 0.15 and out["grades"]["g000c1"] < -0.05
    assert out["grades"]["g000c2"] is None and out["grades"]["g000c3"] is None
    assert len(s.requests) - before == 2 * 66 * 2  # two candidates x 66 hidden items x 2 seeds; the parent was cached
    assert s.generated[-1][0] == "dev" and s.generated[-1][2] == 2
    grade_tasks = {r[1] for r in s.requests[before:]}
    assert all(t.startswith("dev-") for t in grade_tasks) and not grade_tasks & {it.task_id for it in review}
    paths = {p[2]: p[3] for p in s.posts if p[1] == "load"}
    assert paths == {n0: "/ckpt/selfwrite/t1/gen_000/c0/vllm", n1: "/ckpt/selfwrite/t1/gen_000/c1/vllm"}
    assert all(m == [BASE_NAME] for m in s.loaded.values())  # candidates do not stay loaded
    rec = json.loads((env.run_dir / "gen_000" / "record.json").read_text())
    g0 = rec["candidates"][0]["grade"]
    assert g0["n_items"] == 66 and g0["n_seeds"] == 2 and g0["detail"]["split"] == "dev" and g0["detail"]["served_as"] == n0
    assert g0["acc_parent"] == pytest.approx(0.5, abs=0.15) and g0["acc_candidate"] == pytest.approx(0.8, abs=0.15)
    assert len(grading.load_results(env.run_dir / "gen_000" / "parent_results.jsonl")) == 132
    step(env, capsys, "grade", served=True)
    assert len(s.requests) - before == 2 * 66 * 2  # graded once

    # --- decide
    out = step(env, capsys, "decide")
    assert out["accepted"] == "g000c0" and out["next_gen"] == 1 and out["parent"] == a0["sha256"] and not out["stopped"]


def run_generation_zero(env, capsys):
    s = env.server
    step(env, capsys, "init", *INIT)
    step(env, capsys, "review", served=True)
    step(env, capsys, "extract")
    s.replies = [T.reply(EDIT.format(layer=2, kind="o_proj", scale=0.5)), "no", "no", "no"]
    step(env, capsys, "propose", served=True)
    step(env, capsys, "build")
    rec = json.loads((env.run_dir / "gen_000" / "record.json").read_text())
    a0 = rec["candidates"][0]["build"]["adapter"]
    s.quality[grading.adapter_name(a0["sha256"])] = 0.9
    step(env, capsys, "grade", served=True)
    assert step(env, capsys, "decide")["accepted"] == "g000c0"
    return a0


def test_the_next_generation_runs_on_the_accepted_adapter_and_the_loop_stops(env, capsys):
    s = env.server
    a0 = run_generation_zero(env, capsys)
    parent_name = grading.adapter_name(a0["sha256"])

    with pytest.raises(Exception, match="generation 1 has not started"):
        env.mod.main(["decide", *env.common])  # generation 1 has nothing to decide yet
    assert not (env.run_dir / "gen_001").exists()
    out = step(env, capsys, "review", served=True)
    assert out == {"gen": 1, "model": parent_name, "n": 33, "n_correct": out["n_correct"], "n_incorrect": 33 - out["n_correct"]}
    assert out["n_correct"] > 22  # the accepted model answers at its own quality (0.9)
    assert ("r0", "load", parent_name, "/ckpt/selfwrite/t1/gen_000/c0/vllm") in s.posts
    g0_review = {it.task_id for it in grading.load_review(env.run_dir / "gen_000" / "review.jsonl")}
    g1_review = {it.task_id for it in grading.load_review(env.run_dir / "gen_001" / "review.jsonl")}
    assert len(g0_review & g1_review) < 5  # a fresh review set every generation (tiny templates may repeat)

    out = step(env, capsys, "extract")
    from rsi.edit import api
    man = api.load_manifest(env.run_dir / "gen_001" / "inputs")
    assert man.source["parent_adapter_sha256"] == a0["sha256"] and man.source["gen"] == 1

    s.replies = [T.reply(EDIT.format(layer=1, kind="q_proj", scale=0.3)), "no", "no", T.reply(T.USELESS_PROGRAM)]
    out = step(env, capsys, "propose", served=True)
    assert out["model"] == parent_name and out["programs"] == 2
    prompt = (env.run_dir / "gen_001" / "prompt.txt").read_text()
    assert "Generation 0, candidate 0: ACCEPTED and merged, delta +" in prompt and "scale=0.5" in prompt

    step(env, capsys, "build")
    rec = json.loads((env.run_dir / "gen_001" / "record.json").read_text())
    a1 = rec["candidates"][0]["build"]["adapter"]
    comp = rec["candidates"][0]["build"]["composition"]["modules"]
    assert comp == {"layers.1.self_attn.q_proj.linear": {"rank_parent": 0, "rank_edit": 1, "recompressed": False,
                                                        "discarded_rel": 0.0, "rank": 1}}
    from rsi.edit.compose import read_adapter
    f1, _ = read_adapter(a1["peft_dir"])
    f0, _ = read_adapter(a0["peft_dir"])
    assert torch.equal(f1[T.last_o_proj()][0], f0[T.last_o_proj()][0])  # the parent's edit is carried over
    assert f1["layers.1.self_attn.q_proj.linear"][0].shape[1] == 1 and a1["rank"] == 1
    assert rec["parent"]["sha256"] == a0["sha256"]
    s.quality[grading.adapter_name(a1["sha256"])] = 0.9  # exactly as good as its parent: a tie
    out = step(env, capsys, "grade", served=True)
    assert out["grades"]["g001c0"] == 0.0
    out = step(env, capsys, "decide")
    assert out["accepted"] is None and out["stopped"] and out["barren_after"] == 1 and out["parent"] == a0["sha256"]

    status = step(env, capsys, "status")
    assert status["state"]["stopped"] and status["state"]["parent"]["sha256"] == a0["sha256"]
    assert [g["decision"]["accepted"] for g in status["generations"]] == ["g000c0", None]
    assert status["generations"][1]["status"]["g001c3"] == "no_op"
    for cmd in (["review", "--urls", URLS], ["extract"]):
        with pytest.raises(SystemExit, match="the loop has stopped"):
            env.mod.main([cmd[0], *env.common, *cmd[1:]])
    assert parent_name in s.loaded["http://r0/v1"] and len(s.loaded["http://r0/v1"]) == 2  # only the parent stays


def test_init_from_a_trained_adapter(env, capsys, tmp_path):
    from rsi.edit.compose import write_adapter

    model = T.with_adapter(env.tiny)
    layout = [X.module_shape(mid, mod) for mid, mod in X.find_adapter_modules(model).items()]
    trained = write_adapter(tmp_path / "trained", {T.last_o_proj(): (torch.ones(16, 1) * 0.01, torch.ones(1, 16))}, layout)
    out = step(env, capsys, "init", *INIT, "--parent-adapter", trained["adapter_dir"])
    assert out["parent"] == trained["sha256"]
    name = grading.adapter_name(trained["sha256"])
    env.server.quality[name] = 0.6
    out = step(env, capsys, "review", served=True)
    assert out["model"] == name
    assert ("r1", "load", name, "/ckpt/selfwrite/t1/parent0/vllm") in env.server.posts
    step(env, capsys, "extract")
    from rsi.edit import api
    assert api.load_manifest(env.run_dir / "gen_000" / "inputs").source["parent_adapter_sha256"] == trained["sha256"]


def test_bad_run_names_and_settings(env):
    for bad in ("../x", ".hidden", "a b", ""):
        with pytest.raises(SystemExit):
            env.mod.main(["status", "--run", bad, "--data-root", str(env.root)])
    with pytest.raises(SystemExit, match="run `init` first"):
        env.mod.main(["status", *env.common])
    with pytest.raises(SystemExit, match="cannot exceed"):
        env.mod.main(["init", *env.common, "--max-rank", "128"])
    with pytest.raises(SystemExit):
        env.mod.main(["init", *env.common, "--grade-split", "sealed"])  # not offered
    with pytest.raises(SystemExit):
        env.mod.main(["init", *env.common, "--review-split", "gate"])   # the review set is never an evaluation split
