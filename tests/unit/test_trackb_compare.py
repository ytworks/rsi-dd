"""The common evaluation of E5 (rsi.eval.trackb_compare): every arm's 1-pass student on one set, then each
teacher condition at its own pass count on the same items and seeds - each step only on replicas verified
to serve its count (fake runs, fake replicas, no server)."""
import json
from pathlib import Path

import pytest

from rsi.eval import compare as cmp
from rsi.eval import trackb_compare as tbc
from rsi.pipeline import trackb
from rsi.serve import passcheck
from rsi.serve.testing import FakeServers
from rsi.store.schemas import Attempt, Role

MODEL = "thinkingmachines/TML-d24-varloop-research"
S = ("http://127.0.0.1:8010/v1", "http://127.0.0.1:8011/v1")
T = ("http://127.0.0.1:8012/v1", "http://127.0.0.1:8013/v1")
ARMS = {"teacher3": 3, "teacher5": 5, "teacher3-rounds10": 3, "teacher3-rebuilt": 3}


class World:
    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path / "data"
        self.calls: list[dict] = []
        self.answers: dict[str, object] = {}
        self.wrong: set[tuple[str, int]] = set()  # (model, passes) that answer everything wrong
        self.servers = FakeServers({**{u: 1 for u in S}, **{u: 3 for u in T}}, MODEL)
        self.dir = tmp_path / "trackb"
        self.servers.attest({1: S, 3: T}, self.dir)
        monkeypatch.setenv(passcheck.SERVING_DIR_ENV, str(self.dir))
        monkeypatch.setattr(passcheck, "http_probe", self.servers.probe)
        monkeypatch.delenv("RSI_REPLICA_URLS", raising=False)
        monkeypatch.delenv("RSI_TRACKB_TEACHER_URLS", raising=False)
        self.runs = [cmp.ArmRun(arm=arm, train_seed=0, run=f"E5-{arm}-s0", gen=0, status="candidate", ckpt=f"ck-{arm}",
                                adapter_hash=f"{i:064x}", served_hash=f"served-{i}", base_model=MODEL)
                     for i, arm in enumerate(ARMS, 1)]
        monkeypatch.setattr(cmp, "experiment_plan", lambda spec, root, seeds=None, arms=(): (list(self.runs), set()))
        monkeypatch.setattr(cmp, "experiment_models", lambda runs, base, root, serve_root=None: [
            cmp.Model(cmp.BASE_LABEL, MODEL, cmp.BASE_LABEL, None, {"status": "base"}),
            *[cmp.Model(r.run, f"rsi-{r.arm}", r.ckpt, f"/ckpt/{r.run}",
                        {"arm": r.arm, "train_seed": r.train_seed, "run": r.run, "status": "candidate"}) for r in runs]])
        monkeypatch.setattr(tbc, "_run_trackb", lambda root, run: trackb.TrackBConfig(
            teacher_passes=ARMS[run[3:-3]],
            replica_groups=[{"passes": 1, "urls": S}, {"passes": ARMS[run[3:-3]], "urls": T}]))
        monkeypatch.setattr(cmp.Serving, "ensure", lambda self, models: None)
        real_items = cmp.build_items

        def items(seed, sizes, exclude=frozenset(), **kw):
            out, info = real_items(seed, sizes, exclude, **kw)
            self.answers.update({t.task_id: t.verifier_spec["answer"] for ts in out.values() for t in ts})
            return out, info

        monkeypatch.setattr(cmp, "build_items", items)
        monkeypatch.setattr(cmp, "_client_factory", lambda urls, concurrency: (lambda model: Client(self, urls, model)))

    def main(self, *args):
        return cmp.main(["experiment", "E5", "--data-root", str(self.root), "--items-per-domain", "2",
                         "--inference-seeds", "1", "--n-boot", "200", *args])


class Client:
    def __init__(self, world, urls, model):
        self.world, self.urls, self.model = world, tuple(urls), model

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", messages=None,
                       tools=None):
        w = self.world
        w.calls.append({"model": self.model, "urls": self.urls, "task_id": task_id, "seed": seed,
                        "passes": config.loop_num_passes})
        wrong = (self.model, config.loop_num_passes) in w.wrong
        text = f"so the result is\n{'nope' if wrong else w.answers[task_id]}"
        return Attempt(attempt_id=f"{self.model}:{task_id}:{seed}", task_id=task_id, ckpt=ckpt, role=role,
                       config=config, level=level, text=text, n_api_calls=1, out_tokens=10, wall_s=0.5, gpu_s=0.5,
                       seed=seed)

    async def aclose(self):
        pass


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def test_students_then_each_teacher_condition_on_the_same_items(world, capsys):
    top = world.root / "experiments" / "E5" / "common_eval"
    # step 1: every arm's 1-pass student and the base model, on the student-pass replicas
    assert world.main() == 0
    out = Path(json.loads((top / "latest.json").read_text())["dir"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert (manifest["passes"], manifest["step"], manifest["track"]) == (1, "student", "B")
    assert {c["urls"] for c in world.calls} == {S} and {c["passes"] for c in world.calls} == {None}
    report = json.loads((out / "report.json").read_text())
    comps = report["suites"]["standard"]["comparisons"]
    assert {"teacher5 vs teacher3", "teacher3-rebuilt vs teacher3", "teacher3 vs base"} <= set(comps)  # H2, H3, H1
    assert report["serving"][-1]["1"]["verified_passes"] == 1 and "non_inferiority" not in report
    cells = {(c["task_id"], c["seed"]) for c in world.calls}
    # step 2 at 3 passes: the three 3-pass arms and the base model, on the teacher-pass replicas, same cells
    world.calls.clear()
    world.wrong.add(("rsi-teacher3-rebuilt", 3))
    assert world.main("--teacher-passes", "3") == 0
    three = json.loads((out / "passes3" / "report.json").read_text())
    assert {c["urls"] for c in world.calls} == {T} and {c["passes"] for c in world.calls} == {3}
    assert {c["model"] for c in world.calls} == {MODEL, "rsi-teacher3", "rsi-teacher3-rounds10", "rsi-teacher3-rebuilt"}
    assert {(c["task_id"], c["seed"]) for c in world.calls} == cells
    ni = three["non_inferiority"]
    assert set(ni) == {"teacher3", "teacher3-rounds10", "teacher3-rebuilt"}
    assert ni["teacher3"]["passed"] and ni["teacher3"]["passes"] == 3 and ni["teacher3"]["threshold"] == -0.01
    assert not ni["teacher3-rebuilt"]["passed"]  # lost its accuracy at 3 passes
    assert three["serving"][-1]["3"]["verified_passes"] == 3
    assert json.loads((top / "latest-passes3.json").read_text())["passes"] == 3
    # step 2 at 5 passes while the teacher replicas still serve 3: refused before any request
    world.calls.clear()
    assert world.main("--teacher-passes", "5") == 1
    assert world.calls == [] and "do not verifiably serve 5 passes" in capsys.readouterr().err
    # after the switch (scripts/serve_trackb.sh ensure --teacher-passes 5)
    world.servers.started.update({u: 5 for u in T})
    world.servers.attest({1: S, 5: T}, world.dir)
    assert world.main("--teacher-passes", "5") == 0
    five = json.loads((out / "passes5" / "report.json").read_text())
    assert {c["model"] for c in world.calls} == {MODEL, "rsi-teacher5"} and {c["passes"] for c in world.calls} == {5}
    assert {(c["task_id"], c["seed"]) for c in world.calls if c["model"] == MODEL} == cells
    assert list(five["non_inferiority"]) == ["teacher5"] and five["non_inferiority"]["teacher5"]["passed"]
    # no arm with a 4-pass teacher
    assert world.main("--teacher-passes", "4") == 1
