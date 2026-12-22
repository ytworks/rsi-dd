"""Cross the actual worker/host boundary offline with synthetic MedChem draws."""

import json
from contextlib import closing
from dataclasses import asdict, replace
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from test_online import system  # noqa: F401
from test_online_teacher import CASES

from rsi.continuous import trial_archive
from rsi.continuous.experiments import spec
from rsi.continuous.ledger import Ledger
from rsi.medchem import (
    development_split,
    live,
    native_io,
    shadow,
    stream,
    teacher,
    trial_resume,
)
from rsi.medchem.common import SKILLS, config, digest, dumps, write
from rsi.medchem.tasks import feature_counts
from scripts import continuous_host as host


@pytest.mark.parametrize("horizon", [32, 64, 128])
def test_trial_completion_preserves_private_draws_after_cleanup(
    tmp_path, monkeypatch, horizon
):
    host.setup(tmp_path)
    opts = dict(live.settings()["meta"], steps=horizon)
    cfg = config()
    job = {
        "key": "M0",
        "generation": 1,
        "steps": horizon,
        "trial_id": "a" * 32 if horizon == 32 else "c" * 32,
        "strategy_id": "a" * 32,
        "slice_id": "b" * 32,
        "code": live.version(),
        "history": [],
    }
    journal = trial_resume.Journal(tmp_path / "trials", job, opts)
    task = shadow.task_set(CASES[:1], "meta_dev", 197)[0]
    key = digest("candidate")
    raw = {
        "reasoning": "  原文 Δ \n",
        "ids": [123, 12, 5],
        "answer": " " + dumps(task.verifier_spec["expected"]) + "\n",
        "calls": 1,
        "seconds": 0.1,
        "tokens": 3,
        "gpu_seconds": 0.1,
        "truncated": False,
        "finish_reason": "stop",
    }
    draws = []

    def ask(checkpoint, queries, check, *, fresh, on_reply):
        assert checkpoint == key and fresh
        for i, query in enumerate(queries):
            q, seed, extra = query
            assert q == task and not extra
            draws.append(seed)
            original = native_io.question(q, native_io.policy_hash(cfg, q.kind))
            on_reply(i, query, {**raw, **native_io.bind(original, key, seed, raw)})

    fleet = trial_resume.ReplayFleet(SimpleNamespace(ask=ask, cfg=cfg), journal)
    args = (fleet, key, [task], opts, SimpleNamespace(check=lambda: None))
    scores = shadow.score(*args)
    assert shadow.score(*args) == scores and len(draws) == 2
    directory = tmp_path / "meta"
    active = {"start": host.time.time(), "prior": 0}
    decision = {
        **job,
        "parent": "M0",
        "role": "strategy",
        "gpu_seconds": 0.1,
        "status": "shortlisted" if horizon < 128 else "adopted",
    }
    write(directory / "request.json", job)
    write(directory / "slice-result.json", decision)
    write(directory / "active.json", active)
    with monkeypatch.context() as patch:

        def fail(*args):
            raise OSError("archive full")

        patch.setattr(host, "archive_trial", fail)
        with pytest.raises(OSError, match="archive full"):
            host.finish_trial(directory, active)
        assert journal.folder.exists() and (directory / "active.json").exists()
    host.finish_trial(directory, active)
    assert not journal.folder.exists()
    assert all(
        "原文" not in f.read_text() and "reasoning" not in f.read_text()
        for f in directory.glob("*.json")
    )
    path = trial_archive.location(tmp_path, job["trial_id"])
    assert path.stat().st_mode & 0o777 == 0o600
    for score in scores:
        record, verified = trial_resume.archived_score(
            tmp_path, job["trial_id"], cfg, key, task, score["seed"]
        )
        assert verified == score
        for field, value in raw.items():
            assert record["reply"][field] == value
    with ZipFile(path) as z:
        files = {k: z.read(k) for k in z.namelist()}
    cell = trial_resume.cell_id(key, task, scores[0]["seed"])
    files[f"journal/replies/{cell}.json"] = b"{}"
    with ZipFile(path, "w") as z:
        for k, data in files.items():
            z.writestr(k, data)
    with pytest.raises(ValueError, match="changed"):
        trial_resume.archived_score(
            tmp_path, job["trial_id"], cfg, key, task, scores[0]["seed"]
        )


def _adoption(**change):
    old = live.Recipe().v4_policy()
    winner = replace(old, **change)
    shared = {
        "generation": 1,
        "parent": "M0",
        "strategy_id": "d" * 32,
        "train_seeds": [417, 733],
        "eval_seeds": [53, 97],
        "arms": {"incumbent": asdict(old), "proposed": asdict(winner)},
    }
    feedback = {"gain": {"estimation": 0.3}, "effects": {digest(7): 0.4}}
    screened = dict(
        shared,
        status="shortlisted",
        steps=64,
        evaluation_split="meta_dev",
        evaluation_sources=64,
        shortlist=asdict(winner),
        screening_effects=feedback,
    )
    adopted = dict(
        shared,
        status="adopted",
        steps=128,
        evaluation_split=development_split.CONFIRMATION,
        evaluation_sources=256,
        intervention=next(iter(change)),
        winner=asdict(winner),
        parent_recipe=digest(asdict(old)),
        comparison={
            "joint_objectives": {
                "pareto_gain": True,
                "replicated": True,
                "paired": {"lower": 0.1},
            }
        },
        trial_id="a" * 32,
        prior_decision=digest(screened),
    )
    return old, winner, screened, adopted


def test_confirmed_policy_only_inherits_authenticated_screening_feedback(
    tmp_path, monkeypatch
):
    old, winner, screened, adopted = _adoption(effective_lr="one")
    feedback = screened["screening_effects"]
    monkeypatch.setattr(live, "META", tmp_path / "meta")
    monkeypatch.setattr(live, "latest_weak", dict)
    monkeypatch.setattr(live, "QUEUE", tmp_path / "incoming")
    seen = []

    class Stop(Exception):
        pass

    class Stream:
        def reserve_batch(self, gen, within, cursor, ready, recipe, **kw):
            assert recipe == winner
            seen.append(cursor["native_exposure"])
            raise Stop

    store = Ledger(tmp_path / "ledger.db", "asset", asdict(old))
    provider = live.MedChemProvider(store, None, Stream(), "build", enhanced=True)
    for i, topic in enumerate(("estimation", "transcription", "classification")):
        write(
            live.META / "decision.json",
            dict(
                adopted,
                learning_effects={"gain": {topic: 0.8}},
                screening_effects={"gain": {topic: 0.7}},
            ),
        )
        write(
            live.META / "trial-strategy-64-000000001.json",
            screened if i < 2 else dict(screened, strategy_id="other"),
        )
        with pytest.raises(Stop):
            provider.reserve(
                {
                    "step": 8,
                    "completed": 1,
                    "within": 0,
                    "last_trial": 0,
                    "cursor": {
                        "native_exposure": {
                            "gain": {"old": 0.2},
                            "effects": {"old": 0.5},
                            "trained": {"subset": 4},
                        }
                    },
                    "recipe": asdict(old),
                    "history": [],
                    "latest": "b" * 64,
                    "adaptive_strategy": True,
                    "experiment": spec("adaptive", 0, "M0", 128, 417)["experiment"],
                },
                set(),
            )
    store.db.close()
    assert (
        seen[0]
        == seen[1]
        == dict(feedback, effect_split="meta_dev", trained={"subset": 4})
    )
    assert seen[2] == {"trained": {"subset": 4}}


def test_beginner_short_subset_uses_visible_structure_in_real_assignment(system):  # noqa: F811
    strategy = live.Recipe(short_series=True).v4_policy()
    jobs = (
        job
        for block in range(160)
        for job in teacher.assignments(
            system.records,
            system.cfg,
            {"completed": 0, "history": []},
            strategy,
            dict.fromkeys(SKILLS, 0.0),
            block,
        )
    )
    job = next(
        j
        for j in jobs
        if j["slot"]["topic"] == "subset" and j["short_series"] and j["level"] == 0
    )
    case = next(c for c in system.records if c["group"] == job["source"])
    case = dict(case, compounds=[dict(c, value=1) for c in case["compounds"]])
    task = teacher.build(job, case, "M0")
    rubric = task.verifier_spec
    assert (
        len(task.image_refs) == 3
        and len({feature_counts(s)["heavy_atoms"] for s in rubric["draw"]}) == 3
    )
    assert "non-hydrogen atoms" in task.prompt
    assert len(rubric["expected"]["selected"]) == 1
    assert "withheld" not in task.prompt


@pytest.mark.parametrize("updates", [128, 256])
@pytest.mark.parametrize(
    "change", [{"exploration": 3}, {"effective_lr": "one"}, {"trace_mass": 0.6}]
)
def test_confirmation_scores_cannot_change_training_or_next_strategy(
    tmp_path, monkeypatch, updates, change
):
    old, winner, screened, adopted = _adoption(**change)
    cfg = config()
    weak = dict.fromkeys(SKILLS, 0.5)
    monkeypatch.setattr(live, "META", tmp_path / "meta")
    monkeypatch.setattr(live, "latest_weak", lambda: weak)
    monkeypatch.setattr(live, "QUEUE", tmp_path / "incoming")
    write(live.META / "trial-strategy-64-000000001.json", screened)
    state = {
        "step": 8,
        "completed": 1,
        "within": 0,
        "last_trial": 0,
        "cursor": {},
        "recipe": asdict(old),
        "identity": "asset",
        "history": [],
        "latest": digest("parent"),
        "adaptive_strategy": True,
        "experiment": spec("adaptive", 0, "M0", updates, 417)["experiment"],
    }
    snapshots = []
    ledger = Ledger(tmp_path / "ledger.db", "asset", asdict(old))
    with closing(ledger.db):
        # No optimizer or model server is needed to exercise reservation, issue
        # and the next real proposal request.
        for gain in (0.1, 0.5, -0.1):
            decision = dict(
                adopted,
                experiment_index=4,
                comparison={
                    "joint_objectives": {
                        "pareto_gain": True,
                        "replicated": True,
                        "paired": {"lower": gain},
                    }
                },
                joint_gain={"proposed": gain},
                trials=[{"stage": "B", "score": gain, "arm": "proposed"}],
            )
            write(live.META / "decision.json", decision)
            provider = live.MedChemProvider(
                ledger,
                SimpleNamespace(proc=None),
                stream.TrainStream(cfg, CASES),
                "build",
                enhanced=True,
            )
            batch = provider.reserve(state, set())
            provider._validate_batch(batch)
            if gain < 0:
                assert (
                    "strategy_configured" not in batch
                    and batch["recipe"] == state["recipe"]
                )
                continue
            assert batch["recipe"] == asdict(winner)
            issued = dict(state, strategy_configured=batch["strategy_configured"])
            jobs = list(teacher.assignments(CASES, cfg, issued, winner, weak, 0))
            if "exploration" in change:
                assert jobs[0]["exploration_policy"] == digest(
                    batch["strategy_configured"]
                )
            calls = []

            def ask(key, queries, check, *, fresh, calls=calls):
                [(task, seed, extra)] = queries
                assert fresh and extra == ""
                calls.append((key, task, seed))
                choices = json.loads(task.prompt.split(". Alternatives: ")[-1])
                field = min(choices)
                return [
                    {
                        "answer": dumps(
                            {field: choices[field][seed % len(choices[field])]}
                        )
                    }
                ]

            result = shadow.propose(
                SimpleNamespace(ask=ask),
                {"generation": 2, "key": batch["key"], "recipe": asdict(winner)},
                winner,
                CASES,
                [],
                weak,
                SimpleNamespace(check=lambda: None, freeze=lambda _, build: build()),
                {},
            )
            assert calls
            snapshots.append((batch, jobs, calls, result))
    assert snapshots[0] == snapshots[1]
