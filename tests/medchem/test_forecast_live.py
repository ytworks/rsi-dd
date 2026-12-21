"""Offline end-to-end tests for the supplemental cohort and evaluator."""

import sqlite3
from contextlib import closing

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import forecast
from rsi.medchem.common import VERSION, config, digest, dumps, read, sha, write
from rsi.medchem.data import PUBLIC, cases
from scripts.continuous_progress import render, snapshot
from scripts.medchem_forecast_prepare import prepare


def example(n, count):
    ring = "C1" + "C" * (n - 1) + "1"
    return [(str(n), n, "LogD", "log10", "C" * i + ring, i) for i in range(count)]


@pytest.fixture
def assets(tmp_path):
    db = tmp_path / "chembl_37.db"
    with closing(sqlite3.connect(db)) as con:
        con.executescript("""
            CREATE TABLE activities(assay_id, standard_type, standard_units, standard_value,
                standard_relation, data_validity_comment, potential_duplicate, molregno);
            CREATE TABLE assays(assay_id, doc_id, assay_type);
            CREATE TABLE docs(doc_id, doi, journal);
            CREATE TABLE compound_structures(molregno, canonical_smiles);
        """)
        for n in range(6, 17):
            con.execute("INSERT INTO docs VALUES (?, ?, 'journal')", (n, str(n)))
            con.execute("INSERT INTO assays VALUES (?, ?, 'P')", (n, n))
            for _, _, _, _, smiles, value in example(n, 3):
                index = 10 * n + value
                con.execute(
                    "INSERT INTO compound_structures VALUES(?, ?)", (index, smiles)
                )
                con.execute(
                    "INSERT INTO activities VALUES(?, 'LogD', 'log10', ?, '=', NULL, 0, ?)",
                    (n, value, index),
                )
        con.commit()
    cfg = config()
    manifest = {
        "source": sha(db),
        "files": {},
        "benchmark": VERSION,
        "config": digest(cfg),
    }
    for n, role in enumerate(("train", *cfg["sizes"]), 6):
        path = (
            tmp_path / ("public" if role in PUBLIC else "private") / (role + ".jsonl")
        )
        path.parent.mkdir(exist_ok=True)
        case = next(cases(example(n, 4)))
        path.write_text(dumps(case) + "\n")
        manifest["files"][role] = sha(path)
    for name in ("public", "private"):
        write(tmp_path / name / "manifest.json", manifest)
    return tmp_path


def test_verified_three_row_panels_never_change_any_original_split(assets):
    assert not list(cases(example(14, 3)))
    before = {path: sha(path) for path in assets.glob("*/*")}
    report = prepare(assets, per_topic=1)
    assert report["complete"] and report["counts"] == dict.fromkeys(forecast.TOPICS, 1)
    assert all(sha(path) == old for path, old in before.items())
    manifest, tasks = forecast.frozen_tasks(assets / "private")
    assert manifest["minimum_panel"] == 3
    assert {t.group_id for t in tasks} == {digest(str(n)) for n in range(13, 17)}
    assert all(len(t.verifier_spec["draw"]) == 3 for t in tasks)
    assert prepare(assets)["counts"] == report["counts"]
    cases_file = assets / "private" / forecast.SUITE / "cases.jsonl"
    cases_file.write_text(cases_file.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest"):
        forecast.frozen_tasks(assets / "private")


def test_source_verification_fails_before_freeze(assets):
    (assets / "chembl_37.db").write_bytes(b"wrong database")
    with pytest.raises(ValueError, match="source"):
        prepare(assets)
    assert not (assets / "private" / forecast.SUITE).exists()


class Fleet:
    def __init__(self, root):
        self.root = root
        self.calls = []
        self.fail = True

    def ask(self, key, queries, check, *, fresh, on_reply):
        assert fresh and check() is None
        for i, query in enumerate(queries):
            task, seed, extra = query
            assert extra == ""
            if self.fail and len(self.calls) == 1:
                raise ConnectionError("private failure")
            self.calls.append((key, task.task_id, seed))
            reply = {
                "answer": dumps(task.verifier_spec["expected"])
                if key != "M0"
                else "{}",
                "reasoning": "private forecast trace\n",
                "ids": [10, 11, 12],
                "finish_reason": "stop",
                "calls": 1,
                "tokens": 700,
                "seconds": 2,
                "gpu_seconds": 1,
                "truncated": False,
            }
            on_reply(i, query, reply)


def expose(folder, gen):
    write(folder / "vllm/adapter_config.json", {})
    write(folder / "vllm/adapter_model.safetensors", {"test": gen})
    write(
        folder / "binding.json",
        {
            "key": folder.name,
            "served": sha(folder / "vllm/adapter_model.safetensors"),
            "served_config": sha(folder / "vllm/adapter_config.json"),
        },
    )
    (folder / ".export.lock").touch()


def test_preserves_gate_resumes_private_cells_and_reports_separately(
    assets, monkeypatch
):
    prepare(assets, per_topic=1)
    monkeypatch.setattr(forecast, "BATCH", 2)
    fleet = Fleet(assets / "ckpt")
    paths = {k: assets / k for k in ("private", "state", "reports", "requests")}
    key = "a" * 64
    expose(fleet.root / key, 1)
    write(paths["state"] / "current.json", {"completed": 1, "latest": key})
    write(paths["state"] / "generations/000000001.json", {"key": key, "step": 8})
    directory = paths["reports"] / forecast.SUITE
    with closing(forecast.ForecastAssessment(fleet, config(), **paths)) as service:
        for g, model in enumerate(("M0", key)):
            job = {"generation": g, "key": model, "role": "gate"}
            name = f"continuous/gate-{g:09d}.json"
            write(paths["requests"] / name, job)
            write(
                paths["reports"] / name,
                {
                    **job,
                    "suite_id": "gate",
                    "model_id": service._identity(model, "gate"),
                    "stats": {"credit": 0.5, "exact": 0.5, "responses": 576},
                },
            )
        before = {p: sha(p) for p in (paths["reports"] / "continuous").iterdir()}
        assert service.poll()
        assert read(directory / "status.json")["status"] == "retry"
        assert (
            "private failure"
            in read(service.work / "errors/forecast-v1.json")["traceback"]
        )
    fleet.fail = False
    with closing(forecast.ForecastAssessment(fleet, config(), **paths)) as service:
        assert service.poll()
        assert read(directory / "status.json")["completed"] == 2
        # A normal assessment job arriving between chunks takes priority.
        path = paths["requests"] / "continuous/steer-000000001.json"
        write(path, {"role": "steer", "key": key, "generation": 1})
        calls = []
        monkeypatch.setattr(service, "_run", lambda path, progress: calls.append(path))
        assert service.poll() and calls == [path]
        path.unlink()
        for _ in range(3):
            assert service.poll()
        assert not service.poll()
        assert len(fleet.calls) == len(set(fleet.calls)) == 8
        assert [t[1:] for t in fleet.calls[:4]] == [t[1:] for t in fleet.calls[4:]]
        assert all(sha(p) == old for p, old in before.items())
        assert not service.steer.exists()
        state = snapshot(assets)
        assert state["eval_lag"] == 0 and state["best"]["credit"] == 0.5
        results = state["forecast"]["reports"]
        assert [r["stats"]["credit"] for r in results] == [0, 1]
        assert results[1]["vs_m0"]["delta"] == 1
        output = render(state)
        assert "4 出典  予測点 100.00" in output and "数値推定 100.00" in output
        assert "private failure" not in dumps(state) and "smiles" not in dumps(state)
        assert all(t[1] not in dumps(state) for t in fleet.calls)
        assert "private forecast trace" not in dumps(state)
        assert service.db.execute("SELECT COUNT(*) FROM completion").fetchone() == (8,)
        with service.db:
            service.db.execute("UPDATE completion SET payload = X'00'")
        with pytest.raises(ValueError, match="invalid evaluation completion"):
            service._sample(
                {"key": key, "generation": 1}, directory, directory / "unused"
            )


def test_cohort_backfill_uses_a_verified_replay_before_latest_and_restores_fleet(
    assets,
):
    prepare(assets, per_topic=1)
    fleet = Fleet(assets / "ckpt")
    fleet.fail = False
    paths = {k: assets / k for k in ("private", "state", "reports", "requests")}
    directory = paths["reports"] / forecast.SUITE
    main = fleet.root
    with closing(forecast.ForecastAssessment(fleet, config(), **paths)) as service:
        for g in (0, 1, 2, 3):
            key = digest(g) if g else "M0"
            root = main / ".forecast-cache" if g == 1 else main
            if g:
                expose(root / key, g)
            name = f"continuous/gate-{g:09d}.json"
            job = {"generation": g, "role": "gate", "key": key}
            write(paths["requests"] / name, job)
            fleet.root = root
            write(
                paths["reports"] / name,
                dict(job, suite_id="gate", model_id=service._identity(key, "gate")),
            )
            fleet.root = main
        assert service.poll() and service.poll()
        assert (directory / "000000001.json").exists()
        assert not (directory / "000000002.json").exists()
        assert not (directory / "000000003.json").exists()
        assert fleet.root == main
        assert service.poll() and service.poll() and not service.poll()
        assert [k for k, _, _ in fleet.calls] == ["M0"] * 4 + [
            digest(g) for g in (1, 2, 3) for _ in range(4)
        ]


def test_missing_request_yields_to_replay_even_when_trainer_path_still_exists(assets):
    prepare(assets, per_topic=1)
    fleet = Fleet(assets / "ckpt")
    fleet.fail = False
    paths = {k: assets / k for k in ("private", "state", "reports", "requests")}
    directory = paths["reports"] / forecast.SUITE
    root = fleet.root
    with closing(forecast.ForecastAssessment(fleet, config(), **paths)) as service:
        for gen in range(3):
            key = digest(gen) if gen else "M0"
            if gen:
                # Trainer directory and even a lock do not prove the vLLM
                # export was published. The restored copy has complete bytes.
                (root / key).mkdir(parents=True)
                (root / key / ".export.lock").touch()
                fleet.root = root / ".forecast-cache"
                expose(fleet.root / key, gen)
            job = {"generation": gen, "role": "gate", "key": key}
            name = f"continuous/gate-{gen:09d}.json"
            if gen != 1:
                write(paths["requests"] / name, job)
            write(
                paths["reports"] / name,
                dict(job, suite_id="gate", model_id=service._identity(key, "gate")),
            )
            fleet.root = root
        assert service.poll() and service.poll()
        failure = directory / "retries/gate-000000001.json"
        assert read(failure)["attempts"] == 1
        assert service.poll()
        assert not (directory / "000000001.json").exists()
        assert (directory / "000000002.json").is_file()
        assert fleet.root == root
        write(
            paths["requests"] / "continuous/gate-000000001.json",
            {"generation": 1, "role": "gate", "key": digest(1)},
        )
        service.retry.clear()
        assert service.poll() and not failure.exists()
        assert (directory / "000000001.json").is_file()


@pytest.mark.parametrize("damaged", ["live", "replay"])
def test_complete_but_corrupt_export_uses_the_other_verified_copy(assets, damaged):
    prepare(assets, per_topic=1)
    fleet = Fleet(assets / "ckpt")
    fleet.fail = False
    paths = {k: assets / k for k in ("private", "state", "reports", "requests")}
    directory = paths["reports"] / forecast.SUITE
    root = fleet.root
    replay = root / ".forecast-cache"
    key = digest(1)
    for base in (root, replay):
        expose(base / key, 1)
    with closing(forecast.ForecastAssessment(fleet, config(), **paths)) as service:
        for gen, model in enumerate(("M0", key)):
            job = {"generation": gen, "role": "gate", "key": model}
            name = f"continuous/gate-{gen:09d}.json"
            write(paths["requests"] / name, job)
            write(
                paths["reports"] / name,
                dict(job, suite_id="gate", model_id=service._identity(model, "gate")),
            )
        bad = root if damaged == "live" else replay
        (bad / key / "vllm/adapter_model.safetensors").write_bytes(b"bad")
        assert service.poll() and service.poll() and not service.poll()
        assert fleet.root == root
        assert read(directory / "000000001.json")["stats"]["responses"] == 4
        assert not (directory / "retries/gate-000000001.json").exists()
