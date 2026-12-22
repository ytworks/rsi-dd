"""Offline tests of the continuous evaluator's isolation and durable cell boundary."""

from contextlib import closing
from importlib import import_module
from types import SimpleNamespace

import pytest

from rsi.medchem.common import VERSION, config, digest, dumps, read, sha, write

pytest.importorskip("rdkit")
pytest.importorskip("PIL")
a = import_module("rsi.medchem.assessment")
ev = import_module("rsi.medchem.evaluation")
CANDIDATE, FIXED = "a" * 64, "b" * 64


class Fleet:
    def __init__(self, root):
        self.root = root
        self.calls = []
        self.fail_at = None
        self.truncate = False
        for key in (CANDIDATE, FIXED):
            write(root / key / "binding.json", {"served": digest(key)})

    def ask(self, key, queries, check, *, fresh, on_reply=None):
        assert fresh and check() is None
        results = [None] * len(queries)
        # The workers complete out of order, including across task boundaries.
        for index in reversed(range(len(queries))):
            if len(self.calls) == self.fail_at:
                raise ConnectionError("private trace must not cross the boundary")
            task, seed, extra = queries[index]
            assert extra == ""
            self.calls.append((key, task.task_id, seed))
            results[index] = {
                "answer": dumps(task.verifier_spec["expected"])
                if key == CANDIDATE
                else "invalid",
                "calls": 2,
                "seconds": 4,
                "gpu_seconds": 2,
                "tokens": 6000,
                "truncated": self.truncate,
            }
            if on_reply is not None:
                on_reply(index, queries[index], results[index])
        return results


@pytest.fixture
def env(tmp_path):
    folders = {k: tmp_path / k for k in ("requests", "reports", "private", "state")}
    for path in folders.values():
        path.mkdir()
    compounds = [{"smiles": "C" * i + "C1CCCCC1", "value": i} for i in range(4)]
    cfg = dict(
        config(),
        min_clusters=8,
        gate_seeds=2,
        final_seeds=3,
        generations=None,
        sizes={k: 8 for k in ("steer", "gate", "sealed", "l2_holdout")},
    )
    files = {}
    for role in cfg["sizes"]:
        records = [
            {
                "group": f"private-group-{role}-{i}",
                "compounds": compounds,
                "endpoint": "LogD",
                "unit": "log10",
            }
            for i in range(8)
        ]
        file = folders["private"] / (role + ".jsonl")
        file.write_text("".join(dumps(row) + "\n" for row in records))
        files[role] = sha(file)
    write(
        folders["private"] / "manifest.json",
        {"config": digest(cfg), "benchmark": VERSION, "files": files},
    )
    fleet = Fleet(tmp_path / "ckpt")

    def enqueue(g, key, role="gate", **kwargs):
        name = f"{role}-{g:09d}.json"
        write(
            folders["requests"] / "continuous" / name,
            dict(generation=g, key=key, role=role, **kwargs),
        )
        return folders["reports"] / "continuous" / name

    def open_service():
        return closing(a.Assessment(fleet, cfg, **folders))

    return SimpleNamespace(
        **folders, fleet=fleet, enqueue=enqueue, service=open_service, cfg=cfg
    )


def test_partial_database_restart_reuses_all_cells_without_releasing_private_data(env):
    base = env.enqueue(0, "M0")
    with env.service() as service:
        env.fleet.fail_at = 5
        assert service.poll()
        assert not base.exists()
        status = read(base.with_suffix(".progress"))
        assert status["completed"] == 5 and status["total"] == 16
        assert status["status"] == "retry" and "private" not in dumps(status)
        assert "private trace" in read(service.work / "errors" / base.name)["traceback"]
    env.fleet.fail_at = None
    with env.service() as service:
        assert service.poll() and not service.poll()
        assert not base.with_suffix(".progress").exists()
        assert len(env.fleet.calls) == len(set(env.fleet.calls)) == 16
        path = env.enqueue(1, CANDIDATE)
        assert service.poll() and not service.poll()
        result = read(path)
        assert len(env.fleet.calls) == len(set(env.fleet.calls)) == 32
        assert result["stats"]["exact"] == result["stats"]["credit"] == 1
        assert result["baseline"] == read(base)["stats"]
        assert result["delta"] == result["vs_previous"]
        assert result["delta"]["lower"] == result["delta"]["upper"] == 1
        assert result["stats"]["blind_credit"] == 1
        assert result["stats"]["estimation"]["mae_log10"] == 0
        assert result["stats"]["estimation"]["valid"] == 2
        assert result["stats"]["cost_per_solved"]["calls"] == 2
        assert result["blind_forecast"]["sources"] == 2
        assert "decision" not in result and "conclusion" not in result
        assert "private-group" not in dumps(result) and "smiles" not in dumps(result)
        assert not service.steer.exists()
        # Same key, any generation. Reuse the old matching private cells.
        g = env.enqueue(1000000017, CANDIDATE)
        assert service.poll()
        assert len(env.fleet.calls) == 32 and read(g)["vs_previous"] is None


def test_durable_scoring_matches_finite_protocol(env):
    with env.service() as service:
        path = env.enqueue(7, CANDIDATE)
        assert service.poll()
        result = read(path)
        tasks, seeds, _ = service._cohort("gate")
        expected = a.summary(
            ev.measure(env.fleet, CANDIDATE, tasks, seeds, lambda: None, fresh=True)
        )
        assert all(result["stats"][k] == v for k, v in expected.items())
        expected_queries = env.fleet.calls[:16]
        assert [x[1:] for x in expected_queries] == [
            x[1:] for x in env.fleet.calls[16:32]
        ]


@pytest.mark.parametrize("role", ["gate", "steer"])
def test_replay_resumes_partial_regular_cells_under_lease(env, monkeypatch, role):
    from test_forecast_live import expose

    from rsi.continuous.serving import replay_lease
    from rsi.medchem import forecast

    def service():
        return closing(
            forecast.ForecastAssessment(
                env.fleet,
                env.cfg,
                requests=env.requests,
                reports=env.reports,
                private=env.private,
                state=env.state,
            )
        )

    live = env.fleet.root
    replay = live / ".forecast-cache" / CANDIDATE
    expose(live / CANDIDATE, 1)
    target = env.enqueue(1, CANDIDATE, role)
    env.fleet.fail_at = (16 if role == "gate" else 0) + 3
    with service() as worker:
        assert worker.poll() and not target.exists()
    assert read(target.with_suffix(".progress"))["completed"] == 3
    env.fleet.fail_at = None
    expose(replay, 1)
    (live / CANDIDATE / "binding.json").write_bytes(b"damaged")
    (env.private / forecast.SUITE).mkdir()
    monkeypatch.setattr(forecast, "BATCH", 1)
    switches = []

    with service() as worker:

        def between():
            assert env.fleet.root == live
            with pytest.raises(BlockingIOError), replay_lease(replay, exclusive=True):
                pytest.fail("replay released before gate completion")
            switches.append(True)

        monkeypatch.setattr(worker, "_poll_forecast", between)
        assert worker.poll() and target.is_file()
        assert bool(switches) == (role == "gate")
        assert env.fleet.root == live
        n = 16 if role == "gate" else 8
        assert read(target)["stats"]["responses"] == n
        assert (
            len(set(env.fleet.calls))
            == len(env.fleet.calls)
            == (2 * n if role == "gate" else n)
        )


def test_failed_generation_yields_and_repairs_next_delta(env):
    with env.service() as service:
        seven = env.enqueue(7, CANDIDATE)
        binding = env.fleet.root / CANDIDATE / "binding.json"
        binding.unlink()
        assert service.poll() and not seven.exists()
        eight = env.enqueue(8, FIXED)
        assert service.poll()
        assert read(eight)["vs_previous"] is None
        write(binding, {"served": digest(CANDIDATE)})
        service.retry.clear()
        assert service.poll()
        assert read(eight)["vs_previous"]["delta"] == -1
        assert read(seven)["stats"]["exact"] == 1
        assert not service.poll()


def test_steering_is_separate_and_truncations_are_zero_not_dropped(env):
    with env.service() as service:
        path = env.enqueue(24, CANDIDATE, "steer")
        env.fleet.truncate = True
        assert service.poll()
        result = read(path)
        assert result == read(service.steer / path.name)
        assert result["stats"]["responses"] == 8
        assert result["stats"]["truncated"] == 1
        assert result["stats"]["credit"] == 0
        assert all(x == 0 for x in result["stats"]["components"].values())
        assert "baseline" not in result
        assert "private-group" not in dumps(result)


@pytest.mark.parametrize(
    "role,extra", [("sealed", {}), ("l2_holdout", {"fixed": FIXED})]
)
def test_final_claim_survives_interruption_and_rejects_different_arm(env, role, extra):
    with env.service() as service:
        path = env.enqueue(12, CANDIDATE, role, **extra)
        env.fleet.fail_at = 3
        assert service.poll()
        assert not path.exists()
        assert read(env.state / (role + ".json"))["key"] == CANDIDATE
    env.fleet.fail_at = None
    with env.service() as service:
        assert service.poll()
        result = read(path)
        assert result["conclusion"] == "improvement_confirmed"
        assert result["contrast"]["reference"] == ("fixed" if extra else "M0")
        assert result["stats"]["responses"] == 24
        ncalls = len(env.fleet.calls)
        assert ncalls == (72 if extra else 48)
        other = env.enqueue(13, CANDIDATE, role, **extra)
        assert service.poll() and not other.exists()
        assert len(env.fleet.calls) == ncalls


@pytest.mark.parametrize(
    "g,key,role,other",
    [
        (-1, CANDIDATE, "gate", {}),
        (0, CANDIDATE, "sealed", {}),
        (1, "../wrong", "gate", {}),
        (1, CANDIDATE, "gate", {"private": "other"}),
        (1, CANDIDATE, "l2_holdout", {"fixed": CANDIDATE}),
        (1, "M0", "gate", {}),
    ],
)
def test_malformed_requests_never_reach_fleet(env, g, key, role, other):
    with env.service() as service:
        target = env.enqueue(g, key, role, **other)
        service.poll()
        assert not env.fleet.calls and not target.exists()


def test_fresh_steering_precedes_gate_then_yields_without_losing_backlog(env):
    with env.service() as service:
        baseline = env.enqueue(0, "M0")
        g1 = env.enqueue(1, CANDIDATE)
        old = env.enqueue(0, "M0", "steer")
        latest = env.enqueue(1, CANDIDATE, "steer")
        assert service.poll() and latest.exists() and not baseline.exists()
        newer = env.enqueue(2, FIXED, "steer")
        assert service.poll() and baseline.exists() and not newer.exists()
        assert service.poll() and newer.exists()
        assert service.poll() and g1.exists()
        assert service.poll() and old.exists()
        assert not service.poll()
