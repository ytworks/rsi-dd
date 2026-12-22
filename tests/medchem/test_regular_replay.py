"""Offline recovery of unfinished gate and steer requests from boundary LoRAs."""

from types import SimpleNamespace

import pytest
from test_continuous_cache import _run, baseline, folder, key, report, write

from scripts import continuous_cache as cache
from scripts import continuous_host as host


def request(root, role, gen):
    path = root / "requests/continuous" / f"{role}-{gen:09d}.json"
    write(path, {"generation": gen, "role": role, "key": key(gen * 8)})
    return root / "reports/continuous" / path.name


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = _run(tmp_path.resolve() / "continuous/main")
    host.setup(root)
    cache.sweep(root, apply=True)
    services = []
    monkeypatch.setattr(host, "up", lambda *args, **kw: services.extend(args))
    monkeypatch.setattr(host, "compose", lambda *args: services.append(args[0]))
    yield root
    assert not (root / "state/assessing.json").exists()
    assert not services or services == [
        "dispatcher",
        "vllm5",
        "vllm6",
        "assessment",
        "down",
    ] * (len(services) // 5)


def forecast_report(root, gen):
    base = cache.read(root / "reports/forecast-v1/000000000.json")
    write(
        root / "reports/forecast-v1" / f"{gen:09d}.json",
        {**base, "generation": gen, "key": key(gen * 8)},
    )


@pytest.mark.parametrize("extra", [False, True])
def test_unfinished_gate_and_steer_recover_before_supplemental(run, extra, monkeypatch):
    for gen in range(3):
        request(run, "gate", gen)
    report(run, "gate", 0, 0)
    report(run, "gate", 2, 16)
    request(run, "steer", 1)
    if extra:
        (run.parent.parent / "private/forecast-v1").mkdir(parents=True)
        baseline(run)
        forecast_report(run, 2)
    live = folder(run, 8)
    (live / "binding.json").write_bytes(b"damaged")
    slot = run / "ckpt/.forecast-cache" / key(8)
    steps = []

    def advance(_):
        assert cache.export_valid(slot, key(8))
        assert not (slot / "optimizer.pt").exists()
        assert len(steps) < 3
        if not steps:
            report(run, "gate")
        elif len(steps) == 1:
            if extra:
                forecast_report(run, 1)
            report(run, "steer")
        else:
            pytest.fail("completed assessments must release the replay and exit")
        steps.append("evaluated")

    monkeypatch.setattr(host.time, "sleep", advance)
    host.drain(run)
    assert len(steps) == 2 and not slot.exists()
    assert (live / "binding.json").read_bytes() == b"damaged"
    assert (live / "optimizer.pt").read_bytes() == b"optimizer"


@pytest.mark.parametrize("role", ["gate", "steer"])
def test_failure_is_per_request_and_retry_counter_restarts(run, monkeypatch, role):
    (run.parent.parent / "private/forecast-v1").mkdir(parents=True)
    baseline(run)
    for gen in range(3):
        request(run, "gate", gen)
        if gen != 1 or role != "gate":
            report(run, "gate", gen, gen * 8)
    missing = request(run, role, 1)
    progress = missing.with_suffix(".progress")
    steps = []

    def advance(_):
        assert len(steps) < 2
        if not steps:
            # Before the first evaluated cell this status lacks updated_at.
            write(progress, {"status": "retry", "attempts": 3})
        else:
            if role == "steer":
                forecast_report(run, 1)
            forecast_report(run, 2)
        steps.append("progress")

    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(
        ValueError, match=f"incomplete regular assessment: {role}-000000001"
    ) as exc:
        host.drain(run)
    assert len(steps) == 2 and not missing.exists()
    assert ("incomplete supplemental" in str(exc.value)) == (role == "gate")

    def retry(_):
        assert len(steps) == 2
        report(run, role)
        if role == "gate":
            forecast_report(run, 1)
        steps.append("retried")

    monkeypatch.setattr(host.time, "sleep", retry)
    host.drain(run)
    assert missing.exists() and steps[-1] == "retried"


def test_regular_m0_failure_does_not_wait_for_dependent_forecasts(run, monkeypatch):
    (run.parent.parent / "private/forecast-v1").mkdir(parents=True)
    base = request(run, "gate", 0)
    request(run, "steer", 1)
    steps = []

    def advance(_):
        assert len(steps) < 2
        if not steps:
            write(base.with_suffix(".progress"), {"status": "retry", "attempts": 3})
        else:
            report(run, "steer")
        steps.append("progress")

    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(ValueError, match="gate-000000000.*G0"):
        host.drain(run)
    assert len(steps) == 2


def test_repeated_failure_after_recovery_releases_only_the_temporary_copy(
    run, monkeypatch
):
    report(run, "gate", 0, 0)
    path = request(run, "gate", 1)
    (folder(run, 8) / "binding.json").write_bytes(b"damaged")
    replay = run / "ckpt/.forecast-cache" / key(8)
    steps = []

    def advance(_):
        assert not steps and cache.export_valid(replay, key(8))
        write(path.with_suffix(".progress"), {"status": "retry", "attempts": 3})
        steps.append("retry")

    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(ValueError, match="gate-000000001.*repeated evaluator failures"):
        host.drain(run)
    assert steps and not replay.exists()
    row = cache.boundary_rows(run, "test", 1)[1]
    assert cache.verify_archive(run, row, replay=True)["key"] == key(8)
    assert (run / "requests/continuous" / path.name).is_file()


def test_unrecoverable_gate_yields_to_healthy_replay_without_extra(run, monkeypatch):
    report(run, "gate", 0, 0)
    for gen in (1, 2):
        request(run, "gate", gen)
        (folder(run, gen * 8) / "binding.json").write_bytes(b"damaged")
    (cache.archive_path(run, 1) / "binding.json").write_bytes(b"damaged")
    steps = []

    def advance(_):
        assert not steps
        assert cache.export_valid(run / "ckpt/.forecast-cache" / key(16), key(16))
        report(run, "gate", 2, 16)
        steps.append("G2")

    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(ValueError, match="gate-000000001.*invalid archive"):
        host.drain(run)
    assert steps == ["G2"]
    assert not (run / "ckpt/.forecast-cache" / key(8)).exists()


def test_waiting_for_the_replay_slot_does_not_consume_retries(run, monkeypatch):
    report(run, "gate", 0, 0)
    for gen in (1, 2):
        path = request(run, "gate", gen)
        (folder(run, gen * 8) / "binding.json").write_bytes(b"damaged")
    steps = []

    def advance(_):
        assert len(steps) < 3
        waiting = len(steps) < 2
        active = 8 if waiting else 16
        assert cache.export_valid(
            run / "ckpt/.forecast-cache" / key(active), key(active)
        )
        if not steps:
            write(path.with_suffix(".progress"), {"status": "retry", "attempts": 5})
        else:
            report(run, "gate", len(steps), active)
        steps.append(active)

    monkeypatch.setattr(host.time, "sleep", advance)
    host.drain(run)
    assert steps == [8, 8, 16]


def test_failed_exports_remain_queued_while_healthy_jobs_finish(run, monkeypatch):
    from rsi.medchem import live

    report(run, "gate", 0, 0)
    report(run, "steer", 0, 0)
    for step in (1, 8, 16):
        write(
            run / "state/jobs" / f"{step:012d}.json",
            {
                "step": step,
                "generation": (step + 7) // 8,
                "key": key(step),
                "ended": step != 1,
            },
        )
    monkeypatch.setattr(live, "STATE", run / "state")
    monkeypatch.setattr(live, "SERVE", run / "serve")
    monkeypatch.setattr(live, "REQUESTS", run / "requests/continuous")
    steps = []

    def export(_, model, cfg):
        if model != key(16):
            raise ValueError("bad export")

    def tick(_):
        steps.append("dispatch")
        if len(steps) == 3:
            raise StopIteration

    def advance(_):
        if not steps:
            with pytest.raises(StopIteration):
                live.dispatch()
        else:
            assert len(steps) == 3
            for role in ("gate", "steer"):
                assert (
                    run / "requests/continuous" / f"{role}-000000002.json"
                ).is_file()
                report(run, role, 2, 16)
            steps.append("assessed")

    monkeypatch.setattr(live, "export_adapter", export)
    monkeypatch.setattr(
        live,
        "time",
        SimpleNamespace(sleep=tick, time=lambda: host.time.time() + 16 * len(steps)),
    )
    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(ValueError, match="export-000000000001.*export-000000000008"):
        host.drain(run)
    assert steps[-1] == "assessed"
    assert {int(p.stem) for p in (run / "state/jobs").glob("*.json")} == {1, 8}
