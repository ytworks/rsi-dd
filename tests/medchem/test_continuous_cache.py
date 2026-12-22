import hashlib
import json
import sqlite3
import struct
import sys

import pytest

from rsi.train._runtime import tensors_sha256
from scripts import continuous_cache as cache


def write(path, body):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(body))


def key(n):
    return f"{n:064x}" if n else "M0"


def folder(root, n):
    return root / "ckpt" / key(n)


def observed(generation):
    # A complete, gap-aware acknowledgment by the current selector.
    return {
        "observed_generation": generation,
        "boundary_head": generation,
        "boundary_version": cache.BOUNDARY_VERSION,
        "boundary_gaps": [],
    }


def checkpoint(root, step, ended=False):
    ckpt = folder(root, step)
    src = ckpt / "adapter"
    src.mkdir(parents=True)
    (ckpt / ".export.lock").touch()
    (src / cache.WEIGHTS).write_bytes(struct.pack("<Q", 2) + b"{}data" + bytes([step]))
    (src / "adapter_config.json").write_text("{}")
    copy = ckpt / "vllm" / cache.WEIGHTS
    copy.parent.mkdir()
    copy.write_bytes(b"converted" + bytes([step]))
    training = {
        "step": step,
        "key": key(step),
        "parent": key(step - 1),
        "peft": tensors_sha256(src),
        "peft_config": hashlib.sha256(b"{}").hexdigest(),
    }
    if ended or step in (19, 20):
        (ckpt / "optimizer.pt").write_bytes(b"optimizer")
        training["optimizer"] = cache.sha(ckpt / "optimizer.pt")
    training["manifest_hash"] = hashlib.sha256(
        json.dumps(training, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    write(ckpt / "train_binding.json", training)
    (copy.parent / cache.CONFIG).write_text("{}")
    serving = dict(
        training,
        served=cache.sha(copy),
        served_config=cache.sha(copy.parent / cache.CONFIG),
    )
    write(ckpt / "serve_binding.json", serving)
    write(ckpt / "binding.json", serving)
    row = {
        "step": step,
        "key": key(step),
        "parent": key(step - 1),
        "generation": (step + 7) // 8,
        "ended": ended,
        "identity": "test",
        "metrics": {"peft": training["peft"]},
    }
    with sqlite3.connect(root / "state/ledger.db") as db:
        db.execute(
            "INSERT INTO steps VALUES(?,?,?,?,?)",
            (step, key(step), ended, row["generation"], json.dumps(row)),
        )
    return copy


@pytest.fixture
def run(tmp_path):
    return _run(tmp_path.resolve())


def _run(root):
    state = {"step": 20, "latest": key(20), "completed": 2, "identity": "test"}
    write(root / "state/current.json", state)
    write(root / "incoming/champions/registry.json", observed(2))
    write(root / "serve/latest.json", {"step": 20, "key": key(20)})
    with sqlite3.connect(root / "state/ledger.db") as db:
        db.executescript(
            "CREATE TABLE run(id,body);CREATE TABLE pending(id,body);"
            "CREATE TABLE steps(step,key,ended,generation,body);"
        )
        db.execute("INSERT INTO run VALUES(1,?)", (json.dumps(state),))
    for n in [20, 19, 16, 8, 1]:
        checkpoint(root, n, n in (8, 16))
    return root


def report(root, role, gen=1, step=8):
    job = {"role": role, "generation": gen, "key": key(step)}
    path = root / "reports/continuous" / f"{role}-{gen:09}.json"
    write(
        path,
        {
            **job,
            "finished_at": 10,
            "stats": {"responses": 576 if role == "gate" else 32},
        },
    )
    return path


def test_retire_oldest_first_keep_anchors_readers_and_ledger(run):
    for n in (6, 3, 5, 4, 2):
        checkpoint(run, n)
    (folder(run, 2) / "vllm" / cache.WEIGHTS).unlink()  # original export-only cleaner
    write(run / "incoming/0/progress.json", {"key": key(3)})
    write(run / "state/jobs/000000000004.json", {"key": key(4)})
    with sqlite3.connect(run / "state/ledger.db") as db:
        db.execute(
            "INSERT INTO pending VALUES(1,?)",
            (json.dumps({"parent": key(20), "key": key(5)}),),
        )
    for n in (0, 7):
        write(folder(run, n) / "keep.json", {})  # M0 and uncommitted data
    preview = cache.sweep(run)
    assert preview["steps"] == [1, 2, 6] and preview["removed_bytes"] > 0
    assert folder(run, 1).exists() and not (run / "retention.json").exists()
    result = cache.sweep(run, apply=True)
    assert result["steps"] == preview["steps"]
    assert result["boundaries"] == [1, 2] and result["errors"] == 0
    for n in (1, 2, 6):
        assert not folder(run, n).exists()
    for n in (0, 3, 4, 5, 7, 8, 16, 19, 20):
        assert folder(run, n).exists()
    with sqlite3.connect(run / "state/ledger.db") as db:
        assert db.execute("SELECT count(*) FROM steps").fetchone()[0] == 10
    again = cache.sweep(run, apply=True)
    assert again["removed"] == 0 and again["total_bytes"] == result["removed_bytes"]
    assert len(cache.read(run / "retention.json")["history"]) == 2


def test_boundary_needs_both_scores_then_can_release_admitted_and_optimizer(run):
    src = folder(run, 8) / "vllm" / cache.WEIGHTS
    admitted = run / "admitted" / cache.sha(src)[:16]
    admitted.mkdir(parents=True)
    (admitted / cache.WEIGHTS).write_bytes(src.read_bytes())
    gate = report(run, "gate")
    report(run, "gate", 2, 16)
    report(run, "steer", 2, 16)
    cache.sweep(run, apply=True)
    assert (folder(run, 8) / "optimizer.pt").exists()
    report(run, "steer", step=9)
    assert not cache.sweep(run, apply=True)["steps"]
    original = cache.read(gate)
    write(gate, {**original, "stats": {"responses": 575}})
    report(run, "steer")
    assert not cache.sweep(run, apply=True)["steps"]
    write(gate, original)
    assert cache.sweep(run, apply=True)["steps"] == [8]
    assert gate.exists() and not admitted.exists() and not folder(run, 8).exists()
    assert (folder(run, 16) / "optimizer.pt").exists()


def test_shortlist_owns_the_training_parent_between_horizons(run):
    report(run, "gate")
    report(run, "steer")
    receipt = {"generation": 1, "parent": key(8), "status": "shortlisted"}
    for steps in (32, 64):
        write(run / "meta/decision.json", dict(receipt, steps=steps))
        assert 8 not in cache.sweep(run, apply=True)["steps"]
        assert (folder(run, 8) / "optimizer.pt").is_file()
    write(run / "meta/decision.json", dict(receipt, steps=128, status="unchanged"))
    assert cache.sweep(run, apply=True)["steps"] == [8]


def test_shared_admission_survives_retired_generation(run):
    src = folder(run, 8) / "vllm" / cache.WEIGHTS
    admitted = run / "admitted" / cache.sha(src)[:16]
    admitted.mkdir(parents=True)
    (admitted / cache.WEIGHTS).write_bytes(src.read_bytes())
    second = folder(run, 16)
    (second / "vllm" / cache.WEIGHTS).write_bytes(src.read_bytes())
    shared = {**cache.read(second / "binding.json"), "served": cache.sha(src)}
    write(second / "binding.json", shared)
    write(second / "serve_binding.json", shared)
    report(run, "gate")
    report(run, "steer")
    swept = cache.sweep(run, apply=True)
    assert swept["steps"] == [1, 8] and swept["errors"] == 0
    assert (admitted / cache.WEIGHTS).exists()


@pytest.mark.parametrize("owner", ["sealed", "l2_holdout", "meta"])
def test_reference_lifetime(run, owner):
    report(run, "gate")
    report(run, "steer")
    if owner == "meta":
        write(run / "meta/request.json", {"generation": 1, "key": key(8)})
        write(run / "meta/active.json", {"start": 1})
    else:
        write(
            run / f"requests/continuous/{owner}-000000001.json",
            {"role": owner, "generation": 1, "key": key(8)},
        )
    assert cache.sweep(run, apply=True)["steps"] == [1]
    if owner == "meta":
        write(run / "meta/decision.json", {"generation": 1})
        (run / "meta/active.json").unlink()
    else:
        report(run, owner)
    assert cache.sweep(run, apply=True)["steps"] == [8]


@pytest.mark.parametrize(
    "damage", ["original", "copy", "symlink", "in_use", "late", "foreign", "optimizer"]
)
def test_inconsistent_or_referenced_export_is_preserved(run, damage):
    ckpt = folder(run, 1)
    copy = ckpt / "vllm" / cache.WEIGHTS
    with (ckpt / ".export.lock").open("rb") as lock:
        if damage == "original":
            (ckpt / "adapter" / cache.WEIGHTS).write_bytes(
                struct.pack("<Q", 2) + b"{}oops"
            )
        if damage == "copy":
            copy.write_bytes(b"altered")
        if damage == "symlink":
            actual = run / "elsewhere"
            copy.rename(actual)
            copy.symlink_to(actual)
        if damage == "in_use":
            cache.fcntl.flock(lock, cache.fcntl.LOCK_EX)
        if damage == "late":
            write(run / "serve/latest.json", {"step": 1, "key": ckpt.name})
        if damage == "foreign":
            write(ckpt / "other.json", {})
        if damage == "optimizer":
            (ckpt / "optimizer.pt").touch()
        assert cache.sweep(run, apply=True)["removed"] == 0
        assert copy.exists()


def test_no_cleanup_if_tip_invalid(run):
    (folder(run, 20) / "optimizer.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="integrity"):
        cache.sweep(run, apply=True)
    assert folder(run, 1).exists()


def test_watcher_exits_on_stop_or_epoch_change(monkeypatch, run):
    monkeypatch.setattr(
        sys, "argv", ["cache", "--root", str(run), "--watch-epoch", "one", "--apply"]
    )
    write(run / "supervisor.json", {"epoch": "two"})
    cache.main()
    write(run / "supervisor.json", {"epoch": "one"})
    (run / "state/stop").touch()
    cache.main()
    assert folder(run, 1).exists()


@pytest.mark.parametrize(
    ("filename", "field"),
    [
        ("registry.json", "general"),
        ("registry.json", "candidate"),
        ("registry.json", "queued"),
        ("educators.json", "teaching"),
        ("educators.json", "curriculum"),
        ("registry.json", "specialists"),
        ("3.pins.json", "pins"),
    ],
)
def test_rolling_and_champion_claims_survive_cleanup_then_release(run, filename, field):
    file = run / "incoming/champions" / filename
    one = key(1)
    value = {"pins": [one], "specialists": {"ranking": one}}.get(field, one)
    write(file, {field: value})
    cache.sweep(run, apply=True)
    assert folder(run, 1).is_dir()
    write(file, {})
    cache.sweep(run, apply=True)
    assert not folder(run, 1).exists()


def test_pending_role_trial_retains_both_evaluated_models(run):
    write(
        run / "meta/request.json",
        {
            "generation": 2,
            "role": "teaching",
            "key": key(16),
            "incumbent_key": key(1),
            "candidate_key": key(8),
        },
    )
    write(run / "meta/drain.json", {"generation": 2, "id": "draining"})
    write(run / "meta/role-decision.json", {"generation": 2})
    for role in ("gate", "steer"):
        report(run, role)
    cache.sweep(run, apply=True)
    assert folder(run, 1).is_dir() and folder(run, 8).is_dir()
    (run / "meta/drain.json").unlink()
    cache.sweep(run, apply=True)
    assert not folder(run, 1).exists() and not folder(run, 8).exists()


def _archive_era(run):
    """Simulate an old G15 without keeping its working directory."""
    write(run / "incoming/champions/registry.json", observed(17))
    checkpoint(run, 120, ended=True)
    checkpoint(run, 128, ended=True)
    checkpoint(run, 129, ended=True)
    checkpoint(run, 130, ended=True)
    with sqlite3.connect(run / "state/ledger.db") as db:
        state = {"step": 130, "latest": key(130), "completed": 17, "identity": "test"}
        db.execute("UPDATE run SET body=?", (json.dumps(state),))
        db.execute(
            "UPDATE steps SET ended=0,body=json_set(body,'$.ended',0) WHERE step=129"
        )
    write(run / "state/current.json", state)
    write(run / "serve/latest.json", {"step": 130, "key": key(130)})
    for gen in (15, 16):
        report(run, "gate", gen, 8 * gen)
        report(run, "steer", gen, 8 * gen)
    baseline(run)


def baseline(run):
    write(
        run / "reports/forecast-v1/000000000.json",
        {
            "key": "M0",
            "role": "forecast-v1",
            "generation": 0,
            "suite_id": "test",
            "finished_at": 1,
            "stats": {"responses": 128},
        },
    )


def test_replay_is_bounded_verifies_bytes_and_releases_when_idle(run):
    from scripts.continuous_restore_check import check

    _archive_era(run)
    result = cache.sweep(run, apply=True)
    assert result["forecast_pending"] == [1, 2, 15, 16, 17]
    assert result["forecast_replay"] == 15 and result["forecast_errors"] == 0
    assert not folder(run, 120).exists() and not folder(run, 128).exists()
    slot = run / "ckpt/.forecast-cache" / key(120)
    assert list(slot.parent.iterdir()) == [slot]
    assert (slot / "vllm" / cache.WEIGHTS).read_bytes() == b"converted" + bytes([120])
    assert not (slot / "optimizer.pt").exists() and not (slot / "adapter").exists()
    assert check(run, 15) == {
        "latest": {"step": 130, "status": "hash_checked"},
        "previous": {"step": 129, "status": "hash_checked"},
        "archive": {"generation": 15, "status": "verified_lora_only", "resume": False},
    }
    job = {
        "generation": 15,
        "key": key(120),
        "role": "forecast-v1",
        "suite_id": "test",
        "finished_at": 10,
        "stats": {"responses": 128},
    }
    write(run / "reports/forecast-v1/000000015.json", job)
    with (slot / ".export.lock").open("rb") as lease:
        cache.fcntl.flock(lease, cache.fcntl.LOCK_SH)
        cache.sweep(run, apply=True)
        assert slot.exists()
    result = cache.sweep(run, apply=True)
    assert result["forecast_replay"] == 16 and not slot.exists()
    assert check(run, 15)["archive"]["status"] == "verified_lora_only"
    (folder(run, 129) / "optimizer.pt").write_bytes(b"corruption")
    assert check(run)["previous"]["status"] == "invalid"


def test_corruption_is_reported_and_does_not_block_next_replay(run):
    from scripts.continuous_restore_check import check

    _archive_era(run)
    baseline = run / "reports/forecast-v1/000000000.json"
    saved = cache.read(baseline)
    baseline.unlink()
    cache.sweep(run, apply=True)
    path = cache.archive_path(run, 15) / "vllm" / cache.WEIGHTS
    path.write_bytes(b"corrupted")
    write(baseline, saved)
    result = cache.sweep(run, apply=True)
    assert result["forecast_errors"] == 1 and result["forecast_replay"] == 16
    assert not (run / "ckpt/.forecast-cache" / key(120)).exists()
    assert check(run, 15)["archive"]["status"] == "invalid"


def test_damaged_forecast_copy_rebuilt_from_the_immutable_generation(run):
    _archive_era(run)
    cache.sweep(run, apply=True)
    slot = run / "ckpt/.forecast-cache" / key(120) / "vllm" / cache.WEIGHTS
    original = slot.read_bytes()
    slot.write_bytes(b"bad replay")
    result = cache.sweep(run, apply=True)
    assert result["forecast_errors"] == 1 and result["forecast_replay"] == 15
    assert slot.read_bytes() == original
    assert cache.sweep(run, apply=True)["forecast_errors"] == 0


def test_paused_trial_and_unobserved_boundary_are_independently_protected(run):
    checkpoint(run, 6)
    write(
        run / "meta/paused.json",
        {"key": key(6), "incumbent_key": key(1), "candidate_key": key(20)},
    )
    report(run, "gate", 1, 8)
    report(run, "steer", 1, 8)
    write(run / "incoming/champions/registry.json", {"observed_generation": 0})
    assert not cache.sweep(run)["steps"]
    write(run / "incoming/champions/registry.json", {"observed_generation": 1})
    assert cache.sweep(run)["steps"] == [8]
    (run / "meta/paused.json").unlink()
    assert cache.sweep(run)["steps"] == [1, 6, 8]


@pytest.mark.parametrize("legacy", [True, False])
def test_selection_owns_unseen_boundaries_even_before_registry_initialization(
    run, legacy
):
    registry = run / "incoming/champions/registry.json"
    if legacy:
        write(registry, {"general": "M0"})
    else:
        registry.unlink()
    report(run, "gate")
    report(run, "steer")
    assert cache.sweep(run, apply=True)["steps"] == [1]
    assert folder(run, 8).exists()
    write(registry, {"observed_generation": 1, "pins": [key(8)]})
    assert cache.sweep(run, apply=True)["steps"] == []
    write(registry, {"observed_generation": 1})
    assert cache.sweep(run, apply=True)["steps"] == [8]


def test_fixed_control_does_not_wait_for_a_nonexistent_selector(run):
    (run / "incoming/champions/registry.json").unlink()
    with sqlite3.connect(run / "state/ledger.db") as db:
        state = dict(cache.read(run / "state/current.json"), fixed=True)
        db.execute("UPDATE run SET body=?", (json.dumps(state),))
    report(run, "gate")
    report(run, "steer")
    assert cache.sweep(run, apply=True)["steps"] == [1, 8]


def test_retired_candidate_replays_without_optimizer_and_keeps_archive(run):
    from rsi.continuous.serving import selection_folder
    from rsi.medchem.adapter_pool import AdapterPool
    from rsi.medchem.online import Claims

    report(run, "gate")
    report(run, "steer")
    assert cache.sweep(run, apply=True)["steps"] == [1, 8]
    archive = cache.archive_path(run, 1)
    hashes = {name: cache.sha(archive / name) for name in cache.ARCHIVE_FILES}
    registry = run / "incoming/champions/registry.json"
    write(
        registry, {"observed_generation": 0, "boundary_head": 2, "boundary_gaps": [1]}
    )
    assert cache.sweep(run, apply=True)["selection_restored"] == [1]
    ckpt = run / "ckpt"
    replay = selection_folder(ckpt, key(8))
    assert replay == ckpt / ".selection-cache" / key(8)
    assert not (replay / "optimizer.pt").exists() and not folder(run, 8).exists()
    claims = Claims(registry.parent, 4, ckpt, run / "retention.lock")
    with claims({key(8)}):
        write(registry, observed(2))
        cache.sweep(run, apply=True)
        pool = object.__new__(AdapterPool)
        pool.root, pool._verified = ckpt, {}
        name, path = pool._identity(key(8))
        assert name == "mc-" + hashes[f"vllm/{cache.WEIGHTS}"][:32]
        assert path == str(replay / "vllm")
    cache.sweep(run, apply=True)
    assert not replay.exists()
    assert {name: cache.sha(archive / name) for name in cache.ARCHIVE_FILES} == hashes


@pytest.mark.parametrize("cursor", [{}, {"boundary_head": 2, "boundary_gaps": []}])
def test_legacy_high_water_mark_replays_a_reclaimed_gap_once(run, cursor):
    from rsi.medchem.champion import _boundaries

    report(run, "gate")
    report(run, "steer")
    assert cache.sweep(run, apply=True)["steps"] == [1, 8]
    registry = run / "incoming/champions/registry.json"
    # The pre-gap selector could advance to G2 while G1 was already missing.
    state = {"observed_generation": 2, "candidate": None, **cursor}
    write(registry, state)
    assert cache.sweep(run, apply=True)["selection_restored"] == [1]
    row = {"key": key(8), "generation": 1, "step": 8}
    _boundaries(state, {"boundaries": []})
    assert state["observed_generation"] == 0 and state["boundary_gaps"] == [1]
    _boundaries(state, {"boundaries": [row]})
    _boundaries(state, {"boundaries": [row]})
    assert state["boundaries"] == [row] and state["boundary_gaps"] == []
    assert state["observed_generation"] == 2
    assert state["boundary_version"] == cache.BOUNDARY_VERSION
    write(registry, {**state, "pins": [key(8)]})
    assert not cache.sweep(run, apply=True)["selection_restored"]
    assert cache.export_valid(run / "ckpt/.selection-cache" / key(8), key(8))


@pytest.mark.parametrize(
    "name",
    [".export.lock", "binding.json", f"vllm/{cache.CONFIG}", f"vllm/{cache.WEIGHTS}"],
)
def test_pinned_teacher_repaired_only_after_active_lease_ends(run, name):
    report(run, "gate")
    report(run, "steer")
    assert cache.sweep(run, apply=True)["steps"] == [1, 8]
    registry = run / "incoming/champions/registry.json"
    write(registry, {**observed(2), "general": key(8), "pins": [key(8)]})
    assert cache.sweep(run, apply=True)["selection_restored"] == [1]
    replay = run / "ckpt/.selection-cache" / key(8)
    expected = (replay / name).read_bytes()
    with cache.replay_lease(replay):
        if name == ".export.lock":
            (replay / name).unlink()
        else:
            (replay / name).write_bytes(b"bad")
        assert not cache.sweep(run, apply=True)["selection_restored"]
        assert not cache.export_valid(replay, key(8))
    result = cache.sweep(run, apply=True)
    assert result["selection_restored"] == [1] and not result["selection_missing"]
    assert (replay / name).read_bytes() == expected
    assert cache.export_valid(replay, key(8))
    assert not cache.sweep(run, apply=True)["selection_restored"]
    assert not folder(run, 8).exists()


@pytest.mark.parametrize(
    "name", ["binding.json", f"vllm/{cache.CONFIG}", f"vllm/{cache.WEIGHTS}"]
)
def test_damaged_live_bytes_do_not_hide_healthy_archive(run, name):
    from scripts.continuous_progress import _forecasts

    cache.sweep(run, apply=True)
    live = folder(run, 8)
    (live / name).write_bytes(b"bad")
    assert cache.export_ready(live) and not cache.export_valid(live, key(8))
    report(run, "gate")
    baseline(run)
    state = cache.read(run / "state/current.json")
    replay = cache._forecast(run, state)
    assert replay["forecast_replay"] == 1 and not replay["forecast_failed"]
    assert cache.export_valid(run / "ckpt/.forecast-cache" / key(8), key(8))
    gates = [
        {
            "generation": g,
            "training": {"key": key(g * 8)},
            "evaluation": {"status": "scored"},
        }
        for g in (0, 1)
    ]
    assert _forecasts(run, gates)["missing"] == {"1": "staged"}
    restored = cache._selection(run, state, observed(2), {key(8)})
    assert restored["selection_restored"] == [1]
    assert cache.export_valid(run / "ckpt/.selection-cache" / key(8), key(8))
    assert (live / name).read_bytes() == b"bad"
    assert (live / "optimizer.pt").read_bytes() == b"optimizer"


@pytest.mark.parametrize(
    "missing", [".export.lock", "binding.json", "vllm/adapter_config.json"]
)
def test_trainer_only_generation_uses_archived_serving_copy(run, missing):
    cache.sweep(run, apply=True)
    (folder(run, 8) / missing).unlink()
    report(run, "gate")
    baseline(run)
    state = cache.read(run / "state/current.json")
    replay = cache._forecast(run, state)
    assert not replay["forecast_failed"]
    assert replay["forecast_replay"] == 1
    assert cache.export_ready(run / "ckpt/.forecast-cache" / key(8))
    assert not cache.export_ready(folder(run, 8))
    assert (folder(run, 8) / "optimizer.pt").read_bytes() == b"optimizer"
    assert not (folder(run, 8) / missing).exists()


@pytest.mark.parametrize(
    "reason", ["missing_archive", "missing_gate_job", "repeated_error"]
)
def test_assess_finishes_other_generations_before_reporting_failure(
    tmp_path, monkeypatch, reason
):
    from scripts import continuous_host as host

    root = _run(tmp_path.resolve() / "continuous/main")
    host.setup(root)
    (tmp_path / "private/forecast-v1").mkdir(parents=True)
    for generation in range(3):
        job = report(root, "gate", generation, generation * 8)
        write(root / "requests/continuous" / job.name, {"generation": generation})
    report(root, "steer")
    cache.sweep(root, apply=True)
    baseline(root)
    # Both generations require the single replay slot.
    (folder(root, 16) / ".export.lock").unlink()
    if reason == "missing_archive":
        cache.archive_path(root, 1).rename(root / "unavailable")
    elif reason == "missing_gate_job":
        (root / "requests/continuous/gate-000000001.json").unlink()
    events = []
    monkeypatch.setattr(host, "up", lambda *services, **kw: events.extend(services))
    monkeypatch.setattr(host, "compose", lambda *args: events.append(args[0]))

    def advance(_):
        assert len(events) < 8, "drain failed to make progress"
        if (root / "ckpt/.forecast-cache" / key(8)).is_dir():
            events.append("skipping G1")
            if reason == "repeated_error":
                write(
                    root / "reports/forecast-v1/retries/gate-000000001.json",
                    {"generation": 1, "attempts": 3, "updated_at": host.time.time()},
                )
            return
        assert cache.export_ready(root / "ckpt/.forecast-cache" / key(16))
        events.append("evaluating G2")
        write(
            root / "reports/forecast-v1/000000002.json",
            dict(
                cache.read(root / "reports/forecast-v1/000000000.json"),
                generation=2,
                key=key(16),
            ),
        )

    monkeypatch.setattr(host.time, "sleep", advance)
    with pytest.raises(ValueError, match="incomplete supplemental assessment: G1"):
        host.drain(root)
    assert events[-2:] == ["evaluating G2", "down"]
    assert not (root / "state/assessing.json").exists()
    assert "train" not in events
