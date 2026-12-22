"""The finite evaluator and all continuous runs share each final cohort once."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from test_assessment import CANDIDATE, FIXED, env  # noqa: F401
from test_continuous_host import host  # noqa: F401
from test_native_operations import cli, lineage

from rsi.continuous import holdouts
from rsi.medchem import assessment, common, evaluation


@pytest.mark.parametrize("role, action", [("sealed", "final"), ("l2_holdout", "l2")])
@pytest.mark.parametrize("first", ["continuous", "finite"])
def test_both_claim_orders(host, monkeypatch, tmp_path, role, action, first):  # noqa: F811
    root = tmp_path / "continuous/native-v4"
    other = root.with_name("other")
    lineage(host, root)
    lineage(host, other)
    if role == "l2_holdout":
        lineage(host, root.with_name("control"), fixed=True)

    private = tmp_path / "private"
    host.write(private / "manifest.json", {"synthetic": True})
    accesses = []
    monkeypatch.setattr(
        assessment.Assessment, "_cohort", lambda *_: ((), (), "cpu-suite")
    )
    monkeypatch.setattr(
        assessment.Assessment, "_identity", lambda _, k, s: common.digest([k, s])
    )
    monkeypatch.setattr(
        assessment.Assessment,
        "_measure",
        lambda _, *args: accesses.append("continuous") or [],
    )
    monkeypatch.setattr(assessment, "_comparison", lambda job, *_: job)
    monkeypatch.setattr(evaluation, "load", lambda *_: accesses.append("finite") or ())
    monkeypatch.setattr(
        evaluation,
        "evaluate",
        lambda _, records, r, *args: accesses.append("finite") or {"role": r},
    )

    def run_finite():
        run = "main" if role == "sealed" else "control"
        models = {"M0": "M0"} | (
            {"best": "a" * 64, "G6": "b" * 64}
            if role == "sealed"
            else {"evolved": "a" * 64, "fixed": "b" * 64}
        )
        cfg, manifest = common.config(), common.digest({"synthetic": True})
        requests, reports, state = [
            tmp_path / p for p in ("requests", "reports", "evalstate")
        ]
        deadline = time.time() + 15
        with monkeypatch.context() as m:

            def poll(_):
                evaluation.process_request(
                    None,
                    cfg,
                    manifest,
                    requests=requests,
                    reports=reports,
                    state=state,
                    private=private,
                )

            m.setattr(evaluation.time, "sleep", poll)
            result = evaluation.RemoteEvaluation(run, manifest, requests, reports)(
                role, models, cfg["generations"], lambda: deadline
            )
        assert result == {"role": role}

    if first == "finite":
        run_finite()
        (tmp_path / "requests/active.json").unlink()
        assert (tmp_path / "evalstate" / f"{role}.json").exists()
        with pytest.raises(SystemExit):
            cli(host, monkeypatch, tmp_path, action, "--gen", "2")
        # Even an old on-disk request, bypassing host validation entirely,
        # cannot load the protected cohort once another protocol owns it.
        job = {"role": role, "key": CANDIDATE, "generation": 2}
        if role == "l2_holdout":
            job["fixed"] = FIXED
        request = root / "requests/continuous" / f"{role}-000000002.json"
        common.write(request, job)
        monkeypatch.setattr(
            assessment.Assessment,
            "_cohort",
            lambda *_: pytest.fail("loaded shared role"),
        )
        with assessment.closing(
            assessment.Assessment(
                None,
                common.config(),
                requests=root / "requests",
                reports=root / "reports",
                private=private,
                state=root / "evalstate",
            )
        ) as service:
            assert service.poll()
        assert set(accesses) == {"finite"}
        return

    cli(host, monkeypatch, tmp_path, action, "--gen", "2")
    service = assessment.Assessment(
        None,
        common.config(),
        requests=root / "requests",
        reports=root / "reports",
        private=private,
        state=root / "evalstate",
    )
    try:
        assert service.poll()
        assert (root / "evalstate" / f"{role}.json").exists()
        assert (root / "reports/continuous" / f"{role}-000000002.json").exists()
        (root / "requests/continuous" / f"{role}-000000002.json").unlink()
        assert not service.poll()
    finally:
        service.close()
    with pytest.raises(SystemExit):
        cli(host, monkeypatch, tmp_path, action, "--gen", "2", name=other.name)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        run_finite()
    assert set(accesses) == {"continuous"}
    assert not (tmp_path / "evalstate" / f"{role}.json").exists()
    # The unsuccessful crossing cannot poison an otherwise valid retry.
    cli(host, monkeypatch, tmp_path, action, "--gen", "2")


@pytest.mark.parametrize("role", holdouts.ROLES)
def test_shared_first_publication_and_restart(tmp_path, role):
    directory = holdouts.prepare(tmp_path)
    owners = [
        {"lineage": "one", "request": {"role": role}},
        {"lineage": "two", "request": {"role": role}},
        {"finite": {"role": role}},
    ]

    def reserve(i):
        try:
            holdouts._reserve(directory, role, owners[i])
        except ValueError:
            return None
        return i

    with ThreadPoolExecutor(max_workers=12) as workers:
        accepted = set(workers.map(reserve, list(range(3)) * 12))
    winner = owners.index(common.read(directory / (role + ".json")))
    assert accepted == {winner, None}
    assert reserve(winner) == winner


@pytest.mark.parametrize("role", holdouts.ROLES)
@pytest.mark.parametrize("legacy", ["finite", "continuous", "partial"])
def test_discover_pre_registry_ownership_when_either_process_starts_first(
    tmp_path, role, legacy
):
    job = {"role": role, "key": CANDIDATE, "generation": 2}
    if role == "l2_holdout":
        job["fixed"] = FIXED
    if legacy == "finite":
        common.write(tmp_path / "evalstate" / (role + ".json"), job)
        owner = {"finite": job}
    elif legacy == "continuous":
        common.write(
            tmp_path / "continuous/old/evalstate" / (role + ".json"),
            dict(job, suite_id="old"),
        )
        owner = {"lineage": "old", "request": job}
    else:
        common.write(
            tmp_path
            / "continuous/old/reports/continuous"
            / (role + "-000000002.progress"),
            {"status": "retry"},
        )
        owner = {"conflict": True}
    directory = holdouts.prepare(tmp_path)
    assert holdouts.check(directory, role, owner)
    with pytest.raises(ValueError):
        holdouts._reserve(directory, role, {"lineage": "other", "request": job})


@pytest.mark.parametrize(
    "role,extra", [("sealed", {}), ("l2_holdout", {"fixed": FIXED})]
)
@pytest.mark.parametrize("stop_at", [0, 3])
def test_only_audited_training_change_can_resume_previous_claim(
    env,  # noqa: F811
    monkeypatch,
    role,
    extra,
    stop_at,
):
    # f33d792 tasks.py. Its only change on the evaluator surface through
    # 41e5432 was in a training-only branch.
    prior_tasks = "123825c55424ac4f40e64d465dafb8bd240bee874dfae2f4c287cf75fd27b6c6"
    path = env.enqueue(12, CANDIDATE, role, **extra)
    env.fleet.fail_at = stop_at
    with monkeypatch.context() as m:
        m.setattr(
            assessment,
            "sha",
            lambda p: (
                prior_tasks
                if p == common.ROOT / "rsi/medchem/tasks.py"
                else common.sha(p)
            ),
        )
        with env.service() as old:
            assert old.poll() and not path.exists()
        previous = common.read(env.state / (role + ".json"))
    env.fleet.fail_at = None
    with monkeypatch.context() as m:
        m.setattr(
            assessment,
            "sha",
            lambda p: (
                "0" * 64
                if p == common.ROOT / "rsi/medchem/inference.py"
                else common.sha(p)
            ),
        )
        with env.service() as drift:
            assert drift.poll() and not path.exists()
            assert (
                common.read(path.with_suffix(".progress"))["reason"] == "invalid_input"
            )
            assert len(env.fleet.calls) == stop_at
    with env.service() as current:
        assert current.poll()
    assert common.read(path)["suite_id"] == previous["suite_id"]
    assert common.read(env.state / (role + ".json")) == previous
    assert len(env.fleet.calls) == len(set(env.fleet.calls)) == (72 if extra else 48)


@pytest.mark.parametrize("role", holdouts.ROLES)
def test_registered_comparison_pins_every_other_field(tmp_path, monkeypatch, role):
    from scripts import medchem_final_plan as final

    root = tmp_path / "continuous/main"
    control = root.parent / "control"
    for run in (root, control):
        common.write(
            run / "state/current.json",
            {
                "identity": "run",
                "created": 1,
                "completed": 0,
                "step": 0,
                "fixed": run == control,
            },
        )
    common.write(
        tmp_path / "public/manifest.json",
        {"config": common.digest(common.config()), "benchmark": common.VERSION},
    )
    with monkeypatch.context() as m:
        m.setattr(
            final,
            "_protocol_hash",
            lambda: "2ea372a98dcea5f6e682119bec1f7d2ce237272675b788a1b8e1ff6bf6f7222f",
        )
        receipt = final.register(tmp_path, role, 1)
    path = root / "precommit" / (role + ".json")
    original = path.read_bytes()
    sent = []
    monkeypatch.setattr(final.host, "submit_final", lambda *args: sent.append(args))
    common.write(
        root / "state/generations/000000001.json",
        {"generation": 1, "key": CANDIDATE, "step": 10},
    )
    with monkeypatch.context() as m:
        m.setattr(final, "_protocol_hash", lambda: "0" * 64)
        with pytest.raises(ValueError, match="fingerprint changed"):
            final.submit(tmp_path, role, 1, receipt["sha256"])
    with pytest.raises(ValueError, match="fingerprint changed"):
        final.submit(tmp_path, role, 2, receipt["sha256"])
    assert not sent
    final.submit(tmp_path, role, 1, receipt["sha256"])
    assert path.read_bytes() == original
    assert sent == [(root, 1, control if role == "l2_holdout" else None)]


def test_only_the_two_evaluators_mount_the_shared_registry():
    import yaml

    for name, service, source in (
        ("continuous", "assessment", "MC_INPUT"),
        ("medchem", "evaluator", "MC_ROOT"),
    ):
        services = yaml.safe_load(
            (common.ROOT / "docker" / (name + ".yaml")).read_text()
        )["services"]
        mounts = [
            (k, mount)
            for k, spec in services.items()
            for mount in spec.get("volumes", [])
            if ":/holdouts" in mount
        ]
        assert mounts == [(service, "${" + source + "}/holdouts:/holdouts")]
