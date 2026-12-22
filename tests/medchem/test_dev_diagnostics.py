from collections import Counter
from contextlib import contextmanager

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import champion
from rsi.medchem import dev_diagnostics as dd
from rsi.medchem.common import config, digest, dumps, read, write
from rsi.medchem.evaluation import task_set
from rsi.medchem.model_registry import read_registry, resolve_specialist


@pytest.mark.parametrize(
    "expected,actual,reason",
    [
        ("CCC", "C1", "invalid_molecule"),
        ("CCC", "CCO", "connectivity"),
        ("CCC", "[13CH3]CC", "charge_isotope"),
        ("CN", "C[NH3+]", "charge_isotope"),
        ("N[C@H](Cl)Br", "N[C@@H](Cl)Br", "stereo"),
        ("C/C=C/C", "C/C=C\\C", "stereo"),
        ("CCO", "OCC", "exact"),
    ],
)
def test_graph_errors(expected, actual, reason):
    spec = {
        "family": "structure",
        "topic": "transcription",
        "expected": {"smiles": expected},
    }
    assert dd.structure_breakdown(spec, dumps({"smiles": actual}))["error"] == reason
    assert dd.structure_breakdown(spec, "{}")["error"] == "json"


@pytest.fixture(scope="module")
def records():
    return [
        {
            "group": f"source-{i}",
            "split": "train_dev",
            "compounds": [
                {"smiles": "C" * j + "C1CCCCC1", "value": j} for j in range(4)
            ],
            "endpoint": "LogD",
            "unit": "log10",
        }
        for i in range(64)
    ]


def test_separate_confirmation_panels(records):
    tasks = task_set(records, "train_dev", 4261)
    first = [tasks[i] for i in champion.ORDER]
    second = champion._confirmation_tasks(records, first, 4261)
    for role in champion.FAMILIES:

        def groups(panel, role=role):
            return {t.group_id for t in panel if t.verifier_spec["family"] == role}

        assert len(groups(first)) == len(groups(second)) == 8
        assert not groups(first) & groups(second)


def test_selector_rejects_changes_before_dispatch(records):
    task = task_set(records, "train_dev", 4261)[0]
    altered = task.model_copy(update={"prompt": task.prompt + "\nHint: ..."})
    with pytest.raises(ValueError):
        champion._measure("M0", lambda *_: pytest.fail("sent hint"), [altered], [0])


def test_id_conditioning_and_invalid_json(records):
    task = task_set(records, "train_dev", 4261)[4]
    truth = task.verifier_spec["expected"]
    rows = [
        [0, 0, False, False, False, 42, 30, dd.cell(task, dumps(answer))]
        for answer in (truth, dict(truth, record="zzz"), dict(truth, size=-1), {})
    ]
    stats = dd.summarize(rows)["structure"]["identity"]
    assert stats["errors"] == {"exact": 1, "id": 1, "size": 1, "json": 1}
    assert stats["given_id"]["size"] == {"correct": 1, "n": 2}
    assert stats["id_correct"] == 2


@pytest.mark.parametrize("better", [True, False])
def test_authoritative_family_confirmation_and_zero_tie(tmp_path, records, better):
    cfg = config()
    tasks = task_set(records, "train_dev", cfg["seed"])
    main = {t.task_id for t in tasks}
    confirmation = champion._confirmation_tasks(
        records, [tasks[i] for i in champion.ORDER], cfg["seed"]
    )
    permitted = {t.task_id: t for t in tasks + confirmation}
    key = digest("learner")

    @contextmanager
    def pin(keys):
        assert len(keys) <= 2
        yield

    seen = Counter()

    def ask(model, queries):
        results = []
        assert 0 < len(queries) <= 16
        for task, seed, extra in queries:
            assert extra == ""
            assert task == permitted[task.task_id]
            spec = task.verifier_spec
            passed = (
                model == key
                and spec["family"] != "structure"
                and (task.task_id in main or better)
            )
            seen[(task.task_id, model)] += 1
            results.append(
                {
                    "answer": dumps(spec["expected"]) if passed else "no",
                    "tokens": 12,
                    "truncated": False,
                }
            )
        return results

    for _ in range(45):
        if not champion.run_once(
            tmp_path, {"key": key, "step": 200}, records, cfg, ask, pin, enhanced=True
        ):
            break
    else:
        pytest.fail("could not finish contest")
    state = read_registry(tmp_path)
    outcome = state["last_family_decision"]
    assert len(outcome["comparisons"]) == 14
    assert outcome["metrics"]["measured"] == 64
    assert outcome["metrics"]["blind"]["ordering"]["n"] == 4
    assert outcome["comparisons"]["structure"]["status"] == "zero_tie"
    assert state["review_bank"]["structure"]["zero_tie"]
    assert state["review_bank"]["structure"]["mastery"] == 0
    assert resolve_specialist(state, "structure", "structure", "transcription") == "M0"
    assert resolve_specialist(state, "ranking", "ranking", "subset") == (
        key if better else "M0"
    )
    assert state["specialists"]["structure"] == key
    assert set(state["pins"]) == {"M0", key}
    assert "confirm_scores" not in state
    assert not {"controls", "last_ablation", "baseline_ablation"} & state.keys()
    assert not list((tmp_path / "development").glob("*ablation*"))
    assert outcome["wait_seconds"] >= 0
    assert (
        read(tmp_path / "development" / "last_family_decision-000000000200.json")
        == outcome
    )
    assert max(seen.values()) == 1
    raw = (tmp_path / "registry.json").read_text()
    for phrase in ("source-", "smiles", "C1CCCCC1", "verifier_spec"):
        assert phrase not in raw


def test_migration_preserves_legacy_probe_and_completes_weak_candidate(
    tmp_path, records
):
    cfg = config()
    key = digest(43)
    latest = {"key": key, "step": 43}

    @contextmanager
    def pin(keys):
        yield

    def ask(model, queries):
        return [
            {
                "answer": dumps(t.verifier_spec["expected"]) if model == "M0" else "{}",
                "tokens": 12,
                "truncated": False,
            }
            for t, _, _ in queries
        ]

    assert champion.run_once(tmp_path, latest, records, cfg, ask, pin)
    path = tmp_path / "registry.json"
    legacy = read(path)
    legacy["scores"]["M0"] = {i: v[:7] for i, v in legacy["scores"]["M0"].items()}
    write(path, legacy)
    for _ in range(25):
        if not champion.run_once(
            tmp_path, latest, records, cfg, ask, pin, enhanced=True
        ):
            break
    state = read_registry(tmp_path)
    assert state["last_family_decision"]["metrics"]["measured"] == 64
    assert state["last_decision"]["status"] == "retained"
    assert state["pins"] == ["M0"]
    assert state["stage"] == "idle"

    # A previous release could stop with an optional image probe queued after
    # the comparison was complete. A restart must only retire this work.
    historical = {"key": "M0", "step": 0, "controls": {"identity": {}}}
    legacy = read(path)
    legacy.update(
        stage="ablation",
        controls=[{"key": key, "step": 43}],
        pins=["M0", key],
        last_ablation=historical,
    )
    write(path, legacy)
    progress = tmp_path / "selection-progress.json"
    write(progress, {"stage": "ablation", "key": key})

    def unexpected(*args):
        pytest.fail("resumed a retired image probe")

    for _ in range(2):
        assert not champion.run_once(
            tmp_path, latest, records, cfg, unexpected, pin, enhanced=True
        )
    resumed = read(path)
    assert resumed["stage"] == "idle" and resumed["pins"] == ["M0"]
    assert resumed["last_ablation"] == historical
    assert resumed["scores"] == legacy["scores"]
    assert resumed["last_decision"] == state["last_decision"]
    assert "controls" not in resumed and not progress.exists()
