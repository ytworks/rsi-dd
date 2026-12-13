"""Offline tests of the local task contract on artificial records only."""

from __future__ import annotations

import base64
import hashlib
import io
import itertools
import json
import sqlite3
from contextlib import closing
from importlib import import_module

import pytest

from rsi.medchem.common import SKILLS, VERSION, config, digest, dumps, read, sha

pytest.importorskip("rdkit")
Image = pytest.importorskip("PIL.Image")
data = import_module("rsi.medchem.data")
tasks = import_module("rsi.medchem.tasks")


def structures(n=6):
    """One artificial series per ring size. Numbers below are arbitrary test labels."""
    ring = "C1" + "C" * (n - 1) + "1"
    return ["C" * i + ring for i in range(4)]


def example(n=6):
    rows = [
        ("example", 1, "LogD", "", s, v)
        for s, v in zip(structures(n), [0, -1, 1, 2], strict=True)
    ]
    return next(data.cases(rows))


def score(spec, response, **kwargs):
    return tasks.MedChemScorer().score(spec, dumps(response), attempt_id="a", **kwargs)


@pytest.mark.parametrize(
    "skill,variant,difficulty", list(itertools.product(SKILLS, [0, 1], [0, 2]))
)
def test_generated_answer_contract_roundtrips(skill, variant, difficulty):
    task = tasks.MedChemFamily().make(
        example(), skill, 43, variant=variant, difficulty=difficulty
    )
    spec = task.verifier_spec
    verdict = score(spec, spec["expected"])
    assert verdict.passed and verdict.credit == 1.0 and not verdict.flags
    assert verdict.component_scores == {k: 1.0 for k in spec["skills"]}
    assert verdict.evidence_hash == digest(spec) and verdict.verifier_version == VERSION
    assert verdict.attempt_id == "a" and verdict.verifier_id == "medchem"
    assert set(spec["skills"]) == ({skill, "structure"} if difficulty >= 2 else {skill})
    assert score(spec, {**spec["expected"], "extra": 1}).credit == 0
    assert score(spec, spec["expected"], tool_calls=("forbidden",)).credit == 0
    if skill == "prediction":
        assert len(spec["labels"]) == 1
        assert f" {spec['labels'][0]} = " not in task.prompt


@pytest.mark.parametrize(
    "answer",
    [
        "[]",
        "null",
        "{}",
        '{"value":1,"value":1,"unit":"u"}',
        '{"unit":"u","value":NaN}',
        '{"value":1e999,"unit":"u"}',
        '{"value":"1","unit":"u"}',
        '{"value":true,"unit":"u"}',
        '{"value":1,"unit":"u"} trailing',
    ],
)
def test_invalid_prediction_completions_never_score(answer):
    spec = {
        "skills": ["prediction"],
        "expected": {"value": 1, "unit": "u"},
        "log": False,
    }
    v = tasks.MedChemScorer().score(spec, answer)
    assert not v.passed and v.credit == 0 and "prediction" in v.flags


def test_reconstruction_preserves_stereochemistry_and_isotopes():
    spec = {"skills": ["structure"], "expected": {"smiles": "F[C@H](Cl)[13CH3]"}}
    assert score(spec, {"smiles": "[13CH3][C@@H](Cl)F"}).passed
    for wrong in (
        "F[C@@H](Cl)[13CH3]",
        "F[C@H](Cl)C",
        "FC(Cl)C",
        "C label",
        "not-a-structure",
    ):
        assert score(spec, {"smiles": wrong}).credit == 0


def test_requested_compound_is_kept_even_when_subsampling_the_case():
    family = tasks.MedChemFamily()
    case = example()
    case["compounds"].extend(example(7)["compounds"])
    for c in case["compounds"]:
        task = family.make(
            case, "structure", 21, difficulty=0, target_smiles=c["smiles"]
        )
        assert task.verifier_spec["draw"] == [c["smiles"]]
        assert task.verifier_spec["expected"] == {"smiles": c["smiles"]}
    with pytest.raises(ValueError, match="target"):
        family.make(case, "structure", 21, target_smiles="unknown")
    with pytest.raises(ValueError, match="skill"):
        family.make(case, "unknown", 21)


def test_prediction_numeric_and_boolean_scores():
    spec = {
        "skills": ["prediction"],
        "expected": {"value": 2, "unit": "u"},
        "log": False,
    }
    for p, credit in [(1, 0.5), (4, 0.5), (-1, 0), (0, 0)]:
        assert score(spec, {"value": p, "unit": "u"}).credit == credit
    assert score(spec, {"value": 2, "unit": "other"}).credit == 0
    assert score(
        dict(spec, log=True), {"value": 1, "unit": "u"}
    ).credit == pytest.approx(0.1)
    spec["expected"] = {"above": True}
    assert score(spec, {"above": 1}).credit == 0
    assert score(spec, {"above": True}).passed


def test_evidence_direction_magnitude_and_component_credit():
    spec = (
        tasks.MedChemFamily()
        .make(example(), "rationale", 31, difficulty=2)
        .verifier_spec
    )
    answer = spec["expected"]
    assert score(spec, dict(answer, evidence=answer["evidence"][::-1])).passed
    for key, wrong in [
        ("direction", "equal"),
        ("evidence", ["X", "Y"]),
        ("unit", "wrong"),
    ]:
        v = score(spec, {**answer, key: wrong})
        assert v.component_scores == {"rationale": 0.0, "structure": 1.0}
        assert not v.passed and v.credit == 0.5
    v = score(spec, dict(answer, difference=answer["difference"] + 1))
    assert (
        v.component_scores == {"rationale": 0.5, "structure": 1.0} and v.credit == 0.75
    )


def test_rank_concordance_and_threshold_jaccard():
    spec = {
        "skills": ["ranking"],
        "labels": list("ABC"),
        "values": {"A": 3, "B": 2, "C": 1},
        "expected": {"order": list("ABC")},
    }
    for order, credit in [
        (list("CBA"), 0),
        (list("ACB"), 2 / 3),
        ([list("ABC")], 0.5),
        (list("AB"), 0),
        (list("ABCX"), 0),
        (list("ABCA"), 0),
        (["A", [], "B", "C"], 0),
    ]:
        assert score(spec, {"order": order}).credit == pytest.approx(credit)
    spec["expected"] = {"selected": list("AB")}
    for selected, credit in [
        (list("BC"), 1 / 3),
        (list("BA"), 1),
        (list("AA"), 0),
        (list("ABX"), 0),
    ]:
        assert score(spec, {"selected": selected}).credit == pytest.approx(credit)
    spec["expected"] = {"selected": []}
    assert score(spec, {"selected": []}).passed


def test_generated_rank_groups_ties_and_accepts_permutations_within_each_tie():
    case = example()
    case["compounds"][0]["value"] = case["compounds"][1]["value"]
    spec = tasks.MedChemFamily().make(case, "ranking", 1, difficulty=0).verifier_spec
    first, second, tied = spec["expected"]["order"]
    assert len(tied) == 2 and spec["values"][tied[0]] == spec["values"][tied[1]]
    assert score(spec, {"order": [first, second, tied[::-1]]}).passed
    # The pairwise rubric ignores true ties when other pairs are informative.
    assert score(spec, {"order": [first, second, *tied]}).passed
    for c in case["compounds"]:
        c["value"] = 1
    uniform = tasks.MedChemFamily().make(case, "ranking", 1, difficulty=1).verifier_spec
    assert uniform["expected"] == {"order": [uniform["labels"]]}
    assert score(uniform, uniform["expected"]).passed
    assert score(uniform, {"order": uniform["labels"]}).credit == 0


def test_images_are_bound_to_order_and_transport_contains_only_the_supplied_prompt_and_png():
    family = tasks.MedChemFamily()
    task = family.make(example(), "ranking", 55, role="sealed")
    assert family.make(example(), "ranking", 55, role="sealed") == task
    assert family.make(example(), "ranking", 55, role="train").task_id != task.task_id
    assert task.verifier_spec["style"] == 3
    (msg,) = tasks.messages(task, "\nAnswer now")
    assert msg["role"] == "user"
    text, *parts = msg["content"]
    assert text == {"type": "text", "text": task.prompt + "\nAnswer now"}
    assert len(parts) == len(task.image_refs) == 4
    for part, expected in zip(parts, task.image_refs, strict=True):
        prefix, encoded = part["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64" and part["type"] == "image_url"
        raw = base64.b64decode(encoded, validate=True)
        assert hashlib.sha256(raw).hexdigest() == expected
        with Image.open(io.BytesIO(raw)) as image:
            assert image.format == "PNG" and image.size == (400, 320)
            assert (
                image.mode == "RGB"
                and not image.info
                and image.getextrema()[0][0] < 255
            )
    swapped = task.model_copy(update={"image_refs": tuple(reversed(task.image_refs))})
    with pytest.raises(ValueError, match="image content/order"):
        tasks.messages(swapped)
    with pytest.raises(ValueError, match="invalid structure"):
        tasks.draw("invalid", 1)


def test_case_filters_and_conflicting_identifiers():
    batch = [
        ("d", 1, "Solubility", "u", smi, value) for smi, value in enumerate_strings()
    ]
    assert len(list(data.cases(batch))) == 1
    # Canonically equivalent first record with incompatible reading drops that identity altogether.
    assert not list(data.cases(batch + [("d", 1, "Solubility", "u", "C2CCCCC2", 90)]))
    for raw in (None, "bad", -1, 0, "inf", "nan"):
        assert not list(data.cases([(*batch[0][:-1], raw), *batch[1:]]))
    for bad in ("CCCCCCC", "CCC", "C1CCCCC1.C", "invalid"):
        assert data.molecule(bad) is None
    assert not list(data.cases([(d, a, e, "", s, v) for d, a, e, _, s, v in batch]))
    assert not list(
        data.cases([(d, a, "unsupported", u, s, v) for d, a, _, u, s, v in batch])
    )
    for column in range(4):
        row = list(batch[0])
        row[column] = ("other", 2, "LogD", "other")[column]
        assert not list(data.cases([tuple(row), *batch[1:]]))


def enumerate_strings(n=6):
    return zip(structures(n), [1, 2, 3, 4], strict=True)


@pytest.fixture
def cfg():
    base = config()
    return dict(base, min_train=2, sizes=dict.fromkeys(base["sizes"], 1))


def test_split_excludes_document_identity_and_scaffold_collisions(cfg):
    cases = [dict(example(n), group=str(n)) for n in range(6, 15)]
    duplicate = dict(cases[0], assay=3, compounds=example(15)["compounds"])
    mirrored = dict(cases[1], group="mirror")
    bridge = dict(
        cases[2],
        group="bridge",
        compounds=cases[2]["compounds"] + cases[3]["compounds"],
    )
    records = [*cases, duplicate, mirrored, bridge]
    builder = data.MedChemDatasetBuilder(cfg)
    splits = builder.split(records)
    assert splits == builder.split(reversed(records))
    reversed_sizes = dict(reversed(cfg["sizes"].items()))
    assert splits == data.MedChemDatasetBuilder(dict(cfg, sizes=reversed_sizes)).split(
        records
    )
    seen = set()
    for role, group in splits.items():
        assert len(group) >= (cfg["min_train"] if role == "train" else 1)
        for case in group:
            assert data.keys(case).isdisjoint(seen)
            seen.update(data.keys(case))
    with pytest.raises(ValueError, match="insufficient"):
        builder.split(cases[:3])


def database(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE docs (doc_id INTEGER PRIMARY KEY, doi TEXT, journal TEXT);
            CREATE TABLE assays (assay_id INTEGER PRIMARY KEY, doc_id INTEGER, assay_type TEXT);
            CREATE TABLE compound_structures (molregno INTEGER PRIMARY KEY, canonical_smiles TEXT);
            CREATE TABLE activities (assay_id INTEGER, molregno INTEGER, standard_type TEXT,
                standard_units TEXT, standard_relation TEXT, standard_value REAL, data_validity_comment TEXT,
                potential_duplicate INTEGER);
        """)
        for i in range(18):
            doi = None if i == 0 else f"  EXAMPLE/{min(i, 8)} "
            db.execute(
                "INSERT INTO docs VALUES (?,?,?)",
                (i, doi, None if i == 10 else "synthetic"),
            )
            db.execute(
                "INSERT INTO assays VALUES (?,?,?)",
                (i, i, "X" if i == 11 else ("A" if i % 2 else "P")),
            )
            for j, (s, v) in enumerate(enumerate_strings(6 + i)):
                idx = i * 10 + j
                db.execute(
                    "INSERT INTO compound_structures VALUES (?,?)",
                    (idx, None if i == 17 else s),
                )
                db.execute(
                    "INSERT INTO activities VALUES (?,?,?,?,?,?,?,?)",
                    (
                        i,
                        idx,
                        "unknown" if i == 12 else "LogD",
                        None,
                        "<" if i == 13 else "=",
                        None if i == 14 else v,
                        "invalid" if i == 15 else None,
                        int(i == 16),
                    ),
                )


def test_readonly_sqlite_filters_and_split_manifest_integrity(cfg, tmp_path):
    db = tmp_path / "example db.sqlite"
    database(db)
    initial = sha(db)
    with closing(sqlite3.connect(db)) as conn:
        cases = list(data.cases(conn.execute(data.QUERY, data.ENDPOINTS)))
    assert len(cases) == 10 and {case["assay"] for case in cases} == set(range(10))
    assert {case["group"] for case in cases} == {
        digest("doc:0"),
        *(digest(f"example/{i}") for i in range(1, 9)),
    }
    out = tmp_path / "out"
    builder = data.MedChemDatasetBuilder(cfg)
    manifest = builder.build(db, out)
    assert manifest == builder.build(db, tmp_path / "repeat")
    assert (
        manifest
        == read(out / "public/manifest.json")
        == read(out / "private/manifest.json")
    )
    assert manifest["benchmark"] == VERSION and manifest["source"] == sha(db) == initial
    assert manifest["counts"] == {**cfg["sizes"], "train": 3}
    assert manifest["train_endpoints"] == {"LogD": 3}
    for role, count in manifest["counts"].items():
        public = role in {"train", "train_dev", "meta_dev"}
        d = out / ("public" if public else "private")
        assert not (
            out / ("private" if public else "public") / f"{role}.jsonl"
        ).exists()
        assert len(data.load(d, role, cfg)) == count
        assert sha(d / f"{role}.jsonl") == manifest["files"][role]
    with pytest.raises(ValueError, match="hash mismatch"):
        data.load(out / "public", "train", dict(cfg, seed=0))
    (out / "public" / "manifest.json").write_text(
        dumps(dict(manifest, benchmark="obsolete"))
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        data.load(out / "public", "train", cfg)
    (out / "private" / "gate.jsonl").write_text(json.dumps({"changed": True}))
    with pytest.raises(ValueError, match="hash mismatch"):
        data.load(out / "private", "gate", cfg)
    missing = tmp_path / "missing"
    with pytest.raises(sqlite3.OperationalError):
        builder.build(missing, out)
    assert not missing.exists()


def test_partial_drawings_require_reassembly_and_structural_support():
    parts = tasks.split_drawing("CCCCc1ccccc1")
    assert len(parts) == 2 and all("[1*]" in piece for piece in parts)
    case = example()
    t = tasks.MedChemFamily().make(
        case, "structure", 12, target_smiles=case["compounds"][-1]["smiles"], variant=1
    )
    assert len(t.image_refs) == 2 and "single bond" in t.prompt
    assert all(draw for draw in tasks.images(t))
    spec = tasks.MedChemFamily().make(case, "rationale", 12, variant=1).verifier_spec
    a = spec["expected"]
    assert score(spec, a).passed
    assert score(spec, {**a, "structural_delta": {}}).credit == 0.5
    assert (
        score(
            spec, {**a, "structural_delta": dict(a["structural_delta"], oxygens=False)}
        ).credit
        == 0.5
    )
