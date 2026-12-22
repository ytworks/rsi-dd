"""Importing a domain's data (rsi/domain/data.py, docs/DOMAINS.md): grouped splits that revisions, notation
variants, exact Japanese copies, one case and synthesised siblings never cross; the time cut-off; the
training side holding no protected text, answer, tool history or canary; the evaluation package reaching
the eval box through the admin import (and a --private benchmark too, rsi/eval/isolation.py); the data
version pinned for a resume. No model, no GPU."""
import hashlib
import io
import json
import shutil
from pathlib import Path

import pytest
import yaml

from rsi import cli
from rsi.domain import data
from rsi.domain.profile import (
    EVAL_ROLES,
    TRAIN_SIDE_ROLES,
    DomainError,
    DomainProfile,
    load_profile,
)
from rsi.eval import isolation as iso
from rsi.eval.benchmarks import dedup, plugins
from rsi.eval.benchmarks.base import sha256_file

REPO = Path(__file__).resolve().parents[2]


def role_map(manifest) -> dict[str, str]:
    return json.loads((manifest.dir / "assignment.json").read_text())


def role(manifest, key: str) -> str | None:
    return role_map(manifest).get(hashlib.sha256(key.encode()).hexdigest()[:16])


def imported(tmp_path, pid, **kw):
    profile = load_profile(pid)
    return profile, data.import_domain(profile, tmp_path / "data", **kw)


def make_profile(tmp_path: Path, sources: list[dict], files: dict[str, list[dict]], **extra) -> DomainProfile:
    """A small profile of documents and benchmark items under tmp_path/prof/."""
    d = tmp_path / "prof" / "t"
    (d / "data").mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        (d / "data" / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                       encoding="utf-8")
    body = {"id": "t", "version": 1, "title": "t", "purpose": "p", "language": "ja", "skills": [{"id": "s"}],
            "sources": sources, "splits": {"train": 0.5, "gate": 0.3, "sealed": 0.2},
            "families": {"doc_qa": 1.0}, "scorer": "doc_grounded", **extra}
    path = tmp_path / "prof" / "t.yaml"
    path.write_text(yaml.safe_dump(body, allow_unicode=True), encoding="utf-8")
    return load_profile(path)


def doc_source(sid="docs", **kw) -> dict:
    return {"id": sid, "kind": "document", "path": f"data/{sid}.jsonl", "version": "1", "license": "test",
            "trainable": True, "roles": ["train", "gate", "sealed"], **kw}


def bench_source(sid="qa", **kw) -> dict:
    return {"id": sid, "kind": "benchmark", "path": f"data/{sid}.jsonl", "version": "1", "license": "test",
            "trainable": False, "roles": ["gate", "sealed"], **kw}


# --- one core, two domains ------------------------------------------------------------------------

def test_two_profiles_give_different_material_splits_and_contracts(tmp_path):
    ja, mja = imported(tmp_path, "ja_procedures")
    st, mst = imported(tmp_path, "struct_convert")
    assert mja.data_version != mst.data_version
    assert mja.dir == tmp_path / "data" / "domains" / "ja_procedures" / mja.data_version
    tja, tst = data.materials(ja, mja), data.materials(st, mst)
    assert tja and tst
    assert {m.kind for m in tja} == {"document"} and all(m.text for m in tja)
    assert {m.kind for m in tst} >= {"table", "tool_spec"} and all(m.rows or m.template for m in tst)
    assert all(m.meta["role"] == "train" for m in tja + tst)
    assert {s for m in tja for s in m.skill_ids} <= set(ja.skill_ids())
    assert {s for m in tst for s in m.skill_ids} <= set(st.skill_ids())
    # provenance per source and per role
    srcs = {s["id"]: s for s in mja.data["sources"]}
    assert srcs["faq_eval"]["license"] == "合成データ（評価専用）" and srcs["manual"]["version"] == "2026-11"
    assert all(f["sha256"] for s in srcs.values() for f in s["files"])
    assert mja.data["roles"]["gate"]["where"] == "eval_package" and mja.data["roles"]["train"]["where"] == "training_side"
    assert {s["id"] for s in mja.data["roles"]["train"]["sources"]} == {"manual"}
    assert "faq_eval" not in {s["id"] for r in TRAIN_SIDE_ROLES for s in mja.data["roles"][r]["sources"]}
    assert mst.counts["shared"]["items"] == 4  # tool specs: no answers, on both sides


def test_reimporting_the_same_data_gives_the_same_version(tmp_path):
    ja, m1 = imported(tmp_path, "ja_procedures")
    m2 = data.import_domain(ja, tmp_path / "data")
    assert m1.data_version == m2.data_version and m1.data == m2.data
    assert data.current_data_version("ja_procedures", tmp_path / "data") == m1.data_version


# --- groups never cross splits ----------------------------------------------------------------------

def test_revisions_variants_copies_and_the_same_case_share_a_split_in_the_examples(tmp_path):
    _, mja = imported(tmp_path, "ja_procedures")
    same = [("manual/proc-001-r1", "manual/proc-001-r2", "faq_eval/q01", "faq_eval/q02"),  # revisions + their questions
            ("manual/proc-002", "manual/proc-102"),  # notation variants (申し込み/申込み, 全角数字, 下さい ...)
            ("manual/proc-003", "manual/proc-103"),  # an exact copy with other line breaks and spaces
            ("manual/proc-005", "faq_eval/q03"), ("manual/proc-010", "faq_eval/q04"), ("manual/proc-006", "faq_eval/q05")]
    for keys in same:
        roles = {role(mja, k) for k in keys}
        assert len(roles) == 1 and None not in roles, (keys, roles)
    for k in ("manual/proc-001-r2", "manual/proc-005", "manual/proc-006", "manual/proc-010"):  # asked about in the gate
        assert role(mja, k) in EVAL_ROLES
    assert role(mja, "manual/proc-012") in EVAL_ROLES  # published after time_cutoff
    assert role(mja, "manual/proc-013") in EVAL_ROLES  # carries the canary of faq_eval
    assert mja.data["grouping"]["merged"]["exact_copy"] >= 1 and mja.data["grouping"]["merged"]["near_duplicate"] >= 1

    _, mst = imported(tmp_path, "struct_convert")
    for keys in [("records/T02", "records/T02-resubmitted"), ("records/T04", "eval_cases/e03"),
                 ("templates/map-basic-a", "templates/map-basic-b"), ("templates/norm-date-a", "templates/norm-date-b"),
                 ("templates/proc-store-a", "templates/proc-store-b")]:
        roles = {role(mst, k) for k in keys}
        assert len(roles) == 1 and None not in roles, (keys, roles)
    assert role(mst, "records/T04") in EVAL_ROLES  # the same case as an evaluation item


JA = ("配送予定日を変更するには、注文履歴の画面で対象の注文を選び、「配送日の変更」を押してください。"
      "変更は発送の2日前まで申し込みできます。お問い合わせはサポート窓口までお願いします。")
JA_VARIANT = ("配送予定日を変更するには、注文履歴の画面で対象の注文を選び、｢配送日の変更｣を押して下さい。"
              "変更は発送の２日前まで申込みできます。お問合せはサポート窓口までお願いします。")
JA_COPY = JA.replace("。", "。\n　")  # the same text with other line breaks and full-width spaces
_POOL = ("山川田中村林森海空雨雪風花鳥魚犬猫牛馬羊車船橋駅港町市県国家店校院館園門窓机椅本紙筆墨色音声光影形線点"
         "春夏秋冬朝昼夜東西南北左右上下前後内外高低長短新古早遅強弱多少明暗赤青白黒金銀銅鉄石玉竹松梅桜菊")


def _unrelated(i: int) -> str:
    """Texts that share no passage: 60 characters drawn by a seed (documents on unrelated subjects)."""
    import random

    rng = random.Random(i)
    return "".join(rng.choice(_POOL) for _ in range(60)) + "。"


OTHER = [_unrelated(i) for i in range(40)]


def test_without_group_keys_variants_and_exact_japanese_copies_still_share_a_split(tmp_path):
    rows = [{"id": "orig", "text": JA}, {"id": "variant", "text": JA_VARIANT}] + \
           [{"id": f"o{i}", "text": t} for i, t in enumerate(OTHER)]
    p = make_profile(tmp_path, [doc_source(), doc_source("mirror")],
                     {"docs.jsonl": rows, "mirror.jsonl": [{"id": "copy", "text": JA_COPY}]})
    m = data.import_domain(p, tmp_path / "data")
    roles = {role(m, k) for k in ("docs/orig", "docs/variant", "mirror/copy")}
    assert len(roles) == 1 and None not in roles
    others = {role(m, f"docs/o{i}") for i in range(40)}
    assert len(others) > 1  # unrelated documents are not merged into one group
    assert m.data["grouping"]["largest_group"] == 3


def test_synthetic_siblings_follow_their_template_family(tmp_path):
    rows = [{"id": f"{fam}-{k}", "family": fam, "template": {"instruction": f"雛形{fam}の兄弟{k}。値{k * 7}を使う。"}}
            for fam in ("a", "b", "c", "d", "e", "f") for k in range(4)]
    src = {"id": "tpl", "kind": "task_template", "path": "data/tpl.jsonl", "version": "1", "license": "test",
           "trainable": True, "roles": ["train", "gate", "sealed"], "group_by": ["family"]}
    m = data.import_domain(make_profile(tmp_path, [src], {"tpl.jsonl": rows}), tmp_path / "data")
    for fam in "abcdef":
        assert len({role(m, f"tpl/{fam}-{k}") for k in range(4)}) == 1


def test_items_after_the_time_cutoff_are_only_gate_or_sealed(tmp_path):
    rows = [{"id": f"d{i}", "text": t, "published_at": f"2026-{1 + i % 12:02d}-15"} for i, t in enumerate(OTHER)]
    src = doc_source(time_field="published_at", roles=["train", "steer", "gate", "sealed"])
    p = make_profile(tmp_path, [src], {"docs.jsonl": rows},
                     splits={"train": 0.7, "steer": 0.1, "gate": 0.1, "sealed": 0.1, "time_cutoff": "2026-06-30"})
    m = data.import_domain(p, tmp_path / "data")
    for i in range(40):
        r = role(m, f"docs/d{i}")
        if 1 + i % 12 > 6:
            assert r in EVAL_ROLES
    assert {role(m, f"docs/d{i}") for i in range(40) if 1 + i % 12 <= 6} & {"train", "steer"}


# --- the training side holds nothing protected ------------------------------------------------------

def protected_of(directory: Path, profile) -> list[str]:
    """Everything of the evaluation package that must never reach the training side, normalised."""
    out = set()
    for role in EVAL_ROLES:
        for m in data.package_items(directory, role):
            for v in (m.text, *(([json.dumps(r, ensure_ascii=False) for r in m.rows]) if m.rows else ()),
                      m.answer, *(m.meta.get("verifier") or {}).values()):
                if v is not None:
                    n = dedup.normalize(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True))
                    if len(n) >= 16:
                        out.add(n)
    out.update(dedup.normalize(s.canary) for s in profile.sources if s.canary)
    return sorted(out)


@pytest.mark.parametrize("pid", ["ja_procedures", "struct_convert"])
def test_no_protected_text_answer_tool_history_or_canary_on_the_training_side(tmp_path, pid):
    profile, m = imported(tmp_path, pid)
    box = tmp_path / "data" / data.LOCAL_EVAL_DIR / pid / m.data_version
    protected = protected_of(box, profile)
    assert any("tool_history" in json.dumps(x.meta.get("verifier", {})) for r in EVAL_ROLES
               for x in data.package_items(box, r)) or pid == "ja_procedures"
    canaries = [s.canary for s in profile.sources if s.canary]
    assert canaries and protected
    # every file of the training side, raw and normalised
    for f in sorted(m.dir.iterdir()):
        raw = f.read_bytes()
        for c in canaries:
            assert c.encode() not in raw, f
        text = dedup.normalize(raw.decode("utf-8", errors="ignore"))
        for p in protected:
            assert p not in text, (f.name, p[:30])
    # every material any training-side reader gets
    for r in TRAIN_SIDE_ROLES:
        for mat in data.materials(profile, m, r):
            blob = dedup.normalize(json.dumps(mat.to_json(), ensure_ascii=False, sort_keys=True))
            assert not any(p in blob for p in protected), (r, mat.id)
    for r in EVAL_ROLES:
        with pytest.raises(data.RoleViolation):
            data.materials(profile, m, r)
    # the package itself holds them: answers, tool histories (struct_convert) and canaries are in the box only
    assert all(json.loads(line).get("answer") is not None for line in (box / "gate.jsonl").read_text().splitlines()
               if json.loads(line)["kind"] == "benchmark")


def test_a_training_document_that_quotes_a_protected_answer_is_dropped(tmp_path):
    answer = "申請は発送予定日の二日前までに窓口で受け付ける。"
    docs = [{"id": f"o{i}", "text": t} for i, t in enumerate(OTHER)] + \
           [{"id": "leaky", "text": "社内向けの覚え書き。" + answer + "以上。"}]
    qa = [{"id": f"q{i}", "question": f"手続き{i}番の受付時間は。", "answer": answer if i == 0 else f"{i}時"}
          for i in range(3)]
    p = make_profile(tmp_path, [doc_source(roles=["train"]), bench_source()], {"docs.jsonl": docs, "qa.jsonl": qa})
    m = data.import_domain(p, tmp_path / "data")  # nothing groups "leaky" with q0: only the scan finds it
    assert m.data["dropped"].get("carries_protected_content") == 1
    assert role(m, "docs/leaky") is None
    assert "docs/leaky" not in {x.id for r in TRAIN_SIDE_ROLES for x in data.materials(p, m, r)}


def test_text_carrying_a_canary_never_trains(tmp_path):
    canary = "CANARY-test-0123456789"
    docs = [{"id": f"o{i}", "text": t} for i, t in enumerate(OTHER)] + \
           [{"id": "marked", "text": f"評価用の写し。{canary}。この文書は学習に使ってはならない。"}]
    p = make_profile(tmp_path, [doc_source(), bench_source(canary=canary)],
                     {"docs.jsonl": docs, "qa.jsonl": [{"id": "q", "question": "質問です。", "answer": "答え"}]})
    m = data.import_domain(p, tmp_path / "data")
    assert role(m, "docs/marked") in EVAL_ROLES


def test_the_exclusion_index_blocks_evaluation_items_and_canaries_only(tmp_path):
    profile, m = imported(tmp_path, "ja_procedures")
    ex = data.exclusion_index(m)
    assert ex.blocks("経費精算は、支出した日から何日以内に申請する必要がありますか。")  # a gate / sealed question
    assert ex.blocks("参考: RSI-CANARY-ja_procedures-7f3a9c2e")
    train = data.materials(profile, m, "train")
    assert train and not any(ex.blocks(x.text) for x in train)
    raw = (m.dir / "exclusion.idx").read_bytes() + (m.dir / "exclusion.json").read_bytes()
    assert "経費精算".encode() not in raw and b"RSI-CANARY" not in raw  # hashes only


def test_hidden_answers_and_nested_evidence_are_filtered_after_generation(tmp_path):
    answer, evidence = "unique-secret-answer-123456", "evidence-only-text-987654"
    qa = [{"id": "q", "question": "What is the code?", "answer": {"value": answer},
           "evidence": {"span": evidence}}, {"id": "short", "question": "OK?", "answer": "はい"}]
    p = make_profile(tmp_path, [doc_source(roles=["train"]), bench_source()],
                     {"docs.jsonl": [{"id": "doc", "text": JA}], "qa.jsonl": qa})
    m = data.import_domain(p, tmp_path / "data")
    ex = data.exclusion_index(m)
    for secret in (answer, evidence):
        assert ex.blocks(f"prompt\nassistant: {secret.upper()} confirmed.")
        assert all(secret.encode() not in path.read_bytes() for path in m.dir.iterdir())
    assert not ex.blocks("はい")
    assert not ex.blocks("回答: はい")


def test_protect_steer_keeps_steer_text_off_the_training_side(tmp_path):
    rows = [{"id": f"o{i}", "text": t} for i, t in enumerate(OTHER)]
    p = make_profile(tmp_path, [doc_source(roles=["train", "steer", "gate", "sealed"])], {"docs.jsonl": rows},
                     splits={"train": 0.4, "steer": 0.3, "gate": 0.2, "sealed": 0.1}, protect_steer=True)
    m = data.import_domain(p, tmp_path / "data")
    assert m.counts["steer"]["items"] > 0 and not (m.dir / "steer.jsonl").exists()
    assert m.data["eval_package"]["roles"] == [*EVAL_ROLES, "steer"]
    with pytest.raises(data.RoleViolation, match="protect_steer"):
        data.materials(p, m, "steer")


# --- the data version on resume and on re-import ---------------------------------------------------

def test_a_data_change_is_a_new_version_and_a_resume_detects_it(tmp_path):
    src = tmp_path / "ja_procedures"
    shutil.copytree(REPO / "configs" / "domains" / "ja_procedures", src)
    shutil.copy(REPO / "configs" / "domains" / "ja_procedures.yaml", tmp_path / "ja_procedures.yaml")
    profile = load_profile(tmp_path / "ja_procedures.yaml")
    m1 = data.import_domain(profile, tmp_path / "data")
    gen = tmp_path / "data" / "orchestrator" / "gen_0003"
    pin = data.run_pin(profile, tmp_path / "data")
    assert pin["data_version"] == m1.data_version
    assert data.pin_generation(gen, pin) == pin
    assert data.pin_generation(gen, data.run_pin(profile, tmp_path / "data")) == pin  # resume, same data: fine
    manual = src / "data" / "manual.jsonl"
    manual.write_text(manual.read_text(encoding="utf-8").replace("最長14日間", "最長10日間"), encoding="utf-8")
    m2 = data.import_domain(profile, tmp_path / "data")
    assert m2.data_version != m1.data_version and (m1.dir / "manifest.json").is_file()  # the old version stays
    with pytest.raises(data.DataVersionChanged, match=f"{m1.data_version}.*{m2.data_version}"):
        data.pin_generation(gen, data.run_pin(profile, tmp_path / "data"))
    assert data.pin_generation(gen, data.run_pin(profile, tmp_path / "data"), allow_change=True) == pin


def test_the_run_config_pins_the_data_version_and_refuses_a_resume_after_a_reimport(tmp_path, monkeypatch, capsys):
    from rsi.orchestrator.config import ConfigError, load_config

    src = tmp_path / "prof"
    shutil.copytree(REPO / "configs" / "domains" / "struct_convert", src / "struct_convert")
    shutil.copy(REPO / "configs" / "domains" / "struct_convert.yaml", src / "struct_convert.yaml")
    base = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))
    base |= {"strategy": str(REPO / "configs" / "strategy" / "default.yaml"), "data_root": str(tmp_path / "data"),
             "stage_set": "fake", "domain": str(src / "struct_convert.yaml")}
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(base, allow_unicode=True), encoding="utf-8")
    try:
        cfg, _ = load_config(config)
    except ConfigError as e:  # the scorers / families of the example are not registered in this process
        pytest.skip(f"struct_convert's implementations are not registered here: {e}")
    profile = cfg.domain_profile()
    data.import_domain(profile, tmp_path / "data")
    h1 = cfg.result_hash()
    gen = tmp_path / "data" / "orchestrator" / "gen_0000"
    data.pin_generation(gen, cfg.domain_pin())
    records = src / "struct_convert" / "data" / "records.jsonl"
    records.write_text(records.read_text(encoding="utf-8").replace("12,800円", "12,900円"), encoding="utf-8")
    data.import_domain(profile, tmp_path / "data")
    assert cfg.result_hash() != h1  # the generation manifest's pinned hash no longer matches: DriftError on resume
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "manifest.json").write_text("{}")  # a started generation (read_manifest only needs the file)
    monkeypatch.setattr(cli, "read_manifest", lambda root, g: object())
    assert cli.main(["--config", str(config), "resume", "--gen", "0"]) == cli.EXIT_ERROR
    assert "was started with domain struct_convert data version" in capsys.readouterr().err


def test_an_import_may_not_move_evaluation_items_into_training(tmp_path):
    docs = [{"id": "x", "doc_id": "X", "text": JA}]
    qa = [{"id": "q", "doc_id": "X", "question": "配送日の変更はいつまで。", "answer": "発送の2日前まで"}]
    sources = [doc_source(group_by=["doc_id"], roles=["train", "gate"]), bench_source(group_by=["doc_id"], roles=["gate"])]
    splits = {"train": 0.999999, "gate": 0.000001}
    p = make_profile(tmp_path, sources, {"docs.jsonl": docs, "qa.jsonl": qa}, splits=splits)
    m = data.import_domain(p, tmp_path / "data")
    assert role(m, "docs/x") == "gate"  # with its question
    (tmp_path / "prof" / "t" / "data" / "qa.jsonl").write_text(
        json.dumps({"id": "q2", "question": "別の質問。", "answer": "別"}, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(DomainError, match="would move 1 item"):
        data.import_domain(p, tmp_path / "data")
    assert role(data.import_domain(p, tmp_path / "data", force=True), "docs/x") == "train"


@pytest.mark.parametrize("body,group", [(JA_COPY, "Y"), (OTHER[1], "X")])
def test_renumbered_evaluation_source_cannot_return_after_a_gap(tmp_path, body, group):
    sources = [doc_source(group_by=["doc_id"], roles=["train", "gate"]),
               bench_source(group_by=["doc_id"], roles=["gate"])]
    def version(rid, document, doc_id, question_group):
        files = {"docs.jsonl": [{"id": rid, "doc_id": doc_id, "text": document}],
                 "qa.jsonl": [{"id": "q", "doc_id": question_group, "question": "Where?", "answer": "A"}]}
        return data.import_domain(make_profile(tmp_path, sources, files, splits={"train": 0.999999, "gate": 0.000001}),
                                  tmp_path / "data")

    assert role(version("old", JA, "X", "X"), "docs/old") == "gate"
    assert role(version("gap", OTHER[0], "Z", "Q"), "docs/gap") == "train"
    with pytest.raises(DomainError, match="would move 1 item"):
        version("new", body, group, "Q")


# --- the evaluation package into the eval box ---------------------------------------------------------

@pytest.fixture
def store(tmp_path):
    return iso.ProtectedStore(tmp_path / "evalbox", create=True)


def test_the_evaluation_package_goes_into_the_box_through_a_pipe(tmp_path, store):
    profile = load_profile("struct_convert")
    pipe = io.BytesIO()
    m = data.import_domain(profile, tmp_path / "data", eval_sink=data.TarEvalSink(pipe))
    assert m.data["eval_package"]["location"] == "box"
    assert not (tmp_path / "data" / data.LOCAL_EVAL_DIR).exists()  # nothing of it on disk outside the box
    # where the package went is not part of the data: a local import of the same data is the same version
    # (found on the real host: the box import and the local one gave two versions, and a run pinned to one
    # found no local package for the other)
    local = data.import_domain(profile, tmp_path / "data")
    assert local.data_version == m.data_version
    files = iso.read_package(io.BytesIO(pipe.getvalue()))
    out = iso.import_domain_package(store, files, expected=dict(m.data))
    assert out["data_version"] == m.data_version and not out["already_imported"]
    d = iso.domain_package_dir(store, "struct_convert", m.data_version)
    assert d is not None and (d / "gate.jsonl").stat().st_mode & 0o077 == 0
    gate = data.package_items(d, "gate")
    assert gate and any(x.answer is not None for x in gate)
    assert iso.import_domain_package(store, files, expected=dict(m.data))["already_imported"]
    tampered = dict(files, **{"gate.jsonl": files["gate.jsonl"] + b"{}\n"})
    with pytest.raises(iso.IsolationError, match="not the file"):
        iso.import_domain_package(store, tampered)
    other = {**dict(m.data), "data_version": "0" * 16}
    with pytest.raises(iso.IsolationError, match="training side's manifest"):
        iso.import_domain_package(store, files, expected=other)


def test_the_box_cli_reads_the_package_from_stdin(tmp_path, store, monkeypatch, capsys):
    profile = load_profile("ja_procedures")
    pipe = io.BytesIO()
    m = data.import_domain(profile, tmp_path / "data", eval_sink=data.TarEvalSink(pipe))

    class Stdin:
        buffer = io.BytesIO(pipe.getvalue())

    monkeypatch.setattr("sys.stdin", Stdin)
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path / "data"))
    assert iso.main(["--home", str(store.home), "import-domain"]) == 0
    assert json.loads(capsys.readouterr().out)["data_version"] == m.data_version


def test_a_package_with_links_or_paths_is_refused(tmp_path):
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("../evil.jsonl")
        info.size = 2
        tf.addfile(info, io.BytesIO(b"{}"))
    with pytest.raises(iso.IsolationError, match="plain file name"):
        iso.read_package(io.BytesIO(buf.getvalue()))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("gate.jsonl")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(iso.IsolationError, match="not a regular file"):
        iso.read_package(io.BytesIO(buf.getvalue()))


def test_rsi_domain_import_and_show(tmp_path, capsys):
    root = str(tmp_path / "data")
    assert cli.main(["domain", "import", "ja_procedures", "--data-root", root, "--local",
                     "--config", str(REPO / "configs" / "base.yaml")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["items"]["train"] > 0 and out["eval_package"]["location"] == "local"
    assert cli.main(["domain", "show", "ja_procedures", "--data-root", root, "--json",
                     "--config", str(tmp_path / "absent.yaml")]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["data"]["data_version"] == out["data_version"]
    assert all("canary" not in s for s in shown["sources"])
    isolated = tmp_path / "iso.yaml"
    cfg = yaml.safe_load((REPO / "configs" / "base.yaml").read_text())
    cfg["strategy"] = str(REPO / "configs" / "strategy" / "default.yaml")
    cfg["eval"]["isolation"]["enabled"] = True
    isolated.write_text(yaml.safe_dump(cfg))
    assert cli.main(["domain", "import", "ja_procedures", "--data-root", root, "--config", str(isolated)]) == 1
    assert "--to-box" in capsys.readouterr().err


# --- a benchmark installed --private, into the box ----------------------------------------------------

def test_a_private_benchmark_is_imported_into_the_box_and_the_gate_reads_it(tmp_path, store, monkeypatch):
    from rsi.pipeline import evaluate as ev
    from rsi.pipeline.testing import write_benchmark

    bench = tmp_path / "bench"
    monkeypatch.setenv("RSI_BENCH_ROOT", str(bench))
    plugins.reset()
    try:
        spec_path, _ = write_benchmark(tmp_path, "mine", n=30)
        plugins.install(plugins.load_spec(spec_path), tmp_path / "src_mine" / "items.jsonl", bench, private=True)
        d = bench / "user" / "mine"
        assert d.stat().st_mode & 0o077 == 0
        buf = io.BytesIO()
        data.write_tar(buf, {n: (d / n).read_bytes() for n in iso.BENCH_PACKAGE})
        out = iso.import_private_bench(store, "mine", iso.read_package(io.BytesIO(buf.getvalue())), public_src=bench)
        assert out["items_sha256"] == sha256_file(d / "items.jsonl")
        box_root = iso.bench_root_for_box(store)
        assert box_root == str(store.root / "bench")
        plugins.register_installed("mine", box_root, use="veto")
        plan = ev.bench_gate_plan(["mine"], gen=0, seeds_per_item=1, max_requests=10_000, n_models=2, root=box_root)
        assert plan.items["mine"] and all(it.role == "gate" for it in plan.items["mine"])
        bad = {n: (d / n).read_bytes() for n in iso.BENCH_PACKAGE}
        bad["items.jsonl"] += b"\n"
        with pytest.raises(iso.IsolationError, match="not the file its manifest records"):
            iso.import_private_bench(store, "mine", bad)
    finally:
        plugins.reset()


def test_an_unreadable_benchmark_names_the_admin_import_instead_of_stopping_unimplemented(tmp_path, monkeypatch):
    from rsi.eval.benchmarks import target
    from rsi.pipeline import evaluate as ev
    from rsi.pipeline.testing import write_benchmark

    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    plugins.reset()
    try:
        spec_path, _ = write_benchmark(tmp_path, "mine", n=10)
        plugins.register_spec(spec_path)
        monkeypatch.setattr(target, "gate_items", lambda name, root=None: (_ for _ in ()).throw(PermissionError(13, "x")))
        with pytest.raises(ev.BenchGateError, match="import-private --name mine"):
            ev.bench_gate_plan(["mine"], gen=0, seeds_per_item=1, max_requests=100, n_models=2)
    finally:
        plugins.reset()
