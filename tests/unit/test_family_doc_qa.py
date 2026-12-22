"""The doc_qa task family (dev instruction 1/2, step 3: knowledge type).

The profile and materials are built in memory with the real `rsi.domain.profile.DomainProfile` and
`rsi.domain.data.Material` (synthetic Japanese procedure documents, not the example profile under
configs/domains/, which another change adds)."""
import json
import re

import pytest

from rsi.curriculum import registry
from rsi.curriculum.families import doc_qa as dq
from rsi.curriculum.families.domain_common import plan_skills, skill_stats
from rsi.curriculum.families.testing import ScriptedClient
from rsi.domain.data import Material
from rsi.domain.profile import DomainProfile
from rsi.store.schemas import InferenceConfig

CFG = InferenceConfig(reasoning_effort=0.5, max_tokens=2000)

ADDR = ("住所変更の手続き（改訂版）\n"
        "転居した職員は、転居日から5営業日以内に住所変更届を人事課へ提出する。\n"
        "提出が遅れる場合は、所属長の承認を得れば提出期限を7営業日まで延長できる。\n"
        "通勤手当の再計算は、届の受理後に経理課が行う。\n"
        "この手続きの問い合わせ先は人事課とする。\n")
ADDR_OLD = ("住所変更の手続き\n"
            "転居した職員は、転居日から10営業日以内に住所変更届を総務課へ提出する。\n")
LEAVE = ("慶弔休暇の取得\n"
         "結婚する職員は、結婚休暇を5日取得できる。\n"
         "配偶者が出産する場合は、出産休暇を2日取得できる。\n"
         "申請は取得予定日の3日前までに勤怠システムで行う。\n")


CONTRACT = ("最終行を「回答: <値> | 出典: <文書ID> 第<版>版 | 根拠: 「<文書からの引用>」」とする。"
            "根拠が文書にないときは最終行を「回答: 保留」とする。")


def profile(**over) -> DomainProfile:
    d = {"id": "ja_proc_t", "version": 1, "title": "日本語の手順照会", "purpose": "社内手順の照会に出典付きで答える",
         "out_of_scope": ["法律相談"], "language": "ja",
         "io": {"input": "text", "output": "text", "answer_contract": CONTRACT},
         "skills": [{"id": "lookup_step", "description": "手順の期限や窓口を引く", "min_train_items": 2},
                    {"id": "condition", "description": "例外や条件を読み解く", "min_train_items": 1},
                    {"id": "unused", "description": "資料のない技能"}],
         "sources": [{"id": "manual", "kind": "document", "path": "data/manual/", "version": "2026-11",
                      "license": "synthetic", "trainable": True, "roles": ["train", "gate", "sealed"],
                      "group_by": ["doc_id"]},
                     {"id": "exam", "kind": "benchmark", "path": "data/exam.jsonl", "version": "1",
                      "license": "synthetic", "trainable": False, "roles": ["gate", "sealed"]}],
         "splits": {"train": 0.5, "gate": 0.3, "sealed": 0.2},
         "families": {"doc_qa": 1.0}, "scorer": "doc_grounded"}
    d.update(over)
    return DomainProfile.model_validate(d)


def doc(mid, doc_id, version, skills, text, role="train", source="manual"):
    return Material(id=mid, source_id=source, source_version="2026-11", kind="document", skill_ids=tuple(skills),
                    text=text, meta={"doc_id": doc_id, "version": version, "title": text.splitlines()[0],
                                     "role": role})


M_ADDR = doc("manual/addr-2", "addr", "2026-11", ["lookup_step"], ADDR)
M_OLD = doc("manual/addr-1", "addr", "2025-04", ["lookup_step"], ADDR_OLD)
M_LEAVE = doc("manual/leave", "leave", "2026-11", ["condition"], LEAVE)

Q_ADDR = {"question": "転居した職員は、転居日から何営業日以内に住所変更届を提出しなければなりませんか。",
          "answer": "5営業日", "evidence": "転居日から5営業日以内に住所変更届を人事課へ提出する。"}
Q_WHERE = {"question": "住所変更届はどの課へ提出しますか。", "answer": "人事課",
           "evidence": "転居日から5営業日以内に住所変更届を人事課へ提出する。"}
Q_LEAVE = {"question": "配偶者が出産する場合、出産休暇は何日取得できますか。", "answer": "2日",
           "evidence": "配偶者が出産する場合は、出産休暇を2日取得できる。"}


def reply(obj):
    return "考えました。\n```json\n" + json.dumps(obj, ensure_ascii=False) + "\n```"


def by_document(table):
    """A scripted proposer that answers from the document it was shown: table[material id] -> proposals in turn."""
    left = {k: list(v) for k, v in table.items()}

    def answer(call):
        mid = re.search(r"Document \(source id: (\S+), version", call["prompt"]).group(1)   # the cited doc id
        queue = left[mid]
        return reply(queue.pop(0) if len(queue) > 1 else queue[0])
    return answer


async def run(table, mats=(M_ADDR, M_LEAVE), *, n=1, fam=None, quotas=None, difficulty=0.0, prof=None, seed=1,
              state_dir):
    fam = fam or dq.DocQaFamily(unanswerable_rate=0.0)
    client = ScriptedClient(by_document(table))
    batch = await fam.propose(client, n, gen=0, ckpt="ck0", seed=seed, difficulty=difficulty, state_dir=state_dir,
                              inference=CFG, profile=prof or profile(), materials=list(mats),
                              skill_quotas=quotas)
    return batch, client


def cite(task, value, evidence, version=None, source=None):
    ref = task.verifier_spec["reference"]
    return json.dumps({"answer": value, "source_id": source or ref["source_id"],
                       "version": version or ref["source_version"], "evidence": evidence}, ensure_ascii=False)


# --- proposing ----------------------------------------------------------------------------------

async def test_a_grounded_proposal_becomes_a_cited_task(tmp_path):
    batch, client = await run({"addr": [Q_ADDR]}, mats=[M_ADDR], quotas={"lookup_step": 1},
                              state_dir=tmp_path)
    assert [r["status"] for r in batch.records] == ["accepted"]
    (task,) = batch.tasks
    spec = task.verifier_spec
    assert (task.kind, task.domain) == ("doc_qa", "ja_proc_t") and registry.family_for(task).name == "doc_qa"
    assert spec["scorer"] == "doc_grounded" and spec["answerable"] and spec["skill"] == "lookup_step"
    assert spec["profile"] == {"id": "ja_proc_t", "version": "1", "hash": profile().profile_hash}
    ref = spec["reference"]
    assert ref == {"value": "5営業日", "source_id": "addr", "source_aliases": ["manual/addr-2"],
                   "source_version": "2026-11",
                   "span": [ADDR.index(Q_ADDR["evidence"]), ADDR.index(Q_ADDR["evidence"]) + len(Q_ADDR["evidence"])]}
    # the solver sees the document with its id and version, the question and the profile's answer format
    assert "出典ID: addr／版: 2026-11" in task.prompt and Q_ADDR["question"] in task.prompt
    assert "回答の形式: " + CONTRACT in task.prompt and '"answer"' not in task.prompt
    # the proposer saw the skill, the profile and only training material
    prompt = client.calls[0]["prompt"]
    assert "`lookup_step`" in prompt and "日本語の手順照会" in prompt and "Japanese" in prompt and ADDR in prompt
    assert client.calls[0]["task_id"] == "propose-doc_qa-g0-s1-0"
    rec = batch.records[0]
    assert rec["skill"] == "lookup_step" and rec["material_ids"] == ["manual/addr-2"] and rec["verifiable"]
    fam = registry.get("doc_qa")
    assert fam.verify(task, cite(task, "５営業日", Q_ADDR["evidence"])).passed
    # the answer written as the profile's contract says
    line = f"回答: 5営業日 | 出典: addr 第2026-11版 | 根拠: 「{Q_ADDR['evidence']}」"
    assert fam.verify(task, "根拠を確認しました。\n" + line).passed
    assert fam.verify(task, line.replace("addr", "manual/addr-2")).passed               # the material id is an alias
    # without a contract in the profile the family's JSON format is shown
    plain, _ = await run({"addr": [Q_ADDR]}, mats=[M_ADDR], prof=profile(io={"input": "text", "output": "text"}),
                         state_dir=tmp_path / "plain")
    assert '{"answer": "保留"}' in plain.tasks[0].prompt


async def test_the_acceptance_cases_fail_by_the_profiles_rules(tmp_path):
    batch, _ = await run({"addr": [Q_ADDR]}, mats=[M_ADDR], state_dir=tmp_path)
    (task,) = batch.tasks
    fam = registry.get("doc_qa")
    other = "提出が遅れる場合は、所属長の承認を得れば提出期限を7営業日まで延長できる。"
    wrong_evidence = fam.verify(task, cite(task, "5営業日", other))
    plausible = fam.verify(task, cite(task, "7営業日", other))
    old_version = fam.verify(task, cite(task, "5営業日", Q_ADDR["evidence"], version="2025-04"))
    assert wrong_evidence.flags == ("evidence_mismatch",)
    assert set(plausible.flags) == {"wrong_answer", "evidence_mismatch"}
    assert old_version.flags == ("wrong_version",)
    feedback = fam.feedback(plausible)
    assert "5営業日" not in feedback and "evidence" in feedback.lower()


async def test_an_unanswerable_variant_is_made_by_removing_the_evidence(tmp_path):
    fam = dq.DocQaFamily(unanswerable_rate=1.0)
    batch, _ = await run({"addr": [Q_ADDR]}, mats=[M_ADDR], fam=fam, state_dir=tmp_path)
    rec = batch.records[0]
    assert rec["status"] == "accepted" and "variant:unanswerable" in rec["flags"] and len(rec["task_ids"]) == 2
    answerable, variant = batch.tasks
    spec = variant.verifier_spec
    assert spec["answerable"] is False and spec["variant"] == "evidence_removed" and spec["reference"] is None
    assert Q_ADDR["evidence"] not in variant.prompt and "7営業日まで延長できる" in variant.prompt
    assert Q_ADDR["evidence"] in answerable.prompt and variant.task_id != answerable.task_id
    # asserting a value on insufficient information fails; only the abstention passes
    assert fam.verify(variant, cite(answerable, "5営業日", Q_ADDR["evidence"])).flags == ("should_abstain",)
    assert fam.verify(variant, '{"answer": "保留"}').passed
    assert fam.verify(answerable, '{"answer": "保留"}').flags == ("unwarranted_abstention",)


async def test_no_unanswerable_variant_when_the_value_survives_the_removal(tmp_path):
    fam = dq.DocQaFamily(unanswerable_rate=1.0)
    batch, _ = await run({"addr": [Q_WHERE]}, mats=[M_ADDR], fam=fam, state_dir=tmp_path)
    rec = batch.records[0]
    assert rec["status"] == "accepted" and len(batch.tasks) == 1     # 人事課 is also named in another sentence
    assert "variant_skipped:value_survives_redaction" in rec["flags"]


async def test_tasks_whose_answer_is_not_determined_are_excluded_and_counted(tmp_path):
    proposals = [
        {**Q_LEAVE, "evidence": "出産休暇を4日取得できる。"},                       # not in the document
        {**Q_LEAVE, "answer": "3日"},                                              # evidence does not hold it
        {**Q_LEAVE, "question": "配偶者の出産時の休暇は何日ですか。", "evidence": "取得できる。"},  # occurs twice
        {**Q_LEAVE, "question": "結婚休暇は5日取得できますか、何日ですか。", "answer": "5日",
         "evidence": "結婚休暇を5日取得できる。"},                                  # answer in the question
        {**Q_LEAVE, "answer": "不明"},                                             # an abstention as answer
        {**Q_LEAVE, "question": "結婚休暇と出産休暇は合わせて何日取得できますか。", "answer": "7日",
         "evidence": "結婚休暇を5日取得できる。\n配偶者が出産する場合は、出産休暇を2日取得できる。",
         "derivation": "5+2"},                                                     # derived: accepted
        {**Q_LEAVE, "question": "申請は何日前までで、休暇は合計何日ですか。", "answer": "9日",
         "evidence": "結婚休暇を5日取得できる。\n配偶者が出産する場合は、出産休暇を2日取得できる。",
         "derivation": "5+4"},                                                     # 4 is not in the evidence
        "not json at all",
    ]
    fam = dq.DocQaFamily(unanswerable_rate=0.0)
    client = ScriptedClient([p if isinstance(p, str) else reply(p) for p in proposals])
    batch = await fam.propose(client, len(proposals), gen=0, ckpt="ck0", seed=3, difficulty=0.0, state_dir=tmp_path,
                              inference=CFG, profile=profile(), materials=[M_LEAVE], skill_quotas={"condition": 8})
    status = [r["status"] for r in batch.records]
    assert status == ["invalid:evidence_not_found", "ambiguous:answer_not_in_evidence", "ambiguous:evidence_not_unique",
                      "invalid:answer_in_question", "invalid:answer_is_abstention", "accepted",
                      "ambiguous:answer_not_in_evidence", "parse:no_json"]
    assert "derived" in batch.records[5]["flags"] and batch.tasks[0].verifier_spec["derivation"] == "5+2"
    assert "bad_derivation" in batch.records[6]["flags"]
    assert batch.excluded == {"ambiguous:answer_not_in_evidence": 2, "ambiguous:evidence_not_unique": 1,
                              "invalid:answer_in_question": 1, "invalid:answer_is_abstention": 1,
                              "invalid:evidence_not_found": 1}
    assert all(r.get("excluded_reason") == r["status"] for r in batch.records if r["status"].startswith(("amb", "inv")))
    st = batch.skill_stats["condition"]
    assert (st["requested"], st["generated"], st["verifiable"], st["accepted"], st["tasks"]) == (8, 7, 1, 1, 1)
    assert st["verifiable_rate"] == round(1 / 7, 6) and st["excluded"]["ambiguous:answer_not_in_evidence"] == 2


# --- materials, skills and statistics -------------------------------------------------------------

async def test_only_training_material_reaches_the_proposer(tmp_path, monkeypatch):
    gate = doc("manual/secret", "secret", "2026-11", ["lookup_step"], ADDR, role="gate")
    with pytest.raises(ValueError, match="only use train material"):
        await run({}, mats=[M_ADDR, gate], state_dir=tmp_path)
    exam = doc("exam/q1", "q1", "1", ["lookup_step"], ADDR, source="exam")
    with pytest.raises(ValueError, match="may not feed train proposals"):
        await run({}, mats=[M_ADDR, exam], state_dir=tmp_path)
    fam = dq.DocQaFamily()
    with pytest.raises(ValueError, match="needs manifest="):
        await fam.propose(ScriptedClient([]), 1, gen=0, ckpt="c", seed=1, difficulty=0.0, state_dir=tmp_path,
                          inference=CFG, profile=profile())
    # with a manifest the family asks the domain import for role="train" itself
    seen = []

    def fake_materials(prof, manifest, role="train"):
        seen.append((prof.id, manifest, role))
        return [M_ADDR]
    monkeypatch.setattr("rsi.domain.data.materials", fake_materials)
    client = ScriptedClient(by_document({"addr": [Q_ADDR]}))
    batch = await fam.propose(client, 1, gen=0, ckpt="c", seed=1, difficulty=0.0, state_dir=tmp_path, inference=CFG,
                              profile=profile(), manifest="MANIFEST")
    assert seen == [("ja_proc_t", "MANIFEST", "train")] and len(batch.tasks) >= 1


async def test_the_profile_must_use_this_family_and_its_scorer(tmp_path):
    fam = dq.DocQaFamily()
    with pytest.raises(ValueError, match="does not use the task family"):
        await run({}, prof=profile(families={"struct_transform": 1.0}), state_dir=tmp_path)
    with pytest.raises(ValueError, match="names scorer"):
        await run({}, prof=profile(scorer="struct_schema"), state_dir=tmp_path)
    batch = await fam.propose(ScriptedClient([]), 2, gen=0, ckpt="c", seed=1, difficulty=0.0, state_dir=tmp_path,
                              inference=CFG)
    assert [r["status"] for r in batch.records] == ["unavailable:no_profile"] * 2 and batch.tasks == []


def test_skill_plans_honour_quotas_then_weights():
    prof = dq.ProfileView.of(profile())
    plan = plan_skills(prof.skills, 6, {"condition": 3, "unused": 1}, seed=5, usable={"lookup_step", "condition"})
    assert len(plan) == 6 and plan[-1] == "unused" and plan.count("condition") >= 3 and plan.count("unused") == 1
    assert plan == plan_skills(prof.skills, 6, {"condition": 3, "unused": 1}, seed=5,
                               usable={"lookup_step", "condition"})
    assert plan_skills(prof.skills, 2, {"condition": 5, "lookup_step": 5}, seed=1, usable={"condition"}).count(
        "condition") == 1
    assert sorted(plan_skills(prof.skills, 3, None, seed=1, usable={"lookup_step", "condition"})) == [
        "condition", "lookup_step", "lookup_step"]
    with pytest.raises(ValueError, match="skills the profile does not have"):
        plan_skills(prof.skills, 2, {"nope": 1}, seed=1, usable=set())


async def test_per_skill_statistics_count_generated_duplicates_verifiable_and_accepted(tmp_path):
    table = {"addr": [Q_ADDR], "leave": [Q_LEAVE]}
    batch, client = await run(table, mats=[M_ADDR, M_LEAVE], n=6, quotas={"lookup_step": 3, "condition": 2,
                                                                         "unused": 1}, state_dir=tmp_path)
    assert len(client.calls) == 5                                        # the skill without material is not sent
    assert batch.records[-1]["status"] == "unavailable:no_material" and batch.records[-1]["skill"] == "unused"
    stats = batch.skill_stats
    assert stats == skill_stats(batch.records) and set(stats) == {"lookup_step", "condition", "unused"}
    look, cond = stats["lookup_step"], stats["condition"]
    assert (look["requested"], look["generated"], look["accepted"], look["duplicates"]) == (3, 3, 1, 2)
    assert look["duplicate_rate"] == round(2 / 3, 6) and look["verifiable_rate"] == round(1 / 3, 6)
    assert (cond["requested"], cond["accepted"], cond["duplicates"]) == (2, 1, 1)
    assert stats["unused"] == {"requested": 1, "generated": 0, "duplicates": 0, "verifiable": 0, "accepted": 0,
                               "tasks": 0, "excluded": {}, "duplicate_rate": 0.0, "verifiable_rate": 0.0}
    # the state is kept per domain: the same proposals again are duplicates of the earlier generation
    again, _ = await run(table, mats=[M_ADDR, M_LEAVE], n=2, seed=9, state_dir=tmp_path)
    assert {r["status"] for r in again.records} == {"duplicate"}
    assert (tmp_path / "domains" / "ja_proc_t" / "doc_qa.json").exists()


async def test_distractors_grow_with_difficulty_and_never_include_another_revision(tmp_path):
    other = doc("manual/pay", "pay", "2026-11", ["condition"], "給与の支払い\n給与は毎月25日に支払う。\n")
    old = doc("manual/addr-1", "addr", "2025-04", ["condition"], ADDR_OLD)     # same document, older revision
    batch, _ = await run({"addr": [Q_ADDR]}, mats=[M_ADDR, old, M_LEAVE, other],
                         quotas={"lookup_step": 1}, difficulty=1.0, seed=4, state_dir=tmp_path)
    mats = batch.records[0]["material_ids"]
    assert mats[0] == "manual/addr-2" and sorted(mats[1:]) == ["manual/leave", "manual/pay"]
    (task,) = batch.tasks
    assert "給与は毎月25日に支払う。" in task.prompt and "10営業日" not in task.prompt
    assert [d["source_id"] for d in task.verifier_spec["shown"]] != [] and len(task.verifier_spec["shown"]) == 3


async def test_closed_book_tasks_show_only_the_catalogue(tmp_path):
    fam = dq.DocQaFamily(context="closed_book", unanswerable_rate=1.0)
    batch, _ = await run({"addr": [Q_ADDR]}, mats=[M_ADDR], fam=fam, state_dir=tmp_path)
    (task,) = batch.tasks
    assert Q_ADDR["evidence"] not in task.prompt and "manual/addr-2（版 2026-11）" not in task.prompt
    assert "参照できる資料: addr (版 2026-11)" in task.prompt and task.verifier_spec["context"] == "closed_book"
    assert fam.verify(task, cite(task, "5営業日", Q_ADDR["evidence"])).passed


async def test_abstention_skills_get_only_evidence_removed_tasks(tmp_path):
    prof = profile(skills=[{"id": "abstain", "description": "根拠がない照会には保留で答える"}])
    batch, client = await run({"addr": [Q_ADDR, Q_WHERE]}, mats=[doc("manual/addr-2", "addr", "2026-11", [], ADDR)],
                              n=2, prof=prof, state_dir=tmp_path)
    first, second = batch.records
    assert first["status"] == "accepted" and first["variant"] == "unanswerable_only" and len(batch.tasks) == 1
    (task,) = batch.tasks
    assert task.verifier_spec["answerable"] is False and Q_ADDR["evidence"] not in task.prompt
    assert registry.get("doc_qa").verify(task, "回答: 保留").passed
    assert second["status"] == "ambiguous:value_survives_redaction"      # 人事課 stays in another sentence
    closed = dq.DocQaFamily(context="closed_book")
    batch, client = await run({}, mats=[doc("manual/addr-2", "addr", "2026-11", [], ADDR)], fam=closed, prof=prof,
                              state_dir=tmp_path / "closed")
    assert batch.records[0]["status"] == "unavailable:abstention_needs_open_book" and client.calls == []


async def test_version_skills_contrast_two_revisions_of_one_document(tmp_path):
    prof = profile(skills=[{"id": "version_diff", "description": "改版で変わった点を版を区別して答える"}])
    new = doc("manual/addr-2", "addr", "2", ["version_diff"], ADDR)
    old = doc("manual/addr-1", "addr", "1", ["other"], ADDR_OLD)          # shown for contrast, never the target
    named = {**Q_ADDR, "question": "第2版では、転居日から何営業日以内に住所変更届を提出しますか。"}
    old_value = {**named, "question": "第2版では、転居した職員は転居後に何という書類を提出しますか。",
                 "answer": "住所変更届"}                                     # the old revision says it too
    batch, client = await run({"addr": [named, Q_ADDR, old_value]}, mats=[new, old], n=3, prof=prof,
                              state_dir=tmp_path)
    prompt = client.calls[0]["prompt"]
    assert "Another revision of the same document" in prompt and ADDR_OLD in prompt and ADDR in prompt
    assert [r["status"] for r in batch.records] == ["accepted", "ambiguous:version_not_named",
                                                    "ambiguous:value_in_other_revision"]
    (task,) = batch.tasks
    assert ADDR_OLD.splitlines()[1] in task.prompt                       # both revisions are shown to the solver
    line = f"回答: 5営業日 | 出典: addr 第1版 | 根拠: 「{Q_ADDR['evidence']}」"
    assert registry.get("doc_qa").verify(task, line).flags == ("wrong_version",)
    assert registry.get("doc_qa").verify(task, line.replace("第1版", "第2版")).passed


async def test_an_abstention_skill_is_served_by_documents_tagged_with_other_skills(tmp_path):
    # the real profile tags every document with its answerable skills only; the abstention skill is trained by
    # evidence-removed variants, which any document gives in open-book mode
    prof = profile(skills=[{"id": "lookup_step", "description": "手順の期限や窓口を引く"},
                           {"id": "abstain", "description": "根拠がない照会には保留で答える"}])
    batch, client = await run({"addr": [Q_ADDR]}, mats=[M_ADDR], n=1, prof=prof, quotas={"abstain": 1},
                              state_dir=tmp_path)
    (rec,) = batch.records
    assert rec["skill"] == "abstain" and rec["status"] == "accepted" and rec["variant"] == "unanswerable_only"
    # the proposer is asked for an answerable question with its evidence (removed afterwards), not for an
    # unanswerable one: otherwise it writes questions without evidence that cannot be checked
    (call,) = client.calls
    assert "Write an ordinary question that this document answers" in call["prompt"]
    assert "must exercise the skill `abstain`" not in call["prompt"]
    closed = dq.DocQaFamily(context="closed_book")
    batch, client = await run({}, mats=[M_ADDR], fam=closed, prof=prof, quotas={"abstain": 1},
                              state_dir=tmp_path / "closed")
    assert batch.records[0]["status"] == "unavailable:no_material" and client.calls == []


STEPS = ("出張の手続き\n"
         "1. 出張の3日前までに出張申請を所属長へ提出してください。\n"
         "2. 承認後、旅費の仮払いを経理課へ申請してください。\n"
         "3. 出張中の領収書はすべて保管してください。\n"
         "4. 出張から戻ったら、7日以内に出張報告書を提出してください。\n")


@pytest.mark.parametrize("answer,status", [("4番目", "accepted"), ("手順4", "accepted"), ("ステップ４", "accepted"),
                                           ("3番目", "ambiguous:answer_not_in_evidence")])
async def test_an_ordinal_answer_is_accepted_when_the_quote_is_that_numbered_step(tmp_path, answer, status):
    m = doc("manual/trip", "trip", "2026-11", ["lookup_step"], STEPS)
    q = {"question": "出張報告書の提出は、出張手続きの何番目の手順ですか。", "answer": answer,
         "evidence": "4. 出張から戻ったら、7日以内に出張報告書を提出してください。"}
    batch, _ = await run({"trip": [q]}, mats=[m], quotas={"lookup_step": 1}, state_dir=tmp_path)
    (rec,) = batch.records
    assert rec["status"] == status
    if status == "accepted":
        assert "derived:ordinal" in rec["flags"]


def test_ordinal_of_step_needs_the_same_number_and_a_list_marker():
    assert dq.ordinal_of_step("4番目", "4. 出張から戻ったら", "ja")
    assert dq.ordinal_of_step("step 2", "2) Approve the request", "en")
    assert not dq.ordinal_of_step("4番目", "出張から戻ったら4日以内", "ja")        # a number, not a list marker
    assert not dq.ordinal_of_step("7日", "4. 出張から戻ったら、7日以内", "ja")     # not an ordinal answer
    assert not dq.ordinal_of_step("14番目", "4. 出張から", "ja")


async def test_a_copy_in_another_spelling_makes_the_evidence_ambiguous_and_blocks_the_abstention_variant(tmp_path):
    # the acceptance data has a notice-board copy of the travel procedure (full-width digits, 「下さい」): with it
    # shown, the citation is ambiguous; a summary line in the document itself keeps the question answerable
    # once the step is removed, so no "must abstain" task is made (an ordinal answer never occurs literally)
    q = {"question": "出張報告書の提出は、出張手続きの何番目の手順ですか。", "answer": "4番目",
         "evidence": "4. 出張から戻ったら、7日以内に出張報告書を提出してください。"}
    m = doc("manual/trip", "trip", "2026-11", ["lookup_step"], STEPS)
    board = doc("manual/board", "board", "2026-11", ["lookup_step"],
                "出張申請の手順（総務部掲示版）\n１．出張の３日前までに出張申請を所属長へ提出して下さい。\n"
                "４．出張から戻ったら、７日以内に出張報告書を提出して下さい。\n")
    fam = dq.DocQaFamily(unanswerable_rate=1.0)
    batch, _ = await run({"trip": [q], "board": [q]}, mats=[m, board], fam=fam, quotas={"lookup_step": 1},
                         difficulty=1.0, state_dir=tmp_path)
    (rec,) = batch.records
    assert rec["status"] == "ambiguous:evidence_in_other_document", rec
    summary = doc("manual/trip", "trip", "2026-11", ["lookup_step"],
                  STEPS + "まとめ：出張から戻ったら７日以内に出張報告書を提出して下さい。\n")
    batch, _ = await run({"trip": [q]}, mats=[summary], fam=fam, quotas={"lookup_step": 1}, state_dir=tmp_path / "s")
    (rec,) = batch.records
    assert rec["status"] == "accepted" and "variant_skipped:value_survives_redaction" in rec["flags"], rec
    assert all(t.verifier_spec.get("answerable", True) for t in batch.tasks)
    alone, _ = await run({"trip": [q]}, mats=[m], fam=fam, quotas={"lookup_step": 1}, state_dir=tmp_path / "alone")
    assert "variant:unanswerable" in alone.records[0]["flags"]


def test_near_copy_matches_other_spellings_not_other_steps():
    ev = "4. 出張から戻ったら、7日以内に出張報告書を提出してください。"
    assert dq.near_copy(ev, "４．出張から戻ったら、７日以内に出張報告書を提出して下さい。")
    assert not dq.near_copy(ev, "3. 出張中の領収書はすべて保管してください。")
    assert not dq.near_copy(ev, "5. 仮払金を受け取った場合は、出張報告書と同時に精算してください。")
