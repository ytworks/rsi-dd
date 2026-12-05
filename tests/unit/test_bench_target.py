"""Target-benchmark steering: the capability profile and hint on the steer role, opt-in style references,
promotion evidence on the gate role, the sealed ledger and the silent training-data filter.
All benchmark content here is invented."""
import dataclasses
import json

import pytest
import yaml

from rsi.eval.benchmarks import dedup, plugins, target
from rsi.eval.benchmarks.base import BenchItem
from rsi.eval.benchmarks.runner import Scored
from rsi.eval.benchmarks.target import FilterUnavailable, RoleViolation, SealedExhausted
from rsi.eval.harness import ItemResult
from rsi.eval.promote import PromotionConfig, decide

CATS = ("algebra", "geometry", "counting", "tiny")
TOPICS = ("harbour cranes unloading striped containers", "glacier meltwater feeding turquoise lakes",
          "lantern makers folding waxed paper", "orchard bees visiting quince blossom",
          "tram conductors punching lilac tickets", "cartographers inking coastal shoals")
# What a steer / gate / sealed item says, with words that occur nowhere else in the tests.
PIPELINE_SUMMARY_KEYS = {"n_tasks", "n_attempts", "pass_rate", "truncation_rate", "loop_rate", "mean_tokens",
                         "mean_tokens_passed", "mean_tokens_failed", "mean_wall_s", "mean_p_s", "frac_always_solved",
                         "frac_never_solved"}
PIPELINE_PROFILE_KEYS = {"v", "gen", "source_gen", "default", "overall", "by_domain", "by_kind", "by_difficulty",
                         "by_family", "cells", "teacher", "failures", "hint", "hints"}


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    yield
    plugins.reset()


def statement(i: int) -> str:
    return (f"Problem {i} about {TOPICS[i % len(TOPICS)]}: a ledger lists {i + 3} crates weighing {7 * i + 11} "
            f"kilograms each and {i + 5} barrels weighing {13 * i + 2} kilograms each; report the combined weight "
            f"after removing the {i % 7 + 2} lightest crates from pallet number {1000 + i}.")


def records(n=240):
    out = []
    for i in range(n):
        cat = "tiny" if i % 60 == 0 else CATS[i % 3]  # "tiny" has too few items to be named in a hint
        out.append({"id": f"q{i}", "prompt": statement(i), "answer": 900000 + i, "category": cat,
                    "difficulty": ("easy", "hard")[i % 2]})
    return out


def add_bench(tmp_path, name="mine", recs=None, **spec):
    d = tmp_path / f"src_{name}"
    d.mkdir(exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (records() if recs is None else recs)))
    (d / f"{name}.yaml").write_text(yaml.safe_dump({"name": name, "format": "exact", "data": "items.jsonl", **spec}))
    return plugins.register_spec(d / f"{name}.yaml")


def result(item: BenchItem, correct: bool, seed: int = 0, ckpt: str = "m", **kw) -> ItemResult:
    return ItemResult(task_id=item.item_id, domain=item.benchmark, cluster=item.cluster, difficulty=item.difficulty,
                      ckpt=ckpt, seed=seed, correct=correct, out_tokens=kw.pop("out_tokens", 100), wall_s=1.0, **kw)


def solve_rule(item: BenchItem, seed: int) -> bool:
    """A model that is good at algebra, bad at geometry, and worse on hard items."""
    i = int(item.item_id.rsplit("q", 1)[1])
    cat = item.meta["category"]
    if cat == "geometry":
        return (i + seed) % 5 == 0
    if cat == "counting":
        return (i + seed) % 2 == 0 or item.meta["difficulty"] == "easy"
    return True


# --- role views and the sealed ledger -----------------------------------------------------

def test_role_views_partition_the_benchmark(tmp_path):
    bench = add_bench(tmp_path)
    steer, gate = target.steer_items("mine"), target.gate_items(bench)
    sealed = target.sealed_items("mine", milestone="G0")
    ids = [it.item_id for it in steer + gate + sealed]
    assert len(ids) == len(set(ids)) == 240 and steer and gate and sealed
    assert {it.role for it in steer} == {"steer"} and {it.role for it in gate} == {"gate"}
    assert {it.role for it in sealed} == {"sealed"}
    with pytest.raises(plugins.PluginError, match="unknown benchmark"):
        target.gate_items("nope")


def test_sealed_use_is_counted_per_milestone_and_capped(tmp_path):
    add_bench(tmp_path)
    ledger = tmp_path / "bench" / "sealed_uses.jsonl"
    for milestone in ("G0", "G3", "G3", "G6", "final", "G0"):  # repeating a milestone is the same use
        assert target.sealed_items("mine", milestone=milestone)
    assert target.sealed_milestones("mine") == ["G0", "G3", "G6", "final"]
    lines = [json.loads(ln) for ln in ledger.read_text().splitlines()]
    assert len(lines) == 4 and lines[1]["milestone"] == "G3" and lines[1]["benchmarks"] == ["mine"]
    assert "Problem" not in ledger.read_text()
    with pytest.raises(SealedExhausted, match="already used at 4 milestone"):
        target.sealed_items("mine", milestone="one-more")
    assert len(ledger.read_text().splitlines()) == 4
    assert target.sealed_items("mine", milestone="one-more", max_uses=None)
    with pytest.raises(ValueError, match="milestone"):
        target.sealed_items("mine", milestone="")
    add_bench(tmp_path, "unlabelled")  # without a milestone every call is a use of its own
    for _ in range(4):
        assert target.sealed_items("unlabelled")
    with pytest.raises(SealedExhausted):
        target.sealed_items("unlabelled")
    # uses written by scripts/run_public_bench.py --allow-sealed count as well
    add_bench(tmp_path, "other")
    with open(ledger, "a") as f:
        f.write(json.dumps({"at": "2026-12-01T00:00:00Z", "ckpt": "g2", "half": "sealed",
                            "benchmarks": ["other"]}) + "\n")
    assert target.sealed_milestones("other") == ["g2@2026-12-01T00:00:00Z"]


# --- capability profile -------------------------------------------------------------------

def steer_results(items, seeds=(0, 1)):
    return [result(it, solve_rule(it, s), seed=s) for it in items for s in seeds]


def test_capability_profile_has_the_shape_of_the_pipeline_profile(tmp_path):
    add_bench(tmp_path)
    steer = target.steer_items("mine")
    profile = target.capability_profile(steer_results(steer), steer, gen=3)
    assert PIPELINE_PROFILE_KEYS <= set(profile) and profile["gen"] == 3 and profile["default"] is False
    assert profile["role"] == "steer" and profile["kind"] == "target_benchmark"
    assert PIPELINE_SUMMARY_KEYS <= set(profile["overall"])
    assert profile["overall"]["n_tasks"] == len(steer) and profile["overall"]["n_attempts"] == 2 * len(steer)
    assert set(profile["by_domain"]) == {it.meta["category"] for it in steer}
    assert set(profile["by_difficulty"]) == {"easy", "hard"} and set(profile["by_kind"]) == {"exact"}
    assert set(profile["by_family"]) == {"mine"} and profile["benchmarks"]["mine"]["steer_items"] == len(steer)
    for group in (profile["by_domain"], profile["by_difficulty"], profile["by_kind"], profile["by_family"]):
        assert sum(g["n_tasks"] for g in group.values()) == len(steer)
        assert all(PIPELINE_SUMMARY_KEYS <= set(g) for g in group.values())
    assert sum(c["n_attempts"] for c in profile["cells"]) == 2 * len(steer)
    assert {"family", "kind", "domain", "difficulty", "pass_rate", "mean_p_s"} <= set(profile["cells"][0])
    assert set(profile["failures"]) == {"student", "teacher"} and profile["failures"]["teacher"]["n_attempts"] == 0
    assert set(profile["failures"]["student"]["classes"]) == {"wrong_answer"}
    assert profile["hints"] == {"mine": profile["hint"]}
    assert profile["by_domain"]["algebra"]["pass_rate"] == 1.0 > profile["by_domain"]["geometry"]["pass_rate"]
    assert profile["overall"]["mean_tokens"] == 100.0 and profile["teacher"] == {"n_tasks": 0, "n_solved": 0}
    assert profile["weak"]["domains"][0] == "geometry" and "algebra" not in profile["weak"]["domains"]
    assert profile["hint"] == profile["capability_hint"] == target.capability_hint(profile)
    json.dumps(profile)  # an artifact: it must serialise


def test_profile_keys_match_the_pipeline_module_when_it_can_be_imported():
    try:
        from rsi.pipeline.analyze import default_profile
    except Exception:  # noqa: BLE001 - other parts of the tree may be mid-change; the fixed key sets above still hold
        pytest.skip("rsi.pipeline.analyze is not importable in this tree")
    theirs, mine = default_profile(0), target.default_profile(0)
    assert set(theirs) - target.NOT_IN_TARGET_PROFILE <= set(mine)
    assert set(theirs["overall"]) <= set(mine["overall"]) and set(theirs["failures"]) == set(mine["failures"])
    assert set(theirs["failures"]["student"]) <= set(mine["failures"]["student"])
    assert mine["hint"] == "" and mine["default"] is True and theirs["teacher"] == mine["teacher"]


def test_hint_names_weak_areas_and_never_quotes_an_item(tmp_path):
    add_bench(tmp_path)
    steer = target.steer_items("mine")
    hint = target.capability_profile(steer_results(steer), steer)["hint"]
    assert "Weakest areas: geometry" in hint and "Strongest: algebra (1.00)" in hint
    assert "By difficulty: easy 0." in hint and ", hard 0." in hint
    assert "tiny" not in hint  # a label carried by fewer than MIN_GROUP_TASKS items is never named
    assert "do not try to reproduce or guess" in hint
    words = set()
    for it in plugins.load_items("mine"):
        assert it.item_id not in hint and it.item_id.split("/")[1] not in hint.split()
        assert str(it.payload.accepted[0]) not in hint
        words |= {w.strip(".,:;") for w in it.source_text.split() if len(w) > 5}
    assert len(words) > 30 and not [w for w in words if w.lower() in hint.lower()]
    assert "mine" not in hint  # nor the benchmark's name


def test_failure_classes_are_rule_based(tmp_path):
    add_bench(tmp_path)
    steer = target.steer_items("mine")[:8]
    rows = [
        result(steer[0], True),
        result(steer[1], False, truncated=True),
        result(steer[2], False, format_violation=True),
        result(steer[3], False),
        Scored(result(steer[4], False), "steer", ("timeout",)),
        Scored(result(steer[5], False), "steer", ("load_error", "runtime_error")),
        Scored(result(steer[6], False), "steer", ("killed:memory_limit",)),
        result(steer[7], False, failed=True, error="server down"),
    ]
    profile = target.capability_profile(rows, steer)
    failures = profile["failures"]["student"]
    assert failures["classes"] == {"truncated": 1, "timeout": 1, "runtime_error": 2, "format_violation": 1,
                                   "wrong_answer": 1}
    assert failures["n_request_failed"] == 1 and failures["n_failed"] == 6
    assert failures["by_family"] == {"mine": failures["classes"]}
    assert failures["by_kind"] == {"exact": failures["classes"]}
    assert failures["details"] == {"timeout": {"timeout": 1}, "runtime_error": {"load_error": 1, "runtime_error": 1,
                                                                             "killed:memory_limit": 1}}
    assert profile["overall"]["n_attempts"] == 7  # the request that failed says nothing about the model
    assert profile["overall"]["truncation_rate"] == round(1 / 7, 6)
    assert target.failure_class(result(steer[0], True)) is None
    assert target.failure_class(result(steer[0], False), ("killed:wall_timeout",)) == "timeout"
    assert target.failure_class(result(steer[0], False), ("no_code",)) == "format_violation"
    assert target.failure_class(result(steer[0], False), ("mystery",)) == "other"
    assert target.failure_class(result(steer[0], False), ("protocol_violation",)) == "policy_violation"
    assert target.failure_class(result(steer[0], False), ("undecided",)) == "wrong_answer"
    assert "were cut off at the length limit" in profile["hint"]


def test_only_steer_items_may_be_profiled(tmp_path):
    add_bench(tmp_path)
    steer, gate = target.steer_items("mine"), target.gate_items("mine")
    sealed = plugins.load_items("mine", role="sealed")
    for forbidden in (gate[:1], sealed[:1]):
        with pytest.raises(RoleViolation, match="steer items only"):
            target.capability_profile(steer_results(steer), steer + forbidden)
    with pytest.raises(RoleViolation, match="not among the given steer items"):
        target.capability_profile(steer_results(steer) + [result(gate[0], True)], steer)
    with pytest.raises(ValueError, match="duplicate item ids"):
        target.capability_profile([], steer + steer[:1])
    empty = target.capability_profile([], steer)
    assert empty["default"] is True and empty["hint"] == "" and empty["overall"]["n_attempts"] == 0
    assert target.capability_hint(empty) == ""


def test_merge_profile_extends_the_proposer_hint():
    base = {"v": 2, "hint": "Base hint.", "hints": {"azr": "Family hint.", "math": ""}, "overall": {"n_tasks": 3}}
    tp = {"hint": "Target hint.", "overall": {"n_tasks": 9}}
    merged = target.merge_profile(base, tp)
    assert merged["hint"] == "Base hint. Target hint." and merged["target"] == tp
    assert merged["hints"] == {"azr": "Family hint. Target hint.", "math": "Target hint."}
    assert merged["overall"] == {"n_tasks": 3} and base["hint"] == "Base hint."
    assert target.merge_profile({"hint": ""}, target.default_profile())["hint"] == ""


# --- style references ---------------------------------------------------------------------

def test_style_references_are_off_by_default(tmp_path):
    add_bench(tmp_path)
    assert target.style_references("mine", 5, seed=1) == [] and target.style_block([]) == ""
    assert target.style_references("aime_2025", 5) == []  # a bundled benchmark can never opt in


def test_style_references_show_steer_statements_only(tmp_path):
    add_bench(tmp_path, allow_style_references=True)
    refs = target.style_references("mine", 4, seed=7)
    assert len(refs) == 4 == len(set(refs)) and refs == target.style_references("mine", 4, seed=7)
    assert refs != target.style_references("mine", 4, seed=8)
    assert target.style_references("mine", 0) == [] and len(target.style_references("mine", 10_000)) == len(
        target.steer_items("mine"))
    by_text = {it.source_text: it for it in plugins.load_items("mine")}
    for ref in refs:
        header, body = ref.split("\n", 1)
        item = by_text[body]
        assert item.role == "steer" and header == f"[format: exact; area: {item.meta['category']}]"
        assert str(item.payload.accepted[0]) not in ref and "Answer:" not in ref  # no answer, no instruction
    short = target.style_references("mine", 1, seed=7, max_chars=40)[0].split("\n", 1)[1]
    assert short.endswith(" ...") and len(short) <= 44
    block = target.style_block(refs)
    assert block.count("Style example") == 4 and "do not copy, paraphrase or solve them" in block
    plugins.set_policy("mine", allow_style_references=False)
    assert target.style_references("mine", 4, seed=7) == []


# --- promotion evidence -------------------------------------------------------------------

def paired(items, better=(), worse=(), seeds=(0, 1, 2)):
    """(candidate, parent) results: equal except that the candidate alone solves `better` and fails `worse`."""
    better, worse = {it.item_id for it in better}, {it.item_id for it in worse}
    cand, parent = [], []
    for it in items:
        for s in seeds:
            base = solve_rule(it, s)
            parent.append(result(it, base and it.item_id not in better or it.item_id in worse, seed=s, ckpt="parent"))
            cand.append(result(it, (base or it.item_id in better) and it.item_id not in worse, seed=s, ckpt="cand"))
    return cand, parent


def test_main_evidence_is_paired_and_clustered(tmp_path):
    add_bench(tmp_path, use="main")
    gate = target.gate_items("mine")
    hard = [it for it in gate if it.meta["category"] == "geometry"]
    cand, parent = paired(gate, better=hard)
    ev = target.main_evidence(cand, parent, gate, alpha=0.05, n_boot=300)
    assert ev.estimate > 0 and ev.lower > 0 and ev.passed() and not ev.passed(margin=0.99)
    assert set(ev.per_domain) == {"target:mine"} and ev.n_items == ev.n_clusters == len(gate)
    same = target.main_evidence(parent, parent, gate, alpha=0.05, n_boot=300)
    assert same.estimate == 0 and same.lower == 0 and not same.passed()
    by_cat = target.main_evidence(cand, parent, gate, alpha=0.05, n_boot=300, by="category")
    assert set(by_cat.per_domain) == {f"target:mine:{c}" for c in {it.meta["category"] for it in gate}}
    assert by_cat.per_domain["target:mine:geometry"].estimate > 0 == by_cat.per_domain["target:mine:algebra"].estimate

    relabelled = target.as_main_results(cand, gate)
    assert {r.domain for r in relabelled} == {"target:mine"}
    assert {r.cluster for r in relabelled} == {f"mine:{it.cluster}" for it in gate}
    assert [dataclasses.replace(r, domain="mine", cluster=r.cluster.split(":", 1)[1]) for r in relabelled] == cand
    # ... and promote.decide takes them as (or next to) the gate results
    decision = decide(relabelled, target.as_main_results(parent, gate), config=PromotionConfig(n_boot=300))
    assert decision.check("main").passed and decision.check("domain.target:mine").passed


def test_only_gate_items_of_the_right_use_enter_a_decision(tmp_path):
    add_bench(tmp_path, use="main")
    add_bench(tmp_path, "vetoed", use="veto")
    gate, steer = target.gate_items("mine"), target.steer_items("mine")
    sealed = plugins.load_items("mine", role="sealed")
    for forbidden in (steer[0], sealed[0]):
        with pytest.raises(RoleViolation, match="only gate items may enter a promotion decision"):
            target.as_main_results([result(forbidden, True)], gate + [forbidden])
    with pytest.raises(ValueError, match="not among the given items"):
        target.as_main_results([result(steer[0], True)], gate)
    veto_gate = target.gate_items("vetoed")
    with pytest.raises(ValueError, match="configured as use: veto, not main"):
        target.as_main_results([result(veto_gate[0], True)], veto_gate)
    with pytest.raises(ValueError, match="configured as use: main, not veto"):
        target.as_public_bound([result(gate[0], True)], [result(gate[0], True)], gate, alpha=0.05)
    with pytest.raises(ValueError, match="by must be"):
        target.as_main_results([], gate, by="cluster")


def test_veto_bound_fires_when_the_candidate_is_clearly_worse(tmp_path):
    add_bench(tmp_path, use="veto")
    gate = target.gate_items("mine")
    solved = [it for it in gate if it.meta["category"] == "algebra"]
    cand, ancestor = paired(gate, worse=solved)
    bound = target.as_public_bound(cand, ancestor, gate, alpha=0.05, n_boot=300)
    assert bound.estimate < 0 and bound.upper < 0
    decision = decide(*paired(gate), public_bench=bound, config=PromotionConfig(n_boot=200))
    assert not decision.check("public_veto").passed and not decision.promote
    fine = target.as_public_bound(*paired(gate), gate, alpha=0.05, n_boot=300)
    assert fine.estimate == 0 and fine.upper >= 0
    assert target.strictest(fine, None, bound) is bound
    assert target.strictest(None) is None and target.strictest() is None


def test_promotion_inputs_split_results_by_use(tmp_path):
    add_bench(tmp_path, "a_main", use="main")
    add_bench(tmp_path, "b_veto", use="veto")
    add_bench(tmp_path, "c_report", use="report")
    assert target.names_for("main") == ["a_main"] and target.names_for("report") == ["c_report"]
    assert "b_veto" in target.names_for("veto") and "aime_2025" in target.names_for("veto")  # bundled: veto by default
    assert target.names_for("veto", ["b_veto", "a_main"]) == ["b_veto"]
    items = [it for name in ("a_main", "b_veto", "c_report") for it in target.gate_items(name)]
    better = [it for it in items if it.meta["category"] == "geometry"]
    cand, parent = paired(items, better=better)
    split = target.split_by_use(cand)
    assert {r.domain for r in split["main"]} == {"a_main"} and {r.domain for r in split["report"]} == {"c_report"}
    pi = target.promotion_inputs(cand, parent, items, alpha=0.05, n_boot=200)
    assert {r.domain for r in pi.main_cand} == {r.domain for r in pi.main_parent} == {"target:a_main"}
    assert len(pi.main_cand) == 3 * len(target.gate_items("a_main")) and pi.main_ancestor is None
    assert pi.main is not None and pi.main.lower > 0 and pi.public_bench is not None and pi.public_bench.upper > 0
    assert set(pi.report["candidate"]) == {"a_main", "b_veto", "c_report"} and "best_ancestor" not in pi.report
    assert pi.report["candidate"]["c_report"]["use"] == "report"
    assert pi.report["candidate"]["a_main"]["accuracy"] > pi.report["parent"]["a_main"]["accuracy"]
    assert "Problem" not in json.dumps(pi.report) and "q1" not in json.dumps(pi.report)  # aggregates only
    with_anc = target.promotion_inputs(cand, parent, items, best_ancestor=parent, alpha=0.05, n_boot=200)
    assert with_anc.main_ancestor == pi.main_parent and "best_ancestor" in with_anc.report
    steer = target.steer_items("a_main")[:1]
    with pytest.raises(RoleViolation):
        target.promotion_inputs(cand + [result(steer[0], True)], parent + [result(steer[0], True)], items + steer,
                                alpha=0.05)
    only_report = [it for it in items if it.benchmark == "c_report"]
    none = target.promotion_inputs(*paired(only_report), only_report, alpha=0.05)
    assert none.main is None and none.public_bench is None and none.main_cand == []


def test_expected_power_matches_the_plan():
    p = target.expected_power(1000)
    assert p["se"] == pytest.approx(0.01225, abs=1e-4)  # PLAN §7: n = 1,000 gives about 1.2pp
    assert p["min_detectable_diff"] > p["noninferiority_margin"] > p["se"]
    assert target.expected_power(4000)["se"] == pytest.approx(p["se"] / 2)
    with pytest.raises(ValueError):
        target.expected_power(0)


# --- training filter ----------------------------------------------------------------------

def novel(k: int) -> str:
    return (f"Write a function that receives a list of {k + 2} integers and returns the indices of every element "
            f"that is strictly larger than both of its neighbours, treating the ends as having one neighbour. "
            f"Variant {k} also asks for the sum of those peaks modulo {97 + k}.")


def test_training_filter_drops_near_duplicates_of_every_role_silently(tmp_path, capsys):
    add_bench(tmp_path)
    by_role = {role: plugins.load_items("mine", role=role) for role in ("steer", "gate", "sealed")}
    copies = [by_role["steer"][0].source_text, by_role["gate"][0].source_text.upper(),
              "Here is a task I made up. " + by_role["sealed"][0].source_text + " Show your reasoning."]
    fresh = [novel(k) for k in range(5)]
    mixed = [fresh[0], copies[0], fresh[1], copies[1], fresh[2], copies[2], fresh[3], fresh[4]]
    out = target.training_filter(mixed)
    assert out.kept == fresh and out.n_in == 8 and out.n_dropped == 3
    assert {f.name for f in dataclasses.fields(out)} == {"kept", "n_in", "n_dropped"}  # nothing about which or why
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    tasks = [{"prompt": copies[0], "id": 1}, {"prompt": fresh[0], "id": 2}]
    assert target.training_filter(tasks).kept == [tasks[1]]
    with_answer = target.training_filter(tasks, text_of=lambda t: "an unrelated remark about tides and moons " * 3)
    assert with_answer.kept == tasks and target.training_filter([]).kept == []


def test_training_index_covers_bundled_user_and_canaries(tmp_path):
    add_bench(tmp_path, canary="MINE-CANARY-7f3a9c21-do-not-train")
    index = target.training_index()
    assert index.coverage["mine"] == 240 and index.coverage["aime_2025"] == 0  # bundled data was never fetched
    assert index.blocks("some text that carries mine-canary-7f3a 9c21-do-not-train inside")
    assert not index.blocks(novel(1))
    assert index.blocks(f"x {dedup.GPQA_CANARY} y")
    sample = plugins.load_items("mine")[5].source_text
    assert index.is_near(sample) and index.is_near(sample, threshold=0.5, min_item_hits=4)  # PublicIndex's signature
    assert target.training_index() is index  # cached until the registry changes
    add_bench(tmp_path, "second", recs=[{"id": "z", "prompt": novel(1), "answer": 1}])
    assert target.training_index() is not index and target.training_index().blocks(novel(1))
    assert not index.blocks(novel(1))


def test_training_filter_covers_installed_benchmarks_that_cannot_be_read_here(tmp_path):
    root = tmp_path / "bench"
    bench = add_bench(tmp_path)
    spec = plugins.registered("mine").spec
    sample = bench.load()[11].source_text
    plugins.install(spec, tmp_path / "src_mine" / "items.jsonl", root, private=True)
    # 1. the benchmark is not registered in this process: its hashed index alone protects it
    plugins.reset()
    assert target.training_index().coverage["mine"] == 240
    assert target.training_filter([sample, novel(3)]).kept == [novel(3)]
    # 2. it is registered, but the data is not readable (the training side): the hashed index is used
    plugins.register_installed("mine", root)
    (root / "user" / "mine" / "items.jsonl").unlink()
    assert target.training_filter([sample, novel(3)]).n_dropped == 1
    # 3. neither data nor index: nothing may be passed as clean
    (root / "user_index" / "mine.idx").unlink()
    with pytest.raises(FilterUnavailable, match="neither its data nor its hashed index"):
        target.training_index(refresh=True)


def test_training_index_works_as_the_index_of_the_isolation_filter(tmp_path):
    isolation = pytest.importorskip("rsi.eval.isolation")
    add_bench(tmp_path)
    sample = plugins.load_items("mine")[20].source_text
    kept = isolation.filter_training_tasks([sample, novel(2)], index=target.training_index(), home=tmp_path / "none")
    assert kept == [novel(2)]
    # its default index is this one: the keyed hashed indexes, not the benchmark text
    assert isolation.filter_training_tasks([sample, novel(2)], home=tmp_path / "none") == [novel(2)]


def test_an_installed_benchmark_is_covered_by_its_keyed_index_without_reading_its_items(tmp_path, monkeypatch):
    """Review 4810811449: the training side reuses the admin import's hashed index; it does not
    read the benchmark text, even when the benchmark is registered here and its data is readable."""
    root = tmp_path / "bench"
    bench = add_bench(tmp_path, canary="MINE-CANARY-0b9e44c1-not-for-training")
    sample = bench.load()[11].source_text
    plugins.install(plugins.registered("mine").spec, tmp_path / "src_mine" / "items.jsonl", root)
    plugins.reset()
    plugins.register_installed("mine", root)
    real = plugins.get

    def no_items(name):  # the registered benchmark, with a load that must not be called
        b = real(name)
        return dataclasses.replace(b, load=lambda *a, **k: pytest.fail("the training side read the items"))

    monkeypatch.setattr(plugins, "get", no_items)
    index = target.training_index(refresh=True)
    assert index.coverage["mine"] == 240 and all(p.sealed for p in index.parts if len(p))
    assert index.blocks(sample) and index.blocks("x mine-canary-0b9e 44c1-not-for-training y")
    assert not index.blocks(novel(4))
    key = root / "user_index" / dedup.KEY_FILE
    assert key.stat().st_mode & 0o777 == 0o600 and (root / "user_index" / "mine.idx").stat().st_mode & 0o777 == 0o644


def test_an_unusable_index_file_stops_the_filter(tmp_path):
    root = tmp_path / "bench"
    add_bench(tmp_path)
    plugins.install(plugins.registered("mine").spec, tmp_path / "src_mine" / "items.jsonl", root)
    plugins.reset()
    idx = root / "user_index" / "mine.idx"
    blob = idx.read_bytes()
    idx.write_bytes(b"RSINEAR1" + blob[8:])  # the unkeyed format of an older version
    with pytest.raises(FilterUnavailable, match="older version.*rebuild"):
        target.training_index(refresh=True)
    idx.write_bytes(blob)
    (root / "user_index" / dedup.KEY_FILE).unlink()  # the key is gone: the hashes cannot be checked
    with pytest.raises(FilterUnavailable, match="key"):
        target.training_index(refresh=True)


def test_hashed_canaries_and_benchmarks_installed_while_running(tmp_path):
    root = tmp_path / "bench"
    assert not target.training_index().blocks(novel(5))
    add_bench(tmp_path, "late", recs=[{"id": "z", "prompt": novel(5), "answer": 1}])
    plugins.install(plugins.registered("late").spec, tmp_path / "src_late" / "items.jsonl", root)
    plugins.reset()
    assert target.training_index().blocks(novel(5))  # a new index file is read at the next call
    # canary metadata as keyed hashes (sealed with the index directory's key): no text on disk
    canaries = dedup.CanarySet(dedup.filter_key(root / "user_index"))
    canaries.add("LATE-CANARY-61f0aa2e-keep-out")
    meta = root / "user_index" / "late.json"
    meta.write_text(json.dumps({"name": "late", "canary_hashes": canaries.entries()}))
    assert "61f0aa2e" not in meta.read_text()
    assert target.training_index().blocks("so late-canary-61f0aa2e-keep-out it is")
