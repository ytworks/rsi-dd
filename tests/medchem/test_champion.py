"""Public solver selection uses immutable tasks and never writes to a student."""

from collections import Counter, defaultdict
from contextlib import contextmanager

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import champion as c
from rsi.medchem.common import SKILLS, config, digest, dumps, read, write
from rsi.medchem.model_registry import read_registry, specialist_assignment


@pytest.fixture(scope="module")
def records():
    return [
        {
            "group": f"dev-source-{i}",
            "compounds": [
                {"smiles": "C" * j + "C1CCCCC1", "value": j} for j in range(4)
            ],
            "endpoint": "LogD",
            "unit": "log10",
        }
        for i in range(64)
    ]


class Public:
    def __init__(self, path, cfg, records):
        self.path = path
        self.records = records
        self.cfg = cfg
        self.asked = defaultdict(list)
        self.pins = set()
        self.outcome = lambda key, task, *_: key != "M0"
        self.truncated = False

    @contextmanager
    def pin(self, keys):
        assert not self.pins
        self.pins = set(keys)
        try:
            yield
        finally:
            self.pins.clear()

    def ask(self, key, queries):
        assert key in self.pins and 0 < len(queries) <= 16
        replies = []
        for task, seed, extra in queries:
            assert not extra and task.group_id.startswith("dev-source-")
            self.asked[key].append((task.task_id, seed))
            passed = self.outcome(key, task, seed)
            replies.append(
                {
                    "answer": dumps(task.verifier_spec["expected"])
                    if passed
                    else "bad_response",
                    "reasoning": "forbidden-thought",
                    "tokens": 7000 if passed else 12,
                    "reasoning_tokens": 0 if not passed else 6900,
                    "truncated": self.truncated,
                }
            )
        return replies

    def tick(self, step):
        latest = {"key": digest(step) if step else "M0", "step": step}
        return c.run_once(self.path, latest, self.records, self.cfg, self.ask, self.pin)

    @property
    def reg(self):
        return read_registry(self.path)

    def finish(self, step):
        for _ in range(36):
            if not self.tick(step):
                return
        pytest.fail("selection did not reach idle state")


@pytest.fixture
def pub(tmp_path, records):
    return Public(tmp_path, config(), records)


def test_all_slices_balanced_and_source_disjoint():
    assert sorted(c.ORDER) == list(range(64))
    for i in range(0, 64, 16):
        chunk = c.ORDER[i : i + 16]
        assert Counter(x % 8 for x in chunk) == dict.fromkeys(range(8), 2)
        assert len({(x % 4, (x // 16) % 2, (x // 8) % 2) for x in chunk}) == 16


def test_bootstrap_frozen_incumbent_and_specialists(pub):
    assert pub.reg["teaching"] == pub.reg["curriculum"] == "M0"
    assert pub.tick(0)
    assert not pub.tick(0)
    assert pub.reg["last_probe"]["n"] == 16
    assert pub.reg["last_probe"]["reasoning_tokens"] == 0
    assert pub.tick(15)
    assert pub.reg["candidate"] == digest(15)
    assert pub.reg["pins"] == sorted(["M0", digest(15)])
    assert pub.reg["general"] == "M0"
    assert pub.reg["stage"] == "full"
    pub.finish(15)
    key = digest(15)
    assert pub.reg["general"] == pub.reg["teaching"] == key
    assert pub.reg["specialists"] == dict.fromkeys(SKILLS, key)
    assert pub.reg["last_decision"]["status"] == "adopted"
    assert pub.reg["last_decision"]["metrics"]["n"] == 64
    assert pub.reg["last_decision"]["blind_credit"] == 1
    assert pub.reg["last_probe"]["reasoning_tokens"] == 6900
    assert pub.asked[key] == pub.asked["M0"]
    assert len(set(pub.asked[key])) == 64
    assert pub.reg["pins"] == [key]
    assert not pub.tick(26)
    assert not pub.pins
    literal = (pub.path / "registry.json").read_text()
    for phrase in (
        "dev-source-",
        "bad_response",
        "forbidden-thought",
        "smiles",
        "verifier_spec",
    ):
        assert phrase not in literal
    assert "scores" not in pub.reg

    pub.truncated = True
    assert pub.tick(27)
    assert pub.reg["last_decision"]["status"] == "screened"
    assert pub.reg["last_probe"]["truncated"] == 1
    assert pub.reg["last_probe"]["credit"] == 0
    assert pub.reg["general"] == key
    assert len(pub.asked[key]) == 64
    assert pub.reg["pins"] == [key]


def test_solver_is_independent_from_educators_and_specialists(pub):
    # An overall weaker model can be strictly better at a single skill.
    pub.outcome = lambda k, t, _: (
        (k == "M0") != (t.verifier_spec["skills"][0] == "structure")
    )
    pub.finish(12)
    key = digest(12)
    assert pub.reg["general"] == "M0"
    assert pub.reg["last_decision"]["promoted"] == ["structure"]
    assert pub.reg["specialists"]["structure"] == key
    assert pub.reg["specialists"]["ranking"] == "M0"
    assert set(pub.reg["pins"]) == {"M0", key}
    teacher = digest(7)
    write(pub.path / "educators.json", {"teaching": teacher, "pins": [teacher]})
    assert pub.reg["teaching"] == teacher and pub.reg["curriculum"] == "M0"
    assert set(pub.reg["pins"]) == {"M0", key, teacher}
    pub.outcome = lambda *_: True
    pub.finish(24)
    assert pub.reg["general"] == pub.reg["curriculum"] == digest(24)
    assert pub.reg["teaching"] == teacher
    assert pub.reg["specialists"]["structure"] == key
    write(pub.path / "educators.json", {"teaching": "../bad"})
    with pytest.raises(ValueError):
        _ = pub.reg


@pytest.mark.parametrize("reproducible", [True, False])
def test_marginal_result_needs_matched_retest(pub, reproducible):
    first = {}

    def outcome(key, t, seed):
        if key == "M0" or t.group_id != "dev-source-0":
            return False
        return first.setdefault(key, seed) == seed or reproducible

    pub.outcome = outcome
    pub.finish(12)
    key = digest(12)
    assert pub.asked[key] == pub.asked["M0"]
    assert len(set(pub.asked[key])) == 128
    assert pub.reg["general"] == (key if reproducible else "M0")
    assert pub.reg["specialists"]["structure"] == (key if reproducible else "M0")
    report = pub.reg["last_decision"]["comparisons"]["general"]
    assert report["delta"] == 1 / 64
    assert report["retest_delta"] == int(reproducible) / 64
    assert report["n"] == 64


def test_probe_queue_is_bounded_without_starving_full_comparisons(pub):
    assert pub.tick(1)
    assert pub.tick(2)
    assert pub.tick(20)
    assert pub.tick(40)
    assert pub.reg["queued"] == digest(40)
    assert pub.reg["candidate"] == digest(2)
    assert pub.tick(60)
    assert pub.tick(80)
    assert digest(40) not in pub.reg["pins"]
    assert pub.reg["queued"] == digest(80)
    assert pub.reg["candidate"] == digest(2)
    assert len(pub.asked[digest(2)]) == 48
    pub.finish(80)
    assert pub.reg["general"] == digest(2)
    assert pub.reg["last_decision"]["status"] == "retained"
    assert pub.reg["last_decision"]["key"] == digest(80)
    assert len(pub.asked[digest(2)]) == 64
    assert len(read(pub.path / "registry.json")["scores"]) == 1


def test_failed_slice_preserves_pins_and_restarts_without_duplicate_scores(pub):
    assert pub.tick(0)
    assert pub.tick(12)
    prev = pub.reg
    with pytest.raises(ValueError, match="zip"):
        c.run_once(
            pub.path,
            {"step": 12, "key": digest(12)},
            pub.records,
            pub.cfg,
            lambda *_: [],
            pub.pin,
        )
    assert not pub.pins and pub.reg == prev
    restarted = Public(pub.path, pub.cfg, pub.records)
    restarted.finish(12)
    for model in ["M0", digest(12)]:
        assert len(set(pub.asked[model] + restarted.asked[model])) == 64
    assert restarted.reg["general"] == digest(12)


def test_reject_wrong_or_changed_public_cohort(pub):
    orig = pub.records
    pub.records = [orig[0]] * 64
    with pytest.raises(ValueError, match="distinct"):
        pub.tick(12)
    pub.records = [dict(orig[0], split="gate"), *orig[1:]]
    with pytest.raises(ValueError, match="train_dev"):
        pub.tick(12)
    pub.records = orig
    assert pub.tick(12)
    pub.records = orig[::-1]
    with pytest.raises(ValueError, match="configuration"):
        pub.tick(12)


def test_rolling_probes_rotate_distinct_sources_and_drop_old_scores(pub):
    pub.finish(12)
    incumbent = digest(12)
    assert len(pub.reg["probe_history"]) == 1
    assert pub.reg["review_bank"]["structure"]["gap"] == 0
    pub.outcome = lambda *_: False
    for step, start, gap in [
        (24, 16, 0.5),
        (36, 32, 2 / 3),
        (48, 48, 0.75),
        (60, 0, 1),
    ]:
        pub.finish(step)
        # Screening and larger contests use the exact same (source, seed) pairs.
        assert pub.asked[digest(step)][:16] == pub.asked[incumbent][start : start + 16]
        assert pub.reg["last_probe"]["start"] == start
        assert pub.reg["pins"] == [incumbent]
        for row in pub.reg["review_bank"].values():
            assert row["probe_count"] == min(4, step // 12)
            assert row["probe_sources"] == 2 * row["probe_count"]
            assert row["gap"] == pytest.approx(gap)
    assert [p["step"] for p in pub.reg["probe_history"]] == [24, 36, 48, 60]
    assert all(
        set(p) == {"step", "start", "primary_by_family"}
        for p in pub.reg["probe_history"]
    )
    assert len(pub.asked[incumbent]) == 64


def test_legacy_registry_upgrades_on_next_probe_and_keeps_active_panel(pub):
    pub.finish(12)
    path = pub.path / "registry.json"
    old = read(path)
    del old["probe_history"], old["last_probe"]["start"]
    write(path, old)
    assert pub.tick(24)
    assert [p["start"] for p in pub.reg["probe_history"]] == [0, 16]
    assert pub.reg["candidate_start"] == 16
    assert pub.tick(36)  # Complete a full comparison slice on step 24.
    assert pub.tick(36)  # Queue a newer panel.
    assert pub.reg["candidate_start"] == 16
    assert pub.reg["last_probe"]["start"] == 32
    pub.finish(36)
    assert [p["step"] for p in pub.reg["probe_history"]] == [12, 24, 36]
    for step in (24, 36):
        assert sorted(pub.asked[digest(step)]) == sorted(pub.asked[digest(12)])


def test_repeated_warmup_panel_and_changed_teacher_are_matched(tmp_path):
    path = tmp_path / "registry.json"
    state = c._new("suite")
    state["scores"]["M0"] = {str(i): [0, 0.5] for i in range(64)}
    for step, start, value in ((12, 0, 0), (24, 0, 0.5), (36, 16, 0)):
        state["last_probe"] = {
            "step": step,
            "start": start,
            "primary_by_family": {"structure": value},
        }
        c._save(path, state)
        if start == 0:
            assert state["review_bank"]["structure"]["gap"] == 0
    entry = state["review_bank"]["structure"]
    assert (entry["probe_count"], entry["probe_sources"], entry["gap"]) == (3, 4, 0.25)
    # The new specialist beats the bank over all eight sources. On the
    # two observed panels it matches the student exactly. Do not mix tenures.
    key = digest(48)
    state["specialists"]["structure"] = key
    state["scores"][key] = {str(i): [0, (0.5, 0, 1, 1)[i // 16]] for i in range(64)}
    c._save(path, state)
    entry = state["review_bank"]["structure"]
    assert entry["key"] == key and entry["gap"] == 0
    assert len(state["probe_history"]) == 3


def test_pre_upgrade_active_candidate_keeps_first_panel_after_new_probe(pub):
    pub.finish(12)
    path = pub.path / "registry.json"
    # Emulate an ongoing comparison from the last fixed-panel registry.
    previous = read(path)
    previous["candidate"] = digest(24)
    previous["candidate_step"] = previous["last_step"] = 24
    previous["probes"] = previous["candidate_ordinal"] = 2
    previous["scores"][digest(24)] = {
        str(i): previous["scores"][digest(12)][str(i)] for i in range(16)
    }
    previous["pins"].append(digest(24))
    previous["last_probe"].update(step=24, key=digest(24))
    del previous["last_probe"]["start"], previous["probe_history"]
    write(path, previous)
    assert pub.tick(36)
    assert pub.reg["last_probe"]["start"] == 16
    pub.finish(36)
    assert sorted(pub.asked[digest(24)]) == sorted(pub.asked[digest(12)][16:])
    assert [p["step"] for p in pub.reg["probe_history"]] == [24, 36]


def test_probe_lane_restarts_only_unfinished_cells_and_pins_endpoint(pub):
    def tick(step, *, assist=False, ask=pub.ask):
        latest = {
            "step": step,
            "key": digest(step),
            "parallel": True,
            "assist": assist,
            "boundaries": []
            if step < 24
            else [{"generation": 1, "key": digest(24), "step": 24}],
        }
        return c.run_once(
            pub.path, latest, pub.records, pub.cfg, ask, pub.pin, enhanced=True
        )

    assert tick(12) and tick(12)
    assert pub.reg["candidate"] == digest(12)
    before = pub.reg

    def streamed(key, queries, save):
        for i, reply in enumerate(pub.ask(key, queries[:3])):
            save(i, reply)
        raise TimeoutError

    def interrupted(*args):
        raise AssertionError

    interrupted.stream = streamed
    with pytest.raises(TimeoutError):
        tick(40, assist=True, ask=interrupted)
    assert pub.reg == before
    assert read(pub.path / "parallel.pins.json")["pins"] == [digest(24)]
    assert len(read(pub.path / "parallel-cells.json")) == 3
    assert tick(40, assist=True)
    assert len(set(pub.asked[digest(24)])) == len(pub.asked[digest(24)]) == 16
    assert tick(40)
    assert not (pub.path / "parallel.pins.json").exists()
    assert pub.reg["candidate"] == digest(12)
    assert pub.reg["waiting"][0]["generation"] == 1
    assert tick(40, assist=True)
    assert tick(40)
    assert {digest(24), digest(40)} <= set(pub.reg["pins"])
    assert pub.reg["queued"] == digest(24)


def test_broad_solver_published_before_family_confirmation(pub):
    for _ in range(12):
        assert c.run_once(
            pub.path,
            {"key": digest(12), "step": 12},
            pub.records,
            pub.cfg,
            pub.ask,
            pub.pin,
            enhanced=True,
        )
        if pub.reg["stage"] == "confirm":
            break
    assert pub.reg["stage"] == "confirm"
    assert pub.reg["candidate"] == pub.reg["general"] == digest(12)
    assert pub.reg["role_decisions"]["general"]["previous"] == "M0"
    assert pub.reg["teaching"] == pub.reg["curriculum"] == "M0"
    assert set(pub.reg["family_teachers"].values()) == {"M0"}


def test_selector_enqueues_healthy_later_generation_then_fills_gap(pub, monkeypatch):
    from rsi.medchem import live, online

    for name in ("CKPT", "STATE", "META", "SERVE"):
        monkeypatch.setattr(live, name, pub.path / name)
    write(live.STATE / "current.json", {"inherited_generations": 5})
    for gen in (6, 7):
        row = {"generation": gen, "key": digest(gen), "step": gen * 128}
        write(live.STATE / "generations" / f"{gen:09d}.json", row)
    write(live.SERVE / "latest.json", row)

    def expose(folder):
        write(folder / "binding.json", {})
        write(folder / "vllm/adapter_config.json", {})
        write(folder / "vllm/adapter_model.safetensors", {})
        (folder / ".export.lock").touch()

    expose(live.CKPT / digest(7))
    worker = object.__new__(online.Worker)
    worker.teacher_selection, worker.registry, worker.replica = True, pub.path, 4
    worker.cfg, worker.dev, worker.claims = pub.cfg, pub.records, pub.pin

    def receive(directory, latest, *args, **kwargs):
        path = directory / "registry.json"
        state = read(path) if path.exists() else c._new("test")
        c._boundaries(state, latest)
        c._save(path, state)
        return True

    monkeypatch.setattr(c, "run_once", receive)
    assert worker.select()[1]["selection_missing_boundary"] == 1
    assert pub.reg["observed_generation"] == 5
    assert pub.reg["boundary_gaps"] == [6]
    assert [r["generation"] for r in pub.reg["boundaries"]] == [7]
    expose(live.CKPT / ".selection-cache" / digest(6))
    assert not worker.select()[1]["selection_missing_boundary"]
    worker.select()
    assert pub.reg["observed_generation"] == 7
    assert pub.reg["boundary_gaps"] == []
    assert [r["generation"] for r in pub.reg["boundaries"]] == [7, 6]
    assert {digest(6), digest(7)} <= set(pub.reg["pins"])


def test_candidate_pool_retains_skill_peak_and_endpoints():
    state = {}
    for step in range(1, 14):
        primary = dict.fromkeys(["general", *SKILLS], step / 20)
        if step == 1:
            primary["structure"] = 1
        c._retain(
            state,
            {
                "step": step,
                "key": digest(step),
                "ordinal": step,
                "generation": 1 if step == 2 else None,
                "primary": primary,
            },
        )
    assert [x["step"] for x in state["waiting"]] == [2, 1, 13]


def test_legacy_cursor_preserves_real_queue_and_skips_inherited_history():
    rows = [{"key": digest(g), "generation": g, "step": 128 * g} for g in range(1, 7)]
    state = {
        "observed_generation": 6,
        "candidate": None,
        "boundaries": [rows[2]],
        "waiting": [rows[3]],
    }
    c._boundaries(state, {"inherited_generations": 2})
    assert state["boundary_gaps"] == [5]
    c._boundaries(state, {"inherited_generations": 2, "boundaries": rows})
    assert state["observed_generation"] == 6
    assert state["boundary_gaps"] == []
    assert state["boundaries"] == [rows[2], rows[4]]
    assert state["waiting"] == [rows[3]]


def test_recovered_decided_key_closes_gap_even_while_idle(pub):
    state = c._new("test")
    state.update(
        family_teachers={},
        scores={"M0": {}},
        last_step=16,
        last_decision={"key": digest(8), "step": 8},
        boundary_head=2,
        boundary_gaps=[1],
        observed_generation=0,
    )
    path = pub.path / "registry.json"
    c._save(path, state)
    latest = {
        "step": 16,
        "key": digest(16),
        "boundaries": [{"generation": 1, "key": digest(8), "step": 8}],
    }
    assert not c._slice(
        path, state, latest, pub.records, pub.cfg, pub.ask, pub.pin, True
    )
    assert pub.reg["boundary_gaps"] == [] and pub.reg["observed_generation"] == 2
    assert not pub.asked


def test_v3_family_winner_supplies_topics_without_a_confirmed_override(pub):
    tasks = c.task_set(pub.records, "train_dev", pub.cfg["seed"])
    ordered = [tasks[i] for i in c.ORDER]
    key = digest(12)
    state = c._new("dev")
    # Older v3 registries published M0 placeholders for these two topics.
    state.update(
        learning_v3=True,
        candidate=key,
        candidate_step=12,
        family_teachers={"identity": "M0", "local_pairs": "M0"},
    )
    c._configure_families(state, ordered)

    def scores(winner):
        return {
            str(i): [
                0,
                float(topic == winner),
                False,
                False,
                False,
                1,
                0,
                {"topic": topic, "level": 1},
            ]
            for i, topic in enumerate(state["forms"])
        }

    state["scores"] = {"M0": scores(None), key: scores("identity")}
    state["confirm_scores"] = {"M0": scores(None), key: scores("local_pairs")}
    assert c.confirm_specialist(state) is None
    status = state["family_candidates"]
    assert status["analogue"]["status"] == "confirmed"
    assert status["identity"]["status"] == "unconfirmed"
    assert status["local_pairs"]["status"] == "zero_tie"
    for topic in ("identity", "local_pairs"):
        assert specialist_assignment(state, "structure", "analogue", topic) == (
            "analogue",
            key,
        )
    previous = digest(14)
    state["family_teachers"]["identity"] = previous
    state["family_teachers"]["local_pairs"] = "M0"
    c._save(pub.path / "registry.json", state)
    assert specialist_assignment(pub.reg, "structure", "analogue", "identity") == (
        "identity",
        previous,
    )
    assert specialist_assignment(pub.reg, "structure", "analogue", "local_pairs") == (
        "analogue",
        key,
    )
    # Next challenger faces the actual active teacher for each topic.
    state["scores"][previous] = scores("identity")
    state["candidate"] = digest(16)
    state["scores"][state["candidate"]] = scores(None)
    subsequent = c.family_candidates(state)
    assert subsequent["identity"]["previous"] == previous
    assert subsequent["local_pairs"]["previous"] == key


def test_v3_general_counts_secondary_smiles_and_refreshes_old_cells(pub):
    tasks = c.task_set(pub.records, "train_dev", pub.cfg["seed"])
    ordered = [tasks[i] for i in c.ORDER]
    key = digest(12)

    def ask(model, queries):
        responses = []
        for task, _, _ in queries:
            spec = task.verifier_spec
            answer = dict(spec["expected"])
            if spec["family"] == "analogue" or (
                model == "M0" and spec["family"] in ("structure", "evidence")
            ):
                answer = {}
            elif model == key and len(spec["skills"]) > 1:
                answer["smiles"] = "C"
            responses.append({"answer": dumps(answer), "tokens": 20})
        return responses

    state = c._new("dev")
    state.update(learning_v3=True, candidate=key, candidate_step=12)
    for model in ("M0", key):
        state["scores"][model] = c._measure(
            model, ask, ordered, range(64), components=True
        )
    # Pre-upgrade cell in the durable registry and an interrupted slice.
    stale = state["scores"]["M0"]["3"][:8]
    state["scores"]["M0"]["3"] = stale
    assert c._contest(state) == (("full", "M0", [3]), None)
    cache = pub.path / "slice.json"
    write(cache, {"3": stale})
    state["scores"]["M0"].update(
        c._measure("M0", ask, ordered, [3], cache=cache, components=True)
    )
    assert len(read(cache)["3"]) == 9
    work, decision = c._contest(state)
    assert work is None
    general = decision["comparisons"]["general"]
    assert general["delta"] > 0
    assert general["objectives"]["structure"] == pytest.approx((8 - 12) / 28)
    assert general["objectives"]["forecast"] == 0
    assert general["status"] == "retained_objectives"
    assert state["general"] == "M0"


def test_v3_selection_can_promote_general_and_confirm_topic_teachers(pub):
    key = digest(12)
    latest = {"key": key, "step": 12, "learning_v3": True}
    for _ in range(36):
        if not c.run_once(
            pub.path, latest, pub.records, pub.cfg, pub.ask, pub.pin, enhanced=True
        ):
            break
    assert pub.reg["general"] == key
    assert pub.reg["last_decision"]["comparisons"]["general"]["objectives"] == {
        "structure": 1,
        "forecast": 1,
    }
    for topic in ("identity", "local_pairs"):
        assert specialist_assignment(pub.reg, "structure", "analogue", topic) == (
            topic,
            key,
        )


def test_v3_general_uses_the_same_objectives_on_a_tied_margin_retest(pub):
    tasks = c.task_set(pub.records, "train_dev", pub.cfg["seed"])
    ordered = [tasks[i] for i in c.ORDER]
    key = digest(12)
    state = c._new("dev")
    state.update(learning_v3=True, candidate=key, candidate_step=12)
    # A single first-draw win requires the matched second draw. Its higher
    # overall credit comes from evidence while a structure score declines.
    for model in ("M0", key):
        rows = {}
        for i in range(128):
            spec = ordered[i % 64].verifier_spec
            point = (
                float(i == 0 or (i >= 64 and i % 8 == 5))
                if model == key
                else float(i == 64)
            )
            rows[str(i)] = [
                point,
                point,
                bool(point),
                False,
                False,
                1,
                0,
                {"topic": spec["topic"]},
                dict.fromkeys(spec["skills"], point),
            ]
        state["scores"][model] = rows
    _, decision = c._contest(state)
    result = decision["comparisons"]["general"]
    assert result["retest_delta"] > 0
    assert result["retest_objectives"]["structure"] < 0
    assert state["general"] == "M0"
