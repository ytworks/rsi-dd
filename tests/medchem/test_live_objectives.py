"""Exercise old ledgers, paired strategy selection and specialist retention."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

pytest.importorskip("rdkit")
pytest.importorskip("PIL")

from rsi.medchem import champion, live, online, reasoning, shadow
from rsi.medchem.common import SKILLS, digest, dumps, read, write
from rsi.medchem.syllabus import FAMILIES


def test_legacy_recipe_upgrades_only_the_complete_schema(tmp_path, monkeypatch):
    old = asdict(live.Recipe())
    for key in ("trace_mass", "thought_slots", "objective", "targets"):
        del old[key]
    assert live.Recipe.parse(dumps(old)) == live.Recipe()
    with pytest.raises(ValueError):
        live.Recipe.parse(dumps({**old, "targets": "qv"}))
    monkeypatch.setattr(live, "META", tmp_path)
    state = {"recipe": old, "last_trial": 0, "within": 0, "completed": 15}
    write(
        tmp_path / "decision.json",
        {
            "generation": 12,
            "parent_recipe": digest(old),
            "status": "adopted",
            "winner": {**old, "lr": 5e-5},
        },
    )
    assert live.recipe_for(state) == (live.Recipe(lr=5e-5), 12)
    state["within"] = 1
    assert live.recipe_for(state) == (live.Recipe(), 0)


def test_search_compares_real_changes_and_rotates_new_fields():
    recipe = live.Recipe()
    prev = {}
    for field in ("trace_mass", "thought_slots", "objective", "targets", None):
        ready = [{"origin": "self", "recipe": {"native": {"trials": [1]}}}]
        index, options = shadow.experiment_options(recipe, ready, prev)
        assert (list(options) == [field]) if field else len(options) > 1
        prev = {"experiment_index": index}
    assert "trace_mass" not in shadow.alternatives(recipe, [])
    item = SimpleNamespace(key=lambda: "example", native=None)

    def variant(**kw):
        return shadow.trial_fingerprint([[item]], replace(recipe, **kw))

    assert variant() == variant(trace_mass=0.6) == variant(thought_slots=6)
    assert variant() != variant(targets="qv")
    item.native = {"trials": [1]}
    assert variant() != variant(trace_mass=0.6)


def test_skill_regression_reduces_screening_utility():
    a = [{"family": f, "primary": 0.5} for f in FAMILIES]
    b = [
        dict(x, primary=0.2 if x["family"] in ("structure", "analogue") else 0.65)
        for x in a
    ]
    changes = shadow.skill_deltas(a, b)
    assert changes["structure"] == pytest.approx(-0.3)
    assert shadow.regression_cost(changes) == pytest.approx(0.075)


def test_verified_loss_masses_retain_opening_and_balance_groups():
    pytest.importorskip("torch")
    for ratio in (0.25, 0.40, 0.60):
        weights = reasoning.partition(19, 10, ratio)
        assert weights.sum().item() == pytest.approx(1)
        assert weights[:2].sum().item() == pytest.approx(0.1)
        assert weights[2:13].sum().item() == pytest.approx(ratio)
        assert reasoning.partition(9, 0, ratio)[2:].sum().item() == pytest.approx(0.9)
    examples = [
        SimpleNamespace(
            task=SimpleNamespace(
                kind="medchem", verifier_spec={"family": f, "skills": [s]}
            )
        )
        for f, s in (
            ("structure", "structure"),
            ("analogue", "structure"),
            ("ranking", "ranking"),
        )
    ]
    assert reasoning.example_masses(examples, "skill") == pytest.approx(
        [7 / 24, 7 / 24, 5 / 12]
    )
    assert reasoning.example_masses(examples, "family") == pytest.approx([1 / 3] * 3)


def test_lora_selection_freezes_weights_and_adamw_moments():
    torch = pytest.importorskip("torch")
    from rsi.train.adapter_convert import ATTN_MODULES

    params = {
        f"model.layers.2.{name}.lora_A.default.weight": torch.nn.Parameter(
            torch.ones(2)
        )
        for name in ATTN_MODULES
    }
    optimizer = torch.optim.AdamW(list(params.values()), lr=0.01, weight_decay=0.5)
    for target, count in (("all", 5), ("attention", 4), ("qv", 2)):
        previous = [p.detach().clone() for p in params.values()]
        for p in params.values():
            p.grad = torch.ones_like(p)
        assert reasoning.mask_gradients(params, target) == count
        optimizer.step()
        assert (
            sum(
                not torch.equal(x, p)
                for x, p in zip(previous, params.values(), strict=True)
            )
            == count
        )
    assert [int(optimizer.state[p]["step"]) for p in params.values()] == [3, 2, 3, 2, 1]


def test_previous_family_winner_survives_specialist_change(tmp_path):
    path = tmp_path / "registry.json"
    s = champion._new("test")
    k1, k2 = digest(12), digest(32)

    def scores(first, other):
        return {str(i): [0, first if i % 8 == 0 else other] for i in range(64)}

    s.update(
        specialists=dict.fromkeys(SKILLS, k1), general=k1, scores={k1: scores(1, 0.1)}
    )
    champion._save(path, s)
    s.update(
        specialists=dict.fromkeys(SKILLS, k2),
        general=k2,
        last_probe={"step": 32, "primary_by_family": {"structure": 0.5}},
    )
    s["scores"][k2] = scores(0.5, 1)
    champion._save(path, s)
    registry = read(path)
    assert set(registry["pins"]) == {k1, k2}
    assert registry["review_bank"]["structure"] == {
        "key": k1,
        "credit": 1,
        "sources": 8,
        "gap": 0,
        "probe_count": 1,
        "probe_sources": 2,
        "probe_step": 32,
    }
    assert registry["review_bank"]["analogue"]["key"] == k2
    assert (
        online.Worker.who(
            SimpleNamespace(registry=tmp_path), "historical", "structure", "structure"
        )
        == k1
    )

    s["last_probe"] = {
        "step": 44,
        "start": 16,
        "primary_by_family": {"structure": 0.25},
    }
    champion._save(path, s)
    assert s["review_bank"]["structure"]["gap"] == 0.625
    assert s["review_bank"]["analogue"]["probe_count"] == 0


def test_shadow_hands_off_public_selection_without_waiting_on_trainer(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(live, "META", tmp_path)

    def owners():
        return [
            i for i in range(5) if online.Worker.selecting(SimpleNamespace(replica=i))
        ]

    assert owners() == [4]
    write(tmp_path / "drain.json", {"generation": 15})
    assert owners() == [2]
    (tmp_path / "drain.json").unlink()
    assert owners() == [4]
