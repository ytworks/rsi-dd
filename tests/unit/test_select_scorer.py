import math

import pytest

from rsi.select import metrics as M
from rsi.select import scorer as S
from rsi.select.grad_align import GradConfig
from rsi.store.schemas import Experience

COSTS = {"lora": (0.5, 0.5), "lora_sketch": (0.5, 0.5), "lora_sketch@4": (0.1, 0.1), "last_layers@4": (0.2, 0.2)}


def cfg(**kw):
    kw.setdefault("cost", S.CostModel(per_example=COSTS))
    kw.setdefault("grad", GradConfig(mode="lora"))
    return S.SelectConfig(**kw)


def test_base_score_is_the_plan_formula():
    w = S.SelectWeights(align=2.0, novelty=0.5, brevity=0.25, redundancy=9.0, harm=3.0)
    assert S.base_score(w, align=0.4, harm=0.1, novelty=0.6, brevity=0.8) == pytest.approx(
        2.0 * 0.4 + 0.5 * 0.6 + 0.25 * 0.8 - 3.0 * 0.1)
    # a negative harm (aligned with the retain set) earns nothing unless clipping is off
    assert S.base_score(w, 0.4, -0.2, 0.6, 0.8) == pytest.approx(1.3)
    assert S.base_score(w, 0.4, -0.2, 0.6, 0.8, clip_harm=False) == pytest.approx(1.3 + 0.6)


def test_n_to_select():
    assert S.n_to_select(10, 0.5, None) == 5
    assert S.n_to_select(11, 0.5, None) == 6     # ceil
    assert S.n_to_select(10, 0.3, None) == 3     # no float round-up of 0.3 * 10
    assert S.n_to_select(10, 0.5, 2) == 2
    assert S.n_to_select(10, None, 99) == 10
    assert S.n_to_select(0, 0.5, 3) == 0


def test_score_and_select_scores_fit_the_experience_record():
    ids = ["a", "b", "c", "d"]
    sim = [[1, .95, 0, 0], [.95, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    res = S.score_and_select(ids, align=[0.9, 0.85, 0.6, -0.2], harm=[0.0, 0.0, 0.1, 0.3],
                             novelty=[1.0] * 4, brevity=[1.0, 1.0, 0.5, 1.0], cfg=cfg(top_fraction=0.5),
                             sim_row=lambda j: sim[j], extra={"loss": [1.0, 2.0, 3.0, float("nan")]})
    assert res.order == [0, 2] and res.selected == [True, False, True, False]
    assert res.rank == [0, None, 1, None]
    w = S.SelectWeights()
    want_b = w.align * 0.85 + w.novelty + w.brevity - w.redundancy * 0.95
    assert res.scores[1] == pytest.approx({"align": 0.85, "harm": 0.0, "novelty": 1.0, "brevity": 1.0,
                                           "redundancy": 0.95, "select": want_b, "loss": 2.0})
    assert res.scores[3]["loss"] == 0.0          # non-finite values never reach the record
    for i, row in enumerate(res.scores):
        assert set(S.SCORE_KEYS) <= set(row) and all(isinstance(v, float) for v in row.values())
        exp = Experience(exp_id=ids[i], task_id="t", student_attempt_ids=(), teacher_attempt_id="x",
                         teacher_cost_tokens=0, scores=row, selected=res.selected[i])
        assert exp.scores["select"] == row["select"]
    assert res.experience_scores()["a"] is res.scores[0]
    assert res.records(["t0", "t1", "t2", "t3"])[2] == {"id": "c", "task_id": "t2", "scores": res.scores[2],
                                                         "selected": True, "rank": 1}
    assert res.report["n_selected"] == 2 and res.report["target_k"] == 2


def test_score_and_select_respects_eligibility_top_k_and_lengths():
    ids = ["a", "b", "c"]
    kw = {"align": [0.9, 0.5, 0.1], "harm": [0.0] * 3, "novelty": [0.0] * 3, "brevity": [0.0] * 3}
    res = S.score_and_select(ids, cfg=cfg(top_fraction=1.0), eligible=[False, True, True], **kw)
    assert res.order == [1, 2] and res.scores[0]["align"] == 0.9
    assert S.score_and_select(ids, cfg=cfg(top_fraction=None, top_k=1), **kw).order == [0]
    assert S.score_and_select(ids, cfg=cfg(top_fraction=1.0, min_score=0.3), **kw).order == [0, 1]
    with pytest.raises(ValueError):
        S.score_and_select(ids, cfg=cfg(), align=[0.1], harm=[0.0] * 3, novelty=[0.0] * 3, brevity=[0.0] * 3)


def test_budget_requested_mode_fits():
    c = cfg()
    cand, ref = [1000] * 10, [1000] * 4           # 1.0 s per example with "lora"
    p = S.plan_budget(c, cand, ref, budget_s=None)
    assert (p.fallback, p.n_score, p.grad.key) == ("none", 10, "lora") and p.est_s == pytest.approx(14.0)
    p = S.plan_budget(c, cand, ref, budget_s=14.0)
    assert p.fallback == "none" and p.requested_est_s == pytest.approx(14.0)
    # model load counts against the budget
    assert S.plan_budget(c, cand, ref, budget_s=14.0, overhead_s=1.0).fallback != "none"


def test_budget_falls_back_to_the_cheaper_mode_and_records_it():
    c = cfg(fallback_plans=(GradConfig(mode="last_layers"), GradConfig(mode="lora_sketch", lora_layers=4)))
    cand, ref = [1000] * 10, [1000] * 4
    p = S.plan_budget(c, cand, ref, budget_s=6.0)  # last_layers@4: 0.4 * 14 = 5.6 s
    assert (p.fallback, p.grad.key, p.n_score) == ("cheaper_mode", "last_layers@4", 10)
    assert p.est_s == pytest.approx(5.6) and p.requested_est_s == pytest.approx(14.0)
    assert "lora" in p.reason and "last_layers@4" in p.reason
    p = S.plan_budget(c, cand, ref, budget_s=3.0)  # only lora_sketch@4 fits: 0.2 * 14 = 2.8 s
    assert (p.fallback, p.grad.key) == ("cheaper_mode", "lora_sketch@4")
    assert p.to_dict()["grad"] == "lora_sketch@4"


def test_budget_falls_back_to_cluster_representatives_then_to_nothing():
    c = cfg(fallback_plans=(GradConfig(mode="lora_sketch", lora_layers=4),), min_representatives=3)
    cand, ref = [1000] * 100, [1000] * 10          # cheapest: 0.2 s each, references 2 s
    p = S.plan_budget(c, cand, ref, budget_s=10.0)
    assert (p.fallback, p.grad.key, p.n_score) == ("representatives", "lora_sketch@4", 40)
    assert p.est_s <= 10.0 + 1e-9
    p = S.plan_budget(c, cand, ref, budget_s=10.0, overhead_s=4.0)
    assert p.n_score == 20
    p = S.plan_budget(c, cand, ref, budget_s=2.5)  # 2 representatives < min_representatives
    assert (p.fallback, p.grad, p.n_score, p.est_s) == ("no_gradient", None, 0, 0.0)
    assert S.plan_budget(c, cand, ref, budget_s=1.0).fallback == "no_gradient"  # not even the references
    # without fallback plans the requested mode itself is used for the representatives
    c = cfg(fallback_plans=(), min_representatives=3)
    p = S.plan_budget(c, cand, ref, budget_s=30.0)
    assert (p.fallback, p.grad.key, p.n_score) == ("representatives", "lora", 20)


def test_cost_model_lookup():
    cost = S.CostModel(per_example=COSTS)
    assert cost.example_s("lora_sketch@4", 2000) == pytest.approx(0.3)
    assert cost.example_s("lora@8", 1000) == pytest.approx(1.0)   # unknown layer count: the full mode's cost
    with pytest.raises(KeyError):
        cost.example_s("last_layers@2", 1000)
    default = S.CostModel()
    assert {"lora", "lora_sketch", "last_layers@4", "lora_sketch@4"} <= set(default.per_example)


def test_config_from_strategy_params():
    c = S.SelectConfig.from_params({"w_align": 2, "w_harm": 0.1, "top_fraction": 0.3, "mode": "b",
                                    "last_layers": 2, "sketch_dim": 1024, "sketch_seed": 5,
                                    "fallback_modes": ["c@4"], "redundancy_sources": ["ngram"]})
    assert c.weights == S.SelectWeights(align=2.0, harm=0.1)
    assert (c.grad.mode, c.grad.last_layers, c.grad.sketch_dim, c.grad.seed) == ("last_layers", 2, 1024, 5)
    assert c.fallback_plans == (GradConfig(mode="lora_sketch", lora_layers=4, sketch_dim=1024, seed=5),)
    assert c.top_fraction == 0.3 and c.redundancy_sources == ("ngram",)
    assert S.SelectConfig.from_params({}) == S.SelectConfig()
    # the default is the cheapest measured plan; a bare mode name means the full mode
    assert S.SelectConfig().grad.key == "lora@4" and S.SelectConfig().fallback_plans[0].key == "lora@4"
    assert S.SelectConfig.from_params({"sketch_dim": 64}).grad == GradConfig(mode="lora", lora_layers=4, sketch_dim=64)
    assert S.SelectConfig.from_params({"mode": "a"}).grad.key == "lora"
    assert S.SelectConfig.from_params({"mode": "c@2"}).grad.key == "lora_sketch@2"
    with pytest.raises(ValueError):
        S.SelectConfig.from_params({"w_aling": 1})
    with pytest.raises(ValueError):
        S.SelectConfig(top_fraction=0.0)
    with pytest.raises(ValueError):
        S.SelectConfig(redundancy_sources=("embedding",))


def test_metrics():
    assert M.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert M.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert M.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)
    assert M.ranks([10, 20, 10, 30]) == [1.5, 3.0, 1.5, 4.0]
    assert M.spearman([1, 1, 1], [1, 2, 3]) == 0.0
    assert M.auc([3, 4], [1, 2]) == 1.0 and M.auc([1, 2], [3, 4]) == 0.0
    assert M.auc([3, 4], [1, 2, 3]) == pytest.approx(5.5 / 6)
    assert M.auc([1.0], [1.0]) == 0.5
    with pytest.raises(ValueError):
        M.auc([], [1])
    a, b = M.fit_line([1000, 2000, 3000], [0.7, 1.2, 1.7])
    assert (a, b) == (pytest.approx(0.2), pytest.approx(0.0005))
    assert M.fit_line([5, 5], [1.0, 3.0]) == (2.0, 0.0)
    assert M.overlap(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3) and M.overlap([], []) == 1.0
    assert math.isclose(M.pearson([1, 2, 3], [2, 4, 7]), 5 / math.sqrt(2 * 38 / 3), abs_tol=1e-12)
