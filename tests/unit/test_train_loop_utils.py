from types import SimpleNamespace

import pytest

from rsi.train import loop_utils as lu


class Inkling2LoopTextModel:  # found by class name, like the real one
    def __init__(self, passes=3):
        self.config = SimpleNamespace(loop_num_passes=passes, loop_layer_index_start=6,
                                      loop_layer_index_end=18, loop_gate_rank=64, num_hidden_layers=24)


class Wrapper:
    """Stands in for PeftModel(Inkling2LoopForConditionalGeneration(...))."""

    def __init__(self, inner=None):
        self.inner = inner

    def modules(self):
        yield self
        if self.inner is not None:
            yield self.inner


def test_check_passes():
    assert [lu.check_passes(n) for n in (1, 3, 5)] == [1, 3, 5]
    assert lu.check_passes(9, None) == 9
    for bad in (0, -1, 6):
        with pytest.raises(ValueError):
            lu.check_passes(bad)
    for bad in (True, 1.0, "1", None):
        with pytest.raises(TypeError):
            lu.check_passes(bad)


def test_get_set_and_info():
    tm = Inkling2LoopTextModel()
    model = Wrapper(tm)
    assert lu.find_text_model(model) is tm
    assert lu.get_passes(model) == 3
    assert lu.set_passes(model, 1) == 3
    assert tm.config.loop_num_passes == 1
    assert lu.loop_info(model) == {"loop_layer_index_start": 6, "loop_layer_index_end": 18,
                                   "loop_num_passes": 1, "loop_gate_rank": 64, "num_hidden_layers": 24}
    with pytest.raises(ValueError):
        lu.set_passes(model, 0)
    assert tm.config.loop_num_passes == 1  # a rejected value changes nothing


def test_loop_passes_restores_even_on_error_and_nests():
    model = Wrapper(Inkling2LoopTextModel())
    with lu.loop_passes(model, 1):
        assert lu.get_passes(model) == 1
        with lu.loop_passes(model, 5):
            assert lu.get_passes(model) == 5
        assert lu.get_passes(model) == 1
    assert lu.get_passes(model) == 3
    with pytest.raises(RuntimeError), lu.loop_passes(model, 2):
        raise RuntimeError("boom")
    assert lu.get_passes(model) == 3
    with pytest.raises(ValueError), lu.loop_passes(model, 6):
        pass
    assert lu.get_passes(model) == 3


def test_not_a_loop_model():
    with pytest.raises(TypeError):
        lu.find_text_model(Wrapper())
    with pytest.raises(TypeError):
        lu.find_lm(Wrapper())
    tm = Inkling2LoopTextModel()
    del tm.config.loop_num_passes
    with pytest.raises(TypeError):
        lu.get_passes(Wrapper(tm))


def test_layer_call_cost_model():
    assert [lu.layer_calls(p) for p in (1, 2, 3, 5)] == [24, 36, 48, 72]
    assert lu.shared_layer_calls((1, 3)) == 48 + 6
    assert lu.shared_layer_calls((3, 1, 3)) == 54
    assert lu.shared_layer_calls((3,)) == lu.layer_calls(3)
    assert lu.shared_layer_calls((1, 2, 3, 5)) == 90
    assert sum(lu.layer_calls(p) for p in (1, 2, 3, 5)) == 180
    with pytest.raises(ValueError):
        lu.shared_layer_calls(())


def test_loopcd():
    z3, z1 = [2.0, 0.5, -1.0], [1.0, 1.5, -1.0]
    assert lu.loopcd_reference(z3, z1, 0.0) == z3
    assert lu.loopcd_reference(z3, z1, 1.0) == [3.0, -0.5, -1.0]
    assert lu.loopcd_reference(z3, z1, 0.5) == [2.5, 0.0, -1.0]
    assert lu.loopcd_reference(z3, z3, 7.0) == z3  # identical passes: nothing to contrast
    assert [lu.loopcd_logits(a, b, 0.5) for a, b in zip(z3, z1)] == lu.loopcd_reference(z3, z1, 0.5)
    with pytest.raises(ValueError):
        lu.loopcd_reference([1.0], [1.0, 2.0], 1.0)


def _probe_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "probe_varloop.py"
    spec = importlib.util.spec_from_file_location("probe_varloop_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_bucket_kl():
    import math

    probe = _probe_script()
    p = {1: math.log(0.6), 2: math.log(0.3), 3: math.log(0.05)}
    assert probe.bucket_kl(p, p) == 0.0
    q = {1: math.log(0.3), 2: math.log(0.6), 9: math.log(0.05)}
    # tokens 1 and 2 are shared; everything else is one bucket of mass 0.1 on both sides
    want = 0.6 * math.log(0.6 / 0.3) + 0.3 * math.log(0.3 / 0.6)
    assert probe.bucket_kl(p, q) == pytest.approx(want, abs=1e-5)
    assert probe.bucket_kl(p, {7: -0.1}) is None
    # a list that already holds all the mass has no tail bucket
    full = {1: math.log(0.5), 2: math.log(0.5)}
    assert probe.bucket_kl(full, {1: math.log(0.9), 2: math.log(0.1)}) == pytest.approx(
        0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1), abs=1e-5)


def test_probe_linear_fit():
    probe = _probe_script()
    x = [0.0, 1.0, 2.0, 3.0]
    assert probe.linear_fit(x, [2 * v + 1 for v in x]) == {"n": 4, "pearson": 1.0, "slope": 2.0}
    assert probe.linear_fit(x, [-v for v in x])["pearson"] == -1.0
    fit = probe.linear_fit(x, [0.0, 2.0, 1.0, 3.0])
    assert fit["slope"] == pytest.approx(0.8) and 0 < fit["pearson"] < 1
    assert probe.linear_fit([1.0, 1.0], [0.0, 5.0]) == {"n": 2, "pearson": None, "slope": None}
    assert probe.linear_fit([1.0], [1.0])["slope"] is None
