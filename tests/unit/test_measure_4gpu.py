"""scripts/measure_4gpu.py: what it counts as the first token, the prompts it sends and the counters it reads
(found on the first real measurement, 2026-12-05: reasoning streamed under `reasoning` was not seen, one
prompt per cell made the prefix cache hit 98 %, a histogram's buckets were read as preemptions)."""
import importlib.util
from pathlib import Path

import httpx

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "measure_4gpu.py"


def load():
    spec = importlib.util.spec_from_file_location("measure_4gpu", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reasoning_pieces_are_the_first_token():
    m = load()
    assert m.first_piece({"choices": [{"delta": {"reasoning": "Let me"}}]})
    assert m.first_piece({"choices": [{"delta": {"reasoning_content": "Let me"}}]})
    assert m.first_piece({"choices": [{"delta": {"content": "4"}}]})
    assert not m.first_piece({"choices": [{"delta": {"role": "assistant"}}]})
    assert not m.first_piece({"choices": [], "usage": {"completion_tokens": 3}})


def test_every_request_has_its_own_prompt_of_the_asked_length():
    m = load()
    a, b = m.prompt_for(0, 512, "t"), m.prompt_for(1, 512, "t")
    assert a != b and a.splitlines()[0] != b.splitlines()[0] and a.splitlines()[1:] == b.splitlines()[1:]


def test_counters_skip_histogram_buckets_and_sum_over_labels(monkeypatch):
    m = load()
    page = "\n".join([
        "# HELP vllm:prefix_cache_queries_total x",
        'vllm:prefix_cache_queries_total{engine="0",model_name="a"} 100',
        'vllm:prefix_cache_hits_total{engine="0",model_name="a"} 40',
        'vllm:request_num_preemptions_bucket{le="1.0"} 256',
        'vllm:request_num_preemptions_count{engine="0"} 256',
        'vllm:request_num_preemptions_sum{engine="0"} 3',
        'vllm:num_preemptions_total{engine="0"} 3',
    ])
    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(200, text=page))
    before = {k: 0.0 for k in m.metrics("http://h:1/v1")}
    after = m.metrics("http://h:1/v1")
    assert not any("_bucket{" in k for k in after)
    got = m.summed(before, after)
    assert got["prefix_cache_queries"] == 100 and got["prefix_cache_hits"] == 40
    assert got["prefix_cache_hit_rate"] == 0.4 and got["preemptions"] == 3  # the counter, not counted twice
    no_counter = {k: v for k, v in after.items() if not k.startswith("vllm:num_preemptions")}
    assert m.summed({k: 0.0 for k in no_counter}, no_counter)["preemptions"] == 3  # the histogram's sum


def test_the_connection_pool_holds_every_concurrent_request():
    m = load()
    assert m.client_limits(128).max_connections == 128  # httpx's default of 100 held 28 requests back
