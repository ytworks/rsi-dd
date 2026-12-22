"""Formal experiments: the evaluation replicas must be other servers than the training side's (review
4810811464). URLs are compared as the inference client reaches them, and the server instance behind
each URL is asked at start-up (rsi.serve.identity)."""
import json
import subprocess
from pathlib import Path

import pytest

from rsi import cli
from rsi.orchestrator.config import ExperimentSpec, load_experiment
from rsi.serve import identity
from rsi.serve.client import Client, endpoint, normalize_url

REPO = Path(__file__).resolve().parents[2]
TRAIN = "http://127.0.0.1:8000/v1"


def metrics(created: float, start: float = 1.7964511617e09, extra: str = "") -> str:
    """A vLLM /metrics text: counters registered at `created`, the process started at `start`."""
    return (f"# HELP process_start_time_seconds Start time\nprocess_start_time_seconds {start!r}\n"
            f'vllm:num_preemptions_created{{engine="0",model_name="m"}} {created!r}\n'
            f'vllm:prompt_tokens_created{{engine="0",model_name="m"}} {created + 1e-5!r}\n'
            f'http_requests_created{{handler="/v1/models"}} {created + 30!r}\n{extra}')


# ------------------------------------------------------------------ the client's normalisation

def test_the_client_and_the_check_normalise_a_url_the_same_way():
    assert normalize_url(" http://127.0.0.1:8000/v1/ ") == TRAIN
    c = Client([f"{TRAIN}/", "http://127.0.0.1:8001/v1"])
    assert list(c.in_flight()) == [TRAIN, "http://127.0.0.1:8001/v1"]  # what the client keeps and sends to
    # what its requests reach: scheme and host in lower case, the default port filled in, dot segments resolved
    assert endpoint(f"{TRAIN}/") == endpoint(TRAIN) == ("http", "127.0.0.1", 8000, "/v1")
    assert endpoint("HTTP://Eval-Host/v1/./") == endpoint("http://eval-host:80/v1") == ("http", "eval-host", 80, "/v1")
    assert endpoint("https://h/v1")[2] == 443
    with pytest.raises(ValueError):
        endpoint("ftp://h/v1")


def test_same_server_by_url_trailing_slash_and_loopback_aliases():
    assert identity.same_server(TRAIN, f"{TRAIN}/")  # the reproduction of the review
    for alias in ("http://localhost:8000/v1", "http://LOCALHOST:8000/", "http://[::1]:8000/v1", "http://127.0.0.2:8000",
                  "http://0.0.0.0:8000/v1", "http://[::ffff:127.0.0.1]:8000/v1", "http://api.localhost:8000/v1"):
        assert identity.same_server(TRAIN, alias), alias
    assert identity.server_key("http://127.0.0.1:8000/other") == identity.server_key(TRAIN)  # a path is no other server
    assert not identity.same_server(TRAIN, "http://127.0.0.1:8100/v1")
    assert not identity.same_server(TRAIN, "http://10.0.0.5:8000/v1")  # an alias the URL cannot show: asked at start-up


# ------------------------------------------------------------------ formal_problems (static)

@pytest.fixture
def e9(monkeypatch):
    monkeypatch.setenv("RSI_REPLICA_URLS", TRAIN)
    return load_experiment("E9")


@pytest.mark.parametrize("ev", [f"{TRAIN}/", "http://localhost:8000/v1", "http://LocalHost:8000", "http://[::1]:8000/v1/"])
def test_a_formal_experiment_refuses_the_training_server_under_another_spelling(e9, monkeypatch, ev):
    monkeypatch.setenv(cli.EVAL_REPLICAS_ENV, ev)
    assert cli.formal_problems(e9, ["evolving"]) == [f"arm evolving: the evaluation replicas {ev} also generate and train"]
    with pytest.raises(Exception, match="also generate and train"):
        cli.experiment_commands(e9)


def test_truly_different_replicas_pass_and_the_plan_checks_their_instances_at_start_up(e9, monkeypatch):
    monkeypatch.setenv(cli.EVAL_REPLICAS_ENV, "http://127.0.0.1:8100/v1/, http://127.0.0.1:8101/v1")
    reps: dict = {}
    assert cli.formal_problems(e9, ["evolving", "fixed", "branch-points"], replicas=reps) == []
    assert reps == {"eval": ["http://127.0.0.1:8100/v1/", "http://127.0.0.1:8101/v1"], "train": [TRAIN]}
    cmds = cli.experiment_commands(e9)
    assert cmds[0] == cli.FORMAL_PREFLIGHT
    assert cmds[1] == [*cli.REPLICA_PREFLIGHT, "--eval", "http://127.0.0.1:8100/v1/,http://127.0.0.1:8101/v1",
                       "--train", TRAIN]
    # an experiment whose chosen arms run no generation has no evaluation servers to check
    assert [c for c in cli.experiment_commands(e9, "branch-points") if c[:3] == cli.REPLICA_PREFLIGHT] == []
    monkeypatch.setenv(cli.EVAL_REPLICAS_ENV, "not-a-url")
    assert any("not an http(s) replica URL" in p for p in cli.formal_problems(e9, ["evolving"]))


def test_a_formal_experiment_without_a_plan_line_for_servers_it_does_not_use(monkeypatch):
    data = load_experiment("E2").model_dump(mode="json") | {"id": "X1", "formal": True, "common_eval": None}
    spec = ExperimentSpec.model_validate(data)
    monkeypatch.setenv("RSI_REPLICA_URLS", "http://h:1/v1,http://h:2/v1")
    monkeypatch.setenv(cli.EVAL_REPLICAS_ENV, "http://e:9/v1")
    _, ids, *_ = cli.experiment_commands(spec, "n1000", seeds=1)
    assert ids == [*cli.REPLICA_PREFLIGHT, "--eval", "http://e:9/v1", "--train", "http://h:1/v1,http://h:2/v1"]


# ------------------------------------------------------------------ the instance behind a URL

def test_the_instance_comes_from_when_the_server_registered_its_engine_counters():
    a, da = identity.fingerprint(metrics(1.7964516064050586e09))
    b, _ = identity.fingerprint(metrics(1.7964516021115968e09))  # started in the same 10 ms tick, loaded later
    assert a and b and a != b and "vllm-counters-created=" in da
    assert identity.fingerprint(metrics(1.7964516064050586e09, extra="vllm:foo_created 1.9e9\n"))[0] == a  # min
    assert identity.fingerprint("process_start_time_seconds 1.0\n") == (None, identity.fingerprint("")[1])
    assert identity.metrics_url("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000/metrics"
    assert identity.metrics_url("http://[::1]:8000/v1") == "http://[::1]:8000/metrics"


def fake_servers(by_origin: dict[str, str]):
    """GET <url> -> the metrics text of the server behind its origin; anything else is unreachable."""
    seen = []

    def get(url, timeout):
        seen.append(url)
        for origin, text in by_origin.items():
            if url.startswith(origin):
                return text
        raise ConnectionError(f"{url}: connection refused")

    return get, seen


def test_an_alias_the_url_cannot_show_is_caught_by_the_instance():
    # gpu-host:8000 is 10.0.0.5:8000 (a DNS name); 10.0.0.6:8000 is another server; 10.0.0.7 is down
    get, seen = fake_servers({"http://gpu-host:8000": metrics(1.1e9), "http://10.0.0.5:8000": metrics(1.1e9),
                              "http://10.0.0.6:8000": metrics(1.2e9)})
    probe = lambda u: identity.identify(u, get=get)
    assert identity.problems(["http://gpu-host:8000/v1"], ["http://10.0.0.5:8000/v1"]) == []  # the URLs look different
    found = identity.problems(["http://gpu-host:8000/v1"], ["http://10.0.0.5:8000/v1"], probe=probe)
    assert len(found) == 1 and "reaches the same server instance as http://10.0.0.5:8000/v1" in found[0]
    assert identity.problems(["http://10.0.0.6:8000/v1"], ["http://10.0.0.5:8000/v1"], probe=probe) == []
    assert all(u.endswith("/metrics") for u in seen)  # no model request
    down = identity.problems(["http://10.0.0.7:8000/v1"], ["http://10.0.0.5:8000/v1"], probe=probe)
    assert down and "cannot be established" in down[0]  # no identity: refused, never assumed independent
    not_vllm = identity.problems(["http://10.0.0.6:8000/v1"], ["http://10.0.0.5:8000/v1"],
                                 probe=lambda u: identity.identify(u, get=lambda url, t: "up 1\n"))
    assert len(not_vllm) == 2 and all("no vllm:*_created counter" in p for p in not_vllm)
    # the static check comes first and needs no server
    assert identity.problems([f"{TRAIN}/"], [TRAIN], probe=lambda u: pytest.fail("probed")) == [
        f"the evaluation replica {TRAIN}/ is the server {TRAIN} that generates and trains"]


def test_the_start_up_check_on_the_command_line(monkeypatch, capsys):
    texts = {"http://e:1/v1": metrics(1.5e9), "http://t:1/v1": metrics(1.5e9), "http://t:2/v1": metrics(1.6e9)}
    monkeypatch.setattr(identity, "identify",
                        lambda url, timeout=10.0: identity.ReplicaIdentity(url, *identity.fingerprint(texts[url])))
    assert identity.main(["--eval", "http://e:1/v1", "--train", "http://t:1/v1,http://t:2/v1"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["problems"] and out["identities"]["http://e:1/v1"]["instance"] == \
        out["identities"]["http://t:1/v1"]["instance"]
    texts["http://e:1/v1"] = metrics(1.7e9)
    assert identity.main(["--eval", "http://e:1/v1", "--train", "http://t:1/v1,http://t:2/v1"]) == 0


def test_eval_isolation_runs_the_check_in_the_dev_container():
    r = subprocess.run(["bash", "scripts/eval_isolation.sh", "replicas", "--eval", "http://e:9/v1", "--train",
                        "http://h:1/v1", "--dry-run"], check=False, cwd=REPO, capture_output=True, text=True, timeout=60,
                       env={"PATH": "/usr/bin:/bin", "RSI_EVAL_UID": "64020", "HOME": "/tmp"})
    assert r.returncode == 0, r.stderr
    assert "--profile dev run --rm -T dev python -m rsi.serve.identity --eval http://e:9/v1 --train http://h:1/v1" \
        in r.stderr
