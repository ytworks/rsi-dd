"""rsi.serve.passcheck: which loop pass count a replica of the variable-loop checkpoint really serves -
from the start arguments of its container and a probe, against fakes (no docker, no server)."""
import json

import pytest

from rsi.serve import passcheck as pc
from rsi.serve.testing import FakeServers, fingerprint

MODEL = "thinkingmachines/TML-d24-varloop-research"
S = ("http://127.0.0.1:8010/v1", "http://127.0.0.1:8011/v1")
T = ("http://127.0.0.1:8012/v1", "http://127.0.0.1:8013/v1")


def servers(student=1, teacher=3):
    return FakeServers({**{u: student for u in S}, **{u: teacher for u in T}}, MODEL)


def test_the_pass_count_is_read_from_the_start_arguments():
    hf = json.dumps({"text_config": {"loop_num_passes": 5, "loop_share_cache": True}})
    assert pc.passes_from_args(["serve", MODEL, "--enable-lora", "--hf-overrides", hf]) == 5
    assert pc.passes_from_args(["serve", MODEL, f"--hf-overrides={hf}"]) == 5
    assert pc.passes_from_args(["serve", MODEL, "--hf-overrides", '{"loop_num_passes": 3}']) == 3
    assert pc.passes_from_args(["serve", MODEL, "--seed=0"]) is None  # the checkpoint's default: not set
    two = ["--hf-overrides", '{"text_config": {"loop_num_passes": 3}}', "--hf-overrides", hf]
    assert pc.passes_from_args(two) == 5  # the last one wins, as in argparse
    with pytest.raises(pc.PassMismatch, match="not JSON"):
        pc.passes_from_args(["--hf-overrides", "{loop_num_passes: 3"])
    by_port = pc.containers_from_inspect(servers().inspect())
    assert sorted(by_port) == [8010, 8011, 8012, 8013]
    assert {p: c.passes for p, c in by_port.items()} == {8010: 1, 8011: 1, 8012: 3, 8013: 3}
    assert by_port[8012].running and by_port[8012].to_json()["passes_in_start_arguments"] == 3


def test_attest_then_check_records_the_verified_count(tmp_path):
    fake = servers()
    att = fake.attest({1: S, 3: T}, tmp_path)
    assert att["groups"] == {"1": list(S), "3": list(T)} and att["replicas"][T[0]]["passes"] == 3
    assert "start arguments" in att["method"] and len(att["id"]) == 16
    cat = json.loads((tmp_path / pc.CATALOGUE).read_text())
    assert set(cat[pc.Catalogue.key(MODEL, "test")]) == {"1", "3"}  # first attestation of these counts
    rec = fake.check(tmp_path)({3: T})
    assert rec["3"]["verified_passes"] == 3 and rec["3"]["attestation_id"] == att["id"]
    assert rec["3"]["probe_distance"] == {T[0]: 0.0, T[1]: 0.0}
    # noise below the tolerance passes; a replica answering like another count does not
    fake.noise[T[0]] = pc.SAME_TOL / 2
    assert fake.check(tmp_path)({3: T})["3"]["verified_passes"] == 3
    fake.noise[T[0]] = pc.SAME_TOL * 2
    with pytest.raises(pc.PassMismatch, match="moved"):
        fake.check(tmp_path)({3: T})


def test_the_three_pass_replicas_are_refused_for_a_five_pass_arm(tmp_path):
    """Review 4810811479: E5's teacher5 on the default 3-pass servers."""
    fake = servers(teacher=3)
    fake.attest({1: S, 3: T}, tmp_path)
    with pytest.raises(pc.PassMismatch, match="attested at 3 passes.*5 are needed"):
        fake.check(tmp_path)({1: S, 5: T})
    # the host-side attestation for the 5-pass arm refuses too, and names what a switch restarts
    before = (tmp_path / pc.ATTESTATION).read_text()
    with pytest.raises(pc.PassMismatch, match="started with loop_num_passes 3, 5 is needed") as e:
        pc.attest({1: S, 5: T}, model=MODEL, containers=pc.containers_from_inspect(fake.inspect()), probe=fake.probe,
                  catalogue=pc.Catalogue(tmp_path / pc.CATALOGUE), version=lambda u: "test")
    assert e.value.restart == [(5, T[0]), (5, T[1])]
    assert (tmp_path / pc.ATTESTATION).read_text() == before  # nothing new was attested
    # after the switch (serve_trackb.sh ensure): attested at 5 and checked
    for u in T:
        fake.started[u] = 5
    fake.attest({1: S, 5: T}, tmp_path)
    assert fake.check(tmp_path)({1: S, 5: T})["5"]["verified_passes"] == 5
    # ... and a replica restarted at 3 behind the attestation's back is caught by the probe
    fake.started[T[1]] = 3
    with pytest.raises(pc.PassMismatch, match=T[1].replace(".", r"\.") + ": the probe moved"):
        fake.check(tmp_path)({5: T})


def test_what_attest_refuses(tmp_path):
    def attest(fake, groups, probe=None):
        return pc.attest(groups, model=MODEL, containers=pc.containers_from_inspect(fake.inspect()),
                         probe=probe or fake.probe, catalogue=pc.Catalogue(tmp_path / pc.CATALOGUE),
                         version=lambda u: "test")

    no_override = FakeServers({S[0]: 1, T[0]: None}, MODEL)
    with pytest.raises(pc.PassMismatch, match="without --hf-overrides") as e:
        attest(no_override, {1: (S[0],), 3: (T[0],)})
    assert e.value.restart == [(3, T[0])]
    gone = FakeServers({S[0]: 1}, MODEL)
    with pytest.raises(pc.PassMismatch, match="no running container publishes port 8012") as e:
        attest(gone, {1: (S[0],), 3: (T[0],)})
    assert e.value.restart == [(3, T[0])]
    with pytest.raises(pc.PassMismatch, match="not a replica of this host") as e:
        attest(servers(), {3: ("http://10.0.0.5:8012/v1",)})
    assert e.value.restart == []
    with pytest.raises(pc.PassMismatch, match="listed for 1 and 3"):
        attest(servers(), {1: S, 3: (S[0],)})
    # start arguments say 3, but the server computes what one pass computes: the override had no effect
    with pytest.raises(pc.PassMismatch, match="had no effect"):
        attest(servers(), {1: S, 3: T}, probe=lambda url, model: fingerprint(1))
    # two replicas started alike that disagree
    odd = servers()
    odd.noise[T[1]] = 0.3
    with pytest.raises(pc.PassMismatch, match="differs from"):
        attest(odd, {1: S, 3: T})
    # the catalogue: once 3 passes are recorded, a "5-pass" server that computes like 3 is refused
    servers().attest({1: S, 3: T}, tmp_path)
    five = servers(teacher=5)
    with pytest.raises(pc.PassMismatch, match="cannot be told apart"):
        attest(five, {5: T}, probe=lambda url, model: fingerprint(3 if url in T else 1))
    attest(five, {5: T})  # a real 5-pass server is fine


def test_check_without_an_attestation_or_for_another_model(tmp_path):
    fake = servers()
    with pytest.raises(pc.PassMismatch, match="no attestation"):
        pc.check_serving({1: S}, model=MODEL, attestation=None, probe=fake.probe)
    att = fake.attest({1: S, 3: T}, tmp_path)
    with pytest.raises(pc.PassMismatch, match="not in the attestation"):
        pc.check_serving({1: ("http://127.0.0.1:8099/v1",)}, model=MODEL, attestation=att, probe=fake.probe)
    with pytest.raises(pc.PassMismatch, match="is for"):
        pc.check_serving({1: S}, model="other", attestation=att, probe=fake.probe)


def test_the_cli_attests_from_docker_inspect_and_names_what_to_restart(tmp_path, monkeypatch, capsys):
    fake = servers(teacher=3)
    monkeypatch.setattr(pc, "http_probe", fake.probe)
    monkeypatch.setattr(pc, "http_version", lambda url, **kw: "0.35")
    inspect = tmp_path / "inspect.json"
    inspect.write_text(json.dumps(fake.inspect()))
    groups = ["--group", f"1={','.join(S)}", "--group", f"3={','.join(T)}"]
    assert pc.main(["attest", "--model", MODEL, "--inspect", str(inspect), "--dir", str(tmp_path / "tb"), *groups]) == 0
    att = json.loads((tmp_path / "tb" / pc.ATTESTATION).read_text())
    assert att["vllm_version"] == "0.35" and set(att["replicas"]) == {*S, *T}
    capsys.readouterr()
    five = ["--group", f"1={','.join(S)}", "--group", f"5={','.join(T)}"]
    assert pc.main(["attest", "--model", MODEL, "--inspect", str(inspect), "--dir", str(tmp_path / "tb"),
                    *five]) == pc.EXIT_MISMATCH
    out = capsys.readouterr()
    assert out.out.splitlines() == [f"restart 5 {T[0]}", f"restart 5 {T[1]}"] and "5 is needed" in out.err
    assert pc.main(["check", "--model", MODEL, "--dir", str(tmp_path / "tb"), *groups]) == 0
    assert json.loads(capsys.readouterr().out)["3"]["verified_passes"] == 3
    assert pc.main(["check", "--model", MODEL, "--dir", str(tmp_path / "tb"), *five]) == pc.EXIT_MISMATCH
