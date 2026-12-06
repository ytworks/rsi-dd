"""Domain profiles (rsi/domain/profile.py, docs/DOMAINS.md): loading, the canonical hash, `check_profile`,
the run configuration's `domain` key and `rsi domain check`. An unknown scorer / family / tool or an
inconsistent profile must stop a run before anything (let alone a GPU) is used. No model, no GPU."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from rsi import cli
from rsi.curriculum import registry as families
from rsi.domain import scorers, tools
from rsi.domain.profile import DomainError, check_profile, load_profile
from rsi.orchestrator.config import ConfigError, load_config
from rsi.store.schemas import Verdict

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = ("ja_procedures", "struct_convert")


class FakeScorer:
    version = "1"

    def __init__(self, sid):
        self.id = sid

    def score(self, verifier_spec, answer, *, attempt_id="", tool_calls=()):
        return Verdict(attempt_id=attempt_id, passed=answer == verifier_spec.get("expected"),
                       verifier_id=self.id, verifier_version="1", evidence_hash="0")


class FakeFamily:
    def __init__(self, name):
        self.name, self.kinds = name, (f"fake_{name}",)


@pytest.fixture
def registered():
    """The scorers, families and tools the example profiles name, as fakes where nothing real is
    registered yet (the real ones live in rsi.domain.scorers / rsi.curriculum.families)."""
    added = []
    for sid in ("doc_grounded", "struct_schema"):
        if sid not in scorers.SCORERS:
            scorers.register_scorer(FakeScorer(sid))
            added.append(("scorer", sid))
    for name in ("doc_qa", "struct_transform"):
        if name not in families.FAMILIES:
            families.register(FakeFamily(name))
            added.append(("family", name))
    for name in ("lookup_code", "validate_record", "put_record", "commit", "delete_record"):
        if name not in tools.TOOLS:
            tools.register_tool(tools.ToolImpl(name))
            added.append(("tool", name))
    yield
    for kind, name in added:
        if kind == "scorer":
            scorers.unregister_scorer(name)
        elif kind == "tool":
            tools.unregister_tool(name)
        else:
            families.FAMILIES.pop(name, None)
            families._BY_KIND.pop(f"fake_{name}", None)


def copy_profile(tmp_path: Path, pid: str, edit=None) -> Path:
    """A copy of an example profile (and its data) under tmp_path, changed by `edit(dict)`."""
    shutil.copytree(REPO / "configs" / "domains" / pid, tmp_path / pid)
    data = yaml.safe_load((REPO / "configs" / "domains" / f"{pid}.yaml").read_text(encoding="utf-8"))
    if edit is not None:
        edit(data)
    path = tmp_path / f"{pid}.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def test_the_two_example_profiles_load_and_check_clean(registered):
    profiles = [load_profile(pid) for pid in EXAMPLES]
    for p in profiles:
        assert check_profile(p) == [], p.id
        assert len(p.profile_hash) == 64 and p.profile_hash == load_profile(p.id).profile_hash
        assert p.dir == REPO / "configs" / "domains" / p.id
    ja, st = profiles
    # one CLI and core, two domains: other skills, contracts, scorers, families and data
    assert ja.profile_hash != st.profile_hash
    assert (ja.scorer, st.scorer) == ("doc_grounded", "struct_schema")
    assert set(ja.families) == {"doc_qa"} and set(st.families) == {"struct_transform"}
    assert (ja.io.output, st.io.output) == ("text", "json") and st.io.output_schema and not ja.io.output_schema
    assert not set(ja.skill_ids()) & set(st.skill_ids())
    assert ja.language == st.language == "ja"


def test_a_profile_is_found_by_id_or_path_and_unknown_keys_are_errors(tmp_path):
    assert load_profile(REPO / "configs" / "domains" / "ja_procedures.yaml").id == "ja_procedures"
    with pytest.raises(DomainError, match="no domain profile.*ja_procedures"):
        load_profile("no_such_domain")
    path = copy_profile(tmp_path, "ja_procedures", lambda d: d.update(scorers="doc_grounded"))
    with pytest.raises(DomainError, match="scorers"):
        load_profile(path)
    with pytest.raises(DomainError, match="neither a domain id"):
        load_profile("Not An Id")


def test_unregistered_scorer_family_and_tool_are_named(tmp_path, registered):
    def edit(d):
        d["scorer"] = "no_such_scorer"
        d["families"] = {"no_such_family": 1.0}
        d["tools"] = ["no_such_tool"]

    problems = check_profile(load_profile(copy_profile(tmp_path, "ja_procedures", edit)))
    text = "\n".join(problems)
    assert "unknown scorer 'no_such_scorer'" in text
    assert "unknown task family 'no_such_family'" in text
    assert "unknown tool 'no_such_tool'" in text
    # without the registry lookups (importing data before the implementations exist) the data checks still run
    assert check_profile(load_profile(copy_profile(tmp_path / "b", "ja_procedures", edit)), registries=False) == []


def test_validation_works_against_whatever_is_registered(tmp_path, registered):
    path = copy_profile(tmp_path, "ja_procedures", lambda d: d.update(scorer="my_scorer"))
    assert any("my_scorer" in p for p in check_profile(load_profile(path)))
    scorers.register_scorer(FakeScorer("my_scorer"))
    try:
        assert check_profile(load_profile(path)) == []
    finally:
        scorers.unregister_scorer("my_scorer")


def test_a_registered_implementation_can_refuse_a_profile(tmp_path, registered):
    class Picky(FakeScorer):
        def check_profile(self, profile):
            return [] if profile.io.output == "json" else ["picky needs JSON output"]

    scorers.register_scorer(Picky("picky"))
    try:
        path = copy_profile(tmp_path, "ja_procedures", lambda d: d.update(scorer="picky"))
        assert "picky needs JSON output" in check_profile(load_profile(path))
    finally:
        scorers.unregister_scorer("picky")


@pytest.mark.parametrize("edit, expected", [
    (lambda d: d["splits"].update(train=0.9), "must sum to 1"),
    (lambda d: d["sources"][1].update(roles=["train", "gate"]), "trainable is false, so it may not have the role train"),
    (lambda d: d["sources"][0].update(skills=["no_such_skill"]), "unknown skill 'no_such_skill'"),
    (lambda d: d["sources"][0].update(path="data/missing.jsonl"), "does not exist"),
    (lambda d: d["skills"][0].update(min_eval_items=0), "important but min_eval_items is 0"),
    (lambda d: d["splits"].update(gate=0.0, train=0.65), "splits.gate is 0"),
    (lambda d: [s.pop("time_field", None) for s in d["sources"]], "time_cutoff is set but no source has a time_field"),
    (lambda d: d["io"].update(output_schema="schemas/none.json"), "io.output_schema is set but io.output is not json"),
    (lambda d: d.update(language="Japanese"), "language"),
    (lambda d: d.update(families={"doc_qa": 0}), "families.doc_qa: the weight must be a positive number"),
    (lambda d: d["sources"][1].update(canary="short"), "canary must have at least 12"),
    (lambda d: d["retain"].append({"suite": "no_such_suite", "margin_pp": 1.0}), "unknown suite 'no_such_suite'"),
])
def test_inconsistent_profiles_are_refused_with_the_reason(tmp_path, registered, edit, expected):
    problems = check_profile(load_profile(copy_profile(tmp_path, "ja_procedures", edit)))
    assert any(expected in p for p in problems), problems


def test_the_output_schema_must_be_a_valid_json_schema(tmp_path, registered):
    path = copy_profile(tmp_path, "struct_convert")
    schema_file = tmp_path / "struct_convert" / "schemas" / "output.json"
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    schema["$defs"]["record"]["requried"] = ["id"]  # a typo would otherwise accept every record
    schema_file.write_text(json.dumps(schema), encoding="utf-8")
    assert any("requried: unknown keyword" in p for p in check_profile(load_profile(path)))


def test_a_tool_spec_must_document_a_tool_the_profile_allows(tmp_path, registered):
    path = copy_profile(tmp_path, "struct_convert", lambda d: d.update(tools=["lookup_code", "commit"]))
    problems = check_profile(load_profile(path))
    assert any("documents tool 'put_record', which is not in the profile's tools" in p for p in problems)


def test_the_profile_hash_covers_every_field_and_the_schema_bytes(tmp_path):
    path = copy_profile(tmp_path, "struct_convert")
    h0 = load_profile(path).profile_hash
    assert load_profile(path).profile_hash == h0
    schema_file = tmp_path / "struct_convert" / "schemas" / "output.json"
    schema_file.write_text(schema_file.read_text(encoding="utf-8").replace("\"minimum\": 0,", "\"minimum\": 1,", 1),
                           encoding="utf-8")
    h1 = load_profile(path).profile_hash
    assert h1 != h0
    path2 = copy_profile(tmp_path / "c", "struct_convert", lambda d: d["skills"][0].update(min_eval_items=51))
    assert load_profile(path2).profile_hash not in (h0, h1)


# --- the run configuration ------------------------------------------------------------------

def run_config(tmp_path: Path, **extra) -> Path:
    data = yaml.safe_load((REPO / "configs" / "base.yaml").read_text(encoding="utf-8"))
    data["strategy"] = str(REPO / "configs" / "strategy" / "default.yaml")
    data["data_root"] = str(tmp_path / "data")
    data["stage_set"] = "fake"
    data.update(extra)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_the_domain_key_is_checked_when_the_config_loads(tmp_path, registered):
    cfg, _ = load_config(run_config(tmp_path, domain="ja_procedures"))
    assert cfg.domain == "ja_procedures" and cfg.domain_profile().id == "ja_procedures"
    bad = copy_profile(tmp_path, "ja_procedures", lambda d: d.update(scorer="no_such_scorer"))
    with pytest.raises(ConfigError, match="unknown scorer 'no_such_scorer'"):
        load_config(run_config(tmp_path, domain=str(bad)))
    with pytest.raises(ConfigError, match="no domain profile"):
        load_config(run_config(tmp_path, domain="no_such_domain"))


def test_a_relative_profile_path_is_resolved_against_the_config_file(tmp_path, registered):
    copy_profile(tmp_path / "profiles", "ja_procedures")
    cfg, _ = load_config(run_config(tmp_path, domain="profiles/ja_procedures.yaml"))
    assert cfg.domain == str(tmp_path / "profiles" / "ja_procedures.yaml")
    from rsi.pipeline.runconfig import derive  # the derived config of a run lives elsewhere and still finds it

    derived = derive(run_config(tmp_path, domain="profiles/ja_procedures.yaml"), tmp_path / "derived", [])
    assert load_config(derived)[0].domain == str(tmp_path / "profiles" / "ja_procedures.yaml")
    assert load_config(run_config(tmp_path, domain="ja_procedures"))[0].domain == "ja_procedures"  # an id stays one


def test_the_domain_is_part_of_the_result_hash_only_when_set(tmp_path, registered, monkeypatch):
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path / "shared"))  # no domain imported anywhere this run looks
    plain, _ = load_config(run_config(tmp_path))
    base, _ = load_config(REPO / "configs" / "base.yaml")
    assert "domain" not in plain.optional_result_fields() and plain.domain_pin() is None
    assert plain.result_hash() == base.result_hash()  # a run without a domain keeps the hash it had
    ja, _ = load_config(run_config(tmp_path, domain="ja_procedures"))
    st, _ = load_config(run_config(tmp_path, domain="struct_convert"))
    assert len({plain.result_hash(), ja.result_hash(), st.result_hash()}) == 3
    assert ja.optional_result_fields()["domain"] == "ja_procedures"
    assert ja.domain_pin() == {**ja.domain_profile().identity(), "data_version": None}


def test_a_run_with_an_unusable_domain_stops_before_anything_runs(tmp_path, registered, capsys):
    bad = copy_profile(tmp_path, "ja_procedures", lambda d: d.update(families={"no_such_family": 1.0}))
    config = run_config(tmp_path, domain=str(bad))
    assert cli.main(["--config", str(config), "run", "--gen", "0"]) == cli.EXIT_ERROR
    assert "unknown task family 'no_such_family'" in capsys.readouterr().err
    assert not (tmp_path / "data").exists()  # no registry, no generation, no stage, no GPU


def test_a_run_needs_the_domain_data_imported(tmp_path, registered, capsys, monkeypatch):
    monkeypatch.setenv("RSI_DATA_ROOT", str(tmp_path / "shared"))  # not imported anywhere this run looks
    config = run_config(tmp_path, domain="struct_convert")
    assert cli.main(["--config", str(config), "run", "--gen", "0"]) == cli.EXIT_ERROR
    assert "rsi domain import struct_convert" in capsys.readouterr().err
    assert not (tmp_path / "data" / "orchestrator").exists()


# --- rsi domain check -----------------------------------------------------------------------------

def test_rsi_domain_check(tmp_path, registered, capsys):
    assert cli.main(["domain", "check", "ja_procedures"]) == 0
    assert "domain ja_procedures v1" in capsys.readouterr().out
    bad = copy_profile(tmp_path, "struct_convert", lambda d: d.update(scorer="no_such_scorer"))
    assert cli.main(["domain", "check", str(bad)]) == 1
    assert "unknown scorer 'no_such_scorer'" in capsys.readouterr().err
    assert cli.main(["domain", "check", str(bad), "--no-registries", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["problems"] == []
    assert cli.main(["domain", "check", "no_such_domain"]) == 1
