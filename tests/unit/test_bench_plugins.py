"""User benchmarks as plug-ins: registry, spec files, Python modules, installation, run configuration and
scripts/add_benchmark.py. All benchmark content here is invented."""
import importlib.util
import json
import os
import pathlib
import stat
import subprocess
import sys

import pytest
import yaml

from rsi.eval.benchmarks import BENCHMARKS, BUNDLED, BenchItem, Benchmark, Score, dedup, plugins, register, unregister
from rsi.eval.benchmarks.base import select_half
from rsi.eval.benchmarks.formats import FormatError
from rsi.eval.benchmarks.plugins import PluginError
from rsi.eval.benchmarks.roles import RoleSpec, hashed_role
from rsi.eval.benchmarks.runner import evaluate_bench, public_bench_bound, stratum_of
from rsi.store.schemas import Attempt, InferenceConfig, Role

REPO = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "add_benchmark.py"
CFG = InferenceConfig(reasoning_effort=0.7, max_tokens=1000)
CATS = ("algebra", "geometry", "counting")

PLUGIN_SOURCE = '''
from rsi.eval.benchmarks import BenchItem, Benchmark, Score, register


def load(root=None):
    return [BenchItem(item_id=f"pyb/{i}", benchmark="pyb", cluster=str(i), prompt=f"Echo the number {i}.",
                      source_text=f"Echo the number {i}.", payload=str(i)) for i in range(40)]


def score(item, attempt_text):
    text = attempt_text if isinstance(attempt_text, str) else attempt_text[0]
    return Score(text.strip() == item.payload)


register(Benchmark("pyb", "user/pyb", load, score), use="main", roles={"steer": 0.5, "gate": 0.5, "sealed": 0.0})
'''


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    """An empty registry and a private bench root for every test."""
    monkeypatch.setenv("RSI_BENCH_ROOT", str(tmp_path / "bench"))
    monkeypatch.delenv(plugins.ENV_VAR, raising=False)
    plugins.reset()
    yield
    plugins.reset()


def records(n=40, start=0):
    return [{"id": f"q{i}", "prompt": f"Invented exercise {i}: add {i} and {3 * i} in your head.", "answer": 4 * i,
             "category": CATS[i % 3], "difficulty": ("easy", "hard")[i % 2]} for i in range(start, start + n)]


def write_bench(directory, name="mine", recs=None, fmt="exact", as_json=False, **spec):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (records() if recs is None else recs)))
    body = {"name": name, "format": fmt, "data": "items.jsonl", **spec}
    path = directory / (f"{name}.json" if as_json else f"{name}.yaml")
    path.write_text(json.dumps(body) if as_json else yaml.safe_dump(body))
    return path


def toy(name="toy", n=30):
    def load(root=None):
        return [BenchItem(f"{name}/{i}", name, f"c{i}", f"prompt {i}", f"text {i}", payload=i) for i in range(n)]

    return Benchmark(name, f"user/{name}", load, lambda item, text: Score(False))


class Echo:
    """Answers every item of the exact benchmark correctly, except the ids in `wrong`."""

    def __init__(self, wrong=()):
        self.wrong = set(wrong)

    async def complete(self, *, task_id, prompt, config, seed, role=Role.student, level=0, ckpt="", **_):
        i = int(task_id.rsplit("q", 1)[1])
        text = "Answer: -1" if task_id in self.wrong else f"Answer: {4 * i}"
        return Attempt(attempt_id=f"{task_id}:{seed}:{ckpt}", task_id=task_id, ckpt=ckpt, role=role, config=config,
                       level=level, text=text, n_api_calls=1, out_tokens=9, wall_s=0.1, gpu_s=0.1, seed=seed)


# --- registry --------------------------------------------------------------------------

def test_register_and_unregister():
    assert set(BENCHMARKS) == set(BUNDLED) and not plugins.user_benchmarks()
    bench = toy()
    v0 = plugins.registry_version()
    assert register(bench, use="report") is bench
    assert BENCHMARKS["toy"] is bench and plugins.get("toy") is bench and plugins.is_user("toy")
    assert plugins.user_benchmarks() == ["toy"] and plugins.registry_version() > v0
    assert plugins.policy("toy") == plugins.BenchPolicy(use="report", roles=RoleSpec(), allow_style_references=False)
    with pytest.raises(PluginError, match="already registered"):
        register(toy())
    other = toy()
    assert register(other, replace=True) is other and BENCHMARKS["toy"] is other
    assert plugins.policy("toy").use == "veto"  # the default: a veto, never main evidence unless asked for
    unregister("toy")
    assert "toy" not in BENCHMARKS and set(BENCHMARKS) == set(BUNDLED)
    with pytest.raises(PluginError, match="no user benchmark"):
        unregister("toy")


def test_bundled_names_are_protected_and_stay_available():
    for name in sorted(BUNDLED):
        with pytest.raises(PluginError, match="collides with a bundled benchmark"):
            register(toy(name), replace=True)
        with pytest.raises(PluginError, match="bundled"):
            unregister(name)
        assert plugins.policy(name) == plugins.BenchPolicy(use="veto", roles=None)
    assert set(BENCHMARKS) == set(BUNDLED) == {"humaneval_plus", "mbpp_plus", "livecodebench", "aime_2024", "aime_2025",
                                              "gpqa_diamond", "arc_agi_2"}
    with pytest.raises(FileNotFoundError):  # nothing was fetched into this root, and nothing needed to be
        plugins.load_items("aime_2025")
    for bad in ("Has-Upper", "", "a b", "user", "user_index", "x" * 65, "../up", 3):
        with pytest.raises(PluginError, match="not usable"):
            register(toy(bad) if isinstance(bad, str)
                     else Benchmark(bad, "d", lambda r=None: [], lambda i, t: Score(False)))
    with pytest.raises(PluginError, match="takes a rsi.eval.benchmarks.Benchmark"):
        register("toy")
    with pytest.raises(PluginError, match="use must be one of"):
        register(toy(), use="train")
    with pytest.raises(PluginError, match="must be 1"):
        register(toy(), roles={"steer": 0.9, "gate": 0.9, "sealed": 0.2})
    assert "toy" not in BENCHMARKS


def test_user_items_have_three_roles_and_bundled_items_keep_their_halves():
    register(toy(n=300), roles={"steer": 0.25, "gate": 0.25, "sealed": 0.5})
    items = plugins.load_items("toy")
    spec = plugins.policy("toy").roles
    assert all(it.role == it.half == hashed_role("toy", it.cluster, spec) for it in items)
    assert {it.role for it in items} == {"steer", "gate", "sealed"}
    # code that only knows the two halves can never pick up a steer or sealed item as "gate"
    gate, sealed = select_half(items, "gate"), select_half(items, "sealed")
    assert gate == plugins.load_items("toy", role="gate") and sealed == plugins.load_items("toy", role="sealed")
    assert len(gate) + len(sealed) + len(plugins.load_items("toy", role="steer")) == 300
    unregister("toy")
    orphan = BenchItem("toy/0", "toy", "c0", "p", "s")
    assert orphan.half in ("gate", "sealed")  # no policy any more: the two-way split of half_of
    bundled = BenchItem("aime_2025/I-1", "aime_2025", "2025-I-1", "p", "s")
    assert bundled.role == bundled.half and bundled.half in ("gate", "sealed")
    with pytest.raises(PluginError, match="role must be one of"):
        plugins.load_items("aime_2025", role="train")


def test_set_policy():
    register(toy(n=200))
    before = {it.item_id: it.role for it in plugins.load_items("toy")}
    assert plugins.set_policy("toy", use="main", allow_style_references=True).use == "main"
    assert plugins.policy("toy").allow_style_references and plugins.policy("toy").roles == RoleSpec()
    plugins.set_policy("toy", roles={"steer": 0.0, "gate": 0.0, "sealed": 1.0})
    assert {it.role for it in plugins.load_items("toy")} == {"sealed"} != set(before.values())
    assert plugins.set_policy("aime_2025", use="report").use == "report" and plugins.policy("aime_2025").roles is None
    with pytest.raises(PluginError, match="only 'use' can be configured"):
        plugins.set_policy("aime_2025", roles={"steer": 0.3, "gate": 0.5, "sealed": 0.2})
    with pytest.raises(PluginError, match="only 'use' can be configured"):
        plugins.set_policy("gpqa_diamond", allow_style_references=True)
    plugins.reset()
    assert plugins.policy("aime_2025").use == "veto"


# --- spec files ------------------------------------------------------------------------

def test_spec_file_yaml_and_json(tmp_path):
    path = write_bench(tmp_path / "a", use="main", roles={"steer": 0.2, "gate": 0.6, "sealed": 0.2},
                       options={"answer_type": "integer"}, stratum="mine_pool", description="toy", license="CC0")
    spec = plugins.load_spec(path)
    assert (spec.name, spec.format, spec.use) == ("mine", "exact", "main")
    assert (spec.stratum, spec.licence, spec.description) == ("mine_pool", "CC0", "toy")
    assert spec.roles == RoleSpec(0.2, 0.6, 0.2) and spec.options["answer_type"] == "integer"
    assert spec.options["tolerance"] == 1e-6  # the format's defaults are filled in
    assert plugins.BenchSpec.from_mapping(spec.to_json()) == spec
    assert plugins.data_path(spec, path) == str(tmp_path / "a" / "items.jsonl")
    as_json = plugins.load_spec(write_bench(tmp_path / "b", as_json=True, roles={"after": "2026-01-01"}))
    assert as_json.roles.after == "2026-01-01" and as_json.use == "veto" and not as_json.allow_style_references
    dated = tmp_path / "c.yaml"
    dated.write_text("name: mine\nformat: exact\ndata: x.jsonl\nroles: {after: 2026-01-01, after_role: gate}\n")
    assert plugins.load_spec(dated).roles == RoleSpec(after="2026-01-01", after_role="gate")  # a YAML date


def test_spec_validation_lists_every_problem(tmp_path):
    bad = {"name": "Bad Name", "format": "exact", "data": "", "use": "train", "colour": "red",
           "roles": {"steer": 0.9, "gate": 0.9, "sealed": 0.9}, "options": {"tolerence": 1},
           "allow_style_references": "yes", "canary": "short"}
    with pytest.raises(PluginError) as e:
        plugins.BenchSpec.from_mapping(bad, source="bad.yaml")
    text = str(e.value)
    assert text.startswith("bad.yaml: invalid benchmark spec")
    for needle in ("unknown key(s) ['colour']", "'data' is required", "not usable", "use must be one of",
                   "must be 1", "unknown option(s) ['tolerence']", "'allow_style_references' must be true or false",
                   "at least 12 non-space characters"):
        assert needle in text, needle
    with pytest.raises(PluginError, match="unknown format"):
        plugins.BenchSpec.from_mapping({"name": "x", "format": "essay", "data": "d"})
    with pytest.raises(PluginError, match="is a mapping"):
        plugins.BenchSpec.from_mapping(["name"])
    broken = tmp_path / "broken.yaml"
    broken.write_text("name: [unclosed\n")
    with pytest.raises(PluginError, match="not valid YAML"):
        plugins.load_spec(broken)
    with pytest.raises(PluginError, match="cannot read the spec file"):
        plugins.load_spec(tmp_path / "missing.yaml")


def test_register_spec_reads_the_data_in_place(tmp_path):
    path = write_bench(tmp_path / "src", use="main")
    bench = plugins.register_spec(path)
    assert BENCHMARKS["mine"] is bench and bench.dirname == "user/mine" and not bench.uses_sandbox
    items = bench.load()
    assert len(items) == 40 and items[3].item_id == "mine/q3" and items[3].meta["category"] == "algebra"
    assert bench.load("/some/other/root") == items  # bound to the spec's own data file
    assert bench.score(items[3], "Answer: 12").correct and not bench.score(items[3], "Answer: 13").correct
    assert plugins.policy("mine").use == "main" and plugins.registered("mine").source == str(path)
    assert plugins.register_spec(path) is bench  # the same spec again: nothing happens
    with pytest.raises(PluginError, match="already registered"):
        plugins.register_spec(path, use="veto")
    assert plugins.register_spec(path, use="veto", replace=True) is not bench and plugins.policy("mine").use == "veto"
    with pytest.raises(PluginError, match="give its roles there"):
        plugins.set_policy("mine", roles={"steer": 0.5, "gate": 0.5, "sealed": 0.0})
    custom = plugins.register_spec(path, roles={"steer": 0.5, "gate": 0.5, "sealed": 0.0}, replace=True)
    assert {it.role for it in custom.load()} == {"steer", "gate"}


def test_a_broken_data_file_fails_when_the_benchmark_is_loaded(tmp_path):
    path = write_bench(tmp_path / "src", recs=[{"id": "a", "prompt": "p", "answer": 1}, {"id": "a", "prompt": "p"}])
    bench = plugins.register_spec(path)  # registering does not read the data
    with pytest.raises(FormatError, match="line 2"):
        bench.load()
    (tmp_path / "src" / "items.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        bench.load()
    torn = [{"id": "a", "prompt": "p", "answer": 1, "cluster": "k", "release_date": "2025-01-01"},
            {"id": "b", "prompt": "p", "answer": 1, "cluster": "k", "release_date": "2027-01-01"}]
    steer_only = {"steer": 1.0, "gate": 0.0, "sealed": 0.0, "after": "2026-01-01"}
    dated = plugins.register_spec(write_bench(tmp_path / "t", "dated", torn, roles=steer_only))
    with pytest.raises(PluginError, match="both sides of the cut-off"):
        dated.load()


async def test_runner_evaluates_a_user_benchmark_like_a_bundled_one(tmp_path):
    plugins.register_spec(write_bench(tmp_path / "src", stratum="pool"))
    items = plugins.load_items("mine", role="gate")
    assert items and stratum_of("mine") == "pool"
    wrong = {it.item_id for it in items[:4]}
    cand = await evaluate_bench(Echo(), items, CFG, [0, 1], "cand")
    parent = await evaluate_bench(Echo(wrong), items, CFG, [0, 1], "parent")
    assert len(cand) == 2 * len(items) and all(r.correct and r.domain == "mine" for r in cand)
    assert {r.cluster for r in cand} == {it.cluster for it in items}
    assert sum(not r.correct for r in parent) == 8
    bound = public_bench_bound(cand, parent, alpha=0.05, n_boot=200)
    assert bound.estimate == pytest.approx(4 / len(items)) and bound.upper > 0


# --- Python plug-ins -------------------------------------------------------------------

def test_python_module_plugin(tmp_path):
    path = tmp_path / "my_plugin.py"
    path.write_text(PLUGIN_SOURCE)
    assert plugins.load_module(str(path)) == ("pyb",)
    assert plugins.policy("pyb") == plugins.BenchPolicy("main", RoleSpec(0.5, 0.5, 0.0))
    assert plugins.registered("pyb").source == str(path)
    items = plugins.load_items("pyb")
    assert len(items) == 40 and {it.role for it in items} == {"steer", "gate"}
    assert BENCHMARKS["pyb"].score(items[7], " 7 ").correct
    assert plugins.load_module(str(path)) == ("pyb",)  # loading it again does not register twice
    assert plugins.load_module("my_plugin.py", base_dir=tmp_path) == ("pyb",)
    unregister("pyb")
    assert plugins.load_module(str(path)) == ("pyb",) and "pyb" in BENCHMARKS  # gone, so it is run again


def test_python_plugin_errors_name_the_module(tmp_path):
    silent = tmp_path / "silent.py"
    silent.write_text("x = 1\n")
    with pytest.raises(PluginError, match="registered no benchmark"):
        plugins.load_module(str(silent))
    broken = tmp_path / "broken.py"
    broken.write_text("raise RuntimeError('boom')\n")
    with pytest.raises(PluginError, match=r"broken\.py: RuntimeError: boom"):
        plugins.load_module(str(broken))
    clash = tmp_path / "clash.py"
    clash.write_text(PLUGIN_SOURCE.replace('"pyb"', '"aime_2025"'))
    with pytest.raises(PluginError, match="collides with a bundled benchmark"):
        plugins.load_module(str(clash))
    with pytest.raises(PluginError, match="no such file"):
        plugins.load_module(str(tmp_path / "missing.py"))
    with pytest.raises(PluginError, match="ModuleNotFoundError"):
        plugins.load_module("rsi_no_such_plugin_module")
    assert set(BENCHMARKS) == set(BUNDLED)


def test_dotted_module_plugin(tmp_path, monkeypatch):
    (tmp_path / "rsi_test_dotted_plugin.py").write_text(PLUGIN_SOURCE)
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        assert plugins.load_module("rsi_test_dotted_plugin") == ("pyb",)
        assert plugins.load_module("rsi_test_dotted_plugin") == ("pyb",)
    finally:
        sys.modules.pop("rsi_test_dotted_plugin", None)


def test_env_var_lists_modules_and_spec_files(tmp_path):
    module = tmp_path / "my_plugin.py"
    module.write_text(PLUGIN_SOURCE)
    spec = write_bench(tmp_path / "src")
    assert plugins.load_env({plugins.ENV_VAR: f"{module}:{spec}"}) == ["pyb", "mine"]
    assert plugins.load_env({plugins.ENV_VAR: f" {module} , {spec} "}) == ["pyb", "mine"]
    assert plugins.load_env({}) == [] and plugins.user_benchmarks() == ["pyb", "mine"]
    with pytest.raises(PluginError, match=f"{plugins.ENV_VAR}: .*no such file"):
        plugins.load_env({plugins.ENV_VAR: str(tmp_path / "nope.py")})


def test_env_var_is_read_when_the_package_is_imported(tmp_path):
    module = tmp_path / "my_plugin.py"
    module.write_text(PLUGIN_SOURCE)
    code = ("import rsi.eval.benchmarks as b; from rsi.eval.benchmarks import plugins; "
            "print(sorted(set(b.BENCHMARKS) - set(b.BUNDLED)), plugins.policy('pyb').use)")
    env = {**os.environ, plugins.ENV_VAR: str(module), "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=REPO, check=True)
    assert out.stdout.split() == ["['pyb']", "main"]
    env[plugins.ENV_VAR] = str(tmp_path / "missing.py")
    failed = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=REPO,
                            check=False)
    assert failed.returncode != 0 and "RSI_BENCHMARK_PLUGINS" in failed.stderr and "no such file" in failed.stderr


# --- installation ----------------------------------------------------------------------

def test_install_writes_data_spec_manifest_and_hashed_index(tmp_path):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src", use="main", canary="mine-canary-7f3a9c21")
    spec = plugins.load_spec(path)
    man = plugins.install(spec, plugins.data_path(spec, path), root, source=str(path))
    dest = root / "user" / "mine"
    assert sorted(p.name for p in dest.iterdir()) == ["items.jsonl", "manifest.json", "spec.json"]
    assert (dest / "items.jsonl").read_bytes() == (tmp_path / "src" / "items.jsonl").read_bytes()
    assert json.loads((dest / "manifest.json").read_text()) == man == plugins.read_manifest("mine", root)
    files = {f["path"]: f for f in man["files"]}
    assert files["items.jsonl"]["sha256"] == plugins.sha256_file(dest / "items.jsonl")
    assert files["spec.json"]["bytes"] == (dest / "spec.json").stat().st_size
    assert man["status"] == "installed" and man["use"] == "main" and man["roles"] == RoleSpec().to_json()
    counts = man["counts"]
    assert counts["items"] == counts["clusters"] == 40 == sum(r["items"] for r in counts["roles"].values())
    assert counts["categories"] == {"algebra": 14, "counting": 13, "geometry": 13}
    assert sum(sum(v.values()) for v in counts["categories_by_role"].values()) == 40
    assert man["spec"]["data"] == "items.jsonl" and man["source"]["spec"] == str(path) and man["replaced"] is None
    # the index next door holds hashes and ids, no text, and stays readable
    index = root / "user_index" / "mine.idx"
    assert man["near_index"] == {"path": "user_index/mine.idx", "sha256": plugins.sha256_file(index), "documents": 40}
    assert b"Invented exercise" not in index.read_bytes() and stat.S_IMODE(index.stat().st_mode) == 0o644
    side = json.loads((root / "user_index" / "mine.json").read_text())
    # the canary as keyed hashes only: no text of it the training side could read
    assert set(side) == {"name", "canary_hashes"} and len(side["canary_hashes"]) == 1
    assert "mine-canary-7f3a9c21" not in (root / "user_index" / "mine.json").read_text()
    sealed = dedup.CanarySet(dedup.filter_key(root / "user_index"))
    for entry in side["canary_hashes"]:
        sealed.add_entry(entry)
    assert sealed.found_in("text with mine-canary-7f3a9c21 inside") and not sealed.found_in("other text")
    assert plugins.list_installed(root) == ["mine"] and plugins.list_installed(tmp_path / "empty") == []


def test_installed_benchmark_is_loaded_by_name(tmp_path):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src", use="main")
    spec = plugins.load_spec(path)
    plugins.install(spec, plugins.data_path(spec, path), root)
    with pytest.raises(PluginError, match="unknown benchmark"):
        plugins.load_items("mine", root)  # installing does not register
    bench = plugins.register_installed("mine", root)
    assert BENCHMARKS["mine"] is bench and plugins.policy("mine").use == "main"
    assert plugins.registered("mine").frozen_roles and plugins.registered("mine").source == str(root / "user" / "mine")
    items = plugins.load_items("mine")  # the default bench root of this test is `root`
    assert len(items) == 40 and items == bench.load(root)
    assert plugins.register_installed("mine", root) is bench
    # another root with its own copy (the evaluation box's private one) is honoured by load(root)
    mirror = tmp_path / "mirror"
    plugins.install(spec, plugins.data_path(spec, path), mirror)
    assert [it.item_id for it in bench.load(mirror)] == [it.item_id for it in items]
    with pytest.raises(FileNotFoundError):
        bench.load(tmp_path / "nowhere")
    plugins.reset()
    assert plugins.load_installed(root) == ["mine"] and plugins.user_benchmarks() == ["mine"]
    plugins.reset()
    assert plugins.load_env({plugins.ENV_VAR: "mine"}) == ["mine"]  # an installed benchmark by its name
    assert plugins.registered("mine").frozen_roles and plugins.load_env({plugins.ENV_VAR: "mine"}) == ["mine"]
    with pytest.raises(PluginError, match="is not installed under"):
        plugins.register_installed("absent", root)


def test_installed_data_is_verified_and_roles_are_frozen(tmp_path):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src")
    spec = plugins.load_spec(path)
    plugins.install(spec, plugins.data_path(spec, path), root)
    with pytest.raises(PluginError, match="roles are frozen"):
        plugins.register_installed("mine", root, roles={"steer": 0.6, "gate": 0.2, "sealed": 0.2})
    bench = plugins.register_installed("mine", root, roles=RoleSpec().to_json(), use="report",
                                       allow_style_references=True)  # the same roles are fine
    assert plugins.policy("mine") == plugins.BenchPolicy("report", RoleSpec(), True)
    with pytest.raises(PluginError, match="roles are frozen"):
        plugins.set_policy("mine", roles={"steer": 0.6, "gate": 0.2, "sealed": 0.2})
    assert plugins.set_policy("mine", roles=RoleSpec().to_json(), use="veto").use == "veto"
    data = root / "user" / "mine" / "items.jsonl"
    data.write_text(data.read_text().replace('"answer": 4', '"answer": 5'))
    with pytest.raises(PluginError, match="not the one recorded in manifest.json"):
        bench.load()
    (root / "user" / "mine" / "manifest.json").unlink()
    with pytest.raises(PluginError, match="missing or unreadable manifest"):
        bench.load()


def test_update_may_add_items_but_never_move_one(tmp_path):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "v1")
    spec = plugins.load_spec(path)
    plugins.install(spec, plugins.data_path(spec, path), root)
    before = {it.item_id: it.role for it in plugins.register_installed("mine", root).load()}
    with pytest.raises(PluginError, match="already installed"):
        plugins.install(spec, plugins.data_path(spec, path), root)
    grown = write_bench(tmp_path / "v2", recs=records(55)[5:])  # drops five, adds fifteen
    man = plugins.install(plugins.load_spec(grown), tmp_path / "v2" / "items.jsonl", root, update=True)
    assert man["replaced"] == {"items": 40, "kept": 35, "added": 15, "removed": 5} and man["counts"]["items"] == 50
    after = {it.item_id: it.role for it in plugins.register_installed("mine", root, replace=True).load()}
    assert all(after[k] == v for k, v in before.items() if k in after) and len(after) == 50
    reroled = plugins.load_spec(write_bench(tmp_path / "v3", roles={"steer": 0.6, "gate": 0.2, "sealed": 0.2}))
    with pytest.raises(PluginError, match="roles are frozen"):
        plugins.install(reroled, tmp_path / "v3" / "items.jsonl", root, update=True)
    recs = records(55)[5:]
    recs[0] = {**recs[0], "cluster": next(f"k{i}" for i in range(100)
                                          if hashed_role("mine", f"k{i}") != after["mine/q5"])}
    moved = plugins.load_spec(write_bench(tmp_path / "v4", recs=recs))
    with pytest.raises(PluginError, match=r"move 1 item\(s\) to another role.*mine/q5"):
        plugins.install(moved, tmp_path / "v4" / "items.jsonl", root, update=True)
    assert plugins.read_manifest("mine", root)["counts"]["items"] == 50  # a refused update changes nothing
    clash = plugins.load_spec(write_bench(tmp_path / "v5"))
    with pytest.raises(PluginError, match="collides with a bundled benchmark"):
        plugins.install(plugins.BenchSpec.from_mapping({**clash.to_json(), "name": "livecodebench"}),
                        tmp_path / "v5" / "items.jsonl", root)


def test_private_install_is_readable_by_the_owner_only(tmp_path):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src")
    spec = plugins.load_spec(path)
    plugins.install(spec, plugins.data_path(spec, path), root, private=True)
    dest = root / "user" / "mine"
    assert stat.S_IMODE(dest.stat().st_mode) == 0o700
    assert {stat.S_IMODE(p.stat().st_mode) for p in dest.iterdir()} == {0o600}
    assert stat.S_IMODE((root / "user_index" / "mine.idx").stat().st_mode) == 0o644  # the training side reads this


# --- run configuration -------------------------------------------------------------------

def test_load_configured_registers_what_the_run_names(tmp_path):
    root = tmp_path / "bench"
    installed = write_bench(tmp_path / "src", "installed_one")
    spec = plugins.load_spec(installed)
    plugins.install(spec, plugins.data_path(spec, installed), root)
    write_bench(tmp_path / "cfg" / "specs", "in_place", options={"answer_type": "integer"})
    (tmp_path / "cfg" / "my_plugin.py").write_text(PLUGIN_SOURCE)
    entries = [
        {"name": "installed_one", "use": "main", "allow_style_references": True},
        {"name": "in_place", "spec": "specs/in_place.yaml", "use": "report",
         "roles": {"steer": 0.5, "gate": 0.25, "sealed": 0.25}},
        {"name": "pyb", "use": "veto"},
        {"name": "livecodebench", "use": "report"},
    ]
    kwargs = {"plugin_modules": ["my_plugin.py"], "root": root, "base_dir": tmp_path / "cfg"}
    assert plugins.load_configured(entries, **kwargs) == ["installed_one", "in_place", "pyb", "livecodebench"]
    assert plugins.policy("installed_one") == plugins.BenchPolicy("main", RoleSpec(), True)
    assert plugins.policy("in_place") == plugins.BenchPolicy("report", RoleSpec(0.5, 0.25, 0.25), False)
    assert plugins.policy("pyb").use == "veto" and plugins.policy("pyb").roles == RoleSpec(0.5, 0.5, 0.0)
    assert plugins.policy("livecodebench").use == "report" and plugins.policy("aime_2025").use == "veto"
    assert len(plugins.load_items("installed_one")) == len(plugins.load_items("in_place")) == 40
    version = plugins.registry_version()
    assert plugins.load_configured(entries, **kwargs) == ["installed_one", "in_place", "pyb", "livecodebench"]
    assert plugins.registry_version() == version  # the same configuration again changes nothing
    assert plugins.load_configured(None, env=False) == []


def test_load_configured_reads_plugin_spec_files_and_the_env(tmp_path, monkeypatch):
    spec = write_bench(tmp_path / "src", "from_plugins")
    module = tmp_path / "my_plugin.py"
    module.write_text(PLUGIN_SOURCE)
    monkeypatch.setenv(plugins.ENV_VAR, str(module))
    entries = [{"name": "from_plugins", "use": "main", "roles": {"steer": 0.5, "gate": 0.5, "sealed": 0.0}}]
    for _ in range(2):
        assert plugins.load_configured(entries, plugin_modules=[str(spec)]) == ["from_plugins"]
        assert plugins.user_benchmarks() == ["pyb", "from_plugins"]
        assert plugins.policy("from_plugins") == plugins.BenchPolicy("main", RoleSpec(0.5, 0.5, 0.0))
        assert {it.role for it in plugins.load_items("from_plugins")} == {"steer", "gate"}


def test_load_configured_with_an_installed_name_in_the_env_is_repeatable(tmp_path, monkeypatch):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src")
    spec = plugins.load_spec(path)
    plugins.install(spec, plugins.data_path(spec, path), root)
    monkeypatch.setenv(plugins.ENV_VAR, "mine")
    for _ in range(2):  # the env entry registers it as a veto; the configuration then makes it main
        assert plugins.load_configured([{"name": "mine", "use": "main"}], root=root) == ["mine"]
        assert plugins.policy("mine").use == "main" and plugins.user_benchmarks() == ["mine"]


def test_load_configured_rejects_bad_entries(tmp_path):
    root = tmp_path / "bench"
    with pytest.raises(PluginError, match=r"benchmarks\[0\]: unknown key\(s\) \['weight'\]"):
        plugins.load_configured([{"name": "x", "weight": 2}], root=root, env=False)
    with pytest.raises(PluginError, match=r"benchmarks\[0\]: 'name' is required"):
        plugins.load_configured([{"use": "main"}], root=root, env=False)
    with pytest.raises(PluginError, match=r"benchmarks\[0\] \(absent\): .*not installed.*add_benchmark\.py"):
        plugins.load_configured([{"name": "absent"}], root=root, env=False)
    with pytest.raises(PluginError, match="listed twice"):
        plugins.load_configured([{"name": "aime_2025"}, {"name": "aime_2025"}], root=root, env=False)
    with pytest.raises(PluginError, match="only 'use' can be configured"):
        plugins.load_configured([{"name": "aime_2025", "allow_style_references": True}], root=root, env=False)
    with pytest.raises(PluginError, match="use must be one of"):
        plugins.load_configured([{"name": "aime_2025", "use": "always"}], root=root, env=False)
    path = write_bench(tmp_path / "src", "actual")
    with pytest.raises(PluginError, match="is for 'actual'"):
        plugins.load_configured([{"name": "expected", "spec": str(path)}], root=root, env=False)
    with pytest.raises(PluginError, match="is a mapping"):
        plugins.load_configured(["aime_2025"], root=root, env=False)


# --- scripts/add_benchmark.py ----------------------------------------------------------------

@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("add_benchmark", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_script_check_only_validates_and_writes_nothing(script, tmp_path, capsys):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src", use="main")
    assert script.main([str(path), "--root", str(root), "--check-only"]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out.strip().splitlines()[-1])
    assert summary["status"] == "checked" and summary["items"] == 40 and sum(summary["roles"].values()) == 40
    assert summary["self_check"] == {"checked": 40, "failed": 0, "skipped": 0} and summary["use"] == "main"
    assert not root.exists()
    assert "roles (steer 0.3 / gate 0.5 / sealed 0.2 by hashed cluster)" in out and "categories (items per role)" in out
    assert "warning: use is main" in out  # a gate of ~20 items cannot carry a promotion decision
    # only steer items are printed, and no answer of any item
    roles = {it.item_id: it.role for it in plugins.register_spec(path).load()}
    shown = [ln.split()[0] for ln in out.splitlines() if ln.startswith("  mine/")]
    assert shown and all(roles[i] == "steer" for i in shown)
    for item_id, role in roles.items():
        i = int(item_id.rsplit("q", 1)[1])
        assert role == "steer" or f"Invented exercise {i}:" not in out


def test_script_installs_and_updates(script, tmp_path, capsys):
    root = tmp_path / "bench"
    path = write_bench(tmp_path / "src")
    assert script.main([str(path), "--root", str(root), "--use", "report", "--private"]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["status"] == "installed" and summary["dir"] == str(root / "user" / "mine")
    man = plugins.read_manifest("mine", root)
    assert man["use"] == "report" and man["private"] and summary["data_sha256"] == man["files"][0]["sha256"]
    assert len(plugins.register_installed("mine", root).load()) == 40
    assert script.main([str(path), "--root", str(root)]) == 2
    assert "already installed" in capsys.readouterr().err
    grown = write_bench(tmp_path / "v2", recs=records(60))
    assert script.main([str(grown), "--root", str(root), "--check-only"]) == 0  # previews the update
    assert "keeps 40, adds 20, removes 0" in capsys.readouterr().out
    assert plugins.read_manifest("mine", root)["counts"]["items"] == 40
    assert script.main([str(grown), "--root", str(root), "--update", "--show", "0"]) == 0
    assert plugins.read_manifest("mine", root)["counts"]["items"] == 60


def test_script_reports_every_broken_line_and_exits_2(script, tmp_path, capsys):
    recs = [{"id": "a", "prompt": "p", "answer": 1}, {"id": "b", "prompt": "", "answer": 2},
            {"id": "c", "prompt": "p", "answer": "SECRET-ANSWER-TEXT", "extra": 1}]
    path = write_bench(tmp_path / "src", recs=recs)
    assert script.main([str(path), "--root", str(tmp_path / "bench")]) == 2
    captured = capsys.readouterr()
    assert "line 2 (id 'b')" in captured.err and "line 3 (id 'c')" in captured.err and "2 problem(s)" in captured.err
    assert "SECRET-ANSWER-TEXT" not in captured.err + captured.out and not (tmp_path / "bench").exists()
    assert script.main([str(tmp_path / "nope.yaml")]) == 2 and "cannot read the spec file" in capsys.readouterr().err
    bundled = write_bench(tmp_path / "b", "aime_2025")
    assert script.main([str(bundled), "--check-only"]) == 2 and "collides" in capsys.readouterr().err
    missing = write_bench(tmp_path / "m", "nodata")
    (tmp_path / "m" / "items.jsonl").unlink()
    assert script.main([str(missing), "--check-only"]) == 2 and "does not exist" in capsys.readouterr().err


def test_script_self_check_catches_an_answer_format_the_scorer_rejects(script, tmp_path, capsys):
    path = write_bench(tmp_path / "src", options={"answer_regex": r"FINAL\[(\d+)\]"})
    assert script.main([str(path), "--root", str(tmp_path / "bench")]) == 2
    captured = capsys.readouterr()
    assert "the scorer rejects the data file's own answer" in captured.err and not (tmp_path / "bench").exists()
    assert script.main([str(path), "--root", str(tmp_path / "bench"), "--no-self-check"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["self_check"] is None


def test_script_checks_code_benchmarks_in_the_sandbox(script, tmp_path, capsys):
    recs = [{"id": f"c{i}", "prompt": f"Return the argument plus {i}.", "entry_point": "f",
             "tests": [{"input": [1], "output": 1 + i}, [[5], 5 + i]], "solution": f"def f(x):\n    return x + {i}\n"}
            for i in range(3)]
    path = write_bench(tmp_path / "ok", "code_ok", recs, fmt="code_tests")
    assert script.main([str(path), "--root", str(tmp_path / "bench")]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["self_check"]["checked"] == 3
    assert plugins.register_installed("code_ok", tmp_path / "bench").uses_sandbox
    recs[1]["solution"] = "def f(x):\n    return x\n"
    bad = write_bench(tmp_path / "bad", "code_bad", recs, fmt="code_tests")
    assert script.main([str(bad), "--root", str(tmp_path / "bench")]) == 2
    assert "code_bad/c1" in capsys.readouterr().err and plugins.list_installed(tmp_path / "bench") == ["code_ok"]


# --- the existing evaluation script takes a user benchmark by name ----------------------------

async def test_run_public_bench_script_evaluates_the_gate_role_of_a_user_benchmark(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("run_public_bench", REPO / "scripts" / "run_public_bench.py")
    runner_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_script)

    class FakeClient(Echo):
        def __init__(self, *args, **kwargs):
            super().__init__()

        async def aclose(self):
            pass

    plugins.register_spec(write_bench(tmp_path / "src"))
    roles = {it.item_id: it.role for it in plugins.load_items("mine")}
    monkeypatch.setattr(runner_script, "Client", FakeClient)
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["run_public_bench.py", "--base", "http://fake/v1", "--root",
                                     str(tmp_path / "bench"), "--out", str(out), "--seeds", "0", "--max-tokens", "100",
                                     "--benchmarks", "mine"])
    assert await runner_script.main() == 0
    rows = [json.loads(line) for line in (out / "mine.jsonl").read_text().splitlines()]
    assert rows and all(r["correct"] and r["half"] == "gate" and roles[r["task_id"]] == "gate" for r in rows)
    assert {r["task_id"] for r in rows} == {i for i, role in roles.items() if role == "gate"}  # no steer, no sealed
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["benchmarks"]["mine"]["acc"] == 1.0
