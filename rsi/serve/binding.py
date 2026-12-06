"""What a trained adapter is bound to (dev instruction 1/2, step 6).

Every adapter TRAIN installs gets `binding.json` beside it (`<checkpoint dir>/adapters/<hash>/`):

    v                   format version
    adapter             sha256 of its tensors, LoRA rank, alpha and target modules (from the PEFT config)
    base_model          the base model id of the run
    domain              the target domain: profile id, version, profile hash and imported data version
                        (`RunConfig.domain_pin`), or null for a run without one
    tools               hash of the tool specs the domain's tasks are solved with (registered tools of
                        the profile), or null
    standard_inference  the run's `inference.standard` (effort, output cap, tool-call cap, ...)
    serving_image       the vLLM image the replicas run ($VLLM_IMAGE, digest-pinned), when known here
    chat_template       sha256 of the base model's tokenizer_config.json / chat_template.jinja in the
                        local Hugging Face cache ($HF_HOME), or why it is unknown here

BUILD copies it into the serve manifest. Wherever an adapter is served or admitted - `Runtime.
ensure_served`, `python -m rsi.pipeline.meta adapter --ckpt ...` (what an operator serves a promoted
model from), the eval box's admission - `problems(binding, expected)` refuses an adapter of another
domain (id or profile hash) or another base model: the lineages of independent domains cannot be
mixed up. A different data version of the same profile is reported, not refused (a later import of
the same domain). An adapter without a binding (made before it existed) is accepted where no domain is
set and refused where one is.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from rsi.store.schemas import content_hash

BINDING_FILE = "binding.json"
VERSION = 1


def template_identity(base_model: str) -> dict[str, Any]:
    """sha256 of the chat template files of `base_model` in the local Hugging Face cache (the snapshot
    `refs/main` names), or `{"unknown": why}`."""
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    repo = home / "hub" / ("models--" + base_model.replace("/", "--"))
    try:
        snap = repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
    except OSError:
        return {"unknown": f"no snapshot of {base_model} under {home}"}
    out = {}
    for name in ("tokenizer_config.json", "chat_template.jinja", "tokenizer.json"):
        p = snap / name
        if p.is_file():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out or {"unknown": f"the snapshot {snap.name} has no tokenizer files"}


def tool_spec_hash(profile: Any) -> str | None:
    """Hash of the registered specs of the profile's tools (None without tools or profile)."""
    if profile is None or not getattr(profile, "tools", None):
        return None
    from rsi.domain import registry

    tools = registry.tools()
    return content_hash([[name, getattr(tools.get(name), "spec", None)] for name in sorted(profile.tools)])


def adapter_identity(adapter_dir: str | Path) -> dict[str, Any]:
    """sha256 of the tensors and the LoRA shape of a PEFT adapter directory."""
    from rsi.train._runtime import tensors_sha256

    d = Path(adapter_dir)
    cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    mods = cfg.get("target_modules")
    return {"sha256": tensors_sha256(d), "rank": cfg.get("r"), "alpha": cfg.get("lora_alpha"),
            "target_modules": sorted(mods) if isinstance(mods, list) else mods,
            "layers": cfg.get("layers_to_transform")}


def run_binding(config: Any) -> dict[str, Any]:
    """Everything of the run configuration an adapter is bound to (see the module docstring)."""
    profile = config.domain_profile()
    return {"v": VERSION, "base_model": config.base_model,
            "domain": config.domain_pin() if profile is not None else None,
            "tools": tool_spec_hash(profile),
            "standard_inference": config.inference.standard.model_dump(mode="json"),
            "serving_image": os.environ.get("VLLM_IMAGE") or None,
            "chat_template": template_identity(config.base_model)}


def path_of(adapter_root: str | Path) -> Path:
    """`binding.json` of an adapter root (`<checkpoint dir>/adapters/<hash>`; a `peft` or `vllm`
    directory under it is accepted too)."""
    p = Path(adapter_root)
    if p.name in ("peft", "vllm"):
        p = p.parent
    return p / BINDING_FILE


def read(adapter_root: str | Path) -> dict[str, Any] | None:
    try:
        return json.loads(path_of(adapter_root).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write(adapter_root: str | Path, config: Any, peft_dir: str | Path) -> dict[str, Any]:
    """Write the binding of the adapter in `peft_dir` under `adapter_root` (kept when one is there for
    the same domain and base model; `BindingError` when the adapter is already bound elsewhere)."""
    new = {**run_binding(config), "adapter": adapter_identity(peft_dir)}
    old = read(adapter_root)
    if old is not None:
        bad = problems(old, new)
        if bad:
            raise BindingError(f"adapter {new['adapter']['sha256'][:16]} is already bound elsewhere: {'; '.join(bad)}")
        return old
    p = path_of(adapter_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(new, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return new


class BindingError(ValueError):
    """An adapter is bound to another domain or base model than the one it is used with."""


def problems(binding: Mapping[str, Any] | None, expected: Mapping[str, Any]) -> list[str]:
    """Why `binding` (of an adapter) does not belong where `expected` (`run_binding` of the run, or a
    pinned domain as {"domain": ..., "base_model": ...}) is; [] when it does. A missing binding is a
    problem only where a domain is expected."""
    want_dom = expected.get("domain")
    if binding is None:
        return [f"the adapter carries no binding; this run's domain is {want_dom['id']}"] if want_dom else []
    out = []
    if expected.get("base_model") and binding.get("base_model") != expected["base_model"]:
        out.append(f"trained on base model {binding.get('base_model')!r}, this run uses {expected['base_model']!r}")
    have_dom = binding.get("domain")
    if (have_dom or {}).get("id") != (want_dom or {}).get("id"):
        out.append(f"trained for domain {(have_dom or {}).get('id')!r}, this run's domain is "
                   f"{(want_dom or {}).get('id')!r}")
    elif have_dom and want_dom and have_dom.get("profile_hash") != want_dom.get("profile_hash"):
        out.append(f"trained for another version of domain {want_dom['id']!r} (profile "
                   f"{str(have_dom.get('profile_hash'))[:12]}…, this run has {str(want_dom.get('profile_hash'))[:12]}…)")
    return out


def notes(binding: Mapping[str, Any] | None, expected: Mapping[str, Any]) -> list[str]:
    """Differences that are reported, not refused: another data version of the same domain, other
    standard inference, another serving image or chat template."""
    if binding is None:
        return []
    out = []
    have, want = binding.get("domain") or {}, expected.get("domain") or {}
    if have and want and have.get("data_version") != want.get("data_version"):
        out.append(f"trained on data version {have.get('data_version')} of domain {want.get('id')}, the current "
                   f"import is {want.get('data_version')}")
    for key in ("standard_inference", "serving_image", "chat_template", "tools"):
        if key in expected and binding.get(key) != expected.get(key):
            out.append(f"{key} was not recorded when the adapter was trained" if binding.get(key) is None
                       and expected.get(key) is not None else f"{key} differs from the run's")
    return out
