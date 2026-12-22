from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SKILLS = ("structure", "rationale", "ranking", "prediction")
EXTENDED = dict(
    zip(SKILLS, ("analogue", "evidence", "tradeoff", "physchem"), strict=True)
)
VERSION = "MedChem-Local-v3"
BASE = "thinkingmachines/Inkling-2-Mini"
MODEL_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TRAIN_REV = "78ac8edb76a2b7379a97067be7f1c4ac86d11c99"
KERNEL_REV = "0cc3095d361f74c3ecdc06a517f8be932745cf3b"
WEIGHT_SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"


def config():
    cfg = yaml.safe_load((ROOT / "configs/medchem.yaml").read_text())
    if (
        sum(cfg["allocation"].values()) != cfg["gpu_hours"]
        or cfg["meta_fraction"] > 0.1
        or cfg["gpu_hours"] > 576
        or cfg["hours"] > 72
        or cfg["generations"] != 6
        or cfg["sampling"] not in {"fixed", "adaptive"}
        or cfg["effort"] not in {"none", "minimal", "low", "medium"}
        or cfg["plan_effort"] not in {"minimal", "low", "medium"}
        or type(cfg["max_seq_len"]) is not int
        or cfg["max_seq_len"] < 1
        or cfg["retry_effort"] not in {"minimal", "low", "medium"}
        or not 8 <= cfg["meta_tasks"] <= 32
        or cfg["student_samples"] < 2
    ):
        raise ValueError("invalid MedChem budget")
    profile = yaml.safe_load((ROOT / "configs/medchem-profile.yaml").read_text())
    if (
        profile["title"] != VERSION
        or profile["version"] != 3
        or profile["extended"] != EXTENDED
        or tuple(s["id"] for s in profile["skills"]) != SKILLS
    ):
        raise ValueError("unexpected evaluation profile")
    cfg["min_clusters"] = profile["required"]["min_clusters"]
    return cfg


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(dumps(obj).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def version():
    files = [
        *sorted(Path(__file__).parent.glob("*.py")),
        *sorted((ROOT / "rsi/continuous").glob("*.py")),
        ROOT / "configs/continuous.yaml",
        ROOT / "configs/medchem-profile.yaml",
        ROOT / "configs/medchem.yaml",
        ROOT / "rsi/train/data.py",
        ROOT / "rsi/train/opsd.py",
        ROOT / "rsi/train/_runtime.py",
        ROOT / "rsi/train/heads.py",
        ROOT / "rsi/train/adapter_convert.py",
        ROOT / "rsi/serve/client.py",
        ROOT / "rsi/store/schemas.py",
        ROOT / "rsi/eval/adapter_check.py",
        ROOT / "rsi/eval/stats.py",
        *sorted((ROOT / "docker").glob("medchem*")),
        ROOT / "docker/Dockerfile.medchem",
    ]
    return digest([(p.name, sha(p)) for p in files])


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        f.write(dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
