"""What the evaluator accepts from a candidate: one safetensors file (docs/PLAN.md §4.9).

A candidate reaches the evaluation as weights only. `check_file` accepts a file iff it is a
well-formed safetensors container holding exactly the tensors of an attention-only LoRA
adapter of the configured rank: the expected names, shapes and dtype, data regions that
tile the file without gaps or overlap, and a size within the limit. Anything else is
rejected: pickles and zip archives (`.bin`, `.pt`), extra or missing tensors, expert (MoE)
tensors, another rank.

`admit` is how an adapter enters the evaluation. It copies the file into a directory the
evaluator owns, checks the COPY (so the file cannot change between the check and its use),
and writes the `adapter_config.json` next to it itself. No other file of the candidate's
directory is opened: its adapter_config.json, tokenizer files, chat template or generation
config never reach the server that evaluates it.

The expected layout is that of Inkling 2 Mini as served by vLLM (docs/compat.md): 24 layers
and the five attention projections of `rsi.train.adapter_convert.ATTN_MODULES`, float32.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import stat
import struct
from dataclasses import dataclass
from pathlib import Path

FILE = "adapter_model.safetensors"
CONFIG_FILE = "adapter_config.json"
MAX_HEADER_BYTES = 4 << 20
DEFAULT_MAX_BYTES = 256 << 20
_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
_CHUNK = 1 << 20

# module -> (in_features, out_features); lora_A is [rank, in], lora_B is [out, rank].
# Read off the adapter trained in Phase 0 (hidden 2304, 24 query heads and 8 KV heads of 128).
INKLING2_MINI_ATTN: tuple[tuple[str, int, int], ...] = (
    ("gate_attn", 2304, 3072), ("wk_dv", 2304, 1024), ("wo_ud", 3072, 2304), ("wq_du", 2304, 3072),
    ("wv_dv", 2304, 1024),
)
INKLING2_MINI_LAYERS = 24


class AdapterRejected(ValueError):
    """The candidate is not an adapter the evaluator accepts. The message names the first reason."""


@dataclass(frozen=True)
class AdapterSpec:
    rank: int
    lora_alpha: int | None = None  # None: equal to the rank (the trainer's default)
    layers: int = INKLING2_MINI_LAYERS
    modules: tuple[tuple[str, int, int], ...] = INKLING2_MINI_ATTN
    dtype: str = "F32"
    max_bytes: int = DEFAULT_MAX_BYTES

    def __post_init__(self) -> None:
        if self.rank < 1 or self.layers < 1 or not self.modules or self.dtype not in _DTYPE_BYTES:
            raise ValueError("invalid adapter spec")

    @property
    def alpha(self) -> int:
        return self.rank if self.lora_alpha is None else self.lora_alpha

    def expected(self) -> dict[str, tuple[int, ...]]:
        """Tensor name (as vLLM loads it) -> shape."""
        out: dict[str, tuple[int, ...]] = {}
        for layer in range(self.layers):
            for module, n_in, n_out in self.modules:
                stem = f"base_model.model.model.llm.layers.{layer}.attn.{module}"
                out[f"{stem}.lora_A.weight"] = (self.rank, n_in)
                out[f"{stem}.lora_B.weight"] = (n_out, self.rank)
        return out

    @property
    def data_bytes(self) -> int:
        return sum(a * b for a, b in self.expected().values()) * _DTYPE_BYTES[self.dtype]


@dataclass(frozen=True)
class Checked:
    sha256: str  # of the whole file: the candidate's content hash
    size: int
    n_tensors: int


@dataclass(frozen=True)
class Admitted:
    sha256: str
    dir: Path  # evaluator-owned directory holding the checked copy and the evaluator's adapter_config.json
    size: int
    n_tensors: int


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise AdapterRejected(f"the header repeats the key {k!r}")
        out[k] = v
    return out


def _examples(names) -> str:
    names = sorted(names)
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def check_header(header: object, data_size: int, spec: AdapterSpec) -> int:
    """Validate a parsed safetensors header against `spec`; returns the number of tensors."""
    if not isinstance(header, dict):
        raise AdapterRejected("the header is not a JSON object")
    meta = header.get("__metadata__")
    if meta is not None and not (isinstance(meta, dict) and all(isinstance(v, str) for v in meta.values())):
        raise AdapterRejected("__metadata__ must map strings to strings")
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    want = spec.expected()
    extra, missing = set(tensors) - set(want), set(want) - set(tensors)
    if extra:
        raise AdapterRejected(f"{len(extra)} unexpected tensor(s): {_examples(extra)}; an attention-only "
                              f"adapter of rank {spec.rank} has none of them")
    if missing:
        raise AdapterRejected(f"{len(missing)} expected tensor(s) missing: {_examples(missing)}")
    width = _DTYPE_BYTES[spec.dtype]
    regions: list[tuple[int, int, str]] = []
    for name, shape in want.items():
        t = tensors[name]
        if not isinstance(t, dict) or set(t) != {"dtype", "shape", "data_offsets"}:
            raise AdapterRejected(f"{name}: malformed tensor entry")
        if t["dtype"] != spec.dtype:
            raise AdapterRejected(f"{name}: dtype {t['dtype']!r}, expected {spec.dtype}")
        if t["shape"] != list(shape):
            raise AdapterRejected(f"{name}: shape {t['shape']!r}, expected {list(shape)}")
        off = t["data_offsets"]
        if not (isinstance(off, list) and len(off) == 2 and all(type(x) is int for x in off)):
            raise AdapterRejected(f"{name}: malformed data_offsets")
        if off[1] - off[0] != shape[0] * shape[1] * width or off[0] < 0:
            raise AdapterRejected(f"{name}: data region {off} does not hold a {spec.dtype} tensor of shape "
                                  f"{list(shape)}")
        regions.append((off[0], off[1], name))
    pos = 0
    for begin, end, name in sorted(regions):
        if begin != pos:
            raise AdapterRejected(f"{name}: data regions overlap or leave a gap at byte {pos}")
        pos = end
    if pos != data_size:
        raise AdapterRejected(f"{data_size - pos} bytes of the file belong to no tensor")
    return len(want)


def check_file(path: str | os.PathLike[str], spec: AdapterSpec) -> Checked:
    """Accept `path` as an adapter of `spec` or raise `AdapterRejected`. Nothing is executed or unpickled."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        raise AdapterRejected(f"cannot open the adapter file ({e.strerror or e}); it must be a regular file, "
                              "not a link") from e
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise AdapterRejected("the adapter is not a regular file")
        if st.st_size > spec.max_bytes:
            raise AdapterRejected(f"the adapter has {st.st_size} bytes, the limit is {spec.max_bytes}")
        head = f.read(8)
        if len(head) < 8:
            raise AdapterRejected("the file is too short to be safetensors")
        if head[:4] == b"PK\x03\x04" or (head[0] == 0x80 and head[1] in (2, 3, 4, 5)):
            raise AdapterRejected("the file is a pickle / zip archive, not safetensors; only safetensors is accepted")
        (n,) = struct.unpack("<Q", head)
        if n > MAX_HEADER_BYTES or 8 + n > st.st_size:
            raise AdapterRejected(f"implausible safetensors header length {n}")
        raw = f.read(n)
        h = hashlib.sha256(head)
        h.update(raw)
        try:
            header = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicates)
        except (UnicodeDecodeError, ValueError) as e:
            if isinstance(e, AdapterRejected):
                raise
            raise AdapterRejected("the safetensors header is not valid JSON") from e
        n_tensors = check_header(header, st.st_size - 8 - n, spec)
        size = 8 + n
        while chunk := f.read(_CHUNK):
            h.update(chunk)
            size += len(chunk)
        if size != st.st_size:
            raise AdapterRejected("the file changed while it was being read")
    return Checked(h.hexdigest(), size, n_tensors)


def evaluator_config(spec: AdapterSpec, base_model: str) -> dict:
    """The adapter_config.json the evaluator writes; nothing in it comes from the candidate."""
    return {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model,
        "r": spec.rank, "lora_alpha": spec.alpha, "lora_dropout": 0, "bias": "none",
        "target_modules": sorted(m for m, _, _ in spec.modules), "modules_to_save": None,
        "use_rslora": False, "use_dora": False, "fan_in_fan_out": False, "inference_mode": True,
    }


def _source_file(src: Path) -> Path:
    if src.is_dir():
        if not (src / FILE).exists():
            others = sorted(p.name for p in src.iterdir() if p.suffix in (".bin", ".pt", ".pth", ".pkl", ".ckpt"))
            raise AdapterRejected(f"no {FILE} in the candidate directory"
                                  + (f" (found {others[0]}: only safetensors is accepted)" if others else ""))
        return src / FILE
    return src


def admit(src: str | os.PathLike[str], dest_root: str | os.PathLike[str], spec: AdapterSpec,
          base_model: str) -> Admitted:
    """Copy the adapter at `src` (a directory holding `adapter_model.safetensors`, or the file) into
    `<dest_root>/<sha256[:16]>/`, check the copy and write the evaluator's own adapter_config.json.

    Only the one safetensors file is read from `src`. Idempotent: the same content is admitted once.
    """
    source, dest_root = _source_file(Path(src)), Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    incoming = dest_root / f".incoming-{os.getpid()}-{secrets.token_hex(4)}"
    incoming.mkdir(mode=0o755)
    try:
        try:
            fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError as e:
            raise AdapterRejected(f"cannot open the adapter file ({e.strerror or e}); it must be a regular "
                                  "file, not a link") from e
        with os.fdopen(fd, "rb") as fin, open(incoming / FILE, "wb") as fout:
            left = spec.max_bytes + 1
            while left > 0 and (chunk := fin.read(min(_CHUNK, left))):
                fout.write(chunk)
                left -= len(chunk)
            if left <= 0:
                raise AdapterRejected(f"the adapter is larger than the limit of {spec.max_bytes} bytes")
            fout.flush()
            os.fsync(fout.fileno())
        checked = check_file(incoming / FILE, spec)
        (incoming / CONFIG_FILE).write_text(json.dumps(evaluator_config(spec, base_model), indent=1,
                                                       sort_keys=True))
        os.chmod(incoming / FILE, 0o444)
        os.chmod(incoming / CONFIG_FILE, 0o444)
        os.chmod(incoming, 0o755)
        final = dest_root / checked.sha256[:16]
        if final.is_dir():
            verify(final, checked.sha256, spec, base_model)
        else:
            try:
                os.replace(incoming, final)
            except OSError:  # another process admitted the same content first
                verify(final, checked.sha256, spec, base_model)
        return Admitted(checked.sha256, final, checked.size, checked.n_tensors)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)


def verify(admitted_dir: str | os.PathLike[str], sha256: str, spec: AdapterSpec, base_model: str) -> None:
    """Raise unless `admitted_dir` still holds exactly what was admitted: the same weights, the evaluator's
    config and no other file."""
    d = Path(admitted_dir)
    for p in (d, d / FILE, d / CONFIG_FILE):
        st = os.lstat(p)
        if st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) & 0o022:
            raise AdapterRejected(f"{p.name} of the admitted adapter is not the evaluator's own or is writable "
                                  "by others")
    names = sorted(p.name for p in d.iterdir())
    if names != sorted([FILE, CONFIG_FILE]):
        raise AdapterRejected(f"the admitted adapter directory holds unexpected files: {names}")
    if check_file(d / FILE, spec).sha256 != sha256:
        raise AdapterRejected("the admitted adapter no longer has the content that was checked")
    if json.loads((d / CONFIG_FILE).read_text()) != evaluator_config(spec, base_model):
        raise AdapterRejected("the adapter_config.json of the admitted adapter is not the evaluator's")


def synthesize(adapter_dir: str | os.PathLike[str], spec: AdapterSpec, *, fill: float = 0.0,
               naming: str = "vllm") -> Path:
    """Write a well-formed adapter of `spec` whose every weight is `fill` (0.0: the base model unchanged).

    For tests and smoke runs. `naming="peft"` uses the names the trainer saves, which
    `rsi.train.adapter_convert` turns into the served ones.
    """
    if spec.dtype != "F32":
        raise NotImplementedError("synthesize writes float32 adapters only")
    names = spec.expected()
    if naming == "peft":
        from rsi.train.adapter_convert import ATTN_MODULES

        back = {v.split(".", 1)[1]: k for k, v in ATTN_MODULES.items()}

        def rename(name: str) -> str:
            parts = name.split(".")  # base_model.model.model.llm.layers.N.attn.<module>.lora_X.weight
            return ".".join(["base_model", "model", "model", "language_model", "layers", parts[5], back[parts[7]],
                             parts[8], "weight"])
    elif naming == "vllm":
        def rename(name: str) -> str:
            return name
    else:
        raise ValueError("naming must be 'vllm' or 'peft'")
    header: dict[str, dict] = {}
    pos = 0
    for name, shape in names.items():
        n = shape[0] * shape[1] * 4
        header[rename(name)] = {"dtype": "F32", "shape": list(shape), "data_offsets": [pos, pos + n]}
        pos += n
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    out = Path(adapter_dir)
    out.mkdir(parents=True, exist_ok=True)
    one = struct.pack("<f", fill)
    with open(out / FILE, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        left = pos // 4
        block = one * min(left, 1 << 18)
        while left > 0:
            n = min(left, 1 << 18)
            f.write(block[:n * 4])
            left -= n
    (out / CONFIG_FILE).write_text(json.dumps({"r": spec.rank, "lora_alpha": spec.alpha, "peft_type": "LORA",
                                               "target_modules": sorted(m for m, _, _ in spec.modules)}))
    return out
