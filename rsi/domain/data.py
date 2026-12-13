"""Importing a domain's data: grouped splits, training-side material, the evaluation package (docs/DOMAINS.md;
owner's instruction 1/2, step 2).

``import_domain(profile, data_root)`` reads every source of a profile and

1. groups its items so that what is correlated stays in ONE split: the source's ``group_by`` keys
   (document revisions share ``doc_id``, a case its ``case_id``, derived templates their ``family``),
   exact copies (``dedup.normalize``: NFKC, kana folded, without spaces and punctuation, so a
   Japanese copy with other line breaks is still a copy), near-duplicates
   (``rsi.eval.benchmarks.dedup.near_duplicate_groups``: orthographic variants, revisions, quoted
   passages, synthesised siblings) and text carrying a source's canary (it follows that source's
   roles, never ``train``);
2. gives every group one role by a hash of its anchor (``SPLIT_SALT``), among the roles all its
   members' sources allow, with the fractions of ``splits``; a group with an item dated after
   ``splits.time_cutoff`` may only be ``gate`` or ``sealed``. When the sources of a group allow no
   common role, the most protected role any of them allows wins and the items whose source does not
   allow it are dropped (counted in the manifest);
3. scans every training-side item for protected content - the whole text of an item of the
   evaluation package, its answer and whole and nested hidden verifier fields (evidence, tool history,
   expected state; at least ``MIN_PROTECTED_CHARS`` normalised characters) and every canary - and
   drops the items that carry any (counted), so the training side holds none of it by construction;
4. writes the TRAINING SIDE, ``<data_root>/domains/<id>/<data_version>/``: ``train.jsonl``,
   ``train_dev.jsonl``, ``meta_dev.jsonl``, ``steer.jsonl`` (unless ``protect_steer``),
   ``shared.jsonl`` (tool specs), ``exclusion.idx`` / ``exclusion.json`` (every item that is not
   ``train`` as the keyed hashes of ``dedup.PublicIndex``, the canaries as a keyed
   ``dedup.CanarySet``; never text; the key is ``near_filter.key`` next to them),
   ``assignment.json`` (hashed item key -> role), ``protected.json`` (cross-version fingerprints)
   and ``manifest.json`` (per-file sha256, source
   versions, licences and purposes, per role its purpose and sources, counts per role / skill /
   kind / source, what was dropped, ``data_version``);
5. hands the EVALUATION PACKAGE - the full items of ``gate`` and ``sealed`` (and ``steer`` under
   ``protect_steer``), answers and tool histories included - to an ``EvalSink``: the eval box (a tar
   stream for ``python -m rsi.eval.isolation import-domain``) or, without isolation, an owner-only
   directory ``<data_root>/domain_eval/<id>/<data_version>/`` outside the training tree;
6. points ``<data_root>/domains/<id>/CURRENT`` at the new version.

``data_version`` is a hash of the profile identity, the source files, the assignment, the
training-side files and the evaluation package (not of the keyed index, whose key is random):
the same data and profile give the same version.

``materials(profile, manifest, role)`` is the only reader of the training side for the proposer
(``role="train"``) and the training-side evaluations (``steer`` / ``train_dev`` / ``meta_dev``); it
refuses ``gate`` and ``sealed``.
"""
from __future__ import annotations

import bisect
import csv
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any, Protocol

import yaml

from rsi.domain.profile import (
    EVAL_ROLES,
    ROLE_PURPOSE,
    ROLES,
    TRAIN_SIDE_ROLES,
    DomainError,
    DomainProfile,
    SourceSpec,
    check_profile,
    data_files,
)
from rsi.eval.benchmarks import dedup

__all__ = ["DataVersionChanged", "DomainManifest", "EvalSink", "ExclusionIndex", "LocalEvalSink", "Material",
           "RoleViolation", "TarEvalSink", "current_data_version", "exclusion_index", "import_domain",
           "load_manifest", "materials", "package_items", "pin_generation", "read_records", "require_data",
           "run_pin", "summary", "write_tar"]

SPLIT_SALT = "rsi-domain-split-v1"  # changing it reshuffles every split: never change it
IMPORT_FORMAT = 2
DOMAINS_DIR = "domains"  # <data_root>/domains/<id>/<data_version>/: the training side
LOCAL_EVAL_DIR = "domain_eval"  # <data_root>/domain_eval/<id>/<data_version>/: evaluation package without a box
CURRENT = "CURRENT"
MANIFEST = "manifest.json"
PACKAGE_META = "domain.json"
SHARED = "shared"  # tool specs: no answers, read by both sides
MIN_PROTECTED_CHARS = 16  # shorter answers ("はい", "2026-11-01") are too common to scan the training side for
HIDDEN = ("answer", "evidence", "tool_history", "expected_state", "verifier")  # benchmark fields never shown
_TIERS = (("sealed", "gate", "holdout"), ("steer",), ("meta_dev", "train_dev"), ("train",))
_ORDER = tuple(role for tier in _TIERS for role in tier)
_HEX = re.compile(r"[0-9a-f]{16}\Z")
_UNKEYED = ("exclusion.idx", "exclusion.json")  # sealed with a random key: verified, not part of data_version


class RoleViolation(DomainError):
    """A role was asked of a reader that may not see it (gate / sealed from the training side)."""


class DataVersionChanged(DomainError):
    """The imported data of the domain is not the version a generation was started with."""


# --- records ---------------------------------------------------------------------------------------

def _front_matter(text: str) -> tuple[dict, str]:
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end >= 0:
            head = yaml.safe_load(text[4:end]) or {}
            if not isinstance(head, dict):
                raise ValueError("the front matter is not a mapping")
            return head, text[end + 5:]
    return {}, text


def read_records(path: Path, kind: str) -> Iterator[tuple[dict, str]]:
    """(record, where) for every record of a source path: JSON lines, JSON (object or list),
    CSV (a table file is one ``table`` record; else one record per row) and Markdown / text
    documents with an optional YAML front matter. ``where`` is ``file:line`` for messages."""
    base = path if path.is_dir() else path.parent
    for f in data_files(path):
        rel = f.relative_to(base).as_posix()
        suffix = f.suffix.lower()
        try:
            if suffix == ".jsonl":
                with open(f, encoding="utf-8") as fh:
                    for n, line in enumerate(fh, 1):
                        if line.strip():
                            rec = json.loads(line)
                            if not isinstance(rec, dict):
                                raise DomainError(f"{rel}:{n}: a record is a JSON object")
                            yield rec, f"{rel}:{n}"
            elif suffix == ".json":
                data = json.loads(f.read_text(encoding="utf-8"))
                for n, rec in enumerate(data if isinstance(data, list) else [data], 1):
                    if not isinstance(rec, dict):
                        raise DomainError(f"{rel}[{n}]: a record is a JSON object")
                    yield rec, f"{rel}[{n}]"
            elif suffix == ".csv":
                with open(f, encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                if kind == "table":
                    yield {"id": f.stem, "rows": rows}, rel
                else:
                    for n, row in enumerate(rows, 2):
                        yield dict(row), f"{rel}:{n}"
            else:
                head, body = _front_matter(f.read_text(encoding="utf-8"))
                yield {"id": f.stem, **head, "text": body}, rel
        except DomainError:
            raise
        except (OSError, ValueError, yaml.YAMLError) as e:
            raise DomainError(f"{f}: cannot read ({e})") from None


# --- materials -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Material:
    """One item of a domain source as the training side sees it.

    One of ``text`` (document, benchmark prompt), ``rows`` (table) and ``template`` (task template,
    tool spec) carries the content. ``answer`` (extension) is the expected answer of a benchmark item
    and ``meta["verifier"]`` its other hidden fields; on the training side they exist only for items
    of training-side roles (gate / sealed answers are in the evaluation package only).
    ``meta["role"]`` is the role the item was read for; ``meta["version"]`` the item's own version
    (a document revision) when its record has one; other record fields are kept in ``meta``.
    """

    id: str
    source_id: str
    source_version: str
    kind: str
    skill_ids: tuple[str, ...]
    text: str | None = None
    rows: tuple[Mapping[str, Any], ...] | None = None
    template: Mapping[str, Any] | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)
    answer: Any = None

    def to_json(self) -> dict[str, Any]:
        d = {"id": self.id, "source_id": self.source_id, "source_version": self.source_version, "kind": self.kind,
             "skill_ids": list(self.skill_ids), "meta": dict(self.meta)}
        for key in ("text", "rows", "template", "answer"):
            v = getattr(self, key)
            if v is not None:
                d[key] = list(v) if key == "rows" else v
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Material:
        rows = d.get("rows")
        return cls(id=d["id"], source_id=d["source_id"], source_version=d["source_version"], kind=d["kind"],
                   skill_ids=tuple(d.get("skill_ids", ())), text=d.get("text"),
                   rows=None if rows is None else tuple(rows), template=d.get("template"),
                   meta=d.get("meta", {}), answer=d.get("answer"))

    def with_role(self, role: str) -> Material:
        return Material(**{**self.__dict__, "meta": {**self.meta, "role": role}})


def _dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


@dataclass
class _Item:
    key: str  # "<source>/<id>": unique over the profile
    source: SourceSpec
    material: Material
    groups: list[tuple[str, str]]
    date: str | None
    dedup_text: str  # what grouping and the exclusion index compare
    hidden: list[str]  # the answer and each hidden verifier field, whole (text or JSON)

    @property
    def shared(self) -> bool:
        return self.source.kind == "tool_spec"


def _leaves(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k)
            yield from _leaves(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _leaves(v)
    elif obj is not None and not isinstance(obj, bool):
        yield str(obj)


def _whole(value: Any) -> str:
    return value if isinstance(value, str) else _dumps(value)


def _item(profile: DomainProfile, src: SourceSpec, rec: dict, where: str, skills: set[str]) -> _Item:
    at = f"source {src.id!r}, {where}"
    rid = rec.get("id")
    if not isinstance(rid, str | int) or isinstance(rid, bool) or not str(rid).strip():
        raise DomainError(f"{at}: every record needs an 'id'")
    tags = rec.get("skills", list(src.skills))
    tags = [tags] if isinstance(tags, str) else tags
    if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
        raise DomainError(f"{at}: 'skills' must be a list of skill ids")
    if unknown := sorted(set(tags) - skills):
        raise DomainError(f"{at}: unknown skill(s) {unknown}")
    meta = {k: v for k, v in rec.items()
            if k not in ("id", "skills", "text", "rows", "template", "spec", "prompt", "question",
                         "_component", *HIDDEN)}
    for k in ("version", "revision"):
        if rec.get(k) not in (None, ""):
            meta["version"] = str(rec[k])
            break
    text = rows = template = answer = None
    hidden: list[str] = []
    if src.kind == "document":
        text = rec.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DomainError(f"{at}: a document needs 'text'")
        dedup_text = f"{rec.get('title', '')}\n{text}"
    elif src.kind == "table":
        rows = rec.get("rows")
        if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
            raise DomainError(f"{at}: a table needs 'rows', a list of objects")
        rows = tuple(rows)
        dedup_text = "\n".join(_dumps(r) for r in rows)
    elif src.kind == "task_template":
        template = rec.get("template")
        if not isinstance(template, dict):
            raise DomainError(f"{at}: a task template needs 'template', an object")
        dedup_text = "\n".join(_leaves(template))
    elif src.kind == "tool_spec":
        template = rec.get("spec")
        if not isinstance(rec.get("tool"), str) or not isinstance(template, dict):
            raise DomainError(f"{at}: a tool spec needs 'tool' (a name) and 'spec' (an object)")
        if rec["tool"] not in profile.tools:
            raise DomainError(f"{at}: tool {rec['tool']!r} is not in the profile's tools")
        meta["tool"] = rec["tool"]
        dedup_text = ""
    else:  # benchmark
        text = rec.get("prompt", rec.get("question"))
        if not isinstance(text, str) or not text.strip():
            raise DomainError(f"{at}: a benchmark item needs 'prompt' (or 'question')")
        if "answer" not in rec:
            raise DomainError(f"{at}: a benchmark item needs 'answer'")
        answer = rec["answer"]
        verifier = {k: rec[k] for k in HIDDEN if k != "answer" and k in rec}
        if verifier:
            meta["verifier"] = verifier
        # An assistant may quote the answer or the evidence text without the
        # surrounding record, including its source/version and other fields.
        hidden = [_whole(answer), *(_whole(v) for v in verifier.values()),
                  *_hidden_values(answer), *_hidden_values(verifier)]
        dedup_text = text + ("\n" + _dumps(rec["input"]) if "input" in rec else "")
    groups = [(g, _dumps(rec[g])) for g in src.group_by if rec.get(g) not in (None, "")]
    date = None
    if src.time_field and rec.get(src.time_field) not in (None, ""):
        raw = rec[src.time_field]
        raw = raw.isoformat() if isinstance(raw, datetime.date) else str(raw)
        try:
            date = datetime.date.fromisoformat(raw[:10]).isoformat()
        except ValueError:
            raise DomainError(f"{at}: {src.time_field} {raw!r} is not an ISO date") from None
    mat = Material(id=f"{src.id}/{rid}", source_id=src.id, source_version=src.version, kind=src.kind,
                   skill_ids=tuple(tags), text=text, rows=rows, template=template, meta=meta, answer=answer)
    return _Item(mat.id, src, mat, groups, date, dedup_text, hidden)


def _hidden_values(value: Any) -> Iterator[str]:
    """Only the string values, never JSON field names shared across examples."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _hidden_values(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _hidden_values(v)


# --- grouping and roles --------------------------------------------------------------------------------

class _Union:
    def __init__(self, keys: Iterable[str]):
        self.parent = {k: k for k in keys}

    def find(self, k: str) -> str:
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        ra, rb = min(ra, rb), max(ra, rb)
        self.parent[rb] = ra
        return True


def _unit(profile_id: str, anchor: str) -> float:
    digest = hashlib.sha256(f"{SPLIT_SALT}:{profile_id}:{anchor}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2.0**64


def _pick(roles: Iterable[str], fractions: Mapping[str, float], u: float) -> str | None:
    """The role of the point ``u`` when [0, 1) is cut among ``roles`` in proportion to their fractions."""
    live = [r for r in _ORDER if r in set(roles) and fractions[r] > 0]
    if not live:
        return None
    total, acc = sum(fractions[r] for r in live), 0.0
    for r in live:
        acc += fractions[r] / total
        if u < acc:
            return r
    return live[-1]


@dataclass
class _Split:
    role_of: dict[str, str]  # item key -> role (tool specs: SHARED)
    dropped: Counter
    stats: dict[str, Any]


def _assign(profile: DomainProfile, items: list[_Item]) -> _Split:
    split_items = [it for it in items if not it.shared]
    uf = _Union(it.key for it in split_items)
    merged: Counter = Counter()
    first: dict[tuple[str, str], str] = {}
    exact: dict[str, str] = {}
    for it in split_items:
        for g in it.groups:
            if g in first:
                merged["group_by"] += uf.union(first[g], it.key)
            else:
                first[g] = it.key
        # a document is also a copy when only its title differs; a benchmark prompt alone is often boilerplate
        bodies = {it.dedup_text, it.material.text or ""} if it.source.kind == "document" else {it.dedup_text}
        for text in bodies - {""}:
            h = _sha(dedup.normalize(text))
            if h in exact:
                merged["exact_copy"] += uf.union(exact[h], it.key)
            else:
                exact[h] = it.key
    labels = dedup.near_duplicate_groups([it.dedup_text for it in split_items])
    lead: dict[int, str] = {}
    for it, label in zip(split_items, labels, strict=True):
        if label in lead:
            merged["near_duplicate"] += uf.union(lead[label], it.key)
        else:
            lead[label] = it.key

    canaries = [(dedup.squeeze(s.canary), s) for s in profile.sources if s.canary]
    allowed: dict[str, set[str]] = {}
    for it in split_items:
        roles = set(it.source.roles)
        if canaries:
            body = dedup.squeeze("\n".join(_leaves([it.dedup_text, it.material.text, it.material.answer,
                                                    dict(it.material.meta)])))
            for c, s in canaries:
                if c in body:  # text carrying a canary follows the canary's source, and never trains
                    roles &= set(s.roles) - {"train"}
        allowed[it.key] = roles
    members: dict[str, list[_Item]] = defaultdict(list)
    for it in split_items:
        members[uf.find(it.key)].append(it)

    fr = profile.splits.fractions()
    cutoff = profile.splits.time_cutoff[:10] if profile.splits.time_cutoff else None
    role_of: dict[str, str] = {it.key: SHARED for it in items if it.shared}
    dropped: Counter = Counter()
    for group in members.values():
        anchor = min([f"0{k}={v}" for it in group for k, v in it.groups] + [f"1{it.key}" for it in group])
        # Keep this identity through import, evidence sizing and paired resampling.
        # The prefix names one representative, never each mirror separately.
        first_source = next((it.source.id for it in group if it.source.kind == "benchmark"), group[0].source.id)
        component = f"{first_source}:{_sha(anchor)[:24]}"
        for it in group:
            it.material = replace(it.material, meta={**it.material.meta, "_component": component})
        u = _unit(profile.id, anchor)
        late = cutoff is not None and any(it.date is not None and it.date > cutoff for it in group)
        limit = set(EVAL_ROLES) if late else set(ROLES)
        role = _pick(set.intersection(*(allowed[it.key] for it in group)) & limit, fr, u)
        if role is None:  # no common role: the most protected role any member allows; the others drop out
            union = set().union(*(allowed[it.key] for it in group)) & limit
            for tier in _TIERS:
                if (role := _pick(union & set(tier), fr, u)) is not None:
                    break
        seen_questions = set()
        for it in group:
            if role is not None and role in allowed[it.key]:
                if it.source.kind == "benchmark":
                    identity = (dedup.normalize(it.dedup_text), tuple(it.hidden))
                    if identity in seen_questions:
                        dropped["mirrored_question"] += 1
                        continue
                    seen_questions.add(identity)
                role_of[it.key] = role
            else:
                dropped["role_conflict" if role is not None else "no_role"] += 1
    sizes = [len(g) for g in members.values()]
    stats = {"groups": len(members), "largest_group": max(sizes, default=0), "merged": dict(sorted(merged.items())),
             "near_duplicate_impl": f"rsi.eval.benchmarks.dedup.near_duplicate_groups v{dedup.VERSION}"}
    return _Split(role_of, dropped, stats)


# --- protected content ---------------------------------------------------------------------------------

def _protected(box: Sequence[_Item], profile: DomainProfile) -> list[str]:
    """Normalised strings that may not occur on the training side: the whole text of every item of the
    evaluation package, its answer and hidden fields (each whole), and every canary."""
    out = set()
    for it in box:
        body = it.material.text if it.source.kind == "document" else ""  # with or without its title
        for s in (it.dedup_text, body or "", *it.hidden):
            n = dedup.normalize(s)
            if len(n) >= MIN_PROTECTED_CHARS:
                out.add(n)
    out.update(dedup.normalize(s.canary) for s in profile.sources if s.canary)
    return sorted(out - {""})


def _carriers(items: Sequence[_Item], needles: Sequence[str]) -> set[str]:
    """Keys of the items whose content (every field, normalised) contains one of ``needles``."""
    if not needles or not items:
        return set()
    parts = [dedup.normalize("\n".join(_leaves([it.material.text, list(it.material.rows or ()), it.material.template,
                                                it.material.answer, dict(it.material.meta)]))
                             + _dumps([it.material.answer, it.material.template, list(it.material.rows or ())]))
             for it in items]
    starts, pos = [], 0
    for p in parts:
        starts.append(pos)
        pos += len(p) + 1
    corpus = "\x00".join(parts)
    hit: set[str] = set()
    for needle in needles:
        i = corpus.find(needle)
        while i >= 0:
            k = bisect.bisect_right(starts, i) - 1
            hit.add(items[k].key)
            i = corpus.find(needle, starts[k] + len(parts[k]) + 1)
    return hit


# --- the exclusion index (training side) -------------------------------------------------------------

@dataclass(frozen=True)
class ExclusionIndex:
    """What self-generated training text must not be near: every item of the domain that is not ``train``
    (evaluation package and training-side evaluation sets alike), and the canaries.

    Keyed hashes only (``dedup.PublicIndex``, ``dedup.CanarySet``). ``is_near`` / ``blocks`` have the
    signatures of ``rsi.eval.benchmarks.target.TrainingIndex``, so it can be passed where that index
    is taken (``rsi.eval.isolation.filter_training_tasks(tasks, index=...)``). Callers drop silently.
    """

    index: dedup.PublicIndex
    canaries: dedup.CanarySet
    hidden: dedup.CanarySet = field(default_factory=dedup.CanarySet)

    def is_near(self, text: str, *, threshold: float = dedup.THRESHOLD,
                min_item_hits: int = dedup.MIN_ITEM_HITS) -> bool:
        return (self.canaries.found_in(text) or self.hidden.found_in(dedup.normalize(text))
                or self.index.is_near(text, threshold=threshold, min_item_hits=min_item_hits))

    def blocks(self, text: str) -> bool:
        return self.is_near(text)


def _write_exclusion(directory: Path, items: Sequence[_Item], role_of: Mapping[str, str],
                     profile: DomainProfile) -> int:
    docs = [(f"{role_of[it.key]}:{_sha(it.key)[:16]}", it.dedup_text) for it in items
            if role_of.get(it.key) not in (None, "train", SHARED) and it.dedup_text]
    dedup.PublicIndex.build(docs).save(directory / "exclusion.idx")
    canaries = dedup.CanarySet(dedup.filter_key(directory))
    hidden = dedup.CanarySet(dedup.filter_key(directory))
    for it in items:
        if role_of.get(it.key) not in (None, "train", SHARED):
            for val in it.hidden:
                norm = dedup.normalize(val)
                if len(norm) >= MIN_PROTECTED_CHARS:
                    hidden.add(norm)
    for s in profile.sources:
        if s.canary:
            canaries.add(s.canary)
    meta = {"canaries": canaries.entries(), "hidden": hidden.entries(), "documents": len(docs)}
    (directory / "exclusion.json").write_text(_dumps(meta) + "\n", encoding="utf-8")
    return len(docs)


def exclusion_index(manifest: DomainManifest) -> ExclusionIndex:
    """The exclusion index of an imported version (needs its key, readable by the training uid only)."""
    meta = json.loads(_verified(manifest, "exclusion.json"))
    _verified(manifest, "exclusion.idx")
    key = dedup.filter_key(manifest.dir)
    if key is None:
        raise DomainError(f"{manifest.dir}: the key of the exclusion index is missing or not readable here")
    canaries = dedup.CanarySet(key)
    for entry in meta["canaries"]:
        canaries.add_entry(entry)
    if "hidden" not in meta:
        raise DomainError("this index predates hidden-answer filtering; re-import the domain")
    hidden = dedup.CanarySet(key)
    for entry in meta["hidden"]:
        hidden.add_entry(entry)
    return ExclusionIndex(dedup.PublicIndex.load(manifest.dir / "exclusion.idx", key=key), canaries, hidden)


# --- sinks for the evaluation package ----------------------------------------------------------------

class EvalSink(Protocol):
    location: str  # recorded in the manifest: "box" or "local"

    def put(self, profile_id: str, data_version: str, files: Mapping[str, bytes]) -> None: ...


def _write_private(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class LocalEvalSink:
    """Without an eval box: ``<data_root>/domain_eval/<id>/<data_version>/``, readable by its owner only
    and outside the training-side tree. NOT isolation: the training uid can still read it."""

    location = "local"

    def __init__(self, data_root: str | os.PathLike[str]):
        self.root = Path(data_root) / LOCAL_EVAL_DIR

    def dir(self, profile_id: str, data_version: str) -> Path:
        return self.root / profile_id / data_version

    def put(self, profile_id: str, data_version: str, files: Mapping[str, bytes]) -> None:
        d = self.root
        for part in ("", profile_id, data_version):
            d = d / part if part else d
            d.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(d, 0o700)
        for name, data in files.items():
            _write_private(d / name, data)


class TarEvalSink:
    """The package as a tar stream for the eval box:
    ``rsi domain import ID --to-box | <evalbox> python -m rsi.eval.isolation import-domain``."""

    location = "box"

    def __init__(self, stream: IO[bytes]):
        self.stream = stream

    def put(self, profile_id: str, data_version: str, files: Mapping[str, bytes]) -> None:
        write_tar(self.stream, files)


def write_tar(stream: IO[bytes], files: Mapping[str, bytes]) -> None:
    """Regular files only, sorted, owner-only modes, no timestamps (the bytes depend on the files only)."""
    with tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as tf:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(files[name]), 0, 0o600
            tf.addfile(info, io.BytesIO(files[name]))
    stream.flush()


def package_items(directory: str | os.PathLike[str], role: str) -> list[Material]:
    """The items (with answers) of one role of an evaluation package - in the eval box, or the local
    directory. For the evaluator only; ``materials`` is the training side's reader."""
    d = Path(directory)
    meta = json.loads((d / PACKAGE_META).read_text(encoding="utf-8"))
    name = f"{role}.jsonl"
    if name not in meta["files"]:
        raise DomainError(f"the evaluation package {d} has no role {role!r}")
    data = (d / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["files"][name]:
        raise DomainError(f"{d / name} is not the file the package recorded")
    return [Material.from_json(json.loads(line)).with_role(role) for line in data.decode("utf-8").splitlines()
            if line.strip()]


# --- the manifest ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DomainManifest:
    dir: Path  # <data_root>/domains/<id>/<data_version>
    data: Mapping[str, Any]

    @property
    def data_version(self) -> str:
        return self.data["data_version"]

    @property
    def profile_id(self) -> str:
        return self.data["profile"]["id"]

    @property
    def profile_hash(self) -> str:
        return self.data["profile"]["profile_hash"]

    @property
    def counts(self) -> Mapping[str, Any]:
        return self.data["counts"]

    def pin(self) -> dict[str, Any]:
        return {**self.data["profile"], "data_version": self.data_version}


def _domain_dir(data_root: str | os.PathLike[str], profile_id: str) -> Path:
    return Path(data_root) / DOMAINS_DIR / profile_id


def current_data_version(profile_id: str, data_root: str | os.PathLike[str]) -> str | None:
    """The data version ``CURRENT`` points at (None: never imported)."""
    p = _domain_dir(data_root, profile_id) / CURRENT
    try:
        dv = json.loads(p.read_text(encoding="utf-8"))["data_version"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError):
        dv = None
    if not isinstance(dv, str) or not _HEX.match(dv):
        raise DomainError(f"{p} is damaged; import the domain again (rsi domain import {profile_id})")
    return dv


def load_manifest(profile: DomainProfile | str, data_root: str | os.PathLike[str],
                  data_version: str | None = None) -> DomainManifest:
    """The manifest of an imported version (default: the current one)."""
    pid = profile if isinstance(profile, str) else profile.id
    dv = data_version or current_data_version(pid, data_root)
    if dv is None:
        raise DomainError(f"domain {pid!r} has no imported data under {Path(data_root) / DOMAINS_DIR}; "
                          f"run `rsi domain import {pid}`")
    if not _HEX.match(dv):
        raise DomainError(f"{dv!r} is not a data version")
    d = _domain_dir(data_root, pid) / dv
    try:
        data = json.loads((d / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DomainError(f"domain {pid!r}: data version {dv} is not imported ({d / MANIFEST} is missing)") from None
    if data.get("data_version") != dv or data.get("profile", {}).get("id") != pid:
        raise DomainError(f"{d / MANIFEST} is not the manifest of {pid} {dv}")
    return DomainManifest(d, data)


def _verified(manifest: DomainManifest, name: str) -> bytes:
    entry = manifest.data["files"].get(name)
    if entry is None:
        raise DomainError(f"the manifest of {manifest.profile_id} {manifest.data_version} lists no {name}")
    data = (manifest.dir / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise DomainError(f"{manifest.dir / name} changed after it was imported; import the domain again")
    return data


def materials(profile: DomainProfile, manifest: DomainManifest, role: str = "train") -> list[Material]:
    """The training-side items of one role, sorted by id, each with ``meta["role"]``.

    ``role="train"`` is what the proposer and the trainers may read; ``steer`` / ``train_dev`` /
    ``meta_dev`` are evaluation material of the training side. ``gate`` and ``sealed`` (and ``steer``
    under ``protect_steer``) raise ``RoleViolation``: they are not on the training side at all.
    Tool specs are added for every role their source allows.
    """
    if role not in TRAIN_SIDE_ROLES:
        raise RoleViolation(f"role {role!r} is not training-side material; gate and sealed items exist only in "
                            "the evaluation package")
    if role not in manifest.data["training_side_roles"]:
        raise RoleViolation(f"role {role!r} of domain {manifest.profile_id} is protected (protect_steer): it exists "
                            "only in the evaluation package")
    if manifest.profile_hash != profile.profile_hash or manifest.profile_id != profile.id:
        raise DomainError(f"data version {manifest.data_version} was imported for another profile "
                          f"({manifest.profile_id} {manifest.profile_hash[:12]}, not {profile.id} "
                          f"{profile.profile_hash[:12]}); run `rsi domain import {profile.id}`")
    out = [Material.from_json(json.loads(line)).with_role(role)
           for line in _verified(manifest, f"{role}.jsonl").decode("utf-8").splitlines() if line.strip()]
    sources = {s.id: s for s in profile.sources}
    for line in _verified(manifest, f"{SHARED}.jsonl").decode("utf-8").splitlines():
        if line.strip():
            m = Material.from_json(json.loads(line))
            if role in sources[m.source_id].roles:
                out.append(m.with_role(role))
    return sorted(out, key=lambda m: m.id)


# --- import ------------------------------------------------------------------------------------------

def _jsonl(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return "".join(_dumps(r) + "\n" for r in rows).encode("utf-8")


def _source_files(profile: DomainProfile, src: SourceSpec) -> list[dict[str, Any]]:
    """The files of a source as the profile names them (no absolute paths: the version must not
    depend on where the repository is checked out)."""
    path = profile.resolve(src.path)
    out = []
    for f in data_files(path):
        rel = src.path.rstrip("/") + "/" + f.relative_to(path).as_posix() if path.is_dir() else src.path
        out.append({"path": rel, "sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size})
    return out


MIN_SKILL_CLUSTERS = 2  # an important skill's evidence needs at least this many groups (rsi.domain.bench)


def gate_evidence(profile: DomainProfile, items: Sequence[_Item], role_of: Mapping[str, str]
                  ) -> tuple[dict[str, Any], dict[str, Any]]:
    """What the gate role holds as promotion evidence - the operator's evaluation items (sources of kind
    ``benchmark``; ``rsi.domain.bench`` turns them into gate tasks), per skill (an item counts for its first
    skill, as the required suite counts it) and in all, items and groups (the bootstrap clusters) - and the
    shortfalls against the profile: a skill below its ``min_eval_items`` (an important one also below
    ``MIN_SKILL_CLUSTERS`` groups), all items below ``required.min_clusters`` groups. Counts only."""
    gate = [it for it in items if role_of.get(it.key) == "gate" and it.source.kind == "benchmark"]

    def group(it: _Item) -> str:
        return it.material.meta["_component"]

    per: dict[str, dict[str, set]] = {sk.id: {"items": set(), "groups": set()} for sk in profile.skills}
    for it in gate:
        first = it.material.skill_ids[0] if it.material.skill_ids else None
        if first in per:
            per[first]["items"].add(it.key)
            per[first]["groups"].add(group(it))
    evidence = {"items": len(gate), "groups": len({group(it) for it in gate}),
                "by_skill": {k: {"items": len(v["items"]), "groups": len(v["groups"])} for k, v in per.items()}}
    shortfalls: dict[str, Any] = {}
    for sk in profile.skills:
        have = evidence["by_skill"][sk.id]
        need_groups = min(MIN_SKILL_CLUSTERS, sk.min_eval_items) if sk.important else 0
        if have["items"] < sk.min_eval_items or have["groups"] < need_groups:
            shortfalls[sk.id] = {"gate_items": have["items"], "min_eval_items": sk.min_eval_items,
                                 "gate_groups": have["groups"], "min_groups": need_groups}
    if evidence["groups"] < profile.required.min_clusters:
        shortfalls["(all)"] = {"gate_groups": evidence["groups"], "min_clusters": profile.required.min_clusters}
    return evidence, shortfalls


def _counts(items: Sequence[_Item], role_of: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for role in (*ROLES, SHARED):
        mine = [it for it in items if role_of.get(it.key) == role]
        out[role] = {
            "items": len(mine),
            "by_skill": dict(sorted(Counter(s for it in mine for s in it.material.skill_ids).items())),
            "by_kind": dict(sorted(Counter(it.source.kind for it in mine).items())),
            "by_source": dict(sorted(Counter(it.source.id for it in mine).items())),
        }
    return out


def _read_items(profile: DomainProfile) -> list[_Item]:
    skills = set(profile.skill_ids())
    items: list[_Item] = []
    seen: dict[str, str] = {}
    for src in profile.sources:
        for rec, where in read_records(profile.resolve(src.path), src.kind):
            it = _item(profile, src, rec, where, skills)
            if it.key in seen:
                raise DomainError(f"source {src.id!r}: id {it.key.split('/', 1)[1]!r} occurs twice "
                                  f"({seen[it.key]} and {where})")
            seen[it.key] = where
            items.append(it)
    return items


def _fingerprints(it: _Item) -> set[str]:
    """Cross-version identities independent of role, record numbering and source name."""
    ids = {"item:" + _sha(it.key)[:16]}
    ids.update("group:" + _sha(_dumps(g)) for g in it.groups)
    for text in (it.dedup_text, it.material.text if it.source.kind == "document" else ""):
        if text and (norm := dedup.normalize(text)):
            ids.add("text:" + _sha(norm))
    return ids


def _check_history(profile: DomainProfile, data_root: str | os.PathLike[str], side: Sequence[_Item]) -> None:
    top = _domain_dir(data_root, profile.id)
    protected, indexed, legacy = set(), set(), []
    # Never trust just CURRENT. An omitted record may reappear after several versions.
    for d in sorted(top.iterdir()) if top.is_dir() else ():
        if not _HEX.fullmatch(d.name):
            continue
        old = load_manifest(profile.id, data_root, d.name)
        if "protected.json" in old.data["files"]:
            protected.update(json.loads(_verified(old, "protected.json")))
            indexed.add(_sha(_dumps([old.data["profile"], old.data["sources"]])))
        else:
            legacy.append(old)
            roles = old.data["eval_package"]["roles"]
            protected.update("item:" + k for k, role in json.loads(_verified(old, "assignment.json")).items()
                             if role in roles)
    for old in legacy:
        # V1 knew only record IDs. Reimport the original files before editing them.
        if _sha(_dumps([old.data["profile"], old.data["sources"]])) in indexed:
            continue
        if old.data["profile"] != profile.identity() or any(
            prev["files"] != _source_files(profile, profile.source(prev["id"])) for prev in old.data["sources"]
        ):
            raise DomainError(f"{old.dir}: legacy protection index. Re-import its original sources before updating")
    moved = sum(not protected.isdisjoint(_fingerprints(it)) for it in side)
    if moved:
        raise DomainError(f"domain {profile.id!r}: this import would move {moved} item(s) of a historical evaluation "
                          "package into training-side roles. Check record, text and source group identities "
                          "or pass --force to override knowingly")


def import_domain(profile: DomainProfile, data_root: str | os.PathLike[str], *, eval_sink: EvalSink | None = None,
                  force: bool = False) -> DomainManifest:
    """Import the data of ``profile`` (see the module docstring). Returns the new manifest.

    ``eval_sink`` receives the evaluation package (default ``LocalEvalSink(data_root)``; a
    ``TarEvalSink`` hands it to the eval box). Refuses, unless ``force``, an import that would move an
    item of any previous version's evaluation package into a training-side role (an evaluation item
    must never become training material). Importing unchanged data again gives the same
    ``data_version`` and leaves the training side as it is.
    """
    problems = check_profile(profile, registries=False)
    if problems:
        raise DomainError(f"profile {profile.id!r} is not usable:\n" + "\n".join(f"  {p}" for p in problems))
    sink = eval_sink if eval_sink is not None else LocalEvalSink(data_root)
    items = _read_items(profile)
    split = _assign(profile, items)
    role_of = split.role_of
    box_roles = EVAL_ROLES + (("steer",) if profile.protect_steer else ())
    side_roles = tuple(r for r in TRAIN_SIDE_ROLES if r not in box_roles)
    box = [it for it in items if role_of.get(it.key) in box_roles]
    side = [it for it in items if role_of.get(it.key) in side_roles]
    for it in side:
        if role_of[it.key] == "steer" and it.source.canary:
            # A standalone metadata tag on a public steer row is not part of
            # the problem. A canary in any actual text or answer still blocks it.
            meta = {k: v for k, v in it.material.meta.items()
                    if not (k in ("canary", "canary_note") and v == it.source.canary)}
            it.material = replace(it.material, meta=meta)
    for key in sorted(_carriers(side, _protected(box, profile))):
        del role_of[key]
        split.dropped["carries_protected_content"] += 1
    side = [it for it in side if it.key in role_of]

    files: dict[str, bytes] = {}
    for role in side_roles:
        files[f"{role}.jsonl"] = _jsonl(it.material.to_json() for it in sorted(side, key=lambda x: x.key)
                                        if role_of[it.key] == role)
    files[f"{SHARED}.jsonl"] = _jsonl(it.material.to_json() for it in items if role_of.get(it.key) == SHARED)
    assignment = {_sha(k)[:16]: r for k, r in sorted(role_of.items())}
    files["assignment.json"] = (_dumps(assignment) + "\n").encode()
    package = {f"{role}.jsonl": _jsonl(it.material.to_json() for it in sorted(box, key=lambda x: x.key)
                                       if role_of.get(it.key) == role) for role in box_roles}
    package[f"{SHARED}.jsonl"] = files[f"{SHARED}.jsonl"]

    if not force:
        _check_history(profile, data_root, side)
    protected = sorted({fp for it in box for fp in _fingerprints(it)})
    files["protected.json"] = (_dumps(protected) + "\n").encode()

    sources = [{"id": s.id, "kind": s.kind, "version": s.version, "license": s.license, "trainable": s.trainable,
                "roles": list(s.roles), "purpose": s.purpose, "files": _source_files(profile, s)}
               for s in profile.sources]
    roles = {}
    for role in ROLES:
        used = {it.source.id for it in items if role_of.get(it.key) == role}
        roles[role] = {"purpose": ROLE_PURPOSE[role],
                       "where": "eval_package" if role in box_roles else "training_side",
                       "sources": [{k: s[k] for k in ("id", "version", "license", "purpose")}
                                   for s in sources if s["id"] in used]}
    counts = _counts(items, role_of)
    evidence, shortfalls = gate_evidence(profile, items, role_of)
    core = {
        "format": IMPORT_FORMAT,
        "profile": profile.identity(),
        "sources": sources,
        "splits": profile.splits.model_dump(mode="json"),
        "split_salt": SPLIT_SALT,
        "training_side_roles": list(side_roles),
        "roles": roles,
        "counts": counts,
        "dropped": dict(sorted(split.dropped.items())),
        "grouping": split.stats,
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for name, data in sorted(files.items())},
        "eval_package": {"location": sink.location, "roles": list(box_roles),
                         "files": {name: hashlib.sha256(data).hexdigest() for name, data in sorted(package.items())},
                         "items": {r: counts[r]["items"] for r in box_roles}},
        "gate_evidence": evidence,
        "evidence_shortfalls": shortfalls,
    }
    # where the evaluation package went (the box or a local copy) is recorded, but it is not part of the data:
    # an import into the box and a local one of the same data and split are the same data version
    data_version = _sha(_dumps({**core, "eval_package": {k: v for k, v in core["eval_package"].items()
                                                         if k != "location"}}))[:16]
    schema = None  # the file's text (key order kept: prompts show it), for an evaluator without the profile file
    if profile.io.output_schema:
        schema = profile.resolve(profile.io.output_schema).read_bytes().decode("utf-8")  # bytes as hashed
    package[PACKAGE_META] = (_dumps({"profile": profile.identity(), "canonical_profile": profile.canonical(),
                                     "data_version": data_version, "roles": list(box_roles),
                                     "files": core["eval_package"]["files"], "output_schema_text": schema}) + "\n"
                             ).encode()

    top = _domain_dir(data_root, profile.id)
    dest = top / data_version
    top.mkdir(parents=True, exist_ok=True)
    if not (dest / MANIFEST).is_file():
        tmp = top / f".{data_version}.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(mode=0o755)
        try:
            for name, data in files.items():
                (tmp / name).write_bytes(data)
            n_excluded = _write_exclusion(tmp, items, role_of, profile)
            manifest = dict(core)
            manifest["files"] = {**core["files"], **{name: {"sha256": hashlib.sha256((tmp / name).read_bytes())
                                                            .hexdigest(), "bytes": (tmp / name).stat().st_size}
                                                     for name in _UNKEYED}}
            manifest |= {"data_version": data_version, "exclusion": {"documents": n_excluded},
                         "imported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            (tmp / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
            os.rename(tmp, dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    sink.put(profile.id, data_version, package)
    pointer = top / f".{CURRENT}.{os.getpid()}.tmp"
    pointer.write_text(json.dumps({"data_version": data_version, "profile_hash": profile.profile_hash}) + "\n",
                       encoding="utf-8")
    os.replace(pointer, top / CURRENT)
    return load_manifest(profile.id, data_root, data_version)


# --- runs: the data a generation was started with ------------------------------------------------------

def run_pin(profile: DomainProfile, data_root: str | os.PathLike[str]) -> dict[str, Any]:
    """What a run pins of its domain: the profile identity and the current data version (None when
    nothing is imported yet)."""
    return {**profile.identity(), "data_version": current_data_version(profile.id, data_root)}


def require_data(profile: DomainProfile, data_root: str | os.PathLike[str]) -> DomainManifest:
    """The current imported version, checked to belong to this profile and to be unchanged on disk;
    raises ``DomainError`` when a run could not use it."""
    manifest = load_manifest(profile, data_root)
    if manifest.data.get("format") != IMPORT_FORMAT:
        raise DomainError("re-import the original domain data to upgrade its protection index")
    if manifest.profile_hash != profile.profile_hash:
        raise DomainError(f"the imported data of domain {profile.id!r} ({manifest.data_version}) belongs to another "
                          f"version of the profile; run `rsi domain import {profile.id}`")
    for name in manifest.data["files"]:
        _verified(manifest, name)
    return manifest


def pin_generation(gen_dir: str | os.PathLike[str], pin: Mapping[str, Any], *, allow_change: bool = False
                   ) -> dict[str, Any]:
    """Record the domain a generation starts with (``<gen dir>/domain.json``), or check it on resume.

    A resumed generation whose domain data version or profile differs raises ``DataVersionChanged``
    unless ``allow_change`` (the first record is kept either way).
    """
    path = Path(gen_dir) / "domain.json"
    want = json.loads(_dumps(dict(pin)))
    if path.is_file():
        have = json.loads(path.read_text(encoding="utf-8"))
        if have != want and not allow_change:
            changed = sorted(k for k in set(have) | set(want) if have.get(k) != want.get(k))
            raise DataVersionChanged(
                f"generation {Path(gen_dir).name} was started with domain {have.get('id')} data version "
                f"{have.get('data_version')} (profile {str(have.get('profile_hash'))[:12]}); now it is "
                f"{want.get('data_version')} (profile {str(want.get('profile_hash'))[:12]}); changed: "
                f"{', '.join(changed)}. Re-import the data the generation started with, or pass --allow-drift")
        return have
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(_dumps(want) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return want


def summary(manifest: DomainManifest) -> dict[str, Any]:
    """Counts only: what ``rsi domain import / show`` print."""
    d = manifest.data
    return {"profile": d["profile"], "data_version": d["data_version"],
            "items": {r: c["items"] for r, c in d["counts"].items()}, "dropped": d["dropped"],
            "grouping": d["grouping"], "eval_package": {k: d["eval_package"][k] for k in ("location", "items")},
            "gate_evidence": d.get("gate_evidence"), "evidence_shortfalls": d["evidence_shortfalls"],
            "dir": str(manifest.dir)}
