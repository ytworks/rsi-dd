"""Machinery shared by the domain task families ``doc_qa`` and ``struct_transform`` (dev instruction 1/2, step 3).

A domain family proposes like every other family (``ProposalFamily``: one model call per proposal,
parse, deduplicate, validate in the sandbox / deterministically), and additionally reads a domain
profile (``rsi.domain.profile.DomainProfile``) and its training materials:

    batch = await registry.get("doc_qa").propose(
        client, 16, gen=g, ckpt=ck, seed=s, difficulty=d, state_dir=state_dir, inference=cfg,
        capability_hint=hint, profile=profile, manifest=manifest, skill_quotas={"lookup_step": 6})

Materials come ONLY from ``rsi.domain.data.materials(profile, manifest, role="train")`` (the family
calls it itself). ``materials=`` may be passed instead (tests); every material is then checked
against the profile: its source must be trainable with the ``train`` role, and a material that
carries a role (``role`` or ``meta["role"]``) must carry ``train``. Anything else raises before
any model request.

Per call the family fixes a skill of the profile's taxonomy (quotas first, see ``plan_skills``),
the materials shown, the difficulty parameters and the output contract; the same local model
writes the task. Calls whose skill has no usable material are not sent and are recorded as
``unavailable:no_material``.

Every record of the batch carries ``skill``, ``material_ids``, ``variant``, ``verifiable`` and,
when the proposal was not accepted, ``excluded_reason`` (``ambiguous:*``: the answer could not be
determined unambiguously; ``invalid:*``: the task is malformed or false). ``DomainBatch.skill_stats``
holds per skill: requested calls, generated (parsed) proposals, duplicates and the duplicate rate,
verifiable proposals (answer determined by machine) and the verifiable rate, accepted proposals,
tasks, and the exclusion reasons. Excluded proposals never become tasks, so they never reach a
learning reward; they are counted here.

Deduplication state lives in ``<state_dir>/domains/<profile id>/<family>.json``: tasks of one
domain are never compared with, or shown next to, another domain's.
"""
from __future__ import annotations

import copy
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rsi.curriculum.families.base import (
    ACCEPTED,
    FamilyBatch,
    ProposalFamily,
    count_rejections,
    make_record,
)
from rsi.store.schemas import InferenceConfig, Task, content_hash, derive_seed

VALIDATED = "validated"   # flag of a built proposal: its answer was determined by machine


def pget(obj: Any, key: str, default: Any = None) -> Any:
    """``obj[key]`` for a mapping, ``obj.key`` otherwise (profiles and materials may be pydantic or dicts)."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, Mapping):
        return {str(k): _dump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dump(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


# --- the profile as the families read it ----------------------------------------

@dataclass(frozen=True)
class Skill:
    id: str
    description: str
    weight: float          # share of the calls left after the quotas (the skill's min_train_items, at least 1)


@dataclass(frozen=True)
class SourceRule:
    trainable: bool
    roles: tuple[str, ...]
    group_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfileView:
    id: str
    version: str
    hash: str
    language: str
    title: str
    purpose: str
    out_of_scope: tuple[str, ...]
    skills: tuple[Skill, ...]
    tools: tuple[str, ...]
    families: tuple[str, ...]
    scorer: str
    answer_contract: str
    abstain: Any                       # io.abstain if the profile sets it (word or list), else None
    output_schema: Any                 # the loaded JSON Schema (dict / bool) or None
    sources: Mapping[str, SourceRule]

    @classmethod
    def of(cls, profile: Any) -> ProfileView:
        pid = pget(profile, "id")
        if not isinstance(pid, str) or not pid:
            raise ValueError("the domain profile has no id")
        io = pget(profile, "io") or {}
        skills = []
        for s in pget(profile, "skills") or ():
            sid = pget(s, "id")
            if not isinstance(sid, str) or not sid:
                raise ValueError(f"profile {pid}: a skill without an id")
            skills.append(Skill(sid, str(pget(s, "description") or ""),
                                float(max(1, int(pget(s, "min_train_items") or 1)))))
        if not skills:
            raise ValueError(f"profile {pid}: no skills")
        sources = {}
        for src in pget(profile, "sources") or ():
            sources[str(pget(src, "id"))] = SourceRule(bool(pget(src, "trainable", False)),
                                                       tuple(str(r) for r in pget(src, "roles") or ()),
                                                       tuple(str(g) for g in pget(src, "group_by") or ()))
        fams = pget(profile, "families") or {}
        phash = pget(profile, "profile_hash") or content_hash(_dump(profile))
        return cls(
            id=pid, version=str(pget(profile, "version", "")), hash=str(phash),
            language=str(pget(profile, "language") or "en"), title=str(pget(profile, "title") or pid),
            purpose=str(pget(profile, "purpose") or ""),
            out_of_scope=tuple(str(x) for x in pget(profile, "out_of_scope") or ()),
            skills=tuple(skills), tools=tuple(str(t) for t in pget(profile, "tools") or ()),
            families=tuple(fams) if isinstance(fams, Mapping) else tuple(str(f) for f in fams),
            scorer=str(pget(profile, "scorer") or ""), answer_contract=str(pget(io, "answer_contract") or ""),
            abstain=pget(io, "abstain"), output_schema=load_output_schema(profile), sources=sources,
        )

    def lineage(self) -> dict[str, str]:
        return {"id": self.id, "version": self.version, "hash": self.hash}

    def skill(self, sid: str) -> Skill:
        return next(s for s in self.skills if s.id == sid)

    def group_key(self, m: MaterialView) -> str:
        """Materials with the same key are revisions / copies of one item (the source's ``group_by``
        fields, as the import groups them; else ``meta.group`` / ``meta.doc_id``; else the id)."""
        if component := m.meta.get("_component"):
            return str(component)
        rule = self.sources.get(m.source_id)
        fields = rule.group_by if rule else ()
        vals = [json.dumps(m.meta.get(g), ensure_ascii=False, sort_keys=True) for g in fields
                if m.meta.get(g) not in (None, "")]
        if vals:
            return f"{m.source_id}:{'|'.join(vals)}"
        return str(m.meta.get("group") or m.meta.get("doc_id") or m.id)


def load_output_schema(profile: Any) -> Any:
    """``io.output_schema`` as a JSON Schema: inline (dict / bool) or a path relative to the profile's
    directory (``profile.dir``). None if the profile has none."""
    io = pget(profile, "io") or {}
    loaded = pget(profile, "output_schema_json")          # if the loader already resolved it
    if loaded is not None:
        return loaded
    ref = pget(io, "output_schema")
    if ref is None or isinstance(ref, (dict, bool)):
        return ref
    resolve = getattr(profile, "resolve", None)
    path = Path(resolve(str(ref))) if callable(resolve) else Path(str(ref))
    if not path.is_absolute():
        base = pget(profile, "dir")
        if base is None:
            raise ValueError(f"profile {pget(profile, 'id')}: output_schema {ref} is relative and the profile "
                             "has no directory")
        path = Path(base) / path
    return json.loads(path.read_text(encoding="utf-8"))


# --- materials --------------------------------------------------------------------

@dataclass(frozen=True)
class MaterialView:
    id: str
    source_id: str
    source_version: str
    kind: str
    skill_ids: tuple[str, ...]
    text: str | None
    rows: Any
    template: Any
    meta: Mapping[str, Any]

    @classmethod
    def of(cls, m: Any) -> MaterialView:
        rows = pget(m, "rows")
        if isinstance(rows, (list, tuple)):
            rows = [dict(r) if isinstance(r, Mapping) else r for r in rows]
        return cls(id=str(pget(m, "id")), source_id=str(pget(m, "source_id")),
                   source_version=str(pget(m, "source_version") or ""), kind=str(pget(m, "kind")),
                   skill_ids=tuple(str(s) for s in pget(m, "skill_ids") or ()),
                   text=pget(m, "text"), rows=rows, template=pget(m, "template"),
                   meta=dict(pget(m, "meta") or {}))

    @property
    def doc_id(self) -> str:
        """The stable id a citation names (the same for every revision): ``meta.doc_id``, else the record id."""
        if self.meta.get("doc_id") not in (None, ""):
            return str(self.meta["doc_id"])
        prefix = self.source_id + "/"
        return self.id.removeprefix(prefix)

    @property
    def version(self) -> str:
        """The document version a citation names: ``meta.version`` when the import sets one, else the source's."""
        return str(self.meta.get("version") or self.source_version)

    def serves(self, skill: str) -> bool:
        """A material without skill tags serves every skill."""
        return not self.skill_ids or skill in self.skill_ids


MEASURE_ROLES = ("train_dev", "meta_dev")  # training-side evaluation sets a proposal may be written from


def train_materials(pv: ProfileView, profile: Any, manifest: Any = None,
                    materials: Sequence[Any] | None = None, role: str = "train") -> list[MaterialView]:
    """The materials a proposal may draw from, sorted by id. Raises on anything that is not material of
    ``role``: ``train`` for training tasks (see the module docstring); ``train_dev`` / ``meta_dev`` only for
    the training side's own held-out measurements (``rsi.pipeline.domain_dev``), whose tasks never train.
    Gate, sealed and steer material is never a proposal's."""
    if role != "train" and role not in MEASURE_ROLES:
        raise ValueError(f"proposals may use train material, or {MEASURE_ROLES} for a held-out measurement; "
                         f"not {role!r}")
    if materials is None:
        if manifest is None:
            raise ValueError("a domain family needs manifest= (or materials=) to find its training materials")
        from rsi.domain.data import (
            materials as load_materials,  # the domain import's API
        )
        materials = load_materials(profile, manifest, role=role)
    out = []
    for m in materials:
        v = MaterialView.of(m)
        got = pget(m, "role") or v.meta.get("role")
        if got is not None and got != role:
            raise ValueError(f"material {v.id} has role {got!r}; these proposals may only use {role} material")
        rule = pv.sources.get(v.source_id)
        if rule is None:
            raise ValueError(f"material {v.id}: source {v.source_id!r} is not in profile {pv.id}")
        if role not in rule.roles or (role == "train" and not rule.trainable):
            raise ValueError(f"material {v.id}: source {v.source_id!r} may not feed {role} proposals "
                             f"(trainable={rule.trainable}, roles={list(rule.roles)})")
        out.append(v)
    return sorted(out, key=lambda v: v.id)


# --- skills per call ----------------------------------------------------------------

def largest_remainder(total: int, weights: Mapping[str, float], order: Sequence[str]) -> dict[str, int]:
    """``total`` split in proportion to ``weights`` (integers summing to ``total``; ties in ``order``)."""
    if total <= 0 or not weights or sum(weights.values()) <= 0:
        return {k: 0 for k in order}
    s = sum(weights.values())
    exact = {k: total * weights.get(k, 0.0) / s for k in order}
    out = {k: int(exact[k]) for k in order}
    left = total - sum(out.values())
    for k in sorted(order, key=lambda k: (-(exact[k] - out[k]), order.index(k)))[:left]:
        out[k] += 1
    return out


def plan_skills(skills: Sequence[Skill], n_calls: int, quotas: Mapping[str, Any] | None, seed: int,
                usable: set[str]) -> list[str]:
    """The skill of every call, deterministic in ``seed``.

    ``quotas`` (from the caller, e.g. ANALYZE's per-skill shortfall) maps skill -> minimum number of
    calls; they are served first (scaled down by largest remainder if they exceed ``n_calls``).
    The rest is shared among the ``usable`` skills (those with material) in proportion to their
    weights. Calls of skills without material come last in the order (they are not sent).
    """
    order = [s.id for s in skills]
    quotas = dict(quotas or {})
    unknown = sorted(set(quotas) - set(order))
    if unknown:
        raise ValueError(f"skill quotas name skills the profile does not have: {unknown}")
    q = {k: max(0, int(v)) for k, v in quotas.items()}
    if sum(q.values()) > n_calls:
        q = largest_remainder(n_calls, {k: float(v) for k, v in q.items()}, [k for k in order if k in q])
    counts = Counter({k: v for k, v in q.items() if v})
    rest = n_calls - sum(counts.values())
    weights = {s.id: s.weight for s in skills if s.id in usable}
    counts.update(largest_remainder(rest, weights, [k for k in order if k in weights]))
    if rest > 0 and not weights:                         # nothing usable: the calls still count, per skill
        counts.update(largest_remainder(rest, {s.id: s.weight for s in skills}, order))
    plan = [k for k in order for _ in range(counts.get(k, 0))]
    random.Random(derive_seed(seed, "skills")).shuffle(plan)
    plan.sort(key=lambda k: k not in usable)            # stable: unusable skills last
    return plan


# --- per-call plans and the batch ------------------------------------------------------

@dataclass(frozen=True)
class CallPlan:
    index: int
    skill: str
    difficulty: float
    materials: tuple[MaterialView, ...]          # the first is the main one
    variant: str = "standard"
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def material_ids(self) -> list[str]:
        return [m.id for m in self.materials]


@dataclass(frozen=True)
class DomainBatch(FamilyBatch):
    """``FamilyBatch`` plus the per-skill statistics and the counted exclusions of a domain family."""
    skill_stats: dict = field(default_factory=dict)
    excluded: dict = field(default_factory=dict)       # exclusion reason -> count (ambiguous:* and invalid:*)


_NOT_GENERATED = ("request_failed", "truncated", "unavailable")


def skill_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per skill: requested, generated, duplicates, duplicate_rate, verifiable, verifiable_rate,
    accepted, tasks, excluded (reason -> count). Rates are over ``generated`` (proposals that parsed)."""
    out: dict[str, dict[str, Any]] = {}
    for r in records:
        st = out.setdefault(str(r.get("skill") or "-"), {"requested": 0, "generated": 0, "duplicates": 0,
                                                         "verifiable": 0, "accepted": 0, "tasks": 0,
                                                         "excluded": Counter()})
        status = str(r["status"])
        st["requested"] += 1
        if status.split(":")[0] in _NOT_GENERATED or status.startswith("parse:"):
            continue
        st["generated"] += 1
        if status in ("duplicate", "near_duplicate"):
            st["duplicates"] += 1
        if r.get("verifiable"):
            st["verifiable"] += 1
        if status == ACCEPTED:
            st["accepted"] += 1
            st["tasks"] += len(r.get("task_ids") or ())
        elif status.startswith(("ambiguous:", "invalid:")):
            st["excluded"][status] += 1
    for st in out.values():
        g = st["generated"]
        st["duplicate_rate"] = round(st["duplicates"] / g, 6) if g else 0.0
        st["verifiable_rate"] = round(st["verifiable"] / g, 6) if g else 0.0
        st["excluded"] = dict(sorted(st["excluded"].items()))
    return dict(sorted(out.items()))


class DomainFamily(ProposalFamily):
    """A ``ProposalFamily`` that works for one domain profile per ``propose`` call.

    Subclasses set ``scorer`` (the registered scorer their tasks use; the profile must name the
    same one) and ``material_kinds``, and implement ``plan_call`` besides the usual hooks; the
    hooks read the call's plan with ``self.plan_for(call_seed)`` and the profile with ``self.pv``.
    """
    scorer: str = ""
    material_kinds: tuple[str, ...] = ()

    pv: ProfileView
    _plans: dict[int, CallPlan]
    _materials: list[MaterialView]        # the usable ones (``usable``)
    _all_materials: list[MaterialView]    # every training material of the profile (templates, tool specs, ...)

    # -- hooks ----------------------------------------------------------------
    def plan_call(self, index: int, call_seed: int, skill: str, difficulty: float,
                  candidates: list[MaterialView]) -> CallPlan | str:
        """The plan of one call (``candidates``: the usable materials serving ``skill``), or the reason
        the call cannot be made (recorded as ``unavailable:<reason>``; the call is not sent)."""
        raise NotImplementedError

    def plan_for(self, call_seed: int) -> CallPlan:
        return self._plans[call_seed]

    def usable(self, m: MaterialView) -> bool:
        return m.kind in self.material_kinds

    def serves(self, m: MaterialView, skill: str) -> bool:
        """Whether a usable material can give tasks of `skill` (default: it is tagged with it, or untagged)."""
        return m.serves(skill)

    # -- loop -------------------------------------------------------------------
    async def propose(self, client: Any, n_calls: int, *, gen: int, ckpt: str, seed: int, difficulty: float,
                      state_dir: Path, inference: InferenceConfig, capability_hint: str = "",
                      profile: Any = None, manifest: Any = None, materials: Sequence[Any] | None = None,
                      skill_quotas: Mapping[str, Any] | None = None, material_role: str = "train") -> DomainBatch:
        if n_calls < 0:
            raise ValueError("n_calls must be >= 0")
        if profile is None:
            records = [make_record(self.name, i, "unavailable:no_profile") for i in range(n_calls)]
            return DomainBatch([], records, count_rejections(records), n_calls, skill_stats(records), {})
        pv = ProfileView.of(profile)
        if pv.families and self.name not in pv.families:
            raise ValueError(f"profile {pv.id} does not use the task family {self.name!r} ({list(pv.families)})")
        if pv.scorer != self.scorer:
            raise ValueError(f"family {self.name} makes {self.scorer} tasks; profile {pv.id} names scorer "
                             f"{pv.scorer!r}")
        self.check_profile(pv)
        every = train_materials(pv, profile, manifest, materials, role=material_role)
        mats = [m for m in every if self.usable(m)]
        usable_skills = {s.id for s in pv.skills if any(self.serves(m, s.id) for m in mats)}
        skills = plan_skills(pv.skills, n_calls, skill_quotas, derive_seed(seed, self.name, gen), usable_skills)

        bound = copy.copy(self)
        bound.pv, bound._materials, bound._all_materials, bound._plans = pv, mats, every, {}
        plans: list[CallPlan | str] = []
        d = min(1.0, max(0.0, float(difficulty)))
        sent = 0
        for skill in skills:
            cands = [m for m in mats if bound.serves(m, skill)]
            cs = self.call_seed(seed, gen, sent)
            plan = bound.plan_call(sent, cs, skill, d, cands) if cands else "no_material"
            plans.append(plan)
            if isinstance(plan, CallPlan):
                bound._plans[cs] = plan
                sent += 1
        planned = [p for p in plans if isinstance(p, CallPlan)]
        unplanned = [(s, p) for s, p in zip(skills, plans) if not isinstance(p, CallPlan)]
        base = await ProposalFamily.propose(bound, client, len(planned), gen=gen, ckpt=ckpt, seed=seed,
                                            difficulty=d, state_dir=Path(state_dir) / "domains" / pv.id,
                                            inference=inference, capability_hint=capability_hint)
        records = []
        for plan, rec in zip(planned, base.records):
            records.append(self._decorate(rec, plan.skill, plan.material_ids, plan.variant))
        for k, (skill, why) in enumerate(unplanned):
            records.append(self._decorate(make_record(self.name, len(planned) + k, f"unavailable:{why}"),
                                          skill, [], "none"))
        excluded = Counter(r["excluded_reason"] for r in records if r.get("excluded_reason"))
        return DomainBatch(base.tasks, records, count_rejections(records), n_calls, skill_stats(records),
                           dict(sorted(excluded.items())))

    def check_profile(self, pv: ProfileView) -> None:
        """Family-specific profile requirements (raise ValueError)."""

    # -- the operator's evaluation items ------------------------------------------------------
    def eval_task(self, profile: Any, item: Any, context: Sequence[Any]) -> Task | str:
        """An operator-written evaluation item (a ``benchmark`` material of the domain's evaluation
        package: prompt in ``text``, expected answer in ``answer``, hidden fields in
        ``meta["verifier"]``) as a task of this family, scored exactly like the family's own tasks;
        or the reason it cannot be one (a data error of the item, counted by the caller).
        ``context``: the other materials of the same role of the package (documents, tables,
        tool specs). For the evaluator only: the result holds the answer."""
        return "family_has_no_eval_tasks"

    def eval_attempt_needs_tools(self, task: Task) -> bool:
        """Whether an attempt at an evaluation task of this family is an episode with tools."""
        return False

    @staticmethod
    def _decorate(rec: dict, skill: str, material_ids: list[str], variant: str) -> dict:
        status = rec["status"]
        out = {**rec, "skill": skill, "material_ids": material_ids, "variant": variant,
               "verifiable": VALIDATED in rec.get("flags", ())}
        if status.startswith(("ambiguous:", "invalid:")):
            out["excluded_reason"] = status
        return out


def window(text: str, max_chars: int, seed: int) -> tuple[int, int]:
    """A ``[start, end)`` window of at most ``max_chars`` of ``text``, starting at a line start chosen by seed."""
    if len(text) <= max_chars:
        return 0, len(text)
    starts = [0] + [i + 1 for i, c in enumerate(text[:len(text) - max_chars]) if c == "\n"]
    start = random.Random(derive_seed(seed, "window")).choice(starts)
    end = start + max_chars
    cut = text.rfind("\n", start, end)
    return start, (cut + 1 if cut > start + max_chars // 2 else end)
