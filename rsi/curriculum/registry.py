"""Registry of task families (docs/PLAN.md §4.3 "問題の型").

    from rsi.curriculum import registry
    fam = registry.get("bugfix")
    batch = await fam.propose(client, 16, gen=3, ckpt="g2", seed=7, difficulty=0.4,
                              state_dir=state_dir, inference=cfg)
    att = await registry.family_for(task).attempt(client, task, config=cfg, seed=1, ckpt="g2")
    verdict = registry.family_for(task).verify(task, att.text, attempt_id=att.attempt_id)

``state_dir`` holds whatever a family persists between generations (one ``<family>.json`` file
each: the AZR triple buffer, the deduplication keys of the other families). ``attempt`` is one
sample: a single ``client.complete`` on ``task.prompt`` (or on ``messages`` when a revision
conversation is supplied) for every family except ``tool_use``, which runs the multi-turn
function-calling loop and returns one composed ``Attempt``.

Only ``Task.prompt`` may be shown to the model; ``Task.verifier_spec`` holds what verification
needs. ``feedback(verdict)`` is built from the verdict's flags through fixed tables, so it never
contains a hidden expected value.
"""
from __future__ import annotations

from rsi.curriculum.families.azr import AzrFamily
from rsi.curriculum.families.base import FamilyBatch, TaskFamily
from rsi.curriculum.families.bugfix import BugfixFamily
from rsi.curriculum.families.doc_qa import DocQaFamily
from rsi.curriculum.families.lean import LeanFamily
from rsi.curriculum.families.logic_z3 import LogicZ3Family
from rsi.curriculum.families.math_sympy import MathSympyFamily
from rsi.curriculum.families.struct_transform import StructTransformFamily
from rsi.curriculum.families.tool_use import ToolUseFamily
from rsi.store.schemas import Task

__all__ = ["FAMILIES", "FamilyBatch", "TaskFamily", "family_for", "get", "register"]

FAMILIES: dict[str, TaskFamily] = {}
_BY_KIND: dict[str, str] = {}


def register(family: TaskFamily, *, replace: bool = False) -> TaskFamily:
    """Add a family. Its name and every one of its kinds must be unused (unless ``replace``)."""
    if not family.name or not family.kinds:
        raise ValueError("a family needs a name and at least one kind")
    if family.name in FAMILIES and not replace:
        raise ValueError(f"family {family.name!r} is already registered")
    for kind in family.kinds:
        owner = _BY_KIND.get(kind)
        if owner is not None and owner != family.name:
            raise ValueError(f"task kind {kind!r} already belongs to family {owner!r}")
    for kind, owner in list(_BY_KIND.items()):
        if owner == family.name:
            del _BY_KIND[kind]
    FAMILIES[family.name] = family
    for kind in family.kinds:
        _BY_KIND[kind] = family.name
    return family


def get(name: str) -> TaskFamily:
    try:
        return FAMILIES[name]
    except KeyError:
        raise KeyError(f"unknown task family {name!r}; registered: {sorted(FAMILIES)}") from None


def family_for(task: Task) -> TaskFamily:
    """The family that owns ``task.kind``."""
    try:
        return FAMILIES[_BY_KIND[task.kind]]
    except KeyError:
        raise KeyError(f"no task family owns kind {task.kind!r} (task {task.task_id})") from None


def _register_builtin() -> None:
    for family in (AzrFamily(), BugfixFamily(), LogicZ3Family(), MathSympyFamily(), ToolUseFamily(), LeanFamily()):
        register(family)
    # domain families (dev instruction 1/2, step 3): their `propose` also takes profile / manifest / skill_quotas
    for family in (DocQaFamily(), StructTransformFamily()):
        register(family)


_register_builtin()
