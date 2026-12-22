"""Shared pieces of the pilot experiments.

The pilots train on tasks from the procedural generator, which the real system
never does (PLAN §4.9: training data is self-generated only). To still measure
transfer to unseen task templates without touching the gate / sealed families,
every 4th non-reserved template is held out of training here.
"""
from __future__ import annotations

from rsi.eval.holdout_gen import templates_for


def template_ids(split: str = "diag") -> list[str]:
    return sorted(t.id if hasattr(t, "id") else t.name for t in templates_for(split))


def heldout_templates() -> set[str]:
    ids = template_ids()
    return {t for i, t in enumerate(ids) if i % 4 == 3}


def train_templates() -> set[str]:
    return set(template_ids()) - heldout_templates()
