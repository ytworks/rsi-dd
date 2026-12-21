"""Periodic full-coordinate attribution, independent of the cheap sampled probe."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations

from .reasoning import active_subset


def format_key(family, topic, spec):
    """Keep the topic and intervention, without including any source or answer."""
    if spec.get("panel_view"):
        view = spec["panel_view"]
    elif spec.get("stage_aux"):
        view = f"stage{spec['stage']}"
    elif spec.get("visible_steps"):
        view = "visible_steps"
    elif spec.get("graph_aux"):
        view = "graph_aux"
    elif spec.get("numeric_aux"):
        view = "numeric_aux"
    else:
        view = "composite" if len(spec.get("skills", ())) > 1 else "single"
    return f"{family}:{topic}:{view}"


class GradientAudit:
    """Measure actual increments to the accumulation buffer without extra backprop.

    Keep per-format totals on CPU and derive the legacy family totals from
    them after accumulation. Compute summaries on the same
    coordinates as clipping and the optimizer. Only the explicit isolated
    PCGrad arm can call project_conflicts to modify .grad.
    """

    def __init__(self, params, targets):
        active = active_subset(params, targets)
        self.active = {i: p for i, (k, p) in enumerate(params.items()) if k in active}
        self.names = {i: k for i, k in enumerate(params) if k in active}
        self.previous = None
        self.phase_cursor = None
        self.phases = {}
        self.projections = 0
        self.groups = {}
        self.counts = Counter()

    def _gradient(self):
        import torch

        # No full-vector allocation on the GPU, including while AdamW
        # moments and the pre-update snapshot occupy GPU memory together.
        return torch.cat(
            [
                p.grad.detach().cpu().reshape(-1).float()
                if p.grad is not None
                else torch.zeros(p.numel(), device="cpu", dtype=torch.float32)
                for p in self.active.values()
            ]
        )

    def mark_phase(self, phase):
        """Capture the increment of one loss block before the next backward."""
        if phase not in ("answer", "reasoning"):
            raise ValueError("unknown gradient phase")
        current = self._gradient()
        change = (
            current.clone()
            if self.phase_cursor is None
            else current - self.phase_cursor
        )
        self.phase_cursor = current
        if phase in self.phases:
            self.phases[phase].add_(change)
        else:
            self.phases[phase] = change

    def project_conflicts(self):
        """Isolated PCGrad arm only. Project observed negative pairs before clipping."""
        import torch

        by_family = {}
        for (family, _), delta in self.groups.items():
            if family in by_family:
                by_family[family].add_(delta)
            else:
                by_family[family] = delta.clone()
        if not by_family:
            return 0
        total = torch.zeros_like(self.previous)
        # Stable projection order for exact checkpoint replay.
        for name, original in sorted(by_family.items()):
            adjusted = original.clone()
            for other, target in sorted(by_family.items()):
                if name == other or torch.dot(original, target) >= 0:
                    continue
                dot = torch.dot(adjusted, target)
                if dot < 0:
                    adjusted.add_(target, alpha=-float(dot / torch.dot(target, target)))
                    self.projections += 1
            total.add_(adjusted)
        if self.projections:
            offset = 0
            for param in self.active.values():
                end = offset + param.numel()
                if param.grad is not None:
                    param.grad.copy_(total[offset:end].view_as(param))
                offset = end
        return self.projections

    def observe(self, family, form=None):
        current = self._gradient()
        change = current.clone() if self.previous is None else current - self.previous
        self.previous = current
        key = family, form or family
        if key in self.groups:
            self.groups[key].add_(change)
        else:
            self.groups[key] = change
        self.counts[key] += 1

    def finish(self, before):
        """Call after AdamW, while gradients still contain the clipped values."""
        import torch

        def norm(vector):
            return torch.linalg.vector_norm(vector).item()

        # Positive cosine denotes alignment of the family gradient with
        # the descent direction (old minus new), including optimizer moments.
        descent = torch.cat(
            [
                (before[i].cpu().float() - p.detach().cpu().float()).reshape(-1)
                for i, p in self.active.items()
            ]
        )
        clipped = self._gradient()
        by_family = defaultdict(list)
        family_counts = Counter()
        form_counts = Counter()
        formats = {}
        for (family, form), change in self.groups.items():
            by_family[family].append(change)
            family_counts[family] += self.counts[family, form]
            form_counts[form] += self.counts[family, form]
            formats[form] = change
        families = {
            family: sum(parts[1:], parts[0]) for family, parts in by_family.items()
        }
        vectors = {
            **families,
            **formats,
            **{"loss/" + name: v for name, v in self.phases.items()},
            "_sum": self.previous,
            "_clipped": clipped,
            "_descent": descent,
        }
        norms = {name: norm(v) for name, v in vectors.items()}

        def cosine(a, b):
            scale = norms[a] * norms[b]
            if not scale:
                return None
            value = torch.dot(vectors[a], vectors[b]).item() / scale
            return min(1.0, max(-1.0, value))

        def summaries(groups, counts):
            return {
                key: {
                    "examples": counts[key],
                    "norm": norms[key],
                    "cosine": cosine(key, "_sum"),
                    "post_clip_cosine": cosine(key, "_clipped"),
                    "descent_cosine": cosine(key, "_descent"),
                }
                for key in groups
            }

        def pairs(groups):
            return {
                f"{a}/{b}": cosine(a, b) for a, b in combinations(sorted(groups), 2)
            }

        return {
            "coordinates": self.previous.numel(),
            "layer_delta_l2": {
                self.names[i]: norm(before[i].cpu().float() - p.detach().cpu().float())
                for i, p in self.active.items()
            },
            "loss_norms": {k: norms["loss/" + k] for k in self.phases},
            "reasoning_answer_cosine": cosine("loss/reasoning", "loss/answer")
            if len(self.phases) == 2
            else None,
            "pcgrad_projections": self.projections,
            "norm": norms["_sum"],
            "post_clip_norm": norms["_clipped"],
            "parameter_delta_l2": norms["_descent"],
            "families": summaries(families, family_counts),
            "pairs": pairs(families),
            "formats": summaries(formats, form_counts),
            "format_pairs": pairs(formats),
        }
