"""Periodic full-coordinate attribution, independent of the cheap sampled probe."""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from .reasoning import active_subset


class GradientAudit:
    """Measure actual increments to the accumulation buffer without extra backprop.

    Keep family totals on CPU to avoid retaining a copy of every active
    gradient per family on the training GPU. Compute summaries on the same
    coordinates as clipping and the optimizer. Nothing is written to .grad.
    """

    def __init__(self, params, targets):
        active = active_subset(params, targets)
        self.active = {i: p for i, (k, p) in enumerate(params.items()) if k in active}
        self.previous = None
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

    def observe(self, family):
        current = self._gradient()
        change = current.clone() if self.previous is None else current - self.previous
        self.previous = current
        if family in self.groups:
            self.groups[family].add_(change)
        else:
            self.groups[family] = change
        self.counts[family] += 1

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
        vectors = {
            **self.groups,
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

        return {
            "coordinates": self.previous.numel(),
            "norm": norms["_sum"],
            "post_clip_norm": norms["_clipped"],
            "parameter_delta_l2": norms["_descent"],
            "families": {
                key: {
                    "examples": self.counts[key],
                    "norm": norms[key],
                    "cosine": cosine(key, "_sum"),
                    "post_clip_cosine": cosine(key, "_clipped"),
                    "descent_cosine": cosine(key, "_descent"),
                }
                for key in self.groups
            },
            "pairs": {
                f"{a}/{b}": cosine(a, b)
                for a, b in combinations(sorted(self.groups), 2)
            },
        }
