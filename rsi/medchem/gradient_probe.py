"""Measure pre-clip LoRA gradient interference without a second backward pass."""

from __future__ import annotations

import math
import random

from .reasoning import active_subset


class GradientProbe:
    """Sample up to 256 coordinates per active tensor, shared by the whole batch.

    Each family's direction is the sum of the observed grad buffer increments
    after its examples, including their actual loss coefficients. Scale by the
    inverse sampling fraction's square root so large tensors retain their size.
    These are estimates before clipping and AdamW, not parameter displacements.
    """

    def __init__(self, params, targets, step):
        import torch

        # Local sampling must never advance a training or data-selection RNG.
        rng = random.Random(step)
        self.samples = []
        for name in sorted(active_subset(params, targets)):
            p = params[name]
            size = p.numel()
            count = min(256, size)
            positions = rng.sample(range(size), count)
            index = torch.tensor(positions, dtype=torch.long, device=p.device)
            self.samples.append((p, index, math.sqrt(size / count)))
        self.previous = None
        self.groups = {}

    def observe(self, family):
        import torch

        parts = []
        for param, index, scale in self.samples:
            grad = param.grad
            if grad is None:
                parts.append(torch.zeros_like(index, dtype=torch.float32))
            else:
                sampled = grad.detach().reshape(-1).index_select(0, index)
                parts.append(sampled.float() * scale)
        current = torch.cat(parts)
        change = current if self.previous is None else current - self.previous
        self.previous = current
        if family in self.groups:
            self.groups[family] = self.groups[family] + change
        else:
            self.groups[family] = change

    def summary(self):
        import torch

        names = list(self.groups)
        rows = torch.stack([*self.groups.values(), self.previous]).cpu().double()
        gram = rows @ rows.T
        norms = gram.diagonal().sqrt().tolist()

        def cosine(i, j):
            scale = norms[i] * norms[j]
            if not scale:
                return None
            return max(-1.0, min(1.0, gram[i, j].item() / scale))

        return {
            "coordinates": rows.size(1),
            "norm": norms[-1],
            "families": {
                name: {"norm": norms[i], "cosine": cosine(i, -1)}
                for i, name in enumerate(names)
            },
            "pairs": {
                f"{a}/{b}": cosine(i, j)
                for i, a in enumerate(names)
                for j, b in enumerate(names)
                if a < b
            },
        }
