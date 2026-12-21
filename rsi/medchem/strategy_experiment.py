"""Crossed, article-paired comparisons for the MedChem double objective."""

from dataclasses import dataclass
from statistics import mean

from .evaluation import paired

PREDICTIONS = ("classification", "estimation", "ordering", "subset")


def axis(row):
    """A composite answer can contribute once on each of the two distinct axes."""
    if row["family"] == "structure":
        return "direct"
    if row["family"] == "analogue":
        return "matching"
    if "structure" in row["components"]:
        return "secondary"
    return None


def objectives(rows):
    def average(xs):
        return mean(xs) if xs else None

    parts = {
        k: average([r["components"]["structure"] for r in rows if axis(r) == k])
        for k in ("direct", "secondary", "matching")
    }
    forecast = {
        k: average([r["primary"] for r in rows if r["topic"] == k]) for k in PREDICTIONS
    }
    structure = average([r["components"]["structure"] for r in rows if axis(r)])
    blind = average([r["primary"] for r in rows if r["topic"] in PREDICTIONS])
    return {
        "structure": structure,
        "forecast": blind,
        "structure_parts": parts,
        "forecast_parts": forecast,
        "joint": (structure + blind) / 2
        if structure is not None and blind is not None
        else None,
        "other": average(
            [
                r["primary"]
                for r in rows
                if r["family"] not in ("structure", "analogue", "ranking", "prediction")
            ]
        ),
    }


def objective_rows(rows):
    """Give equal total mass to both metrics even on overlapping questions."""
    n_s = sum(bool(axis(r)) for r in rows)
    n_f = sum(r["topic"] in PREDICTIONS for r in rows)
    if not n_s or not n_f:
        raise ValueError("missing structure or forecast cases")
    return [
        dict(
            r,
            score=len(rows)
            * 0.5
            * (
                (r["components"]["structure"] / n_s if axis(r) else 0)
                + (r["primary"] / n_f if r["topic"] in PREDICTIONS else 0)
            ),
        )
        for r in rows
    ]


@dataclass(frozen=True)
class PairedTrial:
    train_seeds: tuple
    eval_seeds: tuple

    def validate(self, samples):
        if (
            len(self.train_seeds) != 2
            or len(self.eval_seeds) != 2
            or len(set(self.train_seeds)) != 2
            or len(set(self.eval_seeds)) != 2
            or set(samples) != set(self.train_seeds)
        ):
            raise ValueError("incomplete seed crossing")
        expected = None
        for rows in samples.values():
            cells = {(r["group"], r["t"], r["seed"]) for r in rows}
            sources = {g for g, _, _ in cells}
            if (
                not cells
                or len(cells) != len(rows)
                or len(cells) != len(sources) * len(self.eval_seeds)
                or {s for _, _, s in cells} != set(self.eval_seeds)
                or len({(g, t) for g, t, _ in cells}) != len(sources)
                or (expected is not None and expected != cells)
            ):
                raise ValueError("unpaired or incomplete article panel")
            expected = cells
        return expected


def compare_strategies(baseline, candidate, trial):
    if trial.validate(baseline) != trial.validate(candidate):
        raise ValueError("different training arms used different evaluation sources")

    def pool(sample):
        return [
            dict(r, seed=(s, r["seed"])) for s, rows in sample.items() for r in rows
        ]

    a, b = pool(baseline), pool(candidate)
    scores = [objectives(r) for r in (a, b)]
    if any(d["other"] is None for d in scores) or any(
        v is None
        for d in scores
        for part in ("structure_parts", "forecast_parts")
        for v in d[part].values()
    ):
        raise ValueError("incomplete skill coverage")
    changes = {
        k: scores[1][k] - scores[0][k]
        for k in ("structure", "forecast", "joint", "other")
    }
    stats = paired(objective_rows(b), objective_rows(a), alpha=0.05)
    by_seed = {
        str(s): objectives(candidate[s])["joint"] - objectives(baseline[s])["joint"]
        for s in trial.train_seeds
    }
    return {
        "incumbent": scores[0],
        "candidate": scores[1],
        "changes": changes,
        "paired": stats,
        "by_train_seed": by_seed,
        "pareto_gain": min(changes["structure"], changes["forecast"]) >= 0
        and changes["joint"] > 0,
        "replicated": min(by_seed.values()) > 0,
    }
