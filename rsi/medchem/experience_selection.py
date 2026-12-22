"""Native, outcome-only ranking for a bounded transactional training queue."""

from __future__ import annotations

from functools import lru_cache

from .common import digest
from .learning_value import utility


def skill(row):
    # Outcomes identify the skill of the actual question. No natural
    # language parser or sampling persona can manufacture skill coverage.
    return row["topic"]


@lru_cache(maxsize=8192)
def _scaffold(smiles):
    from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

    return MurckoScaffoldSmiles(smiles=smiles)


def scaffold_id(case):
    """Keep a bounded fingerprint history, never a structure string."""
    return digest(sorted({_scaffold(c["smiles"]) for c in case["compounds"]}))


def score(row, example, signal, history, case, seen_drawings):
    group = [row["topic"], example.task.est_difficulty, row["origin"], case["endpoint"]]
    gain = history.get("effects", {}).get(digest(group), 0)
    source_count = history.get("sources", []).count(case["group"])
    scaffold_count = history.get("scaffolds", []).count(scaffold_id(case))
    novel = float(row["semantic_id"] not in seen_drawings) / (
        1 + source_count + scaffold_count
    )
    return utility(signal["estimate"], signal["review"], novel, gain, cost(row))


def cost(row):
    # Account for verifier work and number of sampled attempts. Never sort
    # equivalent reasoning by its length, word boundaries, or punctuation.
    return float(row["attempts"]) + float(row["origin"] == "proposal")


def prioritize(candidates, admitted, debt, ledger, targets):
    """Rerank after successful admissions only, across steps and generations.

    Every role competes for the same reasoning slots, so a protected teacher
    cannot indefinitely displace a skill which hasn't been trained recently.
    """
    covered = set()

    def rank(item):
        from .balanced_stream import bucket

        (turn, value, generation, _), row = item
        name = skill(row)
        need = 0
        if targets:
            key = bucket(name)
            need = (targets[key] - ledger.occupied[key]) / targets[key]
        overdue = debt.get(name, 0) if turn and name not in covered else 0
        return turn, overdue, need, value, generation

    pending = list(candidates)
    while pending:
        pending.sort(key=rank, reverse=True)
        before = sum(admitted.values())
        for i, item in enumerate(pending):
            yield item
            if sum(admitted.values()) > before:
                if item[0][0]:
                    covered.add(skill(item[1]))
                pending = pending[i + 1 :]
                break
        else:
            return
