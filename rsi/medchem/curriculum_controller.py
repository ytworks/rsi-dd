"""Choose independent draw counts and allocate source-only foundation work."""

from __future__ import annotations


# The host-side strategy receipt reader also uses budget without training deps.
def budget(mastery, exploration=2):
    """Commit the draw budget before seeing any answer, including a hidden hit."""
    if (
        type(exploration) is not int
        or not 1 <= exploration <= 3
        or not 0 <= mastery <= 1
    ):
        raise ValueError("invalid exploration policy")
    if mastery >= 0.9:
        return 1
    if mastery < 0.35:
        return 2 * (1 + exploration)
    return 1 + exploration


def demand(ledger, estimates, adaptive, history):
    """Adapt only after 128 actual examples. Keep a floor for every form."""
    from . import balanced_stream as balance
    from . import syllabus as sy
    from .learning_value import utility

    targets = balance.TARGET.copy()
    if not adaptive or sum(ledger.counts.values()) < 128:
        return targets

    def priority(b):
        def score(topic):
            item = estimates[topic]
            return utility(
                item["estimate"],
                item["review"],
                1 / (1 + item["seen"]),
                history.get("gain", {}).get(topic, 0),
                history.get("cost", {}).get(topic, 0),
            )

        return max(score(t) for t in sy.FAMILY if balance.bucket(t) == b)

    donor = min((b for b, v in targets.items() if v > 1), key=priority)
    focus = max(targets, key=priority)
    if priority(focus) > priority(donor):
        targets[donor] -= 1
        targets[focus] += 1
    return targets


def foundation(topic):
    """Map a failed application to a separate, independently labelled exercise."""
    from . import syllabus as sy

    default = (sy.FAMILY[topic], 0)
    return {
        "estimation": ("prediction", 0),
        "classification": ("prediction", 1),
        "subset": ("ranking", 1),
        "ordering": ("ranking", 0),
        "local_pairs": ("analogue", 0),
        "cross_check": ("rationale", 0),
    }.get(topic, default)
