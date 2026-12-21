"""Training decisions only. No held-out items, answers, or promotion statistics."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from statistics import median

from rsi.store.schemas import derive_seed

from .common import EXTENDED, SKILLS

FAMILIES = (*SKILLS, *EXTENDED.values())
PRIMARY = dict(zip(FAMILIES, SKILLS * 2, strict=True))
# Form = 2*(difficulty - 1) + variant. Some drawings cannot be fragmented
# or cross-checked. The actual topic comes from the rendered task, not this map.
FORMS = {
    "structure": ("transcription", "reassembly", "transcription", "reassembly"),
    "rationale": ("observation", "observation", "observation", "cross_check"),
    "ranking": ("ordering", "subset", "ordering", "subset"),
    "prediction": ("estimation", "classification", "estimation", "classification"),
    "analogue": ("identity", "local_pairs", "identity", "local_pairs"),
    "evidence": (
        "measurement_bounds",
        "reporting_limits",
        "comparability",
        "censored_comparability",
    ),
    "tradeoff": (
        "measured_vs_size",
        "measured_vs_size",
        "paired_endpoints",
        "paired_endpoints",
    ),
    "physchem": ("log_fold", "ionization", "log_distribution", "pk_decay"),
}
FAMILY = {topic: family for family, topics in FORMS.items() for topic in topics}
TOPIC_COUNTS = Counter(FAMILY.values())
# Hypothesised transfer paths. No hard locks, even for a weak initial model.
PREREQUISITES = {
    "transcription": (),
    "identity": (),
    "observation": (),
    "log_fold": (),
    "reassembly": ("transcription",),
    "local_pairs": ("identity", "observation"),
    "cross_check": ("local_pairs", "observation"),
    "measurement_bounds": ("observation",),
    "reporting_limits": ("observation",),
    "comparability": ("observation",),
    "censored_comparability": ("reporting_limits", "comparability"),
    "ordering": ("observation", "identity"),
    "subset": ("ordering",),
    "measured_vs_size": ("identity", "observation"),
    "paired_endpoints": ("measured_vs_size", "comparability"),
    "classification": ("observation", "identity"),
    "estimation": ("classification", "log_fold"),
    "ionization": ("log_fold",),
    "log_distribution": ("ionization", "log_fold"),
    "pk_decay": ("log_fold",),
}


def ancestry(generations, parent):
    """Return only the ancestors of this checkpoint, oldest first."""
    by_key = {row["built"]: row for row in generations}
    chain = []
    while parent != "M0":
        row = by_key.pop(parent, None)
        if row is None:
            raise ValueError("missing or cyclic curriculum ancestry")
        chain.append(row)
        parent = row["parent"]
    return chain[::-1]


def signals(weak, history, *, best=None, strategy=None):
    """Shrink sparse first-draw estimates. Never equate fallback labels with success."""
    enhanced = getattr(strategy, "enhanced", False)
    previous = history
    if enhanced and weak.get("diagnostic"):
        # The outcome of a 32-item probe contributes at most once, even if
        # several rollout workers reported observations during that probe.
        unique = {h["weak"].get("diagnostic"): h for h in history}
        unique.pop(weak["diagnostic"], None)
        unique.pop(None, None)
        previous = list(unique.values())
    estimates = {}
    costs = {}
    for topic, family in FAMILY.items():
        current = weak.get("families", {}).get(family, weak[PRIMARY[family]])
        prior = [row["weak"].get("families", {}).get(family) for row in previous[-2:]]
        prior = [p for p in prior if p is not None]
        # Four steer documents per family in the deployed configuration.
        support = min(4, weak.get("support", {}).get(family, 4))
        change = (
            (current - sum(prior) / len(prior)) * support / (support + 4)
            if prior
            else 0.0
        )
        # Student observation windows can repeat one steer result many times.
        # Keep a shrunk family deficit even when those windows roll out.
        peak = (best or {}).get(family, current)
        deficit = max(0.0, peak - current) * support / (support + 4)
        credit, mass = 1 + current * support, 2 + support
        exposure = total = tokens = paired_gain = attempts = teacher_only = 0
        last = None
        observed_sources = set()
        for age, row in enumerate(reversed(history), 1):
            col = row["collection"]
            obs = col["by_topic"].get(topic)
            if last is None and col["trained_topics"].get(topic, 0):
                last = age
            if obs and age <= 3:
                n = obs["n"]
                # A late plan or historical draw can add cost without a new
                # student answer. Never add a second score or denominator.
                late = obs.get("late_tokens", 0)
                tokens += late
                if not n:
                    continue
                if enhanced and obs.get("sources"):
                    fresh = set(obs["sources"]) - observed_sources
                    observed_sources.update(fresh)
                    if not fresh:
                        continue
                    n = len(fresh)
                weight = min(8, n) * (0.5 ** (age - 1))
                credit += weight * obs["first_primary"]
                mass += weight
                exposure += n
                total += obs["recovered"] * n / obs["n"]
                tokens += (obs["tokens"] - late) * n / obs["n"]
                if getattr(strategy, "learning_v3", False):
                    fraction = n / obs["n"]
                    attempts += fraction * obs.get("teacher_attempted", 0)
                    teacher_only += fraction * obs.get("teacher_recovered", 0)
                    paired_gain += (
                        fraction
                        * obs.get("blind_attempted", 0)
                        * (obs.get("paired_gain") or 0)
                    )
        if exposure:
            costs[topic] = tokens / exposure
        estimates[topic] = {
            "estimate": credit / mass,
            "change": change,
            "deficit": deficit,
            "seen": exposure,
            "last_trained": last,
            "recovery": total / (exposure + 2),
            "teacher_recovery": teacher_only / (attempts + 2),
            "paired_gain": paired_gain / (attempts + 2),
        }

    typical = max(1, median(costs.values())) if costs else 1
    for topic, row in estimates.items():
        p = row["estimate"]
        # Revisiting a topic means solving it again on the rotating train
        # sources. The model never sees the hidden assessors' examples.
        gap = row["last_trained"]
        review = (0.0 if gap is None else min(1, (gap - 1) / 2)) + max(
            row["deficit"], -row["change"]
        )
        row["review"] = review
        transfer = sum(
            (1 - estimates[child]["estimate"]) * (1 - p)
            for child, parents in PREREQUISITES.items()
            if topic in parents
        )
        row["support"] = min(1.0, transfer)
        cost = max(0.8, min(1.2, (typical / max(1, costs.get(topic, typical))) ** 0.5))
        if not getattr(strategy, "cost_weight", True):
            cost = 1
        row["priority"] = cost * (
            0.2
            + (1 - p)
            + 0.5 * (4 * p * (1 - p))
            + (row["recovery"] if getattr(strategy, "recovery_weight", True) else 0)
            + (
                max(0, row["paired_gain"])
                if getattr(strategy, "recovery_weight", True)
                else 0
            )
            + abs(row["change"])
            + review
            + 0.5 * row["support"]
            + 0.5 / (1 + row["seen"]) ** 0.5
        )
        if getattr(strategy, "freshness_weighting", False) and topic in (
            "transcription",
            "reassembly",
            "estimation",
            "identity",
            "local_pairs",
            "cross_check",
        ):
            trace_counts = sum(
                h["collection"].get("thought_topics", {}).get(topic, 0)
                for h in history[-6:]
            )
            row["priority"] *= 1 + (1 - p) / (1 + trace_counts) ** 0.5
        if enhanced and row["seen"] >= 4 and p >= 0.90 and not row["deficit"]:
            row["priority"] *= 0.25  # the 8 mandatory anchors stay intact
        elif enhanced and p < 0.25:
            row["priority"] = max(row["priority"], 2.0)
    return estimates


@dataclass(frozen=True)
class Slot:
    family: str
    form: int
    purpose: str
    topic: str

    @property
    def skill(self):
        return PRIMARY[self.family]

    @property
    def extended(self):
        return self.family in EXTENDED.values()


def phase(gen):
    return "foundation" if gen <= 2 else "integration" if gen <= 4 else "transfer"


def anchor_form(gen, block, family=None):
    """The same four-block rotation drives measured queues and generated tasks."""
    offset = 0 if family is None else FAMILIES.index(family) % 4
    return (max(1, gen) - 1 + block + offset) % 4


def schedule(
    n,
    gen,
    strategy,
    estimates,
    seed,
    *,
    panels,
    block_offset=0,
    prior_counts=None,
    stagger=False,
):
    """Plan eight anchors, four guided questions and four model choices per 16."""
    adaptive = strategy.schedule == "adaptive"
    rng = random.Random(seed)
    counts, slots = Counter(prior_counts or {}), []
    directed = set(counts)
    stage = phase(gen)
    for i in range(n):
        block, pos = divmod(i, 16)
        # Interleave the incomplete final block, so e.g. 31 tasks do not
        # turn into 19 planner requests. Calibration is all anchors.
        tail = gen > 0 and block == n // 16
        block += block_offset
        if tail:
            pos = pos // 2 + 8 * (pos % 2)
        # Four consecutive blocks span every (level, variant) for each family.
        if pos < 8:
            family = FAMILIES[(pos + block + gen - 1) % 8 if tail else pos]
            form = anchor_form(gen, block, family if stagger else None)
            topic = FORMS[family][form]
            slots.append(Slot(family, form, "anchor", topic))
            counts[topic] += 1
            directed.add(topic)
            continue
        direct = pos in (8, 10, 12, 14)
        mode = (
            {8: "foundation", 10: "practice", 12: "review", 14: "transfer"}.get(pos)
            if direct
            else "planner"
        )
        if not adaptive:
            # Uniform policy retains the same anchor and planner budgets.
            j = pos - 8 + gen - 1 + (block if tail else 0)
            family = FAMILIES[j % 8]
            # Rotate the second form independently of the family's position.
            # Otherwise the offset of a given family cancels gen in small trials.
            form = (block + gen + (j % 8) % 3) % 4
            topic = FORMS[family][form]
            if direct:
                mode = "uniform"
        else:
            topics = [t for t in FAMILY if t != "paired_endpoints" or panels]
            if strategy.focus in SKILLS and pos in (8, 10, 12):
                topics = [t for t in topics if PRIMARY[FAMILY[t]] == strategy.focus]
            if mode == "review":
                due = [t for t in topics if estimates[t]["review"] > 0]
                if due:
                    topics = due
                else:
                    mode = "practice"
            if mode == "transfer":
                topics = [t for t in topics if PREREQUISITES[t]]
                # Try a not-yet-trained application before repeating one.
                # Never block advanced practice on a mastery threshold.
                if stage != "foundation":
                    unseen = [
                        t
                        for t in topics
                        if t not in directed and estimates[t]["last_trained"] is None
                    ]
                    if unseen:
                        topics = unseen

            def weight(t, mode=mode):
                s = estimates[t]
                prereqs = PREREQUISITES[t]
                readiness = min((estimates[p]["estimate"] for p in prereqs), default=1)
                bonus = 1.0
                if mode == "foundation":
                    bonus += 2 * s["support"] + (not prereqs)
                if mode == "review":
                    bonus += 2 * s["review"]
                if mode == "transfer":
                    bonus += 1.5 * bool(prereqs) * readiness
                if stage == "foundation" and not prereqs:
                    bonus += 0.8
                if stage == "transfer" and prereqs:
                    bonus += readiness
                if PRIMARY[FAMILY[t]] == strategy.focus:
                    bonus += 0.8
                # A family with more topic labels should not get extra budget
                # just because its task generator exposes more subdivisions.
                return (
                    s["priority"] * bonus / ((1 + counts[t]) * TOPIC_COUNTS[FAMILY[t]])
                )

            # Select by relative deficit with seeded ties. The anchor counts
            # also contribute, so one weak or cheap topic cannot take all slots.
            topic = max(topics, key=lambda t: (weight(t), rng.random()))
            family = FAMILY[topic]
            options = [j for j, t in enumerate(FORMS[family]) if t == topic]
            harder = mode == "transfer" or (
                stage != "foundation" and estimates[topic]["estimate"] >= 0.65
            )
            form = max(options) if harder else min(options)
        slots.append(Slot(family, form, mode, topic))
        # The proposer can choose a different variant. A suggestion alone
        # is not a reserved opportunity to learn a missing application.
        if direct:
            directed.add(topic)
        counts[topic] += 1
    return slots


def reference_slots(plan, size, estimates, trained):
    """Fit the reference schedule around actual verified examples, never by slicing its tail."""
    if not 8 <= size <= 16 or len(plan) != 16:
        raise ValueError("invalid reference budget")
    anchors = plan[:8]
    if size == 8:
        return anchors
    uniform = plan[14].purpose == "uniform"
    if uniform:
        # Reserve one actual application already present in the rotation.
        # Do not consult ability estimates when selecting the control arm.
        application = next(
            s
            for s in plan[8:]
            if PRIMARY[s.family] != "structure" and PREREQUISITES[s.topic]
        )
        transfer = Slot(
            application.family, application.form, "transfer", application.topic
        )
        remaining = [s for s in plan[8:] if s is not application]
    else:
        transfer = plan[14]
        remaining = [plan[i] for i in (12, 8, 10, 9, 11, 13, 15)]
    chosen = [*anchors, transfer]
    covered = {slot.topic for slot in chosen} | set(trained)
    # All analogue questions require structure matching. Explicitly practise
    # the complementary visual task when the queue has not supplied it.
    for family in ("structure", "analogue"):
        anchor = next(slot for slot in anchors if slot.family == family)
        topic = FORMS[family][1 - anchor.form % 2]
        if topic not in covered and len(chosen) < size:
            harder = not uniform and estimates[topic]["estimate"] >= 0.65
            form = FORMS[family].index(topic) + 2 * harder
            chosen.append(Slot(family, form, "visual", topic))
            if uniform:
                remaining = [s for s in remaining if s.family != family]
            covered.add(topic)
    # Never leave a declining skill behind a surplus of planner suggestions.
    # These are rendered directly, not credited as model-authored proposals.
    for slot in remaining:
        if len(chosen) == size:
            break
        if slot.purpose == "planner":
            slot = Slot(slot.family, slot.form, "practice", slot.topic)
        chosen.append(slot)
    return chosen


def window(records, count, offset, seed, gen, *, reshuffle=False):
    """Rotate documents before reuse and break correlations between position and family."""
    if reshuffle:
        # Permute full windows, keeping each 16-source window distinct even
        # when an epoch boundary crosses the middle of a window.
        cases = []
        for epoch in range(
            offset // len(records), (offset + count - 1) // len(records) + 1
        ):
            order = list(records)
            random.Random(
                derive_seed(seed, "pass", epoch if len(order) >= 2 * count else 0)
            ).shuffle(order)
            boundary = (epoch * len(records)) % count
            if boundary and len(records) >= count:
                prev = list(records)
                random.Random(derive_seed(seed, "pass", epoch - 1)).shuffle(prev)
                tail = {x["group"] for x in prev[-boundary:]}
                if len(order) >= count * 2:
                    order[:count] = sorted(
                        order[:count], key=lambda x: x["group"] in tail
                    )

            pos = max(0, offset - epoch * len(records))
            cases.extend(order[pos : pos + count - len(cases)])
    else:
        order = list(records)
        random.Random(seed).shuffle(order)
        cases = [order[(offset + i) % len(order)] for i in range(count)]
    # Permute inside the chosen window. Changing budget cannot skip a source.
    rng = random.Random(derive_seed(seed, "roles", gen, offset))
    cut = len(records) - offset % len(records)
    if reshuffle and cut < count:
        # Keep each document in its own pass even in a split window.
        left, right = cases[:cut], cases[cut:]
        rng.shuffle(left)
        rng.shuffle(right)
        cases = left + right
    else:
        rng.shuffle(cases)
    return cases


def assign(cases, slots, gen=1, *, appearances=None):
    """Allocate measured panels without reading their measurement values."""
    cases = list(cases)
    targets = [i for i, s in enumerate(slots) if s.family == "tradeoff"]
    targets.sort(
        key=lambda i: (
            slots[i].topic != "paired_endpoints",
            slots[i].purpose != "anchor",
        )
    )
    # Continuous streams reserve one turn in four *appearances* for each
    # panel. Retain the original G3..G6 schedule for historical experiments.
    reserved = {
        i
        for i, c in enumerate(cases)
        if c.get("panel")
        and (
            (gen - 3 if appearances is None else appearances.get(c["group"], 0) % 4)
            == derive_seed(0, "panel", c["group"]) % 4
        )
    }
    non_targets = set(range(len(cases))) - set(targets)
    swaps = [i for i in sorted(non_targets) if not cases[i].get("panel")]
    for i in targets:
        if i in reserved and swaps:
            j = swaps.pop()
            cases[i], cases[j] = cases[j], cases[i]
            reserved.add(j)
    donors = [i for i, c in enumerate(cases) if c.get("panel") and i not in reserved]
    available = set(donors)
    for i in targets:
        if not available:
            break
        if i in available:
            available.remove(i)
            continue
        while donors[-1] not in available:
            donors.pop()
        j = donors.pop()
        available.remove(j)
        cases[i], cases[j] = cases[j], cases[i]
    return cases


# Static method reminders. No data-dependent answers or grader internals.
REMINDERS = {
    "transcription": "Trace connectivity and ring closures before checking charge, isotope and specified stereochemistry.",
    "reassembly": "Identify the neighbour of each star, remove both marks and connect those neighbours. Check the remaining stereochemistry.",
    "identity": "Match by connectivity, not SMILES traversal order. Check the displayed drawing ID before counting.",
    "local_pairs": "Check a single attachment position on the retained core and use the measurement of the matching record ID.",
    "observation": "Map the two drawing IDs to their evidence rows. Keep the sign of the stated subtraction and its unit.",
    "cross_check": "Orient each comparison by the sign of its structural change before comparing measurement directions.",
    "measurement_bounds": "For [a,b] minus [c,d] consider the full interval [a-d,b-c]. A bound touching zero permits a tie.",
    "reporting_limits": "Separate strict from inclusive bounds. Check whether two different orderings could both satisfy the report.",
    "comparability": "Check quantity first, then whether both conditions are documented and match, then compare values.",
    "censored_comparability": "Check the quantity and conditions before interpreting an inequality. A permitted tie can block strict ordering.",
    "ordering": "Track just the candidate IDs. Group ties and check that every candidate appears exactly once.",
    "subset": "Test each candidate against every stated constraint, including whether equality is allowed.",
    "measured_vs_size": "Use the displayed scale and non-hydrogen atom counts. Recompute dominance after withdrawal with the original reference fixed.",
    "paired_endpoints": "Keep each panel's scale and reference separate. Dominance needs no worse cost on either axis and improvement on at least one.",
    "classification": "Locate the target and threshold. Use only the visible observations as evidence and check whether equality counts.",
    "estimation": "Identify which observation is missing. Keep the reported scale and unit, and check which values are admissible.",
    "log_fold": "On a common log10 scale subtract the entries. For linear values subtract their base-ten logarithms.",
    "ionization": "For a monoprotic acid the neutral fraction is 1/(1+10^(pH-pKa)). Reverse the exponent for a base.",
    "log_distribution": "When only the neutral form partitions, logD equals logP plus log10 of the neutral fraction at that pH.",
    "pk_decay": "Convert clearance to L/h before dividing by the apparent volume. In the stated model the remaining fraction is exp(-kt).",
}
