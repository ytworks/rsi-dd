"""Allocate a fixed training batch from actual admissions and train-side estimates."""

from __future__ import annotations

from collections import Counter
from math import sqrt

from . import syllabus as sy
from .common import digest

# Per-update demand at initialization. A queue admission spends the same
# opportunity as a reference. No minimum queue fill is required to train.
TARGET = {
    "structure": 3,
    "analogue": 2,
    "estimation": 3,
    "ranking": 2,
    "classification": 1,
    "rationale": 2,
    "physchem": 1,
    "evidence": 1,
    "tradeoff": 1,
}


def bucket(topic):
    family = sy.FAMILY[topic]
    return topic if family == "prediction" else family


class ExposureLedger:
    """A transactional copy. Only the cursor committed with the update advances it."""

    def __init__(self, state):
        self.counts = Counter(state.get("counts", {}))
        self.progress = Counter(state.get("progress", {}))
        self.views = Counter(state.get("views", {}))
        self.properties = Counter(state.get("properties", {}))
        self.exercises = Counter(state.get("exercises", {}))
        self.next_visible = dict(state.get("next_visible", {}))
        if any(
            topic not in sy.FAMILY or type(value) is not bool
            for topic, value in self.next_visible.items()
        ) or any(
            type(n) is not int or n < 0
            for stats in (
                self.counts,
                self.progress,
                self.views,
                self.properties,
                self.exercises,
            )
            for n in stats.values()
        ):
            raise ValueError("invalid training exposure")
        # A planner prompt spends one physical slot, but is not a solved
        # exercise and must not advance either curriculum.
        self.occupied = Counter()
        self.batch = Counter()
        self.visible = Counter()

    def snapshot(self):
        return {
            "counts": dict(self.counts),
            "progress": dict(self.progress),
            "views": dict(self.views),
            "properties": dict(self.properties),
            "exercises": dict(self.exercises),
            "next_visible": self.next_visible.copy(),
        }

    def spend(self, item, strategy):
        self.occupied[bucket(item["topic"])] += 1
        if item["origin"] == "proposal":
            return
        t = item["topic"]
        self.batch[bucket(t)] += 1
        if item["category"] in ("visible_steps", "blind_reference"):
            self.next_visible[t] = item["category"] == "blind_reference"
        if item.get("projection") == "visible_steps":
            self.visible[t] += 1
            return
        self.counts[t] += 1
        if (
            item["family"] == "structure"
            and strategy.structure_graph
            or item["family"] in ("ranking", "prediction")
            and strategy.forecast_steps
        ):
            self.progress[t] += 1
        if item.get("curriculum"):
            self.exercises[t] += 1
        if item["hidden"]:
            self.views[f"{t}/{int(item['composite'])}/{int(item['rows'] == 3)}"] += 1
            self.properties[t + "/" + item["endpoint"]] += 1

    def stage(self, topic, estimates):
        """Full tasks from the first batch. Revisit each independent exercise
        in rotation, increasing the frontier faster with observed mastery.
        """
        count = self.progress[topic]
        completed = self.exercises[topic]
        # Count delivered exercises. A reserved question, queued answer or
        # paired view can otherwise systematically occupy every third slot.
        if 3 * completed >= count:
            return None
        mastery = estimates[topic]["estimate"]
        interval = 4 + round(8 * (1 - mastery))
        options = {
            "transcription": (0, 1, 2, 3, 4, 5),
            "reassembly": (3, 1, 2, 4, 0, 5),
            "estimation": (0, 1, 2, 3, 6, 7, 8),
            "classification": (0, 2, 3, 4, 7, 8),
            "ordering": (3, 1, 2, 5, 7, 8),
            "subset": (4, 2, 3, 5, 7, 8),
        }[topic]
        upper = min(len(options), 1 + count // interval, 1 + completed)
        # Alternate the newest stage with rehearsal. Even a struggling
        # student eventually attempts all stages and keeps the full task.
        return options[upper - 1 if completed % 2 == 0 else (completed // 2) % upper]

    def view(self, topic):
        """Balance actual completed short/full and single/composite exposures."""
        return min(
            ((hard, short) for hard in (0, 1) for short in (0, 1)),
            key=lambda v: self.views[f"{topic}/{v[0]}/{v[1]}"],
        )


def batch_targets(ledger, estimates, adaptive):
    """Freeze demand before any queue or panel admission for this update."""
    targets = TARGET.copy()
    if adaptive and sum(ledger.counts.values()) >= 16 * 8:
        # One flexible opportunity follows the largest observed skill deficit.
        variable = [b for b, n in TARGET.items() if n > 1]

        def priority(b):
            return max(estimates[t]["priority"] for t in sy.FAMILY if bucket(t) == b)

        low, high = min(variable, key=priority), max(variable, key=priority)
        if priority(high) > priority(low) and any(
            estimates[t]["seen"] or estimates[t]["deficit"] for t in sy.FAMILY
        ):
            targets[low] -= 1
            targets[high] += 1
    return targets


def allocate_batch(size, ledger, plan, estimates, adaptive, *, targets=None):
    """Fill only slots left over by queued examples and the paired panel."""
    if targets is None:
        targets = batch_targets(ledger, estimates, adaptive)
    used = ledger.occupied.copy()
    topics = ledger.counts.copy()
    anchors = {s.family: s for s in plan[:8]}
    result = []
    for _ in range(size):
        b = max(
            targets,
            key=lambda k: (
                not used[k],
                (targets[k] - used[k]) / targets[k],
                targets[k] - used[k],
            ),
        )
        family = "prediction" if b in ("classification", "estimation") else b
        anchor = anchors[family]
        form = anchor.form
        if family == "prediction":
            form = int(b == "classification") + 2 * ledger.view(b)[0]
            # An additional value problem must exercise the other format.
            if (used[b] - ledger.occupied[b]) % 2:
                form ^= 2
        elif family in ("structure", "analogue", "ranking", "rationale"):
            variants = list(dict.fromkeys(sy.FORMS[family]))
            topic = min(variants, key=lambda t: (topics[t], t != anchor.topic))
            if family == "ranking":
                form = variants.index(topic) + 2 * ledger.view(topic)[0]
            elif topic == "cross_check":
                form = 3
            elif topic == "observation":
                form = 2 * (topics[topic] % 2)
            else:
                form = variants.index(topic) + 2 * (topics[topic] % 2)
        topic = sy.FORMS[family][form]
        purpose = "anchor" if not used[b] else "practice"
        result.append(sy.Slot(family, form, purpose, topic))
        used[b] += 1
        topics[topic] += 1
    return result


def balance_properties(cases, slots, ledger, frequencies):
    """Preserve the exact source set and the paired-panel reservations.

    Among available training cases assign forecasts toward the square-root
    endpoint distribution. Measure delivered exposures, not planned slots.
    """
    cases = list(cases)
    available = [i for i, s in enumerate(slots) if s.family != "tradeoff"]
    seen = ledger.properties.copy()
    for i, s in enumerate(slots):
        if s.family not in ("prediction", "ranking"):
            continue

        def cost(j, topic=s.topic):
            endpoint = cases[j]["endpoint"]
            return (seen[topic + "/" + endpoint] + 1) / sqrt(frequencies[endpoint])

        j = min(available, key=cost)
        cases[i], cases[j] = cases[j], cases[i]
        seen[s.topic + "/" + cases[i]["endpoint"]] += 1
        available.remove(i)
    return cases


def paired_view(task, variant):
    """Author separate training questions on one source panel, before solving.

    The composite question and its answer are immutable. The two standalone
    tasks each have their own IDs and labels derived from the source record.
    """
    from .turns import forecast_drawings

    spec = task.verifier_spec
    if (
        spec["topic"] != "estimation"
        or spec["skills"] != ["prediction", "structure"]
        or spec.get("max_public_similarity") is not None
    ):
        raise ValueError("incomplete comparison panel")
    drawings = forecast_drawings(task)
    (label,) = spec["labels"]
    panel = digest([task.group_id, task.image_refs, spec["labels"], task.seed])
    spec = dict(spec, panel_id=panel, panel_view=variant)
    if variant == "full":
        return task.model_copy(update={"verifier_spec": spec})
    header = (
        "Images in order: "
        + ", ".join(drawings)
        + ". Return only one JSON object with the requested keys."
    )
    if variant == "structure":
        prompt = header + (
            f'\nGive "smiles" for {label}, preserving specified stereochemistry and isotopes.'
        )
        spec.update(
            family="structure",
            topic="transcription",
            skills=["structure"],
            expected={"smiles": drawings[label]},
        )
    elif variant == "prediction":
        _, found, assay = task.prompt.partition("\nSame assay. Recorded ")
        description, sep, _ = assay.partition("): ")
        endpoint, left, unit = description.partition(" (")
        if not (found and sep and left and endpoint and unit):
            raise ValueError("missing visible assay")
        values = spec["values"]
        observed = "; ".join(f"{k} = {values[k]}" for k in drawings if k != label)
        prompt = header + (
            f"\nSame assay. Recorded {endpoint} ({unit}): {observed}."
            f'\nPredict the missing {endpoint} of {label} as numerical "value" and string "unit".'
        )
        spec.update(
            skills=["prediction"],
            expected={"unit": unit, "value": values[label]},
        )
    else:
        raise ValueError("unknown paired view")
    return task.model_copy(
        update={
            "task_id": digest([panel, variant, prompt]),
            "prompt": prompt,
            "verifier_spec": spec,
        }
    )
