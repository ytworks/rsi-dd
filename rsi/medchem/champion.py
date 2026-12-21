"""Incremental, paired solver selection on the public train_dev split.

One invocation issues at most one batch on the development replica. No process
waits here for the learner, and the learner never waits for a decision. Results
are for teacher routing only, never an independent estimate of accuracy.
"""

from __future__ import annotations

import fcntl
import math
import time
from pathlib import Path
from statistics import mean, stdev

from rsi.continuous.serving import BOUNDARY_VERSION, boundary_cursor
from rsi.store.schemas import derive_seed

from . import dev_diagnostics as diagnostics
from .common import MODEL_REV, SKILLS, VERSION, digest, read, write
from .evaluation import task_set
from .inference import validate_key
from .model_registry import confirmed_teachers
from .strategy_experiment import objectives
from .syllabus import FAMILIES, FAMILY, PRIMARY
from .tasks import MedChemFamily, MedChemScorer, split_drawing

SIZE = 64
BATCH = 16
PROBE_WINDOW = SIZE // BATCH
INTERVAL = 12
# Each batch covers every primary skill at both difficulties and variants
# and contains two examples of each of the eight task families.
ORDER = [
    8 * ((family % 4 + family // 4 + group) % 8) + family
    for group in (0, 2, 1, 3, 4, 6, 5, 7)
    for family in range(8)
]


def _new(suite):
    return {
        "suite": suite,
        "general": "M0",
        "general_step": 0,
        "specialists": dict.fromkeys(SKILLS, "M0"),
        "candidate": None,
        "candidate_step": None,
        "queued": None,
        "last_step": 0,
        "last_probe": None,
        "last_decision": None,
        "stage": "probe",
        "scores": {},
    }


def _models(s):
    return {"general": s["general"], **s["specialists"]}


def _owners(s):
    history = {row["key"] for row in s.get("review_bank", {}).values()}
    if s.get("pending_probe"):
        history.add(s["pending_probe"]["key"])
    history.update(s.get("family_teachers", {}).values())
    history.update(s.get("candidate_incumbents", {}).values())
    for queue in ("waiting", "boundaries", "controls"):
        history.update(item["key"] for item in s.get(queue, []))
    history.update(row["previous"] for row in s.get("family_candidates", {}).values())
    return history | {
        k for k in (*_models(s).values(), s["candidate"], s["queued"]) if k
    }


def _record_probe(s):
    """Retain only public family aggregates, including the last legacy probe."""
    probe = s.get("last_probe") or {}
    history = s.setdefault("probe_history", [])
    # The bootstrap M0 is not a student draw. Full comparisons, retries
    # and registry saves can all revisit the same probe.
    if probe.get("step", 0) <= (history[-1]["step"] if history else 0):
        return
    history.append(
        {
            "step": probe["step"],
            "start": probe.get("start", 0),
            "primary_by_family": dict(probe.get("primary_by_family", {})),
        }
    )
    del history[:-PROBE_WINDOW]


def _next_panel(s):
    # Until every incumbent has a full first draw, only the original panel
    # is guaranteed to have matched scores. Never request extra inference.
    if any(
        str(i) not in s["scores"][key]
        for key in set(_models(s).values())
        for i in range(SIZE)
    ):
        return 0
    return ((s.get("last_probe") or {}).get("start", 0) + BATCH) % SIZE


def _remember(s):
    """Keep the best *confirmed specialist* per family, even after replacement.

    Compare the same eight first-draw sources across tenures. Recompute
    paired practice gaps against the current winner even if it changed.
    The rolling probe history can schedule practice, never replace the bank.
    """
    _record_probe(s)
    bank = s.setdefault("review_bank", {})
    for pos, family in enumerate(FAMILIES):
        key = s.get("family_teachers", {}).get(
            family, s["specialists"][PRIMARY[family]]
        )
        rows = s["scores"].get(key, {})
        indices = range(pos, SIZE, len(FAMILIES))
        if not all(str(i) in rows for i in indices):
            continue
        credit = mean(rows[str(i)][1] for i in indices)
        if family not in bank or credit > bank[family]["credit"]:
            bank[family] = {"key": key, "credit": credit, "sources": len(indices)}
        best = bank[family]
        # A repeated warm-up panel contributes only its latest measurement.
        probes = [
            p
            for p in s["probe_history"]
            if p["primary_by_family"].get(family) is not None
        ]
        gaps, observed = {}, {}
        for probe in probes:
            start = probe["start"]
            matched = mean(
                s["scores"][best["key"]][str(i)][1]
                for i in range(start + pos, start + BATCH, len(FAMILIES))
            )
            observed[start] = probe["primary_by_family"][family]
            gaps[start] = matched - observed[start]
        mastery = mean(observed.values()) if observed else None
        if "family_teachers" in s:
            best.update(mastery=mastery, zero_tie=mastery == 0 and best["credit"] == 0)
        best.update(
            gap=mean(gaps.values()) if len(gaps) >= 2 else 0.0,
            probe_step=probes[-1]["step"] if probes else None,
            probe_count=len(probes),
            probe_sources=len(gaps) * (BATCH // len(FAMILIES)),
        )


def _save(path, s):
    # Bound weight ownership independently of the aggregate comparison history.
    _remember(s)
    s["pins"] = sorted(_owners(s))
    s["scores"] = {k: v for k, v in s["scores"].items() if k in s["pins"]}
    if "confirm_scores" in s:
        s["confirm_scores"] = {
            k: v for k, v in s["confirm_scores"].items() if k in s["pins"]
        }
    s["updated"] = time.time()
    write(path, s)
    for field in ("last_family_decision", "last_ablation"):
        report = s.get(field)
        if report:
            target = path.parent / "development" / f"{field}-{report['step']:012}.json"
            if not target.exists():
                write(target, report)


def _summary(rows):
    reported = [r[6] for r in rows if r[6] is not None]
    return {
        "n": len(rows),
        "credit": mean(r[0] for r in rows),
        "exact": mean(r[2] for r in rows),
        "invalid": mean(r[3] for r in rows),
        "truncated": mean(r[4] for r in rows),
        "tokens": mean(r[5] for r in rows),
        "reasoning_tokens": mean(reported) if reported else None,
        "reasoning_reported": len(reported),
    }


def _missing(rows, indices, components):
    # Seven-column legacy cells and eight-column diagnostic cells lack
    # the score for the secondary structure in a composite answer.
    return [
        i
        for i in indices
        if str(i) not in rows or (components and len(rows[str(i)]) < 9)
    ]


def _measure(key, ask, tasks, indices, endpoints=None, cache=None, *, components=False):
    queries = []
    rows = read(cache) if cache and cache.exists() else {}
    missing = _missing(rows, indices, components)
    for index in missing:
        task = tasks[index % SIZE]
        seed = derive_seed("champion", task.task_id, index // SIZE)
        queries.append((task, seed, ""))
    scorer = MedChemScorer()

    def save(position, reply):
        index = missing[position]
        task = tasks[index % SIZE]
        spec = task.verifier_spec
        truncated = bool(reply.get("truncated"))
        verdict = scorer.score(spec, "" if truncated else reply["answer"])
        rows[str(index)] = [
            verdict.credit,
            verdict.component_scores[spec["skills"][0]],
            verdict.passed,
            "parse_error" in verdict.flags,
            truncated,
            reply["tokens"],
            reply.get("reasoning_tokens"),
            diagnostics.cell(
                task,
                "" if truncated else reply["answer"],
                endpoint=(endpoints or {}).get(task.group_id),
                reasoning=reply.get("reasoning"),
            ),
        ]
        if components:
            rows[str(index)].append(verdict.component_scores)
        if cache:
            write(cache, rows)

    if queries:
        if hasattr(ask, "stream"):
            ask.stream(key, queries, save)
        else:
            for i, reply in zip(range(len(missing)), ask(key, queries), strict=True):
                save(i, reply)
    return {str(i): rows[str(i)] for i in indices}


def _indices(role, count, start=0):
    return [
        i
        for i in range(start, start + count)
        if role == "general" or SKILLS[i % len(SKILLS)] == role
    ]


def _paired(candidate, incumbent, role, indices):
    # Compare the primary component within a skill, overall credit for the solver.
    # The paired SE is a scheduling heuristic, not a significance claim.
    column = 0 if role == "general" else 1
    differences = [
        candidate[str(i)][column] - incumbent[str(i)][column] for i in indices
    ]
    return mean(differences), stdev(differences) / math.sqrt(len(indices))


def _objective_gain(entry, field, candidate, incumbent, indices):
    """Use the same components and denominators as the paired strategy trial."""

    def measure(rows):
        return objectives(
            [
                {
                    "family": FAMILY[row[7]["topic"]],
                    "topic": row[7]["topic"],
                    "primary": row[1],
                    "components": row[8],
                }
                for row in (rows[str(i)] for i in indices)
            ]
        )

    new, old = measure(candidate), measure(incumbent)
    changes = {k: new[k] - old[k] for k in ("structure", "forecast")}
    entry[field] = changes
    return min(changes.values()) >= 0 and max(changes.values()) > 0


def _confirmation_tasks(records, ordered, seed):
    """Rotate sources across skills, preserving difficulty/variant balance.

    For a given role no confirmation source contributes to that role's
    primary score. These are still development cases used in *other*
    roles; no claim of a new global cohort or external accuracy is made.
    """
    index = {r["group"]: r for r in records}
    constructor = MedChemFamily()
    panel = []
    for i, task in enumerate(ordered):
        group = ordered[8 * (i // 8) + (i + 1) % 8].group_id
        case = index[group]
        role = task.verifier_spec["family"]
        variant = (ORDER[i] // 8) % 2
        target = None
        if role == "structure" and variant:
            target = next(
                (
                    x["smiles"]
                    for x in case["compounds"]
                    if len(split_drawing(x["smiles"])) == 2
                ),
                None,
            )
        panel.append(
            constructor.make(
                case,
                PRIMARY[role],
                derive_seed("confirm-family-v1", seed, i),
                role="train_dev",
                difficulty=int(task.est_difficulty),
                variant=variant,
                extended=role != PRIMARY[role],
                target_smiles=target,
            )
        )
    return panel


def _configure_families(s, ordered):
    forms = [t.verifier_spec["topic"] for t in ordered]
    if s.setdefault("forms", forms) != forms:
        raise ValueError("changed development forms")
    # Snapshot the incumbent BEFORE adjudicating a legacy in-flight contest.
    # Its broad skill successor cannot acquire unconfirmed family roles.
    incumbents = s["family_teachers"] = confirmed_teachers(s)
    for family in FAMILIES:
        previous = s.get("review_bank", {}).get(family, {}).get("key")
        incumbents.setdefault(family, previous or s["specialists"][PRIMARY[family]])
    if not s.get("learning_v3"):
        for topic in (*diagnostics.BLIND, *diagnostics.DIRECT):
            incumbents.setdefault(topic, incumbents[FAMILY[topic]])
    s.setdefault("confirm_scores", {})


def _positions(role, forms):
    if role in FAMILIES:
        return list(range(FAMILIES.index(role), SIZE, len(FAMILIES)))
    return [i for i, name in enumerate(forms) if role == name]


def family_candidates(s):
    """Screen every full candidate independently of broad-skill promotions."""
    candidates = {}
    incumbents = confirmed_teachers(s)
    if s.get("learning_v3"):
        # Snapshot the active fallback for the comparison only. Publishing
        # this as an override would mask future family wins indefinitely.
        for topic in (
            *diagnostics.BLIND,
            *diagnostics.DIRECT,
            "identity",
            "local_pairs",
        ):
            incumbents.setdefault(topic, incumbents[FAMILY[topic]])
    for role, previous in incumbents.items():
        positions = _positions(role, s["forms"])
        x, y = s["scores"][s["candidate"]], s["scores"][previous]
        new = mean(x[str(i)][1] for i in positions) if positions else None
        old = mean(y[str(i)][1] for i in positions) if positions else None
        tie = new == old == 0
        delta = new - old if positions else None
        # At the floor, request another panel instead of declaring retention.
        pending = positions and (
            delta > 0 or (tie and role in ("structure", *diagnostics.DIRECT))
        )
        candidates[role] = {
            "previous": previous,
            "credit": new,
            "baseline": old,
            "delta": delta,
            "sources": len(positions),
            "wins": sum(x[str(i)][1] > y[str(i)][1] for i in positions),
            "zero_tie": tie,
            "confirm_sources": 0,
            "confirm_delta": None,
            "status": "pending"
            if pending
            else "no_support"
            if not positions
            else "zero_tie"
            if tie
            else "not_selected",
        }
    return candidates


def confirm_specialist(s):
    """Schedule paired queries, sharing cells across families and topics."""
    key = s["candidate"]
    if "family_candidates" not in s:
        s["family_candidates"] = family_candidates(s)
    candidates = s["family_candidates"]
    scores = s["confirm_scores"]
    missing = {}
    for role, entry in candidates.items():
        if entry["status"] != "pending":
            continue
        family = role if role in FAMILIES else FAMILY[role]
        # Score both variants together. Fragmentation can fall back to
        # transcription; only count tasks of the realized topic below.
        panel = _positions(family, s["forms"])
        previous = entry["previous"]
        ready = True
        for model in (key, previous):
            existing = scores.setdefault(model, {})
            absent = {i for i in panel if str(i) not in existing}
            if absent:
                ready = False
                missing.setdefault(model, set()).update(absent)
        if not ready:
            continue
        xs, ys = scores[key], scores[previous]
        positions = [
            str(i) for i in panel if role == family or xs[str(i)][7]["topic"] == role
        ]
        if not positions:
            entry["status"] = "no_confirmation_support"
            continue
        delta = mean(xs[i][1] - ys[i][1] for i in positions)
        # A single lucky success after a 0-vs-0 screen is insufficient.
        wins = sum(xs[i][1] > ys[i][1] for i in positions)
        passed = delta > 0 and (not entry["zero_tie"] or wins >= 2)
        if s.get("learning_v3"):
            # A single source, even on the confirmation split, cannot
            # determine an assignment. This never affects training progress.
            passed &= min(entry["sources"], len(positions)) >= 2
        entry.update(
            confirm_sources=len(positions),
            confirm_delta=delta,
            confirm_wins=wins,
            status="confirmed"
            if passed
            else "zero_tie"
            if entry["zero_tie"]
            else "unconfirmed",
        )
        if passed:
            s["family_teachers"][role] = key
    for model, indices in missing.items():
        return ("confirm", model, sorted(indices)[:BATCH])
    return None


def _finish_families(s):
    key = s["candidate"]
    comparisons = s.pop("family_candidates")
    promoted = [
        role for role, entry in comparisons.items() if entry["status"] == "confirmed"
    ]
    s["family_teachers"].update(dict.fromkeys(promoted, key))
    first = [s["scores"][key][str(i)] for i in range(SIZE)]
    started = s.get("candidate_received")
    s["last_family_decision"] = {
        "key": key,
        "step": s["candidate_step"],
        "wait_seconds": max(0, time.time() - started) if started is not None else None,
        "promoted": promoted,
        "comparisons": comparisons,
        "metrics": diagnostics.summarize(first),
        "confirmation": diagnostics.summarize(
            s["confirm_scores"].get(key, {}).values()
        ),
    }
    s["full_contests"] = s.get("full_contests", 0) + 1


def _contest(s):
    """Return missing cells or resolve one paired contest from cached scores."""
    key = s["candidate"]
    challenger = s["scores"][key]
    roles = s.setdefault("candidate_incumbents", _models(s))
    start = s.get("candidate_start", 0)
    probe = {
        role: _paired(
            challenger, s["scores"][model], role, _indices(role, BATCH, start)
        )
        for role, model in roles.items()
    }
    # Legacy selection periodically bypasses its screen. With family routing
    # a 16-question probe is diagnostic only: one weak related skill cannot
    # eliminate a strong forecast or transcription candidate.
    if (
        "family_teachers" not in s
        and probe["general"][0] < -probe["general"][1]
        and all(probe[k][0] <= 0 for k in SKILLS)
        and s["candidate_ordinal"] % 4
    ):
        return None, {"status": "screened", "promoted": []}

    for model in dict.fromkeys(
        [key, *roles.values(), *s.get("family_teachers", {}).values()]
    ):
        # Pre-upgrade cells lack the composite component. Refresh only the
        # missing general comparison data, with the original sources and seeds.
        need_components = s.get("learning_v3") and model in (key, roles["general"])
        missing = _missing(s["scores"][model], range(SIZE), need_components)
        if missing:
            return ("full", model, missing[:BATCH]), None

    deltas = {}
    promoted = []
    pending = []
    # For marginal wins confirm the direction on a second, matched draw
    # from the same sources. Replicate draws are never new source clusters.
    for role, model in roles.items():
        incumbent = s["scores"][model]
        indices = _indices(role, SIZE)
        delta, se = _paired(challenger, incumbent, role, indices)
        entry = {
            "delta": delta,
            "paired_se": se,
            "n": len(indices),
            "previous": model,
            "status": "retained",
        }
        deltas[role] = entry
        joint = s.get("learning_v3") and role == "general"
        # A large gain on easy evidence exercises can otherwise mask
        # simultaneous losses in visual interpretation and prediction.
        if joint and not _objective_gain(
            entry, "objectives", challenger, incumbent, indices
        ):
            entry["status"] = "retained_objectives"
            continue
        if delta <= 0:
            continue
        if delta <= max(se, 1 / len(indices)):
            repeated = [SIZE + i for i in indices]
            for target in (key, model):
                missing = _missing(s["scores"][target], repeated, joint)
                if missing:
                    pending.append(("retest", target, missing[:BATCH]))
                    entry["status"] = "pending"
                    break
            if entry["status"] == "pending":
                continue
            entry["retest_delta"] = _paired(challenger, incumbent, role, repeated)[0]
            if entry["retest_delta"] <= 0:
                continue
            if joint and not _objective_gain(
                entry, "retest_objectives", challenger, incumbent, repeated
            ):
                entry["status"] = "retained_objectives"
                continue
        promoted.append(role)
        entry["status"] = "confirmed"

    # Evaluate each role against its immutable incumbent. A pending comparison
    # for another skill must not delay or undo this assignment.
    s["role_decisions"] = deltas
    for role in promoted:
        if role == "general":
            s["general"], s["general_step"] = key, s["candidate_step"]
        else:
            s["specialists"][role] = key

    if "family_teachers" in s:
        work = confirm_specialist(s)
        if work:
            pending.append(work)
    if pending:
        return pending[0], None

    if "family_teachers" in s:
        # One diagnostic slice for M0, then every fourth completed contender.
        # It runs after the promotion is durable and does not participate in it.
        controls = s.setdefault("controls", [])
        if not s.get("baseline_ablation"):
            controls.append({"key": "M0", "step": 0})
        if (
            s.get("full_contests", 0) % 4 == 0
            and s.get("last_ablation", {}).get("key") != key
        ):
            controls.append({"key": key, "step": s["candidate_step"]})
        _finish_families(s)

    return None, {
        "status": "adopted" if promoted else "retained",
        "promoted": promoted,
        "comparisons": deltas,
        "metrics": _summary([challenger[str(i)] for i in range(SIZE)]),
        "blind_credit": mean(
            challenger[str(i)][1] for i in range(SIZE) if i % 8 in (2, 3)
        ),
    }


def _retain(s, entry):
    """Coalesce only dominated intermediate probes. Endpoints never compete for slots."""
    slots = s.setdefault("waiting", [])
    if any(x["key"] == entry["key"] for x in slots):
        return
    slots.append(entry)
    latest = max(slots, key=lambda x: x["step"])
    keep = {latest["key"]}
    for role in ("general", *SKILLS):
        best = max(slots, key=lambda x: (x["primary"][role], x["step"]))
        keep.add(best["key"])
    slots[:] = [x for x in slots if x.get("generation") or x["key"] in keep]
    # Age wins ties. A stream of new snapshots may not indefinitely postpone
    # full comparisons of older endpoints.
    slots.sort(key=lambda x: (not x.get("generation"), x["ordinal"]))
    s["queued"] = slots[0]["key"]


def _accept_probe(s, model, step, start, rows, started):
    indices = list(range(start, start + BATCH))
    _record_probe(s)
    s["last_step"] = max(s["last_step"], step)
    s["last_probe"] = {
        "key": model,
        "step": step,
        "start": start,
        "diagnostics": diagnostics.summarize(rows.values()),
        "primary_by_family": {
            family: mean(rows[str(i)][1] for i in indices[pos :: len(FAMILIES)])
            for pos, family in enumerate(FAMILIES)
        },
        **_summary(list(rows.values())),
    }
    if not step:
        return
    s["probes"] = s.get("probes", 0) + 1
    if "family_teachers" not in s:
        s["queued"] = model
        s["queued_received"] = started
        return
    endpoints = s.setdefault("boundaries", [])
    boundary = next((x for x in endpoints if x["key"] == model), {})
    if boundary:
        endpoints.remove(boundary)
    primary = {
        role: mean(rows[str(i)][1] for i in _indices(role, BATCH, start))
        for role in SKILLS
    }
    primary["general"] = s["last_probe"]["credit"]
    _retain(
        s,
        {
            "key": model,
            "step": step,
            "start": start,
            "received": started,
            "ordinal": s["probes"],
            "primary": primary,
            "generation": boundary.get("generation"),
        },
    )


def _boundaries(s, latest):
    # Keep a contiguous watermark plus the holes below the newest queued
    # boundary. A missing generation may still be restored from its archive.
    head, gaps = boundary_cursor(s, latest.get("inherited_generations", 0))
    known = {
        x["key"]: x for queue in ("waiting", "boundaries") for x in s.get(queue, [])
    }
    for row in latest.get("boundaries", []):
        g = row["generation"]
        if g <= head and g not in gaps:
            continue
        key = row["key"]
        validate_key(key)
        if key in known:
            known[key]["generation"] = g
        elif key != s["candidate"] and key != (s.get("last_decision") or {}).get("key"):
            s.setdefault("boundaries", []).append(row)
        gaps.update(range(head + 1, g))
        gaps.discard(g)
        head = max(head, g)
    s["boundary_version"] = BOUNDARY_VERSION
    s["boundary_head"] = head
    s["boundary_gaps"] = sorted(gaps)
    s["observed_generation"] = min(gaps) - 1 if gaps else head


def _target(s, latest):
    if s.get("pending_probe"):
        return s["pending_probe"]
    if s.get("boundaries"):
        return s["boundaries"][0]
    step = latest.get("step", 0)
    if step > s["last_step"] and (
        not s["last_step"] or step >= s["last_step"] + INTERVAL
    ):
        return latest
    return None


def _advance(s):
    while s["candidate"] or s["queued"] or s.get("controls"):
        if s.get("controls"):
            s["stage"] = "ablation"
            return "ablation", s["controls"][0]["key"], []
        if not s["candidate"]:
            waiting = s.get("waiting", [])
            row = waiting.pop(0) if waiting else {}
            s["candidate"] = row.get("key", s["queued"])
            s["candidate_step"] = row.get("step", s["last_step"])
            s["candidate_ordinal"] = row.get("ordinal", s["probes"])
            s["candidate_received"] = row.get(
                "received", s.pop("queued_received", None)
            )
            s["candidate_start"] = row.get(
                "start", (s.get("last_probe") or {}).get("start", 0)
            )
            s["queued"] = waiting[0]["key"] if waiting else None
        work, outcome = _contest(s)
        if work:
            s["stage"] = work[0]
            return work
        s["last_decision"] = {
            "step": s["candidate_step"],
            "key": s["candidate"],
            **outcome,
        }
        s["candidate"] = s["candidate_step"] = None
        s.pop("candidate_received", None)
        s.pop("candidate_start", None)
        s.pop("candidate_incumbents", None)
        s.pop("role_decisions", None)
    s["stage"] = "idle"
    return None


def _slice(path, s, latest, records, cfg, ask, pin, enhanced=False):
    key, step = latest.get("key", "M0"), latest.get("step", 0)
    validate_key(key)
    if type(step) is not int or step < 0 or (key == "M0") != (step == 0):
        raise ValueError("invalid published step")
    bootstrap = not s["scores"]
    check_cursor = enhanced and (
        s.get("boundary_version") != BOUNDARY_VERSION or latest.get("boundaries")
    )
    if enhanced:
        _boundaries(s, latest)
    target = _target(s, latest)
    due = (
        target
        and not latest.get("probe_busy")
        and not (s["candidate"] and latest.get("parallel"))
        or s.get("pending_probe")
    )
    upgrading = enhanced and "family_teachers" not in s
    if not (
        bootstrap
        or due
        or s["candidate"]
        or s["queued"]
        or s.get("controls")
        or upgrading
    ):
        # A recovered key may already have a final decision. Persist closure
        # of its gap even if this idle slice needs no new inference.
        if check_cursor and read(path) != s:
            _save(path, s)
        return False
    tasks = task_set(records, "train_dev", cfg["seed"])
    ordered = [tasks[i] for i in ORDER]
    if enhanced or "family_teachers" in s:
        _configure_families(s, ordered)
    if bootstrap:
        stage, model, indices = "probe", "M0", list(range(BATCH))
        step = 0
    elif due and not (s["candidate"] and s.get("just_probed")):
        step, key = target["step"], target["key"]
        start = _next_panel(s)
        stage, model, indices = "probe", key, list(range(start, start + BATCH))
    else:
        work = _advance(s)
        if not work:
            if s.get("stage") == "idle" and read(path) != s:
                _save(path, s)
            return False
        stage, model, indices = work
    with pin(_owners(s) | {model}):
        progress = path.with_name("selection-progress.json")
        item = {
            "stage": stage,
            "key": model,
            "batch": diagnostics.CONTROL_BATCH if stage == "ablation" else len(indices),
            "completed": len(
                s["confirm_scores" if stage == "confirm" else "scores"].get(model, {})
            ),
            "started": time.time(),
        }
        write(progress, item)
        if enhanced and stage == "probe" and not bootstrap:
            s["pending_probe"] = {"key": model, "step": step}
            _save(path, s)
        cache = path.with_name(
            f"slice-{digest([s['suite'], model, stage, indices])}.json"
        )
        try:
            if stage == "ablation":
                try:
                    controls = diagnostics.ablate(
                        model, ordered, ask, max(0, s.get("full_contests", 0) - 1) // 4
                    )
                except Exception as exc:  # noqa: BLE001 - isolate optional controls
                    # An auxiliary control never rejects a teacher or
                    # holds the selection queue behind an unsupported probe.
                    controls = {"error": type(exc).__name__}
                s["last_ablation"] = {
                    "key": model,
                    "step": s["controls"].pop(0)["step"],
                    "controls": controls,
                }
                if model == "M0":
                    s["baseline_ablation"] = True
            else:
                if stage == "confirm":
                    ordered = _confirmation_tasks(records, ordered, cfg["seed"])
                rows = _measure(
                    model,
                    ask,
                    ordered,
                    indices,
                    {r["group"]: r["endpoint"] for r in records},
                    cache,
                    components=s.get("learning_v3", False),
                )
                s["confirm_scores" if stage == "confirm" else "scores"].setdefault(
                    model, {}
                ).update(rows)
        except Exception as exc:
            write(progress, dict(item, error=type(exc).__name__))
            raise
        s["just_probed"] = stage == "probe"
        if stage == "probe":
            s.pop("pending_probe", None)
            _accept_probe(s, model, step, indices[0], rows, item["started"])
        _advance(s)
        _save(path, s)
        cache.unlink(missing_ok=True)
        progress.unlink(missing_ok=True)
    return True


def _probe_worker(path, s, latest, records, cfg, ask, pin):
    """Produce a probe without owning or modifying the full comparison registry."""
    inbox = path.with_name("parallel.pins.json")
    item = read(inbox) if inbox.exists() else {}
    if item.get("ready"):
        return False
    if not item:
        if (
            not s.get("candidate")
            or s.get("pending_probe")
            or "family_teachers" not in s
        ):
            return False
        _boundaries(s, latest)
        target = _target(s, latest)
        if not target:
            return False
        key = target["key"]
        validate_key(key)
        item = {
            "key": key,
            "step": target["step"],
            "start": _next_panel(s),
            "suite": s["suite"],
            "started": time.time(),
            "pins": [key],
            "ready": False,
        }
    if item["suite"] != s["suite"]:
        raise ValueError("different parallel development suite")
    with pin({item["key"]}):
        write(inbox, item)
        tasks = task_set(records, "train_dev", cfg["seed"])
        rows = _measure(
            item["key"],
            ask,
            [tasks[i] for i in ORDER],
            list(range(item["start"], item["start"] + BATCH)),
            {r["group"]: r["endpoint"] for r in records},
            path.with_name("parallel-cells.json"),
            components=s.get("learning_v3", False),
        )
        write(inbox, dict(item, ready=True, rows=rows))
    return True


def _collect_probe(path, s, latest, records, cfg, ask, pin):
    """Only the registry owner transfers durable cells and their model claim."""
    inbox = path.with_name("parallel.pins.json")
    if not inbox.exists():
        return
    # If the probe lock is free but a partial slice exists, the worker was
    # interrupted. This also handles taking over both roles on GPU 2.
    item = read(inbox)
    resumed = not item["ready"]
    if resumed:
        _probe_worker(path, s, latest, records, cfg, ask, pin)
        item = read(inbox)
    if item["suite"] != s["suite"]:
        raise ValueError("different parallel development suite")
    key = item["key"]
    if s.get("last_parallel_probe") != key:
        _boundaries(s, latest)
        s["scores"].setdefault(key, {}).update(item["rows"])
        _accept_probe(
            s, key, item["step"], item["start"], item["rows"], item["started"]
        )
        s["last_parallel_probe"] = key
        _save(path, s)
    path.with_name("parallel-cells.json").unlink(missing_ok=True)
    inbox.unlink()
    return resumed


def run_once(
    directory: Path, latest: dict, records: list, cfg: dict, ask, pin, *, enhanced=False
) -> bool:
    """Consume one development slice. Supply verified public train_dev records only."""
    if len(records) != SIZE or len({r["group"] for r in records}) != SIZE:
        raise ValueError("expected 64 distinct train_dev sources")
    if any(
        r.get("split", "train_dev") != "train_dev" or "max_public_similarity" in r
        for r in records
    ):
        raise ValueError("expected train_dev records")
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "registry.json"
    suite = digest(
        ["solver-v1", VERSION, MODEL_REV, cfg["seed"], cfg["effort"], ORDER, records]
    )
    with (
        (directory / "selection.lock").open("a") as lock,
        (directory / "probe.lock").open("a") as probe,
    ):
        helper = enhanced and latest.get("assist")
        try:
            fcntl.flock(probe if helper else lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if not path.exists():
            if helper:
                return False
            state = _new(suite)
            if latest.get("learning_v3"):
                state["learning_v3"] = True
            _save(path, state)
        s = read(path)
        if s["suite"] != suite:
            raise ValueError("train_dev cohort or inference configuration changed")
        if helper:
            return _probe_worker(path, s, latest, records, cfg, ask, pin)
        if enhanced:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                latest = dict(latest, probe_busy=True)
            else:
                if _collect_probe(path, s, latest, records, cfg, ask, pin):
                    return True
                if (
                    latest.get("parallel")
                    and s["candidate"]
                    and not s.get("pending_probe")
                ):
                    fcntl.flock(probe, fcntl.LOCK_UN)
        return _slice(path, s, latest, records, cfg, ask, pin, enhanced)
