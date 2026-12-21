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

from rsi.store.schemas import derive_seed

from . import dev_diagnostics as diagnostics
from .common import MODEL_REV, SKILLS, VERSION, digest, read, write
from .evaluation import task_set
from .inference import validate_key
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
    history.update(s.get("family_teachers", {}).values())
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


def _measure(key, ask, tasks, indices, endpoints=None):
    queries = []
    for index in indices:
        task = tasks[index % SIZE]
        seed = derive_seed("champion", task.task_id, index // SIZE)
        queries.append((task, seed, ""))
    rows = {}
    scorer = MedChemScorer()
    for index, reply in zip(indices, ask(key, queries), strict=True):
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
    return rows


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
    incumbents = s.setdefault("family_teachers", {})
    for family in FAMILIES:
        previous = s.get("review_bank", {}).get(family, {}).get("key")
        incumbents.setdefault(family, previous or s["specialists"][PRIMARY[family]])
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
    for role, previous in s["family_teachers"].items():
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
    candidates = s.setdefault("family_candidates", family_candidates(s))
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
        for model in (key, previous):
            existing = scores.setdefault(model, {})
            absent = {i for i in panel if str(i) not in existing}
            if absent:
                missing.setdefault(model, set()).update(absent)
        if key in missing or previous in missing:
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
    roles = _models(s)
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
        missing = [i for i in range(SIZE) if str(i) not in s["scores"][model]]
        if missing:
            return ("full", model, missing[:BATCH]), None

    deltas = {}
    promoted = []
    # For marginal wins confirm the direction on a second, matched draw
    # from the same sources. Replicate draws are never new source clusters.
    for role, model in roles.items():
        incumbent = s["scores"][model]
        indices = _indices(role, SIZE)
        delta, se = _paired(challenger, incumbent, role, indices)
        entry = {"delta": delta, "paired_se": se, "n": len(indices), "previous": model}
        deltas[role] = entry
        if delta <= 0:
            continue
        if delta <= max(se, 1 / len(indices)):
            repeated = [SIZE + i for i in indices]
            for target in (key, model):
                missing = [i for i in repeated if str(i) not in s["scores"][target]]
                if missing:
                    return ("retest", target, missing[:BATCH]), None
            entry["retest_delta"] = _paired(challenger, incumbent, role, repeated)[0]
            if entry["retest_delta"] <= 0:
                continue
        promoted.append(role)

    if "family_teachers" in s:
        work = confirm_specialist(s)
        if work:
            return work, None
        # One diagnostic slice for M0, then every fourth completed contender.
        # Its measurements never feed candidate comparison or sampling.
        if not s.get("baseline_ablation"):
            return ("ablation", "M0", []), None
        if (
            s.get("full_contests", 0) % 4 == 0
            and s.get("last_ablation", {}).get("key") != key
        ):
            return ("ablation", key, []), None
        _finish_families(s)

    # Commit all role assignments together after all required comparisons.
    for role in promoted:
        if role == "general":
            s["general"], s["general_step"] = key, s["candidate_step"]
        else:
            s["specialists"][role] = key
    return None, {
        "status": "adopted" if promoted else "retained",
        "promoted": promoted,
        "comparisons": deltas,
        "metrics": _summary([challenger[str(i)] for i in range(SIZE)]),
        "blind_credit": mean(
            challenger[str(i)][1] for i in range(SIZE) if i % 8 in (2, 3)
        ),
    }


def _advance(s):
    while s["candidate"] or s["queued"]:
        if not s["candidate"]:
            s["candidate"] = s["queued"]
            s["candidate_step"] = s["last_step"]
            s["candidate_ordinal"] = s["probes"]
            s["candidate_received"] = s.pop("queued_received", None)
            # Newer probes may replace the queued candidate during this contest.
            s["candidate_start"] = (s.get("last_probe") or {}).get("start", 0)
            s["queued"] = None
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
    s["stage"] = "idle"
    return None


def _slice(path, s, latest, records, cfg, ask, pin, enhanced=False):
    key, step = latest.get("key", "M0"), latest.get("step", 0)
    validate_key(key)
    if type(step) is not int or step < 0 or (key == "M0") != (step == 0):
        raise ValueError("invalid published step")
    # At most every other slice can be preempted by a newer probe. Coalesce
    # queued snapshots, never replace an in-progress full comparison.
    bootstrap = not s["scores"]
    due = step > s["last_step"] and (
        not s["last_step"] or step >= s["last_step"] + INTERVAL
    )
    upgrading = enhanced and "family_teachers" not in s
    if not (bootstrap or due or s["candidate"] or s["queued"] or upgrading):
        return False
    tasks = task_set(records, "train_dev", cfg["seed"])
    ordered = [tasks[i] for i in ORDER]
    if enhanced or "family_teachers" in s:
        _configure_families(s, ordered)
    if bootstrap:
        stage, model, indices = "probe", "M0", list(range(BATCH))
    elif due and not (s["candidate"] and s.get("just_probed")):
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
        try:
            if stage == "ablation":
                try:
                    controls = diagnostics.ablate(
                        model, ordered, ask, s.get("full_contests", 0) // 4
                    )
                except Exception as exc:  # noqa: BLE001 - isolate optional controls
                    # An auxiliary control never rejects a teacher or
                    # holds the selection queue behind an unsupported probe.
                    controls = {"error": type(exc).__name__}
                s["last_ablation"] = {
                    "key": model,
                    "step": 0 if model == "M0" else s["candidate_step"],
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
                )
                s["confirm_scores" if stage == "confirm" else "scores"].setdefault(
                    model, {}
                ).update(rows)
        except Exception as exc:
            write(progress, dict(item, error=type(exc).__name__))
            raise
        s["just_probed"] = stage == "probe"
        if stage == "probe":
            _record_probe(s)  # Upgrade before overwriting the legacy last_probe.
            s["last_step"] = 0 if bootstrap else step
            s["last_probe"] = {
                "key": model,
                "step": s["last_step"],
                "start": indices[0],
                "diagnostics": diagnostics.summarize(rows.values()),
                "primary_by_family": {
                    family: mean(rows[str(i)][1] for i in indices[pos :: len(FAMILIES)])
                    for pos, family in enumerate(FAMILIES)
                },
                **_summary(list(rows.values())),
            }
            if not bootstrap:
                s["probes"] = s.get("probes", 0) + 1
                s["queued"] = model
                s["queued_received"] = item["started"]
        _advance(s)
        _save(path, s)
        progress.unlink(missing_ok=True)
    return True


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
    with (directory / "selection.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if not path.exists():
            _save(path, _new(suite))
        s = read(path)
        if s["suite"] != suite:
            raise ValueError("train_dev cohort or inference configuration changed")
        return _slice(path, s, latest, records, cfg, ask, pin, enhanced)
