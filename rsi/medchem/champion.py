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

from .common import MODEL_REV, SKILLS, VERSION, digest, read, write
from .evaluation import task_set
from .inference import validate_key
from .syllabus import FAMILIES, PRIMARY
from .tasks import MedChemScorer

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
        key = s["specialists"][PRIMARY[family]]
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
        gaps = {}
        for probe in probes:
            start = probe["start"]
            matched = mean(
                s["scores"][best["key"]][str(i)][1]
                for i in range(start + pos, start + BATCH, len(FAMILIES))
            )
            gaps[start] = matched - probe["primary_by_family"][family]
        best.update(
            gap=mean(gaps.values()) if len(gaps) >= 2 else 0.0,
            probe_step=probes[-1]["step"] if probes else None,
            probe_count=len(probes),
            probe_sources=len(gaps) * (BATCH // len(FAMILIES)),
        )


def _save(path, s):
    # Bounded state: a single pending probe, a single active contest, and
    # the five incumbents and at most one prior winner per family.
    _remember(s)
    s["pins"] = sorted(_owners(s))
    s["scores"] = {k: v for k, v in s["scores"].items() if k in s["pins"]}
    s["updated"] = time.time()
    write(path, s)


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


def _measure(key, ask, tasks, indices):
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
    # Even a weak general solver can improve a specialist. Periodically bypass
    # this screen to revisit candidates missed by the small panel.
    if (
        probe["general"][0] < -probe["general"][1]
        and all(probe[k][0] <= 0 for k in SKILLS)
        and s["candidate_ordinal"] % 4
    ):
        return None, {"status": "screened", "promoted": []}

    for model in dict.fromkeys([key, *roles.values()]):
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
        s.pop("candidate_start", None)
    s["stage"] = "idle"
    return None


def _slice(path, s, latest, records, cfg, ask, pin):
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
    if bootstrap:
        stage, model, indices = "probe", "M0", list(range(BATCH))
    elif due and not (s["candidate"] and s.get("just_probed")):
        start = _next_panel(s)
        stage, model, indices = "probe", key, list(range(start, start + BATCH))
    else:
        work = _advance(s)
        if not work:
            return False
        stage, model, indices = work
    with pin(_owners(s) | {model}):
        tasks = task_set(records, "train_dev", cfg["seed"])
        ordered = [tasks[i] for i in ORDER]
        progress = path.with_name("selection-progress.json")
        item = {
            "stage": stage,
            "key": model,
            "batch": len(indices),
            "completed": len(s["scores"].get(model, {})),
            "started": time.time(),
        }
        write(progress, item)
        try:
            rows = _measure(model, ask, ordered, indices)
        except Exception as exc:
            write(progress, dict(item, error=type(exc).__name__))
            raise
        s["scores"].setdefault(model, {}).update(rows)
        s["just_probed"] = stage == "probe"
        if stage == "probe":
            _record_probe(s)  # Upgrade before overwriting the legacy last_probe.
            s["last_step"] = 0 if bootstrap else step
            s["last_probe"] = {
                "key": model,
                "step": s["last_step"],
                "start": indices[0],
                "primary_by_family": {
                    family: mean(rows[str(i)][1] for i in indices[pos :: len(FAMILIES)])
                    for pos, family in enumerate(FAMILIES)
                },
                **_summary(list(rows.values())),
            }
            if not bootstrap:
                s["probes"] = s.get("probes", 0) + 1
                s["queued"] = model
        _advance(s)
        _save(path, s)
        progress.unlink(missing_ok=True)
    return True


def run_once(directory: Path, latest: dict, records: list, cfg: dict, ask, pin) -> bool:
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
        return _slice(path, s, latest, records, cfg, ask, pin)
