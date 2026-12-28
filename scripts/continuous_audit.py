"""Read-only training diagnostics. Never reads an evaluation split or a target.

python -m scripts.continuous_audit --root PATH [--generation N] [--json]
"""

import argparse
import fcntl
import json
import math
import sqlite3
import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rsi.continuous.attempts import (
    observation_ticket,
    read_attempt,
    unconfirmed_handoff,
)
from scripts.continuous_reader import ledger_reader

_REJECTIONS = ("missing_turn", "unverified", "contradiction", "unsupported", "effort")
_TURN_SOURCES = (
    "student",
    "specialist",
    "historical",
    "general",
    "teaching",
    "revision",
)


def _summary(values):
    values = sorted(x for x in values if x is not None and math.isfinite(x))
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(fmean(values), 5),
        "median": median(values),
        "p95": values[math.ceil(0.95 * len(values)) - 1],
        "max": values[-1],
    }


def _attempts(root, generation, errors):
    """Count a committed draw once even after a producer restarts."""
    seen = set()
    legacy_pairs = {}
    for replica in range(5):
        path = root / "incoming" / str(replica) / f"attempts-{generation:09}.jsonl"
        if not path.is_file():
            continue
        with path.open("rb") as src:
            # Read a bounded snapshot. Only an uncommitted suffix can be
            # truncated while the audit scans already committed events.
            fcntl.flock(src, fcntl.LOCK_SH)
            limit = src.seek(0, 2)
            src.seek(0)
            fcntl.flock(src, fcntl.LOCK_UN)
            while src.tell() < limit:
                line = src.readline(limit - src.tell())
                if not line.endswith(b"\n"):
                    errors["incomplete_attempt"] += 1
                    break
                try:
                    event, recovered = read_attempt(
                        line, root / "incoming", generation, legacy=legacy_pairs
                    )
                    if recovered:
                        errors["recovered_after_incomplete_attempt"] += 1
                    ticket = observation_ticket(event, generation)
                    if ticket is None and unconfirmed_handoff(
                        event, root / "incoming", generation, legacy_pairs
                    ):
                        errors["unconfirmed_handoff"] += 1
                        continue
                    marker = (
                        event["op"],
                        event["source"],
                        event["seed"],
                        ticket,
                    )
                    if marker in seen:
                        errors["duplicate_attempt"] += 1
                        continue
                    if not isinstance(event["stats"], dict) or not isinstance(
                        event["calls"], list
                    ):
                        raise TypeError("invalid attempt")
                    seen.add(marker)
                except (OSError, ValueError, KeyError, TypeError, OverflowError):
                    errors["incomplete_attempt"] += 1
                    continue
                yield event


def _rows(db, generation, end):
    # Use the generation boundary index, even for a run with millions of steps.
    if "ended" not in {row[1] for row in db.execute("PRAGMA table_info(steps)")}:
        return  # Read-only legacy status snapshots have no audit schema.
    prior = db.execute(
        "SELECT step FROM steps WHERE ended=1 AND step<=? AND generation<? "
        "ORDER BY step DESC LIMIT 1",
        (end, generation),
    ).fetchone()
    lower = prior[0] if prior else 0
    rows = db.execute(
        "SELECT step,key,body FROM steps WHERE step>? AND step<=? ORDER BY step",
        (lower, end),
    )
    for step, key, encoded in rows:
        row = json.loads(encoded)
        if row["generation"] != generation:
            break
        if row.get("step", step) != step or row.get("key", key) != key:
            raise ValueError("inconsistent committed step")
        yield step, key, row
        if row.get("ended"):
            break


def _snapshot(root, db, current, generation):
    errors = Counter()
    counts = defaultdict(Counter)
    fields = defaultdict(Counter)
    omitted = defaultdict(Counter)
    observations = defaultdict(list)
    totals = Counter()
    ids = defaultdict(Counter)
    models = defaultdict(set)
    published = {}
    roles = defaultdict(Counter)
    provenance = []
    clock = []
    steps = {"M0": 0}
    first_step = last_step = None
    boundary_time = None
    end = current["step"]
    previous_commit = None

    # The accepted model key is authoritative. Never infer a missing key's
    # update number from a worker's replica index or intended checkpoint.
    def step_of(key):
        if not key:
            return None
        if key not in steps:
            hit = db.execute(
                "SELECT step FROM steps WHERE key=? AND step<=?", (key, end)
            ).fetchone()
            steps[key] = hit[0] if hit else None
        return steps[key]

    def difference(name, later, earlier):
        if later is not None and earlier is not None:
            observations[name].append(later - earlier)

    for step, key, row in _rows(db, generation, end):
        if step == end and current.get("latest", key) != key:
            raise ValueError("announced head mismatch")
        steps[key] = step
        totals["committed_updates"] += 1
        if row.get("updated"):
            clock.append((row["updated"], step))
            if previous_commit and previous_commit[1] == step - 1:
                interval = row["updated"] - previous_commit[0]
                if interval >= 0:
                    observations["commit_interval_s"].append(interval)
                else:
                    errors["commit_clock_reversed"] += 1
            previous_commit = row["updated"], step
            if row.get("ended"):
                boundary_time = row["updated"]
        audit = row.get("audit") or {}
        details = row.get("metrics", {}).get("per_example", [])
        items = audit.get("admissions", [])
        if not items:
            continue
        if (
            len(items) != 16
            or len(details) != len(items)
            or len(row["ordered_ids"]) != len(items)
        ):
            errors["incomplete_batch"] += 1
            continue
        if not (
            math.isclose(sum(d["mass"] for d in details), 1, abs_tol=1e-5)
            and all(
                math.isclose(
                    sum(field["weight"] for field in d["fields"].values()),
                    d["mass"],
                    abs_tol=1e-5,
                )
                for d in details
            )
        ):
            errors["mass_mismatch"] += 1
            continue
        first_step = first_step or step
        last_step = step
        totals["updates"] += 1
        metrics = row["metrics"]
        observations["train_seconds"].append(metrics.get("train_s"))
        observations["gradient_norm"].append(metrics.get("grad_norm"))
        observations["clip_scale"].append(metrics.get("clip_scale"))
        for metric in (
            "parameter_delta_l2",
            "prepare_and_backward_s",
            "optimizer_and_check_s",
            "serialize_checkpoint_s",
            "lr",
            "clip_limit",
        ):
            if metric in metrics:
                observations[metric].append(metrics[metric])
        totals["long_window_requested"] += int(
            bool(metrics.get("long_window_requested"))
        )
        totals["long_window_fallback"] += int(bool(metrics.get("long_window_fallback")))
        totals["long_window_examples"] += int(metrics.get("long_window_examples", 0))
        totals["clipped"] += int(metrics.get("clipped", False))
        totals["oom_retried"] += int(metrics.get("oom_retry_index") is not None)
        totals["cot_conditioned_examples"] += int(
            metrics.get("cot_conditioned_examples", 0)
        )
        totals["reference_damped_examples"] += int(
            metrics.get("reference_damped_examples", 0)
        )
        for outcome in (
            "examples",
            "unsupported_tokenizer",
            "prompt_overflow",
            "insufficient_centers",
            "unmapped",
            "oom_fallback",
        ):
            metric = "numeric_distance_" + outcome
            if metric in metrics:
                totals[metric] += metrics[metric]
        if full := metrics.get("gradient_audit"):
            totals["gradient_audits"] += 1
            for field in (
                "coordinates",
                "norm",
                "post_clip_norm",
                "parameter_delta_l2",
            ):
                observations["exact_gradient/" + field].append(full.get(field))
            for section, prefix in (("families", ""), ("formats", "format/")):
                for key, measurement in full.get(section, {}).items():
                    for field in (
                        "examples",
                        "norm",
                        "cosine",
                        "post_clip_cosine",
                        "descent_cosine",
                    ):
                        observations[f"exact_gradient/{prefix}{key}/{field}"].append(
                            measurement.get(field)
                        )
            for section in ("pairs", "format_pairs"):
                for pair, cosine in full.get(section, {}).items():
                    observations[f"exact_gradient/{section[:-1]}/{pair}"].append(cosine)
            loss_norms = full.get("loss_norms") or {}
            for phase in ("reasoning", "answer"):
                if phase in loss_norms:
                    observations[f"exact_gradient/loss/{phase}"].append(
                        loss_norms[phase]
                    )
            if loss_norms.get("reasoning") and loss_norms.get("answer"):
                observations["exact_gradient/reasoning_to_answer_ratio"].append(
                    loss_norms["reasoning"] / loss_norms["answer"]
                )
            if full.get("reasoning_answer_cosine") is not None:
                observations["exact_gradient/reasoning_answer_cosine"].append(
                    full["reasoning_answer_cosine"]
                )
        probe = metrics.get("gradient_probe") or {}
        if probe:
            totals["gradient_probes"] += 1
            for family, measurement in probe["families"].items():
                observations["grad_cosine/" + family].append(measurement.get("cosine"))
                observations["grad_norm/" + family].append(measurement.get("norm"))
            for pair, cosine in probe.get("pairs", {}).items():
                observations["grad_cosine/" + pair].append(cosine)
        counts["queue"].update(audit.get("queue_reasons", {}))
        for item, detail in zip(items, details, strict=True):
            totals["examples"] += 1
            family = detail["family"]
            topic = detail["topic"]
            planned = item["planned"]
            counts["planned"][planned] += 1
            counts["actual"][topic] += 1
            counts["transitions"][planned + "/" + topic] += 1
            counts["origins"][item["origin"]] += 1
            counts["categories"][item["category"]] += 1
            counts["family_weight"][family] += detail["mass"]
            counts["family_loss"][family] += detail["loss"]
            counts["difficulty"][str(item.get("difficulty"))] += 1
            if item.get("endpoint"):
                counts["endpoint"][item["endpoint"]] += 1
            if item.get("panel_view"):
                counts["paired_views"][item["panel_view"]] += 1
            if detail.get("numeric_distance") == "examples":
                counts["numeric_by_topic"][topic] += 1
            if item.get("projection") == "visible_steps":
                totals["visible_steps"] += 1
            elif item.get("projection") == "structure":
                # A second, source-verified task derived from the same pair.
                # It is not another forecast or another independent success.
                totals["structure_recoveries"] += 1
            else:
                if item.get("recovery"):
                    counts["recovery"][item["recovery"]] += 1
                if item.get("trigger"):
                    counts["triggers"][item["trigger"]] += 1
            if item.get("stage") is not None:
                stage = item["stage"]
                v4 = item.get("curriculum") == "causal-skills-v4"
                independent = v4 or item.get("curriculum") == "causal-skills-v3"
                if v4:
                    totals["native_stages"] += 1
                last_stage = 8 if v4 else 5
                if family == "structure" and independent:
                    last_stage = 5 if v4 else 4
                if (
                    type(stage) is not int
                    or not 0 <= stage <= last_stage
                    or (
                        family not in ("structure", "prediction")
                        and not (independent and family == "ranking")
                    )
                ):
                    errors["invalid_stage"] += 1
                else:
                    stage_key = (
                        "independent/" if independent else ""
                    ) + f"{family}/{stage}"
                    aux = "graph" if family == "structure" else "calculation"
                    counts["stage"][stage_key] += 1
                    counts["stage_weight"][stage_key] += detail["mass"]
                    for tag, field in detail["fields"].items():
                        counts["stage_field_weight"][stage_key + "/" + tag] += field[
                            "weight"
                        ]
                        counts["stage_field_loss"][stage_key + "/" + tag] += field[
                            "loss"
                        ]
                        if tag == aux:
                            counts["stage_aux_weight"][stage_key] += field["weight"]
                            counts["stage_aux_loss"][stage_key] += field["loss"]
            if "turn_candidate" in item:
                totals["candidate_status_known"] += 1
                if item["turn_candidate"]:
                    totals["turn_candidates"] += 1
                    counts["turn_candidates"][topic] += 1
            status = detail.get("turn_status")
            if status is not None:
                if status not in ("trained", "invalid_ids", "answer_only"):
                    errors["invalid_turn_status"] += 1
                else:
                    counts["turn_status"][status] += 1
                    counts["turn_status_by_topic"][topic + "/" + status] += 1
                    if status == "trained":
                        source = item.get("turn_source")
                        if source not in _TURN_SOURCES:
                            source = "unknown"
                        counts["turn_source"][source] += 1
                        counts["turn_tokens"][source] += detail.get(
                            "thinking_tokens", 0
                        )
                        counts["turn_weight"][source] += (
                            detail["fields"].get("thinking", {}).get("weight", 0)
                        )
                        observations["trace_evidence"].append(
                            item.get("trace_evidence")
                        )
                    elif status == "invalid_ids":
                        counts["trace_rejection"]["invalid_ids"] += 1
                    elif item.get("turn_candidate"):
                        counts["trace_rejection"]["not_used"] += 1
                    elif item.get("trace_rejection"):
                        reason = item["trace_rejection"]
                        counts["trace_rejection"][
                            reason if reason in _REJECTIONS else "unknown"
                        ] += 1
            if item.get("hidden"):
                counts["hidden"][topic] += 1
                if item.get("student_primary") is not None:
                    for role in ("student", "teacher"):
                        counts["trained_pair_" + role][
                            f"{topic}/primary={int(item[role + '_primary'])}/"
                            f"aux={item.get(role + '_auxiliary')}"
                        ] += 1
                counts["series_size"][str(item["rows"])] += 1
                counts["candidates"][str(item["candidates"])] += 1
                counts["forecast_weight"][topic] += detail["mass"]
                counts["forecast_loss"][topic] += detail["loss"]
                counts["forecast_roles"][item["role"]] += 1
                counts["forecast_context"][
                    f"{topic}/{item['rows']}/{item['candidates']}/"
                    f"{int(item['constrained'])}/{int(item['tied'])}"
                ] += 1
                totals["active_limits"] += int(item["constrained"])
                totals["ties"] += int(item["tied"])
            elif (
                topic in ("ordering", "subset")
                and not item.get("curriculum")
                and item.get("projection") != "visible_steps"
            ):
                counts["visible"][topic] += 1
            for tag in ("graph_aux", "numeric_aux"):
                totals[tag] += int(bool(item.get(tag)))
            if item.get("training_failed"):
                totals["training_failed"] += 1
            if item.get("foundation_for"):
                totals["foundation_drills"] += 1
            for tag in (
                "windows",
                "primary_first",
                "field_fallback",
                "field_loss",
                "thinking_tokens",
            ):
                totals[tag] += int(detail.get(tag, 0))
            for label in (
                "source_id",
                "target_id",
                "drawing_id",
                "visible_id",
                "exercise_id",
                "unit_id",
            ):
                if item.get(label):
                    ids[label][item[label]] += 1
            if (
                item.get("category") != "historical"
                and item.get("origin") != "review"
                and item.get("exercise_id")
            ):
                ids["non_review"][item["exercise_id"]] += 1
            if detail.get("after_omission"):
                totals["omitted_examples"] += 1
                observations["omitted_history"].append(detail["max_omitted_history"])
            for tag, field in detail["fields"].items():
                fields[tag].update(field)
            for tag, field in detail.get("after_omission", {}).items():
                omitted[tag].update(field)
            if item.get("row_id"):
                provenance.append((step, row.get("updated"), item))

    if not totals["updates"] and not errors:
        return None
    clock.sort()
    for event in _attempts(root, generation, errors):
        op = event["op"]
        stats = event["stats"]
        counts["jobs"][op] += 1
        observations["job_seconds"].append(event.get("seconds"))
        if op == "question":
            counts["attempt_planned"][event["planned"]] += 1
            actual = event.get("actual") or "unknown"
            counts["attempt_actual"][actual] += 1
            counts["attempt_exact"][actual] += stats.get("first_correct", 0)
            counts["attempt_tokens"][actual] += stats.get("tokens", 0)
        if stats.get("blind_attempted"):
            totals["blind_attempts"] += 1
            actual = event.get("actual") or "unknown"
            if event.get("student") and event["calls"]:
                totals["paired_keys_known"] += 1
                totals["same_key"] += int(event["student"] == event["calls"][0]["key"])
            for outcome in ("both", "student_only", "teacher_only", "neither"):
                counts["pairs"][outcome] += stats.get("blind_" + outcome, 0)
                counts["pairs_by_topic"][actual + "/" + outcome] += stats.get(
                    "blind_" + outcome, 0
                )
            for result in (
                "student_primary",
                "teacher_primary",
                "student_auxiliary",
                "teacher_auxiliary",
                "student_invalid",
                "teacher_invalid",
                "composite",
                "primary_only",
                "reference_after_primary_miss",
                "reference_after_aux_miss",
                "structure_recovery",
                "proposal",
            ):
                counts["pair_hits"][result] += stats.get("blind_" + result, 0)
                counts["pair_hits_by_topic"][actual + "/" + result] += stats.get(
                    "blind_" + result, 0
                )
            for source in ("student", "specialist", "historical"):
                counts["pair_trace_source"][source] += stats.get(
                    "blind_trace_" + source, 0
                )
            for reason in _REJECTIONS:
                counts["pair_trace_rejection"][reason] += stats.get(
                    "blind_trace_rejected_" + reason, 0
                )
        for row_id in event.get("published", []):
            published[row_id] = {
                name: event.get(name) for name in ("issued", "completed", "time")
            }
        for draw in event["calls"]:
            role = draw["role"]
            models[role].add(draw["key"])
            roles[role]["calls"] += 1
            roles[role]["tokens"] += draw["tokens"]
            roles[role]["truncated"] += int(draw.get("truncated", False))
            if role != "student":
                continue
            observations["student_wait_s"].append(draw.get("wait"))
            observations["student_inference_s"].append(draw.get("inference"))
            model_step = step_of(draw["key"])
            accepted = draw.get("accepted")
            if accepted is not None and (
                boundary_time is None or accepted <= boundary_time
            ):
                # A wall-time join to the observed commit clock. This is a
                # lower-resolution measurement, not an exact serving timestamp.
                pos = bisect_right(clock, (accepted, math.inf))
                if pos:
                    head = clock[pos - 1][1]
                    difference("accept_lag", head, model_step)
                    difference("issue_to_accept", head, event.get("issued"))
            difference(
                "issue_to_completion", event.get("completed"), event.get("issued")
            )
            difference("completion_lag", event.get("completed"), model_step)
    for step, timestamp, item in provenance:
        event = published.get(item["row_id"])
        issued = item.get("issued_step")
        if issued is None and event:
            issued = event.get("issued")
        if issued is not None:
            if type(issued) is int and 0 <= issued < step:
                difference("issue_to_use", step, issued)
                difference("issue_to_use/" + item["category"], step, issued)
            else:
                errors["invalid_issue_step"] += 1
        issued_generation = item.get("issued_generation")
        if issued_generation is not None:
            if type(issued_generation) is int and 1 <= issued_generation <= generation:
                difference("generation_lag", generation, issued_generation)
                counts["issued_generation"][str(issued_generation)] += 1
                totals["prior_generation"] += int(issued_generation < generation)
            else:
                errors["invalid_issue_generation"] += 1
        student = item.get("student")
        if not student and item.get("role") == "student":
            student = item.get("teacher_key")
        difference("student_use_lag", step - 1, step_of(student))
        if event:
            totals["joined"] += 1
            difference("completion_to_use", step, event.get("completed"))
            difference("publish_to_use_s", timestamp, event.get("time"))
    totals["queued_examples"] = len(provenance)
    totals["unique_models"] = len(set().union(*models.values()))
    totals["distinct_roles"] = len(models)
    if clock:
        totals["commit_span_s"] = round(clock[-1][0] - clock[0][0], 3)
    return {
        "generation": generation,
        "first_step": first_step,
        "last_step": last_step,
        "totals": dict(totals),
        "counts": dict(counts),
        "fields": dict(fields),
        "after_omission": dict(omitted),
        "errors": dict(errors),
        "distributions": {k: _summary(v) for k, v in observations.items()},
        "roles": {k: {**v, "models": len(models[k])} for k, v in roles.items()},
        "repeat": {
            label: {
                "observations": sum(group.values()),
                "unique": len(group),
                "repeated": sum(group.values()) - len(group),
            }
            for label, group in ids.items()
        },
    }


def snapshot(root, current, generation=None):
    """Audit the announced prefix of the active generation or last boundary."""
    root = Path(root)
    ledger = root / "state/ledger.db"
    if not current.get("step") or not ledger.is_file():
        return None
    if generation is None:
        generation = current["completed"] + int(bool(current.get("within")))
    if generation < 1 or generation > current["completed"] + int(
        bool(current.get("within"))
    ):
        return None
    try:
        with ledger_reader(ledger, timeout=0.05) as db:
            return _snapshot(root, db, current, generation)
    except (
        sqlite3.Error,
        OSError,
        TypeError,
        KeyError,
        ValueError,
        AttributeError,
        OverflowError,
    ) as exc:
        return {"generation": generation, "unavailable": type(exc).__name__}


def lines(audit):
    """Compact operator view. All outcomes are training-side observations."""
    if not audit:
        return []
    header = f"G{audit['generation']} 学習内訳（独立評価とは別）"
    if audit.get("unavailable"):
        return [header + "  取得不可 " + audit["unavailable"]]
    result = [header]
    if audit["errors"]:
        result.append(
            "  記録要確認  "
            + "  ".join(f"{k} {v}件" for k, v in audit["errors"].items())
        )
    t = Counter(audit["totals"])
    if not t["updates"]:
        return result
    counts = audit["counts"]
    stats = audit["distributions"]

    def percentile(key, precision=".2f"):
        data = stats.get(key, {})
        if not data.get("n"):
            return "未測定"
        return (
            f"{data['median']:{precision}}/{data['p95']:{precision}}（{data['n']}件）"
        )

    def joined(group, keys):
        values = counts.get(group, {})
        return "/".join(str(values.get(k, 0)) for k in keys.split())

    changed = sum(
        n for k, n in counts["transitions"].items() if len(set(k.split("/"))) > 1
    )
    repeat = audit["repeat"].get("non_review", {})
    outcomes = (
        joined("pairs", "both student_only teacher_only neither") + "問"
        if t["blind_attempts"]
        else "記録なし"
    )
    result.extend(
        [
            (
                f"  記録済み {t['updates']}/{t['committed_updates']} 更新  {t['examples']}例  "
                f"予定と異なる形式 {changed}例  復習以外の同一課題 {repeat.get('repeated', 0)}/{repeat.get('observations', 0)}例"
            ),
            (
                f"  未知の順位/集合/二値/数値 {joined('hidden', 'ordering subset classification estimation')}例  "
                f"可視の順位/集合 {joined('visible', 'ordering subset')}例  3行 {counts.get('series_size', {}).get('3', 0)}例  "
                f"構造補助 {t['graph_aux']}例  桁・判断保留 {t['numeric_aux']}例"
            ),
            (
                f"  出題世代内の独立ペア  両者/生徒のみ/教師のみ/双方失敗 {outcomes}  "
                f"同じ重み {t['same_key']}/{t['paired_keys_known']}問  "
                f"投入した主答のみ/主答誤り後の実測 {joined('recovery', 'primary_only reference_after_primary_miss')}例"
            ),
            (
                "  キュー観測延べ  投入/出典重複/既習/枠不足/回転待ち/参照超過/再検証失敗 "
                f"{joined('queue', 'admitted source_collision duplicate capacity rotation reference_overflow reverification_failed')}件  "
                f"同世代の発行記録との照合 {t['joined']}/{t['queued_examples']}例"
            ),
            "  実効損失配分  "
            + "  ".join(
                f"{label} {100 * audit['fields'].get(tag, {}).get('weight', 0) / t['updates']:.1f}%"
                for tag, label in (
                    ("opening", "冒頭"),
                    ("thinking", "思考"),
                    ("structure", "構造"),
                    ("primary", "主答"),
                    ("record", "照合ID"),
                    ("value", "値"),
                    ("unit", "単位"),
                    ("graph", "グラフ"),
                    ("calculation", "計算"),
                    ("magnitude", "桁"),
                    ("abstain", "判断保留"),
                    ("syntax", "構文"),
                    ("damped", "減衰"),
                    ("unmapped", "未分類"),
                )
            ),
            (
                f"  学習窓 {t['windows']}  前文省略 {t['omitted_examples']}例  項目分割失敗 {t['field_fallback']}例  "
                f"勾配クリップ {t['clipped']}/{t['updates']}更新  勾配推定 {t['gradient_probes']}回  メモリ再試行 {t['oom_retried']}回"
            ),
            (
                f"  {t['distinct_roles']}役割 / 実重み {t['unique_models']}種類  更新差の中央値/95%点  "
                f"発行→受付 {percentile('issue_to_accept')}  受付時 {percentile('accept_lag')}  完了時 {percentile('completion_lag')}  投入直前 {percentile('student_use_lag')}"
            ),
            (
                f"  秒数の中央値/95%点  生徒待ち {percentile('student_wait_s')}  推論 {percentile('student_inference_s')}  "
                f"教材発行→更新確定 {percentile('publish_to_use_s')}  学習 {percentile('train_seconds')}"
            ),
        ]
    )
    if counts.get("turn_status"):
        known = sum(counts["turn_status"].values())
        result.extend(
            [
                (
                    f"  思考の採否  記録 {known}/{t['examples']}例  収録候補 {t['turn_candidates']}/{t['candidate_status_known']}例  "
                    f"実学習/ID不一致/正答のみ {joined('turn_status', 'trained invalid_ids answer_only')}例  "
                    f"思考 {t['thinking_tokens']}トークン"
                ),
                (
                    f"  思考の実学習元  生徒/技能別/過去/総合/解説/修正/不明 {joined('turn_source', 'student specialist historical general teaching revision unknown')}例  "
                    f"確認した根拠数の中央値/95%点 {percentile('trace_evidence')}"
                ),
                (
                    f"  思考の除外  根拠なし/矛盾/未正解/系列なし/推論設定/候補不使用 "
                    f"{joined('trace_rejection', 'unsupported contradiction unverified missing_turn effort not_used')}例  "
                    f"構造のみの救済 {t['structure_recoveries']}例"
                ),
            ]
        )
    if t["visible_steps"]:
        result.append(f"  可視情報の検証済み途中判断 {t['visible_steps']}例")
    if counts.get("paired_views"):
        result.append(
            f"  同一パネルの複合/予測単独/構造単独 {joined('paired_views', 'full prediction structure')}例"
            + (
                f"  旧方式の逆順 {counts['paired_views']['reverse']}例"
                if counts["paired_views"].get("reverse")
                else ""
            )
        )
    if any(k.startswith("numeric_distance_") for k in t):
        result.append(
            f"  数値距離損失を適用 {t['numeric_distance_examples']}例  "
            f"未適用（トークン化/入力長/区間不足/位置特定不可/メモリ不足） "
            f"{t['numeric_distance_unsupported_tokenizer']}/{t['numeric_distance_prompt_overflow']}/"
            f"{t['numeric_distance_insufficient_centers']}/{t['numeric_distance_unmapped']}/"
            f"{t['numeric_distance_oom_fallback']}例"
        )
        if counts.get("numeric_by_topic"):
            result.append(
                f"  訓練用補助層の推定/閾値/順位/候補選択 {joined('numeric_by_topic', 'estimation classification ordering subset')}例"
            )
    if t["gradient_audits"]:
        ratio = ""
        if stats.get("exact_gradient/reasoning_to_answer_ratio", {}).get("n"):
            ratio = "  推論/回答勾配比 " + percentile(
                "exact_gradient/reasoning_to_answer_ratio", ".3f"
            )
        result.append(
            f"  全座標の勾配測定 {t['gradient_audits']}回  "
            f"クリップ前後のノルム（中央値/95%点） {percentile('exact_gradient/norm')}  "
            f"{percentile('exact_gradient/post_clip_norm')}{ratio}"
        )
    if (
        t["cot_conditioned_examples"]
        or t["reference_damped_examples"]
        or t["foundation_drills"]
        or t["training_failed"]
    ):
        result.append(
            f"  CoT条件付きAnswer CE {t['cot_conditioned_examples']}例  "
            f"参照CE減衰 {t['reference_damped_examples']}例  "
            f"訓練未達 {t['training_failed']}例  基礎ドリル {t['foundation_drills']}例"
        )
    if counts.get("stage"):
        for family, label, levels in (
            ("prediction", "予測", 9 if t["native_stages"] else 6),
            ("ranking", "順位・候補", 9 if t["native_stages"] else 6),
            ("structure", "構造", 6 if t["native_stages"] else 5),
        ):
            keys = [f"independent/{family}/{level}" for level in range(levels)]
            if any(counts["stage"].get(k) for k in keys):
                result.append(
                    f"  {label}の独立教材（段階0〜{levels - 1}） {joined('stage', ' '.join(keys))}例"
                )
        for family, label in (("prediction", "数値"), ("structure", "構造")):
            keys = [f"{family}/{level}" for level in range(6)]
            if any(counts["stage"].get(k) for k in keys):
                weights = "/".join(
                    f"{100 * counts.get('stage_aux_weight', {}).get(k, 0) / t['updates']:.2f}"
                    for k in keys
                )
                result.append(
                    f"  {label}の段階別投入（0〜4/統合） {joined('stage', ' '.join(keys))}例  "
                    f"全更新中の副問の実効配分 {weights}%"
                )
    if counts.get("issued_generation") or stats.get("issue_to_use", {}).get("n"):
        known = sum(counts.get("issued_generation", {}).values())
        prior = f"{t['prior_generation']}/{known}例" if known else "未測定"
        result.append(
            f"  過去世代の出題から投入 {prior}  出題→投入の中央値/95%点  "
            f"世代差 {percentile('generation_lag')}  更新差 {percentile('issue_to_use')}"
        )
    if "parameter_delta_l2" in stats or "optimizer_and_check_s" in stats:
        windows = (
            f"長窓適用 {t['long_window_examples']}例  通常窓に戻した更新 {t['long_window_fallback']}/{t['long_window_requested']}"
            if t["long_window_requested"]
            else "長窓指定なし"
        )
        result.append(
            f"  更新の中央値/95%点  確定間隔（秒） {percentile('commit_interval_s')}  "
            f"準備・逆伝播（秒） {percentile('prepare_and_backward_s', '.4g')}  "
            f"最適化・確認（秒） {percentile('optimizer_and_check_s', '.4g')}  "
            f"保存（秒） {percentile('serialize_checkpoint_s', '.4g')}  "
            f"重み変化のL2ノルム {percentile('parameter_delta_l2', '.4g')}  "
            f"学習率 {percentile('lr', '.4g')}  {windows}"
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="継続学習の出題・投入・損失を世代別に集計"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--generation", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    current = json.loads((args.root / "state/current.json").read_text(encoding="utf-8"))
    result = snapshot(args.root, current, args.generation)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        print("\n".join(lines(result)) or "対象世代の学習内訳は未記録です")


if __name__ == "__main__":
    main()
