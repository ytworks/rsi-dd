"""Read-only training diagnostics. Never reads an evaluation split or a target.

python -m scripts.continuous_audit --root PATH [--generation N] [--json]
"""

import argparse
import json
import math
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from statistics import fmean, median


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
    for replica in range(5):
        path = root / "incoming" / str(replica) / f"attempts-{generation:09}.jsonl"
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as src:
            for line in src:
                try:
                    event = json.loads(line)
                    marker = (event["op"], event["source"], event["seed"])
                    if marker in seen:
                        errors["duplicate_attempt"] += 1
                        continue
                    if not isinstance(event["stats"], dict) or not isinstance(
                        event["calls"], list
                    ):
                        raise TypeError("invalid attempt")
                    seen.add(marker)
                except (ValueError, KeyError, TypeError):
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
        totals["clipped"] += int(metrics.get("clipped", False))
        totals["oom_retried"] += int(metrics.get("oom_retry_index") is not None)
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
            if item.get("recovery"):
                counts["recovery"][item["recovery"]] += 1
            if item.get("trigger"):
                counts["triggers"][item["trigger"]] += 1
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
            elif topic in ("ordering", "subset"):
                counts["visible"][topic] += 1
            for tag in ("graph_aux", "numeric_aux"):
                totals[tag] += int(bool(item.get(tag)))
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
            ):
                counts["pair_hits"][result] += stats.get("blind_" + result, 0)
                counts["pair_hits_by_topic"][actual + "/" + result] += stats.get(
                    "blind_" + result, 0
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
        student = item.get("student")
        if not student and item.get("role") == "student":
            student = item.get("teacher_key")
        difference("student_use_lag", step - 1, step_of(student))
        if event:
            totals["joined"] += 1
            difference("completion_to_use", step, event.get("completed"))
            difference("issue_to_use", step, event.get("issued"))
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
        with closing(
            sqlite3.connect(
                ledger.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.05
            )
        ) as db:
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

    def percentile(key):
        data = stats.get(key, {})
        if not data.get("n"):
            return "未測定"
        return f"{data['median']:.2f}/{data['p95']:.2f}（{data['n']}件）"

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
                    ("magnitude", "桁"),
                    ("abstain", "判断保留"),
                    ("syntax", "構文"),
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
