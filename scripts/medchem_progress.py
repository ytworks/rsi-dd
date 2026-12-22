"""Read a MedChem run from the host without Docker, GPUs or a writable lock."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import gmtime, strftime

# MedChem-Local enforces exactly six generations in common.config().
GENERATIONS = 6


def _read(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return None


def _phase(span, pending, calibrated):
    """Budget spans can contain several operations. Never guess a substage."""
    stage = span["stage"]
    gen = span["gen"]
    if span.get("operation"):
        return f"G{gen} {span['operation']}"
    if stage == "setup":
        return "起動・再接続" if calibrated else "起動・校正"
    if stage == "final":
        return "独立最終評価"
    if stage == "gate":
        if gen != pending.get("gen") or "weak" not in pending:
            return f"G{gen} 出題配分の評価（steer）"
        return f"G{gen} 昇格評価（gate）"
    if stage == "meta":
        return f"G{gen} META " + ("試行学習" if span["cards"] == 1 else "戦略比較")
    opsd = pending.get("strategy", {}).get("opsd")
    if stage == "train":
        return f"G{gen} " + ("SFT または OPSD" if opsd else "SFT")
    if stage == "generation":
        return f"G{gen} 出題・解答収集／候補の読み込み"
    return stage


def _score(stats):
    if stats is None:
        return None
    score = {k: stats.get(k) for k in ("exact", "credit", "items", "responses")}
    if "truncated" in stats:
        score["truncated"] = stats["truncated"]
    return score


def snapshot(root, run="main"):
    path = Path(root) / "runs" / run
    # Writes are atomic per file. Retry if state moved during the budget read.
    for _ in range(3):
        state = _read(path / "state.json")
        book = _read(path / "cost.json")
        if state == _read(path / "state.json"):
            break
    else:
        raise ValueError("世代の記録を更新中です。再度読み込んでください")
    if state is None and book is None:
        raise FileNotFoundError(f"実行記録がありません  {path}")
    state = state or {}
    generations = state.get("generations", [])
    pending = state.get("pending", {})
    active = (book or {}).get("active")
    cal = state.get("calibration")
    final = state.get("final")
    failure = state.get("failure")
    if final:
        status = "finished"
    elif failure:
        status = "failed"
    elif not state:
        status = "budget_only"
    elif active:
        status = "recorded"
    else:
        status = "incomplete"

    names = {"M0": "M0"}
    previous = {}
    rows = []
    for job in generations + ([pending] if pending else []):
        gen = job["gen"]
        if job.get("built"):
            names[job["built"]] = f"G{gen}"
        gate = job.get("gate")
        if not gate:
            continue
        stats, models = gate["stats"], gate["models"]
        parent = job["parent"]
        # The current generation's comparator is best, not necessarily parent.
        # A retained (unpromoted) candidate can still parent the next update.
        parent_gen, parent_stats = previous.get(parent, (None, None))
        for label in ("M0", "best"):
            if parent == models[label]:
                parent_gen, parent_stats = gen, stats[label]
                break
        previous[job["built"]] = (gen, stats["candidate"])
        rows.append(
            {
                "gen": gen,
                "completed": job is not pending,
                "parent": names.get(parent, parent[:8]),
                "parent_gate": parent_gen,
                "parent_score": _score(parent_stats),
                "M0": _score(stats["M0"]),
                "candidate": _score(stats["candidate"]),
                "best_before": names.get(models["best"], models["best"][:8]),
                "best_score_before": _score(stats["best"]),
                "decision": gate["decision"],
                "reverted_to": names.get(job.get("reverted_to")),
                "meta": job.get("meta", {}).get("status"),
            }
        )

    return {
        "run": run,
        "benchmark": state.get("benchmark"),
        "status": status,
        "failure": failure,
        "completed": len(generations),
        "total": GENERATIONS,
        "current": names.get(state.get("current")),
        "best": names.get(state.get("best")),
        "rollbacks": len(state.get("rollbacks", [])),
        "pending": {
            "gen": pending["gen"],
            "n": pending["n"],
            "parent": names.get(pending["parent"]),
            "built": "built" in pending,
            "evaluated": "gate" in pending,
        }
        if pending
        else None,
        "active": active,
        "phase": _phase(active, pending, cal) if active else None,
        "settled_gpu_hours": sum(book["spent"].values()) / 3600 if book else None,
        "calibration": {
            label: _score(cal.get(label)) for label in ("M0", "after_reload")
        }
        if cal
        else None,
        "gates": rows,
        "final": {
            "role": final["role"],
            "conclusion": final["conclusion"],
            "stats": {k: _score(v) for k, v in final["stats"].items()},
        }
        if final
        else None,
    }


def _display(s):
    return "       —       " if not s else f"{s['exact']:6.2%} / {s['credit']:.4f}"


def render(report):
    status = {
        "finished": "最終評価完了",
        "failed": "失敗を記録",
        "budget_only": "予算台帳のみ。学習開始は未確認",
        "recorded": "工程の記録あり。稼働は未確認",
        "incomplete": "未完了。工程の切替中または停止中",
    }[report["status"]]
    lines = [
        f"{report['benchmark'] or 'MedChem'}  {report['run']}  {status}",
        (
            f"完了 {report['completed']} / {report['total']} 世代   現在の重み {report['current'] or '—'}"
            f"   採用済み最良 {report['best'] or '—'}   手動復帰 {report['rollbacks']} 回"
        ),
    ]
    if report["failure"]:
        fail = report["failure"]
        lines.append(f"{fail['error']}  {fail['message']}")
    if report["active"]:
        span = report["active"]
        when = strftime(
            "%Y-%m-%d %H:%M:%S UTC", gmtime(span.get("operation_start", span["start"]))
        )
        lines.append(
            f"台帳上の工程  {report['phase']}   GPU {span['cards']} 枚   "
            f"開始 {when}（強制停止後も記録は残ります）"
        )
    if report["pending"]:
        p = report["pending"]
        saved = (
            "昇格評価済み"
            if p["evaluated"]
            else "候補保存済み"
            if p["built"]
            else "候補未記録"
        )
        lines.append(
            f"未完了 G{p['gen']} / {report['total']}   親 {p['parent']}   出題予定 {p['n']} 問   {saved}"
        )
    if report["settled_gpu_hours"] is not None:
        lines.append(f"精算済み {report['settled_gpu_hours']:.2f} GPU 時間")
    else:
        lines.append("予算台帳がありません")
    if report["calibration"] or report["gates"] or report["final"]:
        lines.append("各欄は回答単位の完全正解率 / 平均点（満点 1）")
    if report["calibration"]:
        cal = report["calibration"]
        lines.append(
            f"校正 train_dev   M0 {_display(cal['M0'])}"
            f"   再読込後 {_display(cal['after_reload'])}"
        )
    if report["gates"]:
        lines += [
            "",
            "昇格評価 gate   親の @G は過去の評価を参照した世代",
            "世代    M0                学習元の親              候補              候補打切率   判定",
        ]
    for row in report["gates"]:
        parent = row["parent"]
        if row["parent_gate"] and row["parent_gate"] != row["gen"]:
            parent += f"@G{row['parent_gate']}"
        result = {
            "promote": "昇格",
            "retain": f"最良 {row['best_before']} を維持",
            "insufficient_evidence": "判定材料不足",
        }[row["decision"]]
        if row["best_before"] not in ("M0", row["parent"]):
            result += (
                f"（比較先 {row['best_before']} {_display(row['best_score_before'])}）"
            )
        if row["reverted_to"]:
            result += f"、{row['reverted_to']} に復帰"
        if not row["completed"]:
            result += "（世代未完了）"
        if row["meta"] == "incomplete":
            result += "（META 未完了）"
        truncated = row["candidate"].get("truncated")
        rate = "—" if truncated is None else f"{truncated:.2%}"
        lines.append(
            f"G{row['gen']}/{report['total']}    {_display(row['M0'])}   {parent:<6} {_display(row['parent_score'])}"
            f"   {_display(row['candidate'])}   {rate:>8}     {result}"
        )
    if report["final"]:
        final = report["final"]
        conclusion = {
            "improvement_confirmed": "改善を確認",
            "not_confirmed": "改善は未確認",
            "insufficient_evidence": "判定材料不足",
        }[final["conclusion"]]
        lines.append(f"\n独立最終評価 {final['role']}   {conclusion}")
        for model, s in final["stats"].items():
            lines.append(f"{model:<8} {_display(s)}   {s['responses']} 回答")
    return "\n".join(lines)


def main(argv=None):
    default = Path(os.environ.get("RSI_DATA_ROOT", "/mnt/nvme/rsi-dd")) / "medchem"
    parser = argparse.ArgumentParser(
        description="MedChem の進捗を保存済みの台帳から表示します"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=os.environ.get("RSI_MEDCHEM_ROOT", default),
        help="runs の親ディレクトリ",
    )
    parser.add_argument("--run", choices=("main", "control"), default="main")
    parser.add_argument("--json", action="store_true", help="集計を JSON で出力")
    args = parser.parse_args(argv)
    try:
        record = snapshot(args.root, args.run)
        print(json.dumps(record, ensure_ascii=False) if args.json else render(record))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"進捗を読み取れません  {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
