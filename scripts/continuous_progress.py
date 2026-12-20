"""Read-only host status for the continuous MedChem services. Standard library only."""

import argparse
import json
import re
import shutil
import stat
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _score(root, g, key):
    """Only attribute a completed assessment to the exact committed model."""
    report = root / "reports" / "continuous" / f"gate-{g:09d}.json"
    done = _read(report)
    pending = _read(report.with_suffix(".progress"))
    if done and done.get("key") == key:
        return {"status": "scored", **done}
    if done or pending.get("key", key) != key:
        return {"status": "mismatch"}
    if pending:
        return pending
    return {"status": "pending"}


def _replicas(root):
    replicas = []
    for path in sorted((root / "incoming").glob("[0-4]")):
        counter = _read(path / "counter.json")
        batch = _read(path / "progress.json")
        latest = _read(path / "last.json")
        if not (counter or latest or batch):
            continue
        replicas.append(
            {
                "gpu": int(path.name),
                "queued": sum(1 for _ in (path / "ready").glob("*.json")),
                "counter": counter,
                "batch": batch,
                "latest": latest,
            }
        )
    return replicas


def _checkpoint_bytes(directory, key):
    """Measure one committed step, without opening weights or scanning older steps."""
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key):
        return None
    folder = directory / key
    try:
        if folder.is_symlink() or not (folder / "optimizer.pt").is_file():
            return None
        seen = set()
        size = optimizer = 0
        for path in folder.rglob("*"):
            if any(p.startswith(".") for p in path.relative_to(folder).parts):
                continue  # temporary serving exports
            info = path.lstat()
            inode = (info.st_dev, info.st_ino)
            if not stat.S_ISREG(info.st_mode) or inode in seen:
                continue
            seen.add(inode)
            allocated = (
                info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size
            )
            size += allocated
            if path == folder / "optimizer.pt":
                optimizer = allocated
        return (size, optimizer) if size else None
    except OSError:
        return None


def _storage(root, command, current, served, gates):
    directory = root / "ckpt"
    try:
        free = shutil.disk_usage(directory if directory.exists() else root).free
    except OSError:
        free = None
    # Use up to three recent complete generation intervals. Never count a
    # previous invocation's downtime or assume identical steps per generation.
    requested = command.get("requested", 0)
    samples = [
        row["training"]
        for row in gates[-4:]
        if row["training"].get("updated", -1) >= requested
    ]
    if len(samples) < 2:
        if current.get("created", -1) >= requested:
            samples.insert(0, {"step": 0, "updated": current["created"]})
        if len(samples) < 2 and current.get("updated", -1) >= requested:
            samples.append(current)
    steps = elapsed = 0
    if len(samples) >= 2:
        steps = samples[-1]["step"] - samples[0]["step"]
        elapsed = samples[-1]["updated"] - samples[0]["updated"]
    # The most recent training checkpoint may still be awaiting its vLLM
    # export. Prefer the latest published step including that extra copy.
    keys = []
    if 0 < served.get("step", 0) <= current.get("step", 0):
        keys.append(served.get("key"))
    keys.append(current.get("latest"))
    keys.extend(row["training"].get("key") for row in reversed(gates[-2:]))
    size = sample_key = None
    optimizer = 0
    for key in keys:
        sample = _checkpoint_bytes(directory, key)
        if sample:
            size, optimizer = sample
            sample_key = key
            break
    rate = days = None
    if steps > 0 and elapsed > 0 and size:
        # AdamW is retained at generation boundaries and rolls over at the tip.
        # Count all exports for a conservative, pre-reclamation estimate.
        boundaries = sum(bool(s.get("key")) for s in samples[1:])
        retained = (size - optimizer) * steps + optimizer * boundaries
        rate = (retained or size * steps) * 86400 / elapsed / 2**30
        if free is not None:
            days = free / 2**30 / rate
    pressure = "unknown"
    if free is not None:
        pressure = "normal"
        if free < 10 * 2**30 or (days is not None and days < 1):
            pressure = "critical"
        elif free < 50 * 2**30 or (days is not None and days < 3):
            pressure = "warning"
    return {
        "free_gib": round(free / 2**30, 1) if free is not None else None,
        "checkpoint_key": sample_key,
        "bytes_per_checkpoint": size,
        "sample_steps": steps,
        "elapsed_s": elapsed,
        "gib_per_day": rate,
        "days_remaining": days,
        "pressure": pressure,
    }


def snapshot(root, now=None):
    root = Path(root)
    now = time.time() if now is None else now
    state = root / "state"
    command = _read(state / "command.json")
    current = _read(state / "current.json")
    status = _read(state / "status.json")
    supervisor = _read(root / "supervisor.json")
    if supervisor.get("epoch") != command.get("epoch"):
        supervisor = {}
    pulse = _read(state / "heartbeat.json").get("time")
    age = round(now - pulse) if pulse else None
    target = current.get("target")
    completed = current.get("completed", 0)
    stage = status.get("stage", "starting")
    stopped = (state / "stop").exists()
    if status.get("time", 0) < command.get("requested", 0) and not stopped:
        # Prior process may still have a fresh heartbeat during manual restart.
        health = "starting"
        stage = "starting"
    elif stage == "stopped":
        health = "stopped" if stopped or status.get("manual") else "finished"
    elif stopped and supervisor.get("stopped"):
        health = "stopped"
    elif stopped:
        health = "stopping" if age is not None and age <= 60 else "stop_requested"
    elif stage == "recovering":
        health = "recovering"
    elif age is None:
        health = "starting" if command else "unknown"
    elif age > 60:
        health = "stale"
    else:
        health = "running"
    gates = []
    contiguous = 0
    best = None
    suite = None
    for g in range(completed + 1):
        record = (
            _read(state / "generations" / f"{g:09d}.json")
            if g
            else {"key": "M0", "step": 0}
        )
        score = _score(root, g, record.get("key"))
        steer = _read(root / "reports" / "steer" / f"steer-{g:09d}.json")
        gates.append(
            {
                "generation": g,
                "training": record,
                "evaluation": score,
                "steer": steer.get("stats")
                if steer.get("key") == record.get("key")
                else None,
            }
        )
        if score["status"] == "scored":
            if g == contiguous + 1:
                contiguous = g
            if suite is None:
                suite = score.get("suite_id")
            if score.get("suite_id") == suite:
                credit = score["stats"]["credit"]
                if best is None or credit > best["credit"]:
                    best = {"generation": g, "credit": credit, "key": score["key"]}
    finals = []
    evaluating = []
    for role in ("steer", "sealed", "l2_holdout"):
        for path in sorted(
            (root / "reports" / "continuous").glob(role + "-*.progress")
        ):
            item = _read(path)
            if item:
                evaluating.append({**item, "role": role})
    for role in ("sealed", "l2_holdout"):
        for path in sorted((root / "reports" / "continuous").glob(role + "-*.json")):
            report = _read(path)
            if report:
                finals.append(report)
    replicas = _replicas(root)
    costs = Counter()
    totals = Counter()
    for replica in replicas:
        counter = replica["counter"]
        for k in ("calls", "tokens", "gpu_seconds"):
            costs[k] += counter.get(k, 0)
        totals.update(counter.get("counts", {}))
    active_gen = completed + 1 if current.get("within") or target != completed else None
    served = _read(root / "serve" / "latest.json")
    storage = _storage(root, command, current, served, gates)
    return {
        "time": now,
        "health": health,
        "stage": stage,
        "heartbeat_age_s": age,
        "stop_requested": stopped,
        "status": status,
        "supervisor": supervisor,
        "step": current.get("step", 0),
        "completed": completed,
        "target": target,
        "generation": active_gen,
        "within": current.get("within", 0),
        "limit": current.get("limit"),
        "latest": current.get("latest", "M0"),
        "updated": current.get("updated"),
        "counts": current.get("counts", {}),
        "totals": current.get("totals", {}),
        "train_gpu_seconds": current.get("gpu_seconds", 0),
        "metrics": current.get("metrics", {}),
        "recipe": current.get("recipe", {}),
        "last_trial": current.get("last_trial", 0),
        "served": served,
        "serve_error": _read(root / "serve" / "error.json"),
        "replicas": replicas,
        "rollout_cost": dict(costs),
        "rollout_counts": dict(totals),
        "queued": sum(r["queued"] for r in replicas),
        "gates": gates,
        "eval_lag": completed - contiguous,
        "best": best,
        "finals": finals,
        "evaluating": evaluating,
        "meta": {
            k: _read(root / "meta" / (k + ".json"))
            for k in ("request", "progress", "decision")
        },
        "free_gib": storage["free_gib"],
        "storage": storage,
    }


def _name(g):
    return f"G{g}" if g else "M0"


def _when(stamp):
    if not stamp:
        return "記録なし"
    return datetime.fromtimestamp(stamp, timezone(timedelta(hours=9))).strftime(
        "%m/%d %H:%M:%S JST"
    )


def _credit(credit):
    return f"{credit * 100:.2f}" if credit is not None else "—"


def _percent(rate):
    return f"{rate:.2%}" if rate is not None else "—"


def _storage_line(storage):
    free = storage["free_gib"]
    rate = storage["gib_per_day"]
    days = storage["days_remaining"]
    label = {
        "normal": "保存先",
        "unknown": "保存先",
        "warning": "容量注意",
        "critical": "容量逼迫",
    }[storage["pressure"]]
    available = f"{free:,.1f} GiB" if free is not None else "未確認"
    pace = f"約 {rate:,.1f} GiB/日" if rate is not None else "計測待ち"
    remaining = f"約 {days:,.2f} 日" if days is not None else "未算出"
    return f"{label}  空き {available}  チェックポイント増加 {pace}  同じペースで残り {remaining}（配信コピー回収前、ログ等を除く）"


def _difference(comparison):
    if not comparison:
        return "—"
    return f"{100 * comparison['delta']:+.2f}"


def _counts(c):
    return "  ".join(
        f"{label} {c.get(key, 0)}"
        for key, label in (
            ("reference", "実測正解"),
            ("self", "自己解答"),
            ("proposal", "出題"),
            ("revision", "修正"),
            ("review", "復習"),
        )
    )


def _evaluation(row):
    ev = row["evaluation"]
    g = row["generation"]
    label = _name(g)
    state = ev["status"]
    if state == "scored":
        stats = ev["stats"]
        n = stats["responses"]
        return (
            f"{label:<6} {_credit(stats['credit']):>6}   {_percent(stats['exact']):>7} "
            f"({round(n * stats['exact'])}/{n})  "
            f"{_difference(ev.get('delta') if g else None):>6}  {_difference(ev.get('vs_previous')):>6}  "
            f"{_credit(stats.get('blind_credit')):>6}  {_percent(stats.get('truncated')):>7}"
        )
    name = {
        "pending": "評価待ち",
        "mismatch": "重みID不一致",
        "retry": "再試行待ち",
        "measuring": "評価中",
    }.get(state, state)
    counts = f"  {ev['completed']}/{ev['total']} 回答" if "completed" in ev else ""
    target = " M0の比較基準を測定中" if g and ev.get("model") == "M0" else ""
    failure = (
        f"  {ev.get('reason', '')}  再試行 {ev.get('attempts', 0)} 回"
        if state == "retry"
        else ""
    )
    return f"{label:<6} 未測定  {name}{counts}{target}{failure}"


def _meta(meta):
    names = {
        "preparing": "準備",
        "proposal": "戦略の提案",
        "loading_parent": "親の重みを読込",
        "training": "試験学習",
        "screening": "候補選択",
        "confirmation": "再比較",
        "adopted": "採用",
        "unchanged": "現状維持",
        "incomplete": "未完了",
        "incumbent": "現行",
        "proposed": "モデル提案",
        "random": "無作為",
        "proposal_has_no_effect": "訓練例と学習率に差がない",
    }
    decision = meta["decision"]
    lines = []
    for k, title in (("request", "依頼"), ("progress", "試験"), ("decision", "判定")):
        item = meta[k]
        if (
            not item
            or k != "decision"
            and item.get("generation", 0) <= decision.get("generation", -1)
        ):
            continue
        parts = [f"戦略比較・{title}", f"G{item.get('generation', '—')}"]
        for key in ("stage", "status", "arm", "reason"):
            value = item.get(key)
            if value:
                parts.append(names.get(value, value))
        if item.get("seed") is not None:
            parts.append(f"シード {item['seed']}")
        if "step" in item:
            parts.append(f"{item['step']} 更新目")
        if item.get("comparison"):
            parts.append(f"現行との差 {_difference(item['comparison'])} 点")
        if "gpu_seconds" in item:
            parts.append(f"{item['gpu_seconds'] / 3600:.3f} GPU時")
        lines.append("  ".join(parts))
    return lines or ["戦略比較  まだ試験記録なし"]


def render(s, brief=False):
    health = {
        "running": "稼働中",
        "stopped": "手動停止",
        "finished": "指定世代まで完了",
        "stopping": "停止処理中",
        "stop_requested": "停止要求あり・稼働未確認",
        "recovering": "障害を記録・復旧待ち",
        "starting": "起動待ち",
        "stale": "生存通知が途絶・稼働未確認",
        "unknown": "実行記録なし",
    }[s["health"]]
    stage = {
        "starting": "起動準備",
        "loading": "モデル読込と最初の教材準備",
        "training": "重み更新",
        "committed": "更新保存済み",
        "replacing": "不正な教材を交換",
        "recovering": "復旧待ち",
        "stopped": "停止",
    }.get(s["stage"], s["stage"])
    g = s["generation"]
    location = (
        f"G{g}  確定 {s['within']}/{s['limit'] or '—'} 更新"
        if g
        else f"G{s['completed']} 完了"
    )
    target = f"G{s['target']} まで" if s["target"] is not None else "世代上限なし"
    pulse = (
        f"{s['heartbeat_age_s']} 秒前" if s["heartbeat_age_s"] is not None else "未確認"
    )
    lines = [
        f"MedChem-Local-v3  {health}  {target}",
        f"本学習  {location}  完了 {s['completed']} 世代  累積 {s['step']} 更新",
        f"直近の工程  {stage}  最終更新 {_when(s['updated'])}  生存通知 {pulse}",
        _storage_line(s["storage"]),
    ]
    if s["health"] == "running" and s["limit"] and g:
        lines.append(
            f"次の確定  G{g} の {s['within'] + 1} 回目  世代完了まで残り {s['limit'] - s['within']} 更新"
        )
    supervisor = s["supervisor"]
    if supervisor.get("services") and s["time"] - supervisor["time"] < 45:
        names = set(supervisor["services"])
        cards = [i for i in range(7) if f"vllm{i}" in names]
        if "shadow" in names:
            cards.append(4)
        if "train" in names:
            cards.append(7)
        lines.append(
            f"GPU担当コンテナ  起動済み {len(set(cards))}/8 台  監視記録 {_when(supervisor['time'])}"
        )
    if s["status"].get("error"):
        lines.append(f"障害  {s['status']['error']}  {s['status'].get('message', '')}")
    if s["step"]:
        latest = s["latest"][:10]
        served = s["served"].get("key", "M0")[:10]
        lines.append(
            f"最新の重み {latest}  配信済み {served}  配信差 {s['step'] - s['served'].get('step', 0)} 更新"
        )
    if not brief:
        lines.append("学習教材の累計  " + _counts(s["totals"]))
        if s["within"]:
            lines.append(f"G{g} の教材  " + _counts(s["counts"]))
        m = s["metrics"]
        if m:
            lines.append(
                f"直近の損失 {m['loss']:.5f}  対象 {m.get('tokens', 0):,} トークン  ピーク割当 {m.get('peak_vram_gb', 0):.2f} GiB"
            )
        if s["serve_error"].get("time", 0) > s["served"].get("updated", 0):
            lines.append(f"配信の直近エラー  {s['serve_error'].get('reason', '')}")
    lines.append(
        f"自己生成  記録あり {len(s['replicas'])} 台  検証済み待機 {s['queued']} 件"
    )
    if not brief:
        c = s["rollout_counts"]
        if c:
            lines.append(
                f"処理済み {c.get('tasks', 0)} 問  初回正解 {c.get('first_correct', 0)}  再試行 {c.get('retries', 0)}  修正成功 {c.get('corrected', 0)}  未解決 {c.get('unresolved', 0)}"
            )
        for r in s["replicas"]:
            b = r["batch"]
            error = "  通信・生成エラーあり" if r["counter"].get("failure") else ""
            lines.append(
                f"  GPU {r['gpu']}  直近の処理 {b.get('completed', 0)}/{b.get('tasks', '—')} 問  初回正解 {b.get('first_correct', 0)}  検証済み {b.get('verified_count', 0)}  公開 {b.get('published', 0)}  {_when(b.get('time'))}{error}"
            )
    for item in s["evaluating"]:
        task = {
            "steer": "出題用の弱点測定",
            "sealed": "最終評価",
            "l2_holdout": "学習戦略の最終比較",
        }[item["role"]]
        name = _name(item["generation"]) if "generation" in item else "—"
        lines.append(
            f"{task}  {name}  直近 {item.get('completed', 0)}/{item.get('total', '—')} 回答  {_when(item.get('updated_at'))}"
        )
    diagnostics = [r for r in s["gates"] if r.get("steer")]
    for r in diagnostics[-1:]:
        diag = r["steer"]
        n = diag["responses"]
        lines.append(
            f"出題用の弱点診断（独立評価の対象外）  {_name(r['generation'])}  平均 {_credit(diag['credit'])} 点  完全正解 {round(n * diag['exact'])}/{n} ({_percent(diag['exact'])})"
        )
    lines.extend(
        [
            "",
            f"独立評価  連続して採点済みの世代からの遅れ {s['eval_lag']} 世代  平均点・予測点は100点満点",
            "世代   平均点   完全正解率（件数）     M0差   前代差   予測点   打切率",
        ]
    )
    scored = [r for r in s["gates"] if r["evaluation"]["status"] == "scored"]
    last = scored[-1]["generation"] if scored else None
    for row in s["gates"]:
        i = row["generation"]
        ev = row["evaluation"]
        if (
            brief
            and i not in {0, last}
            and i < s["completed"] - 1
            and ev["status"] not in {"measuring", "retry"}
        ):
            continue
        lines.append(_evaluation(row))
        if "stats" in ev and not brief:
            stats = ev["stats"]
            skills = stats.get("components", {})
            lines.append(
                "       技能別点数  "
                + "  ".join(
                    f"{title} {_credit(skills.get(name))}"
                    for name, title in (
                        ("structure", "構造"),
                        ("rationale", "根拠"),
                        ("ranking", "順位"),
                        ("prediction", "物性"),
                    )
                )
            )
            cost = stats.get("total_cost", {})
            if cost:
                lines.append(
                    f"       評価計 {cost['calls']:,} 呼出し  {cost['tokens']:,} 生成トークン  応答時間 中央値 {stats['median_s']:.1f} 秒・95%点 {stats['p95_s']:.1f} 秒"
                )
        if i and not brief:
            rec = row["training"]
            details = row["evaluation"].get("delta")
            if details:
                lines.append(
                    f"       M0差の95%区間 [{100 * details['lower']:+.2f}, {100 * details['upper']:+.2f}] 点"
                )
            if rec:
                lines.append(
                    f"       累積 {rec['step']} 更新  " + _counts(rec.get("counts", {}))
                )
    if s["best"]:
        lines.append(
            f"最高平均点  {_name(s['best']['generation'])}  {_credit(s['best']['credit'])} 点  独立最終判定は別集計"
        )
    for final in s["finals"]:
        lines.append(
            f"最終判定  {final['role']}  G{final['generation']}  {final['conclusion']}"
        )
    lines.extend(_meta(s["meta"]))
    if not brief:
        costs = s["rollout_cost"]
        lines.append(
            f"記録済み費用  学習 {s['train_gpu_seconds'] / 3600:.3f} GPU時  自己生成 {costs.get('gpu_seconds', 0) / 3600:.3f} GPU時  {costs.get('calls', 0):,} 呼出し  {costs.get('tokens', 0):,} 生成トークン"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="MedChemの継続学習状況と世代別評価を表示"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args(argv)
    result = snapshot(args.root)
    print(
        json.dumps(result, ensure_ascii=False, allow_nan=False)
        if args.json
        else render(result, args.brief)
    )


if __name__ == "__main__":
    main()
