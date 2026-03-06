#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import subprocess
import shutil
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_STRATEGIES = ["engine_1", "engine_2", "engine_3", "engine_4", "engine_5", "orchestrator"]
ALLOWED_STRATEGIES = set(DEFAULT_STRATEGIES)
ALLOWED_STEPS = {"optimize", "wfo", "backtest"}


def run_cmd(cmd: list):
    print("\n" + "=" * 100)
    print("RUN:", " ".join(cmd))
    print("=" * 100)
    p = subprocess.run(cmd, text=True)
    return p.returncode


def safe_load_json(path: Path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def extract_summary_for_strategy(strategy: str):
    base = Path("results") / strategy
    best_params = safe_load_json(base / "best_params.json")
    wfo = safe_load_json(base / "walk_forward_result.json")
    bt = safe_load_json(base / "backtest_result.json")

    return {
        "strategy": strategy,
        "best_metric_insample": best_params.get("best_metric_insample"),
        "consistency_adjusted_score": best_params.get("consistency_adjusted_score"),
        "wfo_n_folds": wfo.get("n_folds"),
        "wfo_total_return": (wfo.get("overall_oos_metrics", {}) or {}).get("total_return"),
        "wfo_sharpe": (wfo.get("overall_oos_metrics", {}) or {}).get("sharpe"),
        "wfo_max_drawdown": (wfo.get("overall_oos_metrics", {}) or {}).get("max_drawdown"),
        "final_capital": wfo.get("final_capital"),
        "bt_total_return": (bt.get("metrics", {}) or {}).get("total_return"),
        "bt_sharpe": (bt.get("metrics", {}) or {}).get("sharpe"),
        "bt_max_drawdown": (bt.get("metrics", {}) or {}).get("max_drawdown"),
        "best_params_file": str(base / "best_params.json"),
        "wfo_file": str(base / "walk_forward_result.json"),
        "backtest_result_file": str(base / "backtest_result.json"),
        "backtest_equity_file": str(base / "backtest_equity.csv"),
        "backtest_trades_file": str(base / "backtest_trades.csv"),
        "best_params": best_params.get("best_params"),
    }


def save_summary(rows):
    summary_dir = Path("results/summary")
    summary_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = summary_dir / f"run_summary_{ts}.json"
    csv_path = summary_dir / f"run_summary_{ts}.csv"

    payload = {"generated_at": datetime.now().isoformat(), "rows": rows}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    headers = list(rows[0].keys()) if rows else []
    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for r in rows:
            vals = []
            for h in headers:
                v = r.get(h, "")
                if isinstance(v, dict):
                    v = json.dumps(v, ensure_ascii=False)
                s = str(v).replace('"', '""')
                vals.append(f'"{s}"')
            f.write(",".join(vals) + "\n")

    (summary_dir / "run_summary_latest.json").write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
    (summary_dir / "run_summary_latest.csv").write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"✅ Summary: {json_path}")
    print(f"✅ Summary: {csv_path}")


def parse_strategies(raw: str):
    raw = (raw or "").strip().lower()
    if raw == "all":
        return DEFAULT_STRATEGIES.copy()
    items = [x.strip().lower() for x in raw.split(",") if x.strip()]
    if not items:
        return DEFAULT_STRATEGIES.copy()
    invalid = [x for x in items if x not in ALLOWED_STRATEGIES]
    if invalid:
        raise ValueError(f"不支援策略: {invalid} | 可用: {sorted(ALLOWED_STRATEGIES)}")
    return items


def parse_steps(raw: str):
    items = [x.strip().lower() for x in (raw or "").split(",") if x.strip()]
    if not items:
        return ["optimize", "wfo", "backtest"]
    invalid = [x for x in items if x not in ALLOWED_STEPS]
    if invalid:
        raise ValueError(f"不支援 steps: {invalid} | 可用: {sorted(ALLOWED_STEPS)}")
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", type=str, default="all")
    parser.add_argument("--steps", type=str, default="optimize,wfo,backtest",
                        help="可選: optimize,wfo,backtest（逗號分隔）")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default="2024-12-31")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="執行前清除每個 strategy 的舊結果資料夾")

    parser.add_argument("--wfo-train-months", type=int, default=36)
    parser.add_argument("--wfo-test-months", type=int, default=6)
    parser.add_argument("--wfo-step-months", type=int, default=6)

    args = parser.parse_args()

    strategies = parse_strategies(args.strategies)
    steps = parse_steps(args.steps)

    print(f"🎯 本次策略: {strategies}")
    print(f"🧪 執行步驟: {steps}")

    if args.clean:
        for s in strategies:
            p = Path("results") / s
            if p.exists():
                shutil.rmtree(p)
                print(f"🧹 cleaned: {p}")

    fail_map = {s: [] for s in strategies}

    for s in strategies:
        for step in steps:
            cmd = [
                "python", "scripts/run_experiment.py",
                "--mode", step,
                "--strategy", s,
                "--start", args.start,
                "--end", args.end,
                "--seed", str(args.seed),
            ]
            if step == "wfo":
                cmd.extend([
                    "--wfo-train-months", str(args.wfo_train_months),
                    "--wfo-test-months", str(args.wfo_test_months),
                    "--wfo-step-months", str(args.wfo_step_months),
                ])
            if step == "backtest":
                cmd.append("--use-best-params")

            rc = run_cmd(cmd)
            if rc != 0:
                fail_map[s].append(step)
                break  # 此策略後續步驟跳過

    rows = [extract_summary_for_strategy(s) for s in strategies]
    save_summary(rows)

    print("\n📌 失敗摘要")
    any_fail = False
    for s in strategies:
        if fail_map[s]:
            any_fail = True
            print(f" - {s}: failed = {fail_map[s]}")
    if not any_fail:
        print(" - 全部完成 ✅")


if __name__ == "__main__":
    main()