#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import argparse
import random
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import load_config
from layers.data_hub import DataHub
from backtest.universal_backtester import UniversalBacktester, PerformanceAnalyzer, BaseStrategy
from orchestrator.orchestrator import Orchestrator

from strategies.engine_1_trend_alpha_v2 import TrendAlphaEngineV2
from strategies.engine_2_mean_reversion_v2 import MeanReversionEngineV2
from strategies.engine_3_factor_alpha_v2 import FactorAlphaEngineV2
from strategies.engine_4_carry_alpha_v2 import CarryAlphaEngineV2
from strategies.engine_5_tail_hedge_etf_v2 import DefensiveOverlayEngineV2


# ----------------------------
# Strategy adapter / factory
# ----------------------------
class OrchestratorStrategyAdapter(BaseStrategy):
    def __init__(self, orch: Orchestrator):
        super().__init__("OrchestratorAdapter")
        self.orch = orch

    def reset(self):
        self.orch.reset()

    def on_bar(self, current_date, data_dict, portfolio_value, positions, cash):
        return self.orch.on_daily(
            date=current_date,
            universe_prices=data_dict,
            portfolio_value=portfolio_value,
            positions=positions,
            cash=cash
        )


def _safe_set_params(obj, params: Dict):
    if not params:
        return

    if hasattr(obj, "set_params") and callable(getattr(obj, "set_params")):
        obj.set_params(**params)
        return

    valid = {}
    invalid = []
    for k, v in params.items():
        if hasattr(obj, k):
            valid[k] = v
        else:
            invalid.append(k)

    if invalid:
        print(f"[WARN] {obj.__class__.__name__} ignored params: {invalid}")

    for k, v in valid.items():
        setattr(obj, k, v)


def build_strategy(name: str, params: Optional[Dict] = None):
    n = name.lower()
    if n == "engine_1":
        s = TrendAlphaEngineV2()
        _safe_set_params(s, params or {})
        return s
    if n == "engine_2":
        s = MeanReversionEngineV2()
        _safe_set_params(s, params or {})
        return s
    if n == "engine_3":
        s = FactorAlphaEngineV2()
        _safe_set_params(s, params or {})
        return s
    if n == "engine_4":
        s = CarryAlphaEngineV2()
        _safe_set_params(s, params or {})
        return s
    if n == "engine_5":
        s = DefensiveOverlayEngineV2()
        _safe_set_params(s, params or {})
        return s
    if n == "orchestrator":
        orch = Orchestrator()
        # 如果 Orchestrator 本身有參數可設
        _safe_set_params(orch, params or {})
        orch.register_all_engines(
            TrendAlphaEngineV2(),
            MeanReversionEngineV2(),
            FactorAlphaEngineV2(),
            CarryAlphaEngineV2(),
            DefensiveOverlayEngineV2()
        )
        return OrchestratorStrategyAdapter(orch)
    raise ValueError(f"不支援策略: {name}")


# ----------------------------
# Backtest helpers
# ----------------------------
def run_backtest_once(strategy_name: str, prices_dict: Dict[str, pd.DataFrame], start: str, end: str, params: Optional[Dict] = None):
    strategy = build_strategy(strategy_name, params=params)
    bt = UniversalBacktester(initial_capital=100000.0, commission_pct=0.001, slippage_pct=0.001)
    equity_df = bt.run(
        strategy=strategy,
        data_dict=prices_dict,
        start_date=pd.to_datetime(start),
        end_date=pd.to_datetime(end),
    )
    analyzer = PerformanceAnalyzer()
    metrics = analyzer.analyze(equity_df, trade_log=bt.trade_log) if equity_df is not None and not equity_df.empty else {}
    return equity_df, bt.trade_log, metrics


def save_json(path: Path, payload: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_best_params(path: Path) -> Dict:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj.get("best_params", {}) or {}
    except Exception:
        return {}


# ----------------------------
# Optimize (simple grid)
# ----------------------------
def get_param_grid(strategy_name: str) -> List[Dict]:
    # 你可按每個策略再微調
    if strategy_name == "engine_1":
        return [
            {
                "entry_threshold": et,
                "donchian_lookback": dl,
                "position_size_pct": ps,
                "stop_loss_atr_mult": sl,
                "trailing_atr_mult": tr,
            }
            for et in [0.45, 0.55]
            for dl in [20, 50]
            for ps in [0.08]
            for sl in [1.5, 2.0]
            for tr in [2.5]
    ]

    if strategy_name == "engine_2":
        return [{"z_entry": z, "z_exit": e} for z in [1.5, 2.0, 2.5] for e in [0.3, 0.5]]
    if strategy_name == "engine_3":
        return [{"top_k": k, "rebalance_days": d} for k in [10, 20, 30] for d in [5, 10]]
    if strategy_name == "engine_4":
        return [{"carry_window": w} for w in [20, 40, 60]]
    if strategy_name == "engine_5":
        return [{"hedge_ratio": h} for h in [0.1, 0.2, 0.3]]
    if strategy_name == "orchestrator":
        return [{"risk_target": r} for r in [0.08, 0.10, 0.12]]
    return [{}]


def metric_score(metrics: Dict) -> float:
    # 可自定：Sharpe 優先，扣 DD
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    mdd = abs(float(metrics.get("max_drawdown", 0.0) or 0.0))
    total_ret = float(metrics.get("total_return", 0.0) or 0.0)
    return sharpe + 0.2 * total_ret - 0.5 * mdd


def do_optimize(args, prices_dict, output_dir: Path):
    grid = get_param_grid(args.strategy)
    trials = []
    best = None

    for p in grid:
        eq, trades, m = run_backtest_once(args.strategy, prices_dict, args.start, args.end, params=p)
        score = metric_score(m) if m else -1e9
        trials.append({"params": p, "metrics": m, "score": score})
        if best is None or score > best["score"]:
            best = {"params": p, "metrics": m, "score": score}

    payload = {
        "strategy": args.strategy,
        "mode": "optimize",
        "start": args.start,
        "end": args.end,
        "n_trials": len(trials),
        "best_metric_insample": best["score"] if best else None,
        "consistency_adjusted_score": best["score"] if best else None,
        "best_params": best["params"] if best else {},
        "best_metrics": best["metrics"] if best else {},
        "trials": trials
    }
    save_json(output_dir / "best_params.json", payload)
    print(f"💾 optimize 完成: {output_dir / 'best_params.json'}")


# ----------------------------
# WFO
# ----------------------------
@dataclass
class Fold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_wfo_folds(start: str, end: str, train_months=36, test_months=6, step_months=6) -> List[Fold]:
    s = pd.to_datetime(start)
    e = pd.to_datetime(end)
    folds = []

    cur_train_start = s
    while True:
        train_start = cur_train_start
        train_end = train_start + pd.DateOffset(months=train_months) - pd.Timedelta(days=1)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.DateOffset(months=test_months) - pd.Timedelta(days=1)
        if test_end > e:
            break
        folds.append(Fold(train_start, train_end, test_start, test_end))
        cur_train_start = cur_train_start + pd.DateOffset(months=step_months)
    return folds


def do_wfo(args, prices_dict, output_dir: Path):
    folds = make_wfo_folds(args.start, args.end, args.wfo_train_months, args.wfo_test_months, args.wfo_step_months)
    if not folds:
        print("❌ 無法生成 WFO folds（日期區間太短）")
        return

    fold_results = []
    all_oos_metrics = []

    for i, f in enumerate(folds, 1):
        # train: optimize on fold train
        best_score = -1e9
        best_params = {}
        for p in get_param_grid(args.strategy):
            _, _, m_train = run_backtest_once(args.strategy, prices_dict, str(f.train_start.date()), str(f.train_end.date()), params=p)
            score = metric_score(m_train) if m_train else -1e9
            if score > best_score:
                best_score = score
                best_params = p

        # test: evaluate on fold test
        _, _, m_test = run_backtest_once(args.strategy, prices_dict, str(f.test_start.date()), str(f.test_end.date()), params=best_params)
        fold_payload = {
            "fold": i,
            "train_start": str(f.train_start.date()),
            "train_end": str(f.train_end.date()),
            "test_start": str(f.test_start.date()),
            "test_end": str(f.test_end.date()),
            "best_params": best_params,
            "train_score": best_score,
            "oos_metrics": m_test
        }
        fold_results.append(fold_payload)
        if m_test:
            all_oos_metrics.append(m_test)

    # aggregate
    def avg(key):
        vals = [float(x.get(key, 0) or 0) for x in all_oos_metrics]
        return float(np.mean(vals)) if vals else 0.0

    overall = {
        "total_return": avg("total_return"),
        "sharpe": avg("sharpe"),
        "max_drawdown": avg("max_drawdown"),
    }

    payload = {
        "strategy": args.strategy,
        "mode": "wfo",
        "start": args.start,
        "end": args.end,
        "n_folds": len(fold_results),
        "folds": fold_results,
        "overall_oos_metrics": overall,
        "final_capital": None
    }
    save_json(output_dir / "walk_forward_result.json", payload)
    print(f"💾 WFO 完成: {output_dir / 'walk_forward_result.json'}")


# ----------------------------
# Backtest mode
# ----------------------------
def do_backtest(args, prices_dict, output_dir: Path):
    best_params = load_best_params(output_dir / "best_params.json") if args.use_best_params else {}
    print(f"🔧 use_best_params={args.use_best_params}, loaded={bool(best_params)}, params={best_params}")

    equity_df, trade_log, metrics = run_backtest_once(
        args.strategy, prices_dict, args.start, args.end, params=best_params
    )

    if equity_df is None or equity_df.empty:
        print("❌ 回測結果為空")
        return

    equity_df.to_csv(output_dir / "backtest_equity.csv")
    trade_log.to_csv(output_dir / "backtest_trades.csv", index=False)

    payload = {
        "strategy": args.strategy,
        "mode": "backtest",
        "start": args.start,
        "end": args.end,
        "seed": args.seed,
        "used_best_params": bool(best_params),
        "best_params": best_params,
        "metrics": metrics
    }
    save_json(output_dir / "backtest_result.json", payload)

    print("\n🏆 回測結果")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k.ljust(18)}: {v:.4f}")
        else:
            print(f"  {k.ljust(18)}: {v}")

    print(f"\n💾 已輸出至 {output_dir}")


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["backtest", "optimize", "wfo"], required=True)
    parser.add_argument("--strategy", type=str, required=True)
    parser.add_argument("--start", type=str, default="2020-01-01")
    parser.add_argument("--end", type=str, default="2023-12-31")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-refresh", action="store_true", help="忽略快取，強制重新下載資料")
    parser.add_argument("--use-best-params", action="store_true", help="backtest mode 下讀取 results/<strategy>/best_params.json")

    # WFO window
    parser.add_argument("--wfo-train-months", type=int, default=36)
    parser.add_argument("--wfo-test-months", type=int, default=6)
    parser.add_argument("--wfo-step-months", type=int, default=6)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    cfg = load_config("config.yaml") if os.path.exists("config.yaml") else {}
    hub = DataHub(cfg)
    prices_dict = hub.load_prices(
        start_date=args.start,
        end_date=args.end,
        force_refresh=args.force_refresh
    )

    if not prices_dict:
        print("❌ 載入數據失敗")
        return

    output_dir = Path(f"results/{args.strategy}")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "optimize":
        do_optimize(args, prices_dict, output_dir)
    elif args.mode == "wfo":
        do_wfo(args, prices_dict, output_dir)
    elif args.mode == "backtest":
        do_backtest(args, prices_dict, output_dir)


if __name__ == "__main__":
    run()