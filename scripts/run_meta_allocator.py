#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_meta_allocator.py（已升級為 orchestrator backtest 版）

說明：
- 保留檔名，避免你現有 shell/cron 斷掉
- 內容改為：用 Orchestrator + Engine1~5 做單一組合回測
- 輸出：equity/trades/metrics/png
"""

import os
import sys
import json
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import load_config
from layers.data_hub import DataHub
from backtest.universal_backtester import UniversalBacktester, PerformanceAnalyzer, BaseStrategy
from orchestrator import Orchestrator

from strategies.engine_1_trend_alpha_v2 import TrendAlphaEngineV2
from strategies.engine_2_mean_reversion_v2 import MeanReversionEngineV2
from strategies.engine_3_factor_alpha_v2 import FactorAlphaEngineV2
from strategies.engine_4_carry_alpha_v2 import CarryAlphaEngineV2
from strategies.engine_5_tail_hedge_etf_v2 import DefensiveOverlayEngineV2


class OrchestratorStrategyAdapter(BaseStrategy):
    """把 Orchestrator 包成 UniversalBacktester 可跑的策略介面"""

    def __init__(self, orch: Orchestrator):
        super().__init__("OrchestratorPortfolio")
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


def build_orchestrator() -> Orchestrator:
    e1 = TrendAlphaEngineV2()
    e2 = MeanReversionEngineV2()
    e3 = FactorAlphaEngineV2()
    e4 = CarryAlphaEngineV2()
    e5 = DefensiveOverlayEngineV2()

    orch = Orchestrator()
    orch.register_all_engines(e1, e2, e3, e4, e5)
    return orch


def run_orchestrator_backtest(
    start_date: str = "2018-01-01",
    end_date: str = "2023-12-31",
    initial_capital: float = 100000.0,
    output_dir: str = "results/orchestrator"
):
    print("🚀 啟動 Orchestrator Portfolio Backtest...")

    cfg = load_config("config.yaml") if os.path.exists("config.yaml") else {}
    hub = DataHub(cfg)

    print("📦 載入數據...")
    prices_dict = hub.load_prices(start_date=start_date, end_date=end_date)
    if not prices_dict:
        print("❌ 無法載入價格數據")
        return

    orch = build_orchestrator()
    strategy = OrchestratorStrategyAdapter(orch)

    bt = UniversalBacktester(
        initial_capital=initial_capital,
        commission_pct=0.001,
        slippage_pct=0.001,
        execution_delay=1,
        execution_policy="next_open",
    )

    print("🏃‍♂️ 回測進行中...")
    equity_df = bt.run(
        strategy=strategy,
        data_dict=prices_dict,
        start_date=start_date,
        end_date=end_date
    )

    if equity_df is None or equity_df.empty:
        print("❌ 回測失敗：equity 為空")
        return

    analyzer = PerformanceAnalyzer()
    metrics = analyzer.analyze(equity_df, trade_log=bt.trade_log)

    print("\n📊 Orchestrator 綜合績效：")
    for k, v in metrics.items():
        if isinstance(v, float):
            if "return" in k or "drawdown" in k or "rate" in k or "var_" in k or "cvar_" in k:
                print(f"  {k.ljust(22)}: {v:.2%}")
            else:
                print(f"  {k.ljust(22)}: {v:.4f}")
        else:
            print(f"  {k.ljust(22)}: {v}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    equity_path = out / "orchestrator_equity.csv"
    trades_path = out / "orchestrator_trades.csv"
    metrics_path = out / "orchestrator_metrics.json"
    snapshots_path = out / "orchestrator_daily_snapshots.csv"
    regime_path = out / "orchestrator_regime_history.csv"

    equity_df.to_csv(equity_path)
    bt.trade_log.to_csv(trades_path, index=False)

    payload = {
        "start_date": start_date,
        "end_date": end_date,
        "initial_capital": initial_capital,
        "final_capital": float(equity_df["equity"].iloc[-1]),
        "metrics": metrics,
    }
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # Orchestrator 附加報告
    try:
        snapshots_df = pd.DataFrame(orch.daily_snapshots)
        if not snapshots_df.empty:
            snapshots_df.to_csv(snapshots_path, index=False)

        regime_df = pd.DataFrame(orch.regime_history)
        if not regime_df.empty:
            regime_df.to_csv(regime_path, index=False)
    except Exception as e:
        print(f"⚠️ 保存 orchestrator 附加報告失敗: {e}")

    print(f"\n💾 已輸出：{out}")

    # 可選繪圖
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 6))
        plt.plot(equity_df.index, equity_df["equity"], label="Orchestrator Portfolio", linewidth=2)
        plt.title("Orchestrator Portfolio Equity Curve")
        plt.xlabel("Date")
        plt.ylabel("Equity")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()

        fig_path = out / "orchestrator_equity.png"
        plt.savefig(fig_path, dpi=180)
        plt.close()
        print(f"🖼️ 圖表已保存：{fig_path}")
    except ImportError:
        print("ℹ️ 未安裝 matplotlib，跳過繪圖")


def main():
    parser = argparse.ArgumentParser(description="Run orchestrator portfolio backtest")
    parser.add_argument("--start", type=str, default="2018-01-01")
    parser.add_argument("--end", type=str, default="2023-12-31")
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--output-dir", type=str, default="results/orchestrator")
    args = parser.parse_args()

    run_orchestrator_backtest(
        start_date=args.start,
        end_date=args.end,
        initial_capital=args.capital,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()