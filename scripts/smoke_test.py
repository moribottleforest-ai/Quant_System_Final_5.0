#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Smoke Test for new stack:
- config load
- data load
- engine_1~5 init + on_bar
- orchestrator on_daily
- universal backtester run (short window)

Usage:
  python scripts/smoke_test.py
"""

import os
import sys
import traceback
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import load_config
from layers.data_hub import DataHub
from backtest.universal_backtester import UniversalBacktester, BaseStrategy
from orchestrator.orchestrator import Orchestrator

from strategies.engine_1_trend_alpha_v2 import TrendAlphaEngineV2
from strategies.engine_2_mean_reversion_v2 import MeanReversionEngineV2
from strategies.engine_3_factor_alpha_v2 import FactorAlphaEngineV2
from strategies.engine_4_carry_alpha_v2 import CarryAlphaEngineV2
from strategies.engine_5_tail_hedge_etf_v2 import DefensiveOverlayEngineV2


class OrchestratorStrategyAdapter(BaseStrategy):
    def __init__(self, orch: Orchestrator):
        super().__init__("OrchestratorSmokeAdapter")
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


def _ok(msg):
    print(f"✅ {msg}")


def _fail(msg):
    print(f"❌ {msg}")


def main():
    try:
        print("=== SMOKE TEST START ===")

        # 1) config
        cfg = load_config("config.yaml")
        _ok("config loaded")

        # 2) data
        end = pd.Timestamp.today().strftime("%Y-%m-%d")
        hub = DataHub(cfg)
        prices = hub.load_prices(
            start_date="2024-01-01",
            end_date=end,
            use_cache=True,
            use_point_in_time=True,
            validate=True,
            force_refresh=False,
            max_workers=int(cfg.get("download", {}).get("max_workers", 5)),
        )
        if not prices:
            raise RuntimeError("prices empty")
        _ok(f"prices loaded: {len(prices)} tickers")

        # pick latest date from SPY or first ticker
        cal_df = prices.get("SPY", next(iter(prices.values())))
        test_date = cal_df.index[-1]
        sliced = {t: df.loc[:test_date] for t, df in prices.items()}

        # 3) engines init + on_bar
        engines = [
            ("engine_1", TrendAlphaEngineV2()),
            ("engine_2", MeanReversionEngineV2()),
            ("engine_3", FactorAlphaEngineV2()),
            ("engine_4", CarryAlphaEngineV2()),
            ("engine_5", DefensiveOverlayEngineV2()),
        ]
        dummy_positions = {}
        for name, eng in engines:
            eng.reset()
            orders = eng.on_bar(
                date=test_date,
                universe_prices=sliced,
                current_portfolio_value=100000.0,
                positions=dummy_positions,
                cash=100000.0,
            )
            if orders is None:
                raise RuntimeError(f"{name} returned None")
            _ok(f"{name} on_bar ok (orders={len(orders)})")

        # 4) orchestrator on_daily
        orch = Orchestrator()
        orch.register_all_engines(
            TrendAlphaEngineV2(),
            MeanReversionEngineV2(),
            FactorAlphaEngineV2(),
            CarryAlphaEngineV2(),
            DefensiveOverlayEngineV2(),
        )
        oo = orch.on_daily(
            date=test_date,
            universe_prices=sliced,
            portfolio_value=200000.0,
            positions={},
            cash=200000.0,
        )
        if oo is None:
            raise RuntimeError("orchestrator returned None")
        _ok(f"orchestrator on_daily ok (orders={len(oo)})")

        # 5) short backtest (orchestrator adapter)
        strat = OrchestratorStrategyAdapter(orch)
        bt = UniversalBacktester(
            initial_capital=100000.0,
            commission_pct=float(cfg["backtest"]["commission_rate"]),
            slippage_pct=float(cfg["backtest"]["slippage"]),
            execution_delay=int(cfg["backtest"].get("execution_delay", 1)),
            allow_fractional=bool(cfg["backtest"]["allow_fractional"]),
            min_commission=float(cfg["backtest"]["min_commission"]),
            execution_policy=str(cfg["backtest"].get("execution_policy", "next_open")),
            order_expiry_bars=int(cfg["backtest"].get("order_expiry_bars", 5)),
        )

        eq = bt.run(
            strategy=strat,
            data_dict=prices,
            start_date=pd.Timestamp("2024-06-01"),
            end_date=pd.Timestamp(end),
)
        if eq is None or eq.empty:
            raise RuntimeError("backtest equity empty")
        _ok(f"backtest run ok (rows={len(eq)}, trades={len(bt.trade_log)})")

        print("=== SMOKE TEST PASSED ===")
        return 0

    except Exception as e:
        _fail(str(e))
        traceback.print_exc()
        print("=== SMOKE TEST FAILED ===")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())