# -*- coding: utf-8 -*-
"""
Engine 4: Carry Alpha v2.1（Long-Only 修正版）

修正重點：
1) 子策略 PnL 更新改為 mark-to-market 近似（用昨日持倉市值）
2) 降低雙重縮放過度保守：保留 max_total_carry_weight，同時調整 position sizing
3) VIX term structure proxy 保留但增加穩定處理
4) 保持原 API 相容
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from backtest.universal_backtester import BaseStrategy, Order
from collections import defaultdict


@dataclass
class CarrySubStrategy:
    name: str
    is_active: bool = True
    current_weight: float = 0.0
    baseline_weight: float = 0.0
    pnl_history: List[float] = field(default_factory=list)
    shutdown_reason: str = ""

    def shutdown(self, reason: str):
        self.is_active = False
        self.shutdown_reason = reason
        self.current_weight = 0.0

    def activate(self, weight: float):
        self.is_active = True
        self.current_weight = weight
        self.shutdown_reason = ""

    def reduce(self, target_weight: float, reason: str):
        self.current_weight = target_weight
        self.shutdown_reason = reason


class CarryAlphaEngineV2(BaseStrategy):
    def __init__(
        self,
        sub_strategy_weights: Dict[str, float] = None,

        fx_carry_enabled: bool = True,
        fx_vix_threshold: float = 25.0,
        fx_credit_spread_z_threshold: float = 1.0,
        fx_shutdown_weight: float = 0.05,
        fx_high_yield_pairs: List[str] = None,
        fx_lookback: int = 63,

        bond_carry_enabled: bool = True,
        yield_curve_slope_threshold: float = 0.005,
        bond_shutdown_weight: float = 0.10,
        bond_long_tenor: str = "TLT",

        futures_carry_enabled: bool = True,
        futures_vol_weight: bool = True,
        futures_assets: List[str] = None,

        vrp_enabled: bool = True,
        vrp_vix_max: float = 20.0,
        vrp_vix_shutdown: float = 30.0,
        vrp_term_structure_check: bool = True,
        vrp_proxy: str = "SVXY",

        use_crash_protection: bool = True,
        cross_corr_window: int = 21,
        cross_corr_threshold: float = 0.60,
        cross_corr_reduction: float = 0.50,
        vix_term_inversion_check: bool = True,

        max_total_carry_weight: float = 0.30,
        position_size_pct: float = 0.05,
        rebalance_frequency: str = "weekly",

        max_drawdown_threshold: float = 0.10,
        use_stop_loss: bool = True,
        stop_loss_pct: float = 0.05,
    ):
        super().__init__("CarryAlpha_v2_LongOnly")

        self.sub_strategy_weights = sub_strategy_weights or {
            "fx_carry": 0.30,
            "bond_carry": 0.25,
            "futures_roll": 0.25,
            "vrp": 0.20
        }

        self.fx_carry_enabled = fx_carry_enabled
        self.fx_vix_threshold = fx_vix_threshold
        self.fx_credit_spread_z_threshold = fx_credit_spread_z_threshold
        self.fx_shutdown_weight = fx_shutdown_weight
        self.fx_high_yield_pairs = fx_high_yield_pairs or ["FXA", "FXC", "FXB"]
        self.fx_lookback = fx_lookback

        self.bond_carry_enabled = bond_carry_enabled
        self.yield_curve_slope_threshold = yield_curve_slope_threshold
        self.bond_shutdown_weight = bond_shutdown_weight
        self.bond_long_tenor = bond_long_tenor

        self.futures_carry_enabled = futures_carry_enabled
        self.futures_vol_weight = futures_vol_weight
        self.futures_assets = futures_assets or ["DBC", "USO", "GLD"]

        self.vrp_enabled = vrp_enabled
        self.vrp_vix_max = vrp_vix_max
        self.vrp_vix_shutdown = vrp_vix_shutdown
        self.vrp_term_structure_check = vrp_term_structure_check
        self.vrp_proxy = vrp_proxy

        self.use_crash_protection = use_crash_protection
        self.cross_corr_window = cross_corr_window
        self.cross_corr_threshold = cross_corr_threshold
        self.cross_corr_reduction = cross_corr_reduction
        self.vix_term_inversion_check = vix_term_inversion_check

        self.max_total_carry_weight = max_total_carry_weight
        self.position_size_pct = position_size_pct
        self.rebalance_frequency = rebalance_frequency

        self.max_drawdown_threshold = max_drawdown_threshold
        self.use_stop_loss = use_stop_loss
        self.stop_loss_pct = stop_loss_pct

        self.sub_strategies: Dict[str, CarrySubStrategy] = {}
        self.last_rebalance_date: Optional[pd.Timestamp] = None
        self.carry_pnl_history: Dict[str, List[float]] = defaultdict(list)
        self.state: Dict[str, Dict] = {}
        self.last_prices: Dict[str, float] = {}

        self._init_sub_strategies()

    def _init_sub_strategies(self):
        self.sub_strategies = {}
        for name, weight in self.sub_strategy_weights.items():
            self.sub_strategies[name] = CarrySubStrategy(
                name=name, is_active=True, current_weight=weight, baseline_weight=weight
            )

    def reset(self):
        self.state = {}
        self.last_rebalance_date = None
        self.carry_pnl_history = defaultdict(list)
        self.last_prices = {}
        self._init_sub_strategies()

    # ===== 市場數據 =====
    def _get_vix(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        if "VIX" not in universe_prices:
            return 15.0
        df = universe_prices["VIX"]
        if date not in df.index:
            return 15.0
        hist = df.loc[:date]
        if len(hist) < 2:
            return 15.0
        vix = hist["Close"].iloc[-2]
        return float(vix) if not pd.isna(vix) else 15.0

    def _get_vix_term_structure(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> str:
        if "VIX" not in universe_prices:
            return "contango"

        df = universe_prices["VIX"]
        if date not in df.index:
            return "contango"
        hist = df.loc[:date]
        if len(hist) < 22:
            return "contango"

        vix_current = hist["Close"].iloc[-2]
        vix_ma_21 = hist["Close"].iloc[-22:-1].mean()
        if pd.isna(vix_current) or pd.isna(vix_ma_21):
            return "contango"

        # proxy 1: VIX / VIXM
        if "VIXM" in universe_prices and date in universe_prices["VIXM"].index:
            vixm_hist = universe_prices["VIXM"].loc[:date]
            if len(vixm_hist) >= 2:
                vixm_current = vixm_hist["Close"].iloc[-2]
                if not pd.isna(vixm_current) and vixm_current > 0:
                    ratio = vix_current / vixm_current
                    if ratio > 1.03:
                        return "inversion"
                    if ratio < 0.97:
                        return "contango"
                    return "flat"

        # proxy 2: fallback vs MA
        if vix_current > vix_ma_21 * 1.15:
            return "inversion"
        if vix_current < vix_ma_21 * 0.90:
            return "contango"
        return "flat"

    def _get_credit_spread_zscore(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        if "HYG" not in universe_prices or "LQD" not in universe_prices:
            return 0.0

        hyg_df = universe_prices["HYG"]
        lqd_df = universe_prices["LQD"]
        if date not in hyg_df.index or date not in lqd_df.index:
            return 0.0

        hyg = hyg_df.loc[:date, "Close"]
        lqd = lqd_df.loc[:date, "Close"]
        if len(hyg) < 64 or len(lqd) < 64:
            return 0.0

        idx = hyg.index.intersection(lqd.index)
        if len(idx) < 64:
            return 0.0

        ratio = (hyg.loc[idx] / lqd.loc[idx]).dropna()
        if len(ratio) < 64:
            return 0.0

        current_ratio = ratio.iloc[-2]
        lookback_ratio = ratio.iloc[-64:-1]
        mean = lookback_ratio.mean()
        std = lookback_ratio.std()
        if pd.isna(mean) or pd.isna(std) or std <= 0:
            return 0.0

        return float(-(current_ratio - mean) / std)

    def _get_yield_curve_slope(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        tlt = self.bond_long_tenor
        shy = "SHY"
        if tlt not in universe_prices or shy not in universe_prices:
            return 0.01
        long_df = universe_prices[tlt]
        short_df = universe_prices[shy]
        if date not in long_df.index or date not in short_df.index:
            return 0.01

        long_hist = long_df.loc[:date, "Close"]
        short_hist = short_df.loc[:date, "Close"]
        if len(long_hist) < 64 or len(short_hist) < 64:
            return 0.01

        long_ret = (long_hist.iloc[-2] / long_hist.iloc[-64]) - 1.0
        short_ret = (short_hist.iloc[-2] / short_hist.iloc[-64]) - 1.0
        return float(short_ret - long_ret)

    def _detect_backwardation_contango(self, ticker: str, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> str:
        if ticker not in universe_prices:
            return "flat"
        df = universe_prices[ticker]
        if date not in df.index:
            return "flat"
        hist = df.loc[:date, "Close"]
        if len(hist) < 64:
            return "flat"

        ret_21 = (hist.iloc[-2] / hist.iloc[-22]) - 1.0
        ret_63 = (hist.iloc[-2] / hist.iloc[-64]) - 1.0
        momentum_diff = ret_21 - (ret_63 / 3)

        if momentum_diff > 0.02:
            return "backwardation"
        if momentum_diff < -0.02:
            return "contango"
        return "flat"

    # ===== 子策略 =====
    def _evaluate_fx_carry(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Tuple[bool, float, List[Dict], str]:
        if not self.fx_carry_enabled:
            return False, 0.0, [], "disabled"

        sub = self.sub_strategies["fx_carry"]
        vix = self._get_vix(universe_prices, date)
        credit_z = self._get_credit_spread_zscore(universe_prices, date)

        vix_ok = vix < self.fx_vix_threshold
        credit_ok = credit_z < self.fx_credit_spread_z_threshold

        if vix_ok and credit_ok:
            weight = sub.baseline_weight
            reason = f"risk_on (VIX={vix:.1f}, Credit_Z={credit_z:.2f})"
            sub.activate(weight)
        else:
            weight = self.fx_shutdown_weight
            reason = f"risk_off (VIX={vix:.1f}, Credit_Z={credit_z:.2f})"
            sub.reduce(weight, reason)

        signals = []
        for pair in self.fx_high_yield_pairs:
            if pair not in universe_prices:
                continue
            df = universe_prices[pair]
            if date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < self.fx_lookback + 2:
                continue

            close_prev = hist["Close"].iloc[-2]
            ret = (close_prev / hist["Close"].iloc[-self.fx_lookback - 2]) - 1.0
            vol = hist["Close"].pct_change().iloc[-self.fx_lookback - 1:-1].std() * np.sqrt(252)
            if pd.isna(vol) or vol <= 0:
                continue

            signals.append({
                "ticker": pair,
                "direction": 1,
                "carry_score": ret / vol,
                "price": close_prev,
                "vol": vol,
                "sub_strategy": "fx_carry"
            })

        return weight > 0, weight, signals, reason

    def _evaluate_bond_carry(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Tuple[bool, float, List[Dict], str]:
        if not self.bond_carry_enabled:
            return False, 0.0, [], "disabled"

        sub = self.sub_strategies["bond_carry"]
        slope = self._get_yield_curve_slope(universe_prices, date)

        if slope > self.yield_curve_slope_threshold:
            weight = sub.baseline_weight
            reason = f"normal_slope ({slope:.4f})"
            sub.activate(weight)
        else:
            weight = self.bond_shutdown_weight
            reason = f"flat_inverted ({slope:.4f})"
            sub.reduce(weight, reason)

        signals = []
        if self.bond_long_tenor in universe_prices:
            df = universe_prices[self.bond_long_tenor]
            if date in df.index:
                hist = df.loc[:date]
                if len(hist) >= 64:
                    close_prev = hist["Close"].iloc[-2]
                    vol = hist["Close"].pct_change().iloc[-63:-1].std() * np.sqrt(252)
                    if not pd.isna(vol) and vol > 0:
                        signals.append({
                            "ticker": self.bond_long_tenor,
                            "direction": 1,
                            "carry_score": slope,
                            "price": close_prev,
                            "vol": vol,
                            "sub_strategy": "bond_carry"
                        })

        return weight > 0, weight, signals, reason

    def _evaluate_futures_roll(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Tuple[bool, float, List[Dict], str]:
        if not self.futures_carry_enabled:
            return False, 0.0, [], "disabled"

        sub = self.sub_strategies["futures_roll"]
        signals = []
        active_count = 0

        for asset in self.futures_assets:
            if asset not in universe_prices:
                continue
            structure = self._detect_backwardation_contango(asset, universe_prices, date)
            df = universe_prices[asset]
            if date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < 64:
                continue

            close_prev = hist["Close"].iloc[-2]
            vol = hist["Close"].pct_change().iloc[-63:-1].std() * np.sqrt(252)
            if pd.isna(vol) or vol <= 0:
                continue

            if structure == "backwardation":
                vol_scalar = (0.15 / max(vol, 0.05)) if self.futures_vol_weight else 1.0
                carry_score = vol_scalar * 0.5
                active_count += 1
                signals.append({
                    "ticker": asset,
                    "direction": 1,
                    "carry_score": carry_score,
                    "price": close_prev,
                    "vol": vol,
                    "structure": structure,
                    "sub_strategy": "futures_roll"
                })

        if active_count > 0:
            weight = sub.baseline_weight
            reason = f"{active_count} assets in backwardation"
            sub.activate(weight)
        else:
            weight = 0.0
            reason = "no backwardation found"
            sub.shutdown(reason)

        return weight > 0, weight, signals, reason

    def _evaluate_vrp(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Tuple[bool, float, List[Dict], str]:
        if not self.vrp_enabled:
            return False, 0.0, [], "disabled"

        sub = self.sub_strategies["vrp"]
        vix = self._get_vix(universe_prices, date)
        term_structure = self._get_vix_term_structure(universe_prices, date)

        if vix > self.vrp_vix_shutdown:
            sub.shutdown(f"SHUTDOWN: VIX={vix:.1f} > {self.vrp_vix_shutdown}")
            return False, 0.0, [], sub.shutdown_reason

        if self.vix_term_inversion_check and term_structure == "inversion":
            sub.shutdown("SHUTDOWN: VIX term structure inversion")
            return False, 0.0, [], sub.shutdown_reason

        if vix < self.vrp_vix_max and term_structure == "contango":
            weight = sub.baseline_weight
            reason = f"normal (VIX={vix:.1f}, TS={term_structure})"
            sub.activate(weight)
        elif vix < self.vrp_vix_shutdown:
            weight = sub.baseline_weight * 0.5
            reason = f"reduced (VIX={vix:.1f}, TS={term_structure})"
            sub.reduce(weight, reason)
        else:
            sub.shutdown(f"inactive (VIX={vix:.1f})")
            return False, 0.0, [], sub.shutdown_reason

        signals = []
        if weight > 0 and self.vrp_proxy in universe_prices:
            df = universe_prices[self.vrp_proxy]
            if date in df.index:
                hist = df.loc[:date]
                if len(hist) >= 2:
                    close_prev = hist["Close"].iloc[-2]
                    signals.append({
                        "ticker": self.vrp_proxy,
                        "direction": 1,
                        "carry_score": max(0.0, (self.vrp_vix_max - vix) / max(1e-6, self.vrp_vix_max)),
                        "price": close_prev,
                        "vol": max(0.05, vix / 100.0),
                        "term_structure": term_structure,
                        "sub_strategy": "vrp"
                    })

        return weight > 0, weight, signals, reason

    # ===== Crash protection =====
    def _check_cross_strategy_correlation(self, date: pd.Timestamp) -> Tuple[bool, float]:
        if not self.use_crash_protection:
            return False, 0.0

        pnl_series = {}
        for name, h in self.carry_pnl_history.items():
            if len(h) >= self.cross_corr_window:
                pnl_series[name] = h[-self.cross_corr_window:]

        if len(pnl_series) < 2:
            return False, 0.0

        corr = pd.DataFrame(pnl_series).corr()
        n = len(corr)
        if n <= 1:
            return False, 0.0

        avg_corr = (corr.sum().sum() - n) / (n * n - n)
        return bool(avg_corr > self.cross_corr_threshold), float(avg_corr)

    def _should_rebalance(self, date: pd.Timestamp) -> bool:
        if self.last_rebalance_date is None:
            return True
        if self.rebalance_frequency == "daily":
            return True
        if self.rebalance_frequency == "weekly":
            return date.weekday() == 0 and date.isocalendar().week != self.last_rebalance_date.isocalendar().week
        if self.rebalance_frequency == "monthly":
            return date.to_period("M") != self.last_rebalance_date.to_period("M")
        return False

    def _check_stop_losses(self, date: pd.Timestamp, universe_prices: Dict[str, pd.DataFrame], positions: Dict) -> List[Order]:
        orders = []
        for ticker in list(self.state.keys()):
            if ticker not in positions:
                del self.state[ticker]
                continue
            st = self.state[ticker]
            stop_loss = st.get("stop_loss")
            if stop_loss is None:
                continue
            if ticker not in universe_prices or date not in universe_prices[ticker].index:
                continue
            hist = universe_prices[ticker].loc[:date]
            if len(hist) < 2:
                continue
            current_price = hist["Close"].iloc[-2]
            if current_price <= stop_loss:
                qty = positions[ticker].qty
                orders.append(Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=-qty,
                    metadata={
                        "reason": "carry_stop_loss",
                        "entry_price": st["entry_price"],
                        "stop_loss": stop_loss,
                        "current_price": current_price,
                        "sub_strategy": st["sub_strategy"],
                        "pnl_pct": (current_price / st["entry_price"]) - 1.0
                    }
                ))
                del self.state[ticker]
        return orders

    def _update_substrategy_pnl_mark_to_market(self, date: pd.Timestamp, universe_prices: Dict[str, pd.DataFrame], positions: Dict):
        """
        修正：使用近似 mark-to-market
        daily_pnl ≈ qty * (price_t-1 - price_t-2)
        """
        # 先清零今日
        daily_pnl_by_sub = {name: 0.0 for name in self.sub_strategies.keys()}

        for ticker, pos in positions.items():
            if ticker not in self.state:
                continue
            if ticker not in universe_prices or date not in universe_prices[ticker].index:
                continue

            hist = universe_prices[ticker].loc[:date]
            if len(hist) < 3:
                continue

            p_t1 = hist["Close"].iloc[-2]
            p_t2 = hist["Close"].iloc[-3]
            if pd.isna(p_t1) or pd.isna(p_t2):
                continue

            pnl = pos.qty * (p_t1 - p_t2)
            sub = self.state[ticker].get("sub_strategy")
            if sub in daily_pnl_by_sub:
                daily_pnl_by_sub[sub] += pnl

        for name, pnl in daily_pnl_by_sub.items():
            self.carry_pnl_history[name].append(float(pnl))

    def on_bar(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        orders: List[Order] = []

        # Step 0: 更新子策略 PnL（修正版）
        self._update_substrategy_pnl_mark_to_market(date, universe_prices, positions)

        # Step 1: 調倉判斷（不調倉時只做止損）
        if not self._should_rebalance(date):
            if self.use_stop_loss:
                orders.extend(self._check_stop_losses(date, universe_prices, positions))
            return orders

        self.last_rebalance_date = date

        # Step 2: 跨策略相關性
        corr_alert, avg_corr = self._check_cross_strategy_correlation(date)
        corr_reduction = self.cross_corr_reduction if corr_alert else 1.0

        # Step 3: 評估子策略
        all_signals = []
        strategy_status = {}

        fx_active, fx_weight, fx_signals, fx_reason = self._evaluate_fx_carry(universe_prices, date)
        strategy_status["fx_carry"] = {
            "active": fx_active, "weight": fx_weight * corr_reduction, "reason": fx_reason, "signal_count": len(fx_signals)
        }
        for s in fx_signals:
            s["strategy_weight"] = fx_weight * corr_reduction
            all_signals.append(s)

        bond_active, bond_weight, bond_signals, bond_reason = self._evaluate_bond_carry(universe_prices, date)
        strategy_status["bond_carry"] = {
            "active": bond_active, "weight": bond_weight * corr_reduction, "reason": bond_reason, "signal_count": len(bond_signals)
        }
        for s in bond_signals:
            s["strategy_weight"] = bond_weight * corr_reduction
            all_signals.append(s)

        fut_active, fut_weight, fut_signals, fut_reason = self._evaluate_futures_roll(universe_prices, date)
        strategy_status["futures_roll"] = {
            "active": fut_active, "weight": fut_weight * corr_reduction, "reason": fut_reason, "signal_count": len(fut_signals)
        }
        for s in fut_signals:
            s["strategy_weight"] = fut_weight * corr_reduction
            all_signals.append(s)

        vrp_active, vrp_weight, vrp_signals, vrp_reason = self._evaluate_vrp(universe_prices, date)
        strategy_status["vrp"] = {
            "active": vrp_active, "weight": vrp_weight * corr_reduction, "reason": vrp_reason, "signal_count": len(vrp_signals)
        }
        for s in vrp_signals:
            s["strategy_weight"] = vrp_weight * corr_reduction
            all_signals.append(s)

        # Step 4: 清倉不活躍
        active_tickers = set(sig["ticker"] for sig in all_signals if sig["strategy_weight"] > 0)
        for ticker in list(positions.keys()):
            if ticker not in active_tickers:
                qty = positions[ticker].qty
                orders.append(Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=-qty,
                    metadata={
                        "reason": "carry_exit",
                        "corr_alert": corr_alert,
                        "avg_corr": avg_corr,
                        "strategy_status": strategy_status
                    }
                ))
                if ticker in self.state:
                    del self.state[ticker]

        # Step 5: 生成訂單
        total_carry_weight = sum(s["weight"] for s in strategy_status.values() if s["active"])
        scale_factor = (self.max_total_carry_weight / total_carry_weight) if total_carry_weight > self.max_total_carry_weight and total_carry_weight > 0 else 1.0

        for sig in all_signals:
            ticker = sig["ticker"]
            strategy_weight = sig["strategy_weight"] * scale_factor
            price = sig["price"]
            vol = sig.get("vol", 0.2)

            if strategy_weight <= 0 or price <= 0:
                continue

            # 修正：避免過度縮放，vol scalar 收斂到 [0.5, 2.0]
            vol_scalar = min(2.0, max(0.5, 0.15 / max(vol, 0.05)))

            position_value = current_portfolio_value * self.position_size_pct * strategy_weight * vol_scalar
            target_shares = int(position_value / price)
            if target_shares <= 0:
                continue

            current_shares = positions[ticker].qty if ticker in positions else 0
            delta = target_shares - current_shares
            if delta == 0:
                continue

            stop_loss = price * (1 - self.stop_loss_pct) if self.use_stop_loss else None

            self.state[ticker] = {
                "entry_price": price,
                "entry_date": date,
                "stop_loss": stop_loss,
                "direction": 1,
                "sub_strategy": sig["sub_strategy"],
                "carry_score": sig["carry_score"]
            }

            orders.append(Order(
                ticker=ticker,
                order_type="MARKET",
                quantity=delta,
                metadata={
                    "reason": "carry_long_entry_v2_1",
                    "sub_strategy": sig["sub_strategy"],
                    "carry_score": sig["carry_score"],
                    "direction": 1,
                    "strategy_weight": strategy_weight,
                    "vol_scalar": vol_scalar,
                    "corr_alert": corr_alert,
                    "avg_corr": avg_corr,
                    "strategy_status": strategy_status
                }
            ))

        return orders

    def get_status_report(self) -> Dict:
        report = {
            "strategy": self.name,
            "mode": "LONG-ONLY",
            "sub_strategies": {},
            "active_positions": len(self.state),
            "positions": {}
        }

        for name, sub in self.sub_strategies.items():
            report["sub_strategies"][name] = {
                "active": sub.is_active,
                "weight": sub.current_weight,
                "baseline_weight": sub.baseline_weight,
                "shutdown_reason": sub.shutdown_reason,
                "pnl_history_length": len(self.carry_pnl_history.get(name, []))
            }

        for ticker, st in self.state.items():
            report["positions"][ticker] = {
                "entry_price": st["entry_price"],
                "stop_loss": st.get("stop_loss"),
                "direction": "LONG",
                "sub_strategy": st["sub_strategy"],
                "carry_score": st["carry_score"]
            }

        return report