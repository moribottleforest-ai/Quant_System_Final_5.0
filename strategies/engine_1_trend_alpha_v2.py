# -*- coding: utf-8 -*-
"""
Engine 1: Trend Alpha v2.1（修正版）
多速度 + 自適應 + 反 Whipsaw

修正重點：
1) ATR 計算修正（標準 TR 對齊，避免切片錯位）
2) Donchian 確認改為「昨日突破」以配合 next-open 執行
3) Entry/Exit timing 更一致（盡量用 t-1 訊號）
4) 保留原 API 與大部分行為
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from backtest.universal_backtester import BaseStrategy, Order


class TrendAlphaEngineV2(BaseStrategy):
    def __init__(
        self,
        tsmom_horizons: List[int] = None,
        tsmom_weights: Dict[int, float] = None,
        vol_scaling: bool = True,
        vol_target: float = 0.15,

        use_adaptive_lookback: bool = True,
        adaptive_method: str = "vol_ratio",
        lookback_min: int = 42,
        lookback_max: int = 252,
        vol_ratio_fast: float = 1.2,
        vol_ratio_slow: float = 0.8,

        entry_threshold: float = 0.5,
        exit_threshold: float = 0.0,
        use_donchian_confirm: bool = True,
        donchian_lookback: int = 50,
        weak_days_threshold: int = 3,

        corr_lookback: int = 21,
        corr_threshold_warning: float = 0.65,
        corr_threshold_critical: float = 0.75,
        corr_scalar_warning: float = 0.5,
        corr_scalar_critical: float = 0.15,
        corr_assets: List[str] = None,

        breadth_ma_period: int = 200,
        breadth_strong: float = 0.60,
        breadth_breakdown: float = 0.40,
        regime_entry_multiplier: Dict[str, float] = None,

        max_positions: int = 10,
        position_size_pct: float = 0.10,

        execution_mode: str = "next_open",  # "next_open" / "close_to_close"

        use_stop_loss: bool = True,
        stop_loss_atr_mult: float = 2.0,
        use_trailing_stop: bool = True,
        trailing_atr_mult: float = 3.0,
        max_hold_days: int = 60,
    ):
        super().__init__("TrendAlpha_v2")

        self.tsmom_horizons = tsmom_horizons or [21, 63, 126, 252]
        self.tsmom_weights = tsmom_weights or {21: 0.10, 63: 0.20, 126: 0.30, 252: 0.40}
        self.vol_scaling = vol_scaling
        self.vol_target = vol_target

        self.use_adaptive_lookback = use_adaptive_lookback
        self.adaptive_method = adaptive_method
        self.lookback_min = lookback_min
        self.lookback_max = lookback_max
        self.vol_ratio_fast = vol_ratio_fast
        self.vol_ratio_slow = vol_ratio_slow

        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold
        self.use_donchian_confirm = use_donchian_confirm
        self.donchian_lookback = donchian_lookback
        self.weak_days_threshold = weak_days_threshold

        self.corr_lookback = corr_lookback
        self.corr_threshold_warning = corr_threshold_warning
        self.corr_threshold_critical = corr_threshold_critical
        self.corr_scalar_warning = corr_scalar_warning
        self.corr_scalar_critical = corr_scalar_critical
        self.corr_assets = corr_assets or ["SPY", "TLT", "GLD", "DBC"]

        self.breadth_ma_period = breadth_ma_period
        self.breadth_strong = breadth_strong
        self.breadth_breakdown = breadth_breakdown
        self.regime_entry_multiplier = regime_entry_multiplier or {
            "STRONG_TREND": 1.0,
            "NEUTRAL": 0.8,
            "BREAKDOWN": 0.3
        }

        self.max_positions = max_positions
        self.position_size_pct = position_size_pct
        self.execution_mode = execution_mode

        self.use_stop_loss = use_stop_loss
        self.stop_loss_atr_mult = stop_loss_atr_mult
        self.use_trailing_stop = use_trailing_stop
        self.trailing_atr_mult = trailing_atr_mult
        self.max_hold_days = max_hold_days

        self.state: Dict[str, Dict] = {}

    def reset(self):
        self.state = {}

    # ========== TSMOM ==========
    def _calculate_tsmom_score(self, price_series: pd.Series, horizon: int) -> float:
        if len(price_series) < horizon + 2:
            return 0.0
        ret = (price_series.iloc[-2] / price_series.iloc[-horizon - 2]) - 1.0
        returns = price_series.pct_change()
        vol = returns.iloc[-horizon - 1:-1].std() * np.sqrt(252)
        if pd.isna(vol) or vol <= 0:
            return 0.0
        return float((ret / vol) * self.vol_target if self.vol_scaling else (ret / vol))

    def _calculate_multi_horizon_tsmom(self, price_series: pd.Series) -> Dict[int, float]:
        return {h: self._calculate_tsmom_score(price_series, h) for h in self.tsmom_horizons}

    def _get_composite_tsmom_score(self, tsmom_scores: Dict[int, float]) -> float:
        total_weight = sum(self.tsmom_weights.values())
        if total_weight <= 0:
            return 0.0
        composite = sum(tsmom_scores.get(h, 0.0) * self.tsmom_weights.get(h, 0.0) for h in self.tsmom_horizons)
        return composite / total_weight

    # ========== Adaptive Lookback ==========
    def _get_adaptive_lookback_vol_ratio(self, price_series: pd.Series) -> int:
        if len(price_series) < 252:
            return (self.lookback_min + self.lookback_max) // 2

        returns = price_series.pct_change()
        vol_21 = returns.iloc[-22:-1].std() * np.sqrt(252)
        vol_252 = returns.iloc[-253:-1].std() * np.sqrt(252)

        if pd.isna(vol_21) or pd.isna(vol_252) or vol_252 <= 0:
            return (self.lookback_min + self.lookback_max) // 2

        vol_ratio = vol_21 / vol_252
        if vol_ratio > self.vol_ratio_fast:
            lookback = self.lookback_min
        elif vol_ratio < self.vol_ratio_slow:
            lookback = self.lookback_max
        else:
            normalized = (vol_ratio - self.vol_ratio_slow) / (self.vol_ratio_fast - self.vol_ratio_slow)
            lookback = self.lookback_max - int(normalized * (self.lookback_max - self.lookback_min))

        return int(np.clip(lookback, self.lookback_min, self.lookback_max))

    def _get_adaptive_lookback_vix_ama(self, price_series: pd.Series, vix_series: Optional[pd.Series] = None) -> int:
        if vix_series is None or len(vix_series) < 253:
            return self._get_adaptive_lookback_vol_ratio(price_series)

        vix_current = vix_series.iloc[-2]
        vix_ma = vix_series.iloc[-253:-1].mean()
        if pd.isna(vix_current) or pd.isna(vix_ma) or vix_ma <= 0:
            return self._get_adaptive_lookback_vol_ratio(price_series)

        vix_ratio = vix_current / vix_ma
        if vix_ratio > 1.5:
            lookback = self.lookback_min
        elif vix_ratio < 0.7:
            lookback = self.lookback_max
        else:
            normalized = (vix_ratio - 0.7) / (1.5 - 0.7)
            lookback = self.lookback_max - int(normalized * (self.lookback_max - self.lookback_min))

        return int(np.clip(lookback, self.lookback_min, self.lookback_max))

    def _get_adaptive_lookback(self, price_series: pd.Series, vix_series: Optional[pd.Series] = None) -> int:
        if not self.use_adaptive_lookback:
            return (self.lookback_min + self.lookback_max) // 2
        if self.adaptive_method == "vol_ratio":
            return self._get_adaptive_lookback_vol_ratio(price_series)
        if self.adaptive_method == "vix_ama":
            return self._get_adaptive_lookback_vix_ama(price_series, vix_series)
        return (self.lookback_min + self.lookback_max) // 2

    # ========== Donchian ==========
    def _check_donchian_breakout(self, price_series: pd.Series, high_series: pd.Series, low_series: pd.Series) -> Optional[str]:
        """
        改為昨日突破判斷（更貼近 next_open）：
        - upper/lower 用 t-2 往前 lookback
        - close_prev(t-1) 比較突破
        """
        if len(price_series) < self.donchian_lookback + 2:
            return None

        upper_ref = high_series.iloc[-self.donchian_lookback - 2:-2].max()
        lower_ref = low_series.iloc[-self.donchian_lookback - 2:-2].min()
        close_prev = price_series.iloc[-2]

        if pd.isna(upper_ref) or pd.isna(lower_ref):
            return None

        if close_prev > upper_ref:
            return "LONG"
        if close_prev < lower_ref:
            return "SHORT"
        return None

    def _check_weak_days(self, ticker: str, current_score: float) -> bool:
        if ticker not in self.state:
            return False
        score_history = self.state[ticker].get("score_history", [])
        score_history.append(current_score)
        if len(score_history) > self.weak_days_threshold:
            score_history = score_history[-self.weak_days_threshold:]
        self.state[ticker]["score_history"] = score_history
        return len(score_history) >= self.weak_days_threshold and all(s < self.exit_threshold for s in score_history)

    # ========== Correlation ==========
    def _calculate_correlation_scalar(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        assets = [a for a in self.corr_assets if a in universe_prices]
        if len(assets) < 3:
            return 1.0

        returns_dict = {}
        for asset in assets:
            df = universe_prices[asset]
            if date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < self.corr_lookback + 1:
                continue
            r = hist["Close"].pct_change().iloc[-self.corr_lookback - 1:-1]
            if len(r) == self.corr_lookback:
                returns_dict[asset] = r.values

        if len(returns_dict) < 3:
            return 1.0

        corr = pd.DataFrame(returns_dict).corr()
        n = len(corr)
        if n <= 1:
            return 1.0

        avg_corr = (corr.sum().sum() - n) / (n * n - n)
        if avg_corr > self.corr_threshold_critical:
            return self.corr_scalar_critical
        if avg_corr > self.corr_threshold_warning:
            return self.corr_scalar_warning
        return 1.0

    # ========== Regime ==========
    def _calculate_trend_breadth(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        above = 0
        total = 0
        for _, df in universe_prices.items():
            if date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < self.breadth_ma_period + 1:
                continue
            close_prev = hist["Close"].iloc[-2]
            ma_prev = hist["Close"].iloc[-self.breadth_ma_period - 1:-1].mean()
            if pd.isna(ma_prev):
                continue
            if close_prev > ma_prev:
                above += 1
            total += 1
        if total == 0:
            return 0.5
        return above / total

    def _get_regime_signal(self, breadth: float) -> str:
        if breadth > self.breadth_strong:
            return "STRONG_TREND"
        if breadth < self.breadth_breakdown:
            return "BREAKDOWN"
        return "NEUTRAL"

    def _get_regime_entry_multiplier(self, regime: str) -> float:
        return self.regime_entry_multiplier.get(regime, 0.8)

    # ========== ATR ==========
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        """
        修正版 ATR：
        TR = max(
            High-Low,
            abs(High-prev_close),
            abs(Low-prev_close)
        )
        用 t-1 往前 period bars 計（避免前瞻）
        """
        if len(df) < period + 2:
            return 0.0

        high = df["High"].iloc[-period - 1:-1].reset_index(drop=True)
        low = df["Low"].iloc[-period - 1:-1].reset_index(drop=True)
        prev_close = df["Close"].shift(1).iloc[-period - 1:-1].reset_index(drop=True)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.mean()
        return float(atr) if not pd.isna(atr) else 0.0

    # ========== Exit ==========
    def _check_exits(self, ticker: str, pos_qty: float, df: pd.DataFrame, date: pd.Timestamp, current_score: float) -> Tuple[List[Order], bool]:
        orders: List[Order] = []
        should_remove = False

        if date not in df.index:
            return orders, should_remove

        hist = df.loc[:date]
        if len(hist) < 2:
            return orders, should_remove

        # 盡量用昨日價格訊號（配合 next_open）
        close_prev = hist["Close"].iloc[-2]
        high_prev = hist["High"].iloc[-2]
        low_prev = hist["Low"].iloc[-2]

        s = self.state.get(ticker, {})
        stop_loss = s.get("stop_loss")

        if current_score < self.exit_threshold:
            orders.append(Order(ticker=ticker, order_type="MARKET", quantity=-pos_qty,
                                metadata={"reason": "trend_score_exit", "score": current_score}))
            return orders, True

        if self._check_weak_days(ticker, current_score):
            orders.append(Order(ticker=ticker, order_type="MARKET", quantity=-pos_qty,
                                metadata={"reason": "weak_days_exit"}))
            return orders, True

        if self.use_trailing_stop and ticker in self.state:
            highest_since_entry = s.get("highest_since_entry", s.get("entry_price", 0))
            if high_prev > highest_since_entry:
                highest_since_entry = high_prev
                self.state[ticker]["highest_since_entry"] = highest_since_entry

            atr = s.get("atr", 0.0)
            if atr > 0:
                trailing_stop = highest_since_entry - (self.trailing_atr_mult * atr)
                if stop_loss is None or trailing_stop > stop_loss:
                    stop_loss = trailing_stop
                    self.state[ticker]["stop_loss"] = stop_loss

        if stop_loss is not None and low_prev <= stop_loss:
            orders.append(Order(ticker=ticker, order_type="MARKET", quantity=-pos_qty,
                                metadata={"reason": "stop_loss", "price": stop_loss}))
            return orders, True

        self.state.setdefault(ticker, {})
        self.state[ticker]["bars"] = self.state[ticker].get("bars", 0) + 1
        if self.state[ticker]["bars"] >= self.max_hold_days:
            orders.append(Order(ticker=ticker, order_type="MARKET", quantity=-pos_qty,
                                metadata={"reason": "time_stop"}))
            should_remove = True

        return orders, should_remove

    # ========== Main ==========
    def on_bar(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        orders: List[Order] = []

        corr_scalar = self._calculate_correlation_scalar(universe_prices, date)
        trend_breadth = self._calculate_trend_breadth(universe_prices, date)
        regime = self._get_regime_signal(trend_breadth)
        regime_multiplier = self._get_regime_entry_multiplier(regime)

        # exits
        for ticker, pos in list(positions.items()):
            if ticker not in universe_prices:
                continue
            df = universe_prices[ticker]
            hist = df.loc[:date]
            if len(hist) < 3:
                continue

            tsmom_scores = self._calculate_multi_horizon_tsmom(hist["Close"])
            current_score = self._get_composite_tsmom_score(tsmom_scores)

            exit_orders, should_remove = self._check_exits(ticker, pos.qty, df, date, current_score)
            orders.extend(exit_orders)
            if should_remove and ticker in self.state:
                self.state.pop(ticker)

        # entries
        candidates = []
        for ticker, df in universe_prices.items():
            if ticker in positions:
                continue
            if date not in df.index:
                continue

            hist = df.loc[:date]
            max_h = max(self.tsmom_horizons)
            if len(hist) < max_h + 2:
                continue

            if "is_trading" in hist.columns and not hist["is_trading"].iloc[-1]:
                continue

            tsmom_scores = self._calculate_multi_horizon_tsmom(hist["Close"])
            composite_tsmom = self._get_composite_tsmom_score(tsmom_scores)

            vix_series = None
            if "VIX" in universe_prices and date in universe_prices["VIX"].index:
                vix_series = universe_prices["VIX"].loc[:date, "Close"]
            adaptive_lookback = self._get_adaptive_lookback(hist["Close"], vix_series)

            breakout_signal = None
            if self.use_donchian_confirm:
                breakout_signal = self._check_donchian_breakout(
                    hist["Close"],
                    hist.get("High", hist["Close"]),
                    hist.get("Low", hist["Close"])
                )

            adjusted_entry_threshold = self.entry_threshold * regime_multiplier
            score = composite_tsmom

            if self.use_donchian_confirm:
                if breakout_signal == "LONG":
                    score += 0.3
                elif breakout_signal == "SHORT":
                    score -= 0.3

            score *= corr_scalar

            if score > adjusted_entry_threshold:
                # 用昨日收盤作 sizing 參考（配合 next_open）
                ref_price = hist["Close"].iloc[-2]
                candidates.append({
                    "ticker": ticker,
                    "score": score,
                    "price": ref_price,
                    "tsmom_scores": tsmom_scores,
                    "composite_tsmom": composite_tsmom,
                    "breakout_signal": breakout_signal,
                    "adaptive_lookback": adaptive_lookback
                })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        available_slots = self.max_positions - len(positions)
        if available_slots <= 0:
            return orders

        for cand in candidates[:available_slots]:
            ticker = cand["ticker"]
            price = cand["price"]
            if price <= 0:
                continue

            position_value = current_portfolio_value * self.position_size_pct * corr_scalar
            shares = int(position_value / price)
            if shares <= 0:
                continue

            df = universe_prices[ticker]
            hist = df.loc[:date]
            atr = self._calculate_atr(hist)

            stop_loss = None
            if self.use_stop_loss and atr > 0:
                stop_loss = price - (self.stop_loss_atr_mult * atr)

            self.state[ticker] = {
                "entry_price": price,
                "entry_date": date,
                "stop_loss": stop_loss,
                "highest_since_entry": price,
                "atr": atr,
                "bars": 0,
                "score": cand["score"],
                "composite_tsmom": cand["composite_tsmom"],
                "tsmom_scores": cand["tsmom_scores"],
                "breakout_signal": cand["breakout_signal"],
                "adaptive_lookback": cand["adaptive_lookback"],
                "score_history": []
            }

            # 暫保持 MARKET，由 backtester 決定 next-open/close 行為
            orders.append(
                Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=shares,
                    metadata={
                        "reason": "trend_alpha_entry_v2_1",
                        "score": cand["score"],
                        "composite_tsmom": cand["composite_tsmom"],
                        "regime": regime,
                        "corr_scalar": corr_scalar,
                        "trend_breadth": trend_breadth,
                        "breakout_signal": cand["breakout_signal"],
                        "adaptive_lookback": cand["adaptive_lookback"],
                        "execution_mode": self.execution_mode
                    }
                )
            )

        return orders