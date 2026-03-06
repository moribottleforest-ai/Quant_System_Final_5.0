# -*- coding: utf-8 -*-
"""
Engine 2: Mean Reversion v2.1（Long-Only 修正版）

修正重點：
1) 原「VWAP」其實是 daily typical price，改名避免研究假設誤導
2) 新增 max_sector_exposure 真正實作（使用 fundamentals_dict[ ticker ][ "sector" ]）
3) timing 一致化（盡量用 t-1 資料）
4) 保持原 API 兼容
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from backtest.universal_backtester import BaseStrategy, Order
from collections import defaultdict


@dataclass
class MeanRevPosition:
    ticker: str
    entry_price: float
    entry_date: pd.Timestamp
    quantity: int
    stop_loss: float
    profit_target: float
    entry_rsi: float
    entry_zscore: float
    composite_score: float
    gap_signal: float
    rsi_signal: float
    typical_price_signal: float
    zscore_signal: float
    sector: str = "Unknown"
    holding_days: int = 0


class MeanReversionEngineV2(BaseStrategy):
    def __init__(
        self,
        gap_thresholds: Dict[str, float] = None,
        gap_weights: Dict[str, float] = None,
        weekday_multipliers: Dict[int, float] = None,

        rsi_period: int = 2,
        rsi_oversold: float = 10.0,
        rsi_exit_long: float = 65.0,

        vwap_threshold: float = 0.01,  # 保留參數名（兼容），但內部按 typical price 估算

        zscore_lookback: int = 20,
        zscore_threshold: float = 2.0,

        signal_weights: Dict[str, float] = None,
        composite_threshold: float = 0.15,

        use_time_exit: bool = True,
        max_holding_days: int = 5,
        use_stop_loss: bool = True,
        stop_loss_pct: float = 0.03,
        use_profit_target: bool = True,
        profit_target_pct: float = 0.03,
        use_rsi_exit: bool = True,

        use_volume_filter: bool = True,
        volume_lookback: int = 20,
        volume_multiplier: float = 1.5,

        use_volatility_filter: bool = True,
        volatility_lookback: int = 20,
        min_volatility: float = 0.01,
        max_volatility: float = 0.05,

        max_positions: int = 10,
        position_size_pct: float = 0.05,
        max_sector_exposure: float = 0.30,

        max_daily_trades: int = 5,
        max_portfolio_heat: float = 0.10,
        correlation_threshold: float = 0.70,
    ):
        super().__init__("MeanReversion_v2_LongOnly")

        self.gap_thresholds = gap_thresholds or {"extreme": -0.03, "moderate": -0.015, "mild": -0.005}
        self.gap_weights = gap_weights or {"extreme": 1.0, "moderate": 0.6, "mild": 0.3}
        self.weekday_multipliers = weekday_multipliers or {0: 1.2, 1: 1.0, 2: 1.0, 3: 0.9, 4: 0.8}

        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_exit_long = rsi_exit_long

        self.vwap_threshold = vwap_threshold

        self.zscore_lookback = zscore_lookback
        self.zscore_threshold = zscore_threshold

        self.signal_weights = signal_weights or {"gap": 0.30, "rsi": 0.25, "vwap": 0.20, "zscore": 0.25}
        self.composite_threshold = composite_threshold

        self.use_time_exit = use_time_exit
        self.max_holding_days = max_holding_days
        self.use_stop_loss = use_stop_loss
        self.stop_loss_pct = stop_loss_pct
        self.use_profit_target = use_profit_target
        self.profit_target_pct = profit_target_pct
        self.use_rsi_exit = use_rsi_exit

        self.use_volume_filter = use_volume_filter
        self.volume_lookback = volume_lookback
        self.volume_multiplier = volume_multiplier

        self.use_volatility_filter = use_volatility_filter
        self.volatility_lookback = volatility_lookback
        self.min_volatility = min_volatility
        self.max_volatility = max_volatility

        self.max_positions = max_positions
        self.position_size_pct = position_size_pct
        self.max_sector_exposure = max_sector_exposure

        self.max_daily_trades = max_daily_trades
        self.max_portfolio_heat = max_portfolio_heat
        self.correlation_threshold = correlation_threshold

        self.active_positions: Dict[str, MeanRevPosition] = {}
        self.daily_trade_count: int = 0
        self.last_trade_date: Optional[pd.Timestamp] = None

    def reset(self):
        self.active_positions = {}
        self.daily_trade_count = 0
        self.last_trade_date = None

    # ===== helpers =====
    def _get_sector(self, ticker: str, fundamentals_dict: Optional[Dict[str, Dict]] = None) -> str:
        if not fundamentals_dict:
            return "Unknown"
        f = fundamentals_dict.get(ticker, {})
        return f.get("sector", "Unknown")

    def _calculate_rsi(self, closes: pd.Series, period: int = 2) -> float:
        if len(closes) < period + 1:
            return 50.0
        deltas = closes.diff()
        gains = deltas.clip(lower=0)
        losses = -deltas.clip(upper=0)
        avg_gain = gains.iloc[-period:].mean()
        avg_loss = losses.iloc[-period:].mean()
        if pd.isna(avg_loss) or avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0
        rs = avg_gain / avg_loss
        return float(100 - (100 / (1 + rs)))

    def _calculate_daily_typical_price_proxy(self, hist: pd.DataFrame) -> Optional[float]:
        """
        注意：這不是 intraday VWAP，只是日線 typical price proxy。
        """
        if "High" not in hist.columns or "Low" not in hist.columns or "Close" not in hist.columns:
            return None
        # 用昨日數據（t-1）
        if len(hist) < 2:
            return None
        high = hist["High"].iloc[-2]
        low = hist["Low"].iloc[-2]
        close = hist["Close"].iloc[-2]
        if pd.isna(high) or pd.isna(low) or pd.isna(close):
            return None
        return float((high + low + close) / 3.0)

    def _calculate_composite_signal(self, df: pd.DataFrame, date: pd.Timestamp) -> Dict[str, float]:
        result = {
            "gap": 0.0,
            "rsi": 0.0,
            "vwap": 0.0,  # 為兼容保留key，實際上是 typical-price dislocation signal
            "zscore": 0.0,
            "composite": 0.0,
            "raw_rsi": 50.0,
            "raw_zscore": 0.0,
            "raw_gap_pct": 0.0
        }

        if date not in df.index:
            return result

        hist = df.loc[:date]
        min_required = max(self.zscore_lookback, self.volume_lookback, 20) + 2
        if len(hist) < min_required:
            return result

        # 1) Gap down（使用當日open vs 昨日close）
        close_prev = hist["Close"].iloc[-2]
        open_today = hist["Open"].iloc[-1] if ("Open" in hist.columns and not pd.isna(hist["Open"].iloc[-1])) else close_prev
        gap_pct = (open_today / close_prev) - 1.0
        result["raw_gap_pct"] = gap_pct

        gap_signal = 0.0
        if gap_pct <= self.gap_thresholds["extreme"]:
            gap_signal = self.gap_weights["extreme"]
        elif gap_pct <= self.gap_thresholds["moderate"]:
            gap_signal = self.gap_weights["moderate"]
        elif gap_pct <= self.gap_thresholds["mild"]:
            gap_signal = self.gap_weights["mild"]

        gap_signal *= self.weekday_multipliers.get(date.weekday(), 1.0)
        result["gap"] = min(gap_signal, 1.0)

        # 2) RSI oversold（t-1）
        closes = hist["Close"].iloc[-(self.rsi_period + 2):-1]
        rsi = self._calculate_rsi(closes, self.rsi_period)
        result["raw_rsi"] = rsi
        rsi_signal = 0.0
        if rsi < self.rsi_oversold:
            rsi_signal = (self.rsi_oversold - rsi) / self.rsi_oversold
        result["rsi"] = min(rsi_signal, 1.0)

        # 3) Price vs typical-price proxy（原 vwap signal）
        tp_signal = 0.0
        tp = self._calculate_daily_typical_price_proxy(hist)
        if tp is not None and tp > 0:
            # 用昨日close 比較昨日typical
            price_vs_tp = (close_prev - tp) / tp
            if price_vs_tp < -self.vwap_threshold:
                tp_signal = min(abs(price_vs_tp) / self.vwap_threshold, 1.0)
        result["vwap"] = min(tp_signal, 1.0)

        # 4) Z-score（t-1）
        lookback_closes = hist["Close"].iloc[-self.zscore_lookback - 1:-1]
        mean = lookback_closes.mean()
        std = lookback_closes.std()
        zsig = 0.0
        raw_z = 0.0
        if not pd.isna(std) and std > 0:
            raw_z = (close_prev - mean) / std
            if raw_z < -self.zscore_threshold:
                zsig = min((abs(raw_z) - self.zscore_threshold) / self.zscore_threshold, 1.0)
        result["raw_zscore"] = raw_z
        result["zscore"] = min(zsig, 1.0)

        composite = (
            result["gap"] * self.signal_weights["gap"] +
            result["rsi"] * self.signal_weights["rsi"] +
            result["vwap"] * self.signal_weights["vwap"] +
            result["zscore"] * self.signal_weights["zscore"]
        )
        result["composite"] = max(composite, 0.0)
        return result

    def _check_volume_filter(self, df: pd.DataFrame, date: pd.Timestamp) -> bool:
        if not self.use_volume_filter:
            return True
        if "Volume" not in df.columns or date not in df.index:
            return False
        hist = df.loc[:date]
        if len(hist) < self.volume_lookback + 2:
            return False
        current_volume = hist["Volume"].iloc[-2]
        avg_volume = hist["Volume"].iloc[-self.volume_lookback - 1:-1].mean()
        if pd.isna(avg_volume) or avg_volume <= 0:
            return False
        return bool(current_volume >= avg_volume * self.volume_multiplier)

    def _check_volatility_filter(self, df: pd.DataFrame, date: pd.Timestamp) -> Tuple[bool, float]:
        if not self.use_volatility_filter:
            return True, 0.02
        if date not in df.index:
            return False, 0.0
        hist = df.loc[:date]
        if len(hist) < self.volatility_lookback + 2:
            return False, 0.0
        returns = hist["Close"].pct_change().iloc[-self.volatility_lookback - 1:-1]
        vol = returns.std()
        if pd.isna(vol):
            return False, 0.0
        return bool(self.min_volatility <= vol <= self.max_volatility), float(vol)

    def _check_exit_conditions(self, ticker: str, df: pd.DataFrame, date: pd.Timestamp, pos: MeanRevPosition) -> Tuple[bool, str]:
        if date not in df.index:
            return False, ""
        hist = df.loc[:date]
        if len(hist) < 2:
            return False, ""
        current_price = hist["Close"].iloc[-2]

        if self.use_stop_loss and current_price <= pos.stop_loss:
            pnl = (current_price / pos.entry_price) - 1.0
            return True, f"stop_loss (price={current_price:.2f}, stop={pos.stop_loss:.2f}, pnl={pnl:.2%})"

        if self.use_profit_target and current_price >= pos.profit_target:
            pnl = (current_price / pos.entry_price) - 1.0
            return True, f"profit_target (price={current_price:.2f}, target={pos.profit_target:.2f}, pnl={pnl:.2%})"

        if self.use_rsi_exit and len(hist) >= self.rsi_period + 2:
            closes = hist["Close"].iloc[-(self.rsi_period + 2):-1]
            rsi = self._calculate_rsi(closes, self.rsi_period)
            if rsi > self.rsi_exit_long:
                pnl = (current_price / pos.entry_price) - 1.0
                return True, f"rsi_exit (RSI={rsi:.1f} > {self.rsi_exit_long}, pnl={pnl:.2%})"

        if self.use_time_exit and pos.holding_days >= self.max_holding_days:
            pnl = (current_price / pos.entry_price) - 1.0
            return True, f"time_exit (days={pos.holding_days}, pnl={pnl:.2%})"

        return False, ""

    def _check_portfolio_heat(self, positions, current_portfolio_value):
        total_exposure = 0.0
        for _, p in positions.items():
            # 兼容 backtester Position 欄位
            px = getattr(p, "avg_price", None)
            if px is None:
                px = getattr(p, "entry_price", None)
            if px is None:
                px = getattr(p, "price", 0.0)

            qty = float(getattr(p, "qty", 0.0))
            position_value = qty * float(px or 0.0)
            total_exposure += abs(position_value)

        if current_portfolio_value <= 0:
            return 0.0
        return total_exposure / current_portfolio_value

    def _check_correlation(self, ticker: str, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> bool:
        if not self.active_positions or ticker not in universe_prices:
            return True
        new_df = universe_prices[ticker]
        if date not in new_df.index:
            return True
        new_hist = new_df.loc[:date]
        if len(new_hist) < 22:
            return True
        new_returns = new_hist["Close"].pct_change().iloc[-22:-1]

        for ex_ticker in self.active_positions.keys():
            if ex_ticker not in universe_prices:
                continue
            ex_df = universe_prices[ex_ticker]
            if date not in ex_df.index:
                continue
            ex_hist = ex_df.loc[:date]
            if len(ex_hist) < 22:
                continue
            ex_returns = ex_hist["Close"].pct_change().iloc[-22:-1]
            common = new_returns.index.intersection(ex_returns.index)
            if len(common) < 10:
                continue
            corr = new_returns.loc[common].corr(ex_returns.loc[common])
            if not pd.isna(corr) and abs(corr) > self.correlation_threshold:
                return False
        return True

    def _sector_exposure_ok(
        self,
        candidate_sector: str,
        candidate_value: float,
        positions: Dict,
        current_portfolio_value: float
    ) -> bool:
        if current_portfolio_value <= 0:
            return True
        if candidate_sector == "Unknown":
            return True

        sector_value = 0.0
        for ticker, ap in self.active_positions.items():
            if ap.sector == candidate_sector and ticker in positions:
                p = positions[ticker]
                sector_value += p.qty * p.avg_price

        projected = (sector_value + candidate_value) / current_portfolio_value
        return projected <= self.max_sector_exposure

    # ===== Main =====
    def on_bar(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        orders: List[Order] = []

        # 可選：外部可在 self.state/fundamentals 注入 sector
        fundamentals_dict = {}

        if self.last_trade_date is None or date != self.last_trade_date:
            self.daily_trade_count = 0
            self.last_trade_date = date

        # 1) 更新持倉天數
        for ticker in list(self.active_positions.keys()):
            if ticker in positions:
                self.active_positions[ticker].holding_days += 1
            else:
                del self.active_positions[ticker]

        # 2) exits
        for ticker in list(self.active_positions.keys()):
            if ticker not in positions or ticker not in universe_prices:
                if ticker in self.active_positions and ticker not in positions:
                    del self.active_positions[ticker]
                continue

            pos_state = self.active_positions[ticker]
            should_exit, reason = self._check_exit_conditions(ticker, universe_prices[ticker], date, pos_state)

            if should_exit:
                qty = positions[ticker].qty
                orders.append(
                    Order(
                        ticker=ticker,
                        order_type="MARKET",
                        quantity=-qty,
                        metadata={
                            "reason": reason,
                            "entry_price": pos_state.entry_price,
                            "holding_days": pos_state.holding_days,
                            "composite_score": pos_state.composite_score
                        }
                    )
                )
                del self.active_positions[ticker]
                self.daily_trade_count += 1

        # 3) capacity checks
        available_slots = self.max_positions - len(self.active_positions)
        if available_slots <= 0:
            return orders

        remaining_trades = self.max_daily_trades - self.daily_trade_count
        if remaining_trades <= 0:
            return orders

        portfolio_heat = self._check_portfolio_heat(positions, current_portfolio_value)
        if portfolio_heat >= self.max_portfolio_heat:
            return orders

        # 4) scan entries
        candidates = []
        for ticker, df in universe_prices.items():
            if ticker in self.active_positions:
                continue
            if date not in df.index:
                continue
            if "is_trading" in df.columns and not bool(df.loc[date, "is_trading"]):
                continue

            signals = self._calculate_composite_signal(df, date)
            score = signals["composite"]
            if score < self.composite_threshold:
                continue

            if not self._check_volume_filter(df, date):
                continue

            vol_ok, current_vol = self._check_volatility_filter(df, date)
            if not vol_ok:
                continue

            if not self._check_correlation(ticker, universe_prices, date):
                continue

            hist = df.loc[:date]
            if len(hist) < 2:
                continue
            price = hist["Close"].iloc[-2]
            sector = self._get_sector(ticker, fundamentals_dict)

            candidates.append({
                "ticker": ticker,
                "score": score,
                "price": price,
                "signals": signals,
                "volatility": current_vol,
                "sector": sector
            })

        candidates.sort(key=lambda x: x["score"], reverse=True)
        selected = candidates[:min(available_slots, remaining_trades)]

        # 5) generate entry orders
        for cand in selected:
            ticker = cand["ticker"]
            price = cand["price"]
            signals = cand["signals"]
            vol = cand["volatility"]
            sector = cand["sector"]

            if price <= 0:
                continue

            position_value = current_portfolio_value * self.position_size_pct
            if vol > 0:
                vol_scalar = min(2.0, self.min_volatility / vol)
                position_value *= vol_scalar

            # 新增：sector cap 檢查
            if not self._sector_exposure_ok(sector, position_value, positions, current_portfolio_value):
                continue

            shares = int(position_value / price)
            if shares <= 0:
                continue

            required_cash = shares * price * 1.001
            if required_cash > cash:
                shares = int(cash * 0.95 / price)
                if shares <= 0:
                    continue

            stop_loss = price * (1 - self.stop_loss_pct)
            profit_target = price * (1 + self.profit_target_pct)

            self.active_positions[ticker] = MeanRevPosition(
                ticker=ticker,
                entry_price=price,
                entry_date=date,
                quantity=shares,
                stop_loss=stop_loss,
                profit_target=profit_target,
                entry_rsi=signals["raw_rsi"],
                entry_zscore=signals["raw_zscore"],
                composite_score=signals["composite"],
                gap_signal=signals["gap"],
                rsi_signal=signals["rsi"],
                typical_price_signal=signals["vwap"],
                zscore_signal=signals["zscore"],
                sector=sector,
                holding_days=0
            )

            orders.append(
                Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=shares,
                    metadata={
                        "reason": "mean_rev_long_entry_v2_1",
                        "composite_score": signals["composite"],
                        "gap_signal": signals["gap"],
                        "rsi_signal": signals["rsi"],
                        "typical_price_signal": signals["vwap"],  # renamed semantic
                        "zscore_signal": signals["zscore"],
                        "raw_rsi": signals["raw_rsi"],
                        "raw_zscore": signals["raw_zscore"],
                        "raw_gap_pct": signals["raw_gap_pct"],
                        "stop_loss": stop_loss,
                        "profit_target": profit_target,
                        "volatility": vol,
                        "sector": sector
                    }
                )
            )

            self.daily_trade_count += 1
            cash -= shares * price

        return orders