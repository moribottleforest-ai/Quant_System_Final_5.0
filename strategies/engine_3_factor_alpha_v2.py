# -*- coding: utf-8 -*-
"""
Engine 3: Factor Alpha v2.0（修正版）
Regime + Crowding 防爆

修正重點：
1) monthly rebalance 判斷修正（避免跨月 bug）
2) 移除 random factor performance，改為 deterministic realized update
3) 保留原有 API 與行為，盡量最小侵入
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from backtest.universal_backtester import BaseStrategy, Order
from collections import defaultdict


class FactorAlphaEngineV2(BaseStrategy):
    def __init__(
        self,
        factors: List[str] = None,
        baseline_weights: Dict[str, float] = None,
        value_metric: str = "pb",
        quality_metrics: List[str] = None,
        momentum_lookback: int = 252,
        vol_lookback: int = 63,
        use_regime_weighting: bool = True,
        regime_lookback: int = 63,
        valuation_spread_threshold: float = 2.0,
        crowding_threshold: float = 0.70,
        macro_sensitivity_threshold: float = 0.60,
        use_crash_protection: bool = True,
        underperform_months: int = 3,
        underperform_threshold: float = -2.0,
        crash_min_weight: float = 0.05,
        use_crowding_detection: bool = True,
        residual_corr_threshold: float = 0.75,
        concentration_threshold: float = 0.30,
        use_sector_neutral: bool = True,
        sector_cap: float = 0.25,
        single_stock_cap: float = 0.05,
        use_turnover_control: bool = True,
        monthly_turnover_cap: float = 1.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        max_positions: int = 50,
        min_positions: int = 20,
        rebalance_frequency: str = "monthly",
        use_stop_loss: bool = False,
        max_drawdown_threshold: float = 0.15,
    ):
        super().__init__("FactorAlpha_v2")

        self.factors = factors or ["value", "quality", "momentum", "low_vol", "size", "factor_momentum"]
        self.baseline_weights = baseline_weights or {
            "value": 0.30,
            "quality": 0.20,
            "momentum": 0.15,
            "low_vol": 0.15,
            "size": 0.12,
            "factor_momentum": 0.08
        }

        self.value_metric = value_metric
        self.quality_metrics = quality_metrics or ["roe", "roa", "profit_margin"]
        self.momentum_lookback = momentum_lookback
        self.vol_lookback = vol_lookback

        self.use_regime_weighting = use_regime_weighting
        self.regime_lookback = regime_lookback
        self.valuation_spread_threshold = valuation_spread_threshold
        self.crowding_threshold = crowding_threshold
        self.macro_sensitivity_threshold = macro_sensitivity_threshold

        self.use_crash_protection = use_crash_protection
        self.underperform_months = underperform_months
        self.underperform_threshold = underperform_threshold
        self.crash_min_weight = crash_min_weight

        self.use_crowding_detection = use_crowding_detection
        self.residual_corr_threshold = residual_corr_threshold
        self.concentration_threshold = concentration_threshold

        self.use_sector_neutral = use_sector_neutral
        self.sector_cap = sector_cap
        self.single_stock_cap = single_stock_cap

        self.use_turnover_control = use_turnover_control
        self.monthly_turnover_cap = monthly_turnover_cap
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

        self.max_positions = max_positions
        self.min_positions = min_positions
        self.rebalance_frequency = rebalance_frequency

        self.use_stop_loss = use_stop_loss
        self.max_drawdown_threshold = max_drawdown_threshold

        self.state: Dict[str, Dict] = {}
        self.factor_performance_history: Dict[str, List[float]] = defaultdict(list)
        self.last_rebalance_date: Optional[pd.Timestamp] = None
        self.current_weights: Dict[str, float] = self.baseline_weights.copy()

        # 修正新增：真實回報追蹤
        self.last_portfolio_value: Optional[float] = None
        self.last_factor_weights_snapshot: Dict[str, float] = self.current_weights.copy()

    def reset(self):
        self.state = {}
        self.factor_performance_history = defaultdict(list)
        self.last_rebalance_date = None
        self.current_weights = self.baseline_weights.copy()
        self.last_portfolio_value = None
        self.last_factor_weights_snapshot = self.baseline_weights.copy()

    def _calculate_value_score(self, ticker: str, df: pd.DataFrame, fundamentals: Optional[Dict] = None) -> float:
        if fundamentals is None or "pb" not in fundamentals:
            return 0.5
        pb = fundamentals.get("pb", None)
        if pb is None or pd.isna(pb) or pb <= 0:
            return 0.5
        value_score = 1.0 / pb
        value_score = np.clip(value_score, 0.2, 2.0)
        value_score = (value_score - 0.2) / (2.0 - 0.2)
        return float(value_score)

    def _calculate_quality_score(self, ticker: str, df: pd.DataFrame, fundamentals: Optional[Dict] = None) -> float:
        if fundamentals is None:
            return 0.5
        scores = []
        for metric in self.quality_metrics:
            value = fundamentals.get(metric, None)
            if value is None or pd.isna(value):
                continue
            if metric in ["roe", "roa"]:
                normalized = np.clip(value, -0.5, 0.5)
                normalized = (normalized + 0.5) / 1.0
            elif metric == "profit_margin":
                normalized = np.clip(value, 0, 0.3)
                normalized = normalized / 0.3
            else:
                normalized = 0.5
            scores.append(normalized)
        if not scores:
            return 0.5
        return float(np.mean(scores))

    def _calculate_momentum_score(self, ticker: str, df: pd.DataFrame, date: pd.Timestamp) -> float:
        if date not in df.index:
            return 0.5
        hist = df.loc[:date]
        if len(hist) < self.momentum_lookback + 1:
            return 0.5
        close_prev = hist["Close"].iloc[-2]
        close_12m_ago = hist["Close"].iloc[-self.momentum_lookback - 2]
        if pd.isna(close_prev) or pd.isna(close_12m_ago) or close_12m_ago <= 0:
            return 0.5
        momentum_ret = (close_prev / close_12m_ago) - 1.0
        momentum_score = np.clip(momentum_ret, -0.5, 1.0)
        momentum_score = (momentum_score + 0.5) / 1.5
        return float(momentum_score)

    def _calculate_low_vol_score(self, ticker: str, df: pd.DataFrame, date: pd.Timestamp) -> float:
        if date not in df.index:
            return 0.5
        hist = df.loc[:date]
        if len(hist) < self.vol_lookback + 1:
            return 0.5
        returns = hist["Close"].pct_change().iloc[-self.vol_lookback - 1:-1]
        vol = returns.std() * np.sqrt(252)
        if pd.isna(vol) or vol <= 0:
            return 0.5
        low_vol_score = 1.0 - np.clip(vol, 0.1, 0.8)
        low_vol_score = (low_vol_score - 0.2) / 0.7
        return float(np.clip(low_vol_score, 0.0, 1.0))

    def _calculate_size_score(self, ticker: str, df: pd.DataFrame, fundamentals: Optional[Dict] = None) -> float:
        if fundamentals is None or "market_cap" not in fundamentals:
            return 0.5
        market_cap = fundamentals.get("market_cap", None)
        if market_cap is None or pd.isna(market_cap) or market_cap <= 0:
            return 0.5
        log_cap = np.log10(market_cap)
        size_score = 1.0 - np.clip((log_cap - 9) / 3.0, 0, 1)
        return float(size_score)

    def _calculate_factor_momentum_score(self, ticker: str, df: pd.DataFrame, date: pd.Timestamp) -> float:
        if date not in df.index:
            return 0.5
        hist = df.loc[:date]
        lookback = 63
        if len(hist) < lookback + 1:
            return 0.5
        close_prev = hist["Close"].iloc[-2]
        close_3m_ago = hist["Close"].iloc[-lookback - 2]
        if pd.isna(close_prev) or pd.isna(close_3m_ago) or close_3m_ago <= 0:
            return 0.5
        factor_momentum_ret = (close_prev / close_3m_ago) - 1.0
        factor_momentum_score = np.clip(factor_momentum_ret, -0.3, 0.5)
        factor_momentum_score = (factor_momentum_score + 0.3) / 0.8
        return float(factor_momentum_score)

    def _calculate_composite_factor_score(
        self,
        ticker: str,
        df: pd.DataFrame,
        date: pd.Timestamp,
        fundamentals: Optional[Dict] = None,
        factor_weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        if factor_weights is None:
            factor_weights = self.current_weights
        scores = {}
        if "value" in self.factors:
            scores["value"] = self._calculate_value_score(ticker, df, fundamentals)
        if "quality" in self.factors:
            scores["quality"] = self._calculate_quality_score(ticker, df, fundamentals)
        if "momentum" in self.factors:
            scores["momentum"] = self._calculate_momentum_score(ticker, df, date)
        if "low_vol" in self.factors:
            scores["low_vol"] = self._calculate_low_vol_score(ticker, df, date)
        if "size" in self.factors:
            scores["size"] = self._calculate_size_score(ticker, df, fundamentals)
        if "factor_momentum" in self.factors:
            scores["factor_momentum"] = self._calculate_factor_momentum_score(ticker, df, date)

        composite = sum(scores.get(f, 0.5) * factor_weights.get(f, 0.0) for f in self.factors)
        scores["composite"] = composite
        return scores

    def _calculate_rolling_sharpe(self, factor: str, lookback: int = 63) -> float:
        perf = self.factor_performance_history.get(factor, [])
        if len(perf) < lookback:
            return 0.0
        recent = perf[-lookback:]
        mean_ret = np.mean(recent)
        std_ret = np.std(recent)
        if std_ret <= 0:
            return 0.0
        return float((mean_ret / std_ret) * np.sqrt(252))

    def _calculate_valuation_spread(
        self,
        universe_prices: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        fundamentals_dict: Optional[Dict[str, Dict]] = None
    ) -> float:
        if fundamentals_dict is None:
            return 1.0
        pbs = []
        for _, f in fundamentals_dict.items():
            pb = f.get("pb", None)
            if pb is not None and not pd.isna(pb) and pb > 0:
                pbs.append(pb)
        if len(pbs) < 10:
            return 1.0
        pbs = sorted(pbs)
        q = len(pbs) // 5
        if q == 0:
            return 1.0
        cheap = np.mean(pbs[:q])
        expensive = np.mean(pbs[-q:])
        if cheap <= 0:
            return 1.0
        return float(expensive / cheap)

    def _calculate_crowding_score(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp, positions: Dict) -> float:
        if len(positions) < 3:
            return 0.0
        returns_dict = {}
        for ticker in positions.keys():
            if ticker not in universe_prices:
                continue
            df = universe_prices[ticker]
            if date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < 22:
                continue
            r = hist["Close"].pct_change().iloc[-22:-1]
            if len(r) == 21:
                returns_dict[ticker] = r.values
        if len(returns_dict) < 3:
            return 0.0
        corr = pd.DataFrame(returns_dict).corr()
        n = len(corr)
        if n <= 1:
            return 0.0
        return float((corr.sum().sum() - n) / (n * n - n))

    def _calculate_macro_sensitivity(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        if "SPY" not in universe_prices:
            return 0.5
        spy_df = universe_prices["SPY"]
        if date not in spy_df.index:
            return 0.5
        spy_hist = spy_df.loc[:date]
        if len(spy_hist) < 22:
            return 0.5
        spy_r = spy_hist["Close"].pct_change().iloc[-22:-1]

        corrs = []
        for ticker, df in universe_prices.items():
            if ticker == "SPY" or date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < 22:
                continue
            r = hist["Close"].pct_change().iloc[-22:-1]
            if len(r) == 21:
                c = r.corr(spy_r)
                if not pd.isna(c):
                    corrs.append(c)
        if not corrs:
            return 0.5
        return float(np.mean(corrs))

    def _adjust_factor_weights_by_regime(
        self,
        universe_prices: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        positions: Dict,
        fundamentals_dict: Optional[Dict[str, Dict]] = None
    ) -> Dict[str, float]:
        if not self.use_regime_weighting:
            return self.baseline_weights.copy()

        adjusted = self.baseline_weights.copy()

        for factor in self.factors:
            s = self._calculate_rolling_sharpe(factor, self.regime_lookback)
            if s > 1.0:
                adjusted[factor] *= 1.2
            elif s < 0:
                adjusted[factor] *= 0.8

        spread = self._calculate_valuation_spread(universe_prices, date, fundamentals_dict)
        if spread > self.valuation_spread_threshold and "value" in adjusted:
            adjusted["value"] *= 1.3

        crowding = self._calculate_crowding_score(universe_prices, date, positions)
        if crowding > self.crowding_threshold:
            for f in self.factors:
                adjusted[f] *= 0.7

        macro = self._calculate_macro_sensitivity(universe_prices, date)
        if macro > self.macro_sensitivity_threshold and "low_vol" in adjusted:
            adjusted["low_vol"] *= 1.3

        tw = sum(adjusted.values())
        if tw > 0:
            adjusted = {k: v / tw for k, v in adjusted.items()}
        return adjusted

    def _check_crash_protection(self, factor: str) -> bool:
        if not self.use_crash_protection:
            return False
        perf = self.factor_performance_history.get(factor, [])
        need = self.underperform_months * 21
        if len(perf) < need:
            return False
        recent = perf[-need:]
        mean_perf = np.mean(perf)
        std_perf = np.std(perf)
        if std_perf <= 0:
            return False
        z = (np.mean(recent) - mean_perf) / std_perf
        return z < self.underperform_threshold

    def _apply_crash_protection(self, factor_weights: Dict[str, float]) -> Dict[str, float]:
        out = factor_weights.copy()
        for f in self.factors:
            if self._check_crash_protection(f):
                out[f] = self.crash_min_weight
        tw = sum(out.values())
        if tw > 0:
            out = {k: v / tw for k, v in out.items()}
        return out

    def _check_crowding_alert(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp, positions: Dict) -> Tuple[bool, Dict[str, float]]:
        if not self.use_crowding_detection:
            return False, {}
        residual_corr = self._calculate_crowding_score(universe_prices, date, positions)

        if positions:
            vals = [p.qty * p.avg_price for p in positions.values()]
            total = sum(vals)
            conc = sum(sorted(vals, reverse=True)[:10]) / total if total > 0 else 0.0
        else:
            conc = 0.0

        metrics = {"residual_corr": residual_corr, "concentration": conc}
        alert = residual_corr > self.residual_corr_threshold or conc > self.concentration_threshold
        return alert, metrics

    def _get_sector(self, ticker: str, fundamentals: Optional[Dict] = None) -> str:
        if fundamentals is None or "sector" not in fundamentals:
            return "Unknown"
        return fundamentals.get("sector", "Unknown")

    def _apply_sector_neutral(self, candidates: List[Dict], current_portfolio_value: float, fundamentals_dict: Optional[Dict[str, Dict]] = None) -> List[Dict]:
        if not self.use_sector_neutral or current_portfolio_value <= 0:
            return candidates
        sector_alloc = defaultdict(float)
        out = []
        for c in candidates:
            ticker = c["ticker"]
            pv = c["position_value"]
            fundamentals = fundamentals_dict.get(ticker, {}) if fundamentals_dict else {}
            sector = self._get_sector(ticker, fundamentals)

            if (sector_alloc[sector] + pv) / current_portfolio_value > self.sector_cap:
                continue

            single_pct = pv / current_portfolio_value
            if single_pct > self.single_stock_cap:
                pv = current_portfolio_value * self.single_stock_cap
                c["position_value"] = pv

            sector_alloc[sector] += pv
            out.append(c)
        return out

    def _calculate_turnover(self, new_positions: Dict[str, float], old_positions: Dict[str, float], current_portfolio_value: float) -> float:
        if current_portfolio_value <= 0:
            return 0.0
        tickers = set(new_positions.keys()) | set(old_positions.keys())
        t = 0.0
        for tk in tickers:
            nw = new_positions.get(tk, 0.0) / current_portfolio_value
            ow = old_positions.get(tk, 0.0) / current_portfolio_value
            t += abs(nw - ow)
        return t / 2.0

    def _apply_turnover_control(self, candidates: List[Dict], positions: Dict, current_portfolio_value: float) -> List[Dict]:
        if not self.use_turnover_control:
            return candidates

        old_positions = {t: p.qty * p.avg_price for t, p in positions.items()}
        new_positions = {c["ticker"]: c["position_value"] for c in candidates}
        turnover = self._calculate_turnover(new_positions, old_positions, current_portfolio_value)

        if turnover <= self.monthly_turnover_cap:
            return candidates

        retained = [c for c in candidates if c["ticker"] in positions]
        for c in candidates:
            if c["ticker"] in positions:
                continue
            test_new = {x["ticker"]: x["position_value"] for x in retained + [c]}
            tt = self._calculate_turnover(test_new, old_positions, current_portfolio_value)
            if tt <= self.monthly_turnover_cap:
                retained.append(c)
            else:
                break
        return retained

    def _calculate_trading_cost(self, position_value: float) -> float:
        return position_value * (self.commission_pct + self.slippage_pct)

    def _should_rebalance(self, date: pd.Timestamp) -> bool:
        # 修正：穩定 monthly/weekly 判斷
        if self.last_rebalance_date is None:
            return True

        if self.rebalance_frequency == "daily":
            return True
        elif self.rebalance_frequency == "weekly":
            return (
                date.weekday() == 0 and
                date.isocalendar().week != self.last_rebalance_date.isocalendar().week
            )
        elif self.rebalance_frequency == "monthly":
            return date.to_period("M") != self.last_rebalance_date.to_period("M")
        return False

    def _update_factor_performance_history_from_realized(self, current_portfolio_value: float):
        # 修正：以真實組合變化更新 factor history（deterministic）
        if self.last_portfolio_value is None or self.last_portfolio_value <= 0:
            self.last_portfolio_value = current_portfolio_value
            return

        daily_ret = (current_portfolio_value / self.last_portfolio_value) - 1.0
        for factor in self.factors:
            w = self.last_factor_weights_snapshot.get(factor, 0.0)
            self.factor_performance_history[factor].append(daily_ret * w)

        self.last_portfolio_value = current_portfolio_value

    def on_bar(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        orders: List[Order] = []

        if not self._should_rebalance(date):
            self._update_factor_performance_history_from_realized(current_portfolio_value)
            return orders

        self.last_rebalance_date = date

        # NOTE: 你應在外部注入真 fundamentals；此處保留原接口
        fundamentals_dict: Dict[str, Dict] = {}

        candidates = []
        for ticker, df in universe_prices.items():
            if date not in df.index:
                continue
            hist = df.loc[:date]
            if len(hist) < self.momentum_lookback + 2:
                continue
            if "is_trading" in hist.columns and not hist["is_trading"].iloc[-1]:
                continue

            fundamentals = fundamentals_dict.get(ticker, {})
            factor_scores = self._calculate_composite_factor_score(ticker, df, date, fundamentals, self.current_weights)
            close_today = hist["Close"].iloc[-1]

            candidates.append({
                "ticker": ticker,
                "score": factor_scores["composite"],
                "price": close_today,
                "factor_scores": factor_scores
            })

        adjusted = self._adjust_factor_weights_by_regime(universe_prices, date, positions, fundamentals_dict)
        protected = self._apply_crash_protection(adjusted)
        self.current_weights = protected

        for c in candidates:
            ticker = c["ticker"]
            df = universe_prices[ticker]
            fundamentals = fundamentals_dict.get(ticker, {})
            fs = self._calculate_composite_factor_score(ticker, df, date, fundamentals, self.current_weights)
            c["score"] = fs["composite"]
            c["factor_scores"] = fs

        is_alert, crowd_metrics = self._check_crowding_alert(universe_prices, date, positions)
        target_positions = max(self.min_positions, self.max_positions // 2) if is_alert else self.max_positions

        candidates.sort(key=lambda x: x["score"], reverse=True)
        selected = candidates[:target_positions]

        for c in selected:
            c["position_value"] = current_portfolio_value / target_positions if target_positions > 0 else 0.0

        selected = self._apply_sector_neutral(selected, current_portfolio_value, fundamentals_dict)
        selected = self._apply_turnover_control(selected, positions, current_portfolio_value)

        selected_tickers = {c["ticker"] for c in selected}

        for ticker in list(positions.keys()):
            if ticker not in selected_tickers:
                qty = positions[ticker].qty
                orders.append(Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=-qty,
                    metadata={"reason": "rebalance_exit"}
                ))

        for c in selected:
            ticker = c["ticker"]
            price = c["price"]
            target_value = c["position_value"]

            if price <= 0:
                continue

            target_shares = int(target_value / price)
            if target_shares <= 0:
                continue

            current_shares = positions[ticker].qty if ticker in positions else 0
            delta = target_shares - current_shares
            if delta == 0:
                continue

            trading_cost = self._calculate_trading_cost(abs(delta) * price)

            orders.append(Order(
                ticker=ticker,
                order_type="MARKET",
                quantity=delta,
                metadata={
                    "reason": "factor_rebalance",
                    "composite_score": c["score"],
                    "factor_scores": c["factor_scores"],
                    "factor_weights": self.current_weights,
                    "is_crowding_alert": is_alert,
                    "crowding_metrics": crowd_metrics,
                    "trading_cost": trading_cost
                }
            ))

        # 修正：取代 random
        self._update_factor_performance_history_from_realized(current_portfolio_value)
        self.last_factor_weights_snapshot = self.current_weights.copy()

        return orders