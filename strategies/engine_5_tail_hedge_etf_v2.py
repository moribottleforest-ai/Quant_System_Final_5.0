# -*- coding: utf-8 -*-
"""
Engine 5: Defensive Overlay v2.0（修正版）
ETF-Only, Long-Only

修正重點：
1) VIX hysteresis（防 39-41 / 59-61 拉鋸重覆觸發）
2) Monetization lock（40/60 各只觸發一次，直到回 calm reset）
3) CapitalRelease idempotent（release_id + processed）
4) 保持原有對外 API 相容
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
from backtest.universal_backtester import BaseStrategy, Order


class VIXRegime(Enum):
    CALM = "calm"
    ELEVATED = "elevated"
    CRISIS = "crisis"
    EXTREME = "extreme"


class SleeveType(Enum):
    DEFENSIVE_CONVEXITY = "defensive_convexity"
    CRISIS_DIVERSIFIER = "crisis_diversifier"
    TAIL_ETF = "tail_etf"


@dataclass
class SleeveConfig:
    name: str
    sleeve_type: SleeveType
    tickers: List[str]
    ticker_weights: Dict[str, float]
    weight_calm: float = 0.0
    weight_elevated: float = 0.0
    weight_crisis: float = 0.0
    weight_extreme: float = 0.0
    max_single_etf_weight: float = 0.05
    enabled: bool = True


@dataclass
class DefensivePosition:
    ticker: str
    sleeve: str
    entry_price: float
    entry_date: pd.Timestamp
    quantity: int
    target_weight: float
    current_value: float = 0.0
    pnl_pct: float = 0.0


@dataclass
class MonetizationEvent:
    date: pd.Timestamp
    trigger: str
    action: str
    capital_released: float
    tickers_affected: List[str]
    vix_level: float


@dataclass
class CapitalRelease:
    date: pd.Timestamp
    amount: float
    source: str
    trigger: str
    priority: str
    release_id: str = ""
    processed: bool = False


class DefensiveOverlayEngineV2(BaseStrategy):
    def __init__(
        self,
        defensive_tickers: Dict[str, float] = None,
        defensive_weight_calm: float = 0.03,
        defensive_weight_elevated: float = 0.10,
        defensive_max_single: float = 0.08,

        crisis_tickers: Dict[str, float] = None,
        crisis_weight_calm: float = 0.01,
        crisis_weight_elevated: float = 0.05,
        crisis_max_single: float = 0.05,

        tail_enabled: bool = False,
        tail_tickers: Dict[str, float] = None,
        tail_weight_calm: float = 0.005,
        tail_weight_elevated: float = 0.02,
        tail_max_single: float = 0.03,

        vix_calm_upper: float = 25.0,
        vix_elevated_upper: float = 40.0,
        vix_extreme_lower: float = 60.0,

        monetize_at_vix_40: float = 0.50,
        monetize_at_vix_60: float = 0.75,

        rebalance_calm_freq: str = "weekly",
        rebalance_elevated_freq: str = "3day",

        max_total_weight: float = 0.15,
        risk_budget_pct: float = 0.013,

        recovery_ramp_days: int = 10,
        recovery_ramp_step: float = 0.10,

        vix_ticker: str = "VIX",
        vix_ma_period: int = 10,

        use_sleeve_stop_loss: bool = True,
        sleeve_stop_loss_pct: float = 0.08,
    ):
        super().__init__("DefensiveOverlay_v2_LongOnly")

        self.defensive_tickers = defensive_tickers or {"TLT": 0.40, "GLD": 0.35, "SHY": 0.25}
        self.defensive_weight_calm = defensive_weight_calm
        self.defensive_weight_elevated = defensive_weight_elevated
        self.defensive_max_single = defensive_max_single

        self.crisis_tickers = crisis_tickers or {"DBMF": 0.50, "KMLM": 0.50}
        self.crisis_weight_calm = crisis_weight_calm
        self.crisis_weight_elevated = crisis_weight_elevated
        self.crisis_max_single = crisis_max_single

        self.tail_enabled = tail_enabled
        self.tail_tickers = tail_tickers or {"TAIL": 1.0}
        self.tail_weight_calm = tail_weight_calm
        self.tail_weight_elevated = tail_weight_elevated
        self.tail_max_single = tail_max_single

        self.vix_calm_upper = vix_calm_upper
        self.vix_elevated_upper = vix_elevated_upper
        self.vix_extreme_lower = vix_extreme_lower

        self.monetize_at_vix_40 = monetize_at_vix_40
        self.monetize_at_vix_60 = monetize_at_vix_60

        self.rebalance_calm_freq = rebalance_calm_freq
        self.rebalance_elevated_freq = rebalance_elevated_freq

        self.max_total_weight = max_total_weight
        self.risk_budget_pct = risk_budget_pct

        self.recovery_ramp_days = recovery_ramp_days
        self.recovery_ramp_step = recovery_ramp_step

        self.vix_ticker = vix_ticker
        self.vix_ma_period = vix_ma_period

        self.use_sleeve_stop_loss = use_sleeve_stop_loss
        self.sleeve_stop_loss_pct = sleeve_stop_loss_pct

        # 新增：hysteresis 門檻（可調）
        self.vix_enter_crisis = 41.0
        self.vix_exit_crisis = 38.0
        self.vix_enter_extreme = 61.0
        self.vix_exit_extreme = 58.0

        self.sleeves: Dict[str, SleeveConfig] = self._build_sleeve_configs()

        self.current_regime: VIXRegime = VIXRegime.CALM
        self.previous_regime: VIXRegime = VIXRegime.CALM
        self.active_positions: Dict[str, DefensivePosition] = {}
        self.monetization_history: List[MonetizationEvent] = []
        self.capital_releases: List[CapitalRelease] = []
        self.last_rebalance_date: Optional[pd.Timestamp] = None
        self.regime_entry_date: Optional[pd.Timestamp] = None
        self.recovery_progress: float = 0.0
        self.vix_history: List[float] = []
        self.regime_history: List[Dict] = []

        # 新增：單次 monetization lock
        self.has_monetized_40 = False
        self.has_monetized_60 = False

    def _build_sleeve_configs(self) -> Dict[str, SleeveConfig]:
        sleeves: Dict[str, SleeveConfig] = {}

        sleeves["defensive_convexity"] = SleeveConfig(
            name="Defensive Convexity",
            sleeve_type=SleeveType.DEFENSIVE_CONVEXITY,
            tickers=list(self.defensive_tickers.keys()),
            ticker_weights=self.defensive_tickers.copy(),
            weight_calm=self.defensive_weight_calm,
            weight_elevated=self.defensive_weight_elevated,
            weight_crisis=self.defensive_weight_elevated * (1 - self.monetize_at_vix_40),
            weight_extreme=self.defensive_weight_elevated * (1 - self.monetize_at_vix_60),
            max_single_etf_weight=self.defensive_max_single,
            enabled=True
        )

        sleeves["crisis_diversifier"] = SleeveConfig(
            name="Crisis Diversifier",
            sleeve_type=SleeveType.CRISIS_DIVERSIFIER,
            tickers=list(self.crisis_tickers.keys()),
            ticker_weights=self.crisis_tickers.copy(),
            weight_calm=self.crisis_weight_calm,
            weight_elevated=self.crisis_weight_elevated,
            weight_crisis=self.crisis_weight_elevated * (1 - self.monetize_at_vix_40),
            weight_extreme=self.crisis_weight_elevated * (1 - self.monetize_at_vix_60),
            max_single_etf_weight=self.crisis_max_single,
            enabled=True
        )

        sleeves["tail_etf"] = SleeveConfig(
            name="Tail ETF",
            sleeve_type=SleeveType.TAIL_ETF,
            tickers=list(self.tail_tickers.keys()),
            ticker_weights=self.tail_tickers.copy(),
            weight_calm=self.tail_weight_calm,
            weight_elevated=self.tail_weight_elevated,
            weight_crisis=self.tail_weight_elevated * (1 - self.monetize_at_vix_40),
            weight_extreme=self.tail_weight_elevated * (1 - self.monetize_at_vix_60),
            max_single_etf_weight=self.tail_max_single,
            enabled=self.tail_enabled
        )
        return sleeves

    def reset(self):
        self.current_regime = VIXRegime.CALM
        self.previous_regime = VIXRegime.CALM
        self.active_positions = {}
        self.monetization_history = []
        self.capital_releases = []
        self.last_rebalance_date = None
        self.regime_entry_date = None
        self.recovery_progress = 0.0
        self.vix_history = []
        self.regime_history = []
        self.has_monetized_40 = False
        self.has_monetized_60 = False

    def _get_vix(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        if self.vix_ticker not in universe_prices:
            return 15.0
        df = universe_prices[self.vix_ticker]
        if date not in df.index:
            return 15.0
        hist = df.loc[:date]
        if len(hist) < 2:
            return 15.0
        vix = hist["Close"].iloc[-2]
        return float(vix) if not pd.isna(vix) else 15.0

    def _get_vix_ma(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        if self.vix_ticker not in universe_prices:
            return 15.0
        df = universe_prices[self.vix_ticker]
        if date not in df.index:
            return 15.0
        hist = df.loc[:date, "Close"]
        if len(hist) < self.vix_ma_period + 1:
            return float(hist.iloc[-2]) if len(hist) >= 2 else 15.0
        ma = hist.iloc[-self.vix_ma_period - 1:-1].mean()
        return float(ma) if not pd.isna(ma) else 15.0

    def _classify_regime(self, vix: float) -> VIXRegime:
        # hysteresis for EXTREME
        if self.current_regime == VIXRegime.EXTREME and vix > self.vix_exit_extreme:
            return VIXRegime.EXTREME
        if vix >= self.vix_enter_extreme:
            return VIXRegime.EXTREME

        # hysteresis for CRISIS
        if self.current_regime == VIXRegime.CRISIS and vix > self.vix_exit_crisis:
            return VIXRegime.CRISIS
        if vix >= self.vix_enter_crisis:
            return VIXRegime.CRISIS

        if vix > self.vix_calm_upper:
            return VIXRegime.ELEVATED
        return VIXRegime.CALM

    def _detect_regime_transition(self, new_regime: VIXRegime, date: pd.Timestamp) -> Optional[str]:
        old = self.current_regime
        if old == new_regime:
            return None
        return f"{old.value}_to_{new_regime.value}"

    def _get_sleeve_target_weight(self, sleeve: SleeveConfig, regime: VIXRegime) -> float:
        if not sleeve.enabled:
            return 0.0
        if regime == VIXRegime.CALM:
            return sleeve.weight_calm
        if regime == VIXRegime.ELEVATED:
            return sleeve.weight_elevated
        if regime == VIXRegime.CRISIS:
            return sleeve.weight_crisis
        return sleeve.weight_extreme

    def _apply_recovery_ramp(self, target_weight: float, date: pd.Timestamp) -> float:
        if self.previous_regime in (VIXRegime.CRISIS, VIXRegime.EXTREME) and self.current_regime == VIXRegime.CALM:
            if self.regime_entry_date is not None:
                days_in_regime = max(0, (date - self.regime_entry_date).days)
                self.recovery_progress = min(1.0, days_in_regime / max(1, self.recovery_ramp_days))
            else:
                self.recovery_progress = min(1.0, self.recovery_progress + self.recovery_ramp_step)
            return target_weight * self.recovery_progress
        return target_weight

    def _execute_monetization(
        self,
        date: pd.Timestamp,
        vix: float,
        transition: str,
        positions: Dict,
        current_portfolio_value: float
    ) -> Tuple[List[Order], float]:
        orders: List[Order] = []
        capital_released = 0.0
        tickers_affected: List[str] = []

        reduce_pct = None
        trigger = ""
        action = ""

        if self.current_regime == VIXRegime.CRISIS:
            if self.has_monetized_40:
                return [], 0.0
            reduce_pct = self.monetize_at_vix_40
            trigger = "vix_40_cross"
            action = f"reduce_{int(reduce_pct * 100)}"
            self.has_monetized_40 = True

        elif self.current_regime == VIXRegime.EXTREME:
            if self.has_monetized_60:
                return [], 0.0
            reduce_pct = self.monetize_at_vix_60
            trigger = "vix_60_cross"
            action = f"reduce_{int(reduce_pct * 100)}"
            self.has_monetized_60 = True
        else:
            return [], 0.0

        for ticker in list(self.active_positions.keys()):
            if ticker not in positions:
                continue
            pos = positions[ticker]
            qty = pos.qty
            if qty <= 0:
                continue

            reduce_qty = int(qty * reduce_pct)
            if reduce_qty <= 0:
                continue

            price = pos.avg_price
            ap = self.active_positions.get(ticker)
            if ap and ap.current_value > 0:
                price = ap.current_value / max(1, qty)

            released = reduce_qty * price
            capital_released += released
            tickers_affected.append(ticker)

            orders.append(
                Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=-reduce_qty,
                    metadata={
                        "reason": f"monetization_{action}",
                        "trigger": trigger,
                        "vix": vix,
                        "reduce_pct": reduce_pct,
                        "capital_released": released
                    }
                )
            )

            remain = qty - reduce_qty
            if remain <= 0:
                del self.active_positions[ticker]
            else:
                self.active_positions[ticker].quantity = remain

        if capital_released > 0:
            self.monetization_history.append(
                MonetizationEvent(
                    date=date,
                    trigger=trigger,
                    action=action,
                    capital_released=capital_released,
                    tickers_affected=tickers_affected,
                    vix_level=vix
                )
            )

            self.capital_releases.append(
                CapitalRelease(
                    date=date,
                    amount=capital_released,
                    source="engine_5_monetization",
                    trigger=trigger,
                    priority="core_rebalance" if vix > 50 else "opportunistic",
                    release_id=f"{date.strftime('%Y%m%d')}_{trigger}_{len(self.capital_releases)+1}",
                    processed=False
                )
            )

        return orders, capital_released

    def _should_rebalance(self, date: pd.Timestamp, regime: VIXRegime) -> bool:
        if self.last_rebalance_date is None:
            return True
        days_since = (date - self.last_rebalance_date).days

        if regime in (VIXRegime.CRISIS, VIXRegime.EXTREME):
            return True
        if regime == VIXRegime.ELEVATED:
            return days_since >= 3

        if self.rebalance_calm_freq == "weekly":
            return date.weekday() == 0 and days_since >= 5
        if self.rebalance_calm_freq == "biweekly":
            return date.weekday() == 0 and days_since >= 12
        return date.weekday() == 0

    def _check_risk_budget(
        self,
        sleeve: SleeveConfig,
        ticker: str,
        target_weight: float,
        universe_prices: Dict[str, pd.DataFrame],
        date: pd.Timestamp,
        current_portfolio_value: float
    ) -> float:
        if ticker not in universe_prices:
            return target_weight
        df = universe_prices[ticker]
        if date not in df.index:
            return target_weight
        hist = df.loc[:date, "Close"]
        if len(hist) < 22:
            return target_weight

        returns = hist.pct_change().iloc[-22:-1]
        vol = returns.std() * np.sqrt(252)
        if pd.isna(vol) or vol <= 0:
            return target_weight

        max_weight_by_risk = self.risk_budget_pct / vol
        adjusted = min(target_weight, max_weight_by_risk)
        adjusted = min(adjusted, sleeve.max_single_etf_weight)
        return adjusted

    def _check_stop_losses(self, date: pd.Timestamp, universe_prices: Dict[str, pd.DataFrame], positions: Dict) -> List[Order]:
        orders: List[Order] = []
        if not self.use_sleeve_stop_loss:
            return orders

        for ticker in list(self.active_positions.keys()):
            if ticker not in positions:
                del self.active_positions[ticker]
                continue
            if ticker not in universe_prices or date not in universe_prices[ticker].index:
                continue

            hist = universe_prices[ticker].loc[:date]
            if len(hist) < 2:
                continue

            ap = self.active_positions[ticker]
            px = hist["Close"].iloc[-2]
            stop_px = ap.entry_price * (1 - self.sleeve_stop_loss_pct)

            if px <= stop_px:
                qty = positions[ticker].qty
                pnl = (px / ap.entry_price) - 1.0
                orders.append(
                    Order(
                        ticker=ticker,
                        order_type="MARKET",
                        quantity=-qty,
                        metadata={
                            "reason": "defensive_stop_loss",
                            "sleeve": ap.sleeve,
                            "entry_price": ap.entry_price,
                            "stop_price": stop_px,
                            "current_price": px,
                            "pnl_pct": pnl
                        }
                    )
                )
                del self.active_positions[ticker]
        return orders

    def _calculate_target_positions(
        self,
        date: pd.Timestamp,
        regime: VIXRegime,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float
    ) -> Dict[str, Dict]:
        targets: Dict[str, Dict] = {}
        total_used = 0.0

        for sleeve_name, sleeve in self.sleeves.items():
            if not sleeve.enabled:
                continue

            sleeve_weight = self._get_sleeve_target_weight(sleeve, regime)
            sleeve_weight = self._apply_recovery_ramp(sleeve_weight, date)
            if sleeve_weight <= 0:
                continue

            for ticker, intra_w in sleeve.ticker_weights.items():
                if ticker not in universe_prices or date not in universe_prices[ticker].index:
                    continue
                hist = universe_prices[ticker].loc[:date]
                if len(hist) < 2:
                    continue

                price = hist["Close"].iloc[-2]
                if pd.isna(price) or price <= 0:
                    continue

                raw_w = sleeve_weight * intra_w
                adj_w = self._check_risk_budget(sleeve, ticker, raw_w, universe_prices, date, current_portfolio_value)

                if total_used + adj_w > self.max_total_weight:
                    adj_w = max(0.0, self.max_total_weight - total_used)
                if adj_w <= 0:
                    continue

                target_value = current_portfolio_value * adj_w
                target_shares = int(target_value / price)
                if target_shares <= 0:
                    continue

                total_used += adj_w
                targets[ticker] = {
                    "target_shares": target_shares,
                    "target_weight": adj_w,
                    "sleeve": sleeve_name,
                    "price": price
                }

        return targets

    def on_bar(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        orders: List[Order] = []

        vix = self._get_vix(universe_prices, date)
        vix_ma = self._get_vix_ma(universe_prices, date)
        self.vix_history.append(vix)

        new_regime = self._classify_regime(vix)
        transition = self._detect_regime_transition(new_regime, date)

        if transition is not None:
            self.regime_history.append({
                "date": date,
                "from": self.current_regime.value,
                "to": new_regime.value,
                "vix": vix,
                "transition": transition
            })
            self.previous_regime = self.current_regime
            self.current_regime = new_regime
            self.regime_entry_date = date

            # 回 calm reset 鎖
            if new_regime == VIXRegime.CALM:
                self.recovery_progress = 0.0
                self.has_monetized_40 = False
                self.has_monetized_60 = False

        if transition is not None:
            monetize_orders, _ = self._execute_monetization(date, vix, transition, positions, current_portfolio_value)
            orders.extend(monetize_orders)

        for ticker in list(self.active_positions.keys()):
            if ticker not in positions:
                del self.active_positions[ticker]
                continue
            if ticker in universe_prices and date in universe_prices[ticker].index:
                hist = universe_prices[ticker].loc[:date]
                if len(hist) >= 2:
                    px = hist["Close"].iloc[-2]
                    ap = self.active_positions[ticker]
                    ap.current_value = positions[ticker].qty * px
                    ap.pnl_pct = (px / ap.entry_price) - 1.0

        orders.extend(self._check_stop_losses(date, universe_prices, positions))

        if not self._should_rebalance(date, self.current_regime):
            return orders
        self.last_rebalance_date = date

        targets = self._calculate_target_positions(date, self.current_regime, universe_prices, current_portfolio_value)

        for ticker in list(self.active_positions.keys()):
            if ticker not in targets:
                if ticker in positions:
                    qty = positions[ticker].qty
                    orders.append(
                        Order(
                            ticker=ticker,
                            order_type="MARKET",
                            quantity=-qty,
                            metadata={
                                "reason": "defensive_exit_not_in_target",
                                "regime": self.current_regime.value,
                                "vix": vix
                            }
                        )
                    )
                del self.active_positions[ticker]

        for ticker, t in targets.items():
            target_shares = t["target_shares"]
            price = t["price"]
            sleeve = t["sleeve"]
            target_weight = t["target_weight"]

            current_shares = positions[ticker].qty if ticker in positions else 0
            delta = target_shares - current_shares
            if delta == 0:
                continue

            if delta > 0:
                required_cash = delta * price * 1.001
                if required_cash > cash:
                    delta = int(cash * 0.95 / price)
                    if delta <= 0:
                        continue
                    target_shares = current_shares + delta
                cash -= delta * price

            if delta > 0:
                if ticker not in self.active_positions:
                    self.active_positions[ticker] = DefensivePosition(
                        ticker=ticker,
                        sleeve=sleeve,
                        entry_price=price,
                        entry_date=date,
                        quantity=target_shares,
                        target_weight=target_weight,
                        current_value=target_shares * price,
                        pnl_pct=0.0
                    )
                else:
                    ap = self.active_positions[ticker]
                    total_cost = ap.entry_price * ap.quantity + price * delta
                    ap.quantity = target_shares
                    ap.entry_price = total_cost / target_shares if target_shares > 0 else price
                    ap.target_weight = target_weight
            else:
                if ticker in self.active_positions:
                    self.active_positions[ticker].quantity = target_shares
                    self.active_positions[ticker].target_weight = target_weight
                    if target_shares <= 0:
                        del self.active_positions[ticker]

            orders.append(
                Order(
                    ticker=ticker,
                    order_type="MARKET",
                    quantity=delta,
                    metadata={
                        "reason": "defensive_rebalance",
                        "sleeve": sleeve,
                        "target_weight": target_weight,
                        "target_shares": target_shares,
                        "current_shares": current_shares,
                        "regime": self.current_regime.value,
                        "vix": vix,
                        "vix_ma": vix_ma
                    }
                )
            )

        return orders

    # ===== Public API =====

    def get_pending_capital_releases(self) -> List[CapitalRelease]:
        return [r for r in self.capital_releases if not r.processed]

    def acknowledge_capital_release(self, release: CapitalRelease):
        for r in self.capital_releases:
            if r.release_id == release.release_id:
                r.processed = True
                break

    def get_current_regime(self) -> Dict:
        return {
            "regime": self.current_regime.value,
            "previous_regime": self.previous_regime.value,
            "regime_entry_date": self.regime_entry_date,
            "vix_current": self.vix_history[-1] if self.vix_history else None,
            "recovery_progress": self.recovery_progress
        }

    def get_sleeve_allocations(self) -> Dict[str, Dict]:
        out = {}
        for sleeve_name, sleeve in self.sleeves.items():
            target_weight = self._get_sleeve_target_weight(sleeve, self.current_regime)
            actual_weight = 0.0
            pos_list = []
            for ticker, ap in self.active_positions.items():
                if ap.sleeve == sleeve_name:
                    actual_weight += ap.target_weight
                    pos_list.append({
                        "ticker": ticker,
                        "weight": ap.target_weight,
                        "pnl_pct": ap.pnl_pct
                    })
            out[sleeve_name] = {
                "name": sleeve.name,
                "enabled": sleeve.enabled,
                "target_weight": target_weight,
                "actual_weight": actual_weight,
                "positions": pos_list,
                "tickers": sleeve.tickers
            }
        return out

    def get_monetization_history(self) -> List[Dict]:
        return [
            {
                "date": e.date,
                "trigger": e.trigger,
                "action": e.action,
                "capital_released": e.capital_released,
                "tickers_affected": e.tickers_affected,
                "vix_level": e.vix_level
            }
            for e in self.monetization_history
        ]

    def get_status_report(self) -> Dict:
        total_def_val = sum(ap.current_value for ap in self.active_positions.values())
        return {
            "strategy": self.name,
            "mode": "LONG-ONLY",
            "vix_regime": self.current_regime.value,
            "vix_current": self.vix_history[-1] if self.vix_history else None,
            "regime_entry_date": self.regime_entry_date,
            "sleeves": self.get_sleeve_allocations(),
            "active_positions": len(self.active_positions),
            "total_defensive_value": total_def_val,
            "monetization_events": len(self.monetization_history),
            "total_capital_released": sum(e.capital_released for e in self.monetization_history),
            "pending_releases": len([r for r in self.capital_releases if not r.processed]),
            "recovery_progress": self.recovery_progress,
            "regime_transitions": len(self.regime_history)
        }