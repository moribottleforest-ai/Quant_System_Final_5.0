# -*- coding: utf-8 -*-
"""
Orchestrator v1.1 — 五引擎總指揮（修正版）

修正重點：
1) Risk state 更新前置（風控要用當日最新狀態）
2) _should_rebalance monthly 改 period 比較（避免 day<=3 漏月）
3) conflict netting 加入 current position 下限保護（唔會產生超賣）
4) capital release 分配正規化（防止 release_to_engines 權重和 ≠ 1）
5) regime pending 在確認後 reset，避免殘留
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict
from backtest.universal_backtester import BaseStrategy, Order


class MarketRegime(Enum):
    RISK_ON = "risk_on"
    NORMAL = "normal"
    RISK_OFF = "risk_off"
    CRISIS = "crisis"


class ConflictResolution(Enum):
    MERGE = "merge"
    PRIORITY = "priority"
    NET = "net"
    BLOCK = "block"


@dataclass
class EngineAllocation:
    engine_id: str
    base_weight: float
    regime_weight: float
    allocated_capital: float
    is_active: bool = True
    is_halted: bool = False
    halt_reason: str = ""


@dataclass
class PortfolioRiskState:
    total_value: float = 0.0
    cash: float = 0.0
    cash_pct: float = 0.0
    invested_pct: float = 0.0
    peak_value: float = 0.0
    current_drawdown: float = 0.0
    max_drawdown: float = 0.0
    total_positions: int = 0
    largest_position_pct: float = 0.0
    top5_concentration: float = 0.0
    regime: MarketRegime = MarketRegime.NORMAL
    vix: float = 15.0


@dataclass
class RebalanceAction:
    date: pd.Timestamp
    engine_id: str
    action: str
    old_weight: float
    new_weight: float
    capital_delta: float
    reason: str


@dataclass
class ConflictRecord:
    date: pd.Timestamp
    ticker: str
    engines_involved: List[str]
    orders_before: List[Dict]
    resolution: str
    orders_after: List[Dict]


DEFAULT_WEIGHT_PROFILES: Dict[str, Dict[str, float]] = {
    "risk_on": {
        "engine_1": 0.40, "engine_2": 0.15, "engine_3": 0.25, "engine_4": 0.17, "engine_5": 0.03,
    },
    "normal": {
        "engine_1": 0.35, "engine_2": 0.20, "engine_3": 0.25, "engine_4": 0.15, "engine_5": 0.05,
    },
    "risk_off": {
        "engine_1": 0.25, "engine_2": 0.25, "engine_3": 0.20, "engine_4": 0.10, "engine_5": 0.15,
        "cash_reserve": 0.05,
    },
    "crisis": {
        "engine_1": 0.20, "engine_2": 0.25, "engine_3": 0.20, "engine_4": 0.05, "engine_5": 0.15,
        "cash_reserve": 0.15,
    },
}


class Orchestrator:
    def __init__(
        self,
        engines: Optional[Dict[str, BaseStrategy]] = None,
        weight_profiles: Optional[Dict] = None,

        vix_ticker: str = "VIX",
        vix_risk_on_upper: float = 20.0,
        vix_normal_upper: float = 25.0,
        vix_risk_off_upper: float = 40.0,

        trend_ticker: str = "SPY",
        trend_ma_fast: int = 50,
        trend_ma_slow: int = 200,

        rebalance_frequency: str = "weekly",
        rebalance_threshold: float = 0.03,
        force_rebalance_on_regime_change: bool = True,

        max_portfolio_drawdown: float = 0.20,
        drawdown_reduce_trigger: float = 0.15,
        drawdown_reduce_pct: float = 0.30,
        min_cash_pct: float = 0.05,
        max_single_ticker_pct: float = 0.08,
        max_top5_concentration: float = 0.30,
        max_total_positions: int = 50,

        release_to_engines: Optional[Dict[str, float]] = None,
        release_cash_reserve_pct: float = 0.20,

        conflict_strategy: ConflictResolution = ConflictResolution.NET,
        engine_priority: Optional[Dict[str, int]] = None,

        regime_confirm_days: int = 2,
        regime_ma_period: int = 5,
    ):
        self.engines = engines or {}
        self.weight_profiles = weight_profiles or DEFAULT_WEIGHT_PROFILES

        self.vix_ticker = vix_ticker
        self.vix_risk_on_upper = vix_risk_on_upper
        self.vix_normal_upper = vix_normal_upper
        self.vix_risk_off_upper = vix_risk_off_upper

        self.trend_ticker = trend_ticker
        self.trend_ma_fast = trend_ma_fast
        self.trend_ma_slow = trend_ma_slow

        self.rebalance_frequency = rebalance_frequency
        self.rebalance_threshold = rebalance_threshold
        self.force_rebalance_on_regime_change = force_rebalance_on_regime_change

        self.max_portfolio_drawdown = max_portfolio_drawdown
        self.drawdown_reduce_trigger = drawdown_reduce_trigger
        self.drawdown_reduce_pct = drawdown_reduce_pct
        self.min_cash_pct = min_cash_pct
        self.max_single_ticker_pct = max_single_ticker_pct
        self.max_top5_concentration = max_top5_concentration
        self.max_total_positions = max_total_positions

        self.release_to_engines = release_to_engines or {
            "engine_1": 0.30,
            "engine_2": 0.25,
            "engine_3": 0.25,
            "engine_4": 0.00,
        }
        self.release_cash_reserve_pct = release_cash_reserve_pct

        self.conflict_strategy = conflict_strategy
        self.engine_priority = engine_priority or {
            "engine_5": 5, "engine_1": 4, "engine_3": 3, "engine_2": 2, "engine_4": 1
        }

        self.regime_confirm_days = regime_confirm_days
        self.regime_ma_period = regime_ma_period

        self.current_regime = MarketRegime.NORMAL
        self.previous_regime = MarketRegime.NORMAL
        self.regime_entry_date: Optional[pd.Timestamp] = None
        self.pending_regime: Optional[MarketRegime] = None
        self.pending_regime_days: int = 0

        self.allocations: Dict[str, EngineAllocation] = {}
        self.risk_state = PortfolioRiskState()
        self.last_rebalance_date: Optional[pd.Timestamp] = None

        self.regime_history: List[Dict] = []
        self.rebalance_history: List[RebalanceAction] = []
        self.conflict_history: List[ConflictRecord] = []
        self.release_history: List[Dict] = []
        self.daily_snapshots: List[Dict] = []

    def register_engine(self, engine_id: str, engine: BaseStrategy):
        self.engines[engine_id] = engine

    def register_all_engines(
        self,
        engine_1: BaseStrategy,
        engine_2: BaseStrategy,
        engine_3: BaseStrategy,
        engine_4: BaseStrategy,
        engine_5: BaseStrategy,
    ):
        self.engines = {
            "engine_1": engine_1,
            "engine_2": engine_2,
            "engine_3": engine_3,
            "engine_4": engine_4,
            "engine_5": engine_5,
        }

    def _get_vix(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        if self.vix_ticker not in universe_prices:
            return 15.0
        df = universe_prices[self.vix_ticker]
        if date not in df.index:
            return 15.0
        hist = df.loc[:date, "Close"]
        if len(hist) < 2:
            return 15.0
        vix = hist.iloc[-2]
        return float(vix) if not pd.isna(vix) else 15.0

    def _get_trend_signal(self, universe_prices: Dict[str, pd.DataFrame], date: pd.Timestamp) -> int:
        if self.trend_ticker not in universe_prices:
            return 0
        df = universe_prices[self.trend_ticker]
        if date not in df.index:
            return 0
        hist = df.loc[:date, "Close"]
        if len(hist) < self.trend_ma_slow + 1:
            return 0

        ma_fast = hist.iloc[-self.trend_ma_fast - 1:-1].mean()
        ma_slow = hist.iloc[-self.trend_ma_slow - 1:-1].mean()

        if pd.isna(ma_fast) or pd.isna(ma_slow):
            return 0
        if ma_fast > ma_slow * 1.01:
            return 1
        if ma_fast < ma_slow * 0.99:
            return -1
        return 0

    def _classify_regime(self, vix: float, trend: int) -> MarketRegime:
        if vix > self.vix_risk_off_upper:
            return MarketRegime.CRISIS
        elif vix > self.vix_normal_upper:
            return MarketRegime.RISK_OFF
        elif vix <= self.vix_risk_on_upper and trend >= 1:
            return MarketRegime.RISK_ON
        else:
            return MarketRegime.NORMAL

    def _confirm_regime_change(self, new_regime: MarketRegime, date: pd.Timestamp) -> bool:
        if new_regime == MarketRegime.CRISIS:
            return True
        if self.pending_regime == new_regime:
            self.pending_regime_days += 1
        else:
            self.pending_regime = new_regime
            self.pending_regime_days = 1
        return self.pending_regime_days >= self.regime_confirm_days

    def _get_target_weights(self, regime: MarketRegime) -> Dict[str, float]:
        profile = self.weight_profiles.get(regime.value, self.weight_profiles["normal"])
        return {k: v for k, v in profile.items() if k.startswith("engine")}

    def _allocate_capital(
        self,
        date: pd.Timestamp,
        portfolio_value: float,
        cash: float,
        regime: MarketRegime
    ) -> Dict[str, EngineAllocation]:
        target_weights = self._get_target_weights(regime)
        base_weights = self._get_target_weights(MarketRegime.NORMAL)
        allocations: Dict[str, EngineAllocation] = {}
        available_capital = portfolio_value * (1 - self.min_cash_pct)

        for engine_id, engine in self.engines.items():
            target_w = target_weights.get(engine_id, 0.0)
            base_w = base_weights.get(engine_id, 0.0)

            is_halted = False
            halt_reason = ""
            if hasattr(engine, "is_halted") and engine.is_halted():
                is_halted = True
                halt_reason = getattr(engine, "_halt_reason", "unknown")
                target_w = 0.0

            allocated = available_capital * target_w
            allocations[engine_id] = EngineAllocation(
                engine_id=engine_id,
                base_weight=base_w,
                regime_weight=target_w,
                allocated_capital=allocated,
                is_active=target_w > 0,
                is_halted=is_halted,
                halt_reason=halt_reason
            )

        self.allocations = allocations
        return allocations

    def _push_allocations_to_engines(self):
        for engine_id, alloc in self.allocations.items():
            engine = self.engines.get(engine_id)
            if engine is None:
                continue
            if hasattr(engine, "set_allocated_capital"):
                engine.set_allocated_capital(alloc.allocated_capital)

    def _process_capital_releases(self, date: pd.Timestamp, portfolio_value: float) -> List[RebalanceAction]:
        actions: List[RebalanceAction] = []

        engine_5 = self.engines.get("engine_5")
        if engine_5 is None or not hasattr(engine_5, "get_pending_capital_releases"):
            return actions

        releases = engine_5.get_pending_capital_releases()
        if not releases:
            return actions

        # 修正：正規化 release 分配權重
        alloc_keys = [k for k in self.release_to_engines.keys() if k in self.engines and k in self.allocations]
        raw_sum = sum(max(0.0, self.release_to_engines.get(k, 0.0)) for k in alloc_keys)
        if raw_sum <= 0:
            norm_weights = {k: 0.0 for k in alloc_keys}
        else:
            norm_weights = {k: max(0.0, self.release_to_engines.get(k, 0.0)) / raw_sum for k in alloc_keys}

        for release in releases:
            total_released = float(getattr(release, "amount", 0.0))
            if total_released <= 0:
                if hasattr(engine_5, "acknowledge_capital_release"):
                    engine_5.acknowledge_capital_release(release)
                continue

            cash_portion = total_released * self.release_cash_reserve_pct
            distributable = total_released - cash_portion

            for engine_id in alloc_keys:
                share_pct = norm_weights[engine_id]
                additional = distributable * share_pct
                if additional <= 0:
                    continue

                old_alloc = self.allocations[engine_id].allocated_capital
                new_alloc = old_alloc + additional
                self.allocations[engine_id].allocated_capital = new_alloc

                engine = self.engines[engine_id]
                if hasattr(engine, "set_allocated_capital"):
                    engine.set_allocated_capital(new_alloc)

                old_weight = old_alloc / portfolio_value if portfolio_value > 0 else 0.0
                new_weight = new_alloc / portfolio_value if portfolio_value > 0 else 0.0

                action = RebalanceAction(
                    date=date,
                    engine_id=engine_id,
                    action="increase",
                    old_weight=old_weight,
                    new_weight=new_weight,
                    capital_delta=additional,
                    reason=f"capital_release_{getattr(release, 'trigger', 'unknown')}"
                )
                actions.append(action)
                self.rebalance_history.append(action)

            self.release_history.append({
                "date": date,
                "total_released": total_released,
                "cash_reserved": cash_portion,
                "distributed": distributable,
                "trigger": getattr(release, "trigger", ""),
                "source": getattr(release, "source", ""),
            })

            if hasattr(engine_5, "acknowledge_capital_release"):
                engine_5.acknowledge_capital_release(release)

        return actions

    def _collect_orders(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> Dict[str, List[Order]]:
        all_orders: Dict[str, List[Order]] = {}

        for engine_id, engine in self.engines.items():
            alloc = self.allocations.get(engine_id)
            if alloc and alloc.is_halted:
                continue

            try:
                engine_cash = cash if alloc is None else min(cash, alloc.allocated_capital)

                orders = engine.on_bar(
                    date=date,
                    universe_prices=universe_prices,
                    current_portfolio_value=portfolio_value,
                    positions=positions,
                    cash=engine_cash
                )
                all_orders[engine_id] = orders or []
            except Exception as e:
                print(f"[Orchestrator] {engine_id} error: {e}")
                all_orders[engine_id] = []

        return all_orders

    def _merge_same_direction(
        self,
        ticker: str,
        engine_order_pairs: List[Tuple[str, Order]],
        direction: str
    ) -> Order:
        total_qty = sum(o.quantity for _, o in engine_order_pairs)
        engines = [eid for eid, _ in engine_order_pairs]

        merged_metadata = {
            "engines": engines,
            "merged": True,
            "direction": direction,
            "original_quantities": {eid: o.quantity for eid, o in engine_order_pairs}
        }

        highest_priority_eid = max(engines, key=lambda eid: self.engine_priority.get(eid, 0))
        for eid, o in engine_order_pairs:
            if eid == highest_priority_eid and o.metadata:
                merged_metadata.update(o.metadata)
                break

        merged_metadata["engines"] = engines
        merged_metadata["merged"] = True

        return Order(
            ticker=ticker,
            order_type="MARKET",
            quantity=total_qty,
            metadata=merged_metadata
        )

    def _resolve_buy_sell_conflict(
        self,
        date: pd.Timestamp,
        ticker: str,
        buys: List[Tuple[str, Order]],
        sells: List[Tuple[str, Order]],
        positions: Dict
    ) -> List[Order]:
        if self.conflict_strategy == ConflictResolution.NET:
            total_buy = sum(o.quantity for _, o in buys)
            total_sell = sum(o.quantity for _, o in sells)  # negative
            net = total_buy + total_sell

            if abs(net) < 1e-12:
                return []

            # 修正：不能超賣現有持倉
            if net < 0:
                cur_qty = float(getattr(positions.get(ticker, None), "qty", 0.0)) if ticker in positions else 0.0
                net = -min(abs(net), cur_qty)
                if abs(net) < 1e-12:
                    return []

            return [Order(
                ticker=ticker,
                order_type="MARKET",
                quantity=net,
                metadata={
                    "conflict_resolution": "net",
                    "buy_engines": [eid for eid, _ in buys],
                    "sell_engines": [eid for eid, _ in sells],
                    "net_quantity": net
                }
            )]

        elif self.conflict_strategy == ConflictResolution.PRIORITY:
            all_pairs = buys + sells
            winner_eid = max([eid for eid, _ in all_pairs], key=lambda eid: self.engine_priority.get(eid, 0))
            for eid, order in all_pairs:
                if eid == winner_eid:
                    # 防超賣
                    if order.quantity < 0:
                        cur_qty = float(getattr(positions.get(ticker, None), "qty", 0.0)) if ticker in positions else 0.0
                        order.quantity = -min(abs(order.quantity), cur_qty)
                        if abs(order.quantity) < 1e-12:
                            return []
                    order.metadata = order.metadata or {}
                    order.metadata["conflict_resolution"] = "priority_win"
                    order.metadata["winner_engine"] = winner_eid
                    return [order]

        elif self.conflict_strategy == ConflictResolution.BLOCK:
            return []

        return []

    def _record_conflict(
        self,
        date: pd.Timestamp,
        ticker: str,
        engine_order_pairs: List[Tuple[str, Order]],
        resolution: str,
        resolved_orders: List[Order]
    ):
        self.conflict_history.append(ConflictRecord(
            date=date,
            ticker=ticker,
            engines_involved=[eid for eid, _ in engine_order_pairs],
            orders_before=[{"engine": eid, "qty": o.quantity} for eid, o in engine_order_pairs],
            resolution=resolution,
            orders_after=[{"qty": o.quantity} for o in resolved_orders]
        ))

    def _resolve_conflicts(
        self,
        date: pd.Timestamp,
        orders_by_engine: Dict[str, List[Order]],
        positions: Dict
    ) -> List[Order]:
        ticker_orders: Dict[str, List[Tuple[str, Order]]] = defaultdict(list)
        for engine_id, orders in orders_by_engine.items():
            for order in orders:
                ticker_orders[order.ticker].append((engine_id, order))

        final_orders: List[Order] = []

        for ticker, pairs in ticker_orders.items():
            if len(pairs) == 1:
                o = pairs[0][1]
                # 防止單訂單超賣
                if o.quantity < 0:
                    cur_qty = float(getattr(positions.get(ticker, None), "qty", 0.0)) if ticker in positions else 0.0
                    o.quantity = -min(abs(o.quantity), cur_qty)
                    if abs(o.quantity) < 1e-12:
                        continue
                final_orders.append(o)
                continue

            buys = [(eid, o) for eid, o in pairs if o.quantity > 0]
            sells = [(eid, o) for eid, o in pairs if o.quantity < 0]

            if buys and not sells:
                merged = self._merge_same_direction(ticker, buys, "buy")
                final_orders.append(merged)
                self._record_conflict(date, ticker, pairs, "merge_buys", [merged])

            elif sells and not buys:
                merged = self._merge_same_direction(ticker, sells, "sell")
                # 防超賣
                cur_qty = float(getattr(positions.get(ticker, None), "qty", 0.0)) if ticker in positions else 0.0
                merged.quantity = -min(abs(merged.quantity), cur_qty)
                if abs(merged.quantity) > 1e-12:
                    final_orders.append(merged)
                self._record_conflict(date, ticker, pairs, "merge_sells", [merged] if abs(merged.quantity) > 1e-12 else [])

            else:
                resolved = self._resolve_buy_sell_conflict(date, ticker, buys, sells, positions)
                final_orders.extend(resolved)
                self._record_conflict(date, ticker, pairs, self.conflict_strategy.value, resolved)

        return final_orders

    def _update_risk_state(
        self,
        date: pd.Timestamp,
        portfolio_value: float,
        cash: float,
        positions: Dict,
        universe_prices: Dict[str, pd.DataFrame],
        vix: float
    ):
        rs = self.risk_state
        rs.total_value = portfolio_value
        rs.cash = cash
        rs.cash_pct = cash / portfolio_value if portfolio_value > 0 else 0.0
        rs.invested_pct = 1.0 - rs.cash_pct
        rs.vix = vix
        rs.regime = self.current_regime
        rs.total_positions = len(positions)

        if portfolio_value > rs.peak_value:
            rs.peak_value = portfolio_value

        if rs.peak_value > 0:
            dd = (rs.peak_value - portfolio_value) / rs.peak_value
            rs.current_drawdown = dd
            rs.max_drawdown = max(rs.max_drawdown, dd)

        rs.largest_position_pct = 0.0
        rs.top5_concentration = 0.0

        if positions and portfolio_value > 0:
            vals = []
            for ticker, pos in positions.items():
                if ticker in universe_prices and hasattr(pos, "qty"):
                    df = universe_prices[ticker]
                    if date in df.index:
                        hist = df.loc[:date]
                        if len(hist) >= 2:
                            price = hist["Close"].iloc[-2]
                            vals.append(abs(pos.qty * price))
            if vals:
                vals.sort(reverse=True)
                rs.largest_position_pct = vals[0] / portfolio_value
                rs.top5_concentration = sum(vals[:5]) / portfolio_value

    def _apply_risk_limits(
        self,
        date: pd.Timestamp,
        orders: List[Order],
        portfolio_value: float,
        positions: Dict,
        cash: float,
        universe_prices: Dict[str, pd.DataFrame]
    ) -> List[Order]:
        out: List[Order] = []

        if self.risk_state.current_drawdown >= self.max_portfolio_drawdown:
            return [o for o in orders if o.quantity < 0]

        drawdown_active = self.risk_state.current_drawdown >= self.drawdown_reduce_trigger

        for order in orders:
            if order.quantity < 0:
                # 防超賣
                cur_qty = float(getattr(positions.get(order.ticker, None), "qty", 0.0)) if order.ticker in positions else 0.0
                order.quantity = -min(abs(order.quantity), cur_qty)
                if abs(order.quantity) > 1e-12:
                    out.append(order)
                continue

            if drawdown_active:
                reduced_qty = int(order.quantity * (1 - self.drawdown_reduce_pct))
                if reduced_qty <= 0:
                    continue
                order.quantity = reduced_qty
                order.metadata = order.metadata or {}
                order.metadata["risk_reduced"] = True
                order.metadata["reduce_reason"] = "portfolio_drawdown"

            if self.risk_state.cash_pct < self.min_cash_pct and order.ticker not in positions:
                continue

            if order.ticker in positions and portfolio_value > 0 and order.ticker in universe_prices:
                df = universe_prices[order.ticker]
                if date in df.index:
                    hist = df.loc[:date]
                    if len(hist) >= 2:
                        price = hist["Close"].iloc[-2]
                        current_value = positions[order.ticker].qty * price
                        new_value = current_value + (order.quantity * price)
                        new_pct = new_value / portfolio_value
                        if new_pct > self.max_single_ticker_pct:
                            max_add_value = self.max_single_ticker_pct * portfolio_value - current_value
                            if max_add_value <= 0:
                                continue
                            order.quantity = int(max_add_value / price)
                            if order.quantity <= 0:
                                continue

            if self.risk_state.total_positions >= self.max_total_positions and order.ticker not in positions:
                continue

            out.append(order)

        return out

    def _generate_drawdown_exits(self, date: pd.Timestamp, positions: Dict) -> List[Order]:
        orders: List[Order] = []
        if self.risk_state.current_drawdown < self.drawdown_reduce_trigger:
            return orders
        if self.current_regime == MarketRegime.CRISIS:
            return orders

        for ticker, pos in positions.items():
            if not hasattr(pos, "qty") or pos.qty <= 0:
                continue
            reduce_qty = int(pos.qty * self.drawdown_reduce_pct)
            if reduce_qty <= 0:
                continue
            orders.append(Order(
                ticker=ticker,
                order_type="MARKET",
                quantity=-reduce_qty,
                metadata={
                    "engine_id": "orchestrator",
                    "reason": "portfolio_drawdown_protection",
                    "drawdown": self.risk_state.current_drawdown,
                    "threshold": self.drawdown_reduce_trigger,
                    "reduce_pct": self.drawdown_reduce_pct
                }
            ))
        return orders

    def _should_rebalance(self, date: pd.Timestamp, regime_changed: bool) -> bool:
        if regime_changed and self.force_rebalance_on_regime_change:
            return True
        if self.last_rebalance_date is None:
            return True

        if self.rebalance_frequency == "daily":
            return True
        elif self.rebalance_frequency == "weekly":
            return date.isocalendar().week != self.last_rebalance_date.isocalendar().week and date.weekday() == 0
        elif self.rebalance_frequency == "monthly":
            return date.to_period("M") != self.last_rebalance_date.to_period("M")
        else:
            return date.weekday() == 0

    def _take_snapshot(self, date: pd.Timestamp, portfolio_value: float, cash: float, orders_count: int):
        self.daily_snapshots.append({
            "date": date,
            "portfolio_value": portfolio_value,
            "cash": cash,
            "cash_pct": self.risk_state.cash_pct,
            "regime": self.current_regime.value,
            "vix": self.risk_state.vix,
            "drawdown": self.risk_state.current_drawdown,
            "max_drawdown": self.risk_state.max_drawdown,
            "total_positions": self.risk_state.total_positions,
            "largest_position_pct": self.risk_state.largest_position_pct,
            "top5_concentration": self.risk_state.top5_concentration,
            "orders_generated": orders_count,
            "allocations": {
                eid: {
                    "weight": a.regime_weight,
                    "capital": a.allocated_capital,
                    "halted": a.is_halted
                }
                for eid, a in self.allocations.items()
            },
        })

    def on_daily(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        all_orders: List[Order] = []

        # ① market state
        vix = self._get_vix(universe_prices, date)
        trend = self._get_trend_signal(universe_prices, date)

        # ② regime
        raw_regime = self._classify_regime(vix, trend)
        regime_changed = False

        if raw_regime != self.current_regime:
            if self._confirm_regime_change(raw_regime, date):
                self.previous_regime = self.current_regime
                self.current_regime = raw_regime
                self.regime_entry_date = date
                regime_changed = True

                # 修正：確認後 reset pending
                self.pending_regime = None
                self.pending_regime_days = 0

                self.regime_history.append({
                    "date": date,
                    "from": self.previous_regime.value,
                    "to": self.current_regime.value,
                    "vix": vix,
                    "trend": trend,
                })

        # ③ allocation
        if self._should_rebalance(date, regime_changed):
            self._allocate_capital(date, portfolio_value, cash, self.current_regime)
            self.last_rebalance_date = date

        # ④ push allocations
        self._push_allocations_to_engines()

        # ★ 修正：先更新 risk state，再做風控
        self._update_risk_state(date, portfolio_value, cash, positions, universe_prices, vix)

        # ⑤ collect orders
        orders_by_engine = self._collect_orders(date, universe_prices, portfolio_value, positions, cash)

        # ⑥ release
        self._process_capital_releases(date, portfolio_value)

        # ⑦ conflict
        merged_orders = self._resolve_conflicts(date, orders_by_engine, positions)

        # ⑧ risk limits
        safe_orders = self._apply_risk_limits(date, merged_orders, portfolio_value, positions, cash, universe_prices)
        all_orders.extend(safe_orders)

        # ⑨ drawdown exits
        all_orders.extend(self._generate_drawdown_exits(date, positions))

        # ⑩ snapshot
        self._take_snapshot(date, portfolio_value, cash, len(all_orders))

        return all_orders

    def get_regime(self) -> Dict:
        return {
            "regime": self.current_regime.value,
            "previous": self.previous_regime.value,
            "entry_date": self.regime_entry_date,
            "vix": self.risk_state.vix,
        }

    def get_allocations(self) -> Dict[str, Dict]:
        return {
            eid: {
                "base_weight": a.base_weight,
                "regime_weight": a.regime_weight,
                "allocated_capital": a.allocated_capital,
                "is_active": a.is_active,
                "is_halted": a.is_halted,
                "halt_reason": a.halt_reason,
            }
            for eid, a in self.allocations.items()
        }

    def get_risk_state(self) -> Dict:
        rs = self.risk_state
        return {
            "total_value": rs.total_value,
            "cash": rs.cash,
            "cash_pct": rs.cash_pct,
            "drawdown": rs.current_drawdown,
            "max_drawdown": rs.max_drawdown,
            "total_positions": rs.total_positions,
            "largest_position_pct": rs.largest_position_pct,
            "top5_concentration": rs.top5_concentration,
            "regime": rs.regime.value,
            "vix": rs.vix,
        }

    def get_engine_reports(self) -> Dict[str, Dict]:
        reports = {}
        for engine_id, engine in self.engines.items():
            if hasattr(engine, "get_status_report"):
                reports[engine_id] = engine.get_status_report()
            else:
                reports[engine_id] = {"engine_id": engine_id, "status": "no_report"}
        return reports

    def get_conflict_summary(self) -> Dict:
        return {
            "total_conflicts": len(self.conflict_history),
            "recent_5": [
                {
                    "date": c.date,
                    "ticker": c.ticker,
                    "engines": c.engines_involved,
                    "resolution": c.resolution,
                }
                for c in self.conflict_history[-5:]
            ]
        }

    def get_release_summary(self) -> Dict:
        total_released = sum(r["total_released"] for r in self.release_history) if self.release_history else 0.0
        total_distributed = sum(r["distributed"] for r in self.release_history) if self.release_history else 0.0
        return {
            "total_events": len(self.release_history),
            "total_released": total_released,
            "total_distributed": total_distributed,
            "total_cash_reserved": total_released - total_distributed,
            "events": self.release_history,
        }

    def get_full_report(self) -> Dict:
        return {
            "regime": self.get_regime(),
            "allocations": self.get_allocations(),
            "risk": self.get_risk_state(),
            "engines": self.get_engine_reports(),
            "conflicts": self.get_conflict_summary(),
            "capital_releases": self.get_release_summary(),
            "regime_transitions": len(self.regime_history),
            "total_snapshots": len(self.daily_snapshots),
        }

    def halt_engine(self, engine_id: str, reason: str = "manual"):
        if engine_id in self.engines:
            engine = self.engines[engine_id]
            if hasattr(engine, "_halted"):
                engine._halted = True
                engine._halt_reason = reason
            if engine_id in self.allocations:
                self.allocations[engine_id].is_halted = True
                self.allocations[engine_id].halt_reason = reason

    def resume_engine(self, engine_id: str):
        if engine_id in self.engines:
            engine = self.engines[engine_id]
            if hasattr(engine, "resume"):
                engine.resume()
            if engine_id in self.allocations:
                self.allocations[engine_id].is_halted = False
                self.allocations[engine_id].halt_reason = ""

    def reset(self):
        self.current_regime = MarketRegime.NORMAL
        self.previous_regime = MarketRegime.NORMAL
        self.regime_entry_date = None
        self.pending_regime = None
        self.pending_regime_days = 0
        self.allocations = {}
        self.risk_state = PortfolioRiskState()
        self.last_rebalance_date = None
        self.regime_history = []
        self.rebalance_history = []
        self.conflict_history = []
        self.release_history = []
        self.daily_snapshots = []

        for engine in self.engines.values():
            if hasattr(engine, "reset"):
                engine.reset()