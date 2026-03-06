# strategies/base.py
# -*- coding: utf-8 -*-
"""
SwingBase v2.1 — Engine 1-4 通用基底（修正版）

修正重點：
1) total_unrealized_pnl 改為 value-weighted（避免直接加 pct 失真）
2) check_common_exits 預設使用 t-1（更貼近 next-open 風格）
3) 保留原 API 相容
"""

import pandas as pd
import numpy as np
from abc import abstractmethod
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from backtest.universal_backtester import BaseStrategy, Order


@dataclass
class PositionState:
    ticker: str
    engine_id: str
    entry_price: float
    entry_date: pd.Timestamp
    stop_loss: float
    take_profit: float = float("inf")
    atr: float = 0.0
    bars: int = 0
    quantity: int = 0
    highest_since_entry: float = 0.0
    direction: int = 1
    metadata: Dict = field(default_factory=dict)

    @property
    def pnl_pct(self) -> float:
        cp = self.metadata.get("current_price", self.entry_price)
        if self.entry_price <= 0:
            return 0.0
        return (cp / self.entry_price) - 1.0

    @property
    def current_value(self) -> float:
        cp = self.metadata.get("current_price", self.entry_price)
        return self.quantity * cp


@dataclass
class EngineStats:
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    total_pnl: float = 0.0
    max_drawdown: float = 0.0
    peak_value: float = 0.0
    current_value: float = 0.0


class SwingBase(BaseStrategy):
    def __init__(
        self,
        name: str,
        engine_id: str = "unknown",
        engine_description: str = "",
        risk_per_trade: float = 0.005,
        max_position_weight: float = 0.10,
        min_price: float = 5.0,
        min_avg_dollar_vol: float = 20e6,
        min_history_bars: int = 20,
        max_hold_days: int = 30,
        use_trailing_stop: bool = False,
        trail_atr: float = 2.5,
        max_positions: int = 12,
        allocated_capital: Optional[float] = None,
        target_weight: float = 1.0,
        engine_max_drawdown: float = 0.15,
        engine_drawdown_action: str = "reduce",
        engine_drawdown_reduce_pct: float = 0.50,
    ):
        super().__init__(name)

        self.engine_id = engine_id
        self.engine_description = engine_description

        self.risk_per_trade = risk_per_trade
        self.max_position_weight = max_position_weight

        self.min_price = min_price
        self.min_avg_dollar_vol = min_avg_dollar_vol
        self.min_history_bars = min_history_bars

        self.max_hold_days = max_hold_days
        self.use_trailing_stop = use_trailing_stop
        self.trail_atr = trail_atr

        self.max_positions = max_positions

        self._allocated_capital = allocated_capital
        self.target_weight = target_weight

        self.engine_max_drawdown = engine_max_drawdown
        self.engine_drawdown_action = engine_drawdown_action
        self.engine_drawdown_reduce_pct = engine_drawdown_reduce_pct

        self.state: Dict[str, PositionState] = {}
        self.stats = EngineStats()
        self._halted = False
        self._halt_reason = ""

    def reset(self):
        self.state = {}
        self.stats = EngineStats()
        self._halted = False
        self._halt_reason = ""

    def set_allocated_capital(self, amount: float):
        self._allocated_capital = amount

    def get_effective_capital(self, portfolio_value: float) -> float:
        if self._allocated_capital is not None:
            return self._allocated_capital
        return portfolio_value * self.target_weight

    def _get_price_col(self, df: pd.DataFrame) -> str:
        return "Close" if "Close" in df.columns else "close"

    def _get_volume_col(self, df: pd.DataFrame) -> str:
        return "Volume" if "Volume" in df.columns else "volume"

    def passes_universe_filters(self, ticker: str, hist_data: pd.DataFrame) -> bool:
        if hist_data is None or len(hist_data) < self.min_history_bars:
            return False

        price_col = self._get_price_col(hist_data)
        vol_col = self._get_volume_col(hist_data)

        latest = hist_data.iloc[-1]
        if price_col not in latest.index:
            return False
        if latest[price_col] < self.min_price:
            return False

        if vol_col not in hist_data.columns:
            return False

        avg_dollar_vol = (hist_data[price_col] * hist_data[vol_col]).tail(20).mean()
        if pd.isna(avg_dollar_vol) or avg_dollar_vol < self.min_avg_dollar_vol:
            return False

        return True

    def check_common_exits(
        self,
        ticker: str,
        pos_qty: float,
        hist_data: pd.DataFrame,
        date: pd.Timestamp
    ) -> Tuple[List[Order], bool]:
        """
        修正：預設用 t-1 bar 進行 exit 判斷（更一致）
        """
        orders: List[Order] = []
        should_remove = False

        if ticker not in self.state:
            return orders, should_remove
        if hist_data is None or len(hist_data) < 2:
            return orders, should_remove

        s = self.state[ticker]

        # 優先 date 截到當日，再取昨日 bar
        if date in hist_data.index:
            hist = hist_data.loc[:date]
        else:
            hist = hist_data

        if len(hist) < 2:
            return orders, should_remove

        prev_bar = hist.iloc[-2]

        high_price = prev_bar.get("High", prev_bar.get("high", prev_bar.get("Close", prev_bar.get("close", 0))))
        low_price = prev_bar.get("Low", prev_bar.get("low", prev_bar.get("Close", prev_bar.get("close", 0))))
        close_price = prev_bar.get("Close", prev_bar.get("close", 0))

        s.metadata["current_price"] = close_price

        stop_loss = s.stop_loss
        take_profit = s.take_profit

        if self.use_trailing_stop:
            if high_price > s.highest_since_entry:
                s.highest_since_entry = high_price
            if s.atr > 0:
                trailing_stop = s.highest_since_entry - (self.trail_atr * s.atr)
                if trailing_stop > stop_loss:
                    stop_loss = trailing_stop
                    s.stop_loss = stop_loss

        if stop_loss is not None and low_price <= stop_loss:
            pnl_pct = (stop_loss / s.entry_price) - 1.0
            orders.append(self._make_exit_order(
                ticker, pos_qty, reason="stop_loss", exit_price=stop_loss, pnl_pct=pnl_pct
            ))
            self._record_trade_result(pnl_pct)
            return orders, True

        if take_profit < float("inf") and high_price >= take_profit:
            pnl_pct = (take_profit / s.entry_price) - 1.0
            orders.append(self._make_exit_order(
                ticker, pos_qty, reason="take_profit", exit_price=take_profit, pnl_pct=pnl_pct
            ))
            self._record_trade_result(pnl_pct)
            return orders, True

        s.bars += 1
        if s.bars >= self.max_hold_days:
            pnl_pct = (close_price / s.entry_price) - 1.0
            orders.append(self._make_exit_order(
                ticker, pos_qty, reason="time_stop", exit_price=close_price, pnl_pct=pnl_pct
            ))
            self._record_trade_result(pnl_pct)
            should_remove = True

        return orders, should_remove

    def compute_position_size(
        self,
        entry_price: float,
        stop_loss: float,
        portfolio_value: float,
        cash: Optional[float] = None
    ) -> int:
        if entry_price <= 0 or entry_price <= stop_loss:
            return 0

        effective_capital = self.get_effective_capital(portfolio_value)
        risk_amount = effective_capital * self.risk_per_trade
        risk_per_share = entry_price - stop_loss
        shares = int(risk_amount / risk_per_share)

        max_value = effective_capital * self.max_position_weight
        max_shares_by_weight = int(max_value / entry_price)
        shares = min(shares, max_shares_by_weight)

        if cash is not None:
            max_shares_by_cash = int(cash * 0.95 / entry_price)
            shares = min(shares, max_shares_by_cash)

        return max(0, shares)

    def _make_entry_order(
        self,
        ticker: str,
        quantity: int,
        entry_price: float,
        stop_loss: float,
        take_profit: float = float("inf"),
        atr: float = 0.0,
        signal_strength: float = 0.0,
        extra_metadata: Optional[Dict] = None
    ) -> Order:
        if quantity <= 0:
            raise ValueError(f"[{self.engine_id}] Long-Only 違規：入場 quantity 必須 > 0，收到 {quantity}")

        metadata = {
            "engine_id": self.engine_id,
            "reason": "entry",
            "direction": "long",
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "atr": atr,
            "signal_strength": signal_strength,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        return Order(ticker=ticker, order_type="MARKET", quantity=quantity, metadata=metadata)

    def _make_exit_order(
        self,
        ticker: str,
        quantity: float,
        reason: str,
        exit_price: float = 0.0,
        pnl_pct: float = 0.0,
        extra_metadata: Optional[Dict] = None
    ) -> Order:
        metadata = {
            "engine_id": self.engine_id,
            "reason": reason,
            "direction": "exit_long",
            "exit_price": exit_price,
            "pnl_pct": pnl_pct,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        return Order(
            ticker=ticker,
            order_type="MARKET",
            quantity=-abs(quantity),
            metadata=metadata
        )

    def register_position(
        self,
        ticker: str,
        entry_price: float,
        entry_date: pd.Timestamp,
        stop_loss: float,
        quantity: int,
        take_profit: float = float("inf"),
        atr: float = 0.0,
        extra_metadata: Optional[Dict] = None
    ):
        self.state[ticker] = PositionState(
            ticker=ticker,
            engine_id=self.engine_id,
            entry_price=entry_price,
            entry_date=entry_date,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr,
            bars=0,
            quantity=quantity,
            highest_since_entry=entry_price,
            direction=1,
            metadata=extra_metadata or {}
        )

    def remove_position(self, ticker: str):
        if ticker in self.state:
            del self.state[ticker]

    def has_position(self, ticker: str) -> bool:
        return ticker in self.state

    def get_open_position_count(self) -> int:
        return len(self.state)

    def has_capacity(self) -> bool:
        return self.get_open_position_count() < self.max_positions

    def _update_engine_drawdown(self, current_engine_value: float):
        if current_engine_value > self.stats.peak_value:
            self.stats.peak_value = current_engine_value

        self.stats.current_value = current_engine_value

        if self.stats.peak_value > 0:
            dd = (self.stats.peak_value - current_engine_value) / self.stats.peak_value
            if dd > self.stats.max_drawdown:
                self.stats.max_drawdown = dd

            if dd >= self.engine_max_drawdown:
                self._handle_engine_drawdown(dd)

    def _handle_engine_drawdown(self, drawdown: float):
        if self.engine_drawdown_action == "halt":
            self._halted = True
            self._halt_reason = f"Engine drawdown {drawdown:.1%} >= limit {self.engine_max_drawdown:.1%}"
        elif self.engine_drawdown_action == "reduce":
            self._halt_reason = f"Engine drawdown {drawdown:.1%}: reducing by {self.engine_drawdown_reduce_pct:.0%}"

    def is_halted(self) -> bool:
        return self._halted

    def resume(self):
        self._halted = False
        self._halt_reason = ""

    def _record_trade_result(self, pnl_pct: float):
        self.stats.total_trades += 1
        self.stats.total_pnl += pnl_pct
        if pnl_pct > 0:
            self.stats.winning_trades += 1
        else:
            self.stats.losing_trades += 1

    def get_status_report(self) -> Dict[str, Any]:
        position_details = []
        total_unrealized_pnl_value = 0.0
        total_position_value = 0.0

        for ticker, ps in self.state.items():
            current_value = ps.current_value
            entry_value = ps.quantity * ps.entry_price
            unrealized_value = current_value - entry_value

            total_unrealized_pnl_value += unrealized_value
            total_position_value += current_value

            position_details.append({
                "ticker": ticker,
                "entry_price": ps.entry_price,
                "entry_date": ps.entry_date,
                "stop_loss": ps.stop_loss,
                "take_profit": ps.take_profit,
                "bars_held": ps.bars,
                "quantity": ps.quantity,
                "pnl_pct": ps.pnl_pct,
                "current_value": current_value,
                "unrealized_pnl_value": unrealized_value,
            })

        # 回傳百分比口徑（value-weighted）
        total_unrealized_pnl_pct = (total_unrealized_pnl_value / total_position_value) if total_position_value > 0 else 0.0

        win_rate = self.stats.winning_trades / self.stats.total_trades if self.stats.total_trades > 0 else 0.0

        return {
            "engine_id": self.engine_id,
            "engine_name": self.name,
            "engine_description": self.engine_description,
            "mode": "LONG-ONLY",

            "allocated_capital": self._allocated_capital,
            "target_weight": self.target_weight,

            "open_positions": self.get_open_position_count(),
            "max_positions": self.max_positions,
            "has_capacity": self.has_capacity(),

            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "max_drawdown": self.stats.max_drawdown,
            "engine_drawdown_limit": self.engine_max_drawdown,

            "total_trades": self.stats.total_trades,
            "win_rate": win_rate,
            "total_realized_pnl": self.stats.total_pnl,
            "total_unrealized_pnl": total_unrealized_pnl_pct,
            "total_unrealized_pnl_value": total_unrealized_pnl_value,

            "positions": position_details,
        }

    @abstractmethod
    def on_bar(
        self,
        date: pd.Timestamp,
        universe_prices: Dict[str, pd.DataFrame],
        current_portfolio_value: float,
        positions: Dict,
        cash: float
    ) -> List[Order]:
        pass