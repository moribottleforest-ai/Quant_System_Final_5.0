# -*- coding: utf-8 -*-
"""
Universal Backtester - 機構級回測引擎（修正版）

修正重點：
1) Pending order expiry 改為 trading bars（非 calendar days）
2) execution_policy 明確化：next_open / next_close
3) pending order FIFO + 每 ticker 每日最多執行一次（避免重覆）
4) 保留原 API 相容
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


@dataclass
class Position:
    qty: float
    avg_cost: float


@dataclass
class Order:
    ticker: str
    order_type: str  # "MARKET", "TARGETWEIGHT", "CLOSEALL"
    quantity: float = 0.0
    target_weight: float = 0.0
    metadata: Dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class CostModel:
    def __init__(
        self,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        min_commission: float = 1.0
    ):
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.min_commission = min_commission

    def calculate_cost_and_slippage(
        self,
        order_type: str,
        price: float,
        qty: float
    ) -> Tuple[float, float]:
        abs_qty = abs(qty)
        gross_value = abs_qty * price

        commission = max(gross_value * self.commission_pct, self.min_commission)

        if order_type == "MARKET":
            slippage_direction = 1 if qty > 0 else -1
            executed_price = price * (1 + slippage_direction * self.slippage_pct)
        else:
            executed_price = price

        return commission, executed_price


class BaseStrategy:
    def __init__(self, name: str = "BaseStrategy"):
        self.name = name

    def reset(self):
        pass

    def on_bar(
        self,
        current_date: pd.Timestamp,
        data_dict: Dict[str, pd.DataFrame],
        portfolio_value: float,
        positions: Dict[str, Position],
        cash: float,
    ) -> List[Order]:
        raise NotImplementedError


class UniversalBacktester:
    """
    execution_policy:
    - "next_open": 訊號於 t 產生，t+1 用 Open 執行（預設）
    - "next_close": 訊號於 t 產生，t+1 用 Close 執行
    """

    def __init__(
        self,
        initial_capital: float = 100000.0,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
        execution_delay: int = 1,
        allow_fractional: bool = True,
        min_commission: float = 1.0,
        execution_policy: str = "next_open",
        order_expiry_bars: int = 5,
    ):
        self.initial_capital = initial_capital
        self.execution_delay = execution_delay
        self.allow_fractional = allow_fractional

        self.execution_policy = execution_policy
        self.order_expiry_bars = order_expiry_bars

        self.cost_model = CostModel(
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            min_commission=min_commission
        )

        self.trade_log: Optional[pd.DataFrame] = None
        self._trade_log_records: List[Dict] = []

    def _get_exec_price_for_policy(self, df: pd.DataFrame, current_date: pd.Timestamp) -> Optional[float]:
        if current_date not in df.index:
            return None

        if self.execution_policy == "next_close":
            return float(df.loc[current_date, "Close"])

        # default: next_open
        if "Open" in df.columns and not pd.isna(df.loc[current_date, "Open"]):
            return float(df.loc[current_date, "Open"])
        return float(df.loc[current_date, "Close"])

    def _to_naive_ts(x):
        ts = pd.Timestamp(x)
        if ts.tz is not None:
            ts = ts.tz_convert(None)
        return ts

    def _to_naive_index(idx):
        idx = pd.to_datetime(idx)
        # DatetimeIndex 先有 tz_localize/tz_convert
        if hasattr(idx, "tz") and idx.tz is not None:
            idx = idx.tz_convert(None)
        return idx

    def run(
        self,
        strategy: BaseStrategy,
        data_dict: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        self._trade_log_records = []
        strategy.reset()

        # ---- normalize timestamp (fix tz-aware vs tz-naive) ----
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        if getattr(start_date, "tzinfo", None) is not None:
            start_date = start_date.tz_convert(None)
        if getattr(end_date, "tzinfo", None) is not None:
            end_date = end_date.tz_convert(None)

        normalized_data_dict: Dict[str, pd.DataFrame] = {}
        for t, df in data_dict.items():
            if df is None or df.empty:
                continue
            dfx = df.copy()
            dfx.index = pd.to_datetime(dfx.index)
            if getattr(dfx.index, "tz", None) is not None:
                dfx.index = dfx.index.tz_convert(None)
            normalized_data_dict[t] = dfx

        data_dict = normalized_data_dict
        # ---- end normalize ----

        cash = self.initial_capital
        positions: Dict[str, Position] = {}
        equity_curve: List[Dict] = []

        # pending item: (order, signal_date, bars_waited)
        pending_orders: List[Tuple[Order, pd.Timestamp, int]] = []

        all_dates = pd.DatetimeIndex([])
        for df in data_dict.values():
            all_dates = all_dates.union(df.index)
        all_dates = all_dates[(all_dates >= start_date) & (all_dates <= end_date)].sort_values()

        ticker_date_idx: Dict[str, Dict[pd.Timestamp, int]] = {}
        for t, df in data_dict.items():
            ticker_date_idx[t] = {d: i for i, d in enumerate(df.index)}

        for current_date in tqdm(all_dates, desc=f"Backtesting {strategy.name}"):

            # 1) execute pending
            if self.execution_delay >= 1 and pending_orders:
                cash, positions = self._execute_pending_orders(
                    pending_orders=pending_orders,
                    current_date=current_date,
                    data_dict=data_dict,
                    cash=cash,
                    positions=positions
                )

            # 2) sliced data
            sliced_data = {}
            for t, df in data_dict.items():
                idx = ticker_date_idx[t].get(current_date)
                if idx is not None:
                    sliced_data[t] = df.iloc[: idx + 1]

            portfolio_value = self._calc_portfolio_value(cash, positions, data_dict, current_date)

            # 3) strategy orders
            orders = strategy.on_bar(current_date, sliced_data, portfolio_value, positions, cash) or []

            # 4) process orders
            for order in orders:
                if not isinstance(order, Order):
                    continue

                if order.order_type == "CLOSEALL":
                    cash = self._execute_closeall(current_date, data_dict, cash, positions)
                    continue

                if order.order_type == "TARGETWEIGHT":
                    if self.execution_delay >= 1:
                        pending_orders.append((order, current_date, 0))
                    else:
                        cash = self._execute_targetweight(
                            order=order,
                            current_date=current_date,
                            data_dict=data_dict,
                            cash=cash,
                            positions=positions,
                            portfolio_value=portfolio_value
                        )
                    continue

                if order.order_type == "MARKET":
                    if self.execution_delay >= 1:
                        pending_orders.append((order, current_date, 0))
                    else:
                        df = data_dict.get(order.ticker)
                        if df is None:
                            continue
                        px = float(df.loc[current_date, "Close"]) if current_date in df.index else None
                        if px is None:
                            continue
                        cash, _ = self._execute_order(
                            order=order,
                            exec_price=px,
                            current_date=current_date,
                            signal_date=current_date,
                            cash=cash,
                            positions=positions
                        )

            # 5) record equity
            portfolio_value = self._calc_portfolio_value(cash, positions, data_dict, current_date)
            equity_curve.append({
                "date": current_date,
                "equity": portfolio_value,
                "cash": cash,
                "num_positions": len(positions)
            })

        if self._trade_log_records:
            self.trade_log = pd.DataFrame(self._trade_log_records)
        else:
            self.trade_log = pd.DataFrame(columns=[
                "date", "signal_date", "ticker", "action", "qty",
                "price", "source_price", "commission", "pnl", "reason", "order_type"
            ])

        if not equity_curve:
            return pd.DataFrame(columns=["equity", "cash", "num_positions"])

        return pd.DataFrame(equity_curve).set_index("date")

    def _execute_pending_orders(
        self,
        pending_orders: List[Tuple[Order, pd.Timestamp, int]],
        current_date: pd.Timestamp,
        data_dict: Dict[str, pd.DataFrame],
        cash: float,
        positions: Dict[str, Position]
    ) -> Tuple[float, Dict[str, Position]]:
        new_pending: List[Tuple[Order, pd.Timestamp, int]] = []
        executed_tickers = set()

        for order, signal_date, bars_waited in pending_orders:
            # 未到 delay -> 留待之後
            if bars_waited < self.execution_delay - 1:
                new_pending.append((order, signal_date, bars_waited + 1))
                continue

            # bar-based expiry
            if bars_waited >= self.order_expiry_bars:
                continue

            ticker = order.ticker
            if ticker in executed_tickers:
                new_pending.append((order, signal_date, bars_waited + 1))
                continue

            if order.order_type == "TARGETWEIGHT":
                portfolio_value = self._calc_portfolio_value(cash, positions, data_dict, current_date)
                cash = self._execute_targetweight(
                    order=order,
                    current_date=current_date,
                    data_dict=data_dict,
                    cash=cash,
                    positions=positions,
                    portfolio_value=portfolio_value
                )
                executed_tickers.add(ticker)
                continue

            # MARKET
            df = data_dict.get(ticker)
            if df is None or current_date not in df.index:
                new_pending.append((order, signal_date, bars_waited + 1))
                continue

            exec_price = self._get_exec_price_for_policy(df, current_date)
            if exec_price is None or np.isnan(exec_price) or exec_price <= 0:
                new_pending.append((order, signal_date, bars_waited + 1))
                continue

            cash, executed = self._execute_order(
                order=order,
                exec_price=exec_price,
                current_date=current_date,
                signal_date=signal_date,
                cash=cash,
                positions=positions
            )

            if executed:
                executed_tickers.add(ticker)
            else:
                new_pending.append((order, signal_date, bars_waited + 1))

        pending_orders.clear()
        pending_orders.extend(new_pending)

        return cash, positions

    def _execute_order(
        self,
        order: Order,
        exec_price: float,
        current_date: pd.Timestamp,
        signal_date: pd.Timestamp,
        cash: float,
        positions: Dict[str, Position],
    ) -> Tuple[float, bool]:
        if order.order_type != "MARKET":
            return cash, False

        qty = float(order.quantity)
        if abs(qty) < 1e-9:
            return cash, False

        current_pos = positions.get(order.ticker, Position(0.0, 0.0))

        if qty < 0:
            max_sellable = float(current_pos.qty)
            if max_sellable <= 1e-9:
                return cash, False
            qty = -min(abs(qty), max_sellable)

        if not self.allow_fractional:
            qty = int(qty)
            if qty == 0:
                return cash, False

        commission, executed_price = self.cost_model.calculate_cost_and_slippage(order.order_type, exec_price, qty)

        if qty > 0:
            gross_cost = qty * executed_price
            total_cost = gross_cost + commission
            if cash < total_cost:
                return cash, False
            cash -= total_cost
        else:
            gross_proceeds = abs(qty) * executed_price
            cash += gross_proceeds - commission

        new_qty = current_pos.qty + qty
        if new_qty > 1e-9:
            if qty > 0:
                new_avg = (current_pos.qty * current_pos.avg_cost + qty * executed_price) / new_qty
            else:
                new_avg = current_pos.avg_cost
            positions[order.ticker] = Position(new_qty, new_avg)
        else:
            if order.ticker in positions:
                positions.pop(order.ticker)

        pnl = 0.0
        if qty < 0 and current_pos.qty > 1e-9:
            pnl = (executed_price - current_pos.avg_cost) * abs(qty) - commission

        self._trade_log_records.append({
            "date": current_date,
            "signal_date": signal_date,
            "ticker": order.ticker,
            "action": "BUY" if qty > 0 else "SELL",
            "qty": abs(qty),
            "price": executed_price,
            "source_price": exec_price,
            "commission": commission,
            "pnl": pnl,
            "reason": order.metadata.get("reason", ""),
            "order_type": order.order_type,
        })

        return cash, True

    def _execute_targetweight(
        self,
        order: Order,
        current_date: pd.Timestamp,
        data_dict: Dict[str, pd.DataFrame],
        cash: float,
        positions: Dict[str, Position],
        portfolio_value: float
    ) -> float:
        ticker = order.ticker
        target_weight = order.target_weight

        df = data_dict.get(ticker)
        if df is None or current_date not in df.index:
            return cash

        price = self._get_exec_price_for_policy(df, current_date)
        if price is None or price <= 0:
            return cash

        target_value = portfolio_value * target_weight
        target_qty = target_value / price
        if not self.allow_fractional:
            target_qty = int(target_qty)

        current_pos = positions.get(ticker, Position(0.0, 0.0))
        delta_qty = target_qty - current_pos.qty
        if abs(delta_qty) < 1e-9:
            return cash

        market_order = Order(
            ticker=ticker,
            order_type="MARKET",
            quantity=delta_qty,
            metadata={"reason": "targetweight"}
        )

        cash, _ = self._execute_order(
            order=market_order,
            exec_price=price,
            current_date=current_date,
            signal_date=current_date,
            cash=cash,
            positions=positions
        )
        return cash

    def _execute_closeall(
        self,
        current_date: pd.Timestamp,
        data_dict: Dict[str, pd.DataFrame],
        cash: float,
        positions: Dict[str, Position]
    ) -> float:
        for ticker in list(positions.keys()):
            pos = positions[ticker]
            if pos.qty <= 1e-9:
                continue
            df = data_dict.get(ticker)
            if df is None or current_date not in df.index:
                continue

            px = self._get_exec_price_for_policy(df, current_date)
            if px is None or px <= 0:
                continue

            close_order = Order(
                ticker=ticker,
                order_type="MARKET",
                quantity=-pos.qty,
                metadata={"reason": "closeall"}
            )

            cash, _ = self._execute_order(
                order=close_order,
                exec_price=px,
                current_date=current_date,
                signal_date=current_date,
                cash=cash,
                positions=positions
            )

        return cash

    def _calc_portfolio_value(
        self,
        cash: float,
        positions: Dict[str, Position],
        data_dict: Dict[str, pd.DataFrame],
        current_date: pd.Timestamp,
    ) -> float:
        total = cash
        for ticker, pos in positions.items():
            df = data_dict.get(ticker)
            if df is None or current_date not in df.index:
                continue
            price = float(df.loc[current_date, "Close"])
            total += pos.qty * price
        return total


class PerformanceAnalyzer:
    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate

    def analyze(
        self,
        df: pd.DataFrame,
        trade_log: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        if df.empty or len(df) < 2:
            return {}

        returns = df["equity"].pct_change().dropna()
        if returns.empty:
            return {}

        ann_factor = 252

        total_return = df["equity"].iloc[-1] / df["equity"].iloc[0] - 1.0
        days = (df.index[-1] - df.index[0]).days
        years = days / 365.25
        ann_return = (1 + total_return) ** (1 / years) - 1.0 if years > 0 else 0.0
        ann_vol = returns.std() * np.sqrt(ann_factor)

        daily_rf = self.risk_free_rate / ann_factor
        excess_returns = returns - daily_rf
        sharpe = (excess_returns.mean() / returns.std() * np.sqrt(ann_factor)) if returns.std() > 0 else 0.0

        downside_returns = returns[returns < 0]
        downside_std = downside_returns.std() * np.sqrt(ann_factor)
        sortino = (excess_returns.mean() * ann_factor / downside_std) if downside_std > 0 else 0.0

        cum_max = df["equity"].cummax()
        drawdown = (df["equity"] - cum_max) / cum_max
        max_dd = drawdown.min()

        in_drawdown = drawdown < -0.01
        dd_periods = (in_drawdown != in_drawdown.shift()).cumsum()
        dd_durations = in_drawdown.groupby(dd_periods).sum()
        max_dd_duration = int(dd_durations.max()) if not dd_durations.empty else 0

        max_dd_idx = drawdown.idxmin()
        recovery_df = df.loc[max_dd_idx:]
        recovery_idx = recovery_df[recovery_df["equity"] >= cum_max.loc[max_dd_idx]].index
        recovery_days = (recovery_idx[0] - max_dd_idx).days if len(recovery_idx) > 0 else None

        calmar = ann_return / abs(max_dd) if abs(max_dd) > 0 else 0.0

        q95 = returns.quantile(0.95)
        q05 = returns.quantile(0.05)
        tail_ratio = (q95 / abs(q05)) if q05 < 0 else 0.0

        var_95 = q05
        cvar_95 = returns[returns <= var_95].mean()

        threshold = daily_rf
        gains = returns[returns > threshold] - threshold
        losses = threshold - returns[returns <= threshold]
        omega = gains.sum() / losses.sum() if losses.sum() > 0 else 0.0

        win_rate, profit_factor, total_trades = self._trade_stats(trade_log)

        return {
            "total_return": total_return,
            "ann_return": ann_return,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_dd,
            "max_dd_duration_days": max_dd_duration,
            "recovery_days": recovery_days,
            "calmar": calmar,
            "tail_ratio": tail_ratio,
            "var_95": var_95,
            "cvar_95": cvar_95,
            "omega": omega,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": total_trades,
        }

    def _trade_stats(self, trade_log: Optional[pd.DataFrame]) -> Tuple[float, float, int]:
        if trade_log is None or trade_log.empty or "pnl" not in trade_log.columns:
            return 0.0, 0.0, 0

        pnls = trade_log["pnl"].dropna()
        if pnls.empty:
            return 0.0, 0.0, 0

        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]

        win_rate = len(wins) / len(pnls) if len(pnls) > 0 else 0.0
        total_wins = wins.sum()
        total_losses = abs(losses.sum())
        profit_factor = total_wins / total_losses if total_losses > 0 else 0.0

        return win_rate, profit_factor, len(pnls)

    def print_summary(self, metrics: Dict[str, Any]):
        print("\n" + "=" * 60)
        print("📊 Performance Summary")
        print("=" * 60)

        print(f"\n📈 Returns:")
        print(f"  Total Return:      {metrics.get('total_return', 0):.2%}")
        print(f"  Annual Return:     {metrics.get('ann_return', 0):.2%}")
        print(f"  Annual Volatility: {metrics.get('ann_vol', 0):.2%}")

        print(f"\n📊 Risk-Adjusted:")
        print(f"  Sharpe Ratio:      {metrics.get('sharpe', 0):.2f}")
        print(f"  Sortino Ratio:     {metrics.get('sortino', 0):.2f}")
        print(f"  Calmar Ratio:      {metrics.get('calmar', 0):.2f}")
        print(f"  Omega Ratio:       {metrics.get('omega', 0):.2f}")

        print(f"\n📉 Drawdown:")
        print(f"  Max Drawdown:      {metrics.get('max_drawdown', 0):.2%}")
        print(f"  Max DD Duration:   {metrics.get('max_dd_duration_days', 0)} days")
        recovery = metrics.get("recovery_days")
        print(f"  Recovery Time:     {recovery if recovery else 'Not recovered'}")

        print(f"\n📊 Distribution:")
        print(f"  Tail Ratio:        {metrics.get('tail_ratio', 0):.2f}")
        print(f"  VaR (95%):         {metrics.get('var_95', 0):.2%}")
        print(f"  CVaR (95%):        {metrics.get('cvar_95', 0):.2%}")

        print(f"\n💼 Trading:")
        print(f"  Total Trades:      {metrics.get('total_trades', 0)}")
        print(f"  Win Rate:          {metrics.get('win_rate', 0):.2%}")
        print(f"  Profit Factor:     {metrics.get('profit_factor', 0):.2f}")

        print("=" * 60 + "\n")