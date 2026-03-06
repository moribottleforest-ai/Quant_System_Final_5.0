# -*- coding: utf-8 -*-
"""
Trade Analyzer - 交易分析器（修正版）
包含 MFE/MAE/E-Ratio 分析

修正重點：
1) round-trip 識別改為 lot-based（支援 partial sells / 多次加倉）
2) MFE/MAE 支援「前 t 天」視窗計算（E-ratio 不再用全持倉期近似）
3) 保持原 API 相容
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")


class TradeAnalyzer:
    def __init__(self, trades: pd.DataFrame):
        """
        trades 必須包含至少：
        - date, ticker, action, qty, price
        可選：
        - pnl
        """
        self.trades = trades.copy() if trades is not None else pd.DataFrame()
        if not self.trades.empty and "date" in self.trades.columns:
            self.trades["date"] = pd.to_datetime(self.trades["date"])

    def calculate_mfe_mae(
        self,
        price_data: Dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        if self.trades.empty:
            print("⚠️ 無交易記錄")
            return pd.DataFrame()

        round_trips = self._identify_round_trips()
        if round_trips.empty:
            print("⚠️ 無完整的 round-trip 交易")
            return pd.DataFrame()

        results = []

        for _, rt in round_trips.iterrows():
            ticker = rt["ticker"]
            entry_date = rt["entry_date"]
            exit_date = rt["exit_date"]
            entry_price = rt["entry_price"]
            exit_price = rt["exit_price"]
            direction = rt["direction"]

            df = price_data.get(ticker)
            if df is None or df.empty:
                continue

            if not isinstance(df.index, pd.DatetimeIndex):
                try:
                    df = df.copy()
                    df.index = pd.to_datetime(df.index)
                except Exception:
                    continue

            holding_period = df.loc[(df.index >= entry_date) & (df.index <= exit_date)]
            if holding_period.empty:
                continue

            if direction == "LONG":
                mfe = (holding_period["High"].max() - entry_price) / entry_price
                mae = (entry_price - holding_period["Low"].min()) / entry_price
            else:
                mfe = (entry_price - holding_period["Low"].min()) / entry_price
                mae = (holding_period["High"].max() - entry_price) / entry_price

            results.append({
                "ticker": ticker,
                "entry_date": entry_date,
                "exit_date": exit_date,
                "direction": direction,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "qty": rt["qty"],
                "pnl": rt["pnl"],
                "pnl_pct": rt["pnl_pct"],
                "mfe": float(mfe),
                "mae": float(mae),
                "holding_days": int((exit_date - entry_date).days)
            })

        return pd.DataFrame(results)

    def _identify_round_trips(self) -> pd.DataFrame:
        """
        lot-based round-trip:
        - BUY 形成 lot（qty, price, date）
        - SELL 依 FIFO 對 lot 配對
        """
        if self.trades.empty:
            return pd.DataFrame()

        required_cols = {"date", "ticker", "action", "qty", "price"}
        if not required_cols.issubset(set(self.trades.columns)):
            return pd.DataFrame()

        records = []
        trades = self.trades.sort_values(["ticker", "date"]).copy()

        for ticker, tdf in trades.groupby("ticker", sort=False):
            open_lots: List[Dict] = []

            for _, tr in tdf.iterrows():
                action = str(tr["action"]).upper()
                qty = float(tr["qty"])
                price = float(tr["price"])
                date = pd.to_datetime(tr["date"])

                if qty <= 0:
                    continue

                if action == "BUY":
                    open_lots.append({
                        "qty": qty,
                        "entry_price": price,
                        "entry_date": date
                    })

                elif action == "SELL":
                    sell_qty = qty
                    while sell_qty > 1e-12 and open_lots:
                        lot = open_lots[0]
                        matched_qty = min(sell_qty, lot["qty"])

                        entry_price = lot["entry_price"]
                        entry_date = lot["entry_date"]
                        exit_price = price
                        exit_date = date

                        pnl = (exit_price - entry_price) * matched_qty
                        pnl_pct = (exit_price - entry_price) / entry_price if entry_price > 0 else 0.0

                        records.append({
                            "ticker": ticker,
                            "entry_date": entry_date,
                            "exit_date": exit_date,
                            "entry_price": entry_price,
                            "exit_price": exit_price,
                            "qty": matched_qty,
                            "direction": "LONG",
                            "pnl": pnl,
                            "pnl_pct": pnl_pct
                        })

                        lot["qty"] -= matched_qty
                        sell_qty -= matched_qty

                        if lot["qty"] <= 1e-12:
                            open_lots.pop(0)

        return pd.DataFrame(records)

    def _calculate_window_mfe_mae(
        self,
        rt_row: pd.Series,
        price_data: Dict[str, pd.DataFrame],
        t_days: int
    ) -> Tuple[Optional[float], Optional[float]]:
        ticker = rt_row["ticker"]
        entry_date = rt_row["entry_date"]
        entry_price = rt_row["entry_price"]
        direction = rt_row["direction"]

        df = price_data.get(ticker)
        if df is None or df.empty:
            return None, None

        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df = df.copy()
                df.index = pd.to_datetime(df.index)
            except Exception:
                return None, None

        # 用交易日視窗：entry 之後取前 t 筆
        forward = df.loc[df.index >= entry_date].head(t_days)
        if forward.empty:
            return None, None

        if direction == "LONG":
            mfe = (forward["High"].max() - entry_price) / entry_price
            mae = (entry_price - forward["Low"].min()) / entry_price
        else:
            mfe = (entry_price - forward["Low"].min()) / entry_price
            mae = (forward["High"].max() - entry_price) / entry_price

        return float(mfe), float(mae)

    def calculate_e_ratio(
        self,
        price_data: Dict[str, pd.DataFrame],
        t_days: Optional[List[int]] = None
    ) -> Dict[str, float]:
        if t_days is None:
            t_days = [5, 10, 20]

        round_trips = self._identify_round_trips()
        if round_trips.empty:
            print("⚠️ 無法計算 E-Ratio（無 round-trip 數據）")
            return {}

        results = {}

        for t in t_days:
            mfe_list = []
            mae_list = []

            for _, rt in round_trips.iterrows():
                mfe, mae = self._calculate_window_mfe_mae(rt, price_data, t)
                if mfe is None or mae is None:
                    continue
                mfe_list.append(mfe)
                mae_list.append(mae)

            if not mfe_list or not mae_list:
                continue

            avg_mfe = float(np.mean(mfe_list))
            avg_mae = float(np.mean(mae_list))

            e_ratio = avg_mfe / avg_mae if avg_mae > 0 else 0.0
            results[f"E{t}"] = float(e_ratio)

        if results:
            print("\n📊 交易進場優勢分析 (Edge Ratio):")
            for k, v in sorted(results.items(), key=lambda x: int(x[0][1:])):
                if v > 1.5:
                    evaluation = "🔥 具備強大優勢"
                elif v > 1.2:
                    evaluation = "✅ 有正向優勢"
                elif v > 1.0:
                    evaluation = "⚖️ 輕微優勢"
                else:
                    evaluation = "⚠️ 無明顯優勢"
                print(f" - {k:6s}: {v:5.2f}  ({evaluation})")

            e_values = [results[f"E{t}"] for t in t_days if f"E{t}" in results]
            if len(e_values) >= 2:
                trend = "上升" if e_values[-1] > e_values[0] else "下降"
                print(f"\n📈 E-Ratio 趨勢：{trend}")
                if trend == "下降":
                    print("   ⚠️ 持倉時間越長，優勢越弱（可能需要更快止盈）")
                else:
                    print("   ✅ 持倉時間越長，優勢越強（可以持有更久）")
        else:
            print("⚠️ 無法計算任何 E-Ratio（可能數據不足）")

        return results

    def analyze_win_loss_distribution(self) -> Dict:
        if self.trades.empty:
            return {}

        # 優先用 lot-based round-trip pnl
        round_trips = self._identify_round_trips()
        if not round_trips.empty and "pnl" in round_trips.columns:
            pnls = round_trips["pnl"].dropna()
        elif "pnl" in self.trades.columns:
            pnls = self.trades["pnl"].dropna()
        else:
            return {}

        if pnls.empty:
            return {}

        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]

        return {
            "total_trades": int(len(pnls)),
            "win_count": int(len(wins)),
            "loss_count": int(len(losses)),
            "win_rate": float(len(wins) / len(pnls)) if len(pnls) > 0 else 0.0,
            "avg_win": float(wins.mean()) if len(wins) > 0 else 0.0,
            "avg_loss": float(losses.mean()) if len(losses) > 0 else 0.0,
            "largest_win": float(wins.max()) if len(wins) > 0 else 0.0,
            "largest_loss": float(losses.min()) if len(losses) > 0 else 0.0,
            "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and losses.sum() < 0 else 0.0
        }

    def print_trade_summary(self):
        dist = self.analyze_win_loss_distribution()
        if not dist:
            print("⚠️ 無交易數據")
            return

        print("\n" + "=" * 60)
        print("💼 交易統計摘要")
        print("=" * 60)

        print(f"\n📊 基本統計:")
        print(f"  總交易次數:   {dist['total_trades']}")
        print(f"  盈利次數:     {dist['win_count']}")
        print(f"  虧損次數:     {dist['loss_count']}")
        print(f"  勝率:         {dist['win_rate']:.1%}")

        print(f"\n💰 盈虧分析:")
        print(f"  平均盈利:     ${dist['avg_win']:.2f}")
        print(f"  平均虧損:     ${dist['avg_loss']:.2f}")
        print(f"  最大盈利:     ${dist['largest_win']:.2f}")
        print(f"  最大虧損:     ${dist['largest_loss']:.2f}")
        print(f"  盈虧比:       {dist['profit_factor']:.2f}")

        print("=" * 60 + "\n")