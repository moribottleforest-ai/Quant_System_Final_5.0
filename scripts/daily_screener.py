#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Daily Screener（新 5-engine / orchestrator 版）

- 用 Orchestrator + Engine1~5 產生 T+1 行動清單
- 訂單 netting + 風控 cap
- 可選 Telegram
- 可選 IBKR 自動落單
"""

import os
import sys
from collections import defaultdict
from typing import Dict, List
import requests
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import load_config
from layers.data_hub import DataHub
from backtest.universal_backtester import Position

from orchestrator import Orchestrator
from strategies.engine_1_trend_alpha_v2 import TrendAlphaEngineV2
from strategies.engine_2_mean_reversion_v2 import MeanReversionEngineV2
from strategies.engine_3_factor_alpha_v2 import FactorAlphaEngineV2
from strategies.engine_4_carry_alpha_v2 import CarryAlphaEngineV2
from strategies.engine_5_defensive_overlay_v2 import DefensiveOverlayEngineV2


ENABLE_IBKR_EXECUTION = False
IBKR_PORT = 7496


def get_ib_connection(port: int = IBKR_PORT):
    try:
        from ib_insync import IB
    except ImportError:
        print("⚠️ ib_insync 未安裝。")
        return None

    ib = IB()
    try:
        ib.connect("127.0.0.1", port, clientId=2)
        print(f"✅ 成功連接 IBKR! (port={port})")
        return ib
    except Exception as e:
        print(f"⚠️ 無法連接 IBKR: {e}")
        return None


def get_ib_capital(ib, default_capital: float = 100000.0) -> float:
    if ib is None:
        return default_capital
    try:
        for v in ib.accountValues():
            if v.tag == "NetLiquidation" and v.currency == "USD":
                cap = float(v.value)
                print(f"💰 IBKR 總資金: ${cap:,.2f}")
                return cap
    except Exception as e:
        print(f"⚠️ 讀取 IBKR 餘額失敗: {e}")
    return default_capital


def get_ib_positions(ib) -> Dict[str, Position]:
    out = {}
    if ib is None:
        return out
    try:
        for p in ib.positions():
            if p.contract.secType == "STK":
                ticker = p.contract.symbol
                qty = float(p.position)
                avg_cost = float(p.avgCost)
                if abs(qty) > 1e-9:
                    out[ticker] = Position(qty=qty, avg_cost=avg_cost)
    except Exception as e:
        print(f"⚠️ 讀取持倉失敗: {e}")
    print(f"📋 已讀取 {len(out)} 個現有持倉")
    return out


def send_telegram_msg(msg_text: str):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        print("⚠️ 未設定 TELEGRAM env，跳過")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {"chat_id": chat_id, "text": msg_text, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            print("📲 Telegram 發送成功")
        else:
            print(f"❌ Telegram 失敗: {r.text}")
    except Exception as e:
        print(f"❌ Telegram 錯誤: {e}")


def _net_orders(orders):
    net = defaultdict(float)
    reasons = defaultdict(list)

    for o in orders:
        q = float(o.quantity)
        if abs(q) < 1e-9:
            continue
        net[o.ticker] += q
        md = o.metadata or {}
        reasons[o.ticker].append(md.get("reason", ""))

    out = []
    for t, q in net.items():
        if abs(q) < 1e-9:
            continue
        out.append({
            "ticker": t,
            "action": "BUY" if q > 0 else "SELL",
            "qty": abs(q),
            "reason": ";".join([x for x in reasons[t] if x])[:300]
        })
    return out


def _risk_cap_orders(orders_for_executor, prices_dict, total_capital, cap_ratio=0.98):
    budget = total_capital * cap_ratio
    used = 0.0
    out = []

    for od in orders_for_executor:
        if od["action"] != "BUY":
            out.append(od)
            continue

        t = od["ticker"]
        q = float(od["qty"])
        df = prices_dict.get(t)
        if df is None or df.empty:
            continue

        px = float(df["Close"].iloc[-1])
        est = q * px * 1.002

        if used + est <= budget:
            out.append(od)
            used += est
        else:
            remain = budget - used
            if remain > 0:
                aq = int(remain / (px * 1.002))
                if aq > 0:
                    out.append({**od, "qty": float(aq), "reason": od.get("reason", "") + "|risk_capped_partial"})
                    used += aq * px * 1.002
    return out


def _build_orchestrator() -> Orchestrator:
    e1 = TrendAlphaEngineV2()
    e2 = MeanReversionEngineV2()
    e3 = FactorAlphaEngineV2()
    e4 = CarryAlphaEngineV2()
    e5 = DefensiveOverlayEngineV2()

    orch = Orchestrator()
    orch.register_all_engines(e1, e2, e3, e4, e5)
    return orch


def run_screener():
    print("🚀 啟動 Daily Screener（orchestrator版）")
    cfg = load_config("config.yaml") if os.path.exists("config.yaml") else {}

    hub = DataHub(cfg)
    # 簡化：最近 3 年
    prices_dict = hub.load_prices(start_date="2023-01-01", end_date=pd.Timestamp.today().strftime("%Y-%m-%d"))
    if not prices_dict:
        print("❌ 載入數據失敗")
        return

    calendar_df = prices_dict.get("SPY", list(prices_dict.values())[0])
    today_date = calendar_df.index[-1]
    date_str = today_date.strftime("%Y-%m-%d")
    print(f"📅 As-of Date: {date_str}")

    ib = get_ib_connection(port=IBKR_PORT)
    total_capital = get_ib_capital(ib, 100000.0)
    existing_positions = get_ib_positions(ib)

    if ib is not None:
        try:
            ib.disconnect()
        except Exception:
            pass

    orch = _build_orchestrator()

    sliced_prices = {t: df.loc[:today_date] for t, df in prices_dict.items()}
    raw_orders = orch.on_daily(
        date=today_date,
        universe_prices=sliced_prices,
        portfolio_value=total_capital,
        positions=existing_positions,
        cash=total_capital
    )

    netted = _net_orders(raw_orders)
    capped = _risk_cap_orders(netted, sliced_prices, total_capital, cap_ratio=0.98)

    print("\n" + "=" * 60)
    print("📋 明日 T+1 行動清單")
    print("=" * 60)

    msg = f"<b>📊 Daily Orchestrator Report ({date_str})</b>\n"
    msg += f"\n💰 Capital: ${total_capital:,.2f}\n"

    if not capped:
        print("🎉 今日無交易訊號")
        msg += "\n☕ 今日無交易訊號。"
        send_telegram_msg(msg)
        return

    orders_for_executor = []
    for od in capped:
        print(f"[NET] {od['action']} {od['ticker']} x {round(od['qty'], 2)} ({od.get('reason','')})")
        msg += f"\n• {od['action']} <b>{od['ticker']}</b> x {round(od['qty'],2)}"
        orders_for_executor.append({
            "ticker": od["ticker"],
            "action": od["action"],
            "qty": float(od["qty"]),
            "reason": od.get("reason", "")
        })

    send_telegram_msg(msg)

    if not ENABLE_IBKR_EXECUTION:
        print("⏸️ IBKR 自動落單已停用")
        return

    try:
        from scripts.ibkr_executor import execute_orders
        execute_orders(orders_for_executor, port=IBKR_PORT)
    except Exception as e:
        print(f"❌ 執行下單失敗: {e}")


if __name__ == "__main__":
    run_screener()