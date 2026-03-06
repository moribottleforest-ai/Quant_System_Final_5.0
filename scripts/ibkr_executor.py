#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
IBKR Executor（純執行器）

職責：
- 只接收 orders list 並落單
- 不做策略、不做篩選、不做 netting
"""

from typing import List, Dict


def execute_orders(orders: List[Dict], port: int = 7496, client_id: int = 3):
    try:
        from ib_insync import IB, Stock, MarketOrder
    except ImportError:
        print("⚠️ ib_insync 未安裝，無法執行訂單")
        return

    if not orders:
        print("ℹ️ 無訂單需要執行")
        return

    ib = IB()
    try:
        ib.connect("127.0.0.1", port, clientId=client_id)
        print(f"✅ 已連接 IBKR (port={port}, clientId={client_id})")
    except Exception as e:
        print(f"❌ 無法連接 IBKR: {e}")
        return

    try:
        for od in orders:
            ticker = str(od.get("ticker", "")).upper().strip()
            action = str(od.get("action", "")).upper().strip()
            qty = int(float(od.get("qty", 0)))

            if not ticker or action not in ("BUY", "SELL") or qty <= 0:
                print(f"⚠️ 跳過非法訂單: {od}")
                continue

            contract = Stock(ticker, "SMART", "USD")
            order = MarketOrder(action, qty)
            ib.placeOrder(contract, order)
            print(f"✅ 下單: {action} {ticker} x {qty}")
    finally:
        ib.disconnect()
        print("🔌 已斷開 IBKR")