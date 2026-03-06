# -*- coding: utf-8 -*-
"""
Historical S&P 500 Constituents Provider（強化版）
用於 Point-in-Time Universe Selection（避免 Survivorship Bias）

重點：
1) 支援 config 注入（配合 DataLayer）
2) 多來源 online 抓取（Wikipedia + datahub）
3) TTL 快照 + 失敗 fallback
"""

import pandas as pd
from datetime import datetime, date, timedelta
from typing import List, Dict, Optional
from pathlib import Path
import json


def normalize_ticker(t: str) -> str:
    return str(t).strip().upper().replace(".", "-")


class HistoricalSP500:
    def __init__(
        self,
        cache_dir: str = "data/universe_cache",
        current_ttl_hours: int = 24,
        config: Dict = None
    ):
        self.config = config or {}

        self.cache_dir = Path(self.config.get("universe_cache_dir", cache_dir))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "sp500_history.json"

        self.current_ttl_hours = int(self.config.get("current_ttl_hours", current_ttl_hours))
        self.history = self._load_cache()

    def _load_cache(self) -> Dict[str, List[str]]:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                out = {}
                for k, v in data.items():
                    out[k] = sorted(list({normalize_ticker(x) for x in (v or [])}))
                return out
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️ 儲存 universe cache 失敗: {e}")

    def _find_recent_snapshot(self, now_dt: datetime) -> List[str]:
        if not self.history:
            return []

        threshold = now_dt - timedelta(hours=self.current_ttl_hours)
        candidates = []
        for ds, tickers in self.history.items():
            try:
                d = datetime.strptime(ds, "%Y-%m-%d")
                if d >= threshold:
                    candidates.append((d, tickers))
            except Exception:
                continue

        if not candidates:
            return []
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def _fetch_from_wikipedia(self) -> List[str]:
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)
        df = tables[0]
        return sorted(list({normalize_ticker(t) for t in df["Symbol"].tolist()}))

    def _fetch_from_datahub(self) -> List[str]:
        # 備援來源（CSV）
        url = "https://datahub.io/core/s-and-p-500-companies/r/constituents.csv"
        df = pd.read_csv(url)
        col = "Symbol" if "Symbol" in df.columns else df.columns[0]
        return sorted(list({normalize_ticker(t) for t in df[col].dropna().tolist()}))

    def _try_online_sources(self) -> List[str]:
        errors = []

        for fn in [self._fetch_from_wikipedia, self._fetch_from_datahub]:
            try:
                tickers = fn()
                if tickers:
                    return tickers
            except Exception as e:
                errors.append(str(e))

        if errors:
            print("❌ 無法獲取當前 S&P 500（所有來源失敗）:")
            for e in errors:
                print(f"   - {e}")
        return []

    def get_current_sp500(self) -> List[str]:
        now_dt = datetime.now()

        # 1) TTL cache
        recent = self._find_recent_snapshot(now_dt)
        if recent:
            return sorted(list({normalize_ticker(t) for t in recent}))

        # 2) online multi-source
        tickers = self._try_online_sources()
        if tickers:
            today = now_dt.strftime("%Y-%m-%d")
            self.history[today] = tickers
            self._save_cache()
            print(f"✅ online 取得 S&P 500 成分股: {len(tickers)}")
            return tickers

        # 3) fallback: latest snapshot
        if self.history:
            latest_day = max(self.history.keys())
            print(f"⚠️ fallback 使用快照 {latest_day}")
            return self.history[latest_day]

        return []

    def get_universe_at(self, target_date: date) -> List[str]:
        target_str = target_date.strftime("%Y-%m-%d")

        if target_str in self.history:
            return sorted(list({normalize_ticker(t) for t in self.history[target_str]}))

        available_dates = sorted(self.history.keys())
        if not available_dates:
            print("⚠️ 無歷史數據，使用當前 S&P 500（可能有 survivorship bias）")
            return self.get_current_sp500()

        valid_dates = [d for d in available_dates if d <= target_str]
        if valid_dates:
            closest_date = max(valid_dates)
            print(f"📅 使用 {closest_date} 的成分股（目標日期: {target_str}）")
            return sorted(list({normalize_ticker(t) for t in self.history[closest_date]}))
        else:
            earliest_date = min(available_dates)
            print(f"⚠️ 目標日期 {target_str} 早於最早記錄 {earliest_date}，使用最早記錄")
            return sorted(list({normalize_ticker(t) for t in self.history[earliest_date]}))

    def build_historical_snapshots(self, start_year: int = 2015):
        known_changes = {
            "2020-12-21": {"added": ["TSLA"], "removed": ["APD"]},
        }

        current = self.get_current_sp500()

        for date_str in sorted(known_changes.keys(), reverse=True):
            change = known_changes[date_str]
            universe = current.copy()

            for ticker in change.get("added", []):
                t = normalize_ticker(ticker)
                if t in universe:
                    universe.remove(t)

            for ticker in change.get("removed", []):
                t = normalize_ticker(ticker)
                if t not in universe:
                    universe.append(t)

            self.history[date_str] = sorted(list({normalize_ticker(t) for t in universe}))
            current = self.history[date_str]

        self._save_cache()
        print(f"✅ 已構建 {len(self.history)} 個歷史快照")

    def get_all_tickers_in_period(self, start_date: date, end_date: date) -> List[str]:
        all_tickers = set()

        for date_str, tickers in self.history.items():
            try:
                snapshot_date = datetime.strptime(date_str, "%Y-%m-%d").date()
            except Exception:
                continue
            if start_date <= snapshot_date <= end_date:
                all_tickers.update(normalize_ticker(t) for t in tickers)

        if not all_tickers:
            all_tickers = set(self.get_current_sp500())

        return sorted(list(all_tickers))