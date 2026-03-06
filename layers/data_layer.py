# -*- coding: utf-8 -*-
"""
Data Layer - 機構級數據管理（修正版）

修正重點：
1) get_data / download_batch 支援 max_workers 外部傳入
2) ticker normalize 一致化
3) 少量數值安全修正（fillna 用法、zero 防護）
"""

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading

from .historical_sp500 import HistoricalSP500
from .data_validator import DataValidator


def normalize_ticker(t: str) -> str:
    return str(t).strip().upper().replace(".", "-")


class UniverseProvider:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.historical = HistoricalSP500(config=self.config)

    def get_universe(self) -> List[str]:
        return [normalize_ticker(t) for t in self.historical.get_current_sp500()]

    def get_universe_at_date(self, target_date: datetime) -> List[str]:
        return [normalize_ticker(t) for t in self.historical.get_universe_at(target_date.date())]

    def get_universe_for_period(self, start_date: datetime, end_date: datetime) -> List[str]:
        return [normalize_ticker(t) for t in self.historical.get_all_tickers_in_period(start_date.date(), end_date.date())]


class PriceDownloader:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.cache_dir = Path(self.config.get("cache_dir", "data/price_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.version_file = self.cache_dir / "versions.json"
        self.versions = self._load_versions()
        self._versions_lock = threading.Lock() 

    def _load_versions(self) -> Dict:
        if self.version_file.exists():
            with open(self.version_file, "r") as f:
                return json.load(f)
        return {}

    def _save_versions(self):
        with self._versions_lock:
            with open(self.version_file, "w") as f:
                json.dump(self.versions, f, indent=2)

    def _compute_hash(self, df: pd.DataFrame) -> str:
        return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values).hexdigest()

    def download_one(
        self,
        ticker: str,
        start: str,
        end: str,
        force_refresh: bool = False
    ) -> Optional[pd.DataFrame]:
        ticker = normalize_ticker(ticker)
        cache_file = self.cache_dir / f"{ticker}.parquet"

        if not force_refresh and cache_file.exists():
            try:
                cached_df = pd.read_parquet(cache_file)
                if (cached_df.index.min() <= pd.to_datetime(start) and
                        cached_df.index.max() >= pd.to_datetime(end)):
                    return cached_df
            except Exception:
                pass

        try:
            t = yf.Ticker(ticker)
            df = t.history(start=start, end=end, auto_adjust=False)

            if df is None or df.empty:
                return None

            df = self._apply_adjustment(df)
            df = self._handle_corporate_actions(df, t)
            df = self._quality_check(df, ticker)

            if df is None or df.empty:
                return None

            df.to_parquet(cache_file)

            # download_one() 入面，更新 versions 嗰段改成
            with self._versions_lock:
                self.versions[ticker] = {
                    "last_update": datetime.now().isoformat(),
                    "hash": self._compute_hash(df),
                    "start_date": df.index.min().isoformat(),
                    "end_date": df.index.max().isoformat(),
                    "rows": len(df)
                }
            # 再存檔（已上 lock）
            self._save_versions()

            return df

        except Exception as e:
            print(f"❌ {ticker} 下載失敗: {e}")
            return None

    def _apply_adjustment(self, df: pd.DataFrame) -> pd.DataFrame:
        if "Adj Close" not in df.columns or "Close" not in df.columns:
            return df

        close_safe = df["Close"].replace(0, np.nan)
        adj_factor = df["Adj Close"] / close_safe
        adj_factor = adj_factor.replace([np.inf, -np.inf], np.nan)
        adj_factor = adj_factor.clip(lower=0.01, upper=100.0)
        adj_factor = adj_factor.ffill().fillna(1.0)

        for col in ["Open", "High", "Low", "Close"]:
            if col in df.columns:
                df[col] = df[col] * adj_factor

        if "Volume" in df.columns:
            df["Volume"] = df["Volume"] / adj_factor.replace(0, np.nan)
            df["Volume"] = df["Volume"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

        df = df.drop(columns=["Adj Close"], errors="ignore")
        return df

    def _handle_corporate_actions(self, df: pd.DataFrame, ticker_obj) -> pd.DataFrame:
        try:
            actions = ticker_obj.actions
            if actions is None or actions.empty:
                df["has_dividend"] = False
                df["has_split"] = False
                df["split_ratio"] = 1.0
                return df

            dividend_dates = actions[actions["Dividends"] > 0].index
            df["has_dividend"] = df.index.isin(dividend_dates)

            split_dates = actions[actions["Stock Splits"] > 0].index
            df["has_split"] = df.index.isin(split_dates)

            splits = actions[actions["Stock Splits"] > 0]["Stock Splits"]
            df["split_ratio"] = 1.0
            for split_date, ratio in splits.items():
                df.loc[df.index >= split_date, "split_ratio"] *= ratio

            return df
        except Exception:
            df["has_dividend"] = False
            df["has_split"] = False
            df["split_ratio"] = 1.0
            return df

    def _quality_check(self, df: pd.DataFrame, ticker: str) -> pd.DataFrame:
        if df is None or df.empty:
            return df

        logic_ok = (
            (df["High"] >= df[["Open", "Close"]].max(axis=1)) &
            (df["Low"] <= df[["Open", "Close"]].min(axis=1)) &
            (df["High"] >= df["Low"]) &
            (df["Volume"] >= 0)
        )

        n_logic_errors = int((~logic_ok).sum())
        if n_logic_errors > 0:
            print(f"⚠️ {ticker}: 移除 {n_logic_errors} 個邏輯錯誤")
            df = df[logic_ok]

        if df.empty:
            return df

        ret = df["Close"].pct_change()
        rolling_vol = ret.rolling(21, min_periods=5).std().replace(0, np.nan)

        z_score = ret / rolling_vol
        df["anomaly_flag"] = (z_score.abs() > 5).fillna(False)

        gap = (df["Open"] / df["Close"].shift(1) - 1).abs()
        df["gap_flag"] = (gap > 0.5).fillna(False)

        vol_med = df["Volume"].rolling(21, min_periods=5).median().replace(0, np.nan)
        vol_ratio = df["Volume"] / vol_med
        df["volume_flag"] = ((vol_ratio > 50) | (vol_ratio < 0.01)).fillna(False)

        df["data_quality_issue"] = df["anomaly_flag"] | df["gap_flag"] | df["volume_flag"]

        n_issues = int(df["data_quality_issue"].sum())
        if n_issues > 0:
            issue_pct = n_issues / len(df)
            if issue_pct > 0.05:
                print(f"⚠️ {ticker}: {n_issues} 個數據質量問題 ({issue_pct:.1%})")

        return df

    def download_batch(
        self,
        tickers: List[str],
        start: str,
        end: str,
        max_workers: int = 10,
        force_refresh: bool = False
    ) -> Dict[str, pd.DataFrame]:
        tickers = sorted(set(normalize_ticker(t) for t in tickers))
        results: Dict[str, pd.DataFrame] = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.download_one, ticker, start, end, force_refresh): ticker
                for ticker in tickers
            }

            with tqdm(total=len(tickers), desc="下載數據") as pbar:
                for future in as_completed(futures):
                    ticker = futures[future]
                    try:
                        df = future.result()
                        if df is not None and not df.empty:
                            results[ticker] = df
                    except Exception as e:
                        print(f"❌ {ticker} 處理失敗: {e}")
                    finally:
                        pbar.update(1)

        return results


class DataLayer:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.universe_provider = UniverseProvider(config)
        self.downloader = PriceDownloader(config)
        self.validator = DataValidator(config)

    def get_data(
        self,
        start_date: str,
        end_date: str,
        use_point_in_time: bool = True,
        validate: bool = True,
        force_refresh: bool = False,
        max_workers: int = 10
    ) -> Dict[str, pd.DataFrame]:
        if use_point_in_time:
            print("📅 使用 Point-in-Time Universe（避免 survivorship bias）")
            tickers = self.universe_provider.get_universe_for_period(
                pd.to_datetime(start_date), pd.to_datetime(end_date)
            )
        else:
            print("⚠️ 使用當前 Universe（僅適用於最新數據）")
            tickers = self.universe_provider.get_universe()

        tickers = sorted(set(normalize_ticker(t) for t in tickers))
        print(f"📊 股票池大小：{len(tickers)}")

        prices = self.downloader.download_batch(
            tickers=tickers,
            start=start_date,
            end=end_date,
            max_workers=max_workers,
            force_refresh=force_refresh
        )

        print(f"✅ 成功下載：{len(prices)}/{len(tickers)} 個股票")

        if validate:
            prices = self.validator.filter_valid_tickers(prices)

        return prices

    def generate_data_report(self, prices: Dict[str, pd.DataFrame], output_path: str = None):
        return self.validator.generate_report(prices, output_path)