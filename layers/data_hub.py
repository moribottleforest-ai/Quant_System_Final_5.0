# -*- coding: utf-8 -*-
import os
import hashlib
import pickle
from typing import Dict, List
import pandas as pd

from layers.data_layer import DataLayer
from layers.data_validator import DataValidator


def _norm_ticker(t: str) -> str:
    return str(t).strip().upper().replace(".", "-")


class DataHub:
    def __init__(self, config=None):
        self.config = config or {}

        # 俾 DataLayer/PriceDownloader 可直接食到 top-level key
        self.config.setdefault("cache_dir", self.config.get("cache_dir", "data/price_cache"))
        self.config.setdefault("hub_cache_dir", self.config.get("hub_cache_dir", "data/hub_cache"))

        self.data_layer = DataLayer(self.config)
        self.validator = DataValidator({
            "min_data_points": self.config.get("min_data_points", 252),
            "max_missing_pct": self.config.get("max_missing_pct", 0.10),
            "max_quality_issue_pct": self.config.get("max_quality_issue_pct", 0.05),
        })

        self.hub_cache_dir = self.config.get("hub_cache_dir", "data/hub_cache")
        os.makedirs(self.hub_cache_dir, exist_ok=True)

    def _cache_path(self, start_date: str, end_date: str, use_point_in_time: bool, validate: bool) -> str:
        raw = f"{start_date}|{end_date}|{use_point_in_time}|{validate}"
        key = hashlib.md5(raw.encode("utf-8")).hexdigest()
        return os.path.join(self.hub_cache_dir, f"prices_{key}.pkl")

    def _load_cache(self, path: str):
        if not os.path.exists(path):
            return None
        try:
            with open(path, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, dict) and len(obj) == 0:
                return None
            return obj
        except Exception:
            return None

    def _save_cache(self, path: str, prices: Dict[str, pd.DataFrame]):
        if not prices:
            print("⚠️ 空結果，跳過 cache（避免污染）")
            return
        try:
            with open(path, "wb") as f:
                pickle.dump(prices, f)
            print(f"✅ 已保存緩存至 {path}")
        except Exception as e:
            print(f"⚠️ 保存緩存失敗: {e}")

    def _get_fallback_symbols(self) -> List[str]:
        uni = self.config.get("universe", {}) or {}
        symbols = uni.get("symbols", []) or []
        symbols = [_norm_ticker(s) for s in symbols if str(s).strip()]
        if symbols:
            return sorted(set(symbols))

        extra = uni.get("extra_etfs", []) or []
        extra = [_norm_ticker(s) for s in extra if str(s).strip()]
        return sorted(set(extra))

    def load_prices(
        self,
        start_date: str,
        end_date: str,
        use_cache: bool = True,
        use_point_in_time: bool = True,
        validate: bool = True,
        force_refresh: bool = False,
        max_workers: int = 10,
    ) -> Dict[str, pd.DataFrame]:
        print("📥 從 data_layer 載入數據...")

        cpath = self._cache_path(start_date, end_date, use_point_in_time, validate)
        if use_cache and not force_refresh:
            cached = self._load_cache(cpath)
            if cached is not None:
                print(f"✅ 命中 Hub 緩存: {len(cached)} tickers")
                return cached

        # 1) 主流程：Point-in-Time / current universe
        prices = self.data_layer.get_data(
            start_date=start_date,
            end_date=end_date,
            use_point_in_time=use_point_in_time,
            validate=False,          # hub 統一驗證
            force_refresh=force_refresh,
            max_workers=max_workers
        )

        # 2) fallback：403/wiki fail 導致 universe=0 時，用 config symbols
        if not prices:
            fb = self._get_fallback_symbols()
            if fb:
                print(f"⚠️ 啟用 fallback symbols: {len(fb)}")
                prices = self.data_layer.downloader.download_batch(
                    tickers=fb,
                    start=start_date,
                    end=end_date,
                    max_workers=max_workers,
                    force_refresh=force_refresh
                )
                print(f"✅ fallback 成功下載：{len(prices)}/{len(fb)}")

        # 3) 驗證
        if validate and prices:
            prices = self.validator.filter_valid_tickers(prices)

        self._save_cache(cpath, prices)
        return prices