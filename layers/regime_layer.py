# -*- coding: utf-8 -*-
"""
Regime Detection Layer - 機構級市場狀態檢測（修正版）

修正重點：
1) trend regime 對 NaN warmup 期更穩定
2) average correlation 在空矩陣時安全返回
3) 內部運算加入零分母保護
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class VolatilityRegime(Enum):
    LOW = "low_volatility"
    MEDIUM = "medium_volatility"
    HIGH = "high_volatility"
    EXTREME = "extreme_volatility"


class TrendRegime(Enum):
    STRONG_UPTREND = "strong_uptrend"
    WEAK_UPTREND = "weak_uptrend"
    SIDEWAYS = "sideways"
    WEAK_DOWNTREND = "weak_downtrend"
    STRONG_DOWNTREND = "strong_downtrend"


class MarketStructure(Enum):
    TRENDING = "trending"
    MEAN_REVERTING = "mean_reverting"
    CHOPPY = "choppy"


@dataclass
class RegimeConfig:
    vol_window: int = 21
    vol_percentiles: Tuple[float, float, float] = (0.25, 0.50, 0.75)

    trend_sma_fast: int = 50
    trend_sma_slow: int = 200
    trend_strength_threshold: float = 0.02

    adx_threshold: float = 25
    bb_width_threshold: float = 0.04

    correlation_window: int = 60
    high_correlation_threshold: float = 0.7


class RegimeDetector:
    def __init__(self, config: RegimeConfig = None):
        self.config = config or RegimeConfig()

    def detect_volatility_regime(self, df: pd.DataFrame, benchmark_vol: pd.Series = None) -> pd.Series:
        returns = df["Close"].pct_change()
        vol = returns.rolling(window=self.config.vol_window).std() * np.sqrt(252)

        if benchmark_vol is not None:
            b = benchmark_vol.reindex(vol.index).replace(0, np.nan)
            vol_ratio = vol / b
            regime = pd.cut(
                vol_ratio,
                bins=[0, 0.8, 1.2, 1.5, np.inf],
                labels=[
                    VolatilityRegime.LOW.value,
                    VolatilityRegime.MEDIUM.value,
                    VolatilityRegime.HIGH.value,
                    VolatilityRegime.EXTREME.value
                ]
            )
        else:
            percentiles = vol.quantile(list(self.config.vol_percentiles))
            bins = [0] + list(percentiles) + [np.inf]
            regime = pd.cut(
                vol,
                bins=bins,
                labels=[
                    VolatilityRegime.LOW.value,
                    VolatilityRegime.MEDIUM.value,
                    VolatilityRegime.HIGH.value,
                    VolatilityRegime.EXTREME.value
                ]
            )

        return regime.astype("object").fillna(VolatilityRegime.MEDIUM.value)

    def detect_trend_regime(self, df: pd.DataFrame) -> pd.Series:
        close = df["Close"]

        sma_fast = close.rolling(window=self.config.trend_sma_fast).mean()
        sma_slow = close.rolling(window=self.config.trend_sma_slow).mean()
        deviation = (close - sma_slow) / sma_slow.replace(0, np.nan)

        regime_vals = []
        for f, s, dev in zip(sma_fast, sma_slow, deviation):
            if pd.isna(f) or pd.isna(s) or pd.isna(dev):
                regime_vals.append(TrendRegime.SIDEWAYS.value)
                continue

            if f > s:
                if dev > self.config.trend_strength_threshold:
                    regime_vals.append(TrendRegime.STRONG_UPTREND.value)
                else:
                    regime_vals.append(TrendRegime.WEAK_UPTREND.value)
            elif f < s:
                if dev < -self.config.trend_strength_threshold:
                    regime_vals.append(TrendRegime.STRONG_DOWNTREND.value)
                else:
                    regime_vals.append(TrendRegime.WEAK_DOWNTREND.value)
            else:
                regime_vals.append(TrendRegime.SIDEWAYS.value)

        return pd.Series(regime_vals, index=df.index)

    def detect_market_structure(self, df: pd.DataFrame) -> pd.Series:
        work = df.copy()

        if "ADX" not in work.columns:
            from .technical_layer import TechnicalIndicators
            calc = TechnicalIndicators()
            work = calc.calculate_adx(work)

        if "BB_Width" not in work.columns:
            from .technical_layer import TechnicalIndicators
            calc = TechnicalIndicators()
            work = calc.calculate_bollinger_bands(work)

        adx = work["ADX"]
        bb_width = work["BB_Width"]

        regime = []
        for adx_val, bb_val in zip(adx, bb_width):
            if pd.isna(adx_val) or pd.isna(bb_val):
                regime.append(MarketStructure.CHOPPY.value)
            elif adx_val > self.config.adx_threshold:
                regime.append(MarketStructure.TRENDING.value)
            elif bb_val < self.config.bb_width_threshold:
                regime.append(MarketStructure.MEAN_REVERTING.value)
            else:
                regime.append(MarketStructure.CHOPPY.value)

        return pd.Series(regime, index=work.index)

    def detect_regime_changes(self, regime_series: pd.Series) -> pd.Series:
        return regime_series != regime_series.shift(1)

    def get_regime_duration(self, regime_series: pd.Series) -> pd.Series:
        changes = self.detect_regime_changes(regime_series)
        regime_id = changes.cumsum()
        return regime_id.groupby(regime_id).cumcount() + 1

    def detect_all_regimes(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()

        result["Volatility_Regime"] = self.detect_volatility_regime(df)
        result["Trend_Regime"] = self.detect_trend_regime(df)
        result["Market_Structure"] = self.detect_market_structure(df)

        result["Vol_Regime_Change"] = self.detect_regime_changes(result["Volatility_Regime"])
        result["Trend_Regime_Change"] = self.detect_regime_changes(result["Trend_Regime"])

        result["Vol_Regime_Duration"] = self.get_regime_duration(result["Volatility_Regime"])
        result["Trend_Regime_Duration"] = self.get_regime_duration(result["Trend_Regime"])

        return result

    def get_current_regime(self, df: pd.DataFrame) -> Dict:
        df_with_regimes = self.detect_all_regimes(df)
        if df_with_regimes.empty:
            return {}

        latest = df_with_regimes.iloc[-1]
        return {
            "date": latest.name,
            "price": latest.get("Close"),
            "volatility_regime": latest.get("Volatility_Regime"),
            "trend_regime": latest.get("Trend_Regime"),
            "market_structure": latest.get("Market_Structure"),
            "vol_regime_duration": latest.get("Vol_Regime_Duration"),
            "trend_regime_duration": latest.get("Trend_Regime_Duration"),
        }


class UniverseRegimeAnalyzer:
    def __init__(self, config: RegimeConfig = None):
        self.config = config or RegimeConfig()
        self.detector = RegimeDetector(config)

    def analyze_universe_regimes(self, prices_dict: Dict[str, pd.DataFrame]) -> Dict:
        regime_counts = {
            "volatility": {},
            "trend": {},
            "structure": {}
        }
        current_regimes = {}

        for ticker, df in prices_dict.items():
            try:
                current = self.detector.get_current_regime(df)
                current_regimes[ticker] = current

                vol_regime = current.get("volatility_regime")
                trend_regime = current.get("trend_regime")
                structure = current.get("market_structure")

                if vol_regime:
                    regime_counts["volatility"][vol_regime] = regime_counts["volatility"].get(vol_regime, 0) + 1
                if trend_regime:
                    regime_counts["trend"][trend_regime] = regime_counts["trend"].get(trend_regime, 0) + 1
                if structure:
                    regime_counts["structure"][structure] = regime_counts["structure"].get(structure, 0) + 1
            except Exception as e:
                print(f"⚠️ {ticker} regime 分析失敗: {e}")

        total = len(current_regimes) if current_regimes else 1
        regime_pct = {
            "volatility": {k: v / total for k, v in regime_counts["volatility"].items()},
            "trend": {k: v / total for k, v in regime_counts["trend"].items()},
            "structure": {k: v / total for k, v in regime_counts["structure"].items()},
        }

        market_regime = self._determine_market_regime(regime_pct)

        return {
            "timestamp": pd.Timestamp.now(),
            "total_stocks": len(current_regimes),
            "regime_counts": regime_counts,
            "regime_percentages": regime_pct,
            "market_regime": market_regime,
            "individual_regimes": current_regimes
        }

    def _determine_market_regime(self, regime_pct: Dict) -> str:
        vol_regimes = regime_pct["volatility"]
        trend_regimes = regime_pct["trend"]

        high_vol_pct = vol_regimes.get(VolatilityRegime.HIGH.value, 0) + vol_regimes.get(VolatilityRegime.EXTREME.value, 0)
        uptrend_pct = trend_regimes.get(TrendRegime.STRONG_UPTREND.value, 0) + trend_regimes.get(TrendRegime.WEAK_UPTREND.value, 0)
        downtrend_pct = trend_regimes.get(TrendRegime.STRONG_DOWNTREND.value, 0) + trend_regimes.get(TrendRegime.WEAK_DOWNTREND.value, 0)

        if high_vol_pct > 0.5:
            if downtrend_pct > 0.5:
                return "bear_market_high_vol"
            elif uptrend_pct > 0.5:
                return "bull_market_high_vol"
            else:
                return "choppy_high_vol"
        else:
            if downtrend_pct > 0.5:
                return "bear_market_low_vol"
            elif uptrend_pct > 0.5:
                return "bull_market_low_vol"
            else:
                return "sideways_low_vol"

    def calculate_market_correlation(self, prices_dict: Dict[str, pd.DataFrame], window: int = None) -> pd.DataFrame:
        window = window or self.config.correlation_window

        returns_dict = {}
        for ticker, df in prices_dict.items():
            if "Close" in df.columns:
                returns_dict[ticker] = df["Close"].pct_change()

        if not returns_dict:
            return pd.DataFrame()

        returns_df = pd.DataFrame(returns_dict)
        return returns_df.rolling(window=window).corr()

    def get_average_correlation(self, prices_dict: Dict[str, pd.DataFrame]) -> float:
        corr_matrix = self.calculate_market_correlation(prices_dict)
        if corr_matrix.empty:
            return np.nan

        lvl0 = corr_matrix.index.get_level_values(0)
        if len(lvl0) == 0:
            return np.nan

        latest_date = lvl0.max()
        latest_corr = corr_matrix.loc[latest_date]

        if latest_corr.empty:
            return np.nan

        mask = np.triu(np.ones_like(latest_corr, dtype=bool), k=1)
        vals = latest_corr.where(mask).stack()
        if vals.empty:
            return np.nan
        return float(vals.mean())


class RegimeLayer:
    def __init__(self, config: RegimeConfig = None):
        self.config = config or RegimeConfig()
        self.detector = RegimeDetector(config)
        self.universe_analyzer = UniverseRegimeAnalyzer(config)

    def process_single_ticker(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.detector.detect_all_regimes(df)

    def process_universe(self, prices_dict: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.DataFrame], Dict]:
        individual_regimes = {}
        for ticker, df in prices_dict.items():
            try:
                individual_regimes[ticker] = self.process_single_ticker(df)
            except Exception as e:
                print(f"❌ {ticker} regime detection 失敗: {e}")

        market_analysis = self.universe_analyzer.analyze_universe_regimes(prices_dict)
        return individual_regimes, market_analysis

    def generate_regime_report(self, market_analysis: Dict, output_path: str = None):
        print("\n" + "=" * 60)
        print("🌊 Market Regime 分析報告")
        print("=" * 60)
        print(f"分析時間：{market_analysis['timestamp']}")
        print(f"股票數量：{market_analysis['total_stocks']}")
        print(f"\n整體市場 Regime：{market_analysis['market_regime']}")

        print("\n📊 Volatility Regime 分佈：")
        for regime, pct in market_analysis["regime_percentages"]["volatility"].items():
            print(f"  {regime}: {pct:.1%}")

        print("\n📈 Trend Regime 分佈：")
        for regime, pct in market_analysis["regime_percentages"]["trend"].items():
            print(f"  {regime}: {pct:.1%}")

        print("\n🏗️ Market Structure 分佈：")
        for regime, pct in market_analysis["regime_percentages"]["structure"].items():
            print(f"  {regime}: {pct:.1%}")

        print("=" * 60 + "\n")

        if output_path:
            import json
            with open(output_path, "w") as f:
                json.dump(market_analysis, f, indent=2, default=str)
            print(f"✅ 詳細報告已保存至：{output_path}")