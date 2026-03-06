# -*- coding: utf-8 -*-
"""
Technical Layer - 機構級技術指標計算（修正版）

修正重點：
1) 多個分母加 zero-protection（BB/Stoch/Williams/ADX）
2) VWAP 註解明確（在日線資料屬 cumulative proxy）
3) 少量 Series 對齊安全修正
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from dataclasses import dataclass


@dataclass
class IndicatorConfig:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    adx_period: int = 14
    stoch_k_period: int = 14
    stoch_d_period: int = 3
    sma_periods: List[int] = None
    ema_periods: List[int] = None

    def __post_init__(self):
        if self.sma_periods is None:
            self.sma_periods = [20, 50, 200]
        if self.ema_periods is None:
            self.ema_periods = [12, 26]


class TechnicalIndicators:
    def __init__(self, config: IndicatorConfig = None):
        self.config = config or IndicatorConfig()

    def calculate_sma(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        periods = periods or self.config.sma_periods
        result = df.copy()
        for period in periods:
            result[f"SMA_{period}"] = df["Close"].rolling(window=period).mean()
        return result

    def calculate_ema(self, df: pd.DataFrame, periods: List[int] = None) -> pd.DataFrame:
        periods = periods or self.config.ema_periods
        result = df.copy()
        for period in periods:
            result[f"EMA_{period}"] = df["Close"].ewm(span=period, adjust=False).mean()
        return result

    def calculate_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        ema_fast = df["Close"].ewm(span=self.config.macd_fast, adjust=False).mean()
        ema_slow = df["Close"].ewm(span=self.config.macd_slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=self.config.macd_signal, adjust=False).mean()
        histogram = macd - signal
        result["MACD"] = macd
        result["MACD_Signal"] = signal
        result["MACD_Hist"] = histogram
        return result

    def calculate_adx(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        period = period or self.config.adx_period
        result = df.copy()

        high = df["High"]
        low = df["Low"]

        high_diff = high.diff()
        low_diff = -low.diff()

        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0.0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0.0)

        atr = self._calculate_atr_series(df, period).replace(0, np.nan)

        plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr)

        denom = (plus_di + minus_di).replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / denom
        adx = dx.ewm(span=period, adjust=False).mean()

        result["ADX"] = adx
        result["Plus_DI"] = plus_di
        result["Minus_DI"] = minus_di
        return result

    def calculate_rsi(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        period = period or self.config.rsi_period
        result = df.copy()

        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)

        avg_gain = gain.ewm(span=period, adjust=False).mean()
        avg_loss = loss.ewm(span=period, adjust=False).mean().replace(0, np.nan)

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

        result["RSI"] = rsi.fillna(50.0)
        return result

    def calculate_stochastic(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        k_period = self.config.stoch_k_period
        d_period = self.config.stoch_d_period

        low_min = df["Low"].rolling(window=k_period).min()
        high_max = df["High"].rolling(window=k_period).max()
        denom = (high_max - low_min).replace(0, np.nan)

        stoch_k = 100 * (df["Close"] - low_min) / denom
        stoch_d = stoch_k.rolling(window=d_period).mean()

        result["Stoch_K"] = stoch_k
        result["Stoch_D"] = stoch_d
        return result

    def calculate_williams_r(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        result = df.copy()

        high_max = df["High"].rolling(window=period).max()
        low_min = df["Low"].rolling(window=period).min()
        denom = (high_max - low_min).replace(0, np.nan)

        williams_r = -100 * (high_max - df["Close"]) / denom
        result["Williams_R"] = williams_r
        return result

    def calculate_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()

        period = self.config.bb_period
        num_std = self.config.bb_std

        sma = df["Close"].rolling(window=period).mean()
        std = df["Close"].rolling(window=period).std(ddof=0)

        upper = sma + (std * num_std)
        lower = sma - (std * num_std)

        band_width_denom = sma.replace(0, np.nan)
        band_pos_denom = (upper - lower).replace(0, np.nan)

        result["BB_Middle"] = sma
        result["BB_Upper"] = upper
        result["BB_Lower"] = lower
        result["BB_Width"] = (upper - lower) / band_width_denom
        result["BB_Position"] = (df["Close"] - lower) / band_pos_denom

        return result

    def calculate_atr(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        period = period or self.config.atr_period
        result = df.copy()

        atr = self._calculate_atr_series(df, period)
        result["ATR"] = atr
        result["ATR_Percent"] = (atr / df["Close"].replace(0, np.nan)) * 100
        return result

    def _calculate_atr_series(self, df: pd.DataFrame, period: int) -> pd.Series:
        high = df["High"]
        low = df["Low"]
        close_prev = df["Close"].shift(1)

        tr1 = high - low
        tr2 = (high - close_prev).abs()
        tr3 = (low - close_prev).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.ewm(span=period, adjust=False).mean()
        return atr

    def calculate_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()

        price_change = df["Close"].diff()
        volume_direction = np.where(
            price_change > 0, df["Volume"],
            np.where(price_change < 0, -df["Volume"], 0)
        )
        obv = pd.Series(volume_direction, index=df.index).cumsum()
        result["OBV"] = obv
        result["OBV_EMA"] = obv.ewm(span=20, adjust=False).mean()
        return result

    def calculate_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        注意：對日線資料，這是 cumulative typical-price VWAP proxy，
        並非 intraday session VWAP。
        """
        result = df.copy()

        typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
        vol_cum = df["Volume"].cumsum().replace(0, np.nan)
        vwap = (typical_price * df["Volume"]).cumsum() / vol_cum

        result["VWAP"] = vwap
        return result

    def calculate_pivot_points(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()

        high_prev = df["High"].shift(1)
        low_prev = df["Low"].shift(1)
        close_prev = df["Close"].shift(1)

        pivot = (high_prev + low_prev + close_prev) / 3

        result["Pivot"] = pivot
        result["R1"] = 2 * pivot - low_prev
        result["R2"] = pivot + (high_prev - low_prev)
        result["S1"] = 2 * pivot - high_prev
        result["S2"] = pivot - (high_prev - low_prev)

        return result

    def calculate_price_channels(self, df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
        result = df.copy()

        upper = df["High"].rolling(window=period).max()
        lower = df["Low"].rolling(window=period).min()
        middle = (upper + lower) / 2

        result["Channel_Upper"] = upper
        result["Channel_Lower"] = lower
        result["Channel_Middle"] = middle

        return result

    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        result = self.calculate_sma(result)
        result = self.calculate_ema(result)
        result = self.calculate_macd(result)
        result = self.calculate_adx(result)

        result = self.calculate_rsi(result)
        result = self.calculate_stochastic(result)
        result = self.calculate_williams_r(result)

        result = self.calculate_bollinger_bands(result)
        result = self.calculate_atr(result)

        result = self.calculate_obv(result)
        result = self.calculate_vwap(result)

        result = self.calculate_pivot_points(result)
        result = self.calculate_price_channels(result)
        return result


class TechnicalLayer:
    def __init__(self, config: IndicatorConfig = None):
        self.config = config or IndicatorConfig()
        self.calculator = TechnicalIndicators(config)

    def process_single_ticker(self, df: pd.DataFrame, indicators: List[str] = None) -> pd.DataFrame:
        if indicators is None:
            return self.calculator.calculate_all(df)

        result = df.copy()
        indicator_map = {
            "sma": self.calculator.calculate_sma,
            "ema": self.calculator.calculate_ema,
            "macd": self.calculator.calculate_macd,
            "rsi": self.calculator.calculate_rsi,
            "bb": self.calculator.calculate_bollinger_bands,
            "atr": self.calculator.calculate_atr,
            "adx": self.calculator.calculate_adx,
            "stoch": self.calculator.calculate_stochastic,
            "williams": self.calculator.calculate_williams_r,
            "obv": self.calculator.calculate_obv,
            "vwap": self.calculator.calculate_vwap,
            "pivot": self.calculator.calculate_pivot_points,
            "channel": self.calculator.calculate_price_channels,
        }

        for indicator in indicators:
            if indicator in indicator_map:
                result = indicator_map[indicator](result)

        return result

    def process_universe(
        self,
        prices_dict: Dict[str, pd.DataFrame],
        indicators: List[str] = None,
        parallel: bool = True
    ) -> Dict[str, pd.DataFrame]:
        if not parallel:
            out = {}
            for ticker, df in prices_dict.items():
                try:
                    out[ticker] = self.process_single_ticker(df, indicators)
                except Exception as e:
                    print(f"❌ {ticker} 技術指標計算失敗: {e}")
            return out

        from concurrent.futures import ThreadPoolExecutor, as_completed
        from tqdm import tqdm

        out = {}
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {
                executor.submit(self.process_single_ticker, df, indicators): ticker
                for ticker, df in prices_dict.items()
            }
            with tqdm(total=len(futures), desc="計算技術指標") as pbar:
                for future in as_completed(futures):
                    ticker = futures[future]
                    try:
                        out[ticker] = future.result()
                    except Exception as e:
                        print(f"❌ {ticker} 技術指標計算失敗: {e}")
                    finally:
                        pbar.update(1)

        return out

    def get_indicator_summary(self, df: pd.DataFrame) -> Dict:
        if df.empty:
            return {}

        latest = df.iloc[-1]
        summary = {
            "price": latest.get("Close"),
            "trend": {},
            "momentum": {},
            "volatility": {},
            "volume": {}
        }

        if "SMA_50" in latest and "SMA_200" in latest:
            summary["trend"]["golden_cross"] = latest["SMA_50"] > latest["SMA_200"]

        if "MACD" in latest and "MACD_Signal" in latest:
            summary["trend"]["macd_bullish"] = latest["MACD"] > latest["MACD_Signal"]

        if "ADX" in latest:
            summary["trend"]["adx"] = latest["ADX"]
            summary["trend"]["strong_trend"] = latest["ADX"] > 25

        if "RSI" in latest:
            summary["momentum"]["rsi"] = latest["RSI"]
            summary["momentum"]["oversold"] = latest["RSI"] < 30
            summary["momentum"]["overbought"] = latest["RSI"] > 70

        if "Stoch_K" in latest:
            summary["momentum"]["stoch_k"] = latest["Stoch_K"]
            summary["momentum"]["stoch_oversold"] = latest["Stoch_K"] < 20
            summary["momentum"]["stoch_overbought"] = latest["Stoch_K"] > 80

        if "ATR_Percent" in latest:
            summary["volatility"]["atr_percent"] = latest["ATR_Percent"]

        if "BB_Position" in latest:
            summary["volatility"]["bb_position"] = latest["BB_Position"]
            summary["volatility"]["near_upper_band"] = latest["BB_Position"] > 0.9
            summary["volatility"]["near_lower_band"] = latest["BB_Position"] < 0.1

        if "OBV" in latest and "OBV_EMA" in latest:
            summary["volume"]["obv_bullish"] = latest["OBV"] > latest["OBV_EMA"]

        return summary