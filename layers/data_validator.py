# -*- coding: utf-8 -*-
"""
Data Quality Validation Module（修正版）
機構級數據驗證邏輯

修正重點：
1) 使用 config 的 max_missing_pct（原本未用）
2) 對空 DataFrame / 缺欄位做防呆
3) gap 檢查改為 business-day 角度較穩
4) 報告打印防止除零錯誤
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
from datetime import datetime


class DataValidator:
    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.min_data_points = self.config.get("min_data_points", 252)
        self.max_missing_pct = self.config.get("max_missing_pct", 0.10)
        self.max_quality_issue_pct = self.config.get("max_quality_issue_pct", 0.05)
        self.max_logic_error_pct = self.config.get("max_logic_error_pct", 0.01)
        self.max_gap_bdays = self.config.get("max_gap_bdays", 7)

        self.required_cols = ["Open", "High", "Low", "Close", "Volume"]

    def _normalize_df(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None:
            return pd.DataFrame(columns=self.required_cols)

        out = df.copy()

        if not isinstance(out.index, pd.DatetimeIndex):
            try:
                out.index = pd.to_datetime(out.index)
            except Exception:
                pass

        # 補缺欄位（留 NaN）
        for c in self.required_cols:
            if c not in out.columns:
                out[c] = np.nan

        # 排序 + 去重 index
        if isinstance(out.index, pd.DatetimeIndex):
            out = out[~out.index.duplicated(keep="first")].sort_index()

        return out

    def validate_single_ticker(self, df: pd.DataFrame, ticker: str) -> Dict[str, Any]:
        issues: List[str] = []
        metrics: Dict[str, Any] = {}

        df = self._normalize_df(df)
        n = len(df)
        metrics["length"] = n

        if n == 0:
            issues.append("empty_data")
            return {
                "ticker": ticker,
                "is_valid": False,
                "issues": issues,
                "metrics": metrics
            }

        # 1) 數據長度
        if n < self.min_data_points:
            issues.append(f"insufficient_data (只有 {n} 個數據點)")

        # 2) 基本邏輯（只在必要欄有值時檢查）
        o = df["Open"]
        h = df["High"]
        l = df["Low"]
        c = df["Close"]
        v = df["Volume"]

        logic_mask = o.notna() & h.notna() & l.notna() & c.notna() & v.notna()
        if logic_mask.any():
            sub = df.loc[logic_mask]
            logic_ok = (
                (sub["High"] >= sub[["Open", "Close"]].max(axis=1)) &
                (sub["Low"] <= sub[["Open", "Close"]].min(axis=1)) &
                (sub["High"] >= sub["Low"]) &
                (sub["Volume"] >= 0)
            )
            logic_error_pct = (~logic_ok).sum() / max(1, len(sub))
        else:
            logic_error_pct = 1.0  # 全無可用欄位，視為嚴重問題

        metrics["logic_error_pct"] = float(logic_error_pct)
        if logic_error_pct > self.max_logic_error_pct:
            issues.append(f"logic_errors ({logic_error_pct:.2%})")

        # 3) 缺失值（使用 config 閾值）
        missing_pct = df[self.required_cols].isnull().sum().sum() / (n * len(self.required_cols))
        metrics["missing_pct"] = float(missing_pct)
        if missing_pct > self.max_missing_pct:
            issues.append(f"missing_values ({missing_pct:.2%})")

        # 4) quality flag
        if "data_quality_issue" in df.columns:
            quality_issue_pct = df["data_quality_issue"].fillna(False).astype(bool).sum() / n
            metrics["quality_issue_pct"] = float(quality_issue_pct)
            if quality_issue_pct > self.max_quality_issue_pct:
                issues.append(f"quality_issues ({quality_issue_pct:.2%})")
        else:
            metrics["quality_issue_pct"] = 0.0

        # 5) 日期缺口（business-day 近似）
        if isinstance(df.index, pd.DatetimeIndex) and n > 1:
            idx = df.index.sort_values()
            bdiff = np.diff(idx.values.astype("datetime64[D]")).astype(int)
            # 粗略把日差視作日曆日，閾值用較保守 bdays 近似；可再升級為 np.busday_count
            max_gap_days = int(np.max(bdiff)) if len(bdiff) > 0 else 0
            metrics["max_gap_days"] = max_gap_days

            # 轉成近似 business-day（/1.4）
            approx_bdays = int(round(max_gap_days / 1.4))
            metrics["max_gap_bdays_approx"] = approx_bdays

            if approx_bdays > self.max_gap_bdays:
                issues.append(f"data_gap ({approx_bdays} 個交易日近似)")
        else:
            metrics["max_gap_days"] = None
            metrics["max_gap_bdays_approx"] = None

        # 6) 零/負價格
        invalid_price_mask = (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        zero_prices = int(invalid_price_mask.fillna(False).sum())
        metrics["zero_or_negative_prices"] = zero_prices
        if zero_prices > 0:
            issues.append(f"invalid_prices ({zero_prices} 個零/負值)")

        return {
            "ticker": ticker,
            "is_valid": len(issues) == 0,
            "issues": issues,
            "metrics": metrics
        }

    def validate_universe(self, prices_dict: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_tickers": len(prices_dict),
            "valid_tickers": 0,
            "invalid_tickers": 0,
            "ticker_reports": {},
            "summary": {}
        }

        valid_tickers = []
        invalid_tickers = []

        for ticker, df in prices_dict.items():
            result = self.validate_single_ticker(df, ticker)
            report["ticker_reports"][ticker] = result
            if result["is_valid"]:
                valid_tickers.append(ticker)
            else:
                invalid_tickers.append(ticker)

        report["valid_tickers"] = len(valid_tickers)
        report["invalid_tickers"] = len(invalid_tickers)
        report["valid_ticker_list"] = valid_tickers
        report["invalid_ticker_list"] = invalid_tickers

        all_metrics = [r["metrics"] for r in report["ticker_reports"].values()]
        if all_metrics:
            report["summary"] = {
                "avg_length": float(np.mean([m.get("length", 0) for m in all_metrics])),
                "avg_missing_pct": float(np.mean([m.get("missing_pct", 0.0) for m in all_metrics])),
                "avg_quality_issue_pct": float(np.mean([m.get("quality_issue_pct", 0.0) for m in all_metrics])),
                "avg_logic_error_pct": float(np.mean([m.get("logic_error_pct", 0.0) for m in all_metrics])),
            }

        return report

    def filter_valid_tickers(self, prices_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        report = self.validate_universe(prices_dict)
        valid_tickers = report["valid_ticker_list"]

        filtered = {ticker: prices_dict[ticker] for ticker in valid_tickers if ticker in prices_dict}

        print(f"✅ 數據驗證完成：{len(filtered)}/{len(prices_dict)} 個股票通過驗證")
        if report["invalid_tickers"] > 0:
            print(f"⚠️ {report['invalid_tickers']} 個股票被過濾：")
            for ticker in report["invalid_ticker_list"][:10]:
                issues = report["ticker_reports"][ticker]["issues"]
                print(f"   - {ticker}: {', '.join(issues)}")

        return filtered

    def generate_report(self, prices_dict: Dict[str, pd.DataFrame], output_path: str = None):
        report = self.validate_universe(prices_dict)

        print("\n" + "=" * 60)
        print("📊 數據質量報告")
        print("=" * 60)

        total = report["total_tickers"]
        valid = report["valid_tickers"]
        invalid = report["invalid_tickers"]

        valid_pct = (valid / total) if total > 0 else 0.0
        invalid_pct = (invalid / total) if total > 0 else 0.0

        print(f"總股票數：{total}")
        print(f"有效股票：{valid} ({valid_pct:.1%})")
        print(f"無效股票：{invalid} ({invalid_pct:.1%})")

        if report["summary"]:
            print(f"\n平均數據長度：{report['summary']['avg_length']:.0f} 天")
            print(f"平均缺失率：{report['summary']['avg_missing_pct']:.2%}")
            print(f"平均質量問題率：{report['summary']['avg_quality_issue_pct']:.2%}")
            print(f"平均邏輯錯誤率：{report['summary']['avg_logic_error_pct']:.2%}")

        if output_path:
            import json
            with open(output_path, "w") as f:
                json.dump(report, f, indent=2, default=str)
            print(f"\n✅ 詳細報告已保存至：{output_path}")

        print("=" * 60 + "\n")
        return report