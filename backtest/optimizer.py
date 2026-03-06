# -*- coding: utf-8 -*-
"""
Strategy Optimizer - 機構級參數優化（修正版）

修正重點：
1) WFO anchored 模式修正（避免死循環）
2) grid search 並行模式兼容性提升（pickle 風險降低）
3) OOS 合併更穩定（支援 metrics/equity_curve 多種返回）
4) overfitting 分析防呆（consistency/slope/small sample）
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Callable, Optional, Tuple
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import warnings
import inspect

warnings.filterwarnings("ignore")


def _evaluate_params_worker(args) -> Dict:
    """
    top-level worker（可被 multiprocessing pickle）
    """
    backtest_func, params, data_dict, start_date, end_date, metric = args
    try:
        metrics = backtest_func(params, data_dict, start_date, end_date)
        metric_value = StrategyOptimizer.extract_metric_static(metrics, metric)
        return {
            "params": params,
            "metrics": metrics,
            "metric_value": metric_value
        }
    except Exception:
        return {
            "params": params,
            "metrics": {},
            "metric_value": -np.inf
        }


class StrategyOptimizer:
    def __init__(
        self,
        metric: str = "sharpe",
        n_jobs: int = 4,
        verbose: bool = True
    ):
        self.metric = metric
        self.n_jobs = n_jobs
        self.verbose = verbose

    @staticmethod
    def extract_metric_static(metrics: Dict[str, float], metric: str) -> float:
        if not metrics:
            return -np.inf

        if metric == "robust_sharpe":
            sharpe = float(metrics.get("sharpe", 0.0))
            max_dd = abs(float(metrics.get("max_drawdown", 0.0)))
            robust_score = sharpe / (1.0 + max_dd)

            num_trades = int(metrics.get("total_trades", 0))
            if num_trades < 20:
                robust_score *= 0.5
            return float(robust_score)

        val = metrics.get(metric, -np.inf)
        if metric == "max_drawdown":
            return -abs(float(val))
        return float(val)

    def _extract_metric(self, metrics: Dict[str, float]) -> float:
        return self.extract_metric_static(metrics, self.metric)

    def _can_parallel(self, backtest_func: Callable) -> bool:
        """
        粗略檢查 callable 能否 multiprocessing（避免 bound/local lambda 問題）
        """
        try:
            if inspect.ismethod(backtest_func):
                return False
            if "<lambda>" in getattr(backtest_func, "__name__", ""):
                return False
            qn = getattr(backtest_func, "__qualname__", "")
            if "<locals>" in qn:
                return False
            return True
        except Exception:
            return False

    def grid_search(
        self,
        backtest_func: Callable,
        param_grid: Dict[str, List],
        data_dict: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str
    ) -> Dict[str, Any]:
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        param_combinations = list(product(*param_values))

        if self.verbose:
            print(f"🔍 Grid Search: {len(param_combinations)} 個參數組合")

        all_results: List[Dict] = []

        use_parallel = self.n_jobs > 1 and self._can_parallel(backtest_func)

        if not use_parallel:
            for combo in tqdm(param_combinations, desc="Grid Search", disable=not self.verbose):
                params = dict(zip(param_names, combo))
                result = self._evaluate_params(backtest_func, params, data_dict, start_date, end_date)
                all_results.append(result)
        else:
            worker_args = [
                (backtest_func, dict(zip(param_names, combo)), data_dict, start_date, end_date, self.metric)
                for combo in param_combinations
            ]
            with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                futures = [executor.submit(_evaluate_params_worker, args) for args in worker_args]
                with tqdm(total=len(futures), desc="Grid Search", disable=not self.verbose) as pbar:
                    for fut in as_completed(futures):
                        try:
                            all_results.append(fut.result())
                        except Exception as e:
                            if self.verbose:
                                print(f"❌ 參數評估失敗: {e}")
                        finally:
                            pbar.update(1)

        if not all_results:
            return {
                "best_params": {},
                "best_metric": -np.inf,
                "best_metrics": {},
                "all_results": []
            }

        all_results.sort(key=lambda x: x.get("metric_value", -np.inf), reverse=True)
        best = all_results[0]

        return {
            "best_params": best.get("params", {}),
            "best_metric": best.get("metric_value", -np.inf),
            "best_metrics": best.get("metrics", {}),
            "all_results": all_results
        }

    def _evaluate_params(
        self,
        backtest_func: Callable,
        params: Dict,
        data_dict: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str
    ) -> Dict:
        try:
            metrics = backtest_func(params, data_dict, start_date, end_date)
            metric_value = self._extract_metric(metrics)
            return {"params": params, "metrics": metrics, "metric_value": metric_value}
        except Exception:
            return {"params": params, "metrics": {}, "metric_value": -np.inf}

    def walk_forward_optimization(
        self,
        backtest_func: Callable,
        param_grid: Dict[str, List],
        data_dict: Dict[str, pd.DataFrame],
        start_date: str,
        end_date: str,
        in_sample_months: int = 12,
        out_sample_months: int = 3,
        anchored: bool = False
    ) -> Dict[str, Any]:
        print(f"\n🔄 Walk-Forward Optimization")
        print(f"   IS: {in_sample_months} 月, OOS: {out_sample_months} 月")
        print(f"   Anchored: {anchored}")

        segments = self._generate_wfo_segments(
            start_date, end_date, in_sample_months, out_sample_months, anchored
        )

        print(f"   總共 {len(segments)} 個 fold\n")

        results = []
        for i, seg in enumerate(segments):
            print(f"📊 Fold {i+1}/{len(segments)}: IS={seg['is_start']} to {seg['is_end']}, OOS={seg['oos_start']} to {seg['oos_end']}")

            is_result = self.grid_search(
                backtest_func=backtest_func,
                param_grid=param_grid,
                data_dict=data_dict,
                start_date=seg["is_start"],
                end_date=seg["is_end"]
            )

            best_params = is_result["best_params"]
            best_metric_is = is_result["best_metric"]

            print(f"   ✅ IS 最佳參數: {best_params}")
            print(f"   ✅ IS {self.metric}: {best_metric_is:.4f}")

            oos_metrics = backtest_func(best_params, data_dict, seg["oos_start"], seg["oos_end"])
            oos_metric_value = self._extract_metric(oos_metrics)

            print(f"   📈 OOS {self.metric}: {oos_metric_value:.4f}")

            consistency = oos_metric_value / best_metric_is if best_metric_is not in (0, -np.inf) else 0.0
            print(f"   🎯 IS/OOS Consistency: {consistency:.2%}\n")

            results.append({
                "fold": i + 1,
                "is_start": seg["is_start"],
                "is_end": seg["is_end"],
                "oos_start": seg["oos_start"],
                "oos_end": seg["oos_end"],
                "best_params": best_params,
                "best_metric_in_sample": best_metric_is,
                "test_metrics": oos_metrics,
                "test_metric_value": oos_metric_value,
                "consistency": consistency
            })

        combined_oos = self._combine_oos_results(results, backtest_func, data_dict)
        overfitting_analysis = self._detect_overfitting(results)

        return {
            "segments": results,
            "combined_oos_metrics": combined_oos,
            "overfitting_analysis": overfitting_analysis
        }

    def _generate_wfo_segments(
        self,
        start_date: str,
        end_date: str,
        in_sample_months: int,
        out_sample_months: int,
        anchored: bool
    ) -> List[Dict]:
        """
        修正 anchored 邏輯：
        - anchored=True: IS 起點固定，IS 終點隨 fold 向前推進
        - anchored=False: rolling window
        """
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)

        if start >= end:
            return []

        segments = []
        fold_idx = 0

        if anchored:
            # 第一個 IS end
            is_end = start + pd.DateOffset(months=in_sample_months)
            while True:
                if is_end >= end:
                    break

                oos_start = is_end + pd.DateOffset(days=1)
                oos_end = oos_start + pd.DateOffset(months=out_sample_months)
                if oos_start > end:
                    break
                if oos_end > end:
                    oos_end = end

                segments.append({
                    "is_start": start.strftime("%Y-%m-%d"),
                    "is_end": is_end.strftime("%Y-%m-%d"),
                    "oos_start": oos_start.strftime("%Y-%m-%d"),
                    "oos_end": oos_end.strftime("%Y-%m-%d")
                })

                if oos_end >= end:
                    break

                # 關鍵：anchored 也要前進
                is_end = is_end + pd.DateOffset(months=out_sample_months)
                fold_idx += 1
                if fold_idx > 1000:
                    break
        else:
            current_start = start
            while True:
                is_start = current_start
                is_end = is_start + pd.DateOffset(months=in_sample_months)
                if is_end >= end:
                    break

                oos_start = is_end + pd.DateOffset(days=1)
                oos_end = oos_start + pd.DateOffset(months=out_sample_months)
                if oos_start > end:
                    break
                if oos_end > end:
                    oos_end = end

                segments.append({
                    "is_start": is_start.strftime("%Y-%m-%d"),
                    "is_end": is_end.strftime("%Y-%m-%d"),
                    "oos_start": oos_start.strftime("%Y-%m-%d"),
                    "oos_end": oos_end.strftime("%Y-%m-%d")
                })

                if oos_end >= end:
                    break

                current_start = oos_start
                fold_idx += 1
                if fold_idx > 1000:
                    break

        return segments

    def _extract_equity_curve_from_backtest_output(self, out: Any) -> Optional[pd.Series]:
        """
        支援多種 backtest_func 返回格式：
        1) dict 包含 equity_curve
        2) DataFrame 且有 equity 欄
        3) Series（直接當 equity）
        """
        if out is None:
            return None

        # dict case
        if isinstance(out, dict):
            eq = out.get("equity_curve")
            if eq is None:
                return None
            if isinstance(eq, pd.Series):
                return eq
            if isinstance(eq, pd.DataFrame) and "equity" in eq.columns:
                return eq["equity"]
            if isinstance(eq, list):
                return pd.Series(eq)
            return None

        # dataframe case
        if isinstance(out, pd.DataFrame):
            if "equity" in out.columns:
                return out["equity"]
            return None

        # series case
        if isinstance(out, pd.Series):
            return out

        return None

    def _combine_oos_results(
        self,
        segments: List[Dict],
        backtest_func: Callable,
        data_dict: Dict[str, pd.DataFrame]
    ) -> Dict:
        all_equity = []

        for seg in segments:
            params = seg["best_params"]
            oos_start = seg["oos_start"]
            oos_end = seg["oos_end"]

            try:
                out = backtest_func(params, data_dict, oos_start, oos_end)
                eq = self._extract_equity_curve_from_backtest_output(out)
                if eq is not None and len(eq) > 0:
                    all_equity.append(eq)
            except Exception as e:
                if self.verbose:
                    print(f"⚠️ 合併 OOS 結果失敗: {e}")

        if not all_equity:
            return {}

        combined_equity = pd.concat(all_equity).sort_index()
        if isinstance(combined_equity.index, pd.DatetimeIndex):
            combined_equity = combined_equity[~combined_equity.index.duplicated(keep="first")]

        from .universal_backtester import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer()
        combined_metrics = analyzer.analyze(pd.DataFrame({"equity": combined_equity}))
        combined_metrics["equity_curve"] = combined_equity
        return combined_metrics

    def _detect_overfitting(self, segments: List[Dict]) -> Dict[str, Any]:
        if len(segments) < 2:
            return {
                "overfitting_score": 0.0,
                "sharpe_degradation": 0.0,
                "avg_consistency": 0.0,
                "param_stability": {},
                "oos_trend_slope": None,
                "warnings": []
            }

        warnings_list: List[str] = []

        is_values = [float(seg.get("best_metric_in_sample", 0.0)) for seg in segments]
        oos_values = [float(seg.get("test_metric_value", 0.0)) for seg in segments]

        avg_is = np.mean(is_values) if is_values else 0.0
        avg_oos = np.mean(oos_values) if oos_values else 0.0

        sharpe_degradation = (avg_is - avg_oos) / abs(avg_is) if avg_is != 0 else 0.0
        if sharpe_degradation > 0.3:
            warnings_list.append(
                f"⚠️ IS/OOS 差異過大：IS={avg_is:.2f}, OOS={avg_oos:.2f} (degradation={sharpe_degradation:.1%})"
            )

        param_variations = {}
        param_keys = list(segments[0]["best_params"].keys()) if segments and segments[0].get("best_params") else []

        for key in param_keys:
            values = [seg["best_params"].get(key) for seg in segments]
            if all(isinstance(v, (int, float, np.number)) for v in values):
                values_arr = np.array(values, dtype=float)
                mean_val = float(np.mean(values_arr))
                std_val = float(np.std(values_arr))
                cv = (std_val / abs(mean_val)) if mean_val != 0 else (std_val if std_val > 0 else 0.0)
                param_variations[key] = cv
                if cv > 0.5:
                    warnings_list.append(f"⚠️ 參數 {key} 不穩定：mean={mean_val:.2f}, std={std_val:.2f}, CV={cv:.1%}")

        slope = None
        if len(oos_values) >= 3:
            x = np.arange(len(oos_values))
            slope = float(np.polyfit(x, oos_values, 1)[0])
            if slope < -0.1:
                warnings_list.append(f"⚠️ OOS 表現逐漸衰退：slope={slope:.3f}")

        consistencies = [float(seg.get("consistency", 0.0)) for seg in segments]
        consistencies = [c for c in consistencies if np.isfinite(c)]
        avg_consistency = float(np.mean(consistencies)) if consistencies else 0.0
        if avg_consistency < 0.7:
            warnings_list.append(f"⚠️ IS/OOS 一致性低：平均 {avg_consistency:.1%}")

        overfitting_score = min(1.0, max(0.0, sharpe_degradation) + len(warnings_list) * 0.15)

        return {
            "overfitting_score": overfitting_score,
            "sharpe_degradation": float(sharpe_degradation),
            "avg_consistency": avg_consistency,
            "param_stability": param_variations,
            "oos_trend_slope": slope,
            "warnings": warnings_list
        }

    def print_wfo_summary(self, wfo_result: Dict):
        print("\n" + "=" * 60)
        print("🔄 Walk-Forward Optimization 摘要")
        print("=" * 60)

        segments = wfo_result.get("segments", [])
        combined = wfo_result.get("combined_oos_metrics", {})
        overfitting = wfo_result.get("overfitting_analysis", {})

        print(f"\n📊 總共 {len(segments)} 個 fold")

        if segments:
            avg_is = np.mean([s["best_metric_in_sample"] for s in segments])
            avg_oos = np.mean([s["test_metric_value"] for s in segments])
        else:
            avg_is, avg_oos = 0.0, 0.0

        print(f"\n📈 平均表現:")
        print(f"  IS  {self.metric}: {avg_is:.4f}")
        print(f"  OOS {self.metric}: {avg_oos:.4f}")
        print(f"  Consistency:     {overfitting.get('avg_consistency', 0.0):.1%}")

        if combined:
            print(f"\n🎯 合併 OOS 表現:")
            print(f"  Total Return:    {combined.get('total_return', 0):.2%}")
            print(f"  Annual Return:   {combined.get('ann_return', 0):.2%}")
            print(f"  Sharpe:          {combined.get('sharpe', 0):.2f}")
            print(f"  Max Drawdown:    {combined.get('max_drawdown', 0):.2%}")

        print(f"\n⚠️ Overfitting 分析:")
        print(f"  Overfitting Score: {overfitting.get('overfitting_score', 0.0):.2f} (0=好, 1=差)")
        print(f"  Sharpe Degradation: {overfitting.get('sharpe_degradation', 0.0):.1%}")

        warnings_list = overfitting.get("warnings", [])
        if warnings_list:
            print(f"\n  警告:")
            for w in warnings_list:
                print(f"    {w}")
        else:
            print(f"  ✅ 無明顯 overfitting 跡象")

        print("=" * 60 + "\n")


class MonteCarloSimulator:
    def __init__(self, n_simulations: int = 1000, confidence_level: float = 0.95):
        self.n_simulations = n_simulations
        self.confidence_level = confidence_level

    def simulate_returns(self, returns: pd.Series, n_periods: int = None) -> Dict[str, Any]:
        if returns is None or len(returns) == 0:
            return {}

        returns = pd.Series(returns).dropna()
        if len(returns) == 0:
            return {}

        if n_periods is None:
            n_periods = len(returns)

        simulated_paths = []
        arr = returns.values

        for _ in range(self.n_simulations):
            sampled_returns = np.random.choice(arr, size=n_periods, replace=True)
            cumulative = np.cumprod(1 + sampled_returns)
            simulated_paths.append(cumulative[-1])

        simulated_paths = np.array(simulated_paths)

        mean_return = np.mean(simulated_paths) - 1
        median_return = np.median(simulated_paths) - 1
        std_return = np.std(simulated_paths)

        lower_percentile = (1 - self.confidence_level) / 2
        upper_percentile = 1 - lower_percentile

        ci_lower = np.percentile(simulated_paths, lower_percentile * 100) - 1
        ci_upper = np.percentile(simulated_paths, upper_percentile * 100) - 1
        prob_loss = np.sum(simulated_paths < 1) / self.n_simulations

        return {
            "mean_return": float(mean_return),
            "median_return": float(median_return),
            "std_return": float(std_return),
            "ci_lower": float(ci_lower),
            "ci_upper": float(ci_upper),
            "prob_loss": float(prob_loss),
            "simulated_paths": simulated_paths
        }

    def print_simulation_summary(self, result: Dict):
        if not result:
            print("⚠️ 無模擬結果")
            return

        print("\n" + "=" * 60)
        print("🎲 Monte Carlo 模擬結果")
        print("=" * 60)

        print(f"\n模擬次數: {self.n_simulations}")
        print(f"置信水平: {self.confidence_level:.0%}")

        print(f"\n📊 收益率分佈:")
        print(f"  平均:   {result['mean_return']:.2%}")
        print(f"  中位數: {result['median_return']:.2%}")
        print(f"  標準差: {result['std_return']:.2%}")

        print(f"\n📈 {self.confidence_level:.0%} 置信區間:")
        print(f"  下界:   {result['ci_lower']:.2%}")
        print(f"  上界:   {result['ci_upper']:.2%}")

        print(f"\n⚠️ 風險:")
        print(f"  虧損概率: {result['prob_loss']:.1%}")

        print("=" * 60 + "\n")