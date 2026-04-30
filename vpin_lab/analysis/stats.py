#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistical analysis utilities for VPIN Lab

This module provides statistical analysis functions for VPIN results
and related market microstructure metrics.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, List, Optional, cast
import logging

from ..exceptions import AnalysisError


class VPINStats:
    """
    Statistical analysis utilities for VPIN data.

    This class provides various statistical analysis functions
    for VPIN results and market microstructure analysis.
    """

    def __init__(self):
        """Initialize VPIN statistics analyzer."""
        self.logger = logging.getLogger(self.__class__.__name__)

    def calculate_descriptive_stats(self, vpin_series: pd.Series) -> Dict[str, float]:
        """
        Calculate descriptive statistics for VPIN values.

        Args:
            vpin_series: Series of VPIN values

        Returns:
            Dict[str, float]: Descriptive statistics
        """
        try:
            if vpin_series.empty:
                raise AnalysisError("Empty VPIN series provided")

            # Remove NaN values
            clean_series = vpin_series.dropna()

            if clean_series.empty:
                raise AnalysisError("No valid VPIN values after removing NaN")

            stats_dict = {
                "count": len(clean_series),
                "mean": clean_series.mean(),
                "std": clean_series.std(),
                "min": clean_series.min(),
                "max": clean_series.max(),
                "median": clean_series.median(),
                "q25": clean_series.quantile(0.25),
                "q75": clean_series.quantile(0.75),
                "iqr": clean_series.quantile(0.75) - clean_series.quantile(0.25),
                "skewness": stats.skew(clean_series),
                "kurtosis": stats.kurtosis(clean_series),
                "variance": clean_series.var(),
                "cv": clean_series.std() / clean_series.mean()
                if clean_series.mean() != 0
                else np.inf,
            }

            # Add percentiles
            percentiles = [1, 5, 10, 90, 95, 99]
            for p in percentiles:
                stats_dict[f"p{p}"] = clean_series.quantile(p / 100)

            return stats_dict

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to calculate descriptive statistics: {str(e)}")

    def calculate_threshold_statistics(
        self, vpin_series: pd.Series, thresholds: Optional[List[float]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate statistics for different VPIN threshold levels.

        Args:
            vpin_series: Series of VPIN values
            thresholds: List of threshold values to analyze

        Returns:
            Dict[str, Dict[str, float]]: Threshold statistics
        """
        try:
            if thresholds is None:
                thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

            clean_series = vpin_series.dropna()

            if clean_series.empty:
                raise AnalysisError("No valid VPIN values")

            threshold_stats = {}

            for threshold in thresholds:
                above_threshold = clean_series > threshold
                count_above = above_threshold.sum()
                pct_above = (count_above / len(clean_series)) * 100

                # Calculate statistics for values above threshold
                values_above = clean_series[above_threshold]

                stats_dict = {
                    "count_above": count_above,
                    "percentage_above": pct_above,
                    "mean_above": values_above.mean()
                    if len(values_above) > 0
                    else np.nan,
                    "std_above": values_above.std()
                    if len(values_above) > 0
                    else np.nan,
                    "max_above": values_above.max()
                    if len(values_above) > 0
                    else np.nan,
                }

                threshold_stats[f"threshold_{threshold:.1f}"] = stats_dict

            return threshold_stats

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to calculate threshold statistics: {str(e)}")

    def calculate_autocorrelation(
        self, vpin_series: pd.Series, max_lags: int = 20
    ) -> Dict[str, Any]:
        """
        Calculate autocorrelation statistics for VPIN series.

        Args:
            vpin_series: Series of VPIN values
            max_lags: Maximum number of lags to calculate

        Returns:
            Dict[str, Any]: Autocorrelation statistics
        """
        try:
            clean_series = vpin_series.dropna()

            if len(clean_series) < max_lags + 1:
                raise AnalysisError(
                    f"Need at least {max_lags + 1} observations for autocorrelation"
                )

            # Calculate autocorrelations
            autocorrs = []
            for lag in range(1, max_lags + 1):
                autocorr = clean_series.autocorr(lag=lag)
                autocorrs.append(autocorr)

            # Find significant autocorrelations (rough approximation)
            n = len(clean_series)
            critical_value = 1.96 / np.sqrt(n)  # 95% confidence interval

            significant_lags = []
            for i, autocorr in enumerate(autocorrs):
                if abs(autocorr) > critical_value:
                    significant_lags.append(i + 1)

            return {
                "autocorrelations": autocorrs,
                "lags": list(range(1, max_lags + 1)),
                "significant_lags": significant_lags,
                "critical_value": critical_value,
                "max_autocorr": max(autocorrs) if autocorrs else np.nan,
                "min_autocorr": min(autocorrs) if autocorrs else np.nan,
            }

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to calculate autocorrelation: {str(e)}")

    def test_normality(self, vpin_series: pd.Series) -> Dict[str, Any]:
        """
        Test normality of VPIN distribution.

        Args:
            vpin_series: Series of VPIN values

        Returns:
            Dict[str, Any]: Normality test results
        """
        try:
            clean_series = vpin_series.dropna()

            if len(clean_series) < 8:
                raise AnalysisError("Need at least 8 observations for normality tests")

            results: Dict[str, Any] = {}

            # Shapiro-Wilk test (for smaller samples)
            if len(clean_series) <= 5000:
                shapiro_stat, shapiro_p = stats.shapiro(clean_series)
                results["shapiro_wilk"] = {
                    "statistic": shapiro_stat,
                    "p_value": shapiro_p,
                    "is_normal": shapiro_p > 0.05,
                }

            # Kolmogorov-Smirnov test against normal distribution
            ks_stat, ks_p = stats.kstest(
                clean_series, "norm", args=(clean_series.mean(), clean_series.std())
            )
            results["kolmogorov_smirnov"] = {
                "statistic": ks_stat,
                "p_value": ks_p,
                "is_normal": ks_p > 0.05,
            }

            # Anderson-Darling test
            ad_result = stats.anderson(clean_series, dist="norm")
            ad_stat = float(ad_result.statistic)
            ad_critical_values = [float(v) for v in ad_result.critical_values]
            ad_significance_values = [float(v) for v in ad_result.significance_level]
            if len(ad_critical_values) > 2:
                critical_5 = ad_critical_values[2]
            else:
                critical_5 = (
                    ad_critical_values[-1] if ad_critical_values else float("nan")
                )
            results["anderson_darling"] = {
                "statistic": ad_stat,
                "critical_values": ad_critical_values,
                "significance_levels": ad_significance_values,
                "is_normal": ad_stat < critical_5,  # 5% significance level
            }

            return results

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to test normality: {str(e)}")

    def calculate_volatility_clustering(
        self, vpin_series: pd.Series, window: int = 20
    ) -> Dict[str, float]:
        """
        Analyze volatility clustering in VPIN series.

        Args:
            vpin_series: Series of VPIN values
            window: Rolling window size for volatility calculation

        Returns:
            Dict[str, float]: Volatility clustering statistics
        """
        try:
            clean_series = pd.Series(vpin_series.dropna())

            if len(clean_series) < window * 2:
                raise AnalysisError(
                    f"Need at least {window * 2} observations for volatility clustering analysis"
                )

            # Calculate rolling volatility (standard deviation)
            rolling_vol = clean_series.rolling(window=window).std()
            rolling_vol = rolling_vol.dropna()

            # Calculate volatility of volatility
            vol_of_vol = rolling_vol.std()
            mean_vol = rolling_vol.mean()

            # Calculate autocorrelation of squared deviations (ARCH effect)
            squared_deviations = (clean_series - clean_series.mean()) ** 2
            arch_autocorr = squared_deviations.autocorr(lag=1)

            return {
                "volatility_of_volatility": vol_of_vol,
                "mean_volatility": mean_vol,
                "volatility_cv": vol_of_vol / mean_vol if mean_vol != 0 else np.inf,
                "arch_autocorr_lag1": arch_autocorr,
                "volatility_persistence": rolling_vol.autocorr(lag=1),
            }

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to calculate volatility clustering: {str(e)}")

    def analyze_extreme_values(
        self, vpin_series: pd.Series, threshold_percentile: float = 95
    ) -> Dict[str, Any]:
        """
        Analyze extreme VPIN values.

        Args:
            vpin_series: Series of VPIN values
            threshold_percentile: Percentile threshold for extreme values

        Returns:
            Dict[str, Any]: Extreme value analysis
        """
        try:
            clean_series: pd.Series = vpin_series.dropna()

            if clean_series.empty:
                raise AnalysisError("No valid VPIN values")

            threshold = clean_series.quantile(threshold_percentile / 100)
            extreme_values = cast(pd.Series, clean_series[clean_series > threshold])

            # Calculate clustering of extreme values
            extreme_indices = extreme_values.index.to_numpy()
            if len(extreme_indices) > 1:
                gaps = np.diff(extreme_indices)
                if np.issubdtype(gaps.dtype, np.timedelta64):
                    gaps = gaps / np.timedelta64(1, "s")
                mean_gap = float(np.mean(gaps))
                std_gap = float(np.std(gaps))
            else:
                mean_gap = np.nan
                std_gap = np.nan

            return {
                "threshold": float(threshold),
                "threshold_percentile": threshold_percentile,
                "extreme_count": int(len(extreme_values)),
                "extreme_percentage": float(
                    (len(extreme_values) / len(clean_series)) * 100
                ),
                "extreme_mean": float(extreme_values.mean())
                if len(extreme_values) > 0
                else np.nan,
                "extreme_max": float(extreme_values.max())
                if len(extreme_values) > 0
                else np.nan,
                "mean_gap_between_extremes": mean_gap,
                "std_gap_between_extremes": std_gap,
                "extreme_values": [float(v) for v in extreme_values.tolist()],
            }

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to analyze extreme values: {str(e)}")

    def calculate_information_content(
        self, vpin_series: pd.Series, price_returns: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Calculate information content metrics for VPIN.

        Args:
            vpin_series: Series of VPIN values
            price_returns: Series of price returns (optional)

        Returns:
            Dict[str, float]: Information content metrics
        """
        try:
            clean_vpin: pd.Series = vpin_series.dropna()

            if clean_vpin.empty:
                raise AnalysisError("No valid VPIN values")

            # Calculate entropy (information content)
            # Discretize VPIN values into bins
            n_bins = min(50, len(clean_vpin) // 10)
            if n_bins < 2:
                n_bins = 2

            hist, _ = np.histogram(clean_vpin, bins=n_bins)
            probabilities = hist / hist.sum()
            probabilities = probabilities[
                probabilities > 0
            ]  # Remove zero probabilities

            entropy = -np.sum(probabilities * np.log2(probabilities))
            max_entropy = np.log2(n_bins)
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

            results = {
                "entropy": entropy,
                "max_entropy": max_entropy,
                "normalized_entropy": normalized_entropy,
                "effective_bins": len(probabilities),
            }

            # If price returns are provided, calculate a correlation-based proxy
            # for information flow. Align series by index before dropping missing values.
            if price_returns is not None:
                combined = pd.concat(
                    [vpin_series.rename("vpin"), price_returns.rename("returns")],
                    axis=1,
                ).dropna()
                if len(combined) > 10:
                    correlation = combined["vpin"].corr(combined["returns"])
                    results["vpin_return_correlation"] = correlation
                    results["mutual_information_proxy"] = abs(correlation)

            return results

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to calculate information content: {str(e)}")

    def generate_comprehensive_report(
        self, vpin_series: pd.Series, price_returns: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive statistical report for VPIN series.

        Args:
            vpin_series: Series of VPIN values
            price_returns: Series of price returns (optional)

        Returns:
            Dict[str, Any]: Comprehensive statistical report
        """
        try:
            report = {
                "descriptive_stats": self.calculate_descriptive_stats(vpin_series),
                "threshold_stats": self.calculate_threshold_statistics(vpin_series),
                "normality_tests": self.test_normality(vpin_series),
                "extreme_value_analysis": self.analyze_extreme_values(vpin_series),
                "information_content": self.calculate_information_content(
                    vpin_series, price_returns
                ),
            }

            # Add autocorrelation if series is long enough
            if len(vpin_series.dropna()) >= 21:
                report["autocorrelation"] = self.calculate_autocorrelation(vpin_series)

            # Add volatility clustering if series is long enough
            if len(vpin_series.dropna()) >= 40:
                report["volatility_clustering"] = self.calculate_volatility_clustering(
                    vpin_series
                )

            return report

        except (ValueError, TypeError, ArithmeticError, RuntimeError) as e:
            if isinstance(e, AnalysisError):
                raise
            raise AnalysisError(f"Failed to generate comprehensive report: {str(e)}")
