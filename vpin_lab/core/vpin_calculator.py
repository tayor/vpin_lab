#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VPIN calculator for VPIN Lab

This module provides the core VPIN calculation functionality,
computing the Volume-Synchronized Probability of Informed Trading.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
import logging

from ..data_sources.models import BucketData, VPINData
from ..exceptions import CalculationError, validate_positive_number


class VPINCalculator:
    """
    VPIN (Volume-Synchronized Probability of Informed Trading) calculator.

    This class calculates VPIN values from volume buckets using a rolling window
    approach. VPIN is calculated as the sum of absolute order imbalances divided
    by the total volume in the window.
    """

    def __init__(
        self,
        window_length: int,
        bucket_volume_size: float,
        calculate_cdf: bool = True,
        vpin_method: str = "actual_volume",
        **kwargs,
    ):
        """
        Initialize VPIN calculator.

        Args:
            window_length: Number of buckets in the rolling window
            bucket_volume_size: Volume size of each bucket
            calculate_cdf: Whether to calculate VPIN CDF values
            vpin_method: VPIN calculation method:
                - "actual_volume": sum(|OI|) / sum(actual_volume) [Default]
                - "target_volume": sum(|OI|) / (window_length * bucket_volume_size)
                - "prado_original": Following original Prado et al. formulation
            **kwargs: Additional configuration parameters

        Notes:
            Different VPIN formulations exist in the literature:

            1. Actual Volume Method (Default):
               VPIN = Σ|OI_i| / Σ(V_i) where V_i is actual bucket volume
               - Used by: This implementation (default), some practitioners
               - Advantage: Accounts for actual trading volume variations

            2. Target Volume Method:
               VPIN = Σ|OI_i| / (n * V_target) where V_target is target bucket size
               - Used by: Original Prado papers, some academic implementations
               - Advantage: Consistent denominator, easier comparison across periods

            3. Prado Original:
               VPIN = Σ|OI_i| / (window_length * bucket_volume_size)
               - Follows the exact formulation from Easley, López de Prado, O'Hara papers
               - Equivalent to "target_volume" but explicitly named for clarity
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        if window_length <= 0:
            raise CalculationError("window_length must be positive")

        validate_positive_number(bucket_volume_size, "bucket_volume_size")

        # Validate VPIN method
        valid_methods = ["actual_volume", "target_volume", "prado_original"]
        if vpin_method not in valid_methods:
            raise CalculationError(f"vpin_method must be one of {valid_methods}")

        self.window_length = window_length
        self.bucket_volume_size = bucket_volume_size
        self.calculate_cdf = calculate_cdf
        self.vpin_method = vpin_method
        self.config = kwargs

        # Statistics tracking
        self.calculation_stats = {}

        self.logger.info(
            f"Initialized VPIN calculator "
            f"(window_length={window_length}, bucket_volume_size={bucket_volume_size}, "
            f"calculate_cdf={calculate_cdf}, vpin_method={vpin_method})"
        )

    def calculate_vpin(self, buckets: List[BucketData]) -> List[VPINData]:
        """
        Calculate VPIN values from volume buckets.

        Args:
            buckets: List of volume buckets

        Returns:
            List[VPINData]: List of VPIN calculations

        Raises:
            CalculationError: If calculation fails
        """
        try:
            # Validate input
            if not buckets:
                return []

            if len(buckets) < self.window_length:
                self.logger.warning(
                    f"Insufficient buckets for VPIN calculation: "
                    f"need {self.window_length}, got {len(buckets)}"
                )
                return []

            # Initialize statistics
            self.calculation_stats = {
                "total_buckets": len(buckets),
                "window_length": self.window_length,
                "bucket_volume_size": self.bucket_volume_size,
            }

            # Calculate VPIN for each possible window
            vpin_results = []

            for i in range(self.window_length - 1, len(buckets)):
                window_start = i - self.window_length + 1
                window_end = i

                window_buckets = buckets[window_start : window_end + 1]
                vpin_value = self._calculate_window_vpin(window_buckets)
                directional_vpin = self._calculate_window_directional_vpin(window_buckets)
                net_imbalance = sum(
                    bucket.signed_order_imbalance for bucket in window_buckets
                )

                # Create VPIN data object
                vpin_data = VPINData(
                    timestamp=buckets[i].end_time,
                    bucket_id=buckets[i].bucket_id,
                    vpin=vpin_value,
                    window_start_bucket=buckets[window_start].bucket_id,
                    window_end_bucket=buckets[window_end].bucket_id,
                    total_volume_in_window=sum(b.total_volume for b in window_buckets),
                    total_imbalance_in_window=sum(
                        b.order_imbalance for b in window_buckets
                    ),
                    net_order_imbalance_in_window=net_imbalance,
                    directional_vpin=directional_vpin,
                )

                vpin_results.append(vpin_data)

            # Calculate CDF if requested
            if self.calculate_cdf:
                vpin_results = self._calculate_vpin_cdf(vpin_results)

            # Update statistics
            vpin_values = [v.vpin for v in vpin_results]
            self.calculation_stats.update(
                {
                    "vpin_calculations": len(vpin_results),
                    "mean_vpin": np.mean(vpin_values) if vpin_values else 0,
                    "std_vpin": np.std(vpin_values) if vpin_values else 0,
                    "min_vpin": np.min(vpin_values) if vpin_values else 0,
                    "max_vpin": np.max(vpin_values) if vpin_values else 0,
                }
            )

            self.logger.info(
                f"Calculated VPIN for {len(vpin_results)} windows "
                f"(mean VPIN: {self.calculation_stats['mean_vpin']:.4f})"
            )

            return vpin_results

        except Exception as e:
            if isinstance(e, CalculationError):
                raise
            raise CalculationError(f"VPIN calculation failed: {str(e)}")

    def _calculate_window_vpin(self, window_buckets: List[BucketData]) -> float:
        """
        Calculate VPIN for a single window of buckets using the configured method.

        Args:
            window_buckets: List of buckets in the window

        Returns:
            float: VPIN value for the window

        Notes:
            Implements different VPIN calculation methods:

            1. actual_volume: VPIN = Σ|OI_i| / Σ(V_actual_i)
               Uses actual volume in each bucket (accounts for volume variations)

            2. target_volume/prado_original: VPIN = Σ|OI_i| / (n * V_target)
               Uses target volume (consistent denominator across periods)
        """
        if not window_buckets:
            return 0.0

        # Calculate total order imbalance in the window (numerator is same for all methods)
        total_imbalance = sum(bucket.order_imbalance for bucket in window_buckets)

        denominator = self._calculate_window_denominator(window_buckets)

        # Calculate VPIN
        if denominator > 0:
            vpin = total_imbalance / denominator
        else:
            vpin = 0.0

        # Ensure VPIN is between 0 and 1
        # Note: With target_volume method, VPIN can theoretically exceed 1
        # if actual imbalances are very high relative to target volume
        vpin = max(0.0, min(1.0, vpin))

        return vpin

    def _calculate_window_directional_vpin(
        self, window_buckets: List[BucketData]
    ) -> float:
        """Calculate signed directional VPIN for a window."""
        if not window_buckets:
            return 0.0

        signed_imbalance = sum(
            bucket.signed_order_imbalance for bucket in window_buckets
        )
        denominator = self._calculate_window_denominator(window_buckets)
        if denominator <= 0:
            return 0.0
        directional_vpin = signed_imbalance / denominator
        return float(max(-1.0, min(1.0, directional_vpin)))

    def _calculate_window_denominator(self, window_buckets: List[BucketData]) -> float:
        """Calculate VPIN denominator based on configured method."""
        if self.vpin_method == "actual_volume":
            return sum(bucket.total_volume for bucket in window_buckets)
        if self.vpin_method in ["target_volume", "prado_original"]:
            return len(window_buckets) * self.bucket_volume_size
        raise CalculationError(f"Unknown VPIN method: {self.vpin_method}")

    def _calculate_vpin_cdf(self, vpin_results: List[VPINData]) -> List[VPINData]:
        """
        Calculate CDF values for VPIN results.

        Args:
            vpin_results: List of VPIN results

        Returns:
            List[VPINData]: VPIN results with CDF values
        """
        if not vpin_results:
            return vpin_results

        # Extract VPIN values
        vpin_values = np.array([v.vpin for v in vpin_results])

        # Calculate CDF using rank-based method
        n = len(vpin_values)
        ranks = np.argsort(np.argsort(vpin_values))  # Get ranks
        cdf_values = (ranks + 1) / n  # Convert to CDF (1-based ranking)

        # Update VPIN results with CDF values
        for i, vpin_result in enumerate(vpin_results):
            vpin_result.vpin_cdf = cdf_values[i]

        return vpin_results

    def calculate_rolling_vpin(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rolling VPIN from a DataFrame of buckets.

        Args:
            df: DataFrame with bucket data

        Returns:
            pd.DataFrame: DataFrame with VPIN calculations
        """
        if len(df) < self.window_length:
            raise CalculationError(
                f"Need at least {self.window_length} rows for rolling VPIN calculation"
            )

        # Work on a copy to avoid mutating the input DataFrame
        working_df = df.copy()

        # Calculate rolling order imbalance sum
        working_df["order_imbalance"] = np.abs(
            working_df["buy_volume"] - working_df["sell_volume"]
        )
        working_df["signed_order_imbalance"] = (
            working_df["buy_volume"] - working_df["sell_volume"]
        )
        rolling_imbalance = (
            working_df["order_imbalance"].rolling(window=self.window_length).sum()
        )
        rolling_signed_imbalance = (
            working_df["signed_order_imbalance"].rolling(window=self.window_length).sum()
        )

        # Calculate VPIN based on selected method
        if self.vpin_method == "actual_volume":
            # Method 1: Use actual volume in the window
            rolling_volume = (
                working_df["total_volume"].rolling(window=self.window_length).sum()
            )
            vpin_values = rolling_imbalance / rolling_volume
            directional_values = rolling_signed_imbalance / rolling_volume
        elif self.vpin_method in ["target_volume", "prado_original"]:
            # Method 2: Use target volume (window_length * bucket_volume_size)
            target_denominator = self.window_length * self.bucket_volume_size
            vpin_values = rolling_imbalance / target_denominator
            directional_values = rolling_signed_imbalance / target_denominator
        else:
            # Should not happen due to validation in __init__, but fallback to actual_volume
            rolling_volume = (
                working_df["total_volume"].rolling(window=self.window_length).sum()
            )
            vpin_values = rolling_imbalance / rolling_volume
            directional_values = rolling_signed_imbalance / rolling_volume

        vpin_values = vpin_values.fillna(0).clip(0, 1)
        directional_values = directional_values.fillna(0).clip(-1, 1)

        # Create result DataFrame
        result_df = working_df.copy()
        result_df["vpin"] = vpin_values
        result_df["directional_vpin"] = directional_values

        if self.calculate_cdf:
            # Calculate CDF
            result_df["vpin_cdf"] = result_df["vpin"].rank(pct=True)

        # Remove rows without complete windows
        result_df = result_df.iloc[self.window_length - 1 :].reset_index(drop=True)

        return result_df

    def get_vpin_statistics(self, vpin_results: List[VPINData]) -> Dict[str, Any]:
        """
        Calculate comprehensive statistics for VPIN results.

        Args:
            vpin_results: List of VPIN results

        Returns:
            Dict[str, Any]: VPIN statistics
        """
        if not vpin_results:
            return {"error": "No VPIN results to analyze"}

        vpin_values = np.array([v.vpin for v in vpin_results])

        stats = {
            "count": len(vpin_values),
            "mean": np.mean(vpin_values),
            "std": np.std(vpin_values),
            "min": np.min(vpin_values),
            "max": np.max(vpin_values),
            "median": np.median(vpin_values),
            "q25": np.percentile(vpin_values, 25),
            "q75": np.percentile(vpin_values, 75),
            "skewness": self._calculate_skewness(vpin_values),
            "kurtosis": self._calculate_kurtosis(vpin_values),
        }

        # Add threshold-based statistics
        thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        for threshold in thresholds:
            stats[f"above_{threshold:.1f}"] = np.sum(vpin_values > threshold)
            stats[f"above_{threshold:.1f}_pct"] = np.mean(vpin_values > threshold) * 100

        # Add time-based statistics if available
        if len(vpin_results) > 1:
            time_diffs = []
            for i in range(1, len(vpin_results)):
                time_diff = (
                    vpin_results[i].timestamp - vpin_results[i - 1].timestamp
                ).total_seconds()
                time_diffs.append(time_diff)

            stats["time_stats"] = {
                "mean_interval_seconds": np.mean(time_diffs),
                "std_interval_seconds": np.std(time_diffs),
                "total_duration_hours": sum(time_diffs) / 3600,
            }

        return stats

    def _calculate_skewness(self, values: np.ndarray) -> float:
        """Calculate skewness of VPIN values."""
        if len(values) < 3:
            return 0.0

        mean_val = np.mean(values)
        std_val = np.std(values)

        if std_val == 0:
            return 0.0

        skewness = np.mean(((values - mean_val) / std_val) ** 3)
        return skewness

    def _calculate_kurtosis(self, values: np.ndarray) -> float:
        """Calculate kurtosis of VPIN values."""
        if len(values) < 4:
            return 0.0

        mean_val = np.mean(values)
        std_val = np.std(values)

        if std_val == 0:
            return 0.0

        kurtosis = np.mean(((values - mean_val) / std_val) ** 4) - 3
        return kurtosis

    def vpin_to_dataframe(self, vpin_results: List[VPINData]) -> pd.DataFrame:
        """
        Convert VPIN results to DataFrame.

        Args:
            vpin_results: List of VPIN results

        Returns:
            pd.DataFrame: DataFrame with VPIN data
        """
        if not vpin_results:
            return pd.DataFrame()

        data = []
        for vpin_data in vpin_results:
            row = {
                "timestamp": vpin_data.timestamp,
                "bucket_id": vpin_data.bucket_id,
                "vpin": vpin_data.vpin,
                "window_start_bucket": vpin_data.window_start_bucket,
                "window_end_bucket": vpin_data.window_end_bucket,
                "total_volume_in_window": vpin_data.total_volume_in_window,
                "total_imbalance_in_window": vpin_data.total_imbalance_in_window,
                "window_size": vpin_data.window_size,
            }

            if vpin_data.vpin_cdf is not None:
                row["vpin_cdf"] = vpin_data.vpin_cdf
            if vpin_data.net_order_imbalance_in_window is not None:
                row["net_order_imbalance_in_window"] = (
                    vpin_data.net_order_imbalance_in_window
                )
            if vpin_data.directional_vpin is not None:
                row["directional_vpin"] = vpin_data.directional_vpin

            data.append(row)

        return pd.DataFrame(data)

    def get_calculation_stats(self) -> Dict[str, Any]:
        """
        Get calculation statistics.

        Returns:
            Dict[str, Any]: Calculation statistics
        """
        return self.calculation_stats.copy()
