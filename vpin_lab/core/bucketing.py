#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volume bucketing for VPIN Lab

This module provides functionality to aggregate trades into volume-synchronized buckets,
which is a key step in VPIN calculation.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
import logging

from ..data_sources.models import BucketData
from ..exceptions import (
    BucketingError,
    validate_dataframe_columns,
    validate_non_empty_dataframe,
    validate_positive_number,
)


class VolumeBucketer:
    """
    Volume bucketer for creating volume-synchronized buckets.

    This class aggregates trades into buckets of approximately equal volume,
    which is essential for VPIN calculation.
    """

    def __init__(
        self,
        bucket_volume_size: float,
        handle_partial_buckets: str = "include",
        split_oversized_trades: bool = False,
        **kwargs,
    ):
        """
        Initialize volume bucketer.

        Args:
            bucket_volume_size: Target volume for each bucket
            handle_partial_buckets: How to handle partial buckets ('include', 'drop', 'pad')
            split_oversized_trades: Whether to split oversized trades across bucket boundaries
            **kwargs: Additional configuration parameters
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        validate_positive_number(bucket_volume_size, "bucket_volume_size")
        self.bucket_volume_size = bucket_volume_size

        valid_partial_methods = ["include", "drop", "pad"]
        if handle_partial_buckets not in valid_partial_methods:
            raise BucketingError(
                f"handle_partial_buckets must be one of {valid_partial_methods}"
            )

        self.handle_partial_buckets = handle_partial_buckets
        self.split_oversized_trades = split_oversized_trades
        self.config = kwargs

        # Statistics tracking
        self.bucketing_stats = {}

        self.logger.info(
            f"Initialized volume bucketer "
            f"(bucket_volume_size={bucket_volume_size}, handle_partial_buckets={handle_partial_buckets}, "
            f"split_oversized_trades={split_oversized_trades})"
        )

    def create_buckets(self, df: pd.DataFrame) -> List[BucketData]:
        """
        Create volume-synchronized buckets from classified trade data.

        Args:
            df: DataFrame with classified trade data containing:
                - timestamp: Trade timestamps
                - price: Trade prices
                - quantity: Trade quantities
                - buy_volume: Buy volume for each trade
                - sell_volume: Sell volume for each trade

        Returns:
            List[BucketData]: List of volume buckets

        Raises:
            BucketingError: If bucketing fails
        """
        try:
            # Validate input data
            self._validate_input_data(df)

            # Initialize statistics
            self.bucketing_stats = {
                "total_trades": len(df),
                "total_volume": df["quantity"].sum(),
                "target_bucket_size": self.bucket_volume_size,
            }

            # Sort by timestamp to ensure correct order
            df_sorted = df.sort_values("timestamp").reset_index(drop=True)

            # Create buckets
            if self.split_oversized_trades:
                buckets = self._create_volume_buckets_with_split(df_sorted)
            else:
                buckets = self._create_volume_buckets(df_sorted)

            # Handle partial buckets
            buckets = self._handle_partial_buckets(buckets)
            buckets = self._reindex_buckets(buckets)

            # Update statistics
            self.bucketing_stats.update(
                {
                    "buckets_created": len(buckets),
                    "avg_bucket_volume": np.mean([b.total_volume for b in buckets])
                    if buckets
                    else 0,
                    "avg_trades_per_bucket": np.mean([b.trade_count for b in buckets])
                    if buckets
                    else 0,
                }
            )

            self.logger.info(
                f"Created {len(buckets)} volume buckets from {len(df)} trades "
                f"(avg volume per bucket: {self.bucketing_stats['avg_bucket_volume']:.2f})"
            )

            return buckets

        except Exception as e:
            if isinstance(e, BucketingError):
                raise
            raise BucketingError(f"Bucketing failed: {str(e)}")

    def _validate_input_data(self, df: pd.DataFrame):
        """Validate input DataFrame for bucketing."""
        validate_non_empty_dataframe(df, "Trade data")

        required_columns = [
            "timestamp",
            "price",
            "quantity",
            "buy_volume",
            "sell_volume",
        ]
        validate_dataframe_columns(df, required_columns, "Trade data")

        # Validate that buy + sell volume equals quantity (within tolerance)
        total_classified = df["buy_volume"] + df["sell_volume"]
        volume_diff = np.abs(total_classified - df["quantity"])
        mismatched = ~np.isclose(total_classified, df["quantity"], rtol=1e-6, atol=1e-6)
        if mismatched.any():
            max_diff = np.max(volume_diff)
            self.logger.warning(
                f"Volume classification mismatch detected. Max difference: {max_diff:.8f}"
            )

    def _create_volume_buckets(self, df: pd.DataFrame) -> List[BucketData]:
        """
        Create volume buckets from trade data using vectorized operations.

        Args:
            df: Sorted DataFrame with trade data

        Returns:
            List[BucketData]: List of volume buckets
        """
        # Extract arrays for vectorized operations
        quantity_values = np.array(df["quantity"], dtype=float)
        buy_volume_values = np.array(df["buy_volume"], dtype=float)
        sell_volume_values = np.array(df["sell_volume"], dtype=float)
        price_values = np.array(df["price"], dtype=float)
        timestamps = df["timestamp"]

        # Calculate cumulative volume
        cumulative_volume = np.cumsum(quantity_values)
        total_volume = cumulative_volume[-1]

        # Determine bucket boundaries using vectorized operations
        # Each bucket should contain approximately bucket_volume_size
        bucket_boundaries = np.arange(
            self.bucket_volume_size,
            total_volume + self.bucket_volume_size,
            self.bucket_volume_size,
        )

        # Find indices where cumulative volume crosses each boundary
        bucket_end_indices = np.searchsorted(
            cumulative_volume, bucket_boundaries, side="left"
        )

        # Ensure last bucket includes all remaining trades
        bucket_end_indices = np.minimum(bucket_end_indices, len(df) - 1)
        bucket_end_indices = np.unique(bucket_end_indices)

        # If no valid boundaries found, treat all trades as one bucket
        if len(bucket_end_indices) == 0:
            bucket_end_indices = np.array([len(df) - 1])

        # Ensure last index is included
        if bucket_end_indices[-1] < len(df) - 1:
            bucket_end_indices = np.append(bucket_end_indices, len(df) - 1)

        buckets = []
        start_idx = 0

        for bucket_id, end_idx in enumerate(bucket_end_indices):
            end_idx = int(end_idx)

            if start_idx > end_idx:
                continue

            # Slice arrays for this bucket
            bucket_quantities = quantity_values[start_idx : end_idx + 1]
            bucket_buy_volumes = buy_volume_values[start_idx : end_idx + 1]
            bucket_sell_volumes = sell_volume_values[start_idx : end_idx + 1]
            bucket_prices = price_values[start_idx : end_idx + 1]

            # Calculate bucket statistics
            total_vol = float(np.sum(bucket_quantities))
            buy_vol = float(np.sum(bucket_buy_volumes))
            sell_vol = float(np.sum(bucket_sell_volumes))

            # Calculate VWAP
            total_value = float(np.dot(bucket_prices, bucket_quantities))
            vwap = total_value / total_vol if total_vol > 0 else None

            bucket = BucketData(
                bucket_id=bucket_id,
                start_time=timestamps.iloc[start_idx],
                end_time=timestamps.iloc[end_idx],
                total_volume=total_vol,
                buy_volume=buy_vol,
                sell_volume=sell_vol,
                trade_count=end_idx - start_idx + 1,
                vwap=vwap,
            )
            buckets.append(bucket)

            start_idx = end_idx + 1

        return buckets

    def _create_volume_buckets_with_split(self, df: pd.DataFrame) -> List[BucketData]:
        """
        Create buckets while splitting oversized trades across bucket boundaries.

        This mirrors live-mode bucket completion behavior and improves batch/live
        bucketing parity when individual trades exceed bucket_volume_size.
        """
        buckets: List[BucketData] = []
        epsilon = 1e-12

        current_start_time = None
        current_end_time = None
        current_total_volume = 0.0
        current_buy_volume = 0.0
        current_sell_volume = 0.0
        current_trade_count = 0
        current_total_value = 0.0
        bucket_id = 0

        def finalize_bucket() -> None:
            nonlocal current_start_time
            nonlocal current_end_time
            nonlocal current_total_volume
            nonlocal current_buy_volume
            nonlocal current_sell_volume
            nonlocal current_trade_count
            nonlocal current_total_value
            nonlocal bucket_id

            if current_total_volume <= epsilon:
                return

            vwap = (
                current_total_value / current_total_volume
                if current_total_volume > 0
                else None
            )

            buckets.append(
                BucketData(
                    bucket_id=bucket_id,
                    start_time=current_start_time,
                    end_time=current_end_time,
                    total_volume=float(current_total_volume),
                    buy_volume=float(current_buy_volume),
                    sell_volume=float(current_sell_volume),
                    trade_count=current_trade_count,
                    vwap=vwap,
                )
            )
            bucket_id += 1

            current_start_time = None
            current_end_time = None
            current_total_volume = 0.0
            current_buy_volume = 0.0
            current_sell_volume = 0.0
            current_trade_count = 0
            current_total_value = 0.0

        for row in df.itertuples(index=False):
            quantity = float(getattr(row, "quantity"))
            if quantity <= 0:
                continue

            buy_volume = float(getattr(row, "buy_volume"))
            _sell_volume = float(getattr(row, "sell_volume"))  # noqa: F841 – retained for row parity; buy_ratio drives allocation
            price = float(getattr(row, "price"))
            timestamp = getattr(row, "timestamp")

            remaining_volume = quantity
            buy_ratio = buy_volume / quantity if quantity > 0 else 0.5

            while remaining_volume > epsilon:
                bucket_remaining = self.bucket_volume_size - current_total_volume
                if bucket_remaining <= epsilon:
                    finalize_bucket()
                    continue

                alloc_volume = min(remaining_volume, bucket_remaining)
                alloc_buy_volume = alloc_volume * buy_ratio
                alloc_sell_volume = alloc_volume - alloc_buy_volume

                if current_start_time is None:
                    current_start_time = timestamp
                current_end_time = timestamp

                current_total_volume += alloc_volume
                current_buy_volume += alloc_buy_volume
                current_sell_volume += alloc_sell_volume
                current_trade_count += 1
                current_total_value += price * alloc_volume
                remaining_volume -= alloc_volume

                if current_total_volume >= self.bucket_volume_size - epsilon:
                    finalize_bucket()

        if current_total_volume > epsilon:
            finalize_bucket()

        return buckets

    def _handle_partial_buckets(self, buckets: List[BucketData]) -> List[BucketData]:
        """
        Handle partial buckets according to configuration.

        Args:
            buckets: List of buckets

        Returns:
            List[BucketData]: Processed list of buckets
        """
        if not buckets:
            return buckets

        # Find partial buckets (significantly smaller than target size)
        min_bucket_size = self.bucket_volume_size * 0.5  # 50% threshold
        partial_bucket_indices = []

        for i, bucket in enumerate(buckets):
            if bucket.total_volume < min_bucket_size:
                partial_bucket_indices.append(i)

        if not partial_bucket_indices:
            return buckets

        self.logger.debug(f"Found {len(partial_bucket_indices)} partial buckets")

        if self.handle_partial_buckets == "drop":
            # Remove partial buckets
            filtered_buckets = [
                bucket
                for i, bucket in enumerate(buckets)
                if i not in partial_bucket_indices
            ]
            self.logger.debug(f"Dropped {len(partial_bucket_indices)} partial buckets")
            return filtered_buckets

        elif self.handle_partial_buckets == "pad":
            # Pad partial buckets by merging with adjacent buckets
            return self._merge_partial_buckets(buckets, partial_bucket_indices)

        else:  # include
            # Keep all buckets as-is
            return buckets

    def _merge_partial_buckets(
        self, buckets: List[BucketData], partial_indices: List[int]
    ) -> List[BucketData]:
        """
        Merge partial buckets with adjacent buckets.

        Args:
            buckets: List of buckets
            partial_indices: Indices of partial buckets

        Returns:
            List[BucketData]: List with merged buckets
        """
        if not buckets:
            return buckets

        partial_set = set(partial_indices)
        merged_buckets = []
        skip_indices = set()

        for i, bucket in enumerate(buckets):
            if i in skip_indices:
                continue

            if i in partial_set:
                if i < len(buckets) - 1 and (i + 1) not in skip_indices:
                    # Merge with next bucket
                    next_bucket = buckets[i + 1]
                    merged_bucket = self._merge_two_buckets(bucket, next_bucket)
                    merged_buckets.append(merged_bucket)
                    skip_indices.add(i + 1)
                elif merged_buckets:
                    # Last bucket is partial - merge with previous bucket
                    prev_bucket = merged_buckets.pop()
                    merged_bucket = self._merge_two_buckets(prev_bucket, bucket)
                    merged_buckets.append(merged_bucket)
                else:
                    # Only one bucket and it's partial, keep it
                    merged_buckets.append(bucket)
            else:
                merged_buckets.append(bucket)

        self.logger.debug(
            f"Merged partial buckets: {len(buckets)} -> {len(merged_buckets)} buckets"
        )
        return merged_buckets

    def _merge_two_buckets(
        self, bucket1: BucketData, bucket2: BucketData
    ) -> BucketData:
        """
        Merge two buckets into one.

        Args:
            bucket1: First bucket
            bucket2: Second bucket

        Returns:
            BucketData: Merged bucket
        """
        total_volume = bucket1.total_volume + bucket2.total_volume

        # Calculate weighted average VWAP
        vwap = None
        if total_volume > 0:
            vwap1 = float(bucket1.vwap) if bucket1.vwap is not None else 0.0
            vwap2 = float(bucket2.vwap) if bucket2.vwap is not None else 0.0
            if bucket1.vwap is None and bucket2.vwap is None:
                vwap = None
            else:
                vwap = (
                    vwap1 * bucket1.total_volume + vwap2 * bucket2.total_volume
                ) / total_volume

        return BucketData(
            bucket_id=bucket1.bucket_id,  # Keep first bucket's ID
            start_time=min(bucket1.start_time, bucket2.start_time),
            end_time=max(bucket1.end_time, bucket2.end_time),
            total_volume=total_volume,
            buy_volume=bucket1.buy_volume + bucket2.buy_volume,
            sell_volume=bucket1.sell_volume + bucket2.sell_volume,
            trade_count=bucket1.trade_count + bucket2.trade_count,
            vwap=vwap,
        )

    def _reindex_buckets(self, buckets: List[BucketData]) -> List[BucketData]:
        """Ensure bucket IDs are sequential after post-processing."""
        for new_id, bucket in enumerate(buckets):
            bucket.bucket_id = new_id
        return buckets

    def get_bucketing_stats(self) -> Dict[str, Any]:
        """
        Get bucketing statistics.

        Returns:
            Dict[str, Any]: Bucketing statistics
        """
        return self.bucketing_stats.copy()

    def buckets_to_dataframe(self, buckets: List[BucketData]) -> pd.DataFrame:
        """
        Convert list of buckets to DataFrame.

        Args:
            buckets: List of bucket data

        Returns:
            pd.DataFrame: DataFrame with bucket information
        """
        if not buckets:
            return pd.DataFrame()

        data = []
        for bucket in buckets:
            data.append(
                {
                    "bucket_id": bucket.bucket_id,
                    "start_time": bucket.start_time,
                    "end_time": bucket.end_time,
                    "total_volume": bucket.total_volume,
                    "buy_volume": bucket.buy_volume,
                    "sell_volume": bucket.sell_volume,
                    "trade_count": bucket.trade_count,
                    "vwap": bucket.vwap,
                    "order_imbalance": bucket.order_imbalance,
                    "buy_ratio": bucket.buy_ratio,
                    "duration_seconds": bucket.duration_seconds,
                }
            )

        return pd.DataFrame(data)

    def get_bucket_quality_report(self, buckets: List[BucketData]) -> Dict[str, Any]:
        """
        Generate a quality report for the created buckets.

        Args:
            buckets: List of buckets

        Returns:
            Dict[str, Any]: Bucket quality report
        """
        if not buckets:
            return {"error": "No buckets to analyze"}

        volumes = [b.total_volume for b in buckets]
        durations = [b.duration_seconds for b in buckets]
        trade_counts = [b.trade_count for b in buckets]

        return {
            "total_buckets": len(buckets),
            "volume_stats": {
                "target": self.bucket_volume_size,
                "mean": np.mean(volumes),
                "std": np.std(volumes),
                "min": np.min(volumes),
                "max": np.max(volumes),
                "cv": np.std(volumes) / np.mean(volumes) if np.mean(volumes) > 0 else 0,
            },
            "duration_stats": {
                "mean_seconds": np.mean(durations),
                "std_seconds": np.std(durations),
                "min_seconds": np.min(durations),
                "max_seconds": np.max(durations),
            },
            "trade_count_stats": {
                "mean": np.mean(trade_counts),
                "std": np.std(trade_counts),
                "min": np.min(trade_counts),
                "max": np.max(trade_counts),
            },
            "volume_consistency": {
                "buckets_within_10pct": sum(
                    1
                    for v in volumes
                    if abs(v - self.bucket_volume_size) / self.bucket_volume_size <= 0.1
                ),
                "buckets_within_25pct": sum(
                    1
                    for v in volumes
                    if abs(v - self.bucket_volume_size) / self.bucket_volume_size
                    <= 0.25
                ),
            },
        }
