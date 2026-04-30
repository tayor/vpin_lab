#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data preprocessor for VPIN Lab

This module provides data cleaning and preprocessing functionality
to prepare trading data for VPIN analysis.
"""

import pandas as pd
from typing import Dict, Any
import logging

from ..exceptions import (
    PreprocessingError,
    validate_dataframe_columns,
    validate_non_empty_dataframe,
)
from ..utils.timestamps import parse_timestamp_series


class DataPreprocessor:
    """
    Data preprocessor for trading data.

    This class handles data cleaning, validation, and standardization
    to prepare trading data for VPIN analysis.
    """

    def __init__(
        self,
        remove_duplicates: bool = True,
        sort_by_timestamp: bool = True,
        handle_missing: str = "drop",
        timezone: str = "UTC",
        **kwargs,
    ):
        """
        Initialize data preprocessor.

        Args:
            remove_duplicates: Whether to remove duplicate trades
            sort_by_timestamp: Whether to sort data by timestamp
            handle_missing: How to handle missing values ('drop', 'ffill', 'error')
            timezone: Target timezone for timestamp conversion
            **kwargs: Additional configuration parameters
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        self.remove_duplicates = remove_duplicates
        self.sort_by_timestamp = sort_by_timestamp

        valid_missing_methods = ["drop", "ffill", "error"]
        if handle_missing not in valid_missing_methods:
            raise PreprocessingError(
                f"handle_missing must be one of {valid_missing_methods}"
            )

        self.handle_missing = handle_missing
        self.timezone = timezone
        self.config = kwargs

        # Statistics tracking
        self.preprocessing_stats = {}

        self.logger.info(
            f"Initialized data preprocessor "
            f"(remove_duplicates={remove_duplicates}, sort_by_timestamp={sort_by_timestamp}, "
            f"handle_missing={handle_missing}, timezone={timezone})"
        )

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess trading data.

        Args:
            df: Raw trading data DataFrame

        Returns:
            pd.DataFrame: Preprocessed DataFrame

        Raises:
            PreprocessingError: If preprocessing fails
        """
        try:
            # Initialize statistics
            self.preprocessing_stats = {
                "original_rows": len(df),
                "original_columns": len(df.columns),
                "steps_applied": [],
            }

            # Validate input data
            self._validate_input_data(df)

            # Create working copy
            processed_df = df.copy()

            # Apply preprocessing steps
            processed_df = self._standardize_timestamps(processed_df)
            processed_df = self._handle_missing_values(processed_df)
            processed_df = self._validate_numeric_columns(processed_df)
            processed_df = self._remove_invalid_data(processed_df)

            if self.remove_duplicates:
                processed_df = self._remove_duplicates(processed_df)

            if self.sort_by_timestamp:
                processed_df = self._sort_by_timestamp(processed_df)

            processed_df = self._final_validation(processed_df)

            # Update final statistics
            original_rows = self.preprocessing_stats["original_rows"]
            final_rows = len(processed_df)
            rows_removed = original_rows - final_rows
            removal_percentage = (
                rows_removed / original_rows * 100 if original_rows > 0 else 0.0
            )

            self.preprocessing_stats.update(
                {
                    "final_rows": final_rows,
                    "final_columns": len(processed_df.columns),
                    "rows_removed": rows_removed,
                    "removal_percentage": removal_percentage,
                }
            )

            self.logger.info(
                f"Preprocessing completed: {self.preprocessing_stats['original_rows']} -> "
                f"{self.preprocessing_stats['final_rows']} rows "
                f"({self.preprocessing_stats['removal_percentage']:.1f}% removed)"
            )

            return processed_df

        except Exception as e:
            if isinstance(e, PreprocessingError):
                raise
            raise PreprocessingError(f"Preprocessing failed: {str(e)}")

    def _validate_input_data(self, df: pd.DataFrame):
        """Validate input DataFrame."""
        validate_non_empty_dataframe(df, "Input data")

        required_columns = ["timestamp", "price", "quantity"]
        validate_dataframe_columns(df, required_columns, "Input data")

        self.preprocessing_stats["steps_applied"].append("input_validation")

    def _standardize_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize timestamp column."""
        try:
            df["timestamp"] = parse_timestamp_series(df["timestamp"], utc=True)
            if self.timezone and self.timezone.upper() != "UTC":
                df["timestamp"] = df["timestamp"].dt.tz_convert(self.timezone)

            self.preprocessing_stats["steps_applied"].append(
                "timestamp_standardization"
            )
            self.logger.debug("Standardized timestamps")

            return df

        except Exception as e:
            raise PreprocessingError(f"Failed to standardize timestamps: {str(e)}")

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values according to configuration."""
        initial_rows = len(df)

        if self.handle_missing == "error":
            # Check for any missing values in critical columns
            critical_columns = ["timestamp", "price", "quantity"]
            for col in critical_columns:
                if df[col].isna().any():
                    missing_count = df[col].isna().sum()
                    raise PreprocessingError(
                        f"Found {missing_count} missing values in {col} column"
                    )

        elif self.handle_missing == "drop":
            # Drop rows with missing values in critical columns
            critical_columns = ["timestamp", "price", "quantity"]
            df = df.dropna(subset=critical_columns)

        elif self.handle_missing == "ffill":
            # Forward fill missing values, excluding timestamps
            fill_columns = [col for col in df.columns if col != "timestamp"]
            if fill_columns:
                df[fill_columns] = df[fill_columns].ffill()
            # Drop any remaining NaN values (e.g., at the beginning)
            df = df.dropna()

        rows_removed = initial_rows - len(df)
        if rows_removed > 0:
            self.logger.debug(f"Removed {rows_removed} rows due to missing values")

        self.preprocessing_stats["steps_applied"].append("missing_value_handling")
        return df

    def _validate_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and convert numeric columns."""
        # Ensure price and quantity are numeric
        for col in ["price", "quantity"]:
            if col in df.columns:
                # Convert to numeric, coercing errors to NaN
                df[col] = pd.to_numeric(df[col], errors="coerce")

        self.preprocessing_stats["steps_applied"].append("numeric_validation")
        return df

    def _remove_invalid_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove rows with invalid data."""
        initial_rows = len(df)

        # Remove rows with non-positive prices
        if "price" in df.columns:
            invalid_prices = (df["price"] <= 0) | df["price"].isna()
            if invalid_prices.any():
                invalid_count = invalid_prices.sum()
                df = df[~invalid_prices]
                self.logger.debug(f"Removed {invalid_count} rows with invalid prices")

        # Remove rows with non-positive quantities
        if "quantity" in df.columns:
            invalid_quantities = (df["quantity"] <= 0) | df["quantity"].isna()
            if invalid_quantities.any():
                invalid_count = invalid_quantities.sum()
                df = df[~invalid_quantities]
                self.logger.debug(
                    f"Removed {invalid_count} rows with invalid quantities"
                )

        # Remove rows with invalid timestamps
        invalid_timestamps = df["timestamp"].isna()
        if invalid_timestamps.any():
            invalid_count = invalid_timestamps.sum()
            df = df[~invalid_timestamps]
            self.logger.debug(f"Removed {invalid_count} rows with invalid timestamps")

        rows_removed = initial_rows - len(df)
        if rows_removed > 0:
            self.logger.debug(f"Total rows removed for invalid data: {rows_removed}")

        self.preprocessing_stats["steps_applied"].append("invalid_data_removal")
        return df

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate trades."""
        initial_rows = len(df)

        # Define columns to check for duplicates
        duplicate_columns = ["timestamp", "price", "quantity"]

        # Add trade_id to duplicate check if available
        if "trade_id" in df.columns:
            duplicate_columns.append("trade_id")

        # Remove duplicates
        df = df.drop_duplicates(subset=duplicate_columns, keep="first")

        rows_removed = initial_rows - len(df)
        if rows_removed > 0:
            self.logger.debug(f"Removed {rows_removed} duplicate rows")

        self.preprocessing_stats["steps_applied"].append("duplicate_removal")
        return df

    def _sort_by_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort DataFrame by timestamp."""
        df = df.sort_values("timestamp").reset_index(drop=True)

        self.preprocessing_stats["steps_applied"].append("timestamp_sorting")
        self.logger.debug("Sorted data by timestamp")

        return df

    def _final_validation(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform final validation of preprocessed data."""
        if len(df) == 0:
            raise PreprocessingError("No data remaining after preprocessing")

        # Check for reasonable data ranges
        if "price" in df.columns:
            price_range = df["price"].max() / df["price"].min()
            if price_range > 1000:  # Arbitrary threshold
                self.logger.warning(f"Large price range detected: {price_range:.2f}x")

        # Check for time gaps
        if len(df) > 1:
            time_diffs = df["timestamp"].diff().dropna()
            max_gap = time_diffs.max()
            if max_gap > pd.Timedelta(hours=24):
                self.logger.warning(f"Large time gap detected: {max_gap}")

        self.preprocessing_stats["steps_applied"].append("final_validation")
        return df

    def get_preprocessing_stats(self) -> Dict[str, Any]:
        """
        Get preprocessing statistics.

        Returns:
            Dict[str, Any]: Preprocessing statistics
        """
        return self.preprocessing_stats.copy()

    def get_data_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate a data quality report.

        Args:
            df: DataFrame to analyze

        Returns:
            Dict[str, Any]: Data quality report
        """
        if len(df) == 0:
            return {"error": "Empty DataFrame"}

        price_min = df["price"].min()
        price_max = df["price"].max()
        price_range_ratio = float("inf") if price_min == 0 else price_max / price_min
        quantity_mean = df["quantity"].mean()
        quantity_std = df["quantity"].std()

        report = {
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "time_range": {
                "start": df["timestamp"].min(),
                "end": df["timestamp"].max(),
                "duration_hours": (
                    df["timestamp"].max() - df["timestamp"].min()
                ).total_seconds()
                / 3600,
            },
            "price_stats": {
                "min": price_min,
                "max": price_max,
                "mean": df["price"].mean(),
                "std": df["price"].std(),
                "range_ratio": price_range_ratio,
            },
            "quantity_stats": {
                "min": df["quantity"].min(),
                "max": df["quantity"].max(),
                "mean": quantity_mean,
                "std": quantity_std,
                "total": df["quantity"].sum(),
            },
        }

        # Check for potential issues
        issues = []

        if report["price_stats"]["range_ratio"] > 100:
            issues.append("Large price range detected")

        if len(df) > 1:
            time_diffs = df["timestamp"].diff().dropna()
            if time_diffs.max() > pd.Timedelta(hours=1):
                issues.append("Large time gaps detected")

        if quantity_mean != 0 and quantity_std / quantity_mean > 10:
            issues.append("High quantity variance detected")

        report["potential_issues"] = issues

        return report
