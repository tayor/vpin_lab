#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Direct side trade classifier for VPIN Lab

This module implements classification using direct side information
from the data source (e.g., 'side' column or 'is_buyer_maker' flag).
"""

import pandas as pd
import numpy as np

from .base_classifier import BaseTradeClassifier
from ...exceptions import ClassificationError


class DirectSideClassifier(BaseTradeClassifier):
    """
    Direct side trade classifier.

    This classifier uses explicit side information when available:
    - 'side' column with 'buy'/'sell' values
    - 'is_buyer_maker' boolean flag (True = maker buy, False = taker buy)

    This is the most accurate classification method when side information
    is available from the data source.
    """

    def __init__(
        self,
        side_column: str = "side",
        is_buyer_maker_column: str = "is_buyer_maker",
        prefer_side_column: bool = True,
        fallback_method: str = "split",
        **kwargs,
    ):
        """
        Initialize direct side classifier.

        Args:
            side_column: Name of the column containing side information ('buy'/'sell')
            is_buyer_maker_column: Name of the column containing buyer maker flag
            prefer_side_column: If True, prefer side column over is_buyer_maker
            fallback_method: Method to use when side info is missing:
                - 'split': Split volume 50/50
                - 'error': Raise error
                - 'skip': Set volumes to 0
            **kwargs: Additional configuration parameters
        """
        super().__init__(**kwargs)

        self.side_column = side_column
        self.is_buyer_maker_column = is_buyer_maker_column
        self.prefer_side_column = prefer_side_column

        valid_fallback_methods = ["split", "error", "skip"]
        if fallback_method not in valid_fallback_methods:
            raise ClassificationError(
                f"fallback_method must be one of {valid_fallback_methods}"
            )

        self.fallback_method = fallback_method

        self.logger.info(
            f"Initialized direct side classifier "
            f"(side_column={side_column}, is_buyer_maker_column={is_buyer_maker_column}, "
            f"prefer_side_column={prefer_side_column}, fallback_method={fallback_method})"
        )

    def classify(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Classify trades using direct side information.

        Args:
            df: DataFrame with trade data
            **kwargs: Additional parameters (not used)

        Returns:
            pd.DataFrame: DataFrame with buy_volume and sell_volume columns

        Raises:
            ClassificationError: If classification fails
        """
        try:
            # Validate input data
            self.validate_input_data(df)

            if len(df) == 0:
                return self.prepare_output_dataframe(df)

            # Prepare output DataFrame
            result_df = self.prepare_output_dataframe(df)

            # Determine which side information to use
            side_info_source = self._determine_side_info_source(df)

            # Apply direct side classification
            result_df = self._apply_direct_side_classification(
                result_df, side_info_source
            )

            # Validate output
            self.validate_output_data(result_df)

            # Log classification statistics
            stats = self.get_classification_stats(result_df)
            self.logger.info(
                f"Direct side classification completed using {side_info_source}: "
                f"{stats['total_trades']} trades, "
                f"buy_ratio={stats['buy_volume_ratio']:.3f}"
            )

            return result_df

        except Exception as e:
            if isinstance(e, ClassificationError):
                raise
            raise ClassificationError(f"Direct side classification failed: {str(e)}")

    def _determine_side_info_source(self, df: pd.DataFrame) -> str:
        """
        Determine which side information source to use.

        Args:
            df: DataFrame with trade data

        Returns:
            str: Side information source ('side', 'is_buyer_maker', or 'none')
        """
        has_side = self.side_column in df.columns
        has_is_buyer_maker = self.is_buyer_maker_column in df.columns

        if self.prefer_side_column and has_side:
            # Check if side column has valid values
            side_values = df[self.side_column].astype(str).str.strip().str.lower()
            valid_sides = side_values.isin(["buy", "sell"]).any()
            if valid_sides:
                return "side"

        if has_is_buyer_maker:
            # Check if is_buyer_maker column has valid boolean values
            valid_maker_flags = df[self.is_buyer_maker_column].notna().any()
            if valid_maker_flags:
                return "is_buyer_maker"

        if not self.prefer_side_column and has_side:
            # Check side column as fallback
            side_values = df[self.side_column].astype(str).str.strip().str.lower()
            valid_sides = side_values.isin(["buy", "sell"]).any()
            if valid_sides:
                return "side"

        return "none"

    def _apply_direct_side_classification(
        self, df: pd.DataFrame, side_info_source: str
    ) -> pd.DataFrame:
        """
        Apply direct side classification based on available information.

        Args:
            df: DataFrame with trade data
            side_info_source: Source of side information

        Returns:
            pd.DataFrame: DataFrame with classified volumes
        """
        if side_info_source == "side":
            return self._classify_using_side_column(df)
        elif side_info_source == "is_buyer_maker":
            return self._classify_using_is_buyer_maker(df)
        else:
            return self._handle_missing_side_info(df)

    def _classify_using_side_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify trades using the side column.

        Args:
            df: DataFrame with trade data

        Returns:
            pd.DataFrame: DataFrame with classified volumes
        """
        side_values = df[self.side_column].astype(str).str.strip().str.lower()
        buy_mask = side_values == "buy"
        sell_mask = side_values == "sell"
        unknown_mask = ~(buy_mask | sell_mask)

        buy_volumes = np.zeros(len(df))
        sell_volumes = np.zeros(len(df))

        buy_volumes[buy_mask] = df.loc[buy_mask, "quantity"]
        sell_volumes[sell_mask] = df.loc[sell_mask, "quantity"]

        if unknown_mask.any():
            if self.fallback_method == "split":
                quantities = df.loc[unknown_mask, "quantity"]
                buy_volumes[unknown_mask] = quantities / 2
                sell_volumes[unknown_mask] = quantities / 2
            elif self.fallback_method == "error":
                bad_value = df.loc[unknown_mask, self.side_column].iloc[0]
                raise ClassificationError(f"Invalid side value: {bad_value}")
            else:  # skip
                df = df.loc[~unknown_mask].copy()
                buy_volumes = buy_volumes[~unknown_mask]
                sell_volumes = sell_volumes[~unknown_mask]

        df["buy_volume"] = buy_volumes
        df["sell_volume"] = sell_volumes

        return df

    def _classify_using_is_buyer_maker(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify trades using the is_buyer_maker column.

        Args:
            df: DataFrame with trade data

        Returns:
            pd.DataFrame: DataFrame with classified volumes
        """
        buy_volumes = np.zeros(len(df))
        sell_volumes = np.zeros(len(df))

        is_buyer_maker = df[self.is_buyer_maker_column]
        missing_mask = is_buyer_maker.isna()

        maker_mask = is_buyer_maker.eq(True)
        taker_mask = is_buyer_maker.eq(False)

        buy_volumes[taker_mask] = df.loc[taker_mask, "quantity"]
        sell_volumes[maker_mask] = df.loc[maker_mask, "quantity"]

        if missing_mask.any():
            if self.fallback_method == "split":
                quantities = df.loc[missing_mask, "quantity"]
                buy_volumes[missing_mask] = quantities / 2
                sell_volumes[missing_mask] = quantities / 2
            elif self.fallback_method == "error":
                raise ClassificationError("Missing is_buyer_maker values")
            else:  # skip
                df = df.loc[~missing_mask].copy()
                buy_volumes = buy_volumes[~missing_mask]
                sell_volumes = sell_volumes[~missing_mask]

        df["buy_volume"] = buy_volumes
        df["sell_volume"] = sell_volumes

        return df

    def _handle_missing_side_info(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle cases where no side information is available.

        Args:
            df: DataFrame with trade data

        Returns:
            pd.DataFrame: DataFrame with classified volumes
        """
        if self.fallback_method == "error":
            raise ClassificationError(
                f"No side information available. "
                f"Required columns: {self.side_column} or {self.is_buyer_maker_column}"
            )

        if self.fallback_method == "skip":
            df = df.iloc[0:0].copy()
            df["buy_volume"] = np.array([], dtype=float)
            df["sell_volume"] = np.array([], dtype=float)
            self.logger.warning(
                f"No side information available. Applied fallback method: {self.fallback_method}"
            )
            return df

        buy_volumes = np.zeros(len(df))
        sell_volumes = np.zeros(len(df))

        if self.fallback_method == "split":
            # Split all volumes 50/50
            for pos in range(len(df)):
                quantity = df.iloc[pos]["quantity"]
                buy_volumes[pos] = quantity / 2
                sell_volumes[pos] = quantity / 2

        df["buy_volume"] = buy_volumes
        df["sell_volume"] = sell_volumes

        self.logger.warning(
            f"No side information available. Applied fallback method: {self.fallback_method}"
        )

        return df

    def get_side_info_stats(self, df: pd.DataFrame) -> dict:
        """
        Get statistics about available side information.

        Args:
            df: DataFrame with trade data

        Returns:
            dict: Side information statistics
        """
        stats = {
            "total_trades": len(df),
            "has_side_column": self.side_column in df.columns,
            "has_is_buyer_maker_column": self.is_buyer_maker_column in df.columns,
        }

        if stats["has_side_column"]:
            side_values = df[self.side_column].value_counts()
            stats.update(
                {
                    "side_value_counts": side_values.to_dict(),
                    "valid_side_values": df[self.side_column]
                    .isin(["buy", "sell"])
                    .sum(),
                    "missing_side_values": df[self.side_column].isna().sum(),
                }
            )

        if stats["has_is_buyer_maker_column"]:
            maker_values = df[self.is_buyer_maker_column].value_counts()
            stats.update(
                {
                    "is_buyer_maker_counts": maker_values.to_dict(),
                    "missing_is_buyer_maker": df[self.is_buyer_maker_column]
                    .isna()
                    .sum(),
                }
            )

        return stats
