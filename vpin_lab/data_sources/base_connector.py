#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base data connector for VPIN Lab

This module defines the abstract base class for all data connectors,
providing a consistent interface for fetching trading data from various sources.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, Any, List
import pandas as pd
import logging

from .models import TradeData
from ..exceptions import DataValidationError, handle_data_error
from ..utils.timestamps import parse_timestamp_series


class BaseDataConnector(ABC):
    """
    Abstract base class for data connectors.

    This class defines the interface that all data connectors must implement
    to provide trading data for VPIN analysis.
    """

    def __init__(self, **kwargs):
        """
        Initialize the data connector.

        Args:
            **kwargs: Connector-specific configuration parameters
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = kwargs
        self._raw_data = None
        self._processed_data = None

    @abstractmethod
    def connect(self) -> bool:
        """
        Establish connection to the data source.

        Returns:
            bool: True if connection successful, False otherwise

        Raises:
            DataSourceError: If connection fails
        """
        pass

    @abstractmethod
    def fetch_trades(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ) -> pd.DataFrame:
        """
        Fetch trading data for the specified symbol and time range.

        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            start_date: Start date for data retrieval
            end_date: End date for data retrieval
            **kwargs: Additional parameters specific to the data source

        Returns:
            pd.DataFrame: DataFrame with standardized trading data columns:
                - timestamp (datetime, UTC)
                - price (float)
                - quantity (float)
                - side (str, optional): 'buy' or 'sell'
                - is_buyer_maker (bool, optional)
                - trade_id (str/int, optional)

        Raises:
            DataSourceError: If data fetching fails
            DataValidationError: If fetched data is invalid
        """
        pass

    @abstractmethod
    def get_available_symbols(self) -> List[str]:
        """
        Get list of available trading symbols.

        Returns:
            List[str]: List of available symbols

        Raises:
            DataSourceError: If unable to retrieve symbol list
        """
        pass

    @abstractmethod
    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if a symbol is available from this data source.

        Args:
            symbol: Symbol to validate

        Returns:
            bool: True if symbol is valid, False otherwise
        """
        pass

    def disconnect(self):
        """
        Close connection to the data source.

        This method should be overridden by connectors that maintain
        persistent connections.
        """
        pass

    @handle_data_error
    def standardize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize DataFrame to common format.

        Args:
            df: Raw DataFrame from data source

        Returns:
            pd.DataFrame: Standardized DataFrame

        Raises:
            DataValidationError: If DataFrame cannot be standardized
        """
        if df.empty:
            raise DataValidationError("Cannot standardize empty DataFrame")

        # Ensure required columns exist
        required_columns = ["timestamp", "price", "quantity"]
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            raise DataValidationError(f"Missing required columns: {missing_columns}")

        # Create standardized copy
        standardized_df = df.copy()

        # Ensure timestamp is datetime and UTC
        standardized_df["timestamp"] = parse_timestamp_series(
            standardized_df["timestamp"], utc=True
        )

        # Ensure numeric types
        standardized_df["price"] = pd.to_numeric(
            standardized_df["price"], errors="coerce"
        )
        standardized_df["quantity"] = pd.to_numeric(
            standardized_df["quantity"], errors="coerce"
        )

        # Remove rows with invalid data
        initial_count = len(standardized_df)
        standardized_df = standardized_df.dropna(subset=["price", "quantity"])

        if len(standardized_df) < initial_count:
            self.logger.warning(
                f"Removed {initial_count - len(standardized_df)} rows with invalid price/quantity data"
            )

        # Validate positive values
        if (standardized_df["price"] <= 0).any():
            invalid_count = (standardized_df["price"] <= 0).sum()
            standardized_df = standardized_df[standardized_df["price"] > 0]
            self.logger.warning(
                f"Removed {invalid_count} rows with non-positive prices"
            )

        if (standardized_df["quantity"] <= 0).any():
            invalid_count = (standardized_df["quantity"] <= 0).sum()
            standardized_df = standardized_df[standardized_df["quantity"] > 0]
            self.logger.warning(
                f"Removed {invalid_count} rows with non-positive quantities"
            )

        # Sort by timestamp
        standardized_df = standardized_df.sort_values("timestamp").reset_index(
            drop=True
        )

        # Normalize and validate side column if present
        if "side" in standardized_df.columns:
            # Normalize side values: lowercase, strip whitespace, map aliases
            side_col = standardized_df["side"].astype(str).str.strip().str.lower()
            # Map common aliases
            side_mapping = {"b": "buy", "s": "sell", "bid": "buy", "ask": "sell"}
            side_col = side_col.replace(side_mapping)
            # Set invalid values to None
            valid_sides = ["buy", "sell"]
            invalid_mask = ~side_col.isin(valid_sides)
            if invalid_mask.any():
                invalid_count = invalid_mask.sum()
                side_col = side_col.where(~invalid_mask, None)
                self.logger.warning(
                    f"Normalized {invalid_count} invalid side values to None"
                )
            standardized_df["side"] = side_col

        # Normalize is_buyer_maker column if present
        if "is_buyer_maker" in standardized_df.columns:
            # Coerce to boolean from various formats
            ibm_col = standardized_df["is_buyer_maker"]
            if ibm_col.dtype == object or pd.api.types.is_string_dtype(ibm_col):
                # Handle string values
                ibm_str = ibm_col.astype(str).str.strip().str.lower()
                true_values = ["true", "1", "yes", "t", "y"]
                false_values = ["false", "0", "no", "f", "n"]
                bool_col = pd.Series(index=ibm_col.index, dtype=object)
                bool_col[ibm_str.isin(true_values)] = True
                bool_col[ibm_str.isin(false_values)] = False
                standardized_df["is_buyer_maker"] = pd.array(
                    bool_col, dtype="boolean"
                )
            else:
                # Already numeric or bool - use nullable boolean to preserve NaN/None
                standardized_df["is_buyer_maker"] = pd.array(ibm_col, dtype="boolean")

        self.logger.info(f"Standardized DataFrame with {len(standardized_df)} rows")
        return standardized_df

    def to_trade_data_list(self, df: pd.DataFrame) -> List[TradeData]:
        """
        Convert DataFrame to list of TradeData objects.

        Args:
            df: Standardized DataFrame

        Returns:
            List[TradeData]: List of TradeData objects
        """
        trades: List[TradeData] = []
        for row in df.itertuples(index=False):
            row_dict = row._asdict()
            trade = TradeData(
                timestamp=row_dict["timestamp"],
                price=row_dict["price"],
                quantity=row_dict["quantity"],
                side=row_dict.get("side"),
                is_buyer_maker=row_dict.get("is_buyer_maker"),
                trade_id=row_dict.get("trade_id"),
            )
            trades.append(trade)

        return trades

    def get_data_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded data.

        Returns:
            Dict[str, Any]: Data information including row count, time range, etc.
        """
        if self._processed_data is None:
            return {"status": "No data loaded"}

        df = self._processed_data

        return {
            "row_count": len(df),
            "start_time": df["timestamp"].min(),
            "end_time": df["timestamp"].max(),
            "duration_hours": (
                df["timestamp"].max() - df["timestamp"].min()
            ).total_seconds()
            / 3600,
            "columns": list(df.columns),
            "price_range": {
                "min": df["price"].min(),
                "max": df["price"].max(),
                "mean": df["price"].mean(),
            },
            "quantity_stats": {
                "min": df["quantity"].min(),
                "max": df["quantity"].max(),
                "mean": df["quantity"].mean(),
                "total": df["quantity"].sum(),
            },
        }

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.disconnect()
