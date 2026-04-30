#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base trade classifier for VPIN Lab

This module defines the abstract base class for all trade classification methods
used to determine buy/sell volumes for VPIN calculation.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
import pandas as pd
import numpy as np
import logging

from ...exceptions import ClassificationError, validate_dataframe_columns, validate_non_empty_dataframe


class BaseTradeClassifier(ABC):
    """
    Abstract base class for trade classifiers.
    
    Trade classifiers determine the buy and sell volumes for each trade
    or time period, which is essential for VPIN calculation.
    """
    
    def __init__(self, **kwargs):
        """
        Initialize the trade classifier.
        
        Args:
            **kwargs: Classifier-specific configuration parameters
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = kwargs
        self.is_initialized = False
        
    @abstractmethod
    def classify(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Classify trades into buy and sell volumes.
        
        Args:
            df: DataFrame with trade data containing at least:
                - timestamp: Trade timestamps
                - price: Trade prices
                - quantity: Trade quantities
            **kwargs: Additional parameters specific to the classifier
            
        Returns:
            pd.DataFrame: DataFrame with additional columns:
                - buy_volume: Volume attributed to buy trades
                - sell_volume: Volume attributed to sell trades
                
        Raises:
            ClassificationError: If classification fails
        """
        pass
    
    def validate_input_data(self, df: pd.DataFrame):
        """
        Validate input DataFrame for classification.
        
        Args:
            df: DataFrame to validate
            
        Raises:
            ClassificationError: If data is invalid
        """
        try:
            validate_non_empty_dataframe(df, "Trade data")
            
            required_columns = ['timestamp', 'price', 'quantity']
            validate_dataframe_columns(df, required_columns, "Trade data")
            
            # Check for positive prices and quantities
            if (df['price'] <= 0).any():
                raise ClassificationError("All prices must be positive")
            
            if (df['quantity'] <= 0).any():
                raise ClassificationError("All quantities must be positive")
            
            # Check for valid timestamps
            if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
                raise ClassificationError("timestamp column must be datetime type")
            
        except Exception as e:
            if isinstance(e, ClassificationError):
                raise
            raise ClassificationError(f"Data validation failed: {str(e)}")
    
    def prepare_output_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare output DataFrame with buy/sell volume columns.
        
        Args:
            df: Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with buy_volume and sell_volume columns initialized
        """
        result_df = df.copy()
        
        # Initialize buy/sell volume columns
        result_df['buy_volume'] = 0.0
        result_df['sell_volume'] = 0.0
        
        return result_df
    
    def validate_output_data(self, df: pd.DataFrame):
        """
        Validate output DataFrame after classification.
        
        Args:
            df: Classified DataFrame to validate
            
        Raises:
            ClassificationError: If output data is invalid
        """
        try:
            # Check that buy/sell volume columns exist
            required_columns = ['buy_volume', 'sell_volume']
            validate_dataframe_columns(df, required_columns, "Classified data")
            
            # Check for non-negative volumes
            if (df['buy_volume'] < 0).any():
                raise ClassificationError("buy_volume cannot be negative")
            
            if (df['sell_volume'] < 0).any():
                raise ClassificationError("sell_volume cannot be negative")
            
            # Check that buy + sell volume approximately equals total quantity
            total_classified = df['buy_volume'] + df['sell_volume']
            total_quantity = df['quantity']
            
            # Allow small numerical differences
            volume_diff = np.abs(total_classified - total_quantity)
            max_diff = np.max(volume_diff)
            
            if max_diff > 1e-6:
                self.logger.warning(
                    f"Volume classification mismatch detected. "
                    f"Max difference: {max_diff:.8f}"
                )
            
            # Check for any rows where both buy and sell volumes are zero
            zero_volume_rows = (df['buy_volume'] == 0) & (df['sell_volume'] == 0)
            if zero_volume_rows.any():
                zero_count = zero_volume_rows.sum()
                self.logger.warning(f"Found {zero_count} rows with zero buy and sell volumes")
            
        except Exception as e:
            if isinstance(e, ClassificationError):
                raise
            raise ClassificationError(f"Output validation failed: {str(e)}")
    
    def get_classification_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get statistics about the classification results.
        
        Args:
            df: Classified DataFrame
            
        Returns:
            Dict[str, Any]: Classification statistics
        """
        if 'buy_volume' not in df.columns or 'sell_volume' not in df.columns:
            return {"error": "DataFrame not classified"}
        
        total_buy_volume = df['buy_volume'].sum()
        total_sell_volume = df['sell_volume'].sum()
        total_volume = total_buy_volume + total_sell_volume
        
        stats = {
            "total_trades": len(df),
            "total_volume": total_volume,
            "total_buy_volume": total_buy_volume,
            "total_sell_volume": total_sell_volume,
            "buy_volume_ratio": total_buy_volume / total_volume if total_volume > 0 else 0,
            "sell_volume_ratio": total_sell_volume / total_volume if total_volume > 0 else 0,
            "volume_imbalance": abs(total_buy_volume - total_sell_volume),
            "volume_imbalance_ratio": abs(total_buy_volume - total_sell_volume) / total_volume if total_volume > 0 else 0
        }
        
        # Add per-trade statistics
        if len(df) > 0:
            stats.update({
                "avg_buy_volume_per_trade": total_buy_volume / len(df),
                "avg_sell_volume_per_trade": total_sell_volume / len(df),
                "max_buy_volume": df['buy_volume'].max(),
                "max_sell_volume": df['sell_volume'].max(),
                "trades_with_buy_volume": (df['buy_volume'] > 0).sum(),
                "trades_with_sell_volume": (df['sell_volume'] > 0).sum()
            })
        
        return stats
    
    def reset(self):
        """Reset the classifier state."""
        self.is_initialized = False
        self.logger.debug("Classifier reset")
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get classifier configuration.
        
        Returns:
            Dict[str, Any]: Configuration parameters
        """
        return {
            "classifier_type": self.__class__.__name__,
            "config": self.config,
            "is_initialized": self.is_initialized
        }
    
    def __str__(self) -> str:
        """String representation of the classifier."""
        return f"{self.__class__.__name__}(config={self.config})"
    
    def __repr__(self) -> str:
        """Detailed string representation of the classifier."""
        return self.__str__()
