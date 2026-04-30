#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bulk Volume Classification (BVC) trade classifier for VPIN Lab

This module implements the BVC method which uses price changes and volatility
estimates to probabilistically classify trade volumes as buy or sell.
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from typing import Optional

from .base_classifier import BaseTradeClassifier
from ..volatility import BaseVolatilityEstimator, EWMAVolatility
from ...exceptions import ClassificationError, VolatilityError


class BVCClassifier(BaseTradeClassifier):
    """
    Bulk Volume Classification (BVC) trade classifier.
    
    BVC uses the cumulative distribution function (CDF) of a normal distribution
    to determine the probability that a trade is a buy based on price changes
    and volatility estimates. This implementation is based on the logic from
    flowrisk and vpin-master/vpin-bvc.py.
    
    The buy probability is calculated as:
    P(buy) = Φ((price_change) / volatility_estimate)
    
    where Φ is the standard normal CDF.
    """
    
    def __init__(
        self,
        volatility_estimator: Optional[BaseVolatilityEstimator] = None,
        min_volatility: float = 1e-8,
        **kwargs
    ):
        """
        Initialize BVC classifier.
        
        Args:
            volatility_estimator: Volatility estimator to use. If None, creates EWMA estimator
            min_volatility: Minimum volatility value to prevent division by zero
            **kwargs: Additional configuration parameters
        """
        super().__init__(**kwargs)
        
        if volatility_estimator is None:
            # Create default EWMA volatility estimator
            self.volatility_estimator = EWMAVolatility(
                decay=kwargs.get('volatility_decay', 0.94),
                value_type=kwargs.get('volatility_value_type', 'log')
            )
        else:
            self.volatility_estimator = volatility_estimator
        
        if min_volatility <= 0:
            raise ClassificationError("min_volatility must be positive")
        
        self.min_volatility = min_volatility
        self.is_vol_initialized = False
        
        self.logger.info(
            f"Initialized BVC classifier with {type(self.volatility_estimator).__name__} "
            f"volatility estimator (min_volatility={min_volatility})"
        )
    
    def classify(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Classify trades using Bulk Volume Classification.
        
        Args:
            df: DataFrame with trade data
            **kwargs: Additional parameters:
                - initialization_period: Number of initial trades for volatility initialization
                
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
            
            # Sort by timestamp to ensure correct order
            df_sorted = df.sort_values('timestamp').copy()
            
            # Prepare output DataFrame
            result_df = self.prepare_output_dataframe(df_sorted)
            
            # Initialize volatility estimator if needed
            initialization_period = kwargs.get('initialization_period', min(50, len(df) // 2))
            if not self.is_vol_initialized:
                self._initialize_volatility_estimator(df_sorted, initialization_period)
            
            # Apply BVC classification
            result_df = self._apply_bvc_classification(result_df)
            
            # Validate output
            self.validate_output_data(result_df)
            
            # Log classification statistics
            stats = self.get_classification_stats(result_df)
            self.logger.info(
                f"BVC classification completed: "
                f"{stats['total_trades']} trades, "
                f"buy_ratio={stats['buy_volume_ratio']:.3f}"
            )
            
            return result_df
            
        except Exception as e:
            if isinstance(e, ClassificationError):
                raise
            raise ClassificationError(f"BVC classification failed: {str(e)}")
    
    def _initialize_volatility_estimator(self, df: pd.DataFrame, initialization_period: int):
        """
        Initialize the volatility estimator with initial price data.
        
        Args:
            df: DataFrame with trade data
            initialization_period: Number of trades to use for initialization
        """
        try:
            if len(df) < 2:
                raise VolatilityError("Need at least 2 trades to initialize volatility estimator")
            
            # Use the first N trades for initialization
            init_period = min(initialization_period, len(df))
            init_prices = df.iloc[:init_period]['price'].values
            
            self.volatility_estimator.initialize(init_prices)
            self.is_vol_initialized = True
            
            self.logger.debug(
                f"Initialized volatility estimator with {init_period} prices. "
                f"Initial volatility: {self.volatility_estimator.get_latest_volatility()}"
            )
            
        except Exception as e:
            raise ClassificationError(f"Failed to initialize volatility estimator: {str(e)}")
    
    def _apply_bvc_classification(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply BVC logic to classify trades.
        
        Args:
            df: DataFrame with trade data
            
        Returns:
            pd.DataFrame: DataFrame with classified volumes
        """
        if len(df) == 0:
            return df
        
        # Initialize arrays for buy/sell volumes
        buy_volumes = np.zeros(len(df))
        sell_volumes = np.zeros(len(df))
        
        # Handle first trade (no price change available)
        first_quantity = df.iloc[0]['quantity']
        buy_volumes[0] = first_quantity / 2
        sell_volumes[0] = first_quantity / 2
        
        # Process remaining trades
        for i in range(1, len(df)):
            current_price = df.iloc[i]['price']
            previous_price = df.iloc[i-1]['price']
            current_quantity = df.iloc[i]['quantity']
            
            # Calculate price change in the SAME representation as the volatility estimator
            # This ensures dimensional consistency with the volatility estimate
            value_type = getattr(self.volatility_estimator, 'value_type', 'pnl')
            if value_type == 'pnl':
                price_change = current_price - previous_price
            elif value_type == 'simple':
                price_change = (current_price / previous_price - 1.0) if previous_price > 0 else 0.0
            elif value_type == 'log':
                price_change = np.log(current_price / previous_price) if previous_price > 0 else 0.0
            else:
                price_change = current_price - previous_price
            
            # Update volatility estimate
            try:
                current_volatility = self.volatility_estimator.update(current_price)
            except Exception as e:
                self.logger.warning(f"Volatility update failed at index {i}: {e}")
                current_volatility = self.min_volatility
            
            # Ensure minimum volatility
            if current_volatility is None or current_volatility < self.min_volatility:
                current_volatility = self.min_volatility
            
            # Calculate buy probability using normal CDF
            z_score = price_change / current_volatility
            buy_probability = norm.cdf(z_score)
            
            # Classify volume based on probability
            buy_volume = buy_probability * current_quantity
            sell_volume = (1 - buy_probability) * current_quantity
            
            buy_volumes[i] = buy_volume
            sell_volumes[i] = sell_volume
        
        # Assign volumes to DataFrame
        df['buy_volume'] = buy_volumes
        df['sell_volume'] = sell_volumes
        
        return df
    
    def get_volatility_stats(self, df: pd.DataFrame) -> dict:
        """
        Get statistics about volatility estimates during classification.
        
        Args:
            df: DataFrame with trade data
            
        Returns:
            dict: Volatility statistics
        """
        if not self.is_vol_initialized:
            return {"error": "Volatility estimator not initialized"}
        
        # Re-run volatility estimation to collect statistics
        volatilities = []
        price_changes = []
        
        if len(df) < 2:
            return {"error": "Need at least 2 trades for volatility analysis"}
        
        df_sorted = df.sort_values('timestamp')
        
        for i in range(1, len(df_sorted)):
            current_price = df_sorted.iloc[i]['price']
            previous_price = df_sorted.iloc[i-1]['price']
            
            price_change = current_price - previous_price
            price_changes.append(price_change)
            
            # Get current volatility (this is approximate since we're not re-running the full estimation)
            current_vol = self.volatility_estimator.get_latest_volatility()
            if current_vol is not None:
                volatilities.append(current_vol)
        
        if not volatilities:
            return {"error": "No volatility estimates available"}
        
        return {
            "num_estimates": len(volatilities),
            "mean_volatility": np.mean(volatilities),
            "std_volatility": np.std(volatilities),
            "min_volatility": np.min(volatilities),
            "max_volatility": np.max(volatilities),
            "mean_price_change": np.mean(price_changes),
            "std_price_change": np.std(price_changes),
            "volatility_estimator_type": type(self.volatility_estimator).__name__
        }
    
    def get_buy_probabilities(self, df: pd.DataFrame) -> np.ndarray:
        """
        Calculate buy probabilities for each trade without full classification.
        
        Args:
            df: DataFrame with trade data
            
        Returns:
            np.ndarray: Array of buy probabilities
        """
        if len(df) < 2:
            return np.array([0.5] * len(df))
        
        df_sorted = df.sort_values('timestamp')
        probabilities = np.zeros(len(df_sorted))
        probabilities[0] = 0.5  # First trade
        
        # Initialize volatility if needed
        if not self.is_vol_initialized:
            self._initialize_volatility_estimator(df_sorted, min(50, len(df_sorted) // 2))
        
        for i in range(1, len(df_sorted)):
            current_price = df_sorted.iloc[i]['price']
            previous_price = df_sorted.iloc[i-1]['price']
            
            # Calculate price change in the SAME representation as the volatility estimator
            value_type = getattr(self.volatility_estimator, 'value_type', 'pnl')
            if value_type == 'pnl':
                price_change = current_price - previous_price
            elif value_type == 'simple':
                price_change = (current_price / previous_price - 1.0) if previous_price > 0 else 0.0
            elif value_type == 'log':
                price_change = np.log(current_price / previous_price) if previous_price > 0 else 0.0
            else:
                price_change = current_price - previous_price
            
            try:
                current_volatility = self.volatility_estimator.update(current_price)
            except Exception:
                current_volatility = self.min_volatility
            
            if current_volatility is None or current_volatility < self.min_volatility:
                current_volatility = self.min_volatility
            
            z_score = price_change / current_volatility
            buy_probability = norm.cdf(z_score)
            probabilities[i] = buy_probability
        
        return probabilities
    
    def reset(self):
        """Reset the classifier and volatility estimator."""
        super().reset()
        self.volatility_estimator.reset()
        self.is_vol_initialized = False
        self.logger.debug("BVC classifier and volatility estimator reset")
