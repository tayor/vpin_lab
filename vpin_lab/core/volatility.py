#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volatility estimation for VPIN Lab

This module provides various volatility estimation methods used in
trade classification and VPIN calculation.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Union, Optional
import logging

from ..exceptions import (
    VolatilityError,
    validate_positive_number,
    handle_calculation_error,
)


class BaseVolatilityEstimator(ABC):
    """
    Abstract base class for volatility estimators.
    """

    def __init__(self):
        """Initialize volatility estimator."""
        self.logger = logging.getLogger(self.__class__.__name__)
        self.is_initialized = False
        self.latest_volatility = None

    @abstractmethod
    def initialize(
        self, prices: Union[float, np.ndarray], initial_vol: Optional[float] = None
    ):
        """
        Initialize the volatility estimator.

        Args:
            prices: Initial price or array of prices
            initial_vol: Initial volatility estimate (optional)
        """
        pass

    @abstractmethod
    def update(self, price: float) -> float:
        """
        Update volatility estimate with new price.

        Args:
            price: New price observation

        Returns:
            float: Updated volatility estimate
        """
        pass

    def get_latest_volatility(self) -> Optional[float]:
        """
        Get the latest volatility estimate.

        Returns:
            float: Latest volatility estimate or None if not initialized
        """
        return self.latest_volatility

    def reset(self):
        """Reset the volatility estimator."""
        self.is_initialized = False
        self.latest_volatility = None


class EWMAVolatility(BaseVolatilityEstimator):
    """
    Exponentially Weighted Moving Average (EWMA) volatility estimator.

    This implementation is based on the flowrisk library's RecursiveEWMAVol
    and supports different return types (PnL, simple, log returns).
    """

    EPSILON = 1e-8

    def __init__(self, decay: float = 0.94, value_type: str = "log"):
        """
        Initialize EWMA volatility estimator.

        Args:
            decay: Decay factor for past observations (0 < decay < 1)
            value_type: Type of returns to use ('pnl', 'simple', 'log')
        """
        super().__init__()

        validate_positive_number(decay, "decay")
        if not 0 < decay < 1:
            raise VolatilityError("decay must be between 0 and 1")

        if value_type not in ["pnl", "simple", "log"]:
            raise VolatilityError("value_type must be 'pnl', 'simple', or 'log'")

        self.decay = decay
        self.value_type = value_type
        self.latest_price = None
        self.latest_variance = None

        self.logger.info(
            f"Initialized EWMA volatility estimator (decay={decay}, type={value_type})"
        )

    @handle_calculation_error
    def initialize(
        self, prices: Union[float, np.ndarray], initial_vol: Optional[float] = None
    ):
        """
        Initialize the EWMA volatility estimator.

        Args:
            prices: Initial price or array of prices for initialization
            initial_vol: Initial volatility estimate (optional)
        """
        if isinstance(prices, (int, float)):
            self._initialize_with_price(float(prices), initial_vol)
        elif isinstance(prices, np.ndarray):
            self._initialize_with_prices(prices)
        else:
            raise VolatilityError("prices must be a number or numpy array")

        self.is_initialized = True
        self.logger.debug(
            f"EWMA volatility initialized with latest_vol={self.latest_volatility}"
        )

    def _initialize_with_price(self, price: float, initial_vol: Optional[float]):
        """Initialize with a single price and optional volatility."""
        validate_positive_number(price, "price")

        self.latest_price = price

        if initial_vol is not None:
            validate_positive_number(initial_vol, "initial_vol")
            self.latest_variance = initial_vol**2
            self.latest_volatility = initial_vol
        else:
            self.latest_variance = None
            self.latest_volatility = None

    def _initialize_with_prices(self, prices: np.ndarray):
        """Initialize with an array of prices."""
        if len(prices) < 2:
            raise VolatilityError("Need at least 2 prices for initialization")

        if not np.all(prices > 0):
            raise VolatilityError("All prices must be positive")

        # Calculate returns based on value_type
        if self.value_type == "pnl":
            returns = prices[1:] - prices[:-1]
        elif self.value_type == "simple":
            returns = prices[1:] / prices[:-1] - 1.0
        elif self.value_type == "log":
            returns = np.log(prices[1:] / prices[:-1])
        else:
            raise VolatilityError("value_type must be 'pnl', 'simple', or 'log'")

        # Calculate squared returns
        squared_returns = returns**2

        # Initialize EWMA recursively
        ewma_var = squared_returns[0]
        for sq_ret in squared_returns[1:]:
            ewma_var = self.decay * ewma_var + (1.0 - self.decay) * sq_ret

        self.latest_price = prices[-1]
        self.latest_variance = ewma_var
        self.latest_volatility = np.sqrt(ewma_var)

    @handle_calculation_error
    def update(self, price: float) -> float:
        """
        Update EWMA volatility with new price.

        Args:
            price: New price observation

        Returns:
            float: Updated volatility estimate
        """
        if not self.is_initialized:
            raise VolatilityError("EWMA volatility estimator not initialized")

        validate_positive_number(price, "price")

        if self.latest_price is None:
            raise VolatilityError("No previous price available for update")

        # Calculate return based on value_type
        if self.value_type == "pnl":
            return_val = price - self.latest_price
        elif self.value_type == "simple":
            return_val = price / self.latest_price - 1.0
        elif self.value_type == "log":
            return_val = np.log(price / (self.latest_price + self.EPSILON))
        else:
            raise VolatilityError("value_type must be 'pnl', 'simple', or 'log'")

        # Update variance
        squared_return = return_val**2

        if self.latest_variance is not None:
            self.latest_variance = (
                1.0 - self.decay
            ) * squared_return + self.decay * self.latest_variance
        else:
            self.latest_variance = squared_return

        # Update volatility
        self.latest_volatility = np.sqrt(self.latest_variance)
        self.latest_price = price

        return self.latest_volatility


class RollingStdVolatility(BaseVolatilityEstimator):
    """
    Rolling standard deviation volatility estimator.

    This estimator calculates volatility as the rolling standard deviation
    of returns over a specified window.
    """

    def __init__(
        self,
        window: int = 50,
        value_type: str = "log",
        min_periods: Optional[int] = None,
    ):
        """
        Initialize rolling standard deviation volatility estimator.

        Args:
            window: Rolling window size
            value_type: Type of returns to use ('pnl', 'simple', 'log')
            min_periods: Minimum number of observations required
        """
        super().__init__()

        if window <= 0:
            raise VolatilityError("window must be positive")

        if value_type not in ["pnl", "simple", "log"]:
            raise VolatilityError("value_type must be 'pnl', 'simple', or 'log'")

        self.window = window
        self.value_type = value_type
        self.min_periods = min_periods or max(1, window // 2)

        self.prices = []
        self.returns = []

        self.logger.info(
            f"Initialized rolling std volatility estimator (window={window}, type={value_type})"
        )

    @handle_calculation_error
    def initialize(
        self, prices: Union[float, np.ndarray], initial_vol: Optional[float] = None
    ):
        """
        Initialize the rolling volatility estimator.

        Args:
            prices: Initial price or array of prices
            initial_vol: Not used for rolling estimator
        """
        if isinstance(prices, (int, float)):
            self.prices = [float(prices)]
            self.returns = []
        elif isinstance(prices, np.ndarray):
            if len(prices) == 0:
                raise VolatilityError("prices array cannot be empty")

            self.prices = list(prices)
            self._calculate_returns()
        else:
            raise VolatilityError("prices must be a number or numpy array")

        self.is_initialized = True
        self._update_volatility()

        self.logger.debug(
            f"Rolling volatility initialized with {len(self.prices)} prices"
        )

    def _calculate_returns(self):
        """Calculate returns from price history."""
        if len(self.prices) < 2:
            self.returns = []
            return

        prices_array = np.array(self.prices)

        if self.value_type == "pnl":
            self.returns = list(prices_array[1:] - prices_array[:-1])
        elif self.value_type == "simple":
            self.returns = list(prices_array[1:] / prices_array[:-1] - 1.0)
        elif self.value_type == "log":
            self.returns = list(np.log(prices_array[1:] / prices_array[:-1]))

    def _update_volatility(self):
        """Update volatility estimate from current returns."""
        if len(self.returns) < self.min_periods:
            self.latest_volatility = None
            return

        # Use only the most recent returns within the window
        recent_returns = self.returns[-self.window :]
        ddof = 0 if len(recent_returns) < 2 else 1
        self.latest_volatility = float(np.std(recent_returns, ddof=ddof))

    @handle_calculation_error
    def update(self, price: float) -> Optional[float]:
        """
        Update rolling volatility with new price.

        Args:
            price: New price observation

        Returns:
            float: Updated volatility estimate (or None if insufficient data)
        """
        if not self.is_initialized:
            raise VolatilityError("Rolling volatility estimator not initialized")

        validate_positive_number(price, "price")

        # Add new price
        self.prices.append(price)

        # Calculate new return if we have a previous price
        if len(self.prices) >= 2:
            prev_price = self.prices[-2]

            if self.value_type == "pnl":
                new_return = price - prev_price
            elif self.value_type == "simple":
                new_return = price / prev_price - 1.0
            elif self.value_type == "log":
                new_return = np.log(price / prev_price)
            else:
                raise VolatilityError("value_type must be 'pnl', 'simple', or 'log'")

            self.returns.append(new_return)

        # Maintain window size
        if (
            len(self.prices) > self.window + 1
        ):  # +1 to keep one extra for return calculation
            self.prices.pop(0)

        if len(self.returns) > self.window:
            self.returns.pop(0)

        # Update volatility
        self._update_volatility()

        return self.latest_volatility
