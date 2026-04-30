#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tick rule trade classifier for VPIN Lab

This module implements the tick rule classification method, which classifies
trades based on price movements relative to the previous trade price.
"""

import pandas as pd
import numpy as np
from typing import Optional

from .base_classifier import BaseTradeClassifier
from ...exceptions import ClassificationError


class TickRuleClassifier(BaseTradeClassifier):
    """
    Tick rule trade classifier.

    The tick rule classifies trades as buys or sells based on price changes:
    - If price > previous price: classify as buy
    - If price < previous price: classify as sell
    - If price = previous price: use previous classification or split 50/50

    This implementation is based on the logic from vpin-master/vpin-tickrule.py.
    """

    def __init__(
        self,
        equal_price_method: str = "split",
        first_trade_method: str = "split",
        **kwargs,
    ):
        """
        Initialize tick rule classifier.

        Args:
            equal_price_method: How to handle trades with equal prices:
                - 'split': Split volume 50/50 between buy and sell
                - 'previous': Use previous trade classification
                - 'buy': Classify as buy
                - 'sell': Classify as sell
            first_trade_method: How to handle the first trade:
                - 'split': Split volume 50/50
                - 'buy': Classify as buy
                - 'sell': Classify as sell
            **kwargs: Additional configuration parameters
        """
        super().__init__(**kwargs)

        valid_equal_methods = ["split", "previous", "buy", "sell"]
        if equal_price_method not in valid_equal_methods:
            raise ClassificationError(
                f"equal_price_method must be one of {valid_equal_methods}"
            )

        valid_first_methods = ["split", "buy", "sell"]
        if first_trade_method not in valid_first_methods:
            raise ClassificationError(
                f"first_trade_method must be one of {valid_first_methods}"
            )

        self.equal_price_method = equal_price_method
        self.first_trade_method = first_trade_method
        self.last_price: Optional[float] = None
        self.last_classification: Optional[str] = None

        self.logger.info(
            f"Initialized tick rule classifier "
            f"(equal_price_method={equal_price_method}, first_trade_method={first_trade_method})"
        )

    def classify(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        Classify trades using the tick rule.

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

            # Sort by timestamp to ensure correct order
            df_sorted = df.sort_values("timestamp").copy()

            # Prepare output DataFrame
            result_df = self.prepare_output_dataframe(df_sorted)

            # Apply tick rule classification
            previous_price = kwargs.get("previous_price", self.last_price)
            previous_classification = kwargs.get(
                "previous_classification", self.last_classification
            )
            result_df = self._apply_tick_rule(
                result_df,
                previous_price=previous_price,
                previous_classification=previous_classification,
            )

            # Validate output
            self.validate_output_data(result_df)

            # Log classification statistics
            stats = self.get_classification_stats(result_df)
            self.logger.info(
                f"Tick rule classification completed: "
                f"{stats['total_trades']} trades, "
                f"buy_ratio={stats['buy_volume_ratio']:.3f}"
            )

            return result_df

        except Exception as e:
            if isinstance(e, ClassificationError):
                raise
            raise ClassificationError(f"Tick rule classification failed: {str(e)}")

    def _apply_tick_rule(
        self,
        df: pd.DataFrame,
        previous_price: Optional[float] = None,
        previous_classification: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Apply tick rule logic to classify trades.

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

        # Handle first trade
        first_quantity = df.iloc[0]["quantity"]
        first_price = df.iloc[0]["price"]

        if previous_price is None:
            if self.first_trade_method == "buy":
                buy_volumes[0] = first_quantity
                sell_volumes[0] = 0
                last_classification = "buy"
            elif self.first_trade_method == "sell":
                buy_volumes[0] = 0
                sell_volumes[0] = first_quantity
                last_classification = "sell"
            else:  # split
                buy_volumes[0] = first_quantity / 2
                sell_volumes[0] = first_quantity / 2
                last_classification = "split"
        else:
            if first_price > previous_price:
                buy_volumes[0] = first_quantity
                sell_volumes[0] = 0
                last_classification = "buy"
            elif first_price < previous_price:
                buy_volumes[0] = 0
                sell_volumes[0] = first_quantity
                last_classification = "sell"
            else:
                if (
                    self.equal_price_method == "previous"
                    and previous_classification in ("buy", "sell")
                ):
                    if previous_classification == "buy":
                        buy_volumes[0] = first_quantity
                        sell_volumes[0] = 0
                        last_classification = "buy"
                    else:
                        buy_volumes[0] = 0
                        sell_volumes[0] = first_quantity
                        last_classification = "sell"
                elif self.equal_price_method == "buy":
                    buy_volumes[0] = first_quantity
                    sell_volumes[0] = 0
                    last_classification = "buy"
                elif self.equal_price_method == "sell":
                    buy_volumes[0] = 0
                    sell_volumes[0] = first_quantity
                    last_classification = "sell"
                else:
                    buy_volumes[0] = first_quantity / 2
                    sell_volumes[0] = first_quantity / 2
                    last_classification = "split"

        # Process remaining trades
        for i in range(1, len(df)):
            current_price = df.iloc[i]["price"]
            previous_price = df.iloc[i - 1]["price"]
            current_quantity = df.iloc[i]["quantity"]

            if current_price > previous_price:
                # Price increased -> buy trade
                buy_volumes[i] = current_quantity
                sell_volumes[i] = 0
                last_classification = "buy"

            elif current_price < previous_price:
                # Price decreased -> sell trade
                buy_volumes[i] = 0
                sell_volumes[i] = current_quantity
                last_classification = "sell"

            else:
                # Price unchanged -> use equal_price_method
                if self.equal_price_method == "split":
                    buy_volumes[i] = current_quantity / 2
                    sell_volumes[i] = current_quantity / 2
                    last_classification = "split"

                elif self.equal_price_method == "previous":
                    if last_classification == "buy":
                        buy_volumes[i] = current_quantity
                        sell_volumes[i] = 0
                    elif last_classification == "sell":
                        buy_volumes[i] = 0
                        sell_volumes[i] = current_quantity
                    else:  # last was split
                        buy_volumes[i] = current_quantity / 2
                        sell_volumes[i] = current_quantity / 2
                        last_classification = "split"

                elif self.equal_price_method == "buy":
                    buy_volumes[i] = current_quantity
                    sell_volumes[i] = 0
                    last_classification = "buy"

                elif self.equal_price_method == "sell":
                    buy_volumes[i] = 0
                    sell_volumes[i] = current_quantity
                    last_classification = "sell"

        self.last_price = df.iloc[-1]["price"]
        self.last_classification = last_classification

        # Assign volumes to DataFrame
        df["buy_volume"] = buy_volumes
        df["sell_volume"] = sell_volumes

        return df

    def reset(self):
        """Reset classifier state, including last trade info."""
        super().reset()
        self.last_price = None
        self.last_classification = None

    def classify_with_price_series(
        self, prices: pd.Series, quantities: pd.Series
    ) -> pd.DataFrame:
        """
        Classify trades using price and quantity series.

        Args:
            prices: Series of trade prices
            quantities: Series of trade quantities

        Returns:
            pd.DataFrame: DataFrame with classification results
        """
        if len(prices) != len(quantities):
            raise ClassificationError("prices and quantities must have the same length")

        # Create DataFrame
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range(
                    start="2000-01-01", periods=len(prices), freq="1s"
                ),
                "price": prices,
                "quantity": quantities,
            }
        )

        return self.classify(df)

    def get_price_change_stats(self, df: pd.DataFrame) -> dict:
        """
        Get statistics about price changes in the data.

        Args:
            df: DataFrame with price data

        Returns:
            dict: Price change statistics
        """
        if len(df) < 2:
            return {"error": "Need at least 2 trades for price change analysis"}

        df_sorted = df.sort_values("timestamp")
        price_changes = df_sorted["price"].diff().dropna()

        up_ticks = (price_changes > 0).sum()
        down_ticks = (price_changes < 0).sum()
        zero_ticks = (price_changes == 0).sum()
        total_ticks = len(price_changes)

        return {
            "total_price_changes": total_ticks,
            "up_ticks": up_ticks,
            "down_ticks": down_ticks,
            "zero_ticks": zero_ticks,
            "up_tick_ratio": up_ticks / total_ticks if total_ticks > 0 else 0,
            "down_tick_ratio": down_ticks / total_ticks if total_ticks > 0 else 0,
            "zero_tick_ratio": zero_ticks / total_ticks if total_ticks > 0 else 0,
            "mean_price_change": price_changes.mean(),
            "std_price_change": price_changes.std(),
            "min_price_change": price_changes.min(),
            "max_price_change": price_changes.max(),
        }
