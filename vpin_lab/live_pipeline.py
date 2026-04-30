#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Live VPIN analysis pipeline for VPIN Lab

This module provides a pipeline for real-time VPIN analysis using live trading data
from cryptocurrency exchanges via CCXT.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, List, Callable, Deque, Tuple
from collections import deque
import logging
import threading

from .config import VPINConfig
from .data_sources.ccxt_connector import CCXTConnector
from .core.preprocessor import DataPreprocessor
from .core.trade_classifier.base_classifier import BaseTradeClassifier
from .core.trade_classifier.tick_rule import TickRuleClassifier
from .core.trade_classifier.bulk_volume_classification import BVCClassifier
from .core.trade_classifier.direct_side import DirectSideClassifier
from .core.vpin_calculator import VPINCalculator
from .core.volatility import EWMAVolatility, RollingStdVolatility
from .data_sources.models import BucketData, VPINData
from .exceptions import (
    CalculationError,
    ClassificationError,
    ConfigError,
    DataSourceError,
    DataValidationError,
    PipelineError,
    PreprocessingError,
)


class LiveVPINPipeline:
    """
    Live VPIN analysis pipeline for real-time trading data.

    This pipeline processes live trading data streams and calculates VPIN
    in real-time, providing callbacks for new VPIN values and alerts.
    """

    def __init__(
        self,
        config: Optional[VPINConfig] = None,
        ccxt_connector: Optional[CCXTConnector] = None,
        trade_classifier: Optional[BaseTradeClassifier] = None,
        vpin_callback: Optional[Callable[[VPINData], None]] = None,
        alert_callback: Optional[Callable[[VPINData, str], None]] = None,
        **kwargs,
    ):
        """
        Initialize live VPIN pipeline.

        Args:
            config: VPIN configuration
            ccxt_connector: CCXT connector for live data
            trade_classifier: Trade classifier
            vpin_callback: Callback for new VPIN values
            alert_callback: Callback for VPIN alerts
            **kwargs: Additional configuration
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize configuration
        self.config = config or VPINConfig()
        if kwargs:
            self.config.update(**kwargs)

        # Initialize components
        self.ccxt_connector = ccxt_connector
        self.trade_classifier = trade_classifier
        self.vpin_callback = vpin_callback
        self.alert_callback = alert_callback

        # Initialize processing components
        self._initialize_components()

        # Live data buffers
        # trade_buffer stores individual trade dicts (not DataFrames) to properly bound memory
        self.trade_buffer: Deque[Dict] = deque(
            maxlen=10000
        )  # Keep last 10k individual trades
        self.bucket_buffer: Deque[BucketData] = deque(
            maxlen=1000
        )  # Keep last 1k buckets
        self.vpin_buffer: Deque[VPINData] = deque(
            maxlen=500
        )  # Keep last 500 VPIN values

        # Total counters (monotonic)
        self.total_trades_processed = 0
        self.total_buckets_created = 0
        self.total_vpin_calculations = 0

        # Current bucket state
        self.current_bucket_trades = []
        self.current_bucket_volume = 0.0
        self.current_bucket_buy_volume = 0.0
        self.current_bucket_sell_volume = 0.0
        self.bucket_counter = 0

        # Tick-rule continuity state
        self._last_trade_price: Optional[float] = None
        self._last_trade_classification: Optional[str] = None

        # Pipeline state
        self.is_running = False
        self.symbol = None
        self.start_time = None

        # Threading
        self.lock = threading.Lock()

        # Alert thresholds
        self.alert_thresholds = {
            "high_vpin": 0.7,
            "very_high_vpin": 0.9,
            "low_vpin": 0.1,
        }

        self.logger.info("Initialized live VPIN pipeline")

    def _initialize_components(self):
        """Initialize processing components."""
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor(
            remove_duplicates=True, sort_by_timestamp=True, handle_missing="drop"
        )

        # Initialize trade classifier if not provided
        if self.trade_classifier is None:
            self.trade_classifier = self._create_trade_classifier()

        # Initialize VPIN calculator
        self.vpin_calculator = VPINCalculator(
            window_length=self.config.window_length,
            bucket_volume_size=self.config.bucket_volume_size,
            calculate_cdf=False,
            vpin_method=self.config.vpin_method,
        )

    def _create_trade_classifier(self) -> BaseTradeClassifier:
        """Create trade classifier based on configuration."""
        classifier_type = self.config.classifier_type.lower()

        if classifier_type == "tick_rule":
            return TickRuleClassifier()
        elif classifier_type == "bvc":
            if self.config.bvc_volatility_estimator == "ewma":
                vol_estimator = EWMAVolatility(
                    decay=self.config.bvc_volatility_decay,
                    value_type=self.config.volatility_value_type,
                )
            else:
                vol_estimator = RollingStdVolatility(
                    window=self.config.bvc_volatility_window,
                    value_type=self.config.volatility_value_type,
                )
            return BVCClassifier(volatility_estimator=vol_estimator)
        elif classifier_type == "direct_side":
            return DirectSideClassifier()
        else:
            raise ConfigError(f"Unknown classifier type: {classifier_type}")

    def start(self, symbol: str, **kwargs):
        """
        Start live VPIN analysis.

        Args:
            symbol: Trading symbol to analyze
            **kwargs: Additional parameters for streaming
        """
        if self.is_running:
            raise PipelineError("Pipeline is already running")

        if self.ccxt_connector is None:
            raise PipelineError("No CCXT connector provided")

        try:
            self.symbol = symbol
            self.start_time = datetime.utcnow()

            # Connect to exchange if not already connected
            if not self.ccxt_connector.is_connected:
                self.ccxt_connector.connect()

            # Validate symbol
            if not self.ccxt_connector.validate_symbol(symbol):
                available = self.ccxt_connector.get_available_symbols()[:10]
                raise PipelineError(
                    f"Symbol '{symbol}' not available. "
                    f"Available symbols include: {available}..."
                )

            # Start live streaming
            self.ccxt_connector.start_live_stream(
                symbol=symbol, callback=self._process_new_trades, **kwargs
            )

            self.is_running = True
            self.logger.info(f"Started live VPIN analysis for {symbol}")

        except (DataSourceError, PipelineError, ValueError, TypeError) as e:
            raise PipelineError(f"Failed to start live pipeline: {str(e)}") from e

    def stop(self):
        """Stop live VPIN analysis."""
        if not self.is_running:
            return

        try:
            # Stop streaming
            if self.ccxt_connector:
                self.ccxt_connector.stop_live_stream()

            self.is_running = False
            self.logger.info("Stopped live VPIN analysis")

        except (RuntimeError, ValueError) as e:
            self.logger.error(f"Error stopping live pipeline: {e}")

    def _process_new_trades(self, new_trades_df: pd.DataFrame):
        """
        Process new trades from the live stream.

        Args:
            new_trades_df: DataFrame with new trades
        """
        try:
            if new_trades_df.empty:
                return

            # Preprocess trades
            processed_trades = self.preprocessor.preprocess(new_trades_df)
            if processed_trades.empty:
                return

            # Classify trades (carry tick-rule state across batches if available)
            classifier = self.trade_classifier
            if classifier is None:
                raise PipelineError("Trade classifier is not initialized")

            if (
                isinstance(classifier, TickRuleClassifier)
                and self._last_trade_price is not None
            ):
                classified_trades = classifier.classify(
                    processed_trades,
                    previous_price=self._last_trade_price,
                    previous_classification=self._last_trade_classification,
                )
            else:
                classified_trades = classifier.classify(processed_trades)

            if classified_trades.empty:
                return

            vpin_events: List[VPINData] = []
            alert_events: List[tuple] = []

            with self.lock:
                # Process each trade for bucketing and add to buffer as individual dicts
                for trade_row in classified_trades.itertuples(index=False):
                    trade = trade_row._asdict()
                    self.trade_buffer.append(trade)
                    self.total_trades_processed += 1
                    for vpin_data, alerts in self._process_single_trade(trade):
                        if vpin_data is not None:
                            vpin_events.append(vpin_data)
                            for alert_type in alerts:
                                alert_events.append((vpin_data, alert_type))

                last_trade = classified_trades.iloc[-1].to_dict()
                self._last_trade_price = float(last_trade["price"])
                self._last_trade_classification = self._infer_trade_classification(
                    last_trade
                )

            # Emit callbacks outside the lock
            if self.vpin_callback:
                for vpin_data in vpin_events:
                    self.vpin_callback(vpin_data)

            if self.alert_callback:
                for vpin_data, alert_type in alert_events:
                    self.alert_callback(vpin_data, alert_type)

        except (
            PreprocessingError,
            ClassificationError,
            DataValidationError,
            ValueError,
            TypeError,
            KeyError,
        ) as e:
            self.logger.error(f"Error processing new trades: {e}")

    @staticmethod
    def _infer_trade_classification(trade: Dict[str, Any]) -> str:
        """Infer buy/sell classification from classified trade volumes."""
        buy_volume = float(trade.get("buy_volume") or 0.0)
        sell_volume = float(trade.get("sell_volume") or 0.0)
        if buy_volume > sell_volume:
            return "buy"
        if sell_volume > buy_volume:
            return "sell"
        return "split"

    def _process_single_trade(
        self, trade: Dict[str, Any]
    ) -> List[Tuple[Optional[VPINData], List[str]]]:
        """
        Process a single trade for bucketing and VPIN calculation.

        Args:
            trade: Single trade data
        """
        trade_volume = float(trade["quantity"])
        trade_buy_volume = float(trade["buy_volume"])
        _trade_sell_volume = float(trade["sell_volume"])  # noqa: F841 – retained for symmetry; buy_ratio drives allocation

        if trade_volume <= 0:
            return []

        buy_ratio = trade_buy_volume / trade_volume if trade_volume > 0 else 0.0
        remaining_volume = trade_volume

        events: List[Tuple[Optional[VPINData], List[str]]] = []

        # Split oversized trades across bucket boundaries so bucket volumes stay
        # consistent with configured bucket size in live mode.
        while remaining_volume > 0:
            bucket_remaining = self.config.bucket_volume_size - self.current_bucket_volume
            if bucket_remaining <= 0:
                vpin_data, alerts = self._complete_current_bucket()
                if vpin_data is not None:
                    events.append((vpin_data, alerts))
                continue

            alloc_volume = min(remaining_volume, bucket_remaining)
            alloc_buy_volume = alloc_volume * buy_ratio
            alloc_sell_volume = alloc_volume - alloc_buy_volume

            partial_trade = dict(trade)
            partial_trade["quantity"] = alloc_volume
            partial_trade["buy_volume"] = alloc_buy_volume
            partial_trade["sell_volume"] = alloc_sell_volume

            self.current_bucket_trades.append(partial_trade)
            self.current_bucket_volume += alloc_volume
            self.current_bucket_buy_volume += alloc_buy_volume
            self.current_bucket_sell_volume += alloc_sell_volume
            remaining_volume -= alloc_volume

            if self.current_bucket_volume >= self.config.bucket_volume_size:
                vpin_data, alerts = self._complete_current_bucket()
                if vpin_data is not None:
                    events.append((vpin_data, alerts))

        return events

    def _complete_current_bucket(self):
        """Complete the current bucket and calculate VPIN if possible."""
        if not self.current_bucket_trades:
            return None, []

        try:
            # Create bucket
            bucket = BucketData(
                bucket_id=self.bucket_counter,
                start_time=self.current_bucket_trades[0]["timestamp"],
                end_time=self.current_bucket_trades[-1]["timestamp"],
                total_volume=self.current_bucket_volume,
                buy_volume=self.current_bucket_buy_volume,
                sell_volume=self.current_bucket_sell_volume,
                trade_count=len(self.current_bucket_trades),
                vwap=self._calculate_vwap(),
            )

            # Add to bucket buffer
            self.bucket_buffer.append(bucket)
            self.bucket_counter += 1
            self.total_buckets_created += 1

            # Calculate VPIN if we have enough buckets
            vpin_data = None
            alert_types: List[str] = []
            if len(self.bucket_buffer) >= self.config.window_length:
                vpin_data = self._calculate_and_store_vpin()
                if vpin_data is not None:
                    alert_types = self._check_alerts(vpin_data)

            # Reset current bucket
            self._reset_current_bucket()

            return vpin_data, alert_types

        except (CalculationError, ValueError, TypeError, KeyError) as e:
            self.logger.error(f"Error completing bucket: {e}")
            return None, []

    def _calculate_vwap(self) -> float:
        """Calculate volume-weighted average price for current bucket."""
        if not self.current_bucket_trades:
            return 0.0

        total_value = sum(
            trade["price"] * trade["quantity"] for trade in self.current_bucket_trades
        )

        return float(
            total_value / self.current_bucket_volume
            if self.current_bucket_volume > 0
            else 0.0
        )

    def _reset_current_bucket(self):
        """Reset current bucket state."""
        self.current_bucket_trades = []
        self.current_bucket_volume = 0.0
        self.current_bucket_buy_volume = 0.0
        self.current_bucket_sell_volume = 0.0

    def _calculate_and_store_vpin(self) -> Optional[VPINData]:
        """Calculate VPIN and store in buffers."""
        try:
            # Get recent buckets for VPIN calculation
            recent_buckets = list(self.bucket_buffer)[-self.config.window_length :]

            # Calculate VPIN
            vpin_results = self.vpin_calculator.calculate_vpin(recent_buckets)

            if vpin_results:
                latest_vpin = vpin_results[-1]

                # Add to VPIN buffer
                self.vpin_buffer.append(latest_vpin)
                self.total_vpin_calculations += 1
                latest_vpin.vpin_cdf = self._calculate_live_cdf(latest_vpin.vpin)

                self.logger.debug(f"New VPIN: {latest_vpin.vpin:.4f}")
                return latest_vpin

        except (CalculationError, ValueError, TypeError) as e:
            self.logger.error(f"Error calculating VPIN: {e}")

        return None

    def _calculate_live_cdf(self, latest_value: float) -> Optional[float]:
        """Calculate VPIN CDF using recent history."""
        if not self.vpin_buffer:
            return None
        values = [v.vpin for v in self.vpin_buffer]
        count_less = sum(v < latest_value for v in values)
        count_equal = sum(v == latest_value for v in values)
        rank = (count_less + 0.5 * count_equal) / len(values)
        return float(rank)

    def _check_alerts(self, vpin_data: VPINData) -> List[str]:
        """Check for VPIN alerts and return alert types."""
        vpin_value = vpin_data.vpin
        alerts: List[str] = []

        try:
            if vpin_value >= self.alert_thresholds["very_high_vpin"]:
                alerts.append("VERY_HIGH_VPIN")
            elif vpin_value >= self.alert_thresholds["high_vpin"]:
                alerts.append("HIGH_VPIN")
            elif vpin_value <= self.alert_thresholds["low_vpin"]:
                alerts.append("LOW_VPIN")
        except (TypeError, ValueError, KeyError) as e:
            self.logger.error(f"Error checking alerts: {e}")

        return alerts

    def get_current_stats(self) -> Dict[str, Any]:
        """Get current pipeline statistics."""
        with self.lock:
            stats = {
                "is_running": self.is_running,
                "symbol": self.symbol,
                "start_time": self.start_time,
                "runtime_seconds": (datetime.utcnow() - self.start_time).total_seconds()
                if self.start_time
                else 0,
                "total_trades_processed": self.total_trades_processed,
                "total_buckets_created": self.total_buckets_created,
                "total_vpin_calculations": self.total_vpin_calculations,
                "trade_buffer_len": len(self.trade_buffer),
                "bucket_buffer_len": len(self.bucket_buffer),
                "vpin_buffer_len": len(self.vpin_buffer),
                "current_bucket_volume": self.current_bucket_volume,
                "current_bucket_progress": self.current_bucket_volume
                / self.config.bucket_volume_size,
                "latest_vpin": self.vpin_buffer[-1].vpin if self.vpin_buffer else None,
                "mean_vpin": np.mean([v.vpin for v in self.vpin_buffer])
                if self.vpin_buffer
                else None,
                "alert_thresholds": self.alert_thresholds,
            }

            return stats

    def set_alert_thresholds(self, **thresholds):
        """Update alert thresholds."""
        self.alert_thresholds.update(thresholds)
        self.logger.info(f"Updated alert thresholds: {self.alert_thresholds}")

    def get_recent_vpin_values(self, n: int = 100) -> List[VPINData]:
        """Get recent VPIN values."""
        with self.lock:
            return list(self.vpin_buffer)[-n:]

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
