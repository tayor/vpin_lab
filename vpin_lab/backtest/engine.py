#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtesting Engine for VPIN Lab

This module provides an event-driven backtesting engine for testing
trading strategies with historical VPIN data.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd

from ..strategy.base_strategy import BaseStrategy
from ..strategy.signal import Signal, SignalDirection
from ..execution.models import OrderSide, Position
from ..execution.order_manager import OrderManager
from ..execution.position_tracker import PositionTracker
from ..config import VPINConfig
from ..pipeline import VPINPipeline
from ..exceptions import PipelineError
from ..data_sources.models import VPINData, vpin_data_from_row
from ..utils.timestamps import parse_timestamp_series, normalize_datetime
from .result import BacktestResult


class BacktestEngine:
    """
    Event-driven backtesting engine for VPIN strategies.

    Simulates strategy execution with historical data, including
    order fills with slippage and commission modeling.

    Example usage:
        engine = BacktestEngine(
            strategy=VPINThresholdStrategy(),
            initial_capital=100000.0,
            commission_rate=0.001,
            slippage_rate=0.0005
        )

        result = engine.run(
            trade_data=historical_trades_df,
            symbol="BTCUSDT"
        )

        print(f"Total Return: {result.total_return_pct:.2f}%")
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        initial_capital: float = 100000.0,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        vpin_config: Optional[VPINConfig] = None,
        position_size_pct: float = 0.1,  # 10% of capital per trade
        fill_model: Optional[Any] = None,
    ):
        """
        Initialize backtest engine.

        Args:
            strategy: Strategy to test
            initial_capital: Starting capital
            commission_rate: Commission rate (decimal)
            slippage_rate: Slippage rate (decimal)
            vpin_config: VPIN calculation configuration
            position_size_pct: Position size as percentage of capital
        """
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.vpin_config = vpin_config or VPINConfig()
        self.position_size_pct = position_size_pct
        self.fill_model = fill_model

        # Initialize components
        self.order_manager = OrderManager(default_commission_rate=commission_rate)
        self.position_tracker = PositionTracker()

        # Tracking
        self._equity_curve: List[float] = []
        self._trade_records: List[Dict[str, Any]] = []
        self._current_capital: float = initial_capital
        self._current_price: float = 0.0
        self._last_event_time: Optional[datetime] = None
        self.last_vpin_df: Optional[pd.DataFrame] = None
        self.last_bucket_count: int = 0

        self.logger = logging.getLogger("vpin_lab.backtest.BacktestEngine")

    def run(
        self,
        trade_data: pd.DataFrame,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> BacktestResult:
        """
        Run backtest on historical data.

        Args:
            trade_data: Historical trade data with columns:
                       [timestamp, price, quantity, side/is_buyer_maker]
            symbol: Trading symbol
            start_date: Optional start date filter
            end_date: Optional end date filter

        Returns:
            BacktestResult with metrics and analysis
        """
        start_time = time.time()

        self.logger.info(f"Starting backtest for {symbol}")
        self._reset()

        # Filter data if needed
        df = self._prepare_data(trade_data, start_date, end_date)

        if df.empty:
            self.logger.warning("No data for backtest")
            return self._create_empty_result(symbol)

        actual_start = df["timestamp"].min()
        actual_end = df["timestamp"].max()

        # Calculate VPIN
        self.logger.info("Calculating VPIN from historical data...")
        vpin_pipeline = VPINPipeline(config=self.vpin_config)
        try:
            vpin_pipeline.run_from_dataframe(
                df, symbol=symbol, start_date=start_date, end_date=end_date
            )
            vpin_results = vpin_pipeline.get_results_dataframe()
            self.last_vpin_df = vpin_results
            self.last_bucket_count = len(vpin_pipeline.buckets or [])
        except PipelineError as exc:
            self.logger.warning(f"VPIN calculation failed: {exc}")
            self.last_vpin_df = pd.DataFrame()
            self.last_bucket_count = 0
            return self._create_empty_result(symbol)

        if vpin_results.empty:
            self.logger.warning("No VPIN results generated")
            self.last_vpin_df = pd.DataFrame()
            self.last_bucket_count = len(vpin_pipeline.buckets or [])
            return self._create_empty_result(symbol)

        # Start strategy
        self.strategy.start()

        trade_timestamps = df["timestamp"].to_list()
        trade_prices = df["price"].to_list()
        trade_index = 0

        # Process each VPIN value
        for row in vpin_results.itertuples(index=False):
            row_dict = row._asdict()
            vpin_data = self._row_to_vpin_data(row_dict)
            if vpin_data is None:
                continue
            vpin_timestamp = row_dict.get("timestamp")
            if vpin_timestamp is None:
                continue

            while (
                trade_index < len(trade_timestamps)
                and trade_timestamps[trade_index] <= vpin_timestamp
            ):
                trade_index += 1

            price_index = trade_index - 1
            if price_index < 0:
                continue

            self._current_price = float(trade_prices[price_index])
            if self._current_price <= 0:
                continue

            event_time = trade_timestamps[price_index]
            self._last_event_time = event_time

            # Update position values
            self.position_tracker.update_price(symbol, self._current_price)

            # Get strategy signal
            signal = self.strategy.on_vpin_update(vpin_data)

            # Execute signal
            if signal and signal.is_actionable:
                self._execute_signal(signal, symbol, event_time)

            # Record equity
            equity = self._calculate_equity()
            self._equity_curve.append(equity)

        # Close any remaining positions
        self._close_all_positions(symbol)

        # Stop strategy
        self.strategy.stop()

        # Calculate final capital
        self._current_capital = self._calculate_equity()

        execution_time = time.time() - start_time

        # Create result
        result = BacktestResult(
            strategy_name=self.strategy.name,
            symbol=symbol,
            start_date=actual_start,
            end_date=actual_end,
            initial_capital=self.initial_capital,
            final_capital=self._current_capital,
            trades=self._trade_records,
            equity_curve=self._equity_curve,
            commission_rate=self.commission_rate,
            slippage_rate=self.slippage_rate,
            execution_time_seconds=execution_time,
            metadata={"vpin_df": self.last_vpin_df},
        )

        # Calculate metrics
        result.calculate_metrics()

        self.logger.info(
            f"Backtest complete: {result.trade_count} trades, "
            f"Return: {result.total_return_pct:.2f}%"
        )

        return result

    def _prepare_data(
        self,
        df: pd.DataFrame,
        start_date: Optional[datetime],
        end_date: Optional[datetime],
    ) -> pd.DataFrame:
        """Prepare and filter data."""
        df = df.copy()

        # Ensure timestamp column
        if "timestamp" not in df.columns:
            raise ValueError("Data must have 'timestamp' column")

        # Convert to datetime if needed
        df["timestamp"] = parse_timestamp_series(df["timestamp"], utc=True)

        start_date = normalize_datetime(start_date)
        end_date = normalize_datetime(end_date)

        # Filter by date range
        if start_date:
            df = df[df["timestamp"] >= start_date]
        if end_date:
            df = df[df["timestamp"] <= end_date]

        return df.sort_values("timestamp").reset_index(drop=True)

    def _row_to_vpin_data(self, row: Any) -> Optional[VPINData]:
        """Convert DataFrame row to VPINData."""
        vpin_data = vpin_data_from_row(row)
        if vpin_data is None:
            return None
        return vpin_data

    def _execute_signal(
        self, signal: Signal, symbol: str, event_time: datetime
    ) -> None:
        """Execute a trading signal."""
        position = self.position_tracker.get_position(symbol)

        if signal.direction == SignalDirection.CLOSE:
            if position and position.is_open:
                self._close_position(symbol, position, event_time)

        elif signal.direction == SignalDirection.LONG:
            if position and position.is_short:
                self._close_position(symbol, position, event_time)

            if not position or not position.is_open:
                self._open_position(symbol, OrderSide.BUY, signal, event_time)

        elif signal.direction == SignalDirection.SHORT:
            if position and position.is_long:
                self._close_position(symbol, position, event_time)

            if not position or not position.is_open:
                self._open_position(symbol, OrderSide.SELL, signal, event_time)

    def _open_position(
        self, symbol: str, side: OrderSide, signal: Signal, event_time: datetime
    ) -> None:
        """Open a new position."""
        # Calculate position size
        position_value = self._current_capital * self.position_size_pct
        quantity = position_value / self._current_price

        fill_price, commission = self._resolve_fill(
            event="open",
            side=side,
            quantity=quantity,
        )

        # Open position
        self.position_tracker.open_position(
            symbol=symbol,
            side=side,
            quantity=quantity,
            price=fill_price,
            fee=commission,
            timestamp=event_time,
        )

        # Deduct from capital
        self._current_capital -= commission
        self._sync_strategy_position(symbol)

        self.logger.debug(
            f"Opened {side.value} {symbol}: {quantity:.4f} @ {fill_price:.2f}"
        )

    def _close_position(
        self, symbol: str, position: Position, event_time: datetime
    ) -> None:
        """Close an existing position."""
        position_quantity = position.quantity
        close_side = OrderSide.SELL if position.is_long else OrderSide.BUY
        fill_price, commission = self._resolve_fill(
            event="close",
            side=close_side,
            quantity=position.quantity,
        )

        # Record trade
        pnl = self.position_tracker.close_position(
            symbol=symbol, price=fill_price, fee=commission, timestamp=event_time
        )

        if pnl is not None:
            # Add realized P&L to capital
            self._current_capital += pnl - commission
            pnl_percent = (
                (fill_price - position.entry_price) / position.entry_price
            ) * 100
            if position.is_short:
                pnl_percent = (
                    (position.entry_price - fill_price) / position.entry_price
                ) * 100

            # Record trade
            self._trade_records.append(
                {
                    "entry_time": position.opened_at,
                    "exit_time": event_time,
                    "symbol": symbol,
                    "side": "long" if position.is_long else "short",
                    "entry_price": position.entry_price,
                    "exit_price": fill_price,
                    "quantity": position_quantity,
                    "pnl": pnl - position.total_fees,
                    "pnl_percent": pnl_percent,
                    "commission": position.total_fees,
                }
            )

            self.logger.debug(f"Closed {symbol}: P&L {pnl:.2f}")
            self._sync_strategy_position(symbol)

    def _close_all_positions(self, symbol: str) -> None:
        """Close all open positions."""
        position = self.position_tracker.get_position(symbol)
        if position and position.is_open:
            event_time = self._last_event_time or datetime.now(timezone.utc)
            self._close_position(symbol, position, event_time)

    def _calculate_equity(self) -> float:
        """Calculate current equity including unrealized P&L."""
        unrealized = sum(
            p.unrealized_pnl for p in self.position_tracker.get_all_positions()
        )
        return self._current_capital + unrealized

    def _reset(self) -> None:
        """Reset engine state for new backtest."""
        self._equity_curve = [self.initial_capital]
        self._trade_records = []
        self._current_capital = self.initial_capital
        self._current_price = 0.0
        self._last_event_time = None

        self.position_tracker.reset()
        self.strategy.reset()

    def _resolve_fill(
        self, event: str, side: OrderSide, quantity: float
    ) -> Tuple[float, float]:
        """Resolve fill price and fee using pluggable fill model when available."""
        if self.fill_model is not None and hasattr(self.fill_model, "compute_fill"):
            decision = self.fill_model.compute_fill(
                event=event,
                side=side,
                market_price=self._current_price,
                quantity=quantity,
                slippage_rate=self.slippage_rate,
                commission_rate=self.commission_rate,
            )
            fill_price = float(getattr(decision, "fill_price", self._current_price))
            fee = getattr(decision, "fee", None)
            if fee is None:
                fee = quantity * fill_price * self.commission_rate
            return fill_price, float(fee)

        if side == OrderSide.BUY:
            fill_price = self._current_price * (1 + self.slippage_rate)
        else:
            fill_price = self._current_price * (1 - self.slippage_rate)

        commission = quantity * fill_price * self.commission_rate
        return fill_price, commission

    def _sync_strategy_position(self, symbol: str) -> None:
        """Propagate current position state to strategies that support it."""
        position = self.position_tracker.get_position(symbol)
        state: Optional[str] = None
        if position and position.is_open:
            state = "long" if position.is_long else "short"
        self.strategy.update_position(state)

    def _create_empty_result(self, symbol: str) -> BacktestResult:
        """Create empty result for failed backtest."""
        self.last_vpin_df = pd.DataFrame()
        self.last_bucket_count = 0
        return BacktestResult(
            strategy_name=self.strategy.name,
            symbol=symbol,
            start_date=datetime.now(timezone.utc),
            end_date=datetime.now(timezone.utc),
            initial_capital=self.initial_capital,
            final_capital=self.initial_capital,
            trades=[],
            equity_curve=[self.initial_capital],
            commission_rate=self.commission_rate,
            slippage_rate=self.slippage_rate,
            metadata={"vpin_df": self.last_vpin_df},
        )
