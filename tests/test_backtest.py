#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Backtesting module.

Tests for BacktestEngine and BacktestResult.
"""

import pytest
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

from vpin_lab.backtest.result import BacktestResult
from vpin_lab.backtest.engine import BacktestEngine
from vpin_lab.config import VPINConfig
from vpin_lab.execution.models import OrderSide
from vpin_lab.lab.simulator.fill_models import SlippageFillModel
from vpin_lab.strategy.base_strategy import BaseStrategy
from vpin_lab.strategy.signal import Signal, SignalDirection
from vpin_lab.strategy.vpin_threshold import VPINThresholdStrategy


class TestBacktestResult:
    """Test BacktestResult model."""

    def test_result_creation(self):
        """Test basic result creation."""
        result = BacktestResult(
            strategy_name="TestStrategy",
            symbol="BTCUSDT",
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
            initial_capital=100000.0,
            final_capital=110000.0,
        )

        assert result.strategy_name == "TestStrategy"
        assert result.symbol == "BTCUSDT"
        assert result.total_return == pytest.approx(0.1, rel=0.01)
        assert result.total_return_pct == pytest.approx(10.0, rel=0.01)

    def test_result_with_trades(self):
        """Test result with trade history."""
        trades = [
            {
                "entry_time": datetime(2024, 1, 1, tzinfo=timezone.utc),
                "exit_time": datetime(2024, 1, 5, tzinfo=timezone.utc),
                "symbol": "BTCUSDT",
                "side": "long",
                "entry_price": 50000.0,
                "exit_price": 52000.0,
                "quantity": 1.0,
                "pnl": 2000.0,
                "pnl_percent": 4.0,
                "commission": 10.0,
            }
        ]

        result = BacktestResult(
            strategy_name="TestStrategy",
            symbol="BTCUSDT",
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
            initial_capital=100000.0,
            final_capital=102000.0,
            trades=trades,
        )

        assert result.trade_count == 1

    def test_calculate_metrics(self):
        """Test metrics calculation."""
        trades = [
            {
                "entry_time": datetime(2024, 1, 1, tzinfo=timezone.utc),
                "exit_time": datetime(2024, 1, 5, tzinfo=timezone.utc),
                "symbol": "BTCUSDT",
                "side": "long",
                "entry_price": 50000.0,
                "exit_price": 52000.0,
                "quantity": 1.0,
                "pnl": 2000.0,
                "pnl_percent": 4.0,
            },
            {
                "entry_time": datetime(2024, 1, 6, tzinfo=timezone.utc),
                "exit_time": datetime(2024, 1, 10, tzinfo=timezone.utc),
                "symbol": "BTCUSDT",
                "side": "long",
                "entry_price": 52000.0,
                "exit_price": 51000.0,
                "quantity": 1.0,
                "pnl": -1000.0,
                "pnl_percent": -1.92,
            },
        ]

        result = BacktestResult(
            strategy_name="TestStrategy",
            symbol="BTCUSDT",
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
            initial_capital=100000.0,
            final_capital=101000.0,
            trades=trades,
        )

        metrics = result.calculate_metrics()

        assert "win_rate" in metrics
        assert "profit_factor" in metrics
        assert metrics["total_trades"] == 2

    def test_get_summary(self):
        """Test summary generation."""
        result = BacktestResult(
            strategy_name="TestStrategy",
            symbol="BTCUSDT",
            start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_date=datetime(2024, 1, 31, tzinfo=timezone.utc),
            initial_capital=100000.0,
            final_capital=110000.0,
        )

        summary = result.get_summary()

        assert summary["strategy"] == "TestStrategy"
        assert "10.00%" in summary["total_return"]


class TestBacktestEngine:
    """Test BacktestEngine class."""

    @pytest.fixture
    def sample_trade_data(self):
        """Create sample trade data."""
        np.random.seed(42)
        n_trades = 1000

        timestamps = pd.date_range(
            start="2024-01-01", periods=n_trades, freq="1min", tz="UTC"
        )

        prices = 50000 + np.cumsum(np.random.randn(n_trades) * 10)

        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "price": prices,
                "quantity": np.random.uniform(0.1, 1.0, n_trades),
                "side": np.random.choice(["buy", "sell"], n_trades),
            }
        )

    @pytest.fixture
    def strategy(self):
        """Create test strategy."""
        return VPINThresholdStrategy(
            upper_threshold=0.7, lower_threshold=0.3, mode="mean_reversion"
        )

    def test_engine_creation(self, strategy):
        """Test engine initialization."""
        engine = BacktestEngine(
            strategy=strategy, initial_capital=100000.0, commission_rate=0.001
        )

        assert engine.initial_capital == 100000.0
        assert engine.commission_rate == 0.001

    def test_reset(self, strategy):
        """Test engine reset."""
        engine = BacktestEngine(strategy=strategy)
        engine._current_capital = 50000.0
        engine._equity_curve = [100, 110, 120]

        engine._reset()

        assert engine._current_capital == engine.initial_capital
        assert len(engine._equity_curve) == 1

    def test_engine_run_with_sample_data(self, sample_trade_data, strategy):
        """Test full backtest execution with sample data."""
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=100000.0,
            commission_rate=0.001,
            slippage_rate=0.0005,
        )

        result = engine.run(trade_data=sample_trade_data, symbol="BTCUSDT")

        # Verify result structure
        assert result is not None
        assert result.strategy_name == strategy.name
        assert result.symbol == "BTCUSDT"
        assert result.initial_capital == 100000.0
        assert result.final_capital >= 0  # Capital should never be negative

        # Verify execution time is reasonable
        assert result.execution_time_seconds >= 0
        assert result.execution_time_seconds < 60  # Should not take more than a minute

        # Verify equity curve
        assert len(result.equity_curve) > 0
        assert result.equity_curve[0] == 100000.0  # Starts at initial capital

    def test_engine_run_empty_data(self, strategy):
        """Test backtest with empty data returns empty result."""
        engine = BacktestEngine(strategy=strategy)

        empty_df = pd.DataFrame(columns=["timestamp", "price", "quantity", "side"])
        result = engine.run(trade_data=empty_df, symbol="BTCUSDT")

        assert result is not None
        assert result.trade_count == 0
        assert result.final_capital == result.initial_capital

    def test_engine_run_with_date_filters(self, sample_trade_data, strategy):
        """Test backtest with date filtering."""
        engine = BacktestEngine(strategy=strategy)

        # Run with date filter
        start_date = datetime(2024, 1, 1, 0, 10, tzinfo=timezone.utc)
        end_date = datetime(2024, 1, 1, 0, 50, tzinfo=timezone.utc)

        result = engine.run(
            trade_data=sample_trade_data,
            symbol="BTCUSDT",
            start_date=start_date,
            end_date=end_date,
        )

        assert result is not None
        # Data should be filtered by date range
        if result.start_date and result.end_date:
            assert result.start_date >= start_date or result.end_date <= end_date

    def test_equity_curve_tracking(self, sample_trade_data, strategy):
        """Test that equity curve is properly tracked throughout backtest."""
        engine = BacktestEngine(strategy=strategy, initial_capital=100000.0)

        result = engine.run(trade_data=sample_trade_data, symbol="BTCUSDT")

        # Equity curve should have multiple points
        assert len(result.equity_curve) >= 1

        # All equity values should be positive
        for equity in result.equity_curve:
            assert equity > 0, "Equity should never be zero or negative"

    def test_trade_recording(self, sample_trade_data, strategy):
        """Test that trades are properly recorded."""
        engine = BacktestEngine(strategy=strategy, initial_capital=100000.0)

        result = engine.run(trade_data=sample_trade_data, symbol="BTCUSDT")

        # If there are trades, verify their structure
        for trade in result.trades:
            assert "entry_time" in trade
            assert "exit_time" in trade
            assert "symbol" in trade
            assert "side" in trade
            assert "entry_price" in trade
            assert "exit_price" in trade
            assert "quantity" in trade
            assert "pnl" in trade
            assert trade["side"] in ["long", "short"]
            assert trade["quantity"] > 0

    def test_commission_applied(self, sample_trade_data, strategy):
        """Test that commission is properly applied to trades."""
        # Run with high commission rate
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=100000.0,
            commission_rate=0.01,  # 1% commission
        )

        result = engine.run(trade_data=sample_trade_data, symbol="BTCUSDT")

        # Total commission should be tracked in trades
        total_commission = sum(t.get("commission", 0) for t in result.trades)

        # If trades occurred, some commission should have been paid
        if result.trade_count > 0:
            assert total_commission > 0

    def test_short_pnl_percent(self):
        """Test short PnL% calculation."""

        class StepStrategy(BaseStrategy):
            def __init__(self, directions):
                super().__init__(name="StepStrategy")
                self.directions = directions
                self._idx = 0

            def on_vpin_update(self, vpin_data):
                if self._idx < len(self.directions):
                    direction = self.directions[self._idx]
                    self._idx += 1
                    return self._emit_signal(Signal(direction=direction, strength=1.0))
                return None

            def on_trade(self, trade):
                return None

            def get_state(self):
                return {"index": self._idx}

            def reset(self):
                super().reset()
                self._idx = 0

        timestamps = pd.to_datetime(
            ["2024-01-01T00:00:00Z", "2024-01-01T00:01:00Z"], utc=True
        )
        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "price": [100.0, 90.0],
                "quantity": [1.0, 1.0],
                "side": ["buy", "sell"],
            }
        )
        config = VPINConfig(
            bucket_volume_size=1.0, window_length=1, classifier_type="direct_side"
        )
        strategy = StepStrategy([SignalDirection.SHORT, SignalDirection.CLOSE])
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=100.0,
            commission_rate=0.0,
            slippage_rate=0.0,
            vpin_config=config,
            position_size_pct=1.0,
        )
        result = engine.run(trade_data=df, symbol="BTCUSDT")
        assert result.trade_count == 1
        assert result.trades[0]["pnl_percent"] == pytest.approx(10.0, rel=1e-3)

    def test_commission_and_timestamps(self):
        """Test commission accounting and historical timestamps."""

        class StepStrategy(BaseStrategy):
            def __init__(self, directions):
                super().__init__(name="StepStrategy")
                self.directions = directions
                self._idx = 0

            def on_vpin_update(self, vpin_data):
                if self._idx < len(self.directions):
                    direction = self.directions[self._idx]
                    self._idx += 1
                    return self._emit_signal(Signal(direction=direction, strength=1.0))
                return None

            def on_trade(self, trade):
                return None

            def get_state(self):
                return {"index": self._idx}

            def reset(self):
                super().reset()
                self._idx = 0

        timestamps = pd.to_datetime(
            ["2024-01-01T00:00:00Z", "2024-01-01T00:01:00Z"], utc=True
        )
        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "price": [100.0, 110.0],
                "quantity": [1.0, 1.0],
                "side": ["buy", "buy"],
            }
        )
        config = VPINConfig(
            bucket_volume_size=1.0, window_length=1, classifier_type="direct_side"
        )
        strategy = StepStrategy([SignalDirection.LONG, SignalDirection.CLOSE])
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=100.0,
            commission_rate=0.01,
            slippage_rate=0.0,
            vpin_config=config,
            position_size_pct=1.0,
        )
        result = engine.run(trade_data=df, symbol="BTCUSDT")
        assert result.trade_count == 1
        trade = result.trades[0]
        assert trade["entry_time"] == timestamps[0]
        assert trade["exit_time"] == timestamps[1]
        assert trade["commission"] == pytest.approx(2.1, rel=1e-3)
        assert trade["pnl"] == pytest.approx(7.9, rel=1e-3)

    def test_strategy_position_state_updates(self):
        """Backtest engine should notify strategy on open/close transitions."""
        updates = []

        class TrackingStrategy(VPINThresholdStrategy):
            def update_position(self, position):
                updates.append(position)
                super().update_position(position)

        strategy = TrackingStrategy(cooldown_buckets=0)
        engine = BacktestEngine(strategy=strategy, slippage_rate=0.0)
        engine._current_price = 100.0
        event_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        signal = Signal(direction=SignalDirection.LONG, strength=1.0)

        engine._open_position("BTCUSDT", OrderSide.BUY, signal, event_time)
        position = engine.position_tracker.get_position("BTCUSDT")
        assert position is not None
        engine._close_position("BTCUSDT", position, event_time + timedelta(minutes=1))

        assert "long" in updates
        assert updates[-1] is None

    def test_fill_model_changes_fill_price(self):
        """Slippage fill model should alter realized entry prices."""
        event_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        signal = Signal(direction=SignalDirection.LONG, strength=1.0)

        baseline_engine = BacktestEngine(
            strategy=VPINThresholdStrategy(cooldown_buckets=0),
            slippage_rate=0.01,
        )
        baseline_engine._current_price = 100.0
        baseline_engine._open_position("BTCUSDT", OrderSide.BUY, signal, event_time)
        baseline_position = baseline_engine.position_tracker.get_position("BTCUSDT")
        assert baseline_position is not None

        model_engine = BacktestEngine(
            strategy=VPINThresholdStrategy(cooldown_buckets=0),
            slippage_rate=0.01,
            fill_model=SlippageFillModel(slippage_rate=0.05),
        )
        model_engine._current_price = 100.0
        model_engine._open_position("BTCUSDT", OrderSide.BUY, signal, event_time)
        model_position = model_engine.position_tracker.get_position("BTCUSDT")
        assert model_position is not None

        assert model_position.entry_price > baseline_position.entry_price


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
