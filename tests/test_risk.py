#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Risk Management module.

Tests for RiskManager, RiskLimits, and risk calculations.
"""

import pytest

from vpin_lab.risk import RiskManager, RiskLimits, RiskLevel
from vpin_lab.execution.position_tracker import PositionTracker
from vpin_lab.execution.models import OrderSide


class TestRiskLimits:
    """Test RiskLimits model."""

    def test_default_limits(self):
        """Test default risk limits."""
        limits = RiskLimits()

        assert limits.max_position_size_pct == 0.1
        assert limits.max_total_exposure_pct == 0.5
        assert limits.max_single_loss_pct == 0.02
        assert limits.max_daily_loss_pct == 0.05
        assert limits.max_positions == 5

    def test_custom_limits(self):
        """Test custom risk limits."""
        limits = RiskLimits(
            max_position_size_pct=0.2, max_total_exposure_pct=0.8, max_positions=10
        )

        assert limits.max_position_size_pct == 0.2
        assert limits.max_total_exposure_pct == 0.8
        assert limits.max_positions == 10


class TestRiskManager:
    """Test RiskManager class."""

    @pytest.fixture
    def tracker(self):
        """Create position tracker."""
        return PositionTracker()

    @pytest.fixture
    def risk_manager(self, tracker):
        """Create risk manager."""
        return RiskManager(
            position_tracker=tracker,
            capital=100000.0,
            limits=RiskLimits(
                max_position_size_pct=0.1, max_total_exposure_pct=0.5, max_positions=3
            ),
        )

    def test_can_open_position_allowed(self, risk_manager):
        """Test position allowed when within limits."""
        allowed, reason = risk_manager.can_open_position(
            symbol="BTCUSDT", notional_value=5000.0
        )

        assert allowed is True
        assert "allowed" in reason.lower()

    def test_can_open_position_size_exceeded(self, risk_manager):
        """Test position blocked when size exceeded."""
        # Max position size is 10% of 100k = 10k
        allowed, reason = risk_manager.can_open_position(
            symbol="BTCUSDT",
            notional_value=15000.0,  # Exceeds 10k limit
        )

        assert allowed is False
        assert "size" in reason.lower()

    def test_can_open_position_max_positions(self, risk_manager, tracker):
        """Test position blocked when max positions reached."""
        # Open 3 positions
        tracker.open_position("BTCUSDT", OrderSide.BUY, 0.1, 50000.0)
        tracker.open_position("ETHUSDT", OrderSide.BUY, 1.0, 2500.0)
        tracker.open_position("SOLUSDT", OrderSide.BUY, 10.0, 100.0)

        allowed, reason = risk_manager.can_open_position(
            symbol="AVAXUSDT", notional_value=1000.0
        )

        assert allowed is False
        assert "max positions" in reason.lower()

    def test_can_open_position_exposure_exceeded(self, risk_manager, tracker):
        """Test position blocked when total exposure exceeded."""
        # Max exposure is 50% of 100k = 50k
        # Open position worth 45k
        tracker.open_position("BTCUSDT", OrderSide.BUY, 0.9, 50000.0)

        # Try to open another 10k position (would exceed 50k)
        allowed, reason = risk_manager.can_open_position(
            symbol="ETHUSDT", notional_value=10000.0
        )

        assert allowed is False
        assert "exposure" in reason.lower()

    def test_calculate_position_size_with_stop(self, risk_manager):
        """Test position sizing with stop-loss."""
        size = risk_manager.calculate_position_size(
            symbol="BTCUSDT",
            entry_price=50000.0,
            stop_price=48000.0,  # 2000 point stop = 4% risk
        )

        # Risk per trade = 2% of 100k = 2000
        # Risk per unit = 2000
        # Calculated size = 2000 / 2000 = 1.0 BTC
        # BUT capped by max_position_size_pct = 10% of 100k / 50k = 0.2 BTC
        assert size == pytest.approx(0.2, rel=0.01)

    def test_calculate_position_size_no_stop(self, risk_manager):
        """Test position sizing without stop-loss."""
        size = risk_manager.calculate_position_size(
            symbol="BTCUSDT", entry_price=50000.0
        )

        # Without stop, uses max position size
        # Max = 10% of 100k / 50000 = 0.2 BTC
        assert size == pytest.approx(0.2, rel=0.01)

    def test_calculate_stop_loss_long(self, risk_manager):
        """Test stop-loss calculation for long position."""
        stop = risk_manager.calculate_stop_loss(entry_price=50000.0, side=OrderSide.BUY)

        # Default 2% stop
        assert stop == pytest.approx(49000.0, rel=0.01)

    def test_calculate_stop_loss_short(self, risk_manager):
        """Test stop-loss calculation for short position."""
        stop = risk_manager.calculate_stop_loss(
            entry_price=50000.0, side=OrderSide.SELL
        )

        # Default 2% stop
        assert stop == pytest.approx(51000.0, rel=0.01)

    def test_calculate_take_profit(self, risk_manager):
        """Test take-profit calculation."""
        tp = risk_manager.calculate_take_profit(
            entry_price=50000.0,
            side=OrderSide.BUY,
            stop_price=49000.0,
            risk_reward_ratio=2.0,
        )

        # Risk = 1000, Reward = 2000
        assert tp == pytest.approx(52000.0, rel=0.01)

    def test_get_risk_level_low(self, risk_manager):
        """Test low risk level."""
        level = risk_manager.get_risk_level()
        assert level == RiskLevel.LOW

    def test_get_risk_level_critical(self, risk_manager):
        """Test critical risk level with high daily loss."""
        # Daily loss > 90% of limit
        risk_manager._daily_pnl = -4600.0  # 4.6% of 100k

        level = risk_manager.get_risk_level()
        assert level == RiskLevel.CRITICAL

    def test_profit_day_not_blocked(self, risk_manager):
        """Test that profit days do not trigger loss limits."""
        risk_manager._daily_pnl = 10000.0  # 10% profit

        allowed, reason = risk_manager.can_open_position(
            symbol="BTCUSDT", notional_value=1000.0
        )

        assert allowed is True
        assert "loss" not in reason.lower()

    def test_update_capital(self, risk_manager):
        """Test capital update."""
        risk_manager.update_capital(110000.0)

        assert risk_manager.capital == 110000.0
        assert risk_manager._peak_capital == 110000.0
        assert risk_manager._daily_pnl == 10000.0

    def test_record_trade(self, risk_manager):
        """Test trade recording."""
        risk_manager.record_trade("BTCUSDT", 500.0, OrderSide.BUY)

        assert risk_manager._daily_pnl == 500.0
        assert risk_manager._last_trade_time is not None
        assert len(risk_manager._trade_history) == 1

    def test_get_risk_metrics(self, risk_manager):
        """Test risk metrics calculation."""
        metrics = risk_manager.get_risk_metrics()

        assert "capital" in metrics
        assert "drawdown" in metrics
        assert "risk_level" in metrics
        assert metrics["capital"] == 100000.0

    def test_reset_daily_stats(self, risk_manager):
        """Test daily stat reset."""
        risk_manager._daily_pnl = 5000.0

        risk_manager.reset_daily_stats()

        assert risk_manager._daily_pnl == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
