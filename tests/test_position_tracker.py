#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for PositionTracker.

Tests for portfolio state management and P&L tracking.
"""

import pytest
from unittest.mock import Mock

from vpin_lab.execution.position_tracker import PositionTracker
from vpin_lab.execution.models import OrderSide, Order, OrderType, Fill


class TestPositionTracker:
    """Test PositionTracker class."""
    
    @pytest.fixture
    def tracker(self):
        """Create position tracker for testing."""
        return PositionTracker()
    
    def test_open_long_position(self, tracker):
        """Test opening a long position."""
        position = tracker.open_position(
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            quantity=1.0,
            price=50000.0
        )
        
        assert position.symbol == "BTCUSDT"
        assert position.is_long is True
        assert position.quantity == 1.0
        assert position.entry_price == 50000.0
        assert position.is_open is True
    
    def test_open_short_position(self, tracker):
        """Test opening a short position."""
        position = tracker.open_position(
            symbol="ETHUSDT",
            side=OrderSide.SELL,
            quantity=10.0,
            price=2500.0
        )
        
        assert position.is_short is True
        assert position.quantity == 10.0
    
    def test_add_to_position(self, tracker):
        """Test adding to existing position."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 52000.0)
        
        position = tracker.get_position("BTCUSDT")
        
        assert position.quantity == 2.0
        assert position.entry_price == pytest.approx(51000.0, rel=0.01)
    
    def test_close_position(self, tracker):
        """Test closing a position."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        
        pnl = tracker.close_position("BTCUSDT", price=52000.0)
        
        assert pnl == 2000.0
        assert tracker.get_position("BTCUSDT") is None
    
    def test_partial_close(self, tracker):
        """Test partially closing a position."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 2.0, 50000.0)
        
        pnl = tracker.close_position("BTCUSDT", price=52000.0, quantity=1.0)
        
        assert pnl == 2000.0
        
        position = tracker.get_position("BTCUSDT")
        assert position.quantity == 1.0
        assert position.realized_pnl == 2000.0
    
    def test_update_price(self, tracker):
        """Test price update and P&L recalculation."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        
        unrealized_pnl = tracker.update_price("BTCUSDT", 51000.0)
        
        assert unrealized_pnl == 1000.0
        
        position = tracker.get_position("BTCUSDT")
        assert position.current_price == 51000.0
    
    def test_update_prices_batch(self, tracker):
        """Test batch price updates."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.open_position("ETHUSDT", OrderSide.BUY, 10.0, 2500.0)
        
        pnls = tracker.update_prices({
            "BTCUSDT": 51000.0,
            "ETHUSDT": 2600.0
        })
        
        assert pnls["BTCUSDT"] == 1000.0
        assert pnls["ETHUSDT"] == 1000.0
    
    def test_get_exposure(self, tracker):
        """Test exposure calculation."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.update_price("BTCUSDT", 51000.0)
        
        exposure = tracker.get_exposure("BTCUSDT")
        
        assert exposure["BTCUSDT"] == 51000.0
    
    def test_get_total_exposure(self, tracker):
        """Test total exposure calculation."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.open_position("ETHUSDT", OrderSide.BUY, 10.0, 2500.0)
        
        total = tracker.get_total_exposure()
        
        assert total == 50000.0 + 25000.0
    
    def test_portfolio_summary(self, tracker):
        """Test portfolio summary."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.open_position("ETHUSDT", OrderSide.SELL, 10.0, 2500.0)
        
        tracker.update_price("BTCUSDT", 51000.0)
        tracker.update_price("ETHUSDT", 2400.0)
        
        summary = tracker.get_portfolio_summary()
        
        assert summary['open_positions'] == 2
        assert summary['unrealized_pnl'] == 1000.0 + 1000.0  # BTC + ETH short profit
        assert summary['long_exposure'] == 51000.0
        assert summary['short_exposure'] == 24000.0
    
    def test_on_order_fill_buy(self, tracker):
        """Test handling buy order fill."""
        order = Order(
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0
        )
        
        fill = Fill(price=50000.0, quantity=1.0, fee=5.0)
        
        tracker.on_order_fill(order, fill)
        
        position = tracker.get_position("BTCUSDT")
        assert position is not None
        assert position.quantity == 1.0
        assert position.total_fees == 5.0
    
    def test_on_order_fill_sell_close(self, tracker):
        """Test handling sell order fill that closes position."""
        # Open long first
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        
        # Sell to close
        order = Order(
            symbol="BTCUSDT",
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=1.0
        )
        
        fill = Fill(price=52000.0, quantity=1.0, fee=5.0)
        
        tracker.on_order_fill(order, fill)
        
        # Position should be closed
        assert tracker.get_position("BTCUSDT") is None
        
        # Check closed positions
        closed = tracker.get_closed_positions()
        assert len(closed) == 1
        assert closed[0].realized_pnl == 2000.0
    
    def test_close_all_positions(self, tracker):
        """Test closing all positions."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.open_position("ETHUSDT", OrderSide.BUY, 10.0, 2500.0)
        
        results = tracker.close_all_positions({
            "BTCUSDT": 51000.0,
            "ETHUSDT": 2600.0
        })
        
        assert len(results) == 2
        assert results["BTCUSDT"] == 1000.0
        assert results["ETHUSDT"] == 1000.0
        assert len(tracker.get_all_positions()) == 0
    
    def test_position_callbacks(self):
        """Test position callbacks."""
        update_callback = Mock()
        closed_callback = Mock()
        
        tracker = PositionTracker(
            on_position_update=update_callback,
            on_position_closed=closed_callback
        )
        
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        assert update_callback.called
        
        tracker.close_position("BTCUSDT", 52000.0)
        assert closed_callback.called
    
    def test_reset(self, tracker):
        """Test tracker reset."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 50000.0)
        tracker.close_position("BTCUSDT", 51000.0)
        
        tracker.reset()
        
        assert len(tracker.get_all_positions()) == 0
        assert len(tracker.get_closed_positions()) == 0

    def test_flip_allocates_fee_between_close_and_open_legs(self, tracker):
        """Flip trades should split fees proportionally across close/open legs."""
        tracker.open_position("BTCUSDT", OrderSide.BUY, 1.0, 100.0)

        tracker.open_position(
            "BTCUSDT",
            OrderSide.SELL,
            quantity=1.5,
            price=110.0,
            fee=15.0,
        )

        closed_positions = tracker.get_closed_positions()
        assert len(closed_positions) == 1
        closed = closed_positions[0]
        open_position = tracker.get_position("BTCUSDT")

        assert open_position is not None
        assert open_position.side == OrderSide.SELL
        assert open_position.quantity == pytest.approx(0.5)
        assert closed.total_fees == pytest.approx(10.0)
        assert open_position.total_fees == pytest.approx(5.0)
        assert closed.total_fees + open_position.total_fees == pytest.approx(15.0)
        assert closed.net_pnl == pytest.approx(0.0)

    def test_full_flip_preserves_trade_fee_total(self, tracker):
        """Large opposite trades should preserve exact fee totals after flip."""
        tracker.open_position("ETHUSDT", OrderSide.SELL, 2.0, 200.0)

        tracker.open_position(
            "ETHUSDT",
            OrderSide.BUY,
            quantity=5.0,
            price=180.0,
            fee=7.5,
        )

        closed_positions = tracker.get_closed_positions()
        assert len(closed_positions) == 1
        closed = closed_positions[0]
        open_position = tracker.get_position("ETHUSDT")

        assert open_position is not None
        assert open_position.side == OrderSide.BUY
        assert open_position.quantity == pytest.approx(3.0)
        assert closed.total_fees == pytest.approx(3.0)
        assert open_position.total_fees == pytest.approx(4.5)
        assert closed.total_fees + open_position.total_fees == pytest.approx(7.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
