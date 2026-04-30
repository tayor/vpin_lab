#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Order Management module.

Tests for Order, Position, Fill models and OrderManager.
"""

import pytest
from unittest.mock import Mock

from vpin_lab.execution.models import (
    Order,
    OrderSide,
    OrderType,
    OrderStatus,
    Fill,
    Position,
)
from vpin_lab.execution.order_manager import OrderManager


class TestOrderModel:
    """Test Order model."""

    def test_order_creation(self):
        """Test basic order creation."""
        order = Order(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        assert order.symbol == "BTCUSDT"
        assert order.side == OrderSide.BUY
        assert order.status == OrderStatus.PENDING
        assert order.is_active is True
        assert order.is_complete is False
        assert order.remaining_quantity == 1.0

    def test_order_symbol_normalization(self):
        """Test symbol normalization."""
        order = Order(  # type: ignore
            symbol="btc/usdt",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        assert order.symbol == "BTCUSDT"

    def test_order_add_fill(self):
        """Test adding fills to order."""
        order = Order(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        fill = Fill(price=50000.0, quantity=0.5, fee=0.5)
        order.add_fill(fill)

        assert order.filled_quantity == 0.5
        assert order.average_price == 50000.0
        assert order.status == OrderStatus.PARTIAL
        assert order.remaining_quantity == 0.5

    def test_order_complete_fill(self):
        """Test order completion on full fill."""
        order = Order(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        fill = Fill(price=50000.0, quantity=1.0, fee=0.5)
        order.add_fill(fill)

        assert order.filled_quantity == 1.0
        assert order.status == OrderStatus.FILLED
        assert order.is_complete is True
        assert order.filled_at is not None

    def test_order_mark_cancelled(self):
        """Test order cancellation."""
        order = Order(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            quantity=1.0,
            price=50000.0,
        )

        order.mark_submitted()
        assert order.status == OrderStatus.OPEN

        order.mark_cancelled()
        assert order.status == OrderStatus.CANCELLED
        assert order.cancelled_at is not None
        assert order.is_complete is True

    def test_order_to_dict(self):
        """Test order serialization."""
        order = Order(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            quantity=2.0,
            price=51000.0,
        )

        data = order.to_dict()

        assert data["symbol"] == "BTCUSDT"
        assert data["side"] == "sell"
        assert data["order_type"] == "limit"
        assert data["quantity"] == 2.0
        assert data["price"] == 51000.0


class TestFillModel:
    """Test Fill model."""

    def test_fill_creation(self):
        """Test fill creation."""
        fill = Fill(price=50000.0, quantity=0.1, fee=0.5)

        assert fill.price == 50000.0
        assert fill.quantity == 0.1
        assert fill.cost == 5000.0
        assert fill.fee == 0.5


class TestPositionModel:
    """Test Position model."""

    def test_position_creation(self):
        """Test basic position creation."""
        position = Position(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            quantity=1.0,
            entry_price=50000.0,
            current_price=50000.0,
        )

        assert position.is_long is True
        assert position.is_open is True
        assert position.unrealized_pnl == 0.0

    def test_position_long_pnl(self):
        """Test long position P&L calculation."""
        position = Position(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            quantity=1.0,
            entry_price=50000.0,
            current_price=51000.0,
        )

        assert position.unrealized_pnl == 1000.0
        assert position.unrealized_pnl_percent == pytest.approx(2.0, rel=0.01)

    def test_position_short_pnl(self):
        """Test short position P&L calculation."""
        position = Position(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.SELL,
            quantity=1.0,
            entry_price=50000.0,
            current_price=49000.0,
        )

        # Short profits when price goes down
        assert position.unrealized_pnl == 1000.0

    def test_position_add_to_position(self):
        """Test adding to existing position."""
        position = Position(  # type: ignore
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=1.0, entry_price=50000.0
        )

        position.add_to_position(quantity=1.0, price=52000.0)

        assert position.quantity == 2.0
        assert position.entry_price == pytest.approx(51000.0, rel=0.01)  # Average

    def test_position_reduce(self):
        """Test reducing position."""
        position = Position(  # type: ignore
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            quantity=2.0,
            entry_price=50000.0,
            current_price=51000.0,
        )

        pnl = position.reduce_position(quantity=1.0, price=51000.0)

        assert pnl == 1000.0
        assert position.quantity == 1.0
        assert position.realized_pnl == 1000.0

    def test_position_close(self):
        """Test closing position completely."""
        position = Position(  # type: ignore
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=1.0, entry_price=50000.0
        )

        position.reduce_position(quantity=1.0, price=52000.0)

        assert position.quantity == 0
        assert position.is_open is False
        assert position.closed_at is not None


class TestOrderManager:
    """Test OrderManager class."""

    @pytest.fixture
    def order_manager(self):
        """Create order manager for testing."""
        return OrderManager()

    def test_create_market_order(self, order_manager):
        """Test market order creation."""
        order = order_manager.create_market_order(
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=0.1
        )

        assert order.symbol == "BTCUSDT"
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.MARKET
        assert order.quantity == 0.1
        assert order.status == OrderStatus.PENDING

    def test_create_limit_order(self, order_manager):
        """Test limit order creation."""
        order = order_manager.create_limit_order(
            symbol="ETHUSDT", side=OrderSide.SELL, quantity=1.0, price=2500.0
        )

        assert order.symbol == "ETHUSDT"
        assert order.order_type == OrderType.LIMIT
        assert order.price == 2500.0

    def test_create_stop_order(self, order_manager):
        """Test stop order creation."""
        order = order_manager.create_stop_order(
            symbol="BTCUSDT", side=OrderSide.SELL, quantity=0.5, stop_price=48000.0
        )

        assert order.order_type == OrderType.STOP_MARKET
        assert order.stop_price == 48000.0

    def test_submit_order_simulation(self, order_manager):
        """Test simulated order submission."""
        order = order_manager.create_market_order(
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=0.1
        )

        result = order_manager.submit_order(order, price=50000.0)

        assert result["success"] is True
        assert order.status == OrderStatus.FILLED
        assert order.filled_quantity == 0.1

    def test_submit_order_simulation_missing_price_returns_error_contract(self):
        """Market-order simulation without price source should return failure dict."""
        manager = OrderManager()
        order = manager.create_market_order(
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=0.1
        )

        result = manager.submit_order(order)

        assert result["success"] is False
        assert "error" in result
        assert order.status == OrderStatus.REJECTED

    def test_submit_order_simulation_uses_price_provider(self):
        """Price provider should satisfy market-order simulation without explicit price."""
        manager = OrderManager(price_provider=lambda order: 50123.0)
        order = manager.create_market_order(
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=0.1
        )

        result = manager.submit_order(order)

        assert result["success"] is True
        assert result["filled_price"] == 50123.0
        assert order.status == OrderStatus.FILLED

    def test_cancel_order(self, order_manager):
        """Test order cancellation."""
        order = order_manager.create_limit_order(
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=0.1, price=50000.0
        )

        # Mark as submitted (active)
        order.mark_submitted()
        order_manager._active_orders[order.order_id] = order

        result = order_manager.cancel_order(order.order_id)

        assert result["success"] is True
        assert order.status == OrderStatus.CANCELLED

    def test_get_order(self, order_manager):
        """Test order retrieval."""
        order = order_manager.create_market_order(
            symbol="BTCUSDT", side=OrderSide.BUY, quantity=0.1
        )

        retrieved = order_manager.get_order(order.order_id)
        assert retrieved == order

    def test_get_orders_by_symbol(self, order_manager):
        """Test getting orders by symbol."""
        order_manager.create_market_order("BTCUSDT", OrderSide.BUY, 0.1)
        order_manager.create_market_order("BTCUSDT", OrderSide.SELL, 0.2)
        order_manager.create_market_order("ETHUSDT", OrderSide.BUY, 1.0)

        btc_orders = order_manager.get_orders_by_symbol("BTCUSDT")
        eth_orders = order_manager.get_orders_by_symbol("ETHUSDT")

        assert len(btc_orders) == 2
        assert len(eth_orders) == 1

    def test_cancel_all_orders(self, order_manager):
        """Test cancelling all orders."""
        order1 = order_manager.create_limit_order(
            "BTCUSDT", OrderSide.BUY, 0.1, 50000.0
        )
        order2 = order_manager.create_limit_order("ETHUSDT", OrderSide.BUY, 1.0, 2000.0)

        # Make them active
        order1.mark_submitted()
        order2.mark_submitted()
        order_manager._active_orders[order1.order_id] = order1
        order_manager._active_orders[order2.order_id] = order2

        result = order_manager.cancel_all_orders()

        assert result["cancelled_count"] == 2
        assert order1.status == OrderStatus.CANCELLED
        assert order2.status == OrderStatus.CANCELLED

    def test_order_statistics(self, order_manager):
        """Test order statistics."""
        order1 = order_manager.create_market_order("BTCUSDT", OrderSide.BUY, 0.1)
        order2 = order_manager.create_market_order("BTCUSDT", OrderSide.SELL, 0.1)

        order_manager.submit_order(order1, price=50000.0)
        order_manager.submit_order(order2, price=50010.0)

        stats = order_manager.get_order_statistics()

        assert stats["total_orders"] == 2
        assert stats["status_counts"]["filled"] == 2

    def test_order_callbacks(self):
        """Test order callbacks are called."""
        update_callback = Mock()
        fill_callback = Mock()

        order_manager = OrderManager(
            on_order_update=update_callback, on_fill=fill_callback
        )

        order = order_manager.create_market_order("BTCUSDT", OrderSide.BUY, 0.1)
        order_manager.submit_order(order, price=50000.0)

        assert update_callback.called
        assert fill_callback.called

    def test_submit_live_market_order_immediate_fill(self):
        """Live market order with closed status should create fill and callbacks."""
        exchange = Mock()
        exchange.create_market_order.return_value = {
            "id": "ex-1",
            "status": "closed",
            "average": 50010.0,
            "filled": 0.2,
            "fee": {"cost": 1.5},
        }
        connector = Mock()
        connector.exchange = exchange

        on_update = Mock()
        on_fill = Mock()
        manager = OrderManager(
            ccxt_connector=connector, on_order_update=on_update, on_fill=on_fill
        )
        order = manager.create_market_order("BTCUSDT", OrderSide.BUY, 0.2)

        result = manager.submit_order(order)

        assert result["success"] is True
        assert order.status == OrderStatus.FILLED
        assert order.exchange_order_id == "ex-1"
        assert order.order_id not in manager._active_orders
        on_update.assert_called()
        on_fill.assert_called_once()

    def test_submit_live_stop_limit_order_uses_create_order(self):
        """STOP_LIMIT orders should use exchange.create_order with stop params."""
        exchange = Mock()
        exchange.create_order.return_value = {"id": "ex-stop", "status": "open"}
        connector = Mock()
        connector.exchange = exchange
        manager = OrderManager(ccxt_connector=connector)

        order = manager.create_stop_order(
            "BTCUSDT",
            OrderSide.SELL,
            0.1,
            stop_price=49000.0,
            limit_price=48900.0,
        )
        result = manager.submit_order(order)

        assert result["success"] is True
        exchange.create_order.assert_called_once()
        args = exchange.create_order.call_args.args
        assert args[1] == "stop_limit"
        assert args[5] == {"stopPrice": 49000.0}

    def test_submit_live_order_failure_marks_rejected_and_calls_update(self):
        """Live submission exceptions should mark order rejected."""
        exchange = Mock()
        exchange.create_limit_order.side_effect = RuntimeError("exchange down")
        connector = Mock()
        connector.exchange = exchange
        on_update = Mock()
        manager = OrderManager(ccxt_connector=connector, on_order_update=on_update)

        order = manager.create_limit_order("ETHUSDT", OrderSide.BUY, 1.0, 2000.0)
        result = manager.submit_order(order)

        assert result["success"] is False
        assert "exchange down" in result["error"]
        assert order.status == OrderStatus.REJECTED
        on_update.assert_called_once()

    def test_cancel_all_orders_symbol_filter(self, order_manager):
        """Symbol filter should cancel only matching active orders."""
        btc_order = order_manager.create_limit_order(
            "BTCUSDT", OrderSide.BUY, 0.1, 50000.0
        )
        eth_order = order_manager.create_limit_order(
            "ETHUSDT", OrderSide.BUY, 1.0, 2000.0
        )
        btc_order.mark_submitted()
        eth_order.mark_submitted()
        order_manager._active_orders[btc_order.order_id] = btc_order
        order_manager._active_orders[eth_order.order_id] = eth_order

        result = order_manager.cancel_all_orders(symbol="BTC/USDT")

        assert result["success"] is True
        assert result["cancelled_count"] == 1
        assert btc_order.status == OrderStatus.CANCELLED
        assert eth_order.status == OrderStatus.OPEN

    def test_cancel_order_exchange_cancel_failure_still_cancels(self):
        """Exchange cancel errors should not block local cancellation."""
        exchange = Mock()
        exchange.cancel_order.side_effect = RuntimeError("cancel failed")
        connector = Mock()
        connector.exchange = exchange
        manager = OrderManager(ccxt_connector=connector)

        order = manager.create_limit_order("BTCUSDT", OrderSide.BUY, 0.1, 50000.0)
        order.mark_submitted(exchange_order_id="ex-1")
        manager._active_orders[order.order_id] = order

        result = manager.cancel_order(order.order_id)

        assert result["success"] is True
        assert order.status == OrderStatus.CANCELLED
        assert order.order_id not in manager._active_orders

    def test_clear_history_removes_only_completed_orders(self, order_manager):
        """clear_history should keep non-terminal orders and remove terminal ones."""
        filled = order_manager.create_market_order("BTCUSDT", OrderSide.BUY, 0.1)
        open_order = order_manager.create_limit_order("ETHUSDT", OrderSide.BUY, 1.0, 2000.0)
        cancelled = order_manager.create_limit_order(
            "SOLUSDT", OrderSide.SELL, 2.0, 100.0
        )

        order_manager.submit_order(filled, price=50000.0)
        open_order.mark_submitted()
        order_manager._active_orders[open_order.order_id] = open_order
        cancelled.mark_submitted()
        cancelled.mark_cancelled()

        cleared = order_manager.clear_history()

        assert cleared == 2
        assert open_order.order_id in order_manager._orders
        assert filled.order_id not in order_manager._orders
        assert cancelled.order_id not in order_manager._orders


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
