#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Order Manager for VPIN Lab execution layer

This module provides the OrderManager class for managing order lifecycle
through CCXT exchanges.
"""

import logging
from typing import Optional, List, Dict, Any, Callable
from collections import defaultdict

from .models import Order, OrderSide, OrderType, OrderStatus, Fill
from ..symbols import SymbolNormalizer


class OrderManager:
    """
    Manages order lifecycle for trading operations.

    Provides order creation, submission, tracking, and cancellation.
    Can optionally integrate with CCXT for live exchange operations.

    Example usage:
        # Paper trading mode
        om = OrderManager()
        order = om.create_market_order("BTCUSDT", OrderSide.BUY, 0.1)
        om.submit_order(order)

        # Live trading mode
        om = OrderManager(ccxt_connector=connector)
        order = om.create_limit_order("ETHUSDT", OrderSide.SELL, 1.0, 2500.0)
        result = om.submit_order(order)
    """

    def __init__(
        self,
        ccxt_connector: Optional[Any] = None,
        default_commission_rate: float = 0.001,  # 0.1% default
        on_order_update: Optional[Callable[[Order], None]] = None,
        on_fill: Optional[Callable[[Order, Fill], None]] = None,
        price_provider: Optional[Callable[[Order], Optional[float]]] = None,
    ):
        """
        Initialize Order Manager.

        Args:
            ccxt_connector: Optional CCXTConnector for live trading
            default_commission_rate: Default commission rate (decimal)
            on_order_update: Callback for order status changes
            on_fill: Callback for order fills
        """
        self.ccxt_connector = ccxt_connector
        self.commission_rate = default_commission_rate
        self.on_order_update = on_order_update
        self.on_fill = on_fill
        self.price_provider = price_provider
        self._symbol_normalizer = SymbolNormalizer()

        # Order storage
        self._orders: Dict[str, Order] = {}  # order_id -> Order
        self._orders_by_symbol: Dict[str, List[str]] = defaultdict(
            list
        )  # symbol -> order_ids
        self._active_orders: Dict[str, Order] = {}  # order_id -> Order (active only)

        self.logger = logging.getLogger("vpin_lab.execution.OrderManager")
        self.logger.info(
            f"OrderManager initialized. Live trading: {ccxt_connector is not None}"
        )

    def create_market_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        client_order_id: Optional[str] = None,
        **metadata,
    ) -> Order:
        """
        Create a market order.

        Args:
            symbol: Trading symbol
            side: Buy or sell
            quantity: Order quantity
            client_order_id: Optional client-defined ID
            **metadata: Additional order metadata

        Returns:
            Created Order object
        """
        order = Order(
            symbol=symbol,
            side=side,
            order_type=OrderType.MARKET,
            quantity=quantity,
            client_order_id=client_order_id,
            metadata=metadata,
        )

        self._register_order(order)
        self.logger.info(
            f"Created market order: {order.order_id[:8]} "
            f"{side.value} {quantity} {symbol}"
        )

        return order

    def create_limit_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        price: float,
        client_order_id: Optional[str] = None,
        **metadata,
    ) -> Order:
        """
        Create a limit order.

        Args:
            symbol: Trading symbol
            side: Buy or sell
            quantity: Order quantity
            price: Limit price
            client_order_id: Optional client-defined ID
            **metadata: Additional order metadata

        Returns:
            Created Order object
        """
        order = Order(
            symbol=symbol,
            side=side,
            order_type=OrderType.LIMIT,
            quantity=quantity,
            price=price,
            client_order_id=client_order_id,
            metadata=metadata,
        )

        self._register_order(order)
        self.logger.info(
            f"Created limit order: {order.order_id[:8]} "
            f"{side.value} {quantity} {symbol} @ {price}"
        )

        return order

    def create_stop_order(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        stop_price: float,
        limit_price: Optional[float] = None,
        client_order_id: Optional[str] = None,
        **metadata,
    ) -> Order:
        """
        Create a stop or stop-limit order.

        Args:
            symbol: Trading symbol
            side: Buy or sell
            quantity: Order quantity
            stop_price: Stop trigger price
            limit_price: Optional limit price (for stop-limit)
            client_order_id: Optional client-defined ID
            **metadata: Additional order metadata

        Returns:
            Created Order object
        """
        order_type = OrderType.STOP_LIMIT if limit_price else OrderType.STOP_MARKET

        order = Order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=quantity,
            price=limit_price,
            stop_price=stop_price,
            client_order_id=client_order_id,
            metadata=metadata,
        )

        self._register_order(order)
        self.logger.info(
            f"Created stop order: {order.order_id[:8]} "
            f"{side.value} {quantity} {symbol} stop @ {stop_price}"
        )

        return order

    def submit_order(
        self, order: Order, price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Submit order to exchange or simulated fill.

        Args:
            order: Order to submit

        Returns:
            Submission result dictionary
        """
        if order.status != OrderStatus.PENDING:
            return {
                "success": False,
                "error": f"Order not in PENDING status: {order.status.value}",
            }

        if self.ccxt_connector:
            return self._submit_live_order(order)
        else:
            try:
                return self._simulate_fill(order, price=price)
            except Exception as exc:
                order.mark_rejected(str(exc))
                self._active_orders.pop(order.order_id, None)
                self.logger.exception(
                    "Simulated order submission failed for %s", order.order_id
                )

                if self.on_order_update:
                    self.on_order_update(order)

                return {
                    "success": False,
                    "order_id": order.order_id,
                    "error": str(exc),
                }

    def _submit_live_order(self, order: Order) -> Dict[str, Any]:
        """
        Submit order to live exchange via CCXT.

        Args:
            order: Order to submit

        Returns:
            Submission result
        """
        try:
            exchange = self.ccxt_connector.exchange
            exchange_symbol = self._symbol_normalizer.to_exchange_format(
                order.symbol, "ccxt"
            )

            # Create order via CCXT
            if order.order_type == OrderType.MARKET:
                result = exchange.create_market_order(
                    exchange_symbol, order.side.value, order.quantity
                )
            elif order.order_type == OrderType.LIMIT:
                result = exchange.create_limit_order(
                    exchange_symbol, order.side.value, order.quantity, order.price
                )
            else:
                # For stop orders, use exchange-specific params
                params = {"stopPrice": order.stop_price}
                if order.order_type == OrderType.STOP_LIMIT:
                    result = exchange.create_order(
                        exchange_symbol,
                        "stop_limit",
                        order.side.value,
                        order.quantity,
                        order.price,
                        params,
                    )
                else:
                    result = exchange.create_order(
                        exchange_symbol,
                        "stop_market",
                        order.side.value,
                        order.quantity,
                        None,
                        params,
                    )

            # Update order with exchange response
            order.mark_submitted(exchange_order_id=result.get("id"))
            self._active_orders[order.order_id] = order

            # Handle immediate fill for market orders
            if result.get("status") == "closed":
                avg_price = float(result.get("average", result.get("price", 0)))
                filled_qty = float(result.get("filled", order.quantity))
                fee = float(result.get("fee", {}).get("cost", 0))

                fill = Fill(price=avg_price, quantity=filled_qty, fee=fee)
                order.add_fill(fill)

                if order.is_complete:
                    del self._active_orders[order.order_id]

                if self.on_fill:
                    self.on_fill(order, fill)

            if self.on_order_update:
                self.on_order_update(order)

            self.logger.info(
                f"Order submitted: {order.order_id[:8]} -> {result.get('id')}"
            )

            return {
                "success": True,
                "order_id": order.order_id,
                "exchange_order_id": result.get("id"),
                "status": result.get("status"),
            }

        except Exception as e:
            order.mark_rejected(str(e))
            self.logger.error(f"Order submission failed: {e}")

            if self.on_order_update:
                self.on_order_update(order)

            return {"success": False, "error": str(e)}

    def _simulate_fill(
        self, order: Order, price: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Simulate order fill for paper trading.

        Args:
            order: Order to fill
            price: Optional price (defaults to order price or 0 for market)

        Returns:
            Fill result
        """
        order.mark_submitted(exchange_order_id=f"SIM-{order.order_id[:8]}")
        self._active_orders[order.order_id] = order

        # Determine fill price
        if price is not None:
            fill_price = price
        elif order.price is not None:
            fill_price = order.price
        elif self.price_provider is not None:
            fill_price = self.price_provider(order)
        else:
            fill_price = None

        if fill_price is None:
            raise ValueError(
                "Simulated fills for market orders require a price. "
                "Pass price=..., provide price_provider, or use a limit order."
            )

        # Calculate commission
        fee = order.quantity * fill_price * self.commission_rate

        # Create fill
        fill = Fill(price=fill_price, quantity=order.quantity, fee=fee)

        order.add_fill(fill)

        if order.is_complete:
            del self._active_orders[order.order_id]

        if self.on_fill:
            self.on_fill(order, fill)

        if self.on_order_update:
            self.on_order_update(order)

        self.logger.info(
            f"Simulated fill: {order.order_id[:8]} @ {fill_price} "
            f"qty={order.quantity} fee={fee:.4f}"
        )

        return {
            "success": True,
            "order_id": order.order_id,
            "exchange_order_id": order.exchange_order_id,
            "filled_price": fill_price,
            "filled_quantity": order.quantity,
            "fee": fee,
        }

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """
        Cancel an active order.

        Args:
            order_id: ID of order to cancel

        Returns:
            Cancellation result
        """
        order = self._orders.get(order_id)

        if not order:
            return {"success": False, "error": "Order not found"}

        if not order.is_active:
            return {
                "success": False,
                "error": f"Order not active: {order.status.value}",
            }

        if self.ccxt_connector and order.exchange_order_id:
            try:
                exchange = self.ccxt_connector.exchange
                exchange_symbol = self._symbol_normalizer.to_exchange_format(
                    order.symbol, "ccxt"
                )
                exchange.cancel_order(order.exchange_order_id, exchange_symbol)
            except Exception as e:
                self.logger.warning(f"Exchange cancel failed: {e}")

        order.mark_cancelled()

        if order.order_id in self._active_orders:
            del self._active_orders[order.order_id]

        if self.on_order_update:
            self.on_order_update(order)

        self.logger.info(f"Order cancelled: {order_id[:8]}")

        return {"success": True, "order_id": order_id}

    def cancel_all_orders(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        """
        Cancel all active orders, optionally filtered by symbol.

        Args:
            symbol: Optional symbol filter

        Returns:
            Cancellation results
        """
        cancelled = []
        failed = []

        orders_to_cancel = list(self._active_orders.values())

        if symbol:
            symbol = symbol.upper().replace("/", "")
            orders_to_cancel = [o for o in orders_to_cancel if o.symbol == symbol]

        for order in orders_to_cancel:
            result = self.cancel_order(order.order_id)
            if result["success"]:
                cancelled.append(order.order_id)
            else:
                failed.append(order.order_id)

        return {
            "success": len(failed) == 0,
            "cancelled": cancelled,
            "failed": failed,
            "cancelled_count": len(cancelled),
        }

    def get_order(self, order_id: str) -> Optional[Order]:
        """
        Get order by ID.

        Args:
            order_id: Order ID

        Returns:
            Order or None
        """
        return self._orders.get(order_id)

    def get_orders_by_symbol(self, symbol: str) -> List[Order]:
        """
        Get all orders for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            List of orders
        """
        symbol = symbol.upper().replace("/", "")
        order_ids = self._orders_by_symbol.get(symbol, [])
        return [self._orders[oid] for oid in order_ids if oid in self._orders]

    def get_active_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """
        Get all active orders.

        Args:
            symbol: Optional symbol filter

        Returns:
            List of active orders
        """
        orders = list(self._active_orders.values())

        if symbol:
            symbol = symbol.upper().replace("/", "")
            orders = [o for o in orders if o.symbol == symbol]

        return orders

    def get_filled_orders(self, symbol: Optional[str] = None) -> List[Order]:
        """
        Get all filled orders.

        Args:
            symbol: Optional symbol filter

        Returns:
            List of filled orders
        """
        orders = [o for o in self._orders.values() if o.status == OrderStatus.FILLED]

        if symbol:
            symbol = symbol.upper().replace("/", "")
            orders = [o for o in orders if o.symbol == symbol]

        return orders

    def get_order_statistics(self) -> Dict[str, Any]:
        """
        Get order statistics.

        Returns:
            Dictionary with order statistics
        """
        all_orders = list(self._orders.values())

        status_counts = defaultdict(int)
        for order in all_orders:
            status_counts[order.status.value] += 1

        total_fees = sum(o.total_fees for o in all_orders)
        total_volume = sum(o.filled_quantity * o.average_price for o in all_orders)

        return {
            "total_orders": len(all_orders),
            "active_orders": len(self._active_orders),
            "status_counts": dict(status_counts),
            "total_fees": total_fees,
            "total_volume": total_volume,
        }

    def _register_order(self, order: Order) -> None:
        """Register order in internal tracking."""
        self._orders[order.order_id] = order
        self._orders_by_symbol[order.symbol].append(order.order_id)

    def clear_history(self) -> int:
        """
        Clear completed orders from history.

        Returns:
            Number of orders cleared
        """
        completed_ids = [
            oid for oid, order in self._orders.items() if order.is_complete
        ]

        for oid in completed_ids:
            order = self._orders.pop(oid)
            if order.symbol in self._orders_by_symbol:
                self._orders_by_symbol[order.symbol] = [
                    x for x in self._orders_by_symbol[order.symbol] if x != oid
                ]

        self.logger.info(f"Cleared {len(completed_ids)} completed orders")
        return len(completed_ids)
