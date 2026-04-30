#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Position Tracker for VPIN Lab execution layer

This module provides the PositionTracker class for managing portfolio
state, tracking positions across symbols, and calculating P&L.
"""

import logging
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any, Callable

from .models import Position, OrderSide, Order, Fill


class PositionTracker:
    """
    Tracks positions across symbols for portfolio state management.
    
    Provides position opening, closing, averaging, and P&L tracking.
    Integrates with OrderManager for order fill updates.
    
    Example usage:
        tracker = PositionTracker()
        
        # Open a position
        position = tracker.open_position(
            symbol="BTCUSDT",
            side=OrderSide.BUY,
            quantity=1.0,
            price=50000.0
        )
        
        # Update market price
        tracker.update_price("BTCUSDT", 51000.0)
        
        # Get portfolio summary
        summary = tracker.get_portfolio_summary()
        print(f"Total P&L: ${summary['total_pnl']:,.2f}")
    """
    
    def __init__(
        self,
        on_position_update: Optional[Callable[[Position], None]] = None,
        on_position_closed: Optional[Callable[[Position, float], None]] = None,
    ):
        """
        Initialize Position Tracker.
        
        Args:
            on_position_update: Callback when position is updated
            on_position_closed: Callback when position is closed (position, final_pnl)
        """
        self.on_position_update = on_position_update
        self.on_position_closed = on_position_closed
        
        # Position storage
        self._positions: Dict[str, Position] = {}  # symbol -> Position (active only)
        self._closed_positions: List[Position] = []  # History of closed positions
        
        # Price tracking
        self._current_prices: Dict[str, float] = {}  # symbol -> current price
        
        self.logger = logging.getLogger("vpin_lab.execution.PositionTracker")
        self.logger.info("PositionTracker initialized")
    
    def open_position(
        self,
        symbol: str,
        side: OrderSide,
        quantity: float,
        price: float,
        order_id: Optional[str] = None,
        fee: float = 0.0,
        timestamp: Optional[datetime] = None,
        **metadata
    ) -> Position:
        """
        Open a new position or add to existing.
        
        If a position already exists for the symbol:
        - Same side: add to position (average in)
        - Opposite side: reduce or flip position
        
        Args:
            symbol: Trading symbol
            side: Buy (long) or sell (short)
            quantity: Position quantity
            price: Entry price
            order_id: Related order ID
            fee: Transaction fee
            **metadata: Additional metadata
            
        Returns:
            Position object (new or updated)
        """
        symbol = symbol.upper().replace('/', '')
        
        existing = self._positions.get(symbol)
        
        if existing and existing.is_open:
            if existing.side == side:
                # Same side - add to position
                existing.add_to_position(quantity, price, order_id, fee, timestamp=timestamp)
                self.logger.info(
                    f"Added to {symbol} position: +{quantity} @ {price}"
                )
            else:
                # Opposite side - reduce position
                self._reduce_or_flip(existing, quantity, price, order_id, fee, timestamp)
            
            position = existing
        else:
            # Create new position
            opened_at = timestamp or datetime.now(timezone.utc)
            position = Position(
                symbol=symbol,
                side=side,
                quantity=quantity,
                entry_price=price,
                current_price=price,
                total_fees=fee,
                opened_at=opened_at,
                updated_at=opened_at,
                metadata=metadata
            )
            
            if order_id:
                position.order_ids.append(order_id)
            
            self._positions[symbol] = position
            self.logger.info(
                f"Opened {side.value} position: {symbol} {quantity} @ {price}"
            )
        
        # Update current price
        self._current_prices[symbol] = price
        
        if self.on_position_update:
            self.on_position_update(position)
        
        return position
    
    def close_position(
        self,
        symbol: str,
        price: float,
        quantity: Optional[float] = None,
        order_id: Optional[str] = None,
        fee: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> Optional[float]:
        """
        Close or reduce a position.
        
        Args:
            symbol: Trading symbol
            price: Exit price
            quantity: Quantity to close (None = close all)
            order_id: Related order ID
            fee: Transaction fee
            
        Returns:
            Realized P&L or None if no position
        """
        symbol = symbol.upper().replace('/', '')
        
        position = self._positions.get(symbol)
        
        if not position or not position.is_open:
            self.logger.warning(f"No open position for {symbol}")
            return None
        
        close_qty = quantity if quantity else position.quantity
        close_qty = min(close_qty, position.quantity)
        
        pnl = position.reduce_position(close_qty, price, order_id, fee, timestamp=timestamp)
        
        self.logger.info(
            f"Reduced {symbol} position: -{close_qty} @ {price}, P&L: {pnl:.2f}"
        )
        
        # Update current price
        self._current_prices[symbol] = price
        
        # Handle fully closed position
        if not position.is_open:
            del self._positions[symbol]
            self._closed_positions.append(position)
            
            if self.on_position_closed:
                self.on_position_closed(position, position.realized_pnl)
            
            self.logger.info(
                f"Position closed: {symbol}, Total P&L: {position.realized_pnl:.2f}"
            )
        elif self.on_position_update:
            self.on_position_update(position)
        
        return pnl
    
    def _reduce_or_flip(
        self,
        position: Position,
        quantity: float,
        price: float,
        order_id: Optional[str],
        fee: float,
        timestamp: Optional[datetime]
    ) -> None:
        """
        Reduce position or flip to opposite side.
        
        Args:
            position: Existing position
            quantity: Quantity of opposite trade
            price: Trade price
            order_id: Related order ID
            fee: Transaction fee
        """
        if quantity <= 0:
            return

        close_qty = min(quantity, position.quantity)
        remaining_qty = quantity - close_qty
        close_fee = fee * (close_qty / quantity)

        if quantity >= position.quantity:
            # Close existing and open opposite
            self.close_position(
                position.symbol,
                price,
                quantity=close_qty,
                order_id=order_id,
                fee=close_fee,
                timestamp=timestamp,
            )
            
            if remaining_qty > 0:
                # Flip to opposite side
                new_side = OrderSide.SELL if position.side == OrderSide.BUY else OrderSide.BUY
                open_fee = fee - close_fee
                self.open_position(
                    position.symbol,
                    new_side,
                    remaining_qty,
                    price,
                    order_id,
                    fee=open_fee,
                    timestamp=timestamp
                )
        else:
            # Just reduce
            self.close_position(
                position.symbol,
                price,
                quantity=quantity,
                order_id=order_id,
                fee=fee,
                timestamp=timestamp,
            )
    
    def update_price(self, symbol: str, price: float) -> Optional[float]:
        """
        Update market price and recalculate unrealized P&L.
        
        Args:
            symbol: Trading symbol
            price: Current market price
            
        Returns:
            New unrealized P&L or None if no position
        """
        symbol = symbol.upper().replace('/', '')
        self._current_prices[symbol] = price
        
        position = self._positions.get(symbol)
        
        if position and position.is_open:
            position.update_price(price)
            return position.unrealized_pnl
        
        return None
    
    def update_prices(self, prices: Dict[str, float]) -> Dict[str, float]:
        """
        Update prices for multiple symbols.
        
        Args:
            prices: Dictionary of symbol -> price
            
        Returns:
            Dictionary of symbol -> unrealized P&L
        """
        pnls = {}
        for symbol, price in prices.items():
            pnl = self.update_price(symbol, price)
            if pnl is not None:
                pnls[symbol] = pnl
        return pnls
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """
        Get position for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Position or None
        """
        symbol = symbol.upper().replace('/', '')
        return self._positions.get(symbol)
    
    def get_all_positions(self) -> List[Position]:
        """
        Get all open positions.
        
        Returns:
            List of open positions
        """
        return list(self._positions.values())
    
    def get_closed_positions(self) -> List[Position]:
        """
        Get all closed positions.
        
        Returns:
            List of closed positions
        """
        return self._closed_positions.copy()
    
    def get_exposure(self, symbol: Optional[str] = None) -> Dict[str, float]:
        """
        Get exposure (notional value) by symbol.
        
        Args:
            symbol: Optional symbol filter
            
        Returns:
            Dictionary of symbol -> notional exposure
        """
        if symbol:
            symbol = symbol.upper().replace('/', '')
            pos = self._positions.get(symbol)
            if pos:
                return {symbol: pos.notional_value}
            return {}
        
        return {
            s: p.notional_value 
            for s, p in self._positions.items()
        }
    
    def get_total_exposure(self) -> float:
        """
        Get total portfolio exposure.
        
        Returns:
            Total notional exposure
        """
        return sum(p.notional_value for p in self._positions.values())
    
    def get_portfolio_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive portfolio summary.
        
        Returns:
            Dictionary with portfolio metrics
        """
        positions = list(self._positions.values())
        
        # Calculate aggregates
        total_unrealized = sum(p.unrealized_pnl for p in positions)
        total_realized = sum(p.realized_pnl for p in positions)
        total_realized += sum(p.realized_pnl for p in self._closed_positions)
        total_fees = sum(p.total_fees for p in positions)
        total_fees += sum(p.total_fees for p in self._closed_positions)
        
        long_exposure = sum(
            p.notional_value for p in positions 
            if p.is_long
        )
        short_exposure = sum(
            p.notional_value for p in positions 
            if p.is_short
        )
        
        return {
            'open_positions': len(positions),
            'closed_positions': len(self._closed_positions),
            'total_positions': len(positions) + len(self._closed_positions),
            
            # P&L
            'unrealized_pnl': total_unrealized,
            'realized_pnl': total_realized,
            'total_pnl': total_unrealized + total_realized,
            'total_fees': total_fees,
            'net_pnl': total_unrealized + total_realized - total_fees,
            
            # Exposure
            'long_exposure': long_exposure,
            'short_exposure': short_exposure,
            'net_exposure': long_exposure - short_exposure,
            'gross_exposure': long_exposure + short_exposure,
            
            # Positions by symbol
            'positions': {
                p.symbol: {
                    'side': p.side.value,
                    'quantity': p.quantity,
                    'entry_price': p.entry_price,
                    'current_price': p.current_price,
                    'unrealized_pnl': p.unrealized_pnl,
                    'unrealized_pnl_pct': p.unrealized_pnl_percent,
                }
                for p in positions
            }
        }
    
    def on_order_fill(self, order: Order, fill: Fill) -> None:
        """
        Handle order fill event from OrderManager.
        
        Args:
            order: Filled order
            fill: Fill details
        """
        if order.is_buy:
            self.open_position(
                symbol=order.symbol,
                side=OrderSide.BUY,
                quantity=fill.quantity,
                price=fill.price,
                order_id=order.order_id,
                fee=fill.fee
            )
        else:
            # Sell order - could be closing long or opening short
            pos = self.get_position(order.symbol)
            
            if pos and pos.is_long:
                # Closing/reducing long position
                self.close_position(
                    symbol=order.symbol,
                    price=fill.price,
                    quantity=fill.quantity,
                    order_id=order.order_id,
                    fee=fill.fee
                )
            else:
                # Opening/adding to short position
                self.open_position(
                    symbol=order.symbol,
                    side=OrderSide.SELL,
                    quantity=fill.quantity,
                    price=fill.price,
                    order_id=order.order_id,
                    fee=fill.fee
                )
    
    def close_all_positions(self, prices: Dict[str, float]) -> Dict[str, float]:
        """
        Close all open positions.
        
        Args:
            prices: Dictionary of symbol -> exit price
            
        Returns:
            Dictionary of symbol -> realized P&L
        """
        results = {}
        
        for symbol in list(self._positions.keys()):
            price = prices.get(symbol, self._current_prices.get(symbol, 0))
            pnl = self.close_position(symbol, price)
            if pnl is not None:
                results[symbol] = pnl
        
        return results
    
    def reset(self) -> None:
        """Reset all positions and history."""
        self._positions.clear()
        self._closed_positions.clear()
        self._current_prices.clear()
        self.logger.info("PositionTracker reset")
