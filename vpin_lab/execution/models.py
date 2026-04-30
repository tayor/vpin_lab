#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Order and Position models for VPIN Lab execution layer

This module defines the data models for orders, positions, and fills.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Optional, List, Dict, Any
from ..utils.pydantic_compat import BaseModel, Field, field_validator
import uuid


class OrderSide(str, Enum):
    """Side of an order."""
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    """Type of order."""
    MARKET = "market"
    LIMIT = "limit"
    STOP_MARKET = "stop_market"
    STOP_LIMIT = "stop_limit"
    TAKE_PROFIT = "take_profit"


class OrderStatus(str, Enum):
    """Status of an order."""
    PENDING = "pending"       # Not yet submitted
    OPEN = "open"             # Submitted, waiting to fill
    PARTIAL = "partial"       # Partially filled
    FILLED = "filled"         # Completely filled
    CANCELLED = "cancelled"   # Cancelled by user
    REJECTED = "rejected"     # Rejected by exchange
    EXPIRED = "expired"       # Expired (time-in-force)


class Fill(BaseModel):
    """
    Record of a partial or complete order fill.
    """
    fill_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    price: float = Field(..., ge=0, description="Fill price")
    quantity: float = Field(..., gt=0, description="Fill quantity")
    fee: float = Field(default=0.0, ge=0, description="Fee for this fill")
    fee_currency: str = Field(default="USDT", description="Fee currency")
    
    @property
    def cost(self) -> float:
        """Total cost of the fill (price * quantity)."""
        return self.price * self.quantity


class Order(BaseModel):
    """
    Trading order model with full lifecycle tracking.
    
    Tracks order from creation through submission, fill, and completion.
    """
    
    # Identifiers
    order_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_order_id: Optional[str] = Field(None, description="User-defined order ID")
    exchange_order_id: Optional[str] = Field(None, description="Exchange-assigned ID")
    
    # Core order fields
    symbol: str = Field(..., description="Trading symbol")
    side: OrderSide = Field(..., description="Buy or sell")
    order_type: OrderType = Field(..., description="Order type")
    quantity: float = Field(..., gt=0, description="Order quantity")
    price: Optional[float] = Field(None, gt=0, description="Limit price (if applicable)")
    stop_price: Optional[float] = Field(None, gt=0, description="Stop trigger price")
    
    # Status
    status: OrderStatus = Field(default=OrderStatus.PENDING)
    filled_quantity: float = Field(default=0.0, ge=0)
    average_price: float = Field(default=0.0, ge=0)
    
    # Fills
    fills: List[Fill] = Field(default_factory=list)
    
    # Timestamps
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    submitted_at: Optional[datetime] = Field(None)
    filled_at: Optional[datetime] = Field(None)
    cancelled_at: Optional[datetime] = Field(None)
    
    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    @field_validator('symbol')
    @classmethod
    def normalize_symbol(cls, v):
        """Normalize symbol format."""
        return v.upper().replace('/', '')
    
    @property
    def remaining_quantity(self) -> float:
        """Quantity not yet filled."""
        return self.quantity - self.filled_quantity
    
    @property
    def is_active(self) -> bool:
        """Check if order is active (can still be filled)."""
        return self.status in (OrderStatus.PENDING, OrderStatus.OPEN, OrderStatus.PARTIAL)
    
    @property
    def is_complete(self) -> bool:
        """Check if order is terminal state."""
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, 
                               OrderStatus.REJECTED, OrderStatus.EXPIRED)
    
    @property
    def is_buy(self) -> bool:
        """Check if this is a buy order."""
        return self.side == OrderSide.BUY
    
    @property
    def is_sell(self) -> bool:
        """Check if this is a sell order."""
        return self.side == OrderSide.SELL
    
    @property
    def total_fees(self) -> float:
        """Total fees paid for all fills."""
        return sum(fill.fee for fill in self.fills)
    
    @property
    def total_cost(self) -> float:
        """Total cost of filled quantity."""
        return sum(fill.cost for fill in self.fills)
    
    def add_fill(self, fill: Fill) -> None:
        """
        Add a fill to the order.
        
        Args:
            fill: Fill to add
        """
        self.fills.append(fill)
        self.filled_quantity += fill.quantity
        
        # Recalculate average price
        if self.filled_quantity > 0:
            self.average_price = self.total_cost / self.filled_quantity
        
        # Update status
        if self.filled_quantity >= self.quantity:
            self.status = OrderStatus.FILLED
            self.filled_at = datetime.now(timezone.utc)
        elif self.filled_quantity > 0:
            self.status = OrderStatus.PARTIAL
    
    def mark_submitted(self, exchange_order_id: Optional[str] = None) -> None:
        """Mark order as submitted to exchange."""
        self.status = OrderStatus.OPEN
        self.submitted_at = datetime.now(timezone.utc)
        if exchange_order_id:
            self.exchange_order_id = exchange_order_id
    
    def mark_cancelled(self) -> None:
        """Mark order as cancelled."""
        self.status = OrderStatus.CANCELLED
        self.cancelled_at = datetime.now(timezone.utc)
    
    def mark_rejected(self, reason: str = "") -> None:
        """Mark order as rejected."""
        self.status = OrderStatus.REJECTED
        self.metadata['rejection_reason'] = reason
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert order to dictionary."""
        return {
            'order_id': self.order_id,
            'client_order_id': self.client_order_id,
            'exchange_order_id': self.exchange_order_id,
            'symbol': self.symbol,
            'side': self.side.value,
            'order_type': self.order_type.value,
            'quantity': self.quantity,
            'price': self.price,
            'stop_price': self.stop_price,
            'status': self.status.value,
            'filled_quantity': self.filled_quantity,
            'average_price': self.average_price,
            'remaining_quantity': self.remaining_quantity,
            'total_fees': self.total_fees,
            'total_cost': self.total_cost,
            'created_at': self.created_at.isoformat(),
            'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None,
            'filled_at': self.filled_at.isoformat() if self.filled_at else None,
        }


class Position(BaseModel):
    """
    Trading position model with P&L tracking.
    
    Tracks open positions with entry price, current value, and P&L.
    """
    
    # Identifiers
    position_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str = Field(..., description="Trading symbol")
    
    # Position details
    side: OrderSide = Field(..., description="Long (buy) or short (sell)")
    quantity: float = Field(default=0.0, ge=0, description="Position size")
    entry_price: float = Field(default=0.0, ge=0, description="Average entry price")
    
    # P&L tracking
    current_price: float = Field(default=0.0, ge=0, description="Current market price")
    realized_pnl: float = Field(default=0.0, description="Realized P&L from closed portions")
    total_fees: float = Field(default=0.0, ge=0, description="Total fees paid")
    
    # Timestamps
    opened_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    closed_at: Optional[datetime] = Field(None)
    
    # Related orders
    order_ids: List[str] = Field(default_factory=list)
    
    # Metadata
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    @field_validator('symbol')
    @classmethod
    def normalize_symbol(cls, v):
        """Normalize symbol format."""
        return v.upper().replace('/', '')
    
    @property
    def is_long(self) -> bool:
        """Check if position is long."""
        return self.side == OrderSide.BUY
    
    @property
    def is_short(self) -> bool:
        """Check if position is short."""
        return self.side == OrderSide.SELL
    
    @property
    def is_open(self) -> bool:
        """Check if position is open."""
        return self.quantity > 0 and self.closed_at is None
    
    @property
    def notional_value(self) -> float:
        """Current notional value of position."""
        return self.quantity * self.current_price
    
    @property
    def cost_basis(self) -> float:
        """Total cost of entering the position."""
        return self.quantity * self.entry_price
    
    @property
    def unrealized_pnl(self) -> float:
        """Unrealized P&L based on current price."""
        if self.quantity == 0 or self.entry_price == 0:
            return 0.0
        
        price_diff = self.current_price - self.entry_price
        
        if self.is_long:
            return price_diff * self.quantity
        else:  # Short
            return -price_diff * self.quantity
    
    @property
    def unrealized_pnl_percent(self) -> float:
        """Unrealized P&L as percentage of entry."""
        if self.cost_basis == 0:
            return 0.0
        return (self.unrealized_pnl / self.cost_basis) * 100
    
    @property
    def total_pnl(self) -> float:
        """Total P&L (realized + unrealized)."""
        return self.realized_pnl + self.unrealized_pnl
    
    @property
    def net_pnl(self) -> float:
        """Net P&L after fees."""
        return self.total_pnl - self.total_fees
    
    def update_price(self, price: float) -> None:
        """
        Update current market price.
        
        Args:
            price: New market price
        """
        self.current_price = price
        self.updated_at = datetime.now(timezone.utc)
    
    def add_to_position(
        self,
        quantity: float,
        price: float,
        order_id: Optional[str] = None,
        fee: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> None:
        """
        Add to existing position (averaging).
        
        Args:
            quantity: Quantity to add
            price: Entry price for new quantity
            order_id: Related order ID
            fee: Fee for this addition
        """
        # Calculate new average entry price
        old_value = self.quantity * self.entry_price
        new_value = quantity * price
        new_total_quantity = self.quantity + quantity
        
        if new_total_quantity > 0:
            self.entry_price = (old_value + new_value) / new_total_quantity
        
        self.quantity = new_total_quantity
        self.total_fees += fee
        self.updated_at = timestamp or datetime.now(timezone.utc)
        
        if order_id:
            self.order_ids.append(order_id)
    
    def reduce_position(
        self,
        quantity: float,
        price: float,
        order_id: Optional[str] = None,
        fee: float = 0.0,
        timestamp: Optional[datetime] = None
    ) -> float:
        """
        Reduce position size and realize P&L.
        
        Args:
            quantity: Quantity to reduce
            price: Exit price
            order_id: Related order ID
            fee: Fee for this reduction
            
        Returns:
            Realized P&L for this reduction
        """
        quantity = min(quantity, self.quantity)  # Can't reduce more than we have
        
        # Calculate realized P&L
        price_diff = price - self.entry_price
        if self.is_long:
            pnl = price_diff * quantity
        else:
            pnl = -price_diff * quantity
        
        self.realized_pnl += pnl
        self.quantity -= quantity
        self.total_fees += fee
        self.updated_at = timestamp or datetime.now(timezone.utc)
        
        if order_id:
            self.order_ids.append(order_id)
        
        # Mark closed if fully exited
        if self.quantity <= 0:
            self.quantity = 0
            self.closed_at = timestamp or datetime.now(timezone.utc)
        
        return pnl
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert position to dictionary."""
        return {
            'position_id': self.position_id,
            'symbol': self.symbol,
            'side': self.side.value,
            'quantity': self.quantity,
            'entry_price': self.entry_price,
            'current_price': self.current_price,
            'notional_value': self.notional_value,
            'cost_basis': self.cost_basis,
            'unrealized_pnl': self.unrealized_pnl,
            'unrealized_pnl_percent': self.unrealized_pnl_percent,
            'realized_pnl': self.realized_pnl,
            'total_pnl': self.total_pnl,
            'net_pnl': self.net_pnl,
            'total_fees': self.total_fees,
            'is_open': self.is_open,
            'opened_at': self.opened_at.isoformat(),
            'closed_at': self.closed_at.isoformat() if self.closed_at else None,
        }
