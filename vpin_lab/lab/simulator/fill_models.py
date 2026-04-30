#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fill model implementations for lab simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ...backtest.engine import BacktestEngine
from ...execution.models import OrderSide


@dataclass
class FillDecision:
    """Order-level fill result returned by fill models."""

    fill_price: float
    fee: Optional[float] = None


class BaseFillModel:
    """Base fill model interface."""

    def attach(self, engine: BacktestEngine) -> None:
        """Attach to backtest engine for contextual model behavior."""
        self._engine = engine

    def compute_fill(
        self,
        *,
        event: str,
        side: OrderSide,
        market_price: float,
        quantity: float,
        slippage_rate: float,
        commission_rate: float,
    ) -> FillDecision:
        """Compute fill decision for an order event."""
        if side == OrderSide.BUY:
            fill_price = market_price * (1 + slippage_rate)
        else:
            fill_price = market_price * (1 - slippage_rate)
        fee = quantity * fill_price * commission_rate
        return FillDecision(fill_price=fill_price, fee=fee)


class MarketFillModel(BaseFillModel):
    """Default market fill model (uses engine slippage logic)."""

    ...


class SlippageFillModel(BaseFillModel):
    """Slippage model that injects a custom slippage rate."""

    def __init__(
        self,
        slippage_rate: Optional[float] = None,
        fee_rate: Optional[float] = None,
    ):
        self.slippage_rate = slippage_rate
        self.fee_rate = fee_rate

    def compute_fill(
        self,
        *,
        event: str,
        side: OrderSide,
        market_price: float,
        quantity: float,
        slippage_rate: float,
        commission_rate: float,
    ) -> FillDecision:
        effective_slippage = (
            self.slippage_rate if self.slippage_rate is not None else slippage_rate
        )
        effective_fee_rate = (
            self.fee_rate if self.fee_rate is not None else commission_rate
        )
        if side == OrderSide.BUY:
            fill_price = market_price * (1 + effective_slippage)
        else:
            fill_price = market_price * (1 - effective_slippage)
        fee = quantity * fill_price * effective_fee_rate
        return FillDecision(fill_price=fill_price, fee=fee)
