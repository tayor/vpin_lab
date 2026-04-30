#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Risk Manager for VPIN Lab

This module provides risk management capabilities for trading strategies,
including position sizing, stop-loss management, and exposure limits.
"""

import logging
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple

from ..execution.position_tracker import PositionTracker
from ..execution.models import OrderSide
from .models import RiskLevel, RiskLimits


class RiskManager:
    """
    Risk management module for trading strategies.

    Provides position sizing, exposure limits, stop-loss management,
    and risk monitoring for portfolio protection.

    Example usage:
        risk_manager = RiskManager(
            position_tracker=tracker,
            capital=100000.0,
            limits=RiskLimits(
                max_position_size_pct=0.1,
                max_total_exposure_pct=0.5
            )
        )

        # Check if trade is allowed
        allowed, reason = risk_manager.can_open_position("BTCUSDT", 5000.0)

        # Calculate position size
        size = risk_manager.calculate_position_size(
            symbol="BTCUSDT",
            entry_price=50000.0,
            stop_price=49000.0
        )
    """

    def __init__(
        self,
        position_tracker: Optional[PositionTracker] = None,
        capital: float = 100000.0,
        limits: Optional[RiskLimits] = None,
    ):
        """
        Initialize Risk Manager.

        Args:
            position_tracker: Position tracker for exposure monitoring
            capital: Current trading capital
            limits: Risk limit configuration
        """
        self.position_tracker = position_tracker or PositionTracker()
        self.capital = capital
        self.limits = limits or RiskLimits()

        # Tracking
        self._peak_capital: float = capital
        self._daily_pnl: float = 0.0
        self._last_trade_time: Optional[datetime] = None
        self._trade_history: List[Dict[str, Any]] = []

        self.logger = logging.getLogger("vpin_lab.risk.RiskManager")
        self.logger.info(f"RiskManager initialized with capital={capital}")

    def can_open_position(
        self, symbol: str, notional_value: float, side: Optional[OrderSide] = None
    ) -> Tuple[bool, str]:
        """
        Check if a new position can be opened.

        Args:
            symbol: Trading symbol
            notional_value: Proposed position value
            side: Order side (for hedging logic)

        Returns:
            Tuple of (allowed, reason)
        """
        if self.capital <= 0:
            return False, "Capital must be positive to open positions"

        capital = self.capital

        # Check position count
        open_positions = self.position_tracker.get_all_positions()
        if len(open_positions) >= self.limits.max_positions:
            return False, f"Max positions reached: {self.limits.max_positions}"

        # Check position size
        max_size = capital * self.limits.max_position_size_pct
        if notional_value > max_size:
            return (
                False,
                f"Position size {notional_value:.2f} exceeds max {max_size:.2f}",
            )

        # Check total exposure
        current_exposure = self.position_tracker.get_total_exposure()
        new_exposure = current_exposure + notional_value
        max_exposure = capital * self.limits.max_total_exposure_pct
        if new_exposure > max_exposure:
            return (
                False,
                f"Total exposure {new_exposure:.2f} would exceed max {max_exposure:.2f}",
            )

        # Check drawdown
        drawdown = self._calculate_drawdown()
        if drawdown >= self.limits.max_drawdown_pct:
            return (
                False,
                f"Drawdown {drawdown:.1%} exceeds max {self.limits.max_drawdown_pct:.1%}",
            )

        # Check daily loss
        daily_loss = max(0.0, -self._daily_pnl)
        if daily_loss >= capital * self.limits.max_daily_loss_pct:
            return False, f"Daily loss limit reached: {self._daily_pnl:.2f}"

        # Check trade interval
        if self._last_trade_time:
            elapsed = (
                datetime.now(timezone.utc) - self._last_trade_time
            ).total_seconds()
            if elapsed < self.limits.min_trade_interval_seconds:
                return (
                    False,
                    f"Trade interval not met: {elapsed:.0f}s < {self.limits.min_trade_interval_seconds}s",
                )

        return True, "Trade allowed"

    def calculate_position_size(
        self,
        symbol: str,
        entry_price: float,
        stop_price: Optional[float] = None,
        risk_per_trade_pct: Optional[float] = None,
    ) -> float:
        """
        Calculate optimal position size based on risk parameters.

        Uses the risk-per-trade method: Position Size = Risk Amount / Risk Per Unit

        Args:
            symbol: Trading symbol
            entry_price: Proposed entry price
            stop_price: Stop-loss price (if None, uses max_single_loss_pct)
            risk_per_trade_pct: Override for max single loss percentage

        Returns:
            Recommended position size (quantity)
        """
        risk_pct = risk_per_trade_pct or self.limits.max_single_loss_pct
        if entry_price <= 0:
            return 0.0
        risk_amount = self.capital * risk_pct

        if stop_price and stop_price > 0:
            # Calculate risk per unit
            risk_per_unit = abs(entry_price - stop_price)

            if risk_per_unit > 0:
                quantity = risk_amount / risk_per_unit
            else:
                quantity = 0.0
        else:
            # Default: use max position size
            max_value = self.capital * self.limits.max_position_size_pct
            quantity = max_value / entry_price

        # Cap at max position size
        max_quantity = (self.capital * self.limits.max_position_size_pct) / entry_price
        quantity = min(quantity, max_quantity)

        return max(quantity, 0)

    def calculate_stop_loss(
        self,
        entry_price: float,
        side: OrderSide,
        atr: Optional[float] = None,
        atr_multiplier: float = 2.0,
        min_stop_pct: float = 0.01,
        max_stop_pct: float = 0.05,
    ) -> float:
        """
        Calculate stop-loss price.

        Args:
            entry_price: Entry price
            side: Position side
            atr: Average True Range (if available)
            atr_multiplier: ATR multiplier for stop distance
            min_stop_pct: Minimum stop distance as percentage
            max_stop_pct: Maximum stop distance as percentage

        Returns:
            Stop-loss price
        """
        if atr and atr > 0:
            stop_distance = atr * atr_multiplier
            # Clamp to min/max percentages
            min_distance = entry_price * min_stop_pct
            max_distance = entry_price * max_stop_pct
            stop_distance = max(min_distance, min(stop_distance, max_distance))
        else:
            # Default: 2% stop
            stop_distance = entry_price * 0.02

        if side == OrderSide.BUY:
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance

    def calculate_take_profit(
        self,
        entry_price: float,
        side: OrderSide,
        stop_price: float,
        risk_reward_ratio: float = 2.0,
    ) -> float:
        """
        Calculate take-profit price based on risk/reward ratio.

        Args:
            entry_price: Entry price
            side: Position side
            stop_price: Stop-loss price
            risk_reward_ratio: Target risk/reward ratio

        Returns:
            Take-profit price
        """
        risk_distance = abs(entry_price - stop_price)
        profit_distance = risk_distance * risk_reward_ratio

        if side == OrderSide.BUY:
            return entry_price + profit_distance
        else:
            return entry_price - profit_distance

    def get_risk_level(self) -> RiskLevel:
        """
        Assess current portfolio risk level.

        Returns:
            Current risk level
        """
        drawdown = self._calculate_drawdown()
        if self.capital <= 0:
            return RiskLevel.CRITICAL

        exposure_ratio = self.position_tracker.get_total_exposure() / self.capital
        daily_loss_ratio = max(0.0, -self._daily_pnl) / self.capital

        # Critical: any limit at 90%+
        if (
            drawdown >= self.limits.max_drawdown_pct * 0.9
            or daily_loss_ratio >= self.limits.max_daily_loss_pct * 0.9
        ):
            return RiskLevel.CRITICAL

        # High: any limit at 70%+
        if (
            drawdown >= self.limits.max_drawdown_pct * 0.7
            or daily_loss_ratio >= self.limits.max_daily_loss_pct * 0.7
            or exposure_ratio >= self.limits.max_total_exposure_pct * 0.8
        ):
            return RiskLevel.HIGH

        # Medium: moderate exposure
        if exposure_ratio >= self.limits.max_total_exposure_pct * 0.5:
            return RiskLevel.MEDIUM

        return RiskLevel.LOW

    def get_risk_metrics(self) -> Dict[str, Any]:
        """
        Get comprehensive risk metrics.

        Returns:
            Dictionary of risk metrics
        """
        drawdown = self._calculate_drawdown()
        exposure = self.position_tracker.get_total_exposure()

        return {
            "capital": self.capital,
            "peak_capital": self._peak_capital,
            "drawdown": drawdown,
            "drawdown_pct": drawdown * 100,
            "daily_pnl": self._daily_pnl,
            "daily_pnl_pct": (
                (self._daily_pnl / self.capital) * 100
                if self.capital > 0
                else 0.0
            ),
            "total_exposure": exposure,
            "exposure_ratio": exposure / self.capital if self.capital > 0 else 0,
            "risk_level": self.get_risk_level().value,
            "open_positions": len(self.position_tracker.get_all_positions()),
            "limits": (
                self.limits.model_dump()
                if hasattr(self.limits, "model_dump")
                else self.limits.dict()
            ),
        }

    def update_capital(self, new_capital: float) -> None:
        """
        Update current capital and peak tracking.

        Args:
            new_capital: New capital value
        """
        pnl = new_capital - self.capital
        self._daily_pnl += pnl
        self.capital = new_capital

        if new_capital > self._peak_capital:
            self._peak_capital = new_capital

    def record_trade(self, symbol: str, pnl: float, side: OrderSide) -> None:
        """
        Record a trade for risk tracking.

        Args:
            symbol: Trading symbol
            pnl: Trade P&L
            side: Trade side
        """
        self._last_trade_time = datetime.now(timezone.utc)
        self._daily_pnl += pnl

        self._trade_history.append(
            {
                "timestamp": self._last_trade_time,
                "symbol": symbol,
                "pnl": pnl,
                "side": side.value,
            }
        )

        self.logger.debug(f"Recorded trade: {symbol} P&L={pnl:.2f}")

    def reset_daily_stats(self) -> None:
        """Reset daily statistics (call at start of trading day)."""
        self._daily_pnl = 0.0
        self.logger.info("Daily stats reset")

    def _calculate_drawdown(self) -> float:
        """Calculate current drawdown from peak."""
        if self._peak_capital <= 0:
            return 0.0
        return (self._peak_capital - self.capital) / self._peak_capital
