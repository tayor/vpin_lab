#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base strategy interface for VPIN Lab

This module provides the abstract base class for all trading strategies,
defining the interface that strategies must implement.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import logging

from .signal import Signal, SignalHistory
from ..data_sources.models import VPINData, TradeData


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.

    All trading strategies should inherit from this class and implement
    the required abstract methods. The strategy receives VPIN updates
    and trade data, and generates trading signals.

    Example usage:
        class MyStrategy(BaseStrategy):
            def on_vpin_update(self, vpin_data: VPINData) -> Optional[Signal]:
                if vpin_data.vpin > 0.7:
                    return Signal(direction=SignalDirection.LONG, strength=0.8)
                return None
    """

    def __init__(
        self, name: str = "BaseStrategy", max_signal_history: int = 1000, **kwargs
    ):
        """
        Initialize base strategy.

        Args:
            name: Strategy name for identification
            max_signal_history: Maximum signals to retain in history
            **kwargs: Additional strategy parameters
        """
        self.name = name
        self.signal_history = SignalHistory(max_size=max_signal_history)
        self.is_active = False
        self.last_signal: Optional[Signal] = None
        self.last_vpin: Optional[VPINData] = None
        self.trade_count = 0
        self.params = kwargs

        self.logger = logging.getLogger(f"vpin_lab.strategy.{name}")
        self.logger.info(f"Initialized strategy: {name}")

    @abstractmethod
    def on_vpin_update(self, vpin_data: VPINData) -> Optional[Signal]:
        """
        Called when a new VPIN value is calculated.

        This is the primary method for generating signals based on
        VPIN analysis. Strategies should implement their core logic here.

        Args:
            vpin_data: Latest VPIN calculation data

        Returns:
            Signal if action should be taken, None otherwise
        """
        pass

    @abstractmethod
    def on_trade(self, trade: TradeData) -> Optional[Signal]:
        """
        Called for each new trade received.

        This allows strategies to react to individual trades,
        enabling more granular signal generation if needed.

        Args:
            trade: New trade data

        Returns:
            Signal if action should be taken, None otherwise
        """
        pass

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """
        Return current strategy state.

        This method should return a dictionary containing all
        relevant state information for the strategy, useful for
        persistence, debugging, and monitoring.

        Returns:
            Dictionary with strategy state
        """
        pass

    def start(self) -> None:
        """
        Called when strategy is started/activated.

        Override to perform initialization when strategy goes live.
        """
        self.is_active = True
        self.logger.info(f"Strategy {self.name} started")

    def stop(self) -> None:
        """
        Called when strategy is stopped/deactivated.

        Override to perform cleanup when strategy stops.
        """
        self.is_active = False
        self.logger.info(f"Strategy {self.name} stopped")

    def reset(self) -> None:
        """
        Reset strategy state.

        Override to reset any internal state to initial values.
        """
        self.signal_history.clear()
        self.last_signal = None
        self.last_vpin = None
        self.trade_count = 0
        self.logger.info(f"Strategy {self.name} reset")

    def _emit_signal(self, signal: Signal) -> Signal:
        """
        Internal method to process and record emitted signals.

        Args:
            signal: Signal to emit

        Returns:
            The emitted signal
        """
        self.signal_history.add(signal)
        self.last_signal = signal

        if signal.is_actionable:
            self.logger.info(
                f"Signal emitted: {signal.direction.value} "
                f"(strength={signal.strength:.2f}, reason={signal.reason})"
            )

        return signal

    def get_signal_statistics(self) -> Dict[str, Any]:
        """
        Get statistics on generated signals.

        Returns:
            Dictionary with signal statistics
        """
        return self.signal_history.get_statistics()

    def get_recent_signals(self, n: int = 10) -> list:
        """
        Get recent signals.

        Args:
            n: Number of signals to return

        Returns:
            List of recent signals
        """
        return self.signal_history.get_recent(n)

    def update_position(self, position: Optional[str]) -> None:
        """Receive position lifecycle updates from the execution engine.

        Args:
            position: Current strategy position state ("long", "short", or None)
        """
        del position

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', active={self.is_active})"
