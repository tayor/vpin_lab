#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VPIN Threshold Strategy for VPIN Lab

This module provides a simple threshold-based strategy that generates
signals when VPIN crosses configurable thresholds.
"""

from typing import Optional, Dict, Any

from .base_strategy import BaseStrategy
from .signal import Signal, SignalDirection
from ..data_sources.models import VPINData, TradeData


class VPINThresholdStrategy(BaseStrategy):
    """
    Threshold-based VPIN trading strategy.

    Generates trading signals based on VPIN crossing configurable
    thresholds. High VPIN indicates informed trading pressure,
    which can be used for various trading approaches:

    - Mean reversion: High VPIN → expect reversal → trade against trend
    - Momentum: High VPIN → informed flow → trade with trend
    - Risk-off: High VPIN → increased toxicity → reduce exposure

    Example usage:
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='mean_reversion'
        )

        signal = strategy.on_vpin_update(vpin_data)
        if signal and signal.is_actionable:
            # Execute trade based on signal
            pass
    """

    MODES = ["mean_reversion", "momentum", "risk_off"]

    def __init__(
        self,
        upper_threshold: float = 0.7,
        lower_threshold: float = 0.3,
        mode: str = "mean_reversion",
        cooldown_buckets: int = 5,
        min_strength: float = 0.5,
        **kwargs,
    ):
        """
        Initialize threshold strategy.

        Args:
            upper_threshold: VPIN level above which to generate signals (0-1)
            lower_threshold: VPIN level below which to generate signals (0-1)
            mode: Trading mode ('mean_reversion', 'momentum', 'risk_off')
            cooldown_buckets: Minimum buckets between signals
            min_strength: Minimum signal strength to emit
            **kwargs: Additional BaseStrategy parameters
        """
        super().__init__(name=kwargs.pop("name", "VPINThreshold"), **kwargs)

        # Validate thresholds
        if not 0 <= lower_threshold < upper_threshold <= 1:
            raise ValueError(
                f"Thresholds must satisfy 0 <= lower ({lower_threshold}) "
                f"< upper ({upper_threshold}) <= 1"
            )

        if mode not in self.MODES:
            raise ValueError(f"Mode must be one of {self.MODES}, got '{mode}'")

        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.mode = mode
        self.cooldown_buckets = cooldown_buckets
        self.min_strength = min_strength

        # Internal state
        self._last_signal_bucket = (
            -self.cooldown_buckets
        )  # Allow immediate first signal
        self._current_position: Optional[str] = None  # 'long', 'short', or None
        self._entry_vpin: Optional[float] = None

        self.logger.info(
            f"Initialized VPINThresholdStrategy: mode={mode}, "
            f"thresholds=[{lower_threshold}, {upper_threshold}]"
        )

    def on_vpin_update(self, vpin_data: VPINData) -> Optional[Signal]:
        """
        Generate signal based on VPIN threshold crossing.

        Args:
            vpin_data: Latest VPIN data

        Returns:
            Signal if threshold crossed, None otherwise
        """
        self.last_vpin = vpin_data

        # Check cooldown
        buckets_since_last = vpin_data.bucket_id - self._last_signal_bucket
        if buckets_since_last < self.cooldown_buckets:
            return None

        signal = self._evaluate_vpin(vpin_data)

        if signal and signal.strength >= self.min_strength:
            self._last_signal_bucket = vpin_data.bucket_id
            return self._emit_signal(signal)

        return None

    def on_trade(self, trade: TradeData) -> Optional[Signal]:
        """
        Process individual trade (no-op for this strategy).

        This strategy only reacts to VPIN updates, not individual trades.

        Args:
            trade: Trade data

        Returns:
            None (no signal from trades)
        """
        self.trade_count += 1
        return None

    def _evaluate_vpin(self, vpin_data: VPINData) -> Optional[Signal]:
        """
        Evaluate VPIN and generate appropriate signal based on mode.

        Args:
            vpin_data: Current VPIN data

        Returns:
            Signal or None
        """
        vpin = vpin_data.vpin

        if self.mode == "mean_reversion":
            return self._mean_reversion_logic(vpin, vpin_data)
        elif self.mode == "momentum":
            return self._momentum_logic(vpin, vpin_data)
        elif self.mode == "risk_off":
            return self._risk_off_logic(vpin, vpin_data)

        return None

    def _mean_reversion_logic(
        self, vpin: float, vpin_data: VPINData
    ) -> Optional[Signal]:
        """
        Mean reversion: Trade against informed flow expecting reversal.

        High VPIN → Short (expect price to revert down)
        Low VPIN → Long (expect price to revert up)
        """
        if vpin >= self.upper_threshold:
            # High informed selling pressure → expect reversal → go short
            strength = self._calculate_strength(vpin, self.upper_threshold, 1.0)
            return Signal(
                direction=SignalDirection.SHORT,
                strength=strength,
                reason=f"VPIN {vpin:.3f} above upper threshold {self.upper_threshold}",
                vpin_value=vpin,
                metadata={"mode": "mean_reversion", "threshold": "upper"},
            )

        elif vpin <= self.lower_threshold:
            # Low informed trading → stable conditions → go long
            strength = self._calculate_strength(vpin, 0.0, self.lower_threshold)
            return Signal(
                direction=SignalDirection.LONG,
                strength=strength,
                reason=f"VPIN {vpin:.3f} below lower threshold {self.lower_threshold}",
                vpin_value=vpin,
                metadata={"mode": "mean_reversion", "threshold": "lower"},
            )

        # VPIN in neutral zone - check for position exit
        if self._current_position:
            mid_threshold = (self.upper_threshold + self.lower_threshold) / 2
            if abs(vpin - mid_threshold) < 0.05:  # Near middle
                return Signal(
                    direction=SignalDirection.CLOSE,
                    strength=0.6,
                    reason=f"VPIN {vpin:.3f} returned to neutral zone",
                    vpin_value=vpin,
                    metadata={"mode": "mean_reversion", "threshold": "neutral"},
                )

        return None

    def _momentum_logic(self, vpin: float, vpin_data: VPINData) -> Optional[Signal]:
        """
        Momentum: Trade with informed flow.

        Uses directional VPIN when available to follow signed informed flow.
        Falls back to a long bias when directional data is unavailable.
        """
        if vpin >= self.upper_threshold:
            total_imbalance = vpin_data.total_imbalance_in_window
            total_volume = vpin_data.total_volume_in_window
            strength = self._calculate_strength(vpin, self.upper_threshold, 1.0)
            directional_vpin = vpin_data.directional_vpin

            if directional_vpin is not None and directional_vpin < 0:
                direction = SignalDirection.SHORT
            else:
                direction = SignalDirection.LONG

            return Signal(
                direction=direction,
                strength=strength,
                reason=f"High VPIN {vpin:.3f} - following informed flow",
                vpin_value=vpin,
                metadata={
                    "mode": "momentum",
                    "imbalance_ratio": total_imbalance / total_volume
                    if total_volume > 0
                    else 0,
                    "directional_vpin": directional_vpin,
                },
            )

        elif vpin <= self.lower_threshold:
            # Low informed trading - close positions
            if self._current_position:
                return Signal(
                    direction=SignalDirection.CLOSE,
                    strength=0.7,
                    reason=f"Low VPIN {vpin:.3f} - informed flow diminished",
                    vpin_value=vpin,
                    metadata={"mode": "momentum", "threshold": "lower"},
                )

        return None

    def _risk_off_logic(self, vpin: float, vpin_data: VPINData) -> Optional[Signal]:
        """
        Risk-off: Close positions when VPIN is high (toxic flow).

        High VPIN → Close all positions (reduce exposure to toxic flow)
        Low VPIN → Signal all-clear for positions
        """
        if vpin >= self.upper_threshold:
            strength = self._calculate_strength(vpin, self.upper_threshold, 1.0)
            return Signal(
                direction=SignalDirection.CLOSE,
                strength=strength,
                reason=f"High VPIN {vpin:.3f} - reducing exposure to toxic flow",
                vpin_value=vpin,
                metadata={"mode": "risk_off", "action": "close_all"},
            )

        elif vpin <= self.lower_threshold:
            # All-clear signal (represented as weak LONG)
            return Signal(
                direction=SignalDirection.NONE,
                strength=0.3,
                reason=f"Low VPIN {vpin:.3f} - market conditions stable",
                vpin_value=vpin,
                metadata={"mode": "risk_off", "action": "all_clear"},
            )

        return None

    def _calculate_strength(
        self, vpin: float, threshold_start: float, threshold_end: float
    ) -> float:
        """
        Calculate signal strength based on distance from threshold.

        Args:
            vpin: Current VPIN value
            threshold_start: Start of threshold range
            threshold_end: End of threshold range

        Returns:
            Signal strength from 0.5 to 1.0
        """
        range_size = threshold_end - threshold_start
        if range_size == 0:
            return 1.0

        # Normalize position within range
        position = abs(vpin - threshold_start) / range_size

        # Map to 0.5-1.0 range
        return min(1.0, 0.5 + position * 0.5)

    def get_state(self) -> Dict[str, Any]:
        """
        Get current strategy state.

        Returns:
            Dictionary with strategy state
        """
        return {
            "name": self.name,
            "mode": self.mode,
            "upper_threshold": self.upper_threshold,
            "lower_threshold": self.lower_threshold,
            "cooldown_buckets": self.cooldown_buckets,
            "min_strength": self.min_strength,
            "is_active": self.is_active,
            "current_position": self._current_position,
            "entry_vpin": self._entry_vpin,
            "last_signal_bucket": self._last_signal_bucket,
            "trade_count": self.trade_count,
            "signals_generated": len(self.signal_history),
            "last_vpin": self.last_vpin.vpin if self.last_vpin else None,
            "signal_stats": self.get_signal_statistics(),
        }

    def update_position(self, position: Optional[str]) -> None:
        """
        Update current position state (called by execution layer).

        Args:
            position: New position state ('long', 'short', or None)
        """
        self._current_position = position
        if position and self.last_vpin:
            self._entry_vpin = self.last_vpin.vpin
        elif position is None:
            self._entry_vpin = None

    def reset(self) -> None:
        """Reset strategy to initial state."""
        super().reset()
        self._last_signal_bucket = -self.cooldown_buckets
        self._current_position = None
        self._entry_vpin = None
