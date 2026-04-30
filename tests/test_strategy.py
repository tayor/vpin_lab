#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for the strategy module.

Tests for Signal, SignalHistory, BaseStrategy, and VPINThresholdStrategy.
"""

import pytest
from datetime import datetime, timezone

from vpin_lab.strategy.signal import Signal, SignalDirection, SignalHistory
from vpin_lab.strategy.base_strategy import BaseStrategy
from vpin_lab.strategy.vpin_threshold import VPINThresholdStrategy
from vpin_lab.data_sources.models import VPINData, TradeData


class TestSignal:
    """Test Signal model."""
    
    def test_signal_creation(self):
        """Test basic signal creation."""
        signal = Signal(
            direction=SignalDirection.LONG,
            strength=0.8,
            reason="Test signal"
        )
        assert signal.direction == SignalDirection.LONG
        assert signal.strength == 0.8
        assert signal.reason == "Test signal"
        assert signal.is_actionable is True
        assert signal.is_entry is True
        assert signal.is_exit is False
    
    def test_signal_directions(self):
        """Test different signal directions."""
        long_signal = Signal(direction=SignalDirection.LONG, strength=0.5)
        assert long_signal.is_entry is True
        assert long_signal.is_exit is False
        
        short_signal = Signal(direction=SignalDirection.SHORT, strength=0.5)
        assert short_signal.is_entry is True
        assert short_signal.is_exit is False
        
        close_signal = Signal(direction=SignalDirection.CLOSE, strength=0.5)
        assert close_signal.is_entry is False
        assert close_signal.is_exit is True
        
        none_signal = Signal(direction=SignalDirection.NONE, strength=0.0)
        assert none_signal.is_actionable is False
    
    def test_signal_strength_validation(self):
        """Test signal strength must be between 0 and 1."""
        # Valid strengths
        Signal(direction=SignalDirection.LONG, strength=0.0)
        Signal(direction=SignalDirection.LONG, strength=1.0)
        Signal(direction=SignalDirection.LONG, strength=0.5)
        
        # Invalid strengths
        with pytest.raises(ValueError):
            Signal(direction=SignalDirection.LONG, strength=-0.1)
        
        with pytest.raises(ValueError):
            Signal(direction=SignalDirection.LONG, strength=1.1)
    
    def test_signal_to_dict(self):
        """Test signal serialization."""
        signal = Signal(
            direction=SignalDirection.SHORT,
            strength=0.9,
            reason="High VPIN",
            vpin_value=0.75
        )
        data = signal.to_dict()
        
        assert data['direction'] == 'short'
        assert data['strength'] == 0.9
        assert data['reason'] == 'High VPIN'
        assert data['vpin_value'] == 0.75
        assert 'timestamp' in data


class TestSignalHistory:
    """Test SignalHistory model."""
    
    def test_history_add(self):
        """Test adding signals to history."""
        history = SignalHistory()
        
        signal1 = Signal(direction=SignalDirection.LONG, strength=0.5)
        signal2 = Signal(direction=SignalDirection.SHORT, strength=0.7)
        
        history.add(signal1)
        history.add(signal2)
        
        assert len(history) == 2
    
    def test_history_max_size(self):
        """Test history respects max_size."""
        history = SignalHistory(max_size=5)
        
        for i in range(10):
            signal = Signal(direction=SignalDirection.LONG, strength=i / 10)
            history.add(signal)
        
        assert len(history) == 5
        # Should keep the most recent 5
        assert history.signals[0].strength == 0.5
        assert history.signals[-1].strength == 0.9
    
    def test_history_get_recent(self):
        """Test getting recent signals."""
        history = SignalHistory()
        
        for i in range(5):
            signal = Signal(direction=SignalDirection.LONG, strength=i / 10)
            history.add(signal)
        
        recent = history.get_recent(3)
        assert len(recent) == 3
        assert recent[-1].strength == 0.4
    
    def test_history_get_by_direction(self):
        """Test filtering by direction."""
        history = SignalHistory()
        
        history.add(Signal(direction=SignalDirection.LONG, strength=0.5))
        history.add(Signal(direction=SignalDirection.SHORT, strength=0.6))
        history.add(Signal(direction=SignalDirection.LONG, strength=0.7))
        history.add(Signal(direction=SignalDirection.CLOSE, strength=0.8))
        
        long_signals = history.get_by_direction(SignalDirection.LONG)
        assert len(long_signals) == 2
        
        short_signals = history.get_by_direction(SignalDirection.SHORT)
        assert len(short_signals) == 1
    
    def test_history_statistics(self):
        """Test signal statistics calculation."""
        history = SignalHistory()
        
        history.add(Signal(direction=SignalDirection.LONG, strength=0.5))
        history.add(Signal(direction=SignalDirection.SHORT, strength=0.7))
        history.add(Signal(direction=SignalDirection.NONE, strength=0.0))
        
        stats = history.get_statistics()
        
        assert stats['total_signals'] == 3
        assert stats['actionable_signals'] == 2
        assert 'long' in stats['direction_counts']
        assert 'short' in stats['direction_counts']


class TestVPINThresholdStrategy:
    """Test VPINThresholdStrategy."""
    
    @pytest.fixture
    def sample_vpin_data(self):
        """Create sample VPIN data for testing."""
        def create_vpin(vpin: float, bucket_id: int = 1) -> VPINData:
            return VPINData(
                timestamp=datetime.now(timezone.utc),
                bucket_id=bucket_id,
                vpin=vpin,
                vpin_cdf=0.5,
                window_start_bucket=0,
                window_end_bucket=bucket_id,
                total_volume_in_window=1000.0,
                total_imbalance_in_window=300.0
            )
        return create_vpin
    
    def test_strategy_creation(self):
        """Test strategy initialization."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.8,
            lower_threshold=0.2,
            mode='mean_reversion'
        )
        
        assert strategy.upper_threshold == 0.8
        assert strategy.lower_threshold == 0.2
        assert strategy.mode == 'mean_reversion'
    
    def test_invalid_thresholds(self):
        """Test validation of thresholds."""
        # Lower >= upper
        with pytest.raises(ValueError):
            VPINThresholdStrategy(upper_threshold=0.3, lower_threshold=0.7)
        
        # Lower == upper
        with pytest.raises(ValueError):
            VPINThresholdStrategy(upper_threshold=0.5, lower_threshold=0.5)
    
    def test_invalid_mode(self):
        """Test validation of mode."""
        with pytest.raises(ValueError):
            VPINThresholdStrategy(mode='invalid_mode')
    
    def test_mean_reversion_high_vpin(self, sample_vpin_data):
        """Test mean reversion generates SHORT on high VPIN."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='mean_reversion',
            cooldown_buckets=0  # Disable cooldown for testing
        )
        
        vpin_data = sample_vpin_data(0.85, bucket_id=10)
        signal = strategy.on_vpin_update(vpin_data)
        
        assert signal is not None
        assert signal.direction == SignalDirection.SHORT
        assert signal.strength >= 0.5
    
    def test_mean_reversion_low_vpin(self, sample_vpin_data):
        """Test mean reversion generates LONG on low VPIN."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='mean_reversion',
            cooldown_buckets=0
        )
        
        vpin_data = sample_vpin_data(0.15, bucket_id=10)
        signal = strategy.on_vpin_update(vpin_data)
        
        assert signal is not None
        assert signal.direction == SignalDirection.LONG
        assert signal.strength >= 0.5
    
    def test_neutral_zone_no_signal(self, sample_vpin_data):
        """Test no signal in neutral zone."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='mean_reversion',
            cooldown_buckets=0
        )
        
        vpin_data = sample_vpin_data(0.5, bucket_id=10)
        signal = strategy.on_vpin_update(vpin_data)
        
        assert signal is None
    
    def test_cooldown(self, sample_vpin_data):
        """Test cooldown prevents rapid signals."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='mean_reversion',
            cooldown_buckets=5
        )
        
        # First signal should generate
        vpin_data1 = sample_vpin_data(0.85, bucket_id=10)
        signal1 = strategy.on_vpin_update(vpin_data1)
        assert signal1 is not None
        
        # Second signal within cooldown should not generate
        vpin_data2 = sample_vpin_data(0.9, bucket_id=12)
        signal2 = strategy.on_vpin_update(vpin_data2)
        assert signal2 is None
        
        # Third signal after cooldown should generate
        vpin_data3 = sample_vpin_data(0.9, bucket_id=16)
        signal3 = strategy.on_vpin_update(vpin_data3)
        assert signal3 is not None
    
    def test_risk_off_mode(self, sample_vpin_data):
        """Test risk-off mode generates CLOSE on high VPIN."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='risk_off',
            cooldown_buckets=0
        )
        
        vpin_data = sample_vpin_data(0.85, bucket_id=10)
        signal = strategy.on_vpin_update(vpin_data)
        
        assert signal is not None
        assert signal.direction == SignalDirection.CLOSE

    def test_momentum_uses_directional_vpin_sign(self):
        """Momentum mode should follow directional VPIN sign when available."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode="momentum",
            cooldown_buckets=0,
        )
        vpin_data = VPINData(
            timestamp=datetime.now(timezone.utc),
            bucket_id=10,
            vpin=0.85,
            vpin_cdf=0.9,
            window_start_bucket=0,
            window_end_bucket=10,
            total_volume_in_window=1000.0,
            total_imbalance_in_window=300.0,
            net_order_imbalance_in_window=-120.0,
            directional_vpin=-0.12,
        )

        signal = strategy.on_vpin_update(vpin_data)

        assert signal is not None
        assert signal.direction == SignalDirection.SHORT
        assert signal.metadata["directional_vpin"] == pytest.approx(-0.12)
    
    def test_get_state(self, sample_vpin_data):
        """Test get_state returns complete state."""
        strategy = VPINThresholdStrategy(
            upper_threshold=0.7,
            lower_threshold=0.3,
            mode='mean_reversion'
        )
        
        state = strategy.get_state()
        
        assert state['name'] == 'VPINThreshold'
        assert state['mode'] == 'mean_reversion'
        assert state['upper_threshold'] == 0.7
        assert state['lower_threshold'] == 0.3
        assert 'is_active' in state
        assert 'signal_stats' in state
    
    def test_on_trade_no_signal(self):
        """Test on_trade returns None (strategy only uses VPIN)."""
        strategy = VPINThresholdStrategy()
        
        trade = TradeData(
            timestamp=datetime.now(timezone.utc),
            price=50000.0,
            quantity=1.0,
            side='buy'
        )
        
        signal = strategy.on_trade(trade)
        assert signal is None
        assert strategy.trade_count == 1
    
    def test_strategy_reset(self, sample_vpin_data):
        """Test strategy reset clears state."""
        strategy = VPINThresholdStrategy(cooldown_buckets=0)
        
        # Generate a signal
        vpin_data = sample_vpin_data(0.85, bucket_id=10)
        strategy.on_vpin_update(vpin_data)
        
        assert len(strategy.signal_history) > 0
        
        # Reset
        strategy.reset()
        
        assert len(strategy.signal_history) == 0
        assert strategy.last_signal is None
        assert strategy.last_vpin is None


class TestBaseStrategyInterface:
    """Test BaseStrategy abstract interface."""
    
    def test_cannot_instantiate_abstract(self):
        """Test BaseStrategy cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseStrategy()
    
    def test_concrete_implementation(self):
        """Test a concrete implementation works."""
        strategy = VPINThresholdStrategy()
        
        # Should have all required methods
        assert hasattr(strategy, 'on_vpin_update')
        assert hasattr(strategy, 'on_trade')
        assert hasattr(strategy, 'get_state')
        assert callable(strategy.on_vpin_update)
        assert callable(strategy.on_trade)
        assert callable(strategy.get_state)
    
    def test_lifecycle_methods(self):
        """Test start/stop lifecycle methods."""
        strategy = VPINThresholdStrategy()
        
        assert strategy.is_active is False
        
        strategy.start()
        assert strategy.is_active is True
        
        strategy.stop()
        assert strategy.is_active is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
