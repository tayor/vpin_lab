#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for PerformanceMetrics.

Tests for performance metrics calculations.
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timezone

from vpin_lab.analysis.metrics import PerformanceMetrics, TradeRecord


class TestTradeRecord:
    """Test TradeRecord model."""
    
    def test_trade_record_creation(self):
        """Test basic trade record creation."""
        trade = TradeRecord(
            entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            exit_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
            symbol="BTCUSDT",
            side="long",
            entry_price=50000.0,
            exit_price=51000.0,
            quantity=1.0,
            pnl=1000.0,
            pnl_percent=2.0
        )
        
        assert trade.is_winner is True
        assert trade.duration_seconds == 86400  # 1 day
    
    def test_losing_trade(self):
        """Test losing trade detection."""
        trade = TradeRecord(
            entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            exit_time=datetime(2024, 1, 1, 1, tzinfo=timezone.utc),
            symbol="BTCUSDT",
            side="long",
            entry_price=50000.0,
            exit_price=49000.0,
            quantity=1.0,
            pnl=-1000.0,
            pnl_percent=-2.0
        )
        
        assert trade.is_winner is False


class TestPerformanceMetrics:
    """Test PerformanceMetrics class."""
    
    @pytest.fixture
    def metrics(self):
        """Create metrics calculator."""
        return PerformanceMetrics(risk_free_rate=0.02, periods_per_year=252)
    
    @pytest.fixture
    def sample_equity(self):
        """Create sample equity curve."""
        # Simulate a simple growth with some volatility
        np.random.seed(42)
        returns = np.random.normal(0.001, 0.02, 100)  # Daily returns
        equity = 100000 * np.cumprod(1 + returns)
        return pd.Series(equity)
    
    @pytest.fixture
    def sample_trades(self):
        """Create sample trade records."""
        trades = [
            TradeRecord(
                entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                exit_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
                symbol="BTCUSDT",
                side="long",
                entry_price=50000.0,
                exit_price=51000.0,
                quantity=1.0,
                pnl=1000.0,
                pnl_percent=2.0,
                commission=10.0
            ),
            TradeRecord(
                entry_time=datetime(2024, 1, 3, tzinfo=timezone.utc),
                exit_time=datetime(2024, 1, 4, tzinfo=timezone.utc),
                symbol="BTCUSDT",
                side="long",
                entry_price=51000.0,
                exit_price=50500.0,
                quantity=1.0,
                pnl=-500.0,
                pnl_percent=-0.98,
                commission=10.0
            ),
            TradeRecord(
                entry_time=datetime(2024, 1, 5, tzinfo=timezone.utc),
                exit_time=datetime(2024, 1, 6, tzinfo=timezone.utc),
                symbol="BTCUSDT",
                side="short",
                entry_price=50500.0,
                exit_price=49500.0,
                quantity=1.0,
                pnl=1000.0,
                pnl_percent=1.98,
                commission=10.0
            ),
        ]
        return trades
    
    def test_calculate_from_equity_basic(self, metrics, sample_equity):
        """Test basic equity curve calculations."""
        result = metrics.calculate_from_equity(sample_equity)
        
        assert 'total_return' in result
        assert 'sharpe_ratio' in result
        assert 'sortino_ratio' in result
        assert 'max_drawdown' in result
        assert 'volatility' in result
        
        # Values should be reasonable
        assert -1 < result['total_return'] < 10
        assert -5 < result['sharpe_ratio'] < 10
        assert result['max_drawdown'] <= 0
    
    def test_calculate_from_equity_empty(self, metrics):
        """Test empty equity curve."""
        result = metrics.calculate_from_equity([])
        
        assert result['total_return'] == 0.0
        assert result['sharpe_ratio'] == 0.0
    
    def test_calculate_from_trades(self, metrics, sample_trades):
        """Test trade-based calculations."""
        result = metrics.calculate_from_trades(sample_trades)
        
        # Trade counts
        assert result['total_trades'] == 3
        assert result['winning_trades'] == 2
        assert result['losing_trades'] == 1
        
        # Win rate
        assert result['win_rate'] == pytest.approx(2/3, rel=0.01)
        
        # Profit metrics
        assert result['gross_profit'] == 2000.0
        assert result['gross_loss'] == 500.0
        assert result['net_profit'] == 1500.0
        
        # Profit factor
        assert result['profit_factor'] == pytest.approx(4.0, rel=0.01)
        
        # Commission
        assert result['total_commission'] == 30.0

    def test_calculate_from_trades_initial_capital(self, metrics, sample_trades):
        """Test trade-based calculations with custom initial capital."""
        result = metrics.calculate_from_trades(sample_trades, initial_capital=12345.0)
        assert result['initial_capital'] == pytest.approx(12345.0)
    
    def test_calculate_from_trades_dict(self, metrics):
        """Test trade calculation with dict input."""
        trades = [
            {
                'entry_time': datetime(2024, 1, 1, tzinfo=timezone.utc),
                'exit_time': datetime(2024, 1, 2, tzinfo=timezone.utc),
                'symbol': 'BTCUSDT',
                'side': 'long',
                'entry_price': 50000.0,
                'exit_price': 51000.0,
                'quantity': 1.0,
                'pnl': 1000.0,
                'pnl_percent': 2.0
            }
        ]
        
        result = metrics.calculate_from_trades(trades)
        
        assert result['total_trades'] == 1
        assert result['win_rate'] == 1.0
    
    def test_calculate_from_trades_empty(self, metrics):
        """Test empty trades list."""
        result = metrics.calculate_from_trades([])
        
        assert result['total_trades'] == 0
        assert result['win_rate'] == 0.0
    
    def test_sharpe_calculation(self, metrics):
        """Test Sharpe ratio calculation."""
        # Create a simple equity curve
        equity = pd.Series([100, 101, 102, 101.5, 103, 104, 103.5, 105])
        
        result = metrics.calculate_from_equity(equity)
        
        # Should have a positive Sharpe for generally increasing equity
        assert result['sharpe_ratio'] > 0
    
    def test_sortino_calculation(self, metrics):
        """Test Sortino ratio calculation."""
        # Create equity with some downside
        equity = pd.Series([100, 101, 99, 100, 102, 103, 101, 104])
        
        result = metrics.calculate_from_equity(equity)
        
        # Sortino should be defined
        assert 'sortino_ratio' in result
        # Sortino >= Sharpe when there's downside volatility
        # (though this isn't always true depending on data)
    
    def test_drawdown_calculation(self, metrics):
        """Test drawdown calculations."""
        # Create equity with a clear drawdown
        equity = pd.Series([100, 110, 120, 100, 90, 95, 100, 110])
        
        result = metrics.calculate_from_equity(equity)
        
        # Max drawdown should be negative
        assert result['max_drawdown'] < 0
        
        # Max drawdown should be around -25% (120 -> 90)
        assert result['max_drawdown'] == pytest.approx(-0.25, rel=0.01)
    
    def test_win_rate_all_winners(self, metrics):
        """Test win rate with all winning trades."""
        trades = [
            TradeRecord(
                entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                exit_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
                symbol="BTCUSDT",
                side="long",
                entry_price=50000.0,
                exit_price=51000.0,
                quantity=1.0,
                pnl=1000.0,
                pnl_percent=2.0
            )
            for _ in range(5)
        ]
        
        result = metrics.calculate_from_trades(trades)
        
        assert result['win_rate'] == 1.0
        assert result['profit_factor'] == float('inf')
    
    def test_win_rate_all_losers(self, metrics):
        """Test win rate with all losing trades."""
        trades = [
            TradeRecord(
                entry_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                exit_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
                symbol="BTCUSDT",
                side="long",
                entry_price=50000.0,
                exit_price=49000.0,
                quantity=1.0,
                pnl=-1000.0,
                pnl_percent=-2.0
            )
            for _ in range(5)
        ]
        
        result = metrics.calculate_from_trades(trades)
        
        assert result['win_rate'] == 0.0
        assert result['profit_factor'] == 0.0
    
    def test_generate_report(self, metrics, sample_trades):
        """Test report generation."""
        trade_metrics = metrics.calculate_from_trades(sample_trades)
        report = metrics.generate_report(trade_metrics, "Test Report")
        
        assert "Test Report" in report
        assert "Total Return" in report
        assert "Sharpe Ratio" in report
        assert "Win Rate" in report
        assert "Profit Factor" in report


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_single_period_equity(self):
        """Test single period equity curve."""
        metrics = PerformanceMetrics()
        result = metrics.calculate_from_equity([100000])
        
        # Should return empty metrics
        assert result['periods'] == 0
    
    def test_flat_equity(self):
        """Test flat equity curve (no change)."""
        metrics = PerformanceMetrics()
        result = metrics.calculate_from_equity([100, 100, 100, 100])
        
        assert result['total_return'] == 0.0
        assert result['volatility'] == 0.0
        assert result['sharpe_ratio'] == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
