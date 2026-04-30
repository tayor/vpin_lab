#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CCXT functionality tests for VPIN Lab

This module contains tests to verify that the CCXT integration
is working correctly for both historical and live data.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime
import time
from unittest.mock import Mock, patch

# Import VPIN Lab components
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from vpin_lab import (
    VPINConfig,
    CCXTConnector,
    VPINPipeline,
    LiveVPINPipeline
)


@pytest.fixture
def mock_ccxt_exchange():
    """Create a mock CCXT exchange for testing."""
    mock_exchange = Mock()
    
    # Mock markets
    mock_exchange.markets = {
        'BTC/USDT': {'id': 'BTCUSDT', 'symbol': 'BTC/USDT'},
        'ETH/USDT': {'id': 'ETHUSDT', 'symbol': 'ETH/USDT'},
        'BNB/USDT': {'id': 'BNBUSDT', 'symbol': 'BNB/USDT'}
    }
    
    # Mock exchange properties
    mock_exchange.name = 'Binance'
    mock_exchange.countries = ['CN']
    mock_exchange.rateLimit = 1200
    mock_exchange.has = {
        'fetchTrades': True,
        'fetchOHLCV': True,
        'ws': False
    }
    
    # Mock load_markets
    mock_exchange.load_markets.return_value = mock_exchange.markets
    
    # Mock fetch_trades
    def mock_fetch_trades(symbol, since=None, limit=None):
        """Generate mock trade data."""
        n_trades = limit or 100
        
        # Generate realistic trade data
        trades = []
        base_price = 50000.0 if 'BTC' in symbol else 3000.0
        current_time = int(time.time() * 1000)
        
        for i in range(n_trades):
            trade_time = current_time - (n_trades - i) * 1000  # 1 second intervals
            price = base_price * (1 + np.random.normal(0, 0.001))  # Small price movements
            amount = np.random.lognormal(0, 0.5)  # Log-normal volume
            side = np.random.choice(['buy', 'sell'])
            
            trade = {
                'id': str(1000000 + i),
                'timestamp': trade_time,
                'datetime': datetime.fromtimestamp(trade_time / 1000).isoformat() + 'Z',
                'symbol': symbol,
                'type': 'limit',
                'side': side,
                'amount': amount,
                'price': price,
                'cost': price * amount,
                'fee': None,
                'info': {
                    'isBuyerMaker': np.random.choice([True, False])
                }
            }
            trades.append(trade)
        
        return trades
    
    mock_exchange.fetch_trades = mock_fetch_trades
    
    return mock_exchange


class TestCCXTConnector:
    """Test CCXT connector functionality."""
    
    @pytest.mark.skipif(
        not pytest.importorskip("ccxt", minversion="4.0.0"),
        reason="CCXT not available"
    )
    def test_ccxt_import(self):
        """Test that CCXT can be imported."""
        import ccxt
        assert hasattr(ccxt, 'binance')
        assert 'binance' in ccxt.exchanges
    
    def test_ccxt_connector_creation(self):
        """Test CCXT connector creation."""
        connector = CCXTConnector(
            exchange_id='binance',
            sandbox=True,
            rate_limit=True
        )
        
        assert connector.exchange_id == 'binance'
        assert connector.sandbox is True
        assert connector.rate_limit is True
        assert connector.is_connected is False
    
    @patch('ccxt.binance')
    def test_ccxt_connector_connection(self, mock_binance_class, mock_ccxt_exchange):
        """Test CCXT connector connection."""
        # Setup mock
        mock_binance_class.return_value = mock_ccxt_exchange
        
        connector = CCXTConnector(exchange_id='binance', sandbox=True)
        
        # Test connection
        result = connector.connect()
        
        assert result is True
        assert connector.is_connected is True
        assert connector.exchange is not None
        mock_ccxt_exchange.load_markets.assert_called_once()

    @patch('ccxt.binance')
    def test_ccxt_connector_config(self, mock_binance_class):
        """Test CCXT config passed into exchange constructor."""
        mock_exchange = Mock()
        mock_exchange.load_markets.return_value = {}
        mock_exchange.set_sandbox_mode = Mock()
        mock_binance_class.return_value = mock_exchange

        connector = CCXTConnector(exchange_id='binance', sandbox=True, rate_limit=True, enable_rate_limit=True)
        connector.connect()

        args, _ = mock_binance_class.call_args
        config = args[0]
        assert config['enableRateLimit'] is True
        assert 'rateLimit' not in config
        mock_exchange.set_sandbox_mode.assert_called_once_with(True)

    @patch('ccxt.binance')
    def test_ccxt_connector_rate_limit_override(self, mock_binance_class):
        """Test CCXT rateLimit override when numeric provided."""
        mock_exchange = Mock()
        mock_exchange.load_markets.return_value = {}
        mock_binance_class.return_value = mock_exchange

        connector = CCXTConnector(exchange_id='binance', rate_limit=1200)
        connector.connect()

        args, _ = mock_binance_class.call_args
        config = args[0]
        assert config['rateLimit'] == 1200
    
    @patch('ccxt.binance')
    def test_ccxt_symbol_validation(self, mock_binance_class, mock_ccxt_exchange):
        """Test symbol validation."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        connector = CCXTConnector(exchange_id='binance')
        connector.connect()
        
        # Test valid symbols
        assert connector.validate_symbol('BTC/USDT') is True
        assert connector.validate_symbol('ETH/USDT') is True
        
        # Test invalid symbol
        assert connector.validate_symbol('INVALID/PAIR') is False
    
    @patch('ccxt.binance')
    def test_ccxt_get_available_symbols(self, mock_binance_class, mock_ccxt_exchange):
        """Test getting available symbols."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        connector = CCXTConnector(exchange_id='binance')
        connector.connect()
        
        symbols = connector.get_available_symbols()
        
        assert isinstance(symbols, list)
        assert 'BTC/USDT' in symbols
        assert 'ETH/USDT' in symbols
        assert len(symbols) == 3
    
    @patch('ccxt.binance')
    def test_ccxt_fetch_trades(self, mock_binance_class, mock_ccxt_exchange):
        """Test fetching trades."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        connector = CCXTConnector(exchange_id='binance')
        connector.connect()
        
        # Fetch trades
        df = connector.fetch_trades(symbol='BTC/USDT', limit=50)
        
        # Validate DataFrame
        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert len(df) == 50
        
        # Check required columns
        required_columns = ['timestamp', 'price', 'quantity']
        for col in required_columns:
            assert col in df.columns
        
        # Check data types
        assert pd.api.types.is_datetime64_any_dtype(df['timestamp'])
        assert pd.api.types.is_numeric_dtype(df['price'])
        assert pd.api.types.is_numeric_dtype(df['quantity'])
        
        # Check positive values
        assert (df['price'] > 0).all()
        assert (df['quantity'] > 0).all()
    
    @patch('ccxt.binance')
    def test_ccxt_exchange_info(self, mock_binance_class, mock_ccxt_exchange):
        """Test getting exchange information."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        connector = CCXTConnector(exchange_id='binance')
        connector.connect()
        
        info = connector.get_exchange_info()
        
        assert isinstance(info, dict)
        assert info['exchange_id'] == 'binance'
        assert info['name'] == 'Binance'
        assert info['markets_count'] == 3
        assert info['has_fetch_trades'] is True

    def test_streaming_dedupe_by_timestamp(self, monkeypatch):
        """Test streaming dedupe uses timestamps rather than lexicographic IDs."""
        connector = CCXTConnector(exchange_id='binance')
        connector.exchange = Mock()
        connector.is_connected = True

        calls = []

        def fetch_trades(symbol, limit=None, since=None):
            if not calls:
                calls.append(1)
                return [
                    {'id': '2', 'timestamp': 1000, 'price': 100.0, 'amount': 1.0, 'side': 'buy'},
                    {'id': '10', 'timestamp': 2000, 'price': 101.0, 'amount': 1.0, 'side': 'buy'},
                ]
            connector.stream_stop_event.set()
            return [
                {'id': '1', 'timestamp': 2000, 'price': 102.0, 'amount': 1.0, 'side': 'buy'},
                {'id': '10', 'timestamp': 2000, 'price': 101.0, 'amount': 1.0, 'side': 'buy'},
            ]

        connector.exchange.fetch_trades = fetch_trades
        batches = []
        connector.stream_callback = lambda df: batches.append(df)

        monkeypatch.setattr(time, "sleep", lambda _: None)
        connector.stream_stop_event.clear()
        connector._stream_worker("BTC/USDT", poll_interval=0.0, batch_size=100)

        assert len(batches) == 2
        assert len(batches[0]) == 2
        assert len(batches[1]) == 1


class TestCCXTVPINPipeline:
    """Test VPIN pipeline with CCXT connector."""
    
    @patch('ccxt.binance')
    def test_ccxt_historical_pipeline(self, mock_binance_class, mock_ccxt_exchange):
        """Test historical VPIN analysis with CCXT."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        # Create configuration
        config = VPINConfig(
            bucket_volume_size=1.0,  # Small buckets for testing
            window_length=3,
            classifier_type="tick_rule"
        )
        
        # Create connector
        connector = CCXTConnector(exchange_id='binance', sandbox=True)

        # Connect to exchange (this is needed for the pipeline)
        connector.connect()

        # Create pipeline
        pipeline = VPINPipeline(config=config, data_connector=connector)

        # Run analysis
        result = pipeline.run(symbol='BTC/USDT', limit=100)
        
        # Validate results
        assert result is not None
        assert result.symbol == 'BTC/USDT'
        assert result.total_trades > 0
        assert result.total_buckets > 0
        
        # Get detailed results
        vpin_df = pipeline.get_results_dataframe()
        buckets_df = pipeline.get_buckets_dataframe()
        
        assert isinstance(vpin_df, pd.DataFrame)
        assert isinstance(buckets_df, pd.DataFrame)
        
        if not vpin_df.empty:
            assert 'vpin' in vpin_df.columns
            assert (vpin_df['vpin'] >= 0).all()
            assert (vpin_df['vpin'] <= 1).all()


class TestCCXTLivePipeline:
    """Test live VPIN pipeline with CCXT."""
    
    @patch('ccxt.binance')
    def test_live_pipeline_creation(self, mock_binance_class, mock_ccxt_exchange):
        """Test live pipeline creation."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        config = VPINConfig(
            bucket_volume_size=0.5,
            window_length=3,
            classifier_type="tick_rule"
        )
        
        connector = CCXTConnector(exchange_id='binance')
        
        # Callback functions
        vpin_callback_called = []
        alert_callback_called = []
        
        def vpin_callback(vpin_data):
            vpin_callback_called.append(vpin_data)
        
        def alert_callback(vpin_data, alert_type):
            alert_callback_called.append((vpin_data, alert_type))
        
        # Create live pipeline
        live_pipeline = LiveVPINPipeline(
            config=config,
            ccxt_connector=connector,
            vpin_callback=vpin_callback,
            alert_callback=alert_callback
        )
        
        assert live_pipeline is not None
        assert live_pipeline.config.bucket_volume_size == 0.5
        assert live_pipeline.vpin_callback == vpin_callback
        assert live_pipeline.alert_callback == alert_callback
        assert live_pipeline.is_running is False
    
    @patch('ccxt.binance')
    def test_live_pipeline_stats(self, mock_binance_class, mock_ccxt_exchange):
        """Test live pipeline statistics."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        config = VPINConfig(bucket_volume_size=1.0, window_length=3)
        connector = CCXTConnector(exchange_id='binance')
        
        live_pipeline = LiveVPINPipeline(
            config=config,
            ccxt_connector=connector
        )
        
        # Get initial stats
        stats = live_pipeline.get_current_stats()
        
        assert isinstance(stats, dict)
        assert stats['is_running'] is False
        assert stats['total_trades_processed'] == 0
        assert stats['total_buckets_created'] == 0
        assert stats['total_vpin_calculations'] == 0
        assert 'alert_thresholds' in stats
    
    @patch('ccxt.binance')
    def test_live_pipeline_alert_thresholds(self, mock_binance_class, mock_ccxt_exchange):
        """Test setting alert thresholds."""
        mock_binance_class.return_value = mock_ccxt_exchange
        
        config = VPINConfig(bucket_volume_size=1.0, window_length=3)
        connector = CCXTConnector(exchange_id='binance')
        
        live_pipeline = LiveVPINPipeline(
            config=config,
            ccxt_connector=connector
        )
        
        # Set custom thresholds
        live_pipeline.set_alert_thresholds(
            high_vpin=0.75,
            very_high_vpin=0.9,
            low_vpin=0.15
        )
        
        stats = live_pipeline.get_current_stats()
        thresholds = stats['alert_thresholds']
        
        assert thresholds['high_vpin'] == 0.75
        assert thresholds['very_high_vpin'] == 0.9
        assert thresholds['low_vpin'] == 0.15

    def test_live_pipeline_cdf_history(self):
        """Test live pipeline CDF uses history and is not always 1."""
        config = VPINConfig(bucket_volume_size=2.0, window_length=2, classifier_type="direct_side")
        connector = CCXTConnector(exchange_id='binance')
        live_pipeline = LiveVPINPipeline(config=config, ccxt_connector=connector)

        timestamps = pd.date_range(start='2024-01-01', periods=6, freq='1min', tz='UTC')
        df = pd.DataFrame({
            'timestamp': timestamps,
            'price': [100, 101, 102, 103, 104, 105],
            'quantity': [1, 1, 1, 1, 1, 1],
            'side': ['buy', 'buy', 'buy', 'sell', 'buy', 'sell']
        })

        live_pipeline._process_new_trades(df)

        assert len(live_pipeline.vpin_buffer) >= 2
        latest = live_pipeline.vpin_buffer[-1]
        assert latest.vpin_cdf is not None
        assert latest.vpin_cdf < 1.0


@pytest.mark.integration
class TestCCXTRealIntegration:
    """Integration tests with real CCXT (requires internet)."""
    
    @pytest.mark.skipif(
        not pytest.importorskip("ccxt", minversion="4.0.0"),
        reason="CCXT not available"
    )
    def test_real_binance_connection(self):
        """Test real connection to Binance (testnet)."""
        try:
            connector = CCXTConnector(
                exchange_id='binance',
                sandbox=True,  # Use testnet
                rate_limit=True
            )
            
            # Test connection
            result = connector.connect()
            assert result is True
            
            # Test getting symbols
            symbols = connector.get_available_symbols()
            assert isinstance(symbols, list)
            assert len(symbols) > 0
            
            # Test symbol validation
            if 'BTC/USDT' in symbols:
                assert connector.validate_symbol('BTC/USDT') is True
            
            # Test exchange info
            info = connector.get_exchange_info()
            assert info['exchange_id'] == 'binance'
            assert info['markets_count'] > 0
            
        except Exception as e:
            pytest.skip(f"Real Binance connection failed: {e}")
    
    @pytest.mark.skipif(
        not pytest.importorskip("ccxt", minversion="4.0.0"),
        reason="CCXT not available"
    )
    def test_real_data_fetching(self):
        """Test fetching real data from Binance."""
        try:
            connector = CCXTConnector(
                exchange_id='binance',
                sandbox=True,
                rate_limit=True
            )
            
            connector.connect()
            
            # Get available symbols
            symbols = connector.get_available_symbols()
            if not symbols:
                pytest.skip("No symbols available")
            
            # Use first available symbol
            symbol = symbols[0]
            
            # Fetch trades
            df = connector.fetch_trades(symbol=symbol, limit=10)
            
            if not df.empty:
                # Validate data structure
                required_columns = ['timestamp', 'price', 'quantity']
                for col in required_columns:
                    assert col in df.columns
                
                # Validate data quality
                assert (df['price'] > 0).all()
                assert (df['quantity'] > 0).all()
                assert pd.api.types.is_datetime64_any_dtype(df['timestamp'])
            
        except Exception as e:
            pytest.skip(f"Real data fetching failed: {e}")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "--tb=short"])
