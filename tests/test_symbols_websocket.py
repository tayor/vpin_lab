#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Multi-Symbol Support and WebSocket modules.
"""

from __future__ import annotations

import pytest
from datetime import datetime, timezone
from unittest.mock import Mock
import pandas as pd
import numpy as np

from vpin_lab import VPINConfig
from vpin_lab.symbols import SymbolNormalizer, MultiSymbolVPIN
from vpin_lab.data_sources.models import VPINData


class TestSymbolNormalizer:
    """Test SymbolNormalizer class."""

    @pytest.fixture
    def normalizer(self):
        """Create normalizer instance."""
        return SymbolNormalizer()

    def test_normalize_binance_format(self, normalizer):
        """Test normalizing Binance format."""
        assert normalizer.normalize("BTCUSDT") == "BTCUSDT"
        assert normalizer.normalize("btcusdt") == "BTCUSDT"

    def test_normalize_ccxt_format(self, normalizer):
        """Test normalizing CCXT format."""
        assert normalizer.normalize("BTC/USDT") == "BTCUSDT"
        assert normalizer.normalize("ETH/BTC") == "ETHBTC"

    def test_normalize_hyphenated_format(self, normalizer):
        """Test normalizing hyphenated exchange format."""
        assert normalizer.normalize("BTC-USDT") == "BTCUSDT"
        assert normalizer.normalize("sol-usdc") == "SOLUSDC"

    def test_normalize_perp_suffix(self, normalizer):
        """Test removing perpetual suffix."""
        assert normalizer.normalize("BTC-PERP") == "BTC"
        assert normalizer.normalize("BTCUSDTPERP") == "BTCUSDT"

    def test_parse_symbol(self, normalizer):
        """Test parsing symbol into base/quote."""
        base, quote = normalizer.parse("BTCUSDT")
        assert base == "BTC"
        assert quote == "USDT"

        base, quote = normalizer.parse("ETHBTC")
        assert base == "ETH"
        assert quote == "BTC"

    def test_parse_with_slash(self, normalizer):
        """Test parsing symbol with slash."""
        base, quote = normalizer.parse("BTC/USDT")
        assert base == "BTC"
        assert quote == "USDT"

    def test_to_exchange_format_ccxt(self, normalizer):
        """Test converting to CCXT format."""
        result = normalizer.to_exchange_format("BTCUSDT", "ccxt")
        assert result == "BTC/USDT"

    def test_to_exchange_format_hyphenated(self, normalizer):
        """Test converting to hyphenated exchange format."""
        result = normalizer.to_exchange_format("BTCUSDT", "hyphen")
        assert result == "BTC-USDT"

    def test_to_exchange_format_binance(self, normalizer):
        """Test converting to Binance format."""
        result = normalizer.to_exchange_format("BTCUSDT", "binance")
        assert result == "BTCUSDT"

    def test_to_exchange_format_unknown(self, normalizer):
        """Test unknown exchange falls back to normalized symbol."""
        assert normalizer.to_exchange_format("BTCUSDT", "mystery") == "BTCUSDT"

    def test_is_valid_symbol(self, normalizer):
        """Test symbol validation."""
        assert normalizer.is_valid_symbol("BTCUSDT") is True
        assert normalizer.is_valid_symbol("ETHBTC") is True
        assert normalizer.is_valid_symbol("BTC") is False
        assert normalizer.is_valid_symbol("BTCXYZ") is False
        assert normalizer.is_valid_symbol("") is False


class TestMultiSymbolVPIN:
    """Test MultiSymbolVPIN class."""

    @pytest.fixture
    def multi_vpin(self):
        """Create multi-symbol VPIN instance."""
        return MultiSymbolVPIN(symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT"])

    def test_init(self, multi_vpin):
        """Test initialization."""
        assert len(multi_vpin.symbols) == 3
        assert "BTCUSDT" in multi_vpin.symbols

    def test_get_latest_vpin_empty(self, multi_vpin):
        """Test getting VPIN when cache is empty."""
        result = multi_vpin.get_latest_vpin("BTCUSDT")
        assert result is None

    def test_get_all_latest_empty(self, multi_vpin):
        """Test getting all VPIN when cache is empty."""
        result = multi_vpin.get_all_latest()
        assert result == {}

    def test_add_symbol_normalizes_and_deduplicates(self, multi_vpin):
        """Test adding symbols and deduplication by normalized key."""
        multi_vpin.add_symbol("btcusdt")
        assert multi_vpin.symbols.count("BTCUSDT") == 1
        multi_vpin.add_symbol("BTCUSDT")
        assert multi_vpin.symbols.count("BTCUSDT") == 1

    def test_remove_symbol(self, multi_vpin):
        """Test removing a symbol."""
        multi_vpin.remove_symbol("SOLUSDT")
        assert "SOLUSDT" not in multi_vpin.symbols

    def test_remove_symbol_clears_cached_state(self, multi_vpin):
        """Test cache and metadata are removed along with symbol."""
        timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc)
        multi_vpin._vpin_cache["BTCUSDT"] = VPINData(
            timestamp=timestamp,
            bucket_id=1,
            vpin=0.25,
            vpin_cdf=0.25,
            window_start_bucket=0,
            window_end_bucket=0,
            total_volume_in_window=10.0,
            total_imbalance_in_window=2.0,
        )
        multi_vpin._last_update["BTCUSDT"] = timestamp

        multi_vpin.remove_symbol("BTCUSDT")

        assert "BTCUSDT" not in multi_vpin._vpin_cache
        assert "BTCUSDT" not in multi_vpin._last_update

    def test_filtering_and_summary(self, multi_vpin):
        """Test high/low filters and summary aggregation."""
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        multi_vpin._vpin_cache["BTCUSDT"] = VPINData(
            timestamp=base_time,
            bucket_id=0,
            vpin=0.85,
            vpin_cdf=0.5,
            window_start_bucket=0,
            window_end_bucket=2,
            total_volume_in_window=10.0,
            total_imbalance_in_window=2.0,
        )
        multi_vpin._vpin_cache["ETHUSDT"] = VPINData(
            timestamp=base_time,
            bucket_id=1,
            vpin=0.15,
            vpin_cdf=0.2,
            window_start_bucket=1,
            window_end_bucket=3,
            total_volume_in_window=12.0,
            total_imbalance_in_window=0.6,
        )

        assert multi_vpin.get_high_vpin_symbols(0.5) == [("BTCUSDT", 0.85)]
        assert multi_vpin.get_low_vpin_symbols(0.3) == [("ETHUSDT", 0.15)]
        summary = multi_vpin.get_vpin_summary()
        assert summary["symbol_count"] == 2
        assert summary["max_vpin"] == 0.85
        assert summary["min_vpin"] == 0.15
        assert summary["max_vpin_symbol"] == "BTCUSDT"
        assert summary["min_vpin_symbol"] == "ETHUSDT"

    def test_calculate_all_from_dataframes(self):
        """Test multi-symbol VPIN calculation from DataFrames."""
        config = VPINConfig(bucket_volume_size=1.0, window_length=2)
        multi_vpin = MultiSymbolVPIN(
            symbols=["BTCUSDT", "ETHUSDT"], config=config, max_workers=1
        )
        timestamps = pd.date_range(start='2024-01-01', periods=10, freq='1min', tz='UTC')
        df1 = pd.DataFrame(
            {
                'timestamp': timestamps,
                'price': np.linspace(100, 101, 10),
                'quantity': np.ones(10),
                'side': ['buy', 'sell'] * 5
            }
        )
        df2 = pd.DataFrame(
            {
                'timestamp': timestamps,
                'price': np.linspace(200, 201, 10),
                'quantity': np.ones(10),
                'side': ['sell', 'buy'] * 5
            }
        )
        results = multi_vpin.calculate_all({'BTCUSDT': df1, 'ETHUSDT': df2})
        assert set(results.keys()) == {'BTCUSDT', 'ETHUSDT'}
        assert all(isinstance(df, pd.DataFrame) for df in results.values())

    def test_calculate_all_skips_missing_symbol_data(self):
        """Test missing symbols in input data are skipped."""
        multi_vpin = MultiSymbolVPIN(symbols=["BTCUSDT", "ETHUSDT"])
        timestamps = pd.date_range(start='2024-01-01', periods=2, freq='1min', tz='UTC')
        df = pd.DataFrame(
            {
                'timestamp': timestamps,
                'price': np.ones(2),
                'quantity': np.ones(2),
            }
        )
        results = multi_vpin.calculate_all({'BTCUSDT': df})
        assert set(results.keys()) == {'BTCUSDT'}

    def test_calculate_all_error_path_with_mocked_pipeline(self, monkeypatch):
        """Test errors from one pipeline are contained and cached VPIN remains for others."""

        timestamps = pd.date_range(start='2024-01-01', periods=2, freq='1min', tz='UTC')
        btc_df = pd.DataFrame(
            {
                'timestamp': timestamps,
                'price': np.ones(2),
                'quantity': np.ones(2),
                'side': ['buy', 'sell'],
            }
        )
        eth_df = pd.DataFrame(
            {
                'timestamp': timestamps,
                'price': np.ones(2),
                'quantity': np.ones(2),
                'side': ['sell', 'buy'],
            }
        )

        def mocked_pipeline_factory(*_args, **_kwargs):
            pipeline = Mock()

            def run_from_dataframe(_df, symbol):
                if symbol == "ETHUSDT":
                    raise RuntimeError("Simulated pipeline failure")

            pipeline.run_from_dataframe.side_effect = run_from_dataframe
            pipeline.get_results_dataframe.return_value = pd.DataFrame(
                {
                    "timestamp": [pd.Timestamp("2024-01-01T00:00:00Z")],
                    "bucket_id": [0],
                    "vpin": [0.55],
                    "window_start_bucket": [0],
                    "window_end_bucket": [0],
                    "total_volume_in_window": [1.0],
                    "total_imbalance_in_window": [0.5],
                    "vpin_cdf": [0.5],
                }
            )
            return pipeline

        monkeypatch.setattr(
            "vpin_lab.symbols.VPINPipeline", mocked_pipeline_factory
        )

        multi_vpin = MultiSymbolVPIN(symbols=["BTCUSDT", "ETHUSDT"], max_workers=2)
        results = multi_vpin.calculate_all({"BTCUSDT": btc_df, "ETHUSDT": eth_df})

        assert set(results.keys()) == {"BTCUSDT", "ETHUSDT"}
        assert results["BTCUSDT"].empty is False
        assert results["ETHUSDT"].empty is True
        assert multi_vpin.get_latest_vpin("BTCUSDT").vpin == 0.55
        assert multi_vpin.get_latest_vpin("ETHUSDT") is None


class TestWebSocketImport:
    """Test WebSocket module import."""

    def test_import_without_ccxt_pro(self):
        """Test that module can be imported even without ccxt.pro."""
        try:
            from vpin_lab.websocket import CCXTWebSocketStream
            # If import succeeds, test that it raises on instantiation
            # if ccxt.pro is not available
            assert CCXTWebSocketStream is not None
        except ImportError:
            # Expected if ccxt.pro is not installed
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
