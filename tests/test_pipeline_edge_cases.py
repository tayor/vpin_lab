#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Edge case tests for VPINPipeline.

Tests boundary conditions and edge cases for the VPIN pipeline.
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

from vpin_lab import VPINConfig, VPINPipeline
from vpin_lab.core.trade_classifier.tick_rule import TickRuleClassifier
from vpin_lab.exceptions import PipelineError


class TestVPINPipelineEdgeCases:
    """Test edge cases for VPINPipeline."""
    
    @pytest.fixture
    def sample_trade_data(self):
        """Create sample trade data for testing."""
        np.random.seed(42)
        n_trades = 500
        
        base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
        timestamps = [base_time + timedelta(seconds=i) for i in range(n_trades)]
        
        data = {
            'timestamp': [int(t.timestamp() * 1000) for t in timestamps],
            'price': np.random.uniform(100, 110, n_trades),
            'quantity': np.random.uniform(1, 10, n_trades),
            'side': np.random.choice(['buy', 'sell'], n_trades)
        }
        
        return pd.DataFrame(data)
    
    def test_tiny_bucket_size(self, sample_trade_data):
        """Test pipeline with very small bucket size."""
        config = VPINConfig(
            bucket_volume_size=1.0,  # Very small
            window_length=5
        )
        pipeline = VPINPipeline(config=config)
        
        result = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
        
        assert result is not None
        # Many buckets expected with tiny size
        assert result.total_buckets > 100
    
    def test_large_bucket_size(self, sample_trade_data):
        """Test pipeline with bucket size larger than total volume."""
        config = VPINConfig(
            bucket_volume_size=100000.0,  # Very large
            window_length=5
        )
        pipeline = VPINPipeline(config=config)
        
        result = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
        
        assert result is not None
        # Should still produce some result
        assert result.total_trades > 0
    
    def test_window_length_one(self, sample_trade_data):
        """Test pipeline with window length of 1."""
        config = VPINConfig(
            bucket_volume_size=50.0,
            window_length=1  # Minimum window
        )
        pipeline = VPINPipeline(config=config)
        
        result = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
        
        assert result is not None
        assert len(result.vpin_values) > 0
    
    def test_window_length_equal_buckets(self, sample_trade_data):
        """Test with window length equal to number of buckets."""
        config = VPINConfig(
            bucket_volume_size=500.0,  # Large buckets
            window_length=50  # Likely more than buckets
        )
        pipeline = VPINPipeline(config=config)
        
        result = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
        
        # Should handle gracefully
        assert result is not None
    
    def test_pipeline_reset(self, sample_trade_data):
        """Test that pipeline can be reset and re-run."""
        config = VPINConfig(bucket_volume_size=50.0, window_length=5)
        pipeline = VPINPipeline(config=config)
        
        # First run
        result1 = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
        
        # Reset and run again
        pipeline.reset()
        result2 = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
        
        # Results should be identical
        assert result1.total_trades == result2.total_trades
        assert result1.total_buckets == result2.total_buckets
        assert abs(result1.mean_vpin - result2.mean_vpin) < 0.001

    def test_classifier_selection_does_not_leak_across_runs(self):
        """Side-driven classifier override should not persist across runs."""
        config = VPINConfig(bucket_volume_size=2.0, window_length=1, classifier_type="tick_rule")
        pipeline = VPINPipeline(config=config)

        with_side = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="s", tz="UTC"),
                "price": [100.0, 101.0, 102.0, 103.0],
                "quantity": [1.0, 1.0, 1.0, 1.0],
                "side": ["buy", "sell", "buy", "sell"],
            }
        )
        pipeline.run_from_dataframe(with_side, symbol="TEST")
        assert isinstance(pipeline.trade_classifier, TickRuleClassifier)

        without_side = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-02", periods=4, freq="s", tz="UTC"),
                "price": [100.0, 101.0, 102.0, 103.0],
                "quantity": [1.0, 1.0, 1.0, 1.0],
            }
        )
        pipeline.run_from_dataframe(without_side, symbol="TEST")
        assert (pipeline.classified_data["buy_volume"] != pipeline.classified_data["sell_volume"]).any()
    
    def test_duplicate_timestamps(self):
        """Test handling of duplicate timestamps."""
        # Create data with duplicate timestamps
        data = {
            'timestamp': [1000, 1000, 1000, 2000, 2000, 3000],
            'price': [100, 101, 102, 103, 104, 105],
            'quantity': [10, 10, 10, 10, 10, 10],
            'side': ['buy', 'sell', 'buy', 'sell', 'buy', 'sell']
        }
        df = pd.DataFrame(data)
        
        config = VPINConfig(bucket_volume_size=20.0, window_length=3)
        pipeline = VPINPipeline(config=config)
        result = pipeline.run_from_dataframe(df, symbol="TEST")
        assert result is not None
        assert result.total_trades == 6
    
    def test_all_buy_trades(self):
        """Test with all buy trades (extreme imbalance)."""
        data = {
            'timestamp': list(range(0, 100000, 1000)),
            'price': [100] * 100,
            'quantity': [10] * 100,
            'side': ['buy'] * 100
        }
        df = pd.DataFrame(data)
        
        config = VPINConfig(bucket_volume_size=50.0, window_length=5)
        pipeline = VPINPipeline(config=config)
        result = pipeline.run_from_dataframe(df, symbol="TEST")
        assert result is not None
        assert result.mean_vpin >= 0.9
    
    def test_all_sell_trades(self):
        """Test with all sell trades (extreme imbalance)."""
        data = {
            'timestamp': list(range(0, 100000, 1000)),
            'price': [100] * 100,
            'quantity': [10] * 100,
            'side': ['sell'] * 100
        }
        df = pd.DataFrame(data)
        
        config = VPINConfig(bucket_volume_size=50.0, window_length=5)
        pipeline = VPINPipeline(config=config)
        result = pipeline.run_from_dataframe(df, symbol="TEST")
        assert result is not None
        assert result.mean_vpin >= 0.9
    
    def test_single_trade(self):
        """Test with a single trade."""
        data = {
            'timestamp': [1000],
            'price': [100.0],
            'quantity': [10.0],
            'side': ['buy']
        }
        df = pd.DataFrame(data)
        
        config = VPINConfig(bucket_volume_size=50.0, window_length=5)
        pipeline = VPINPipeline(config=config)
        result = pipeline.run_from_dataframe(df, symbol="TEST")
        assert result is not None
        assert result.total_trades == 1

    def test_start_end_date_filtering(self, sample_trade_data):
        """Test run_from_dataframe respects start/end filters and returns exact bounds."""
        base_time = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        timestamps = [base_time + timedelta(seconds=i) for i in range(180)]
        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "price": [100.0] * len(timestamps),
                "quantity": [1.0] * len(timestamps),
                "side": ["buy" if i % 2 == 0 else "sell" for i in range(len(timestamps))],
            }
        )

        pipeline = VPINPipeline(
            config=VPINConfig(bucket_volume_size=20.0, window_length=2)
        )
        start = datetime(2024, 1, 1, 0, 0, 30, tzinfo=timezone.utc)
        end = datetime(2024, 1, 1, 0, 1, 0, tzinfo=timezone.utc)

        result = pipeline.run_from_dataframe(
            df, symbol="TEST", start_date=start, end_date=end
        )
        result_df = pipeline.get_results_dataframe()

        assert result.total_trades == 31
        assert result.start_time == start
        assert result.end_time == end
        assert not result_df.empty
        assert pd.to_datetime(result_df["timestamp"]).min() >= pd.Timestamp(start)
        assert pd.to_datetime(result_df["timestamp"]).max() <= pd.Timestamp(end)

    def test_run_invalid_date_order(self, sample_trade_data):
        """Test invalid date ranges are rejected before processing."""
        df = sample_trade_data

        pipeline = VPINPipeline(config=VPINConfig(bucket_volume_size=20.0, window_length=2))
        start = datetime(2024, 1, 1, 0, 10, 0, tzinfo=timezone.utc)
        end = datetime(2024, 1, 1, 0, 5, 0, tzinfo=timezone.utc)

        with pytest.raises(PipelineError):
            pipeline.run_from_dataframe(df, symbol="TEST", start_date=start, end_date=end)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
