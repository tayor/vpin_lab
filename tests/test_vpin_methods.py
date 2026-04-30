#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VPIN calculation methods tests

This module tests the different VPIN calculation methods to ensure
they work correctly and produce expected results.
"""

import pytest
from datetime import datetime
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from vpin_lab import VPINConfig, VPINCalculator
from vpin_lab.data_sources.models import BucketData


@pytest.fixture
def sample_buckets():
    """Create sample buckets with known volumes for testing."""
    # Create buckets with different actual volumes but same target volume
    target_volume = 100.0
    buckets = []

    # Bucket 1: Exactly target volume
    buckets.append(
        BucketData(
            bucket_id=0,
            start_time=datetime(2023, 1, 1, 9, 0, 0),
            end_time=datetime(2023, 1, 1, 9, 1, 0),
            total_volume=100.0,
            buy_volume=60.0,
            sell_volume=40.0,
            trade_count=10,
            vwap=50000.0,
        )
    )

    # Bucket 2: 50% more than target volume
    buckets.append(
        BucketData(
            bucket_id=1,
            start_time=datetime(2023, 1, 1, 9, 1, 0),
            end_time=datetime(2023, 1, 1, 9, 2, 0),
            total_volume=150.0,
            buy_volume=30.0,
            sell_volume=120.0,
            trade_count=15,
            vwap=50100.0,
        )
    )

    # Bucket 3: 50% less than target volume
    buckets.append(
        BucketData(
            bucket_id=2,
            start_time=datetime(2023, 1, 1, 9, 2, 0),
            end_time=datetime(2023, 1, 1, 9, 3, 0),
            total_volume=50.0,
            buy_volume=35.0,
            sell_volume=15.0,
            trade_count=5,
            vwap=50200.0,
        )
    )

    return buckets, target_volume


class TestVPINMethods:
    """Test different VPIN calculation methods."""

    def test_vpin_method_validation(self):
        """Test VPIN method validation in calculator."""
        # Valid methods should work
        valid_methods = ["actual_volume", "target_volume", "prado_original"]

        for method in valid_methods:
            calculator = VPINCalculator(
                window_length=3, bucket_volume_size=100.0, vpin_method=method
            )
            assert calculator.vpin_method == method

        # Invalid method should raise error
        with pytest.raises(Exception):  # Should raise CalculationError
            VPINCalculator(
                window_length=3, bucket_volume_size=100.0, vpin_method="invalid_method"
            )

    def test_vpin_config_validation(self):
        """Test VPIN method validation in config."""
        # Valid methods should work
        valid_methods = ["actual_volume", "target_volume", "prado_original"]

        for method in valid_methods:
            config = VPINConfig(vpin_method=method)
            assert config.vpin_method == method

        # Invalid method should raise error
        with pytest.raises(ValueError):
            VPINConfig(vpin_method="invalid_method")

    def test_actual_volume_method(self, sample_buckets):
        """Test actual volume VPIN calculation method."""
        buckets, target_volume = sample_buckets

        calculator = VPINCalculator(
            window_length=3,
            bucket_volume_size=target_volume,
            vpin_method="actual_volume",
        )

        vpin_results = calculator.calculate_vpin(buckets)

        assert len(vpin_results) == 1  # Only one window possible with 3 buckets
        vpin_value = vpin_results[0].vpin

        # Calculate expected VPIN manually
        # Order imbalances: |60-40|=20, |30-120|=90, |35-15|=20
        # Total imbalance: 20 + 90 + 20 = 130
        # Total actual volume: 100 + 150 + 50 = 300
        # Expected VPIN: 130 / 300 = 0.4333...

        expected_vpin = 130.0 / 300.0
        assert abs(vpin_value - expected_vpin) < 1e-6

    def test_target_volume_method(self, sample_buckets):
        """Test target volume VPIN calculation method."""
        buckets, target_volume = sample_buckets

        calculator = VPINCalculator(
            window_length=3,
            bucket_volume_size=target_volume,
            vpin_method="target_volume",
        )

        vpin_results = calculator.calculate_vpin(buckets)

        assert len(vpin_results) == 1
        vpin_value = vpin_results[0].vpin

        # Calculate expected VPIN manually
        # Order imbalances: |60-40|=20, |30-120|=90, |35-15|=20
        # Total imbalance: 20 + 90 + 20 = 130
        # Target volume: 3 * 100 = 300
        # Expected VPIN: 130 / 300 = 0.4333...

        expected_vpin = 130.0 / 300.0
        assert abs(vpin_value - expected_vpin) < 1e-6

    def test_prado_original_method(self, sample_buckets):
        """Test Prado original VPIN calculation method."""
        buckets, target_volume = sample_buckets

        calculator = VPINCalculator(
            window_length=3,
            bucket_volume_size=target_volume,
            vpin_method="prado_original",
        )

        vpin_results = calculator.calculate_vpin(buckets)

        assert len(vpin_results) == 1
        vpin_value = vpin_results[0].vpin

        # Prado original should be same as target_volume
        # Expected VPIN: 130 / 300 = 0.4333...
        expected_vpin = 130.0 / 300.0
        assert abs(vpin_value - expected_vpin) < 1e-6

    def test_methods_comparison(self, sample_buckets):
        """Test that different methods produce different results when volumes vary."""
        buckets, target_volume = sample_buckets

        # Calculate VPIN with both methods
        actual_calculator = VPINCalculator(
            window_length=3,
            bucket_volume_size=target_volume,
            vpin_method="actual_volume",
        )

        target_calculator = VPINCalculator(
            window_length=3,
            bucket_volume_size=target_volume,
            vpin_method="target_volume",
        )

        actual_results = actual_calculator.calculate_vpin(buckets)
        target_results = target_calculator.calculate_vpin(buckets)

        actual_vpin = actual_results[0].vpin
        target_vpin = target_results[0].vpin

        # With our test data, actual volumes (300) equal target volumes (300)
        # So the results should be the same
        assert abs(actual_vpin - target_vpin) < 1e-6

        # But let's test with different actual volumes
        # Modify bucket volumes to be different from target
        modified_buckets = []
        for i, bucket in enumerate(buckets):
            # Double the total volume and scale buy/sell volumes proportionally
            new_total_volume = bucket.total_volume * 2
            scale_factor = new_total_volume / bucket.total_volume

            modified_bucket = BucketData(
                bucket_id=bucket.bucket_id,
                start_time=bucket.start_time,
                end_time=bucket.end_time,
                total_volume=new_total_volume,
                buy_volume=bucket.buy_volume * scale_factor,
                sell_volume=bucket.sell_volume * scale_factor,
                trade_count=bucket.trade_count,
                vwap=bucket.vwap,
            )
            modified_buckets.append(modified_bucket)

        actual_results_mod = actual_calculator.calculate_vpin(modified_buckets)
        target_results_mod = target_calculator.calculate_vpin(modified_buckets)

        actual_vpin_mod = actual_results_mod[0].vpin
        target_vpin_mod = target_results_mod[0].vpin

        # Now they should be different
        # When we double volumes, imbalances also double: 260 total imbalance
        # Actual volume method: 260 / 600 = 0.4333
        # Target volume method: 260 / 300 = 0.8667
        assert abs(actual_vpin_mod - 260.0 / 600.0) < 1e-6
        assert abs(target_vpin_mod - 260.0 / 300.0) < 1e-6
        assert abs(actual_vpin_mod - target_vpin_mod) > 0.1  # Significant difference

    def test_vpin_bounds(self, sample_buckets):
        """Test that VPIN values are properly bounded between 0 and 1."""
        buckets, target_volume = sample_buckets

        for method in ["actual_volume", "target_volume", "prado_original"]:
            calculator = VPINCalculator(
                window_length=3, bucket_volume_size=target_volume, vpin_method=method
            )

            vpin_results = calculator.calculate_vpin(buckets)

            for vpin_data in vpin_results:
                assert 0.0 <= vpin_data.vpin <= 1.0

    def test_directional_vpin_tracks_signed_flow(self, sample_buckets):
        """Directional VPIN should preserve signed buy/sell imbalance."""
        buckets, target_volume = sample_buckets
        calculator = VPINCalculator(
            window_length=3,
            bucket_volume_size=target_volume,
            vpin_method="actual_volume",
        )

        vpin_results = calculator.calculate_vpin(buckets)
        assert len(vpin_results) == 1

        result = vpin_results[0]
        # Signed imbalance: (60-40) + (30-120) + (35-15) = -50
        expected_directional = -50.0 / 300.0
        assert result.net_order_imbalance_in_window == pytest.approx(-50.0)
        assert result.directional_vpin == pytest.approx(expected_directional)

    def test_empty_buckets(self):
        """Test VPIN calculation with empty bucket list."""
        calculator = VPINCalculator(
            window_length=3, bucket_volume_size=100.0, vpin_method="actual_volume"
        )

        vpin_results = calculator.calculate_vpin([])
        assert len(vpin_results) == 0

    def test_insufficient_buckets(self, sample_buckets):
        """Test VPIN calculation with insufficient buckets."""
        buckets, target_volume = sample_buckets

        calculator = VPINCalculator(
            window_length=5,  # Require 5 buckets
            bucket_volume_size=target_volume,
            vpin_method="actual_volume",
        )

        # Only have 3 buckets, should return empty result
        vpin_results = calculator.calculate_vpin(buckets)
        assert vpin_results == []

    def test_very_small_volume_handling(self):
        """Test handling of very small volume buckets."""
        # Create bucket with very small volume (BucketData doesn't allow zero)
        small_volume_bucket = BucketData(
            bucket_id=0,
            start_time=datetime(2023, 1, 1, 9, 0, 0),
            end_time=datetime(2023, 1, 1, 9, 1, 0),
            total_volume=0.001,  # Very small but positive
            buy_volume=0.0005,
            sell_volume=0.0005,
            trade_count=1,
            vwap=50000.0,
        )

        calculator = VPINCalculator(
            window_length=1, bucket_volume_size=100.0, vpin_method="actual_volume"
        )

        vpin_results = calculator.calculate_vpin([small_volume_bucket])

        # Should handle gracefully and return 0 VPIN (no imbalance)
        assert len(vpin_results) == 1
        assert vpin_results[0].vpin == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
