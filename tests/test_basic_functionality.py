#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Basic functionality tests for VPIN Lab

This module contains basic tests to verify that the core components
of the VPIN Lab are working correctly.
"""

import pytest
import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta

from vpin_lab import (
    VPINConfig,
    VPINPipeline,
    TickRuleClassifier,
    BVCClassifier,
    DirectSideClassifier,
    EWMAVolatility,
    RollingStdVolatility,
    DataPreprocessor,
    VolumeBucketer,
    VPINCalculator,
)


@pytest.fixture
def sample_trade_data():
    """Create sample trade data for testing."""
    n_trades = 1000

    # Generate timestamps
    start_time = datetime(2023, 1, 1, 9, 0, 0)
    timestamps = []
    current_time = start_time

    for i in range(n_trades):
        current_time += timedelta(seconds=np.random.exponential(5))
        timestamps.append(current_time)

    # Generate prices with random walk
    prices = [100.0]
    for i in range(1, n_trades):
        price_change = np.random.normal(0, 0.01)
        new_price = prices[-1] * (1 + price_change)
        prices.append(max(new_price, 0.01))

    # Generate quantities
    quantities = np.random.lognormal(mean=1, sigma=0.5, size=n_trades)

    # Generate sides
    sides = np.random.choice(["buy", "sell"], size=n_trades)
    is_buyer_maker = np.random.choice([True, False], size=n_trades)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "price": prices,
            "quantity": quantities,
            "side": sides,
            "is_buyer_maker": is_buyer_maker,
            "trade_id": range(n_trades),
        }
    )


class TestVPINConfig:
    """Test VPIN configuration."""

    def test_default_config(self):
        """Test default configuration creation."""
        config = VPINConfig()

        assert config.bucket_volume_size > 0
        assert config.window_length > 0
        assert config.classifier_type in ["tick_rule", "bvc", "direct_side"]

    def test_config_validation(self):
        """Test configuration validation."""
        # Test invalid bucket size
        with pytest.raises(ValueError):
            VPINConfig(bucket_volume_size=-1)

        # Test invalid window length
        with pytest.raises(ValueError):
            VPINConfig(window_length=0)

        # Test invalid classifier type
        with pytest.raises(ValueError):
            VPINConfig(classifier_type="invalid")

    def test_config_update(self):
        """Test configuration updates."""
        config = VPINConfig()
        original_bucket_size = config.bucket_volume_size

        config.update(bucket_volume_size=2000.0)
        assert config.bucket_volume_size == 2000.0
        assert config.bucket_volume_size != original_bucket_size

    def test_config_update_is_atomic_on_validation_error(self):
        """Failed updates must not leave config in a mutated invalid state."""
        config = VPINConfig(bucket_volume_size=1000.0, window_length=50)
        original_state = config.to_dict()

        with pytest.raises(ValueError):
            config.update(bucket_volume_size=-1.0)

        assert config.to_dict() == original_state

    def test_config_update_unknown_key_rejected_without_mutation(self):
        """Unknown keys should fail fast and preserve existing values."""
        config = VPINConfig(bucket_volume_size=1000.0)
        original_state = config.to_dict()

        with pytest.raises(ValueError):
            config.update(bucket_volume_size=2000.0, unknown_key=123)

        assert config.to_dict() == original_state

    def test_removed_unwired_runtime_flags_are_rejected(self):
        """Deprecated runtime flags should not be accepted in public config."""
        with pytest.raises(TypeError):
            VPINConfig(chunk_size=1024)

        config = VPINConfig()
        with pytest.raises(ValueError):
            config.update(parallel_processing=True)


class TestTradeClassifiers:
    """Test trade classification methods."""

    def test_tick_rule_classifier(self, sample_trade_data):
        """Test tick rule classifier."""
        classifier = TickRuleClassifier()

        # Prepare data
        df = sample_trade_data[["timestamp", "price", "quantity"]].copy()

        # Classify trades
        result = classifier.classify(df)

        assert "buy_volume" in result.columns
        assert "sell_volume" in result.columns
        assert len(result) == len(df)

        # Check volume conservation
        total_classified = result["buy_volume"] + result["sell_volume"]
        np.testing.assert_allclose(total_classified, result["quantity"], rtol=1e-6)

    def test_direct_side_classifier(self, sample_trade_data):
        """Test direct side classifier."""
        classifier = DirectSideClassifier()

        # Test with side column
        result = classifier.classify(sample_trade_data)

        assert "buy_volume" in result.columns
        assert "sell_volume" in result.columns

        # Check that buy trades have buy_volume > 0
        buy_trades = sample_trade_data["side"] == "buy"
        assert (result.loc[buy_trades, "buy_volume"] > 0).all()

    def test_bvc_classifier(self, sample_trade_data):
        """Test BVC classifier."""
        classifier = BVCClassifier()

        # Prepare data
        df = sample_trade_data[["timestamp", "price", "quantity"]].copy()

        # Classify trades
        result = classifier.classify(df)

        assert "buy_volume" in result.columns
        assert "sell_volume" in result.columns
        assert len(result) == len(df)


class TestVolatilityEstimators:
    """Test volatility estimation methods."""

    def test_ewma_volatility(self):
        """Test EWMA volatility estimator."""
        vol_estimator = EWMAVolatility(decay=0.9, value_type="log")

        # Test initialization
        prices = np.array([100, 101, 99, 102, 98])
        vol_estimator.initialize(prices)

        assert vol_estimator.is_initialized
        assert vol_estimator.get_latest_volatility() is not None

        # Test update
        new_vol = vol_estimator.update(103.0)
        assert new_vol > 0

    def test_ewma_log_return_calculation(self):
        """Test EWMA log return calculation accuracy."""
        vol_estimator = EWMAVolatility(decay=0.9, value_type="log")

        # Initialize with a known price
        initial_price = 100.0
        vol_estimator.initialize(initial_price)
        assert vol_estimator.is_initialized
        assert vol_estimator.latest_price == initial_price
        # Volatility is None initially if only one price is used for initialization and no initial_vol is passed
        assert vol_estimator.get_latest_volatility() is None

        # First update: calculate expected log return
        price1 = 101.0
        expected_log_return1 = np.log(price1 / (initial_price + EWMAVolatility.EPSILON))
        expected_variance1 = expected_log_return1**2
        expected_vol1 = np.sqrt(expected_variance1)

        vol1 = vol_estimator.update(price1)
        assert vol1 is not None
        assert vol_estimator.latest_variance is not None
        assert float(vol_estimator.latest_variance) == pytest.approx(expected_variance1)
        assert vol1 == pytest.approx(expected_vol1)
        assert vol_estimator.latest_price == price1

        # Second update:
        price2 = 102.0
        expected_log_return2 = np.log(price2 / (price1 + EWMAVolatility.EPSILON))
        # variance = (1-decay)*return^2 + decay*prev_variance
        expected_variance2 = (1.0 - vol_estimator.decay) * (
            expected_log_return2**2
        ) + vol_estimator.decay * expected_variance1
        expected_vol2 = np.sqrt(expected_variance2)

        vol2 = vol_estimator.update(price2)
        assert vol2 is not None
        assert vol_estimator.latest_variance is not None
        assert float(vol_estimator.latest_variance) == pytest.approx(expected_variance2)
        assert vol2 == pytest.approx(expected_vol2)
        assert vol_estimator.latest_price == price2

        # Test with price close to zero (but not zero, due to EPSILON in denominator)
        price3 = 0.01
        expected_log_return3 = np.log(price3 / (price2 + EWMAVolatility.EPSILON))
        expected_variance3 = (1.0 - vol_estimator.decay) * (
            expected_log_return3**2
        ) + vol_estimator.decay * expected_variance2
        expected_vol3 = np.sqrt(expected_variance3)

        vol3 = vol_estimator.update(price3)
        assert vol3 is not None
        assert vol_estimator.latest_variance is not None
        assert float(vol_estimator.latest_variance) == pytest.approx(expected_variance3)
        assert vol3 == pytest.approx(expected_vol3)
        assert vol_estimator.latest_price == price3

    def test_ewma_volatility_update_corrected(self):
        """Test EWMA volatility update with the corrected log return formula."""
        decay = 0.94
        initial_price = 100.0
        initial_vol = 0.1
        new_price = 110.0
        EPSILON = 1e-8  # Match the one in EWMAVolatility

        estimator = EWMAVolatility(decay=decay, value_type="log")

        # Initialize
        estimator.initialize(prices=initial_price, initial_vol=initial_vol)
        assert estimator.is_initialized
        assert estimator.latest_price == initial_price
        latest_vol = estimator.get_latest_volatility()
        assert latest_vol is not None
        assert float(latest_vol) == pytest.approx(initial_vol)
        assert estimator.latest_variance is not None
        assert float(estimator.latest_variance) == pytest.approx(initial_vol**2)

        # Perform update
        updated_volatility = estimator.update(price=new_price)
        assert updated_volatility is not None

        # Calculate expected values
        # Expected log return: ln(110 / (100 + EPSILON))
        expected_log_return = np.log(new_price / (initial_price + EPSILON))
        # Expected squared return: log_return^2
        expected_squared_return = expected_log_return**2

        # Initial variance from initial_vol
        initial_variance = initial_vol**2

        # New variance: (1 - decay) * squared_return + decay * initial_variance
        expected_variance = (
            1.0 - decay
        ) * expected_squared_return + decay * initial_variance
        # New volatility: sqrt(expected_variance)
        expected_volatility = np.sqrt(expected_variance)

        assert estimator.latest_variance is not None
        assert float(estimator.latest_variance) == pytest.approx(expected_variance), (
            f"Variance mismatch: actual {estimator.latest_variance}, expected {expected_variance}"
        )
        assert updated_volatility == pytest.approx(expected_volatility), (
            f"Volatility mismatch: actual {updated_volatility}, expected {expected_volatility}"
        )
        assert estimator.latest_price == new_price

    def test_rolling_std_volatility_small_window(self):
        """Test rolling volatility handles small windows without NaN."""
        estimator = RollingStdVolatility(window=1, min_periods=1, value_type="simple")
        prices = np.array([100.0, 101.0])
        estimator.initialize(prices)

        vol = estimator.get_latest_volatility()
        assert vol is not None
        assert not np.isnan(vol)


class TestDataPreprocessor:
    """Test data preprocessing."""

    def test_preprocessor_basic(self, sample_trade_data):
        """Test basic preprocessing functionality."""
        preprocessor = DataPreprocessor()

        result = preprocessor.preprocess(sample_trade_data)

        assert not result.empty
        assert len(result) <= len(sample_trade_data)  # May remove some rows
        assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])

    def test_data_quality_report_handles_zero_price_without_runtime_warning(self):
        """Data quality report handles zero min price without RuntimeWarning."""
        preprocessor = DataPreprocessor()
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2024-01-01 00:00:00", "2024-01-01 00:01:00"]
                ),
                "price": [0, 2],
                "quantity": [1, 2],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            report = preprocessor.get_data_quality_report(df)

        assert report["price_stats"]["range_ratio"] == float("inf")
        assert "Large price range detected" in report["potential_issues"]

    def test_data_quality_report_handles_zero_quantity_mean_without_warning(self):
        """Data quality report handles zero quantity mean without RuntimeWarning."""
        preprocessor = DataPreprocessor()
        df = pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2024-01-01 00:00:00", "2024-01-01 00:01:00"]
                ),
                "price": [1, 2],
                "quantity": [0, 0],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            report = preprocessor.get_data_quality_report(df)

        assert report["quantity_stats"]["mean"] == 0
        assert "High quantity variance detected" not in report["potential_issues"]


class TestVolumeBucketer:
    """Test volume bucketing."""

    def test_bucketing_basic(self, sample_trade_data):
        """Test basic bucketing functionality."""
        # First classify trades
        classifier = TickRuleClassifier()
        classified_data = classifier.classify(sample_trade_data)

        # Create buckets
        bucketer = VolumeBucketer(bucket_volume_size=100.0)
        buckets = bucketer.create_buckets(classified_data)

        assert len(buckets) > 0

        # Check bucket properties
        for bucket in buckets:
            assert bucket.total_volume > 0
            assert bucket.buy_volume >= 0
            assert bucket.sell_volume >= 0
            assert (
                abs(bucket.buy_volume + bucket.sell_volume - bucket.total_volume) < 1e-6
            )


class TestVPINCalculator:
    """Test VPIN calculation."""

    def test_vpin_calculation_basic(self, sample_trade_data):
        """Test basic VPIN calculation."""
        # Prepare data pipeline
        classifier = TickRuleClassifier()
        classified_data = classifier.classify(sample_trade_data)

        bucketer = VolumeBucketer(bucket_volume_size=100.0)
        buckets = bucketer.create_buckets(classified_data)

        # Calculate VPIN
        calculator = VPINCalculator(window_length=10, bucket_volume_size=100.0)
        vpin_results = calculator.calculate_vpin(buckets)

        assert len(vpin_results) > 0

        # Check VPIN properties
        for vpin_data in vpin_results:
            assert 0 <= vpin_data.vpin <= 1
            assert vpin_data.total_volume_in_window > 0


class TestVPINPipeline:
    """Test the complete VPIN pipeline."""

    def test_pipeline_basic(self, sample_trade_data):
        """Test basic pipeline functionality."""
        # Create configuration
        config = VPINConfig(
            bucket_volume_size=50.0, window_length=5, classifier_type="tick_rule"
        )

        # Create pipeline
        pipeline = VPINPipeline(config=config)

        # Run analysis
        result = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")

        assert result is not None
        assert result.total_trades > 0
        assert result.total_buckets > 0
        assert len(result.vpin_values) > 0
        assert result.mean_vpin >= 0

    def test_pipeline_with_different_classifiers(self, sample_trade_data):
        """Test pipeline with different classifiers."""
        config = VPINConfig(bucket_volume_size=50.0, window_length=5)
        classifiers = [TickRuleClassifier(), DirectSideClassifier(), BVCClassifier()]

        for classifier in classifiers:
            pipeline = VPINPipeline(
                config=config, trade_classifier=classifier
            )

            result = pipeline.run_from_dataframe(sample_trade_data, symbol="TEST")
            assert result is not None
            assert len(result.vpin_values) > 0


if __name__ == "__main__":
    pytest.main([__file__])
