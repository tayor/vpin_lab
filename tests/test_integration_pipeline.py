import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import unittest
import pytest

from vpin_lab import (
    VPINPipeline,
    VPINConfig,
    TickRuleClassifier,
    BVCClassifier,
    DirectSideClassifier,
)


pytestmark = pytest.mark.integration


def generate_synthetic_trades(
    num_trades: int = 1000, start_time: datetime = datetime(2023, 1, 1)
):
    """
    Generates a DataFrame of synthetic trades.

    Args:
        num_trades: The number of trades to generate.
        start_time: The starting time for the trades.

    Returns:
        A pandas DataFrame with columns: 'timestamp', 'price', 'quantity', and 'side'.
    """
    data = []
    current_time = start_time
    current_price = 100.0  # Starting price

    for _ in range(num_trades):
        # Increment timestamp by a small random amount (1 to 1000 milliseconds)
        current_time += timedelta(milliseconds=np.random.randint(1, 1001))
        timestamp_ms = int(current_time.timestamp() * 1000)

        # Price follows a simple random walk
        price_change = np.random.normal(0, 0.1)  # Small random change
        current_price += price_change
        current_price = max(0.01, current_price)  # Ensure price is positive

        # Quantity is a positive random number (e.g., 1 to 100)
        quantity = np.random.uniform(1, 100)

        # Side is randomly 'buy' or 'sell'
        side = np.random.choice(["buy", "sell"])

        data.append([timestamp_ms, current_price, quantity, side])

    df = pd.DataFrame(data, columns=["timestamp", "price", "quantity", "side"])
    return df


class TestVPINPipelineIntegration(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures, if any."""
        self.trades_df = generate_synthetic_trades(num_trades=5000)

    def test_pipeline_with_tick_rule_classifier(self):
        config = VPINConfig(
            bucket_volume_size=500.0,
            window_length=20,
            classifier_type="tick_rule",  # This will be overridden by providing the classifier instance
            preprocess_remove_duplicates=True,
            preprocess_sort_by_timestamp=True,
        )

        pipeline = VPINPipeline(
            config=config,
            trade_classifier=TickRuleClassifier(),
        )

        # Run analysis
        analysis_result = pipeline.run_from_dataframe(
            self.trades_df, symbol="TEST_ASSET"
        )

        self.assertIsNotNone(analysis_result, "AnalysisResult should not be None")
        self.assertIsInstance(
            analysis_result.vpin_values, list, "VPIN values should be a list"
        )
        self.assertTrue(
            len(analysis_result.vpin_values) > 0, "Should produce some VPIN values"
        )

        # Expected number of buckets:
        # Total volume = sum of quantities from synthetic data.
        # num_trades = 5000 (from setUp), average quantity is approx 50.5 (uniform(1,100))
        # total_volume approx 5000 * 50.5 = 252500
        # expected_buckets = total_volume / bucket_volume_size = 252500 / 500 = 505
        # This is an approximation; the actual number can vary.
        # For a robust test, we check if it's within a reasonable range or simply > 0.
        self.assertTrue(analysis_result.total_buckets > 0, "Should create some buckets")

        # Expected VPINs = total_buckets - window_length + 1 (if handle_partial_buckets is 'include' for VPIN calc, or similar logic)
        # Or total_buckets - window_length if the first few don't have enough history.
        # For simplicity, check it's consistent with total_buckets and window_length
        if analysis_result.total_buckets >= config.window_length:
            expected_vpins = analysis_result.total_buckets - config.window_length + 1
            self.assertEqual(
                len(analysis_result.vpin_values),
                expected_vpins,
                "Number of VPIN values is incorrect",
            )
        else:
            # If not enough buckets for a full window, there might be 0 VPINs or a smaller number
            # depending on implementation details not explicitly tested here.
            # For now, we'll allow 0 if total_buckets < window_length
            self.assertTrue(
                len(analysis_result.vpin_values) >= 0,
                "Number of VPIN values should be non-negative",
            )

        # Check some VPINData properties
        if len(analysis_result.vpin_values) > 0:
            first_vpin_data = analysis_result.vpin_values[0]
            self.assertTrue(hasattr(first_vpin_data, "timestamp"))
            self.assertTrue(hasattr(first_vpin_data, "vpin"))
            self.assertTrue(
                0 <= first_vpin_data.vpin <= 1, "VPIN value should be between 0 and 1"
            )

    def test_pipeline_with_bvc_classifier(self):
        config = VPINConfig(
            bucket_volume_size=500.0,
            window_length=20,
            # BVC specific config if needed, e.g., bvc_volatility_estimator, etc.
            # For this general integration test, defaults might be fine.
            preprocess_remove_duplicates=True,
            preprocess_sort_by_timestamp=True,
        )

        pipeline = VPINPipeline(
            config=config,
            trade_classifier=BVCClassifier(),  # Using BVC Classifier
        )

        analysis_result = pipeline.run_from_dataframe(
            self.trades_df, symbol="TEST_ASSET_BVC"
        )

        self.assertIsNotNone(analysis_result, "AnalysisResult should not be None (BVC)")
        self.assertIsInstance(
            analysis_result.vpin_values, list, "VPIN values should be a list (BVC)"
        )
        self.assertTrue(
            len(analysis_result.vpin_values) > 0,
            "Should produce some VPIN values (BVC)",
        )
        self.assertTrue(
            analysis_result.total_buckets > 0, "Should create some buckets (BVC)"
        )

        if analysis_result.total_buckets >= config.window_length:
            expected_vpins = analysis_result.total_buckets - config.window_length + 1
            self.assertEqual(
                len(analysis_result.vpin_values),
                expected_vpins,
                "Number of VPIN values is incorrect (BVC)",
            )
        else:
            self.assertTrue(
                len(analysis_result.vpin_values) >= 0,
                "Number of VPIN values should be non-negative (BVC)",
            )

        if len(analysis_result.vpin_values) > 0:
            first_vpin_data = analysis_result.vpin_values[0]
            self.assertTrue(hasattr(first_vpin_data, "timestamp"))
            self.assertTrue(hasattr(first_vpin_data, "vpin"))
            self.assertTrue(
                0 <= first_vpin_data.vpin <= 1,
                "VPIN value should be between 0 and 1 (BVC)",
            )

    def test_pipeline_with_direct_side_classifier(self):
        config = VPINConfig(
            bucket_volume_size=500.0,
            window_length=20,
            preprocess_remove_duplicates=True,
            preprocess_sort_by_timestamp=True,
        )

        pipeline = VPINPipeline(
            config=config,
            trade_classifier=DirectSideClassifier(),  # Using DirectSide Classifier
        )

        analysis_result = pipeline.run_from_dataframe(
            self.trades_df, symbol="TEST_ASSET_DIRECT"
        )

        self.assertIsNotNone(
            analysis_result, "AnalysisResult should not be None (DirectSide)"
        )
        self.assertIsInstance(
            analysis_result.vpin_values,
            list,
            "VPIN values should be a list (DirectSide)",
        )
        self.assertTrue(
            len(analysis_result.vpin_values) > 0,
            "Should produce some VPIN values (DirectSide)",
        )
        self.assertTrue(
            analysis_result.total_buckets > 0, "Should create some buckets (DirectSide)"
        )

        if analysis_result.total_buckets >= config.window_length:
            expected_vpins = analysis_result.total_buckets - config.window_length + 1
            self.assertEqual(
                len(analysis_result.vpin_values),
                expected_vpins,
                "Number of VPIN values is incorrect (DirectSide)",
            )
        else:
            self.assertTrue(
                len(analysis_result.vpin_values) >= 0,
                "Number of VPIN values should be non-negative (DirectSide)",
            )

        if len(analysis_result.vpin_values) > 0:
            first_vpin_data = analysis_result.vpin_values[0]
            self.assertTrue(hasattr(first_vpin_data, "timestamp"))
            self.assertTrue(hasattr(first_vpin_data, "vpin"))
            self.assertTrue(
                0 <= first_vpin_data.vpin <= 1,
                "VPIN value should be between 0 and 1 (DirectSide)",
            )


if __name__ == "__main__":
    unittest.main()
