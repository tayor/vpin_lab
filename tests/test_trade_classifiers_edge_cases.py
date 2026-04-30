#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Edge-case tests for trade classifiers.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from vpin_lab.core.trade_classifier.bulk_volume_classification import BVCClassifier
from vpin_lab.core.trade_classifier.direct_side import DirectSideClassifier
from vpin_lab.core.trade_classifier.tick_rule import TickRuleClassifier
from vpin_lab.core.volatility import BaseVolatilityEstimator
from vpin_lab.exceptions import ClassificationError


def _timestamps(n: int) -> list[datetime]:
    start = datetime(2024, 1, 1, 9, 0, 0)
    return [start + timedelta(seconds=i) for i in range(n)]


class _FailingUpdateEstimator(BaseVolatilityEstimator):
    """Volatility estimator that always fails on update."""

    value_type = "pnl"

    def initialize(self, prices, initial_vol=None):
        self.is_initialized = True
        self.latest_volatility = 1.0

    def update(self, price: float) -> float:
        raise RuntimeError("forced failure")


class _LowVolEstimator(BaseVolatilityEstimator):
    """Volatility estimator returning values below the configured floor."""

    value_type = "simple"

    def initialize(self, prices, initial_vol=None):
        self.is_initialized = True
        self.latest_volatility = 0.0

    def update(self, price: float) -> float:
        return 0.0


class _ConstantVolEstimator(BaseVolatilityEstimator):
    """Deterministic estimator for value-type consistency checks."""

    def __init__(self, value_type: str):
        super().__init__()
        self.value_type = value_type

    def initialize(self, prices, initial_vol=None):
        self.is_initialized = True
        self.latest_volatility = 1.0

    def update(self, price: float) -> float:
        self.latest_volatility = 1.0
        return 1.0


def test_direct_side_fallback_error_with_invalid_side_value() -> None:
    classifier = DirectSideClassifier(fallback_method="error")
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(2),
            "price": [100.0, 101.0],
            "quantity": [1.0, 2.0],
            "side": ["buy", "unknown"],
        }
    )

    with pytest.raises(ClassificationError, match="Invalid side value"):
        classifier.classify(df)


def test_direct_side_fallback_skip_drops_invalid_side_rows() -> None:
    classifier = DirectSideClassifier(fallback_method="skip")
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(3),
            "price": [100.0, 101.0, 102.0],
            "quantity": [1.0, 2.0, 3.0],
            "side": ["buy", "unknown", "sell"],
        }
    )

    result = classifier.classify(df)

    assert len(result) == 2
    assert (result["buy_volume"] + result["sell_volume"]).tolist() == [1.0, 3.0]


def test_direct_side_is_buyer_maker_fallback_error_on_missing_values() -> None:
    classifier = DirectSideClassifier(
        prefer_side_column=False,
        fallback_method="error",
    )
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(2),
            "price": [100.0, 101.0],
            "quantity": [1.0, 2.0],
            "is_buyer_maker": [True, np.nan],
        }
    )

    with pytest.raises(ClassificationError, match="Missing is_buyer_maker values"):
        classifier.classify(df)


def test_direct_side_is_buyer_maker_fallback_skip_drops_missing_values() -> None:
    classifier = DirectSideClassifier(
        prefer_side_column=False,
        fallback_method="skip",
    )
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(3),
            "price": [100.0, 101.0, 102.0],
            "quantity": [1.0, 2.0, 3.0],
            "is_buyer_maker": [True, np.nan, False],
        }
    )

    result = classifier.classify(df)

    assert len(result) == 2
    # maker=True maps to sell volume, maker=False maps to buy volume
    assert result.iloc[0]["sell_volume"] == pytest.approx(1.0)
    assert result.iloc[1]["buy_volume"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    "first_trade_method, expected_buy, expected_sell",
    [
        ("buy", 2.0, 0.0),
        ("sell", 0.0, 2.0),
    ],
)
def test_tick_rule_first_trade_method_variants(
    first_trade_method: str, expected_buy: float, expected_sell: float
) -> None:
    classifier = TickRuleClassifier(first_trade_method=first_trade_method)
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(2),
            "price": [100.0, 101.0],
            "quantity": [2.0, 1.0],
        }
    )

    result = classifier.classify(df)

    assert result.iloc[0]["buy_volume"] == pytest.approx(expected_buy)
    assert result.iloc[0]["sell_volume"] == pytest.approx(expected_sell)


@pytest.mark.parametrize("previous_classification", ["buy", "sell"])
def test_tick_rule_equal_price_previous_uses_previous_classification(
    previous_classification: str,
) -> None:
    classifier = TickRuleClassifier(equal_price_method="previous")
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(2),
            "price": [100.0, 100.0],
            "quantity": [2.0, 3.0],
        }
    )

    result = classifier.classify(
        df,
        previous_price=100.0,
        previous_classification=previous_classification,
    )

    if previous_classification == "buy":
        assert (result["buy_volume"] == [2.0, 3.0]).all()
        assert (result["sell_volume"] == [0.0, 0.0]).all()
    else:
        assert (result["buy_volume"] == [0.0, 0.0]).all()
        assert (result["sell_volume"] == [2.0, 3.0]).all()


def test_tick_rule_carry_over_state_across_batches() -> None:
    classifier = TickRuleClassifier(equal_price_method="previous")

    batch_one = pd.DataFrame(
        {
            "timestamp": _timestamps(2),
            "price": [100.0, 99.0],
            "quantity": [1.0, 1.0],
        }
    )
    classifier.classify(batch_one)
    assert classifier.last_classification == "sell"
    assert classifier.last_price == pytest.approx(99.0)

    batch_two = pd.DataFrame(
        {
            "timestamp": _timestamps(1),
            "price": [99.0],
            "quantity": [2.0],
        }
    )
    result_two = classifier.classify(batch_two)

    assert result_two.iloc[0]["buy_volume"] == pytest.approx(0.0)
    assert result_two.iloc[0]["sell_volume"] == pytest.approx(2.0)


def test_bvc_fallback_when_volatility_update_fails() -> None:
    classifier = BVCClassifier(
        volatility_estimator=_FailingUpdateEstimator(),
        min_volatility=1e-4,
    )
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(3),
            "price": [100.0, 101.0, 102.0],
            "quantity": [1.0, 2.0, 3.0],
        }
    )

    result = classifier.classify(df, initialization_period=2)

    assert len(result) == 3
    np.testing.assert_allclose(
        result["buy_volume"] + result["sell_volume"],
        result["quantity"],
        rtol=1e-9,
    )


def test_bvc_applies_min_volatility_floor() -> None:
    classifier = BVCClassifier(
        volatility_estimator=_LowVolEstimator(),
        min_volatility=0.5,
    )
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(3),
            "price": [100.0, 100.1, 100.2],
            "quantity": [1.0, 1.0, 1.0],
        }
    )

    result = classifier.classify(df, initialization_period=2)

    assert np.isfinite(result["buy_volume"]).all()
    assert np.isfinite(result["sell_volume"]).all()
    np.testing.assert_allclose(
        result["buy_volume"] + result["sell_volume"],
        result["quantity"],
        rtol=1e-9,
    )


@pytest.mark.parametrize("value_type", ["pnl", "simple", "log"])
def test_bvc_value_type_paths_preserve_volume_conservation(value_type: str) -> None:
    classifier = BVCClassifier(
        volatility_estimator=_ConstantVolEstimator(value_type=value_type),
        min_volatility=1e-8,
    )
    df = pd.DataFrame(
        {
            "timestamp": _timestamps(4),
            "price": [100.0, 101.0, 100.5, 101.5],
            "quantity": [1.0, 1.5, 2.0, 0.5],
        }
    )

    result = classifier.classify(df, initialization_period=2)

    np.testing.assert_allclose(
        result["buy_volume"] + result["sell_volume"],
        result["quantity"],
        rtol=1e-9,
    )
    assert (result["buy_volume"] >= 0).all()
    assert (result["sell_volume"] >= 0).all()


def test_bvc_get_volatility_stats_before_initialization() -> None:
    """get_volatility_stats returns error dict when estimator not initialized."""
    classifier = BVCClassifier()
    df = pd.DataFrame(
        {"timestamp": _timestamps(3), "price": [100.0, 101.0, 102.0], "quantity": [1.0, 1.0, 1.0]}
    )
    stats = classifier.get_volatility_stats(df)
    assert "error" in stats
    assert "not initialized" in stats["error"]


def test_bvc_get_volatility_stats_after_classification() -> None:
    """get_volatility_stats returns valid statistics after classification."""
    classifier = BVCClassifier()
    n = 20
    prices = [100.0 + i * 0.5 for i in range(n)]
    df = pd.DataFrame(
        {"timestamp": _timestamps(n), "price": prices, "quantity": [1.0] * n}
    )
    classifier.classify(df)
    stats = classifier.get_volatility_stats(df)
    assert "num_estimates" in stats
    assert stats["num_estimates"] > 0
    assert "mean_volatility" in stats
    assert "volatility_estimator_type" in stats


def test_bvc_get_volatility_stats_too_few_trades() -> None:
    """get_volatility_stats with < 2 trades returns error."""
    classifier = BVCClassifier()
    # Initialize manually to bypass the < 2 check during init
    df_init = pd.DataFrame(
        {"timestamp": _timestamps(5), "price": [100.0, 101.0, 102.0, 103.0, 104.0], "quantity": [1.0] * 5}
    )
    classifier.classify(df_init)
    df_single = pd.DataFrame(
        {"timestamp": _timestamps(1), "price": [100.0], "quantity": [1.0]}
    )
    stats = classifier.get_volatility_stats(df_single)
    assert "error" in stats


def test_bvc_get_buy_probabilities_basic() -> None:
    """get_buy_probabilities returns array of correct length with values in [0,1]."""
    classifier = BVCClassifier()
    n = 15
    prices = [100.0 + i * 0.1 for i in range(n)]
    df = pd.DataFrame(
        {"timestamp": _timestamps(n), "price": prices, "quantity": [1.0] * n}
    )
    probs = classifier.get_buy_probabilities(df)
    assert len(probs) == n
    assert probs[0] == 0.5  # first trade is always 0.5
    assert all(0.0 <= p <= 1.0 for p in probs)


def test_bvc_get_buy_probabilities_single_trade() -> None:
    """get_buy_probabilities with single trade returns [0.5]."""
    classifier = BVCClassifier()
    df = pd.DataFrame(
        {"timestamp": _timestamps(1), "price": [100.0], "quantity": [1.0]}
    )
    probs = classifier.get_buy_probabilities(df)
    assert len(probs) == 1
    assert probs[0] == 0.5


def test_bvc_get_buy_probabilities_empty() -> None:
    """get_buy_probabilities with empty df returns empty array."""
    classifier = BVCClassifier()
    df = pd.DataFrame({"timestamp": [], "price": [], "quantity": []})
    probs = classifier.get_buy_probabilities(df)
    assert len(probs) == 0


def test_bvc_reset_clears_state() -> None:
    """reset() clears volatility initialization state."""
    classifier = BVCClassifier()
    n = 10
    df = pd.DataFrame(
        {"timestamp": _timestamps(n), "price": [100.0 + i for i in range(n)], "quantity": [1.0] * n}
    )
    classifier.classify(df)
    assert classifier.is_vol_initialized
    classifier.reset()
    assert not classifier.is_vol_initialized


def test_bvc_classify_empty_dataframe_raises() -> None:
    """classify with empty DataFrame raises ClassificationError."""
    classifier = BVCClassifier()
    df = pd.DataFrame({"timestamp": [], "price": [], "quantity": []})
    with pytest.raises(ClassificationError, match="empty"):
        classifier.classify(df)
