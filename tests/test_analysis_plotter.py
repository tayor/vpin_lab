#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for VPIN plotting utilities.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from vpin_lab.analysis.plotter import VPINPlotter
from vpin_lab.exceptions import PlottingError


@pytest.fixture
def plotter() -> VPINPlotter:
    return VPINPlotter(style="default", figsize=(8, 6))


@pytest.fixture
def timestamps() -> list[datetime]:
    base = datetime(2024, 1, 1, 9, 0, 0)
    return [base + timedelta(minutes=5 * i) for i in range(20)]


@pytest.fixture
def vpin_df(timestamps: list[datetime]) -> pd.DataFrame:
    np.random.seed(42)
    n = len(timestamps)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "vpin": np.linspace(0.05, 0.95, n),
            "vpin_cdf": np.linspace(0.02, 0.98, n),
        }
    )


@pytest.fixture
def price_df(timestamps: list[datetime]) -> pd.DataFrame:
    np.random.seed(42)
    n = len(timestamps)
    return pd.DataFrame(
        {"timestamp": timestamps, "price": 1000 + np.cumsum(np.random.randn(n))}
    )


@pytest.fixture
def buckets_df(timestamps: list[datetime]) -> pd.DataFrame:
    n = len(timestamps)
    total_volume = np.linspace(10.0, 40.0, n)
    buy_ratio = np.linspace(0.3, 0.7, n)
    return pd.DataFrame(
        {
            "start_time": timestamps,
            "total_volume": total_volume,
            "buy_volume": total_volume * buy_ratio,
            "sell_volume": total_volume * (1 - buy_ratio),
            "trade_count": np.arange(1, n + 1),
            "vwap": np.linspace(100.0, 110.0, n),
        }
    )


def test_plot_vpin_timeseries_success(
    plotter: VPINPlotter, vpin_df: pd.DataFrame
) -> None:
    fig = plotter.plot_vpin_timeseries(vpin_df)
    assert fig is not None
    plt.close(fig)


def test_plot_vpin_timeseries_without_cdf(
    plotter: VPINPlotter, vpin_df: pd.DataFrame
) -> None:
    fig = plotter.plot_vpin_timeseries(vpin_df[["timestamp", "vpin"]], show_cdf=True)
    assert fig is not None
    plt.close(fig)


def test_plot_vpin_timeseries_missing_columns_raises(plotter: VPINPlotter) -> None:
    with pytest.raises(PlottingError, match="Missing required columns"):
        plotter.plot_vpin_timeseries(pd.DataFrame({"timestamp": [datetime.utcnow()]}))


def test_plot_vpin_timeseries_empty_df_raises(plotter: VPINPlotter) -> None:
    with pytest.raises(PlottingError, match="Empty DataFrame"):
        plotter.plot_vpin_timeseries(pd.DataFrame(columns=["timestamp", "vpin"]))


def test_plot_vpin_distribution_success(
    plotter: VPINPlotter, vpin_df: pd.DataFrame
) -> None:
    fig = plotter.plot_vpin_distribution(vpin_df, bins=10)
    assert fig is not None
    plt.close(fig)


def test_plot_vpin_distribution_missing_vpin_raises(plotter: VPINPlotter) -> None:
    with pytest.raises(PlottingError, match="must have 'vpin'"):
        plotter.plot_vpin_distribution(pd.DataFrame({"timestamp": [datetime.utcnow()]}))


def test_plot_vpin_distribution_empty_df_raises(plotter: VPINPlotter) -> None:
    with pytest.raises(PlottingError, match="Empty DataFrame"):
        plotter.plot_vpin_distribution(pd.DataFrame(columns=["vpin"]))


def test_plot_price_and_vpin_success(
    plotter: VPINPlotter, price_df: pd.DataFrame, vpin_df: pd.DataFrame
) -> None:
    fig = plotter.plot_price_and_vpin(price_df, vpin_df)
    assert fig is not None
    plt.close(fig)


def test_plot_price_and_vpin_missing_columns_raises(
    plotter: VPINPlotter, vpin_df: pd.DataFrame
) -> None:
    with pytest.raises(PlottingError, match="price_df must have"):
        plotter.plot_price_and_vpin(pd.DataFrame({"timestamp": [datetime.utcnow()]}), vpin_df)


def test_plot_bucket_analysis_success(
    plotter: VPINPlotter, buckets_df: pd.DataFrame
) -> None:
    fig = plotter.plot_bucket_analysis(buckets_df)
    assert fig is not None
    plt.close(fig)


def test_plot_bucket_analysis_missing_columns_raises(plotter: VPINPlotter) -> None:
    bad_df = pd.DataFrame({"total_volume": [1.0], "buy_volume": [0.5]})
    with pytest.raises(PlottingError, match="Missing required columns"):
        plotter.plot_bucket_analysis(bad_df)


def test_create_summary_dashboard_success(
    plotter: VPINPlotter,
    price_df: pd.DataFrame,
    vpin_df: pd.DataFrame,
    buckets_df: pd.DataFrame,
) -> None:
    fig = plotter.create_summary_dashboard(price_df, vpin_df, buckets_df)
    assert fig is not None
    plt.close(fig)


def test_create_summary_dashboard_missing_columns_raises(
    plotter: VPINPlotter, vpin_df: pd.DataFrame, buckets_df: pd.DataFrame
) -> None:
    bad_price_df = pd.DataFrame({"timestamp": [datetime.utcnow()]})
    with pytest.raises(PlottingError, match="Failed to create summary dashboard"):
        plotter.create_summary_dashboard(bad_price_df, vpin_df, buckets_df)
