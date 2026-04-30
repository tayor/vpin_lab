#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset integrity hash regression tests."""

from datetime import datetime

import pandas as pd
import pytest

from vpin_lab.data_sources.base_connector import BaseDataConnector
from vpin_lab.exceptions import DataValidationError
from vpin_lab.lab.dataset import load_manifest, snapshot_dataset


class _StaticConnector(BaseDataConnector):
    def __init__(self, df: pd.DataFrame):
        super().__init__()
        self._df = df

    def connect(self) -> bool:
        return True

    def fetch_trades(
        self, symbol: str, start_date: datetime, end_date: datetime, **kwargs
    ):
        return self._df.copy()

    def get_available_symbols(self):
        return ["BTCUSDT"]

    def validate_symbol(self, symbol: str) -> bool:
        return True


def test_manifest_detects_content_changes_with_same_row_count(tmp_path):
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
            "price": [100.0, 101.0, 102.0],
            "quantity": [1.0, 1.0, 1.0],
            "side": ["buy", "sell", "buy"],
        }
    )

    manifest = snapshot_dataset(
        connector=_StaticConnector(df),
        source="ccxt",
        symbol="BTCUSDT",
        start_date="2024-01-01",
        end_date="2024-01-02",
        connector_kwargs={},
        output_dir=tmp_path,
    )
    manifest_path = tmp_path / manifest["dataset_id"] / "manifest.json"

    data_path = (
        tmp_path
        / manifest["dataset_id"]
        / ("trades.parquet" if manifest["format"] == "parquet" else "trades.csv")
    )
    tampered = df.copy()
    tampered.loc[0, "price"] = 999.0
    if manifest["format"] == "parquet":
        tampered.to_parquet(data_path, index=False)
    else:
        tampered.to_csv(data_path, index=False)

    with pytest.raises(DataValidationError):
        load_manifest(manifest_path)
