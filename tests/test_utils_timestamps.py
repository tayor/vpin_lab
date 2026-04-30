#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for timestamp parsing utilities."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from vpin_lab.utils.timestamps import (
    _infer_epoch_unit,
    normalize_datetime,
    parse_timestamp_series,
)


def test_normalize_datetime_none():
    """None values should stay None."""
    assert normalize_datetime(None) is None


def test_normalize_datetime_converts_naive_to_utc():
    """Naive datetimes are localized to UTC."""
    value = datetime(2024, 1, 1, 12, 0, 0)
    normalized = normalize_datetime(value)
    assert normalized.tzinfo is not None
    assert normalized.tz_convert("UTC").tzinfo == timezone.utc
    assert normalized.tzinfo == timezone.utc


def test_normalize_datetime_converts_aware_to_utc():
    """Aware datetimes are converted to UTC."""
    value = datetime(2024, 1, 1, 7, 0, 0, tzinfo=timezone.utc)
    normalized = normalize_datetime(value)
    assert normalized.tzinfo == timezone.utc
    assert normalized == pd.Timestamp(value)


def test_infer_epoch_unit_empty_or_all_nan():
    """Missing values infer to seconds."""
    assert _infer_epoch_unit(pd.Series([])) == "s"
    assert _infer_epoch_unit(pd.Series([None, float("nan")])) == "s"


def test_infer_epoch_unit_scales():
    """Infer scale from epoch magnitude."""
    assert _infer_epoch_unit(pd.Series([1_000_000_000])) == "s"
    assert _infer_epoch_unit(pd.Series([1_000_000_000_000])) == "ms"
    assert _infer_epoch_unit(pd.Series([1_000_000_000_000_000])) == "us"
    assert _infer_epoch_unit(pd.Series([1_000_000_000_000_000_000])) == "ns"


def test_parse_timestamp_series_infers_numeric_unit():
    """Numeric epoch-like timestamps are inferred from magnitude."""
    parsed = parse_timestamp_series(pd.Series([1700000000, 1700003600]))
    assert parsed.dt.tz is not None
    assert parsed[0] == pd.Timestamp("2023-11-14 22:13:20+00:00")


def test_parse_timestamp_series_accepts_explicit_unit():
    """Explicit unit overrides inferred unit."""
    parsed = parse_timestamp_series(pd.Series([1_700_000_000_000]), unit="ms")
    assert parsed[0] == pd.Timestamp("2023-11-14 22:13:20+00:00")


def test_parse_timestamp_series_iso_string_with_invalid_values_coerces():
    """Mixed strings should coerce invalid values to NaT by default."""
    raw = pd.Series(["2024-01-01T00:00:00", "bad-date", "2024-01-02"])
    parsed = parse_timestamp_series(raw, errors="coerce")
    assert parsed.isna().sum() == 1
    assert parsed.dtype.tz is not None


def test_parse_timestamp_series_raises_on_invalid_with_errors_raise():
    """errors='raise' should bubble parse exceptions."""
    with pytest.raises(ValueError):
        parse_timestamp_series(pd.Series(["bad-date"]), errors="raise")


def test_parse_timestamp_series_mixed_numeric_ratio_threshold():
    """Mixed strings/numbers below threshold use direct datetime parsing."""
    raw = pd.Series(["1700000000000", "not-a-timestamp", "2024-01-01T00:00:00Z"])
    parsed = parse_timestamp_series(raw, numeric_ratio_threshold=0.9, errors="coerce")
    assert parsed.isna().sum() == 1
    assert parsed.dtype.tz is not None
