"""
Timestamp parsing and normalization helpers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd


def normalize_datetime(value: Optional[datetime]) -> Optional[pd.Timestamp]:
    """Normalize a single datetime to UTC-aware pandas Timestamp."""
    if value is None:
        return None
    parsed = pd.to_datetime(value)
    if parsed.tzinfo is None:
        parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed


def _infer_epoch_unit(values: pd.Series) -> str:
    """Infer epoch unit from numeric magnitude."""
    if values.empty:
        return "s"
    sample = values.dropna()
    if sample.empty:
        return "s"
    median = sample.abs().median()
    if median >= 1e18:
        return "ns"
    if median >= 1e15:
        return "us"
    if median >= 1e12:
        return "ms"
    if median >= 1e9:
        return "s"
    return "s"


def parse_timestamp_series(
    series: pd.Series,
    unit: Optional[str] = None,
    utc: bool = True,
    errors: str = "coerce",
    numeric_ratio_threshold: float = 0.9,
) -> pd.Series:
    """Parse a timestamp series handling numeric epochs and ISO strings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = series.copy()
    else:
        numeric_series = None
        numeric_ratio = 0.0
        if pd.api.types.is_numeric_dtype(series):
            numeric_series = series
            numeric_ratio = 1.0
        else:
            numeric_series = pd.to_numeric(series, errors="coerce")
            numeric_ratio = numeric_series.notna().mean()

        if numeric_ratio >= numeric_ratio_threshold:
            inferred_unit = unit or _infer_epoch_unit(numeric_series.dropna())
            parsed = pd.to_datetime(
                numeric_series, unit=inferred_unit, utc=utc, errors=errors
            )
        else:
            try:
                parsed = pd.to_datetime(
                    series, utc=utc, errors=errors, format="mixed"
                )
            except (TypeError, ValueError):
                parsed = pd.to_datetime(series, utc=utc, errors=errors)
            # Pandas may fail to parse valid mixed-format strings in one vectorized pass.
            # Retry unresolved values by first treating numeric strings as epochs, then by
            # per-value datetime parsing.
            if errors == "coerce":
                unresolved_mask = series.notna() & parsed.isna()
                if unresolved_mask.any():
                    unresolved = series.loc[unresolved_mask]
                    unresolved_numeric = pd.to_numeric(unresolved, errors="coerce")
                    numeric_mask = unresolved_numeric.notna()

                    if numeric_mask.any():
                        inferred_unit = unit or _infer_epoch_unit(
                            unresolved_numeric.loc[numeric_mask]
                        )
                        parsed_numeric = pd.to_datetime(
                            unresolved_numeric.loc[numeric_mask],
                            unit=inferred_unit,
                            utc=utc,
                            errors="coerce",
                        )
                        parsed.loc[parsed_numeric.index] = parsed_numeric

                    still_unresolved = unresolved_mask & parsed.isna()
                    if still_unresolved.any():
                        reparsed_values = series.loc[
                            still_unresolved
                        ].apply(
                            lambda value: pd.to_datetime(
                                value, utc=utc, errors="coerce"
                            )
                        )
                        if reparsed_values.notna().any():
                            parsed.loc[still_unresolved] = reparsed_values

                    parsed = pd.to_datetime(parsed, utc=utc, errors=errors)

    if utc:
        if parsed.dt.tz is None:
            parsed = parsed.dt.tz_localize("UTC")
        else:
            parsed = parsed.dt.tz_convert("UTC")

    return parsed
