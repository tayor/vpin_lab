#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data models for VPIN Lab.

This module defines Pydantic models for standardized data structures used
throughout the VPIN analysis pipeline.

The upstream project targets Pydantic v2, but the execution environment for
these exercises may provide Pydantic v1. Import helpers from
:mod:`vpin_lab.utils.pydantic_compat` to keep the models importable and
behaviourally consistent across Pydantic majors.
"""

from datetime import datetime, timezone
from typing import List, Optional, Union
import math

import numpy as np
import pandas as pd

from ..utils.pydantic_compat import (
    BaseModel,
    ConfigDict,
    Field,
    PYDANTIC_V2,
    field_validator,
    model_validator,
    root_validator,
)


class TradeData(BaseModel):
    """Standardized trade data model."""

    timestamp: datetime = Field(..., description="Trade timestamp in UTC")
    price: float = Field(..., gt=0, description="Trade price")
    quantity: float = Field(..., gt=0, description="Trade quantity/volume")
    side: Optional[str] = Field(None, description="Trade side: 'buy' or 'sell'")
    is_buyer_maker: Optional[bool] = Field(None, description="Whether buyer is maker")
    trade_id: Optional[Union[str, int]] = Field(
        None, description="Unique trade identifier"
    )

    @field_validator("side")
    @classmethod
    def validate_side(cls, v):
        """Validate trade side."""
        if v is not None and v not in ["buy", "sell"]:
            raise ValueError("side must be 'buy' or 'sell'")
        return v

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v):
        """Ensure timestamp is timezone-aware UTC."""
        if v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return v.astimezone(timezone.utc)

    if PYDANTIC_V2:
        model_config = ConfigDict(arbitrary_types_allowed=True)
    else:  # pragma: no cover

        class Config:
            arbitrary_types_allowed = True


class QuoteData(BaseModel):
    """Standardized quote/order book data model."""

    timestamp: datetime = Field(..., description="Quote timestamp in UTC")
    bid_price: float = Field(..., gt=0, description="Best bid price")
    ask_price: float = Field(..., gt=0, description="Best ask price")
    bid_quantity: float = Field(..., gt=0, description="Best bid quantity")
    ask_quantity: float = Field(..., gt=0, description="Best ask quantity")

    if PYDANTIC_V2:

        @model_validator(mode="after")
        def validate_spread(self):
            """Validate that ask price is greater than bid price."""
            if self.ask_price <= self.bid_price:
                raise ValueError("ask_price must be greater than bid_price")
            return self

    else:

        @root_validator(allow_reuse=True)
        def validate_spread(cls, values):
            """Validate that ask price is greater than bid price (v1)."""
            ask = values.get("ask_price")
            bid = values.get("bid_price")
            if ask is not None and bid is not None and ask <= bid:
                raise ValueError("ask_price must be greater than bid_price")
            return values

    @property
    def mid_price(self) -> float:
        """Calculate mid price."""
        return (self.bid_price + self.ask_price) / 2

    @property
    def spread(self) -> float:
        """Calculate bid-ask spread."""
        return self.ask_price - self.bid_price

    @property
    def spread_bps(self) -> float:
        """Calculate spread in basis points."""
        return (self.spread / self.mid_price) * 10000


class BucketData(BaseModel):
    """Volume bucket data model."""

    bucket_id: int = Field(..., ge=0, description="Bucket sequence number")
    start_time: datetime = Field(..., description="Bucket start timestamp")
    end_time: datetime = Field(..., description="Bucket end timestamp")
    total_volume: float = Field(..., gt=0, description="Total volume in bucket")
    buy_volume: float = Field(..., ge=0, description="Buy volume in bucket")
    sell_volume: float = Field(..., ge=0, description="Sell volume in bucket")
    trade_count: int = Field(..., ge=0, description="Number of trades in bucket")
    vwap: Optional[float] = Field(
        None, gt=0, description="Volume-weighted average price"
    )

    @field_validator("start_time", "end_time", mode="before")
    @classmethod
    def normalize_bucket_time(cls, v):
        """Normalize bucket timestamps to UTC-aware datetime."""
        if isinstance(v, np.datetime64):
            v = pd.Timestamp(v)
        if isinstance(v, pd.Timestamp):
            v = v.to_pydatetime()
        if isinstance(v, datetime):
            if v.tzinfo is None:
                v = v.replace(tzinfo=timezone.utc)
            else:
                v = v.astimezone(timezone.utc)
        return v

    if PYDANTIC_V2:

        @model_validator(mode="after")
        def validate_volume_sum(self):
            """Validate that buy + sell volume equals total volume."""
            total_calculated = self.buy_volume + self.sell_volume
            if not math.isclose(
                total_calculated, self.total_volume, rel_tol=1e-6, abs_tol=1e-6
            ):
                raise ValueError(
                    f"buy_volume + sell_volume ({total_calculated}) "
                    f"must equal total_volume ({self.total_volume})"
                )
            return self

    else:

        @root_validator(allow_reuse=True)
        def validate_volume_sum(cls, values):
            """Validate that buy + sell volume equals total volume (v1)."""
            buy_volume = values.get("buy_volume")
            sell_volume = values.get("sell_volume")
            total_volume = values.get("total_volume")

            if buy_volume is None or sell_volume is None or total_volume is None:
                return values

            total_calculated = buy_volume + sell_volume
            if not math.isclose(
                total_calculated, total_volume, rel_tol=1e-6, abs_tol=1e-6
            ):
                raise ValueError(
                    f"buy_volume + sell_volume ({total_calculated}) "
                    f"must equal total_volume ({total_volume})"
                )
            return values

    @property
    def order_imbalance(self) -> float:
        """Calculate order imbalance."""
        return abs(self.buy_volume - self.sell_volume)

    @property
    def signed_order_imbalance(self) -> float:
        """Calculate signed order imbalance (buy - sell)."""
        return self.buy_volume - self.sell_volume

    @property
    def buy_ratio(self) -> float:
        """Calculate buy volume ratio."""
        return self.buy_volume / self.total_volume if self.total_volume > 0 else 0

    @property
    def sell_ratio(self) -> float:
        """Calculate sell volume ratio."""
        return self.sell_volume / self.total_volume if self.total_volume > 0 else 0

    @property
    def duration_seconds(self) -> float:
        """Calculate bucket duration in seconds."""
        return (self.end_time - self.start_time).total_seconds()


class VPINData(BaseModel):
    """VPIN calculation result data model."""

    timestamp: datetime = Field(..., description="VPIN calculation timestamp")
    bucket_id: int = Field(..., ge=0, description="Associated bucket ID")
    vpin: float = Field(..., ge=0, le=1, description="VPIN value")
    vpin_cdf: Optional[float] = Field(None, ge=0, le=1, description="VPIN CDF value")
    window_start_bucket: int = Field(
        ..., ge=0, description="Start bucket of calculation window"
    )
    window_end_bucket: int = Field(
        ..., ge=0, description="End bucket of calculation window"
    )
    total_volume_in_window: float = Field(
        ..., gt=0, description="Total volume in calculation window"
    )
    total_imbalance_in_window: float = Field(
        ..., ge=0, description="Total order imbalance in window"
    )
    net_order_imbalance_in_window: Optional[float] = Field(
        None, description="Signed net order imbalance in window (buy - sell)"
    )
    directional_vpin: Optional[float] = Field(
        None,
        ge=-1,
        le=1,
        description="Directional VPIN value preserving signed flow direction",
    )

    if PYDANTIC_V2:

        @model_validator(mode="after")
        def validate_window_order(self):
            """Validate that window end is after window start."""
            if self.window_end_bucket < self.window_start_bucket:
                raise ValueError("window_end_bucket must be >= window_start_bucket")
            return self

    else:

        @root_validator(allow_reuse=True)
        def validate_window_order(cls, values):
            """Validate that window end is after window start (v1)."""
            start = values.get("window_start_bucket")
            end = values.get("window_end_bucket")
            if start is not None and end is not None and end < start:
                raise ValueError("window_end_bucket must be >= window_start_bucket")
            return values

    @property
    def window_size(self) -> int:
        """Calculate window size in buckets."""
        return self.window_end_bucket - self.window_start_bucket + 1


class AnalysisResult(BaseModel):
    """Complete VPIN analysis result data model."""

    symbol: str = Field(..., description="Trading symbol")
    start_time: datetime = Field(..., description="Analysis start time")
    end_time: datetime = Field(..., description="Analysis end time")
    total_trades: int = Field(..., ge=0, description="Total number of trades processed")
    total_buckets: int = Field(..., ge=0, description="Total number of buckets created")
    bucket_volume_size: float = Field(..., gt=0, description="Volume per bucket")
    window_length: int = Field(..., gt=0, description="VPIN calculation window length")
    vpin_values: List[VPINData] = Field(..., description="List of VPIN calculations")

    @property
    def analysis_duration(self) -> float:
        """Calculate analysis duration in seconds."""
        return (self.end_time - self.start_time).total_seconds()

    @property
    def mean_vpin(self) -> float:
        """Calculate mean VPIN value."""
        if not self.vpin_values:
            return 0.0
        return sum(v.vpin for v in self.vpin_values) / len(self.vpin_values)

    @property
    def max_vpin(self) -> float:
        """Calculate maximum VPIN value."""
        if not self.vpin_values:
            return 0.0
        return max(v.vpin for v in self.vpin_values)

    @property
    def min_vpin(self) -> float:
        """Calculate minimum VPIN value."""
        if not self.vpin_values:
            return 0.0
        return min(v.vpin for v in self.vpin_values)


def trades_to_dataframe(
    trades: List[TradeData], set_timestamp_index: bool = False
) -> pd.DataFrame:
    """Convert list of TradeData to pandas DataFrame."""
    if not trades:
        return pd.DataFrame()

    data = []
    for trade in trades:
        data.append(
            {
                "timestamp": trade.timestamp,
                "price": trade.price,
                "quantity": trade.quantity,
                "side": trade.side,
                "is_buyer_maker": trade.is_buyer_maker,
                "trade_id": trade.trade_id,
            }
        )

    df = pd.DataFrame(data)
    if set_timestamp_index:
        df.set_index("timestamp", inplace=True)
    return df


def dataframe_to_trades(df: pd.DataFrame) -> List[TradeData]:
    """Convert pandas DataFrame to list of TradeData."""
    trades = []

    for row in df.itertuples(index=True):
        row_dict = row._asdict()
        idx = row_dict.get("Index")
        timestamp = idx if isinstance(idx, datetime) else row_dict.get("timestamp")

        trade = TradeData(
            timestamp=timestamp,
            price=row_dict["price"],
            quantity=row_dict["quantity"],
            side=row_dict.get("side"),
            is_buyer_maker=row_dict.get("is_buyer_maker"),
            trade_id=row_dict.get("trade_id"),
        )
        trades.append(trade)

    return trades


def vpin_data_from_row(
    row: pd.Series, default_timestamp: Optional[datetime] = None
) -> Optional[VPINData]:
    """Safely construct :class:`VPINData` from a pandas row or mapping."""
    row_get = (
        row.get
        if hasattr(row, "get")
        else lambda k, default=None: row[k] if k in row else default
    )

    timestamp = row_get("timestamp", default_timestamp)
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    timestamp = pd.to_datetime(timestamp, utc=True)

    def safe_float(value: Optional[object]) -> Optional[float]:
        if value is None or pd.isna(value):
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if np.isnan(numeric) or np.isinf(numeric):
            return None
        return numeric

    def safe_int(value: Optional[object]) -> Optional[int]:
        if value is None or pd.isna(value):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    vpin_value = safe_float(row_get("vpin"))
    bucket_id = safe_int(row_get("bucket_id"))
    window_start_bucket = safe_int(row_get("window_start_bucket"))
    window_end_bucket = safe_int(row_get("window_end_bucket"))
    total_volume_in_window = safe_float(row_get("total_volume_in_window"))
    total_imbalance_in_window = safe_float(row_get("total_imbalance_in_window"))
    net_order_imbalance_in_window = safe_float(row_get("net_order_imbalance_in_window"))
    directional_vpin = safe_float(row_get("directional_vpin"))

    if vpin_value is None:
        return None
    if bucket_id is None or window_start_bucket is None or window_end_bucket is None:
        return None
    if total_volume_in_window is None or total_volume_in_window <= 0:
        return None
    if total_imbalance_in_window is None or total_imbalance_in_window < 0:
        return None

    vpin_cdf = safe_float(row_get("vpin_cdf"))
    if vpin_cdf is not None and not (0 <= vpin_cdf <= 1):
        vpin_cdf = None
    if directional_vpin is not None and not (-1 <= directional_vpin <= 1):
        directional_vpin = None

    return VPINData(
        timestamp=timestamp.to_pydatetime(),
        bucket_id=bucket_id,
        vpin=vpin_value,
        vpin_cdf=vpin_cdf,
        window_start_bucket=window_start_bucket,
        window_end_bucket=window_end_bucket,
        total_volume_in_window=total_volume_in_window,
        total_imbalance_in_window=total_imbalance_in_window,
        net_order_imbalance_in_window=net_order_imbalance_in_window,
        directional_vpin=directional_vpin,
    )
