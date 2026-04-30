import pytest
from datetime import datetime, timezone, timedelta
import pandas as pd  # Import pandas
from vpin_lab import VPINConfig, VPINPipeline
from vpin_lab.data_sources.models import TradeData, trades_to_dataframe


# Helper to create a timezone object for testing non-UTC timezones
def get_est_timezone():
    # EST is UTC-5
    return timezone(timedelta(hours=-5))


def test_trade_data_timestamp_naive():
    """Test that a naive timestamp is converted to UTC."""
    naive_dt = datetime(2023, 1, 1, 12, 0, 0)
    trade = TradeData(
        timestamp=naive_dt,
        price=100,
        quantity=10,
        side=None,
        is_buyer_maker=None,
        trade_id=None,
    )
    assert trade.timestamp.tzinfo == timezone.utc
    assert (
        trade.timestamp.hour == 12
    )  # Hour should remain the same as it's interpreted as UTC


def test_trade_data_timestamp_non_utc():
    """Test that a non-UTC timestamp is converted to UTC."""
    est_tz = get_est_timezone()
    local_dt = datetime(2023, 1, 1, 12, 0, 0, tzinfo=est_tz)  # 12:00 EST
    trade = TradeData(
        timestamp=local_dt,
        price=100,
        quantity=10,
        side=None,
        is_buyer_maker=None,
        trade_id=None,
    )
    assert trade.timestamp.tzinfo == timezone.utc
    # 12:00 EST is 17:00 UTC
    assert trade.timestamp.hour == 17
    assert trade.timestamp.minute == 0
    assert trade.timestamp.second == 0


def test_trade_data_timestamp_already_utc():
    """Test that a UTC timestamp remains UTC."""
    utc_dt = datetime(2023, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    trade = TradeData(
        timestamp=utc_dt,
        price=100,
        quantity=10,
        side=None,
        is_buyer_maker=None,
        trade_id=None,
    )
    assert trade.timestamp.tzinfo == timezone.utc
    assert trade.timestamp.hour == 12
    assert trade.timestamp.minute == 0
    assert trade.timestamp.second == 0


def test_trade_data_timestamp_pandas_timestamp_naive():
    """Test with a naive pandas Timestamp."""
    naive_pdt = pd.Timestamp("2023-01-01 12:00:00")
    trade = TradeData(
        timestamp=naive_pdt,
        price=100,
        quantity=10,
        side=None,
        is_buyer_maker=None,
        trade_id=None,
    )
    assert trade.timestamp.tzinfo == timezone.utc
    assert trade.timestamp.hour == 12


def test_trade_data_timestamp_pandas_timestamp_with_tz():
    """Test with a timezone-aware pandas Timestamp (non-UTC)."""
    # Create a pandas Timestamp with a specific timezone, e.g., US/Eastern
    # Pandas uses pytz-style timezone names
    try:
        aware_pdt = pd.Timestamp(
            "2023-01-01 12:00:00", tz="US/Eastern"
        )  # 12:00 US/Eastern
    except Exception as e:
        pytest.skip(
            f"Could not create timezone-aware pandas Timestamp, possibly due to pytz/tzdata not being available in test environment: {e}"
        )

    trade = TradeData(
        timestamp=aware_pdt,
        price=100,
        quantity=10,
        side=None,
        is_buyer_maker=None,
        trade_id=None,
    )
    assert trade.timestamp.tzinfo == timezone.utc
    # 12:00 US/Eastern (EST, assuming standard time) is 17:00 UTC.
    # Pandas handles DST, so this might be 16:00 UTC if it falls in EDT.
    # For simplicity, we'll check if it's one of the expected UTC hours.
    assert trade.timestamp.hour in (16, 17)  # Accommodate EST/EDT


def test_trade_data_timestamp_pandas_timestamp_utc():
    """Test with a pandas Timestamp already in UTC."""
    utc_pdt = pd.Timestamp("2023-01-01 12:00:00", tz="UTC")
    trade = TradeData(
        timestamp=utc_pdt,
        price=100,
        quantity=10,
        side=None,
        is_buyer_maker=None,
        trade_id=None,
    )
    assert trade.timestamp.tzinfo == timezone.utc
    assert trade.timestamp.hour == 12


def test_trades_to_dataframe_pipeline_roundtrip():
    """Ensure trades_to_dataframe integrates with pipeline."""
    trades = [
        TradeData(
            timestamp=datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
            price=100.0,
            quantity=0.6,
            side="buy",
            is_buyer_maker=None,
            trade_id=None,
        ),
        TradeData(
            timestamp=datetime(2024, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
            price=100.5,
            quantity=0.6,
            side="sell",
            is_buyer_maker=None,
            trade_id=None,
        ),
    ]

    df = trades_to_dataframe(trades)
    assert "timestamp" in df.columns

    config = VPINConfig(
        bucket_volume_size=1.0, window_length=1, classifier_type="direct_side"
    )
    pipeline = VPINPipeline(config=config)
    result = pipeline.run_from_dataframe(df, symbol="TEST")

    assert result.total_trades == len(df)
    assert result.total_buckets > 0
    assert len(result.vpin_values) > 0
