#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Behavior regressions for CCXT connector and live pipeline internals.
"""

from __future__ import annotations

import time
from unittest.mock import Mock

import pandas as pd
import pytest

from vpin_lab import CCXTConnector, LiveVPINPipeline, VPINConfig, VPINPipeline
from vpin_lab.exceptions import DataSourceError


def test_fetch_trades_limit_is_total_cap_across_pages() -> None:
    """`limit` should cap total returned rows across paginated fetches."""
    connector = CCXTConnector(exchange_id="binance")
    connector.is_connected = True
    connector.exchange = Mock()
    connector.exchange.markets = {"BTC/USDT": {"symbol": "BTC/USDT"}}

    base_ts = 1700000000000
    call_counter = {"count": 0}

    def fetch_trades(symbol, since=None, limit=None):
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            return [
                {
                    "id": "t1",
                    "timestamp": base_ts,
                    "price": 100.0,
                    "amount": 1.0,
                    "side": "buy",
                },
                {
                    "id": "t2",
                    "timestamp": base_ts + 1,
                    "price": 101.0,
                    "amount": 1.0,
                    "side": "sell",
                },
            ]
        return [
            {
                "id": "t3",
                "timestamp": base_ts + 2,
                "price": 102.0,
                "amount": 1.0,
                "side": "buy",
            }
        ]

    connector.exchange.fetch_trades = fetch_trades

    df = connector.fetch_trades("BTC/USDT", limit=2, max_pages=10)

    assert len(df) == 2
    assert call_counter["count"] == 1


def test_fetch_trades_with_zero_limit_returns_empty_dataframe() -> None:
    """A zero limit should short-circuit and return no rows."""
    connector = CCXTConnector(exchange_id="binance")
    connector.is_connected = True
    connector.exchange = Mock()
    connector.exchange.markets = {"BTC/USDT": {"symbol": "BTC/USDT"}}
    connector.exchange.fetch_trades = Mock(
        side_effect=AssertionError("fetch_trades should not be called when limit=0")
    )

    df = connector.fetch_trades("BTC/USDT", limit=0)

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_fetch_trades_normalizes_string_maker_flags_without_inversion() -> None:
    """String maker flags should retain semantics after normalization."""
    connector = CCXTConnector(exchange_id="binance")
    connector.is_connected = True
    connector.exchange = Mock()
    connector.exchange.markets = {"BTC/USDT": {"symbol": "BTC/USDT"}}
    connector.exchange.fetch_trades = Mock(
        return_value=[
            {
                "id": "t1",
                "timestamp": 1700000000000,
                "price": 100.0,
                "amount": 1.0,
                "side": "buy",
                "info": {"isBuyerMaker": "false"},
            },
            {
                "id": "t2",
                "timestamp": 1700000000001,
                "price": 101.0,
                "amount": 1.5,
                "side": "sell",
                "info": {"maker": "true"},
            },
        ]
    )

    df = connector.fetch_trades("BTC/USDT", limit=2)

    assert df["is_buyer_maker"].tolist() == [False, True]


def test_live_pipeline_splits_oversized_trade_across_buckets() -> None:
    """Oversized trades should be split across multiple bucket boundaries."""
    config = VPINConfig(
        bucket_volume_size=1.0, window_length=2, classifier_type="direct_side"
    )
    connector = CCXTConnector(exchange_id="binance")
    live_pipeline = LiveVPINPipeline(config=config, ccxt_connector=connector)

    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01T00:00:00Z"]),
            "price": [100.0],
            "quantity": [2.5],
            "side": ["buy"],
        }
    )

    live_pipeline._process_new_trades(df)

    assert len(live_pipeline.bucket_buffer) == 2
    assert live_pipeline.bucket_buffer[0].total_volume == pytest.approx(1.0)
    assert live_pipeline.bucket_buffer[1].total_volume == pytest.approx(1.0)
    assert live_pipeline.current_bucket_volume == pytest.approx(0.5)


def test_batch_live_bucketing_parity_with_split_oversized_option() -> None:
    """Batch bucketer can match live split behavior when parity option is enabled."""
    config = VPINConfig(
        bucket_volume_size=1.0,
        window_length=1,
        classifier_type="direct_side",
        bucketing_split_oversized_trades=True,
    )
    trades = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01T00:00:00Z"]),
            "price": [100.0],
            "quantity": [2.5],
            "side": ["buy"],
        }
    )

    batch_pipeline = VPINPipeline(config=config)
    batch_pipeline.run_from_dataframe(trades, symbol="BTCUSDT")

    live_pipeline = LiveVPINPipeline(
        config=config, ccxt_connector=CCXTConnector(exchange_id="binance")
    )
    live_pipeline._process_new_trades(trades)

    assert [bucket.total_volume for bucket in batch_pipeline.buckets[:2]] == pytest.approx(
        [bucket.total_volume for bucket in live_pipeline.bucket_buffer]
    )
    assert batch_pipeline.buckets[-1].total_volume == pytest.approx(
        live_pipeline.current_bucket_volume
    )


def test_stream_worker_recovers_after_transient_fetch_error(monkeypatch) -> None:
    """Streaming worker should continue polling after recoverable fetch errors."""
    connector = CCXTConnector(exchange_id="binance")
    connector.is_connected = True
    connector.exchange = Mock()
    call_counter = {"count": 0}

    def fetch_trades(symbol, limit=None, since=None):
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            raise DataSourceError("temporary fetch failure")
        connector.stream_stop_event.set()
        return [
            {
                "id": "t1",
                "timestamp": 1700000000000,
                "price": 100.0,
                "amount": 1.0,
                "side": "buy",
            }
        ]

    connector.exchange.fetch_trades = fetch_trades
    batches = []
    connector.stream_callback = lambda df: batches.append(df)

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    connector.stream_stop_event.clear()
    connector._stream_worker("BTC/USDT", poll_interval=0.0, batch_size=10)

    assert call_counter["count"] >= 2
    assert len(batches) == 1
    assert len(batches[0]) == 1


def test_live_pipeline_processes_recovered_stream_batch(monkeypatch) -> None:
    """Live pipeline should process trades after a transient streaming failure."""
    config = VPINConfig(
        bucket_volume_size=1.0, window_length=2, classifier_type="direct_side"
    )
    connector = CCXTConnector(exchange_id="binance")
    connector.is_connected = True
    connector.exchange = Mock()
    connector.exchange.markets = {"BTC/USDT": {"symbol": "BTC/USDT"}}
    live_pipeline = LiveVPINPipeline(config=config, ccxt_connector=connector)
    call_counter = {"count": 0}

    def fetch_trades(symbol, limit=None, since=None):
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            raise DataSourceError("temporary fetch failure")
        connector.stream_stop_event.set()
        return [
            {
                "id": "t1",
                "timestamp": 1700000000000,
                "price": 100.0,
                "amount": 1.0,
                "side": "buy",
            },
            {
                "id": "t2",
                "timestamp": 1700000001000,
                "price": 101.0,
                "amount": 1.0,
                "side": "sell",
            },
        ]

    connector.exchange.fetch_trades = fetch_trades
    connector.stream_callback = live_pipeline._process_new_trades

    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    connector.stream_stop_event.clear()
    connector._stream_worker("BTC/USDT", poll_interval=0.0, batch_size=10)

    assert call_counter["count"] >= 2
    assert live_pipeline.total_trades_processed == 2
    assert live_pipeline.total_buckets_created == 2
    assert len(live_pipeline.vpin_buffer) == 1
