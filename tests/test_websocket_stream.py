#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for WebSocket streaming module.

Tests CCXTWebSocketStream and LiveVPINStream with mocked CCXT Pro.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch, MagicMock
import pandas as pd

from vpin_lab.websocket import CCXTWebSocketStream, LiveVPINStream


class TestCCXTWebSocketStream:
    """Test CCXTWebSocketStream class."""

    @pytest.fixture
    def mock_ccxtpro(self):
        """Create mock ccxt.pro module."""
        mock_module = MagicMock()
        mock_exchange = MagicMock()
        mock_exchange.set_sandbox_mode = Mock()
        mock_exchange.close = AsyncMock()
        mock_exchange.watch_trades = AsyncMock(
            return_value=[
                {
                    "id": "1",
                    "timestamp": 1704067200000,
                    "datetime": "2024-01-01T00:00:00Z",
                    "symbol": "BTC/USDT",
                    "price": 50000.0,
                    "amount": 1.0,
                    "side": "buy",
                }
            ]
        )
        mock_exchange.watch_ticker = AsyncMock(
            return_value={
                "symbol": "BTC/USDT",
                "last": 50000.0,
                "bid": 49999.0,
                "ask": 50001.0,
            }
        )
        mock_exchange.watch_order_book = AsyncMock(
            return_value={
                "symbol": "BTC/USDT",
                "bids": [[49999.0, 10.0]],
                "asks": [[50001.0, 10.0]],
            }
        )
        mock_module.binance = Mock(return_value=mock_exchange)
        return mock_module, mock_exchange

    def test_stream_creation(self):
        """Test basic stream creation."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT"], buffer_size=1000
                )

                assert stream.exchange_name == "binance"
                assert stream.symbols == ["BTC/USDT"]
                assert stream.buffer_size == 1000
                assert not stream.is_running

    def test_add_symbol(self):
        """Test adding symbols dynamically."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(exchange="binance", symbols=["BTC/USDT"])

                stream.add_symbol("ETH/USDT")

                assert "ETH/USDT" in stream.symbols
                assert "ETH/USDT" in stream._trade_buffers

    def test_remove_symbol(self):
        """Test removing symbols."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT", "ETH/USDT"]
                )

                stream.remove_symbol("ETH/USDT")

                assert "ETH/USDT" not in stream.symbols
                assert "ETH/USDT" not in stream._trade_buffers

    def test_get_buffered_trades_empty(self):
        """Test getting trades from empty buffer."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(exchange="binance", symbols=["BTC/USDT"])

                trades = stream.get_buffered_trades("BTC/USDT")
                assert trades == []

    def test_get_trades_dataframe_empty(self):
        """Test getting trades DataFrame from empty buffer."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(exchange="binance", symbols=["BTC/USDT"])

                df = stream.get_trades_dataframe("BTC/USDT")
                assert isinstance(df, pd.DataFrame)
                assert df.empty

    def test_get_buffered_trades_unknown_symbol(self):
        """Test getting trades for unknown symbol."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(exchange="binance", symbols=["BTC/USDT"])

                trades = stream.get_buffered_trades("UNKNOWN/USDT")
                assert trades == []

    @pytest.mark.asyncio
    async def test_start_stop_lifecycle(self, mock_ccxtpro):
        """Test start and stop lifecycle."""
        mock_module, mock_exchange = mock_ccxtpro

        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", mock_module):
                trade_callback = AsyncMock()

                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT"], on_trade=trade_callback
                )

                # Start stream
                await asyncio.wait_for(stream.start(), timeout=1.0)
                assert stream.is_running

                # Wait a bit for tasks to start
                await asyncio.sleep(0.1)

                # Stop stream
                await asyncio.wait_for(stream.stop(), timeout=1.0)
                assert not stream.is_running
                assert len(stream._tasks) == 0
                assert not any(not task.done() for task in stream._tasks)

    @pytest.mark.asyncio
    async def test_start_already_running(self, mock_ccxtpro):
        """Test starting an already running stream."""
        mock_module, mock_exchange = mock_ccxtpro

        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", mock_module):
                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT"], on_trade=AsyncMock()
                )

                await asyncio.wait_for(stream.start(), timeout=1.0)

                # Try starting again - should not error
                await asyncio.wait_for(stream.start(), timeout=1.0)

                await asyncio.wait_for(stream.stop(), timeout=1.0)

    @pytest.mark.asyncio
    async def test_remove_symbol_stops_runtime_callbacks(self, mock_ccxtpro):
        """Removing a symbol should stop callbacks for that symbol."""
        mock_module, mock_exchange = mock_ccxtpro

        async def _watch_trades(_symbol):
            await asyncio.sleep(0.01)
            return [
                {
                    "id": "1",
                    "timestamp": 1704067200000,
                    "datetime": "2024-01-01T00:00:00Z",
                    "symbol": "BTC/USDT",
                    "price": 50000.0,
                    "amount": 1.0,
                    "side": "buy",
                }
            ]

        mock_exchange.watch_trades = AsyncMock(side_effect=_watch_trades)

        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", mock_module):
                trade_callback = AsyncMock()

                stream = CCXTWebSocketStream(
                    exchange="binance",
                    symbols=["BTC/USDT"],
                    on_trade=trade_callback,
                )

                await asyncio.wait_for(stream.start(), timeout=1.0)
                await asyncio.sleep(0.05)
                stream.remove_symbol("BTC/USDT")
                count_after_remove = trade_callback.await_count
                await asyncio.sleep(0.05)

                assert trade_callback.await_count == count_after_remove
                await asyncio.wait_for(stream.stop(), timeout=1.0)

    @pytest.mark.asyncio
    async def test_trade_stream_reconnects_after_transient_error(self, mock_ccxtpro):
        """Transient trade stream failures should retry and recover."""
        mock_module, mock_exchange = mock_ccxtpro
        attempts = {"count": 0}
        stream = None

        async def _watch_trades(_symbol):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("temporary disconnect")
            return [
                {
                    "id": "recover-1",
                    "timestamp": 1704067200000,
                    "symbol": "BTC/USDT",
                    "price": 50000.0,
                    "amount": 1.0,
                    "side": "buy",
                }
            ]

        mock_exchange.watch_trades = AsyncMock(side_effect=_watch_trades)

        async def _on_trade(_symbol, _trade):
            if stream is not None:
                stream._running = False
                stream.symbols = []

        trade_callback = AsyncMock(side_effect=_on_trade)

        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", mock_module):
                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT"], on_trade=trade_callback
                )
                await asyncio.wait_for(stream.start(), timeout=1.0)
                for _ in range(50):
                    if trade_callback.await_count > 0:
                        break
                    await asyncio.sleep(0.05)
                await asyncio.wait_for(stream.stop(), timeout=1.0)

        assert attempts["count"] >= 2
        assert trade_callback.await_count == 1

    @pytest.mark.asyncio
    async def test_ticker_stream_reconnects_after_transient_error(self, mock_ccxtpro):
        """Transient ticker failures should retry and deliver the next tick."""
        mock_module, mock_exchange = mock_ccxtpro
        attempts = {"count": 0}
        stream = None

        async def _watch_ticker(_symbol):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("temporary ticker disconnect")
            if stream is not None:
                stream._running = False
                stream.symbols = []
            return {"symbol": "BTC/USDT", "last": 50000.0}

        mock_exchange.watch_ticker = AsyncMock(side_effect=_watch_ticker)
        ticker_callback = AsyncMock()

        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", mock_module):
                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT"], on_ticker=ticker_callback
                )
                await asyncio.wait_for(stream.start(), timeout=1.0)
                for _ in range(50):
                    if ticker_callback.await_count > 0:
                        break
                    await asyncio.sleep(0.05)
                await asyncio.wait_for(stream.stop(), timeout=1.0)

        assert attempts["count"] >= 2
        assert ticker_callback.await_count == 1

    def test_sandbox_mode(self):
        """Test sandbox mode initialization."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(
                    exchange="binance", symbols=["BTC/USDT"], sandbox=True
                )

                assert stream.sandbox is True

    def test_api_credentials(self):
        """Test API credential storage."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = CCXTWebSocketStream(
                    exchange="binance",
                    symbols=["BTC/USDT"],
                    api_key="test_key",
                    api_secret="test_secret",
                )

                assert stream.api_key == "test_key"
                assert stream.api_secret == "test_secret"


class TestLiveVPINStream:
    """Test LiveVPINStream class."""

    def test_live_vpin_creation(self):
        """Test LiveVPINStream creation."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = LiveVPINStream(
                    exchange="binance",
                    symbols=["BTC/USDT"],
                    bucket_size=10000.0,
                    window_size=50,
                )

                assert stream.symbols == ["BTC/USDT"]
                assert stream.update_interval == 5.0

    def test_live_vpin_custom_interval(self):
        """Test LiveVPINStream with custom update interval."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = LiveVPINStream(
                    exchange="binance",
                    symbols=["BTC/USDT"],
                    update_interval_seconds=10.0,
                )

                assert stream.update_interval == 10.0

    def test_trade_to_dataframe_invalid_timestamp(self):
        """Test malformed timestamps are dropped without raising."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = LiveVPINStream(exchange="binance", symbols=["BTC/USDT"])
                trade = {
                    "timestamp": "not-a-timestamp",
                    "price": 50000.0,
                    "amount": 0.25,
                    "side": "buy",
                }

                assert stream._trade_to_dataframe(trade) is None

    @pytest.mark.asyncio
    async def test_handle_trade_skips_malformed_timestamp_payload(self):
        """Test malformed trades do not reach pipeline processing."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", MagicMock()):
                stream = LiveVPINStream(exchange="binance", symbols=["BTC/USDT"])
                pipeline = MagicMock()
                stream._pipelines["BTC/USDT"] = pipeline

                trade = {
                    "timestamp": "bad",
                    "price": 50000.0,
                    "amount": 1.0,
                    "side": "sell",
                }

                await stream._handle_trade("BTC/USDT", trade)

                pipeline._process_new_trades.assert_not_called()

    @pytest.mark.asyncio
    async def test_live_vpin_start_stop(self):
        """Test LiveVPINStream start and stop."""
        mock_module = MagicMock()
        mock_exchange = MagicMock()
        mock_exchange.set_sandbox_mode = Mock()
        mock_exchange.close = AsyncMock()
        mock_exchange.watch_trades = AsyncMock(return_value=[])
        mock_module.binance = Mock(return_value=mock_exchange)

        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", True):
            with patch("vpin_lab.websocket.ccxtpro", mock_module):
                callback = AsyncMock()

                stream = LiveVPINStream(
                    exchange="binance", symbols=["BTC/USDT"], on_vpin_update=callback
                )

                await asyncio.wait_for(stream.start(), timeout=1.0)
                await asyncio.sleep(0.1)
                await asyncio.wait_for(stream.stop(), timeout=1.0)


class TestCCXTProNotAvailable:
    """Test behavior when CCXT Pro is not available."""

    def test_import_error_without_ccxtpro(self):
        """Test that ImportError is raised when ccxt.pro is not available."""
        with patch("vpin_lab.websocket.CCXT_PRO_AVAILABLE", False):
            with pytest.raises(ImportError, match="ccxt.pro is required"):
                CCXTWebSocketStream(exchange="binance", symbols=["BTC/USDT"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
