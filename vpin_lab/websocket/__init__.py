#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CCXT WebSocket Support for VPIN Lab

This module provides WebSocket-based real-time data streaming
using CCXT Pro for live VPIN calculation.
"""

import asyncio
import importlib
import logging
import sys
from typing import Optional, List, Dict, Any, Callable, Coroutine, cast
from collections import deque
import pandas as pd

ccxtpro = None
CCXT_PRO_AVAILABLE = False
if "ccxt.pro" in sys.modules:
    ccxtpro = sys.modules.get("ccxt.pro")
    CCXT_PRO_AVAILABLE = ccxtpro is not None
else:
    try:
        ccxtpro = importlib.import_module("ccxt.pro")
        CCXT_PRO_AVAILABLE = True
    except ImportError:
        CCXT_PRO_AVAILABLE = False
        ccxtpro = None


class CCXTWebSocketStream:
    """
    WebSocket stream manager for real-time trade data via CCXT Pro.

    Provides real-time trade streaming with automatic reconnection,
    buffering, and callback-based processing.

    Requires ccxt.pro (CCXT Pro) to be installed.

    Example usage:
        stream = CCXTWebSocketStream(
            exchange="binance",
            symbols=["BTC/USDT", "ETH/USDT"],
            on_trade=handle_trade
        )

        async def handle_trade(symbol, trade):
            print(f"{symbol}: {trade['price']} x {trade['amount']}")

        await stream.start()
    """

    def __init__(
        self,
        exchange: str = "binance",
        symbols: Optional[List[str]] = None,
        on_trade: Optional[Callable[[str, Dict], Coroutine]] = None,
        on_ticker: Optional[Callable[[str, Dict], Coroutine]] = None,
        on_orderbook: Optional[Callable[[str, Dict], Coroutine]] = None,
        buffer_size: int = 1000,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        sandbox: bool = False,
    ):
        """
        Initialize WebSocket stream.

        Args:
            exchange: Exchange name (e.g., 'binance', 'bybit')
            symbols: List of symbols to subscribe
            on_trade: Callback for trade events
            on_ticker: Callback for ticker events
            on_orderbook: Callback for orderbook events
            buffer_size: Size of trade buffer per symbol
            api_key: API key for authenticated streams
            api_secret: API secret
            sandbox: Use sandbox/testnet mode
        """
        if not CCXT_PRO_AVAILABLE:
            raise ImportError(
                "ccxt.pro is required for WebSocket support. "
                "Install with: pip install ccxt[pro]"
            )

        self.exchange_name = exchange.lower()
        self.symbols = symbols or []
        self.on_trade = on_trade
        self.on_ticker = on_ticker
        self.on_orderbook = on_orderbook
        self.buffer_size = buffer_size

        # Exchange credentials
        self.api_key = api_key
        self.api_secret = api_secret
        self.sandbox = sandbox

        # State
        self._exchange: Any = None
        self._running = False
        self._tasks: List[asyncio.Task] = []
        self._tasks_by_symbol: Dict[str, List[asyncio.Task]] = {}
        self.shutdown_timeout_seconds = 5.0

        # Trade buffers per symbol
        self._trade_buffers: Dict[str, deque] = {}
        for symbol in self.symbols:
            self._trade_buffers[symbol] = deque(maxlen=buffer_size)

        self.logger = logging.getLogger("vpin_lab.websocket.CCXTWebSocketStream")

    async def start(self) -> None:
        """
        Start WebSocket streams for all symbols.
        """
        if self._running:
            self.logger.warning("Stream already running")
            return

        # Initialize exchange
        exchange_class = getattr(ccxtpro, self.exchange_name, None)

        if exchange_class is None:
            raise ValueError(f"Exchange not supported: {self.exchange_name}")

        config = cast(Dict[str, Any], {"enableRateLimit": True})

        if self.api_key and self.api_secret:
            config["apiKey"] = self.api_key
            config["secret"] = self.api_secret

        self._exchange = exchange_class(config)

        if self.sandbox:
            self._exchange.set_sandbox_mode(True)

        self._running = True

        # Start streaming tasks
        for symbol in self.symbols:
            if self.on_trade:
                task = asyncio.create_task(self._watch_trades(symbol))
                self._register_task(symbol, task)

            if self.on_ticker:
                task = asyncio.create_task(self._watch_ticker(symbol))
                self._register_task(symbol, task)

            if self.on_orderbook:
                task = asyncio.create_task(self._watch_orderbook(symbol))
                self._register_task(symbol, task)

        self.logger.info(
            f"Started WebSocket streams for {len(self.symbols)} symbols "
            f"on {self.exchange_name}"
        )

    async def stop(self) -> None:
        """
        Stop all WebSocket streams.
        """
        self._running = False

        # Force-close exchange first to unblock pending watch_* calls.
        if self._exchange:
            try:
                await asyncio.wait_for(
                    self._exchange.close(), timeout=self.shutdown_timeout_seconds
                )
            except asyncio.TimeoutError:
                self.logger.warning("Timed out closing exchange during stream shutdown")
            except Exception as exc:
                self.logger.warning(f"Exchange close failed during shutdown: {exc}")
            finally:
                self._exchange = None

        # Cancel and await stream tasks with a bounded timeout.
        pending_tasks = [task for task in self._tasks if not task.done()]
        for task in pending_tasks:
            task.cancel()

        if pending_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*pending_tasks, return_exceptions=True),
                    timeout=self.shutdown_timeout_seconds,
                )
            except asyncio.TimeoutError:
                self.logger.warning(
                    f"Timed out waiting for {len(pending_tasks)} task(s) to stop"
                )

        self._tasks.clear()
        self._tasks_by_symbol.clear()

        self.logger.info("WebSocket streams stopped")

    async def _watch_trades(self, symbol: str) -> None:
        """
        Watch trade stream for a symbol.

        Args:
            symbol: Trading symbol
        """
        while self._running and symbol in self.symbols:
            try:
                exchange = self._exchange
                if exchange is None:
                    break
                trades = await exchange.watch_trades(symbol)

                for trade in trades:
                    if not self._running or symbol not in self.symbols:
                        break
                    # Store in buffer
                    if symbol in self._trade_buffers:
                        self._trade_buffers[symbol].append(trade)

                    # Call callback
                    if self.on_trade:
                        await self.on_trade(symbol, trade)

                await asyncio.sleep(0)

            except asyncio.CancelledError:
                break
            except Exception as e:
                if not self._running or symbol not in self.symbols:
                    break
                self.logger.error(f"Trade stream error for {symbol}: {e}")
                await asyncio.sleep(1)  # Reconnect delay

    async def _watch_ticker(self, symbol: str) -> None:
        """
        Watch ticker stream for a symbol.

        Args:
            symbol: Trading symbol
        """
        while self._running and symbol in self.symbols:
            try:
                exchange = self._exchange
                if exchange is None:
                    break
                ticker = await exchange.watch_ticker(symbol)

                if self.on_ticker:
                    await self.on_ticker(symbol, ticker)

                await asyncio.sleep(0)

            except asyncio.CancelledError:
                break
            except Exception as e:
                if not self._running or symbol not in self.symbols:
                    break
                self.logger.error(f"Ticker stream error for {symbol}: {e}")
                await asyncio.sleep(1)

    async def _watch_orderbook(self, symbol: str) -> None:
        """
        Watch orderbook stream for a symbol.

        Args:
            symbol: Trading symbol
        """
        while self._running and symbol in self.symbols:
            try:
                exchange = self._exchange
                if exchange is None:
                    break
                orderbook = await exchange.watch_order_book(symbol)

                if self.on_orderbook:
                    await self.on_orderbook(symbol, orderbook)

                await asyncio.sleep(0)

            except asyncio.CancelledError:
                break
            except Exception as e:
                if not self._running or symbol not in self.symbols:
                    break
                self.logger.error(f"Orderbook stream error for {symbol}: {e}")
                await asyncio.sleep(1)

    def get_buffered_trades(self, symbol: str) -> List[Dict]:
        """
        Get buffered trades for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            List of trade dictionaries
        """
        if symbol in self._trade_buffers:
            return list(self._trade_buffers[symbol])
        return []

    def get_trades_dataframe(self, symbol: str) -> pd.DataFrame:
        """
        Get buffered trades as DataFrame.

        Args:
            symbol: Trading symbol

        Returns:
            DataFrame with trade data
        """
        trades = self.get_buffered_trades(symbol)

        if not trades:
            return pd.DataFrame()

        df = pd.DataFrame(trades)

        # Normalize columns
        if "datetime" in df.columns:
            df["timestamp"] = pd.to_datetime(df["datetime"], utc=True)
        elif "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

        if "amount" in df.columns:
            df["quantity"] = df["amount"]

        return df

    def add_symbol(self, symbol: str) -> None:
        """
        Add a symbol to subscribe.

        Args:
            symbol: Trading symbol
        """
        if symbol not in self.symbols:
            self.symbols.append(symbol)
            self._trade_buffers[symbol] = deque(maxlen=self.buffer_size)

            # Start new tasks if already running
            if self._running:
                if self.on_trade:
                    task = asyncio.create_task(self._watch_trades(symbol))
                    self._register_task(symbol, task)
                if self.on_ticker:
                    task = asyncio.create_task(self._watch_ticker(symbol))
                    self._register_task(symbol, task)
                if self.on_orderbook:
                    task = asyncio.create_task(self._watch_orderbook(symbol))
                    self._register_task(symbol, task)

    def remove_symbol(self, symbol: str) -> None:
        """
        Remove a symbol from subscription.

        Args:
            symbol: Trading symbol
        """
        if symbol in self.symbols:
            self.symbols.remove(symbol)
            self._trade_buffers.pop(symbol, None)
            symbol_tasks = self._tasks_by_symbol.pop(symbol, [])
            for task in symbol_tasks:
                task.cancel()
            if symbol_tasks:
                self._tasks = [task for task in self._tasks if task not in symbol_tasks]

    def _register_task(self, symbol: str, task: asyncio.Task) -> None:
        """Track running tasks globally and per symbol."""
        self._tasks.append(task)
        self._tasks_by_symbol.setdefault(symbol, []).append(task)

    @property
    def is_running(self) -> bool:
        """Check if streams are running."""
        return self._running

    @property
    def exchange(self):
        """Get underlying CCXT exchange instance."""
        return self._exchange


class LiveVPINStream:
    """
    Real-time VPIN calculation from WebSocket streams.

    Combines CCXTWebSocketStream with live VPIN pipeline
    for real-time market microstructure analysis.

    Example usage:
        live_vpin = LiveVPINStream(
            exchange="binance",
            symbols=["BTC/USDT"],
            on_vpin_update=handle_vpin
        )

        async def handle_vpin(symbol, vpin_data):
            print(f"{symbol} VPIN: {vpin_data.vpin:.3f}")

        await live_vpin.start()
    """

    def __init__(
        self,
        exchange: str = "binance",
        symbols: Optional[List[str]] = None,
        on_vpin_update: Optional[Callable[[str, Any], Coroutine]] = None,
        bucket_size: float = 10000.0,
        window_size: int = 50,
        update_interval_seconds: float = 5.0,
        **websocket_kwargs,
    ):
        """
        Initialize live VPIN stream.

        Args:
            exchange: Exchange name
            symbols: Symbols to monitor
            on_vpin_update: Callback for VPIN updates
            bucket_size: VPIN bucket size
            window_size: VPIN window size
            update_interval_seconds: VPIN update interval
            **websocket_kwargs: Additional WebSocket arguments
        """
        from ..live_pipeline import LiveVPINPipeline
        from ..config import VPINConfig

        self.symbols = symbols or []
        self.on_vpin_update = on_vpin_update
        self.update_interval = update_interval_seconds

        # Create VPIN config
        self.config = VPINConfig(
            bucket_volume_size=bucket_size, window_length=window_size
        )

        # Create WebSocket stream
        self._stream = CCXTWebSocketStream(
            exchange=exchange,
            symbols=symbols,
            on_trade=self._handle_trade,
            **websocket_kwargs,
        )

        # Create VPIN pipelines per symbol
        self._pipelines: Dict[str, LiveVPINPipeline] = {}
        self._last_emitted_bucket: Dict[str, int] = {}
        for symbol in self.symbols:
            self._pipelines[symbol] = LiveVPINPipeline(
                config=self.config,
                vpin_callback=lambda vpin_data, s=symbol: self._handle_pipeline_vpin(
                    s, vpin_data
                ),
            )

        # Update task
        self._update_task: Optional[asyncio.Task] = None

        self.logger = logging.getLogger("vpin_lab.websocket.LiveVPINStream")

    async def _handle_trade(self, symbol: str, trade: Dict) -> None:
        """
        Handle incoming trade and update VPIN.

        Args:
            symbol: Trading symbol
            trade: Trade data
        """
        if symbol not in self._pipelines:
            return

        pipeline = self._pipelines[symbol]
        trade_df = self._trade_to_dataframe(trade)
        if trade_df is not None and not trade_df.empty:
            pipeline._process_new_trades(trade_df)

    async def start(self) -> None:
        """Start live VPIN streaming."""
        await self._stream.start()

        # Start periodic VPIN update task
        self._update_task = asyncio.create_task(self._update_loop())

        self.logger.info("Live VPIN stream started")

    async def stop(self) -> None:
        """Stop live VPIN streaming."""
        if self._update_task:
            self._update_task.cancel()
            try:
                await self._update_task
            except asyncio.CancelledError:
                pass

        await self._stream.stop()
        self.logger.info("Live VPIN stream stopped")

    async def _update_loop(self) -> None:
        """Periodic VPIN update loop."""
        while True:
            try:
                await asyncio.sleep(self.update_interval)

                for symbol in self.symbols:
                    await self._calculate_vpin(symbol)

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"VPIN update error: {e}")

    async def _calculate_vpin(self, symbol: str) -> None:
        """
        Calculate VPIN from buffered trades.

        Args:
            symbol: Trading symbol
        """
        pipeline = self._pipelines.get(symbol)
        if not pipeline or not pipeline.vpin_buffer:
            return

        latest_vpin = pipeline.vpin_buffer[-1]
        if self._last_emitted_bucket.get(symbol) == latest_vpin.bucket_id:
            return
        self._last_emitted_bucket[symbol] = latest_vpin.bucket_id
        if self.on_vpin_update:
            await self.on_vpin_update(symbol, latest_vpin)

    def _handle_pipeline_vpin(self, symbol: str, vpin_data: Any) -> None:
        """Sync handler for pipeline VPIN updates."""
        if self._last_emitted_bucket.get(symbol) == vpin_data.bucket_id:
            return
        self._last_emitted_bucket[symbol] = vpin_data.bucket_id
        if self.on_vpin_update:
            asyncio.create_task(self.on_vpin_update(symbol, vpin_data))

    @staticmethod
    def _trade_to_dataframe(trade: Dict) -> Optional[pd.DataFrame]:
        """Convert a CCXT trade dict into a single-row DataFrame."""
        if not trade:
            return None
        timestamp = trade.get("datetime") or trade.get("timestamp")
        if timestamp is None:
            return None
        try:
            if isinstance(timestamp, (int, float)):
                timestamp = pd.to_datetime(timestamp, unit="ms", utc=True)
            else:
                timestamp = pd.to_datetime(timestamp, utc=True)
        except (TypeError, ValueError, OverflowError):
            return None
        data = {
            "timestamp": timestamp,
            "price": trade.get("price"),
            "quantity": trade.get("amount"),
            "side": trade.get("side"),
            "trade_id": trade.get("id"),
        }
        return pd.DataFrame([data])
