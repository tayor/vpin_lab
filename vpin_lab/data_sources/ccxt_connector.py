#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CCXT data connector for VPIN Lab

This module provides a connector for fetching live and historical trading data
from cryptocurrency exchanges using the CCXT library.
"""

import time
from datetime import datetime
from typing import Optional, Dict, Any, List, Union, Callable
import pandas as pd
from threading import Thread, Event
import queue

from .base_connector import BaseDataConnector
from ..exceptions import DataSourceError, DataValidationError, handle_data_error


class CCXTConnector(BaseDataConnector):
    """
    Data connector for cryptocurrency exchanges using CCXT.

    This connector can fetch both historical and live trading data from
    various cryptocurrency exchanges supported by CCXT.
    """

    def __init__(
        self,
        exchange_id: str,
        api_key: Optional[str] = None,
        secret: Optional[str] = None,
        password: Optional[str] = None,
        sandbox: bool = False,
        rate_limit: Union[bool, int] = True,
        enable_rate_limit: bool = True,
        **kwargs,
    ):
        """
        Initialize CCXT connector.

        Args:
            exchange_id: Exchange identifier (e.g., 'binance', 'coinbase', 'kraken')
            api_key: API key for authenticated requests (optional)
            secret: API secret for authenticated requests (optional)
            password: API password/passphrase for some exchanges (optional)
            sandbox: Whether to use sandbox/testnet mode
            rate_limit: Whether to respect exchange rate limits (or override in ms)
            enable_rate_limit: Whether to enable built-in rate limiting
            **kwargs: Additional CCXT exchange parameters
        """
        super().__init__(**kwargs)

        self.exchange_id = exchange_id
        self.api_key = api_key
        self.secret = secret
        self.password = password
        self.sandbox = sandbox
        self.rate_limit = rate_limit
        self.enable_rate_limit = enable_rate_limit

        self.exchange = None
        self.is_connected = False

        # Live streaming attributes
        self.is_streaming = False
        self.stream_thread = None
        self.stream_stop_event = Event()
        self.trade_queue = queue.Queue()
        self.stream_callback = None

        self.logger.info(f"Initialized CCXT connector for {exchange_id}")

    def connect(self) -> bool:
        """
        Connect to the exchange using CCXT.

        Returns:
            bool: True if connection successful

        Raises:
            DataSourceError: If connection fails
        """
        try:
            # Import CCXT
            try:
                import ccxt
            except ImportError:
                raise DataSourceError(
                    "CCXT library not installed. Install with: pip install ccxt"
                )

            # Get exchange class
            if not hasattr(ccxt, self.exchange_id):
                available_exchanges = ", ".join(ccxt.exchanges)
                raise DataSourceError(
                    f"Exchange '{self.exchange_id}' not supported. "
                    f"Available exchanges: {available_exchanges}"
                )

            exchange_class = getattr(ccxt, self.exchange_id)

            # Configure exchange
            config = {
                "enableRateLimit": self.enable_rate_limit,
                "verbose": False,  # Set to True for debugging
            }
            if isinstance(self.rate_limit, (int, float)) and not isinstance(
                self.rate_limit, bool
            ):
                config["rateLimit"] = int(self.rate_limit)

            # Add API credentials if provided
            if self.api_key:
                config["apiKey"] = self.api_key
            if self.secret:
                config["secret"] = self.secret
            if self.password:
                config["password"] = self.password

            # Add any additional config from kwargs
            config.update(self.config)

            # Initialize exchange
            self.exchange = exchange_class(config)
            if self.sandbox and hasattr(self.exchange, "set_sandbox_mode"):
                self.exchange.set_sandbox_mode(True)

            # Test connection by loading markets
            self.exchange.load_markets()

            self.is_connected = True
            self.logger.info(f"Successfully connected to {self.exchange_id}")

            return True

        except Exception as e:
            raise DataSourceError(f"Failed to connect to {self.exchange_id}", str(e))

    def disconnect(self):
        """Disconnect from the exchange and stop any streaming."""
        if self.is_streaming:
            self.stop_live_stream()

        self.is_connected = False
        self.exchange = None
        self.logger.info(f"Disconnected from {self.exchange_id}")

    @handle_data_error
    def fetch_trades(
        self,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Fetch historical trading data from the exchange.

        Args:
            symbol: Trading symbol (e.g., 'BTC/USDT')
            start_date: Start date for data retrieval
            end_date: End date for data retrieval
            limit: Maximum number of trades to fetch
            **kwargs: Additional parameters

        Returns:
            pd.DataFrame: Standardized trading data

        Raises:
            DataSourceError: If data fetching fails
        """
        if not self.is_connected:
            raise DataSourceError("Not connected to exchange. Call connect() first.")

        try:
            self.logger.info(f"Fetching trades for {symbol} from {self.exchange_id}")
            request_kwargs = dict(kwargs)

            # Validate symbol
            if symbol not in self.exchange.markets:
                available_symbols = list(self.exchange.markets.keys())[
                    :10
                ]  # Show first 10
                raise DataValidationError(
                    f"Symbol '{symbol}' not available on {self.exchange_id}. "
                    f"Available symbols include: {available_symbols}..."
                )

            # Fetch trades
            trades = []

            if hasattr(self.exchange, "fetch_trades"):
                max_pages = request_kwargs.pop("max_pages", 1000)
                # `limit` is treated as total max rows for this call; do not allow
                # additional kwargs to silently override that behavior.
                request_kwargs.pop("limit", None)
                since = int(start_date.timestamp() * 1000) if start_date else None
                end_ms = int(end_date.timestamp() * 1000) if end_date else None
                seen = set()
                pages = 0

                while True:
                    if limit is not None and len(trades) >= limit:
                        break

                    fetch_kwargs = {"symbol": symbol}
                    if since is not None:
                        fetch_kwargs["since"] = since
                    if limit is not None:
                        remaining = limit - len(trades)
                        if remaining <= 0:
                            break
                        fetch_kwargs["limit"] = remaining
                    fetch_kwargs.update(request_kwargs)

                    raw_trades = self.exchange.fetch_trades(**fetch_kwargs)
                    if not raw_trades:
                        break

                    sortable_trades = [
                        t for t in raw_trades if t.get("timestamp") is not None
                    ]
                    sortable_trades.sort(
                        key=lambda t: (
                            t["timestamp"],
                            "" if t.get("id") is None else str(t.get("id")),
                        )
                    )

                    for trade in sortable_trades:
                        trade_ts = trade.get("timestamp")
                        trade_id_key = (
                            "" if trade.get("id") is None else str(trade.get("id"))
                        )
                        if end_ms is not None and trade_ts > end_ms:
                            continue
                        trade_key = (trade_ts, trade_id_key)
                        if trade_key in seen:
                            continue
                        seen.add(trade_key)
                        trades.append(trade)
                        if limit is not None and len(trades) >= limit:
                            break

                    last_timestamp = (
                        sortable_trades[-1]["timestamp"] if sortable_trades else None
                    )
                    if last_timestamp is None:
                        break

                    if limit is not None and len(trades) >= limit:
                        break

                    if end_ms is not None and last_timestamp >= end_ms:
                        break

                    if since is not None and last_timestamp <= since:
                        break

                    since = last_timestamp + 1
                    pages += 1
                    if max_pages and pages >= max_pages:
                        self.logger.warning(
                            "Reached max_pages limit while fetching trades"
                        )
                        break

            else:
                raise DataSourceError(
                    f"Exchange {self.exchange_id} does not support trade fetching"
                )

            if not trades:
                self.logger.warning(f"No trades found for {symbol}")
                return pd.DataFrame()

            # Convert to DataFrame
            df = self._convert_ccxt_trades_to_dataframe(trades)

            # Standardize the DataFrame FIRST (ensures UTC-aware timestamps)
            df = self.standardize_dataframe(df)

            # Apply date filtering AFTER standardization to avoid tz-naive vs tz-aware mismatch
            if start_date or end_date:
                # Normalize filter dates to UTC-aware
                if start_date is not None:
                    start_date = (
                        pd.Timestamp(start_date).tz_localize("UTC")
                        if start_date.tzinfo is None
                        else pd.Timestamp(start_date).tz_convert("UTC")
                    )
                if end_date is not None:
                    end_date = (
                        pd.Timestamp(end_date).tz_localize("UTC")
                        if end_date.tzinfo is None
                        else pd.Timestamp(end_date).tz_convert("UTC")
                    )
                df = self._filter_by_date(df, start_date, end_date)

            self.logger.info(f"Successfully fetched {len(df)} trades for {symbol}")
            return df

        except Exception as e:
            if isinstance(e, (DataSourceError, DataValidationError)):
                raise
            raise DataSourceError(f"Failed to fetch trades for {symbol}", str(e))

    def _convert_ccxt_trades_to_dataframe(self, trades: List[Dict]) -> pd.DataFrame:
        """
        Convert CCXT trade data to standardized DataFrame.

        Args:
            trades: List of CCXT trade dictionaries

        Returns:
            pd.DataFrame: Standardized DataFrame
        """
        if not trades:
            return pd.DataFrame()

        data = []
        for trade in trades:
            # CCXT trade structure:
            # {
            #     'id': '12345',
            #     'timestamp': 1234567890000,
            #     'datetime': '2023-01-01T00:00:00.000Z',
            #     'symbol': 'BTC/USDT',
            #     'type': 'limit',
            #     'side': 'buy',
            #     'amount': 0.1,
            #     'price': 50000.0,
            #     'cost': 5000.0,
            #     'fee': {...},
            #     'info': {...}
            # }

            row = {
                "timestamp": pd.to_datetime(trade["timestamp"], unit="ms"),
                "price": float(trade["price"]),
                "quantity": float(trade["amount"]),
                "side": trade["side"],  # 'buy' or 'sell'
                "trade_id": trade["id"],
            }

            # Add is_buyer_maker if available in info
            if "info" in trade and trade["info"]:
                info = trade["info"]
                # Different exchanges have different fields for maker/taker info
                if "isBuyerMaker" in info:
                    row["is_buyer_maker"] = info["isBuyerMaker"]
                elif "maker" in info:
                    row["is_buyer_maker"] = info["maker"]

            data.append(row)

        return pd.DataFrame(data)

    def start_live_stream(
        self, symbol: str, callback: Callable[[pd.DataFrame], None], **kwargs
    ):
        """
        Start live trade streaming.

        Args:
            symbol: Trading symbol to stream
            callback: Function to call with new trade data
            **kwargs: Additional streaming parameters
        """
        if self.is_streaming:
            raise DataSourceError("Already streaming. Stop current stream first.")

        if not self.is_connected:
            raise DataSourceError("Not connected to exchange. Call connect() first.")

        self.stream_callback = callback
        self.stream_stop_event.clear()

        # Start streaming thread
        self.stream_thread = Thread(
            target=self._stream_worker, args=(symbol,), kwargs=kwargs, daemon=True
        )
        self.stream_thread.start()
        self.is_streaming = True

        self.logger.info(f"Started live streaming for {symbol}")

    def stop_live_stream(self):
        """Stop live trade streaming."""
        if not self.is_streaming:
            return

        self.stream_stop_event.set()

        if self.stream_thread and self.stream_thread.is_alive():
            self.stream_thread.join(timeout=5.0)

        self.is_streaming = False
        self.stream_callback = None

        self.logger.info("Stopped live streaming")

    def _stream_worker(self, symbol: str, **kwargs):
        """
        Worker function for live streaming.

        Args:
            symbol: Trading symbol to stream
            **kwargs: Additional parameters
        """
        poll_interval = kwargs.get("poll_interval", 1.0)  # seconds
        batch_size = kwargs.get("batch_size", 100)

        last_trade_timestamp = None
        last_trade_ids = set()

        try:
            while not self.stream_stop_event.is_set():
                try:
                    # Fetch recent trades
                    fetch_kwargs = {"symbol": symbol, "limit": batch_size}
                    if last_trade_timestamp is not None:
                        fetch_kwargs["since"] = last_trade_timestamp
                    raw_trades = self.exchange.fetch_trades(**fetch_kwargs)

                    if raw_trades:
                        # Filter out trades we've already seen using timestamp-based tracking
                        new_trades = []
                        sortable_trades = [
                            t for t in raw_trades if t.get("timestamp") is not None
                        ]
                        sortable_trades.sort(
                            key=lambda t: (
                                t["timestamp"],
                                "" if t.get("id") is None else str(t.get("id")),
                            )
                        )
                        for trade in sortable_trades:
                            trade_ts = trade.get("timestamp")
                            trade_id = trade.get("id")
                            trade_id_key = "" if trade_id is None else str(trade_id)
                            if (
                                last_trade_timestamp is None
                                or trade_ts > last_trade_timestamp
                            ):
                                new_trades.append(trade)
                                last_trade_timestamp = trade_ts
                                last_trade_ids = (
                                    {trade_id_key} if trade_id is not None else set()
                                )
                            elif trade_ts == last_trade_timestamp:
                                if (
                                    trade_id is None
                                    or trade_id_key not in last_trade_ids
                                ):
                                    new_trades.append(trade)
                                    if trade_id is not None:
                                        last_trade_ids.add(trade_id_key)

                        # Convert to DataFrame and call callback ONCE per poll (outside the loop)
                        if new_trades:
                            df = self._convert_ccxt_trades_to_dataframe(new_trades)
                            df = self.standardize_dataframe(df)

                            # Call callback with new data
                            if self.stream_callback and not df.empty:
                                self.stream_callback(df)

                    # Wait before next poll
                    time.sleep(poll_interval)

                except (
                    DataSourceError,
                    DataValidationError,
                    ValueError,
                    TypeError,
                    KeyError,
                    RuntimeError,
                ) as e:
                    self.logger.error(f"Error in streaming worker: {e}")
                    time.sleep(poll_interval * 2)  # Wait longer on error

        except (DataSourceError, ValueError, RuntimeError) as e:
            self.logger.error(f"Streaming worker crashed: {e}")

        self.logger.info("Streaming worker stopped")

    def get_available_symbols(self) -> List[str]:
        """
        Get available trading symbols from the exchange.

        Returns:
            List[str]: List of available symbols
        """
        if not self.is_connected:
            raise DataSourceError("Not connected to exchange. Call connect() first.")

        return list(self.exchange.markets.keys())

    def validate_symbol(self, symbol: str) -> bool:
        """
        Validate if a symbol is available on the exchange.

        Args:
            symbol: Symbol to validate

        Returns:
            bool: True if symbol is valid
        """
        if not self.is_connected:
            return False

        return symbol in self.exchange.markets

    def get_exchange_info(self) -> Dict[str, Any]:
        """
        Get information about the exchange.

        Returns:
            Dict[str, Any]: Exchange information
        """
        if not self.is_connected:
            return {"error": "Not connected"}

        return {
            "exchange_id": self.exchange_id,
            "name": getattr(self.exchange, "name", self.exchange_id),
            "countries": getattr(self.exchange, "countries", []),
            "rate_limit": self.exchange.rateLimit,
            "has_fetch_trades": self.exchange.has.get("fetchTrades", False),
            "has_fetch_ohlcv": self.exchange.has.get("fetchOHLCV", False),
            "has_websocket": self.exchange.has.get("ws", False),
            "markets_count": len(self.exchange.markets) if self.exchange.markets else 0,
            "sandbox": self.sandbox,
            "api_key_configured": bool(self.api_key),
        }

    def _filter_by_date(
        self,
        df: pd.DataFrame,
        start_date: Optional[datetime],
        end_date: Optional[datetime],
    ) -> pd.DataFrame:
        """Filter DataFrame by date range."""
        if df.empty:
            return df

        original_count = len(df)

        if start_date:
            df = df[df["timestamp"] >= start_date]

        if end_date:
            df = df[df["timestamp"] <= end_date]

        filtered_count = len(df)

        if filtered_count != original_count:
            self.logger.info(
                f"Date filtering: {original_count} -> {filtered_count} trades "
                f"(start: {start_date}, end: {end_date})"
            )

        return df
