#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Symbol Support for VPIN Lab

This module provides utilities for handling multiple trading symbols
concurrently, including symbol normalization, cross-symbol analysis,
and portfolio-wide VPIN monitoring.
"""

import re
import logging
from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

from ..config import VPINConfig
from ..pipeline import VPINPipeline
from ..data_sources.models import VPINData, vpin_data_from_row


class SymbolNormalizer:
    """
    Normalize trading symbols across different exchange formats.

    Handles various symbol formats:
    - Binance: BTCUSDT
    - CCXT: BTC/USDT
    - Hyphenated exchange style: BTC-USDT
    - Perpetual style: BTC-PERP

    Example usage:
        normalizer = SymbolNormalizer()

        # Normalize to standard format
        print(normalizer.normalize("btc/usdt"))  # -> "BTCUSDT"

        # Parse symbol components
        base, quote = normalizer.parse("BTCUSDT")
        print(f"Base: {base}, Quote: {quote}")  # -> Base: BTC, Quote: USDT

        # Convert to exchange format
        print(normalizer.to_exchange_format("BTCUSDT", "ccxt"))  # -> "BTC/USDT"
    """

    # Common quote currencies
    QUOTE_CURRENCIES = [
        "USDT",
        "USDC",
        "BUSD",
        "USD",
        "EUR",
        "GBP",
        "BTC",
        "ETH",
        "BNB",
        "TUSD",
        "PAX",
        "DAI",
    ]

    # Perpetual suffixes
    PERP_SUFFIXES = ["PERP", "_PERP", "-PERP", "PERPETUAL"]

    def __init__(self):
        """Initialize symbol normalizer."""
        self.logger = logging.getLogger("vpin_lab.symbols.SymbolNormalizer")

        # Build quote pattern for parsing
        quote_pattern = "|".join(sorted(self.QUOTE_CURRENCIES, key=len, reverse=True))
        self._quote_regex = re.compile(f"({quote_pattern})$", re.IGNORECASE)

    def normalize(self, symbol: str) -> str:
        """
        Normalize symbol to standard format (uppercase, no separators).

        Args:
            symbol: Raw symbol in any format

        Returns:
            Normalized symbol (e.g., "BTCUSDT")
        """
        if not symbol:
            return ""

        # Remove common separators and convert to uppercase
        normalized = symbol.upper().replace("/", "").replace("-", "").replace("_", "")

        # Remove perpetual suffixes for standard format
        for suffix in self.PERP_SUFFIXES:
            if normalized.endswith(suffix.replace("-", "").replace("_", "")):
                normalized = normalized[
                    : -len(suffix.replace("-", "").replace("_", ""))
                ]
                break

        return normalized

    def parse(self, symbol: str) -> Tuple[str, str]:
        """
        Parse symbol into base and quote currencies.

        Args:
            symbol: Symbol to parse

        Returns:
            Tuple of (base_currency, quote_currency)
        """
        normalized = self.normalize(symbol)

        if not normalized:
            return ("", "")

        # Try to find quote currency
        match = self._quote_regex.search(normalized)

        if match:
            quote = match.group(1)
            base = normalized[: match.start()]
            return (base, quote)

        # Fallback: assume last 4 chars are quote if length > 5
        if len(normalized) > 5:
            return (normalized[:-4], normalized[-4:])
        elif len(normalized) > 3:
            return (normalized[:-3], normalized[-3:])

        return (normalized, "")

    def to_exchange_format(self, symbol: str, exchange: str) -> str:
        """
        Convert to exchange-specific format.

        Args:
            symbol: Normalized symbol
            exchange: Target exchange name

        Returns:
            Symbol in exchange format
        """
        base, quote = self.parse(symbol)

        if not base or not quote:
            return symbol

        exchange = exchange.lower()

        if exchange in ["ccxt", "coinbase", "kraken"]:
            return f"{base}/{quote}"
        elif exchange in ["hyphen", "ftx"]:
            return f"{base}-{quote}"
        else:  # Binance and most others
            return f"{base}{quote}"

    def is_valid_symbol(self, symbol: str) -> bool:
        """
        Check if symbol appears valid.

        Args:
            symbol: Symbol to validate

        Returns:
            True if valid format
        """
        normalized = self.normalize(symbol)

        if len(normalized) < 5:  # Minimum: e.g., BTCETH
            return False

        base, quote = self.parse(normalized)

        # Must have both base and quote
        if not base or not quote:
            return False

        # Quote should be a known currency
        return quote.upper() in self.QUOTE_CURRENCIES


class MultiSymbolVPIN:
    """
    Manage VPIN calculation across multiple symbols.

    Provides concurrent VPIN calculation, cross-symbol analysis,
    and portfolio-wide VPIN monitoring.

    Example usage:
        multi_vpin = MultiSymbolVPIN(
            symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT"],
            config=VPINConfig(bucket_volume_size=10000)
        )

        # Calculate VPIN for all symbols
        results = multi_vpin.calculate_all(trade_data_dict)

        # Get highest VPIN symbols
        high_vpin = multi_vpin.get_high_vpin_symbols(threshold=0.7)
    """

    def __init__(
        self,
        symbols: List[str],
        config: Optional[VPINConfig] = None,
        max_workers: int = 4,
    ):
        """
        Initialize multi-symbol VPIN manager.

        Args:
            symbols: List of trading symbols
            config: VPIN configuration
            max_workers: Max parallel workers
        """
        self.normalizer = SymbolNormalizer()
        self.symbols = [self.normalizer.normalize(s) for s in symbols]
        self.config = config or VPINConfig()
        self.max_workers = max_workers

        # Store latest VPIN values
        self._vpin_cache: Dict[str, VPINData] = {}
        self._last_update: Dict[str, datetime] = {}

        self.logger = logging.getLogger("vpin_lab.symbols.MultiSymbolVPIN")
        self.logger.info(f"Initialized MultiSymbolVPIN for {len(self.symbols)} symbols")

    def calculate_all(
        self, trade_data: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        Calculate VPIN for all symbols concurrently.

        Args:
            trade_data: Dictionary of symbol -> trade DataFrame

        Returns:
            Dictionary of symbol -> VPIN results DataFrame
        """
        results = {}
        normalized_trade_data = {
            self.normalizer.normalize(symbol): df for symbol, df in trade_data.items()
        }

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}

            for symbol in self.symbols:
                if symbol in normalized_trade_data:
                    pipeline = VPINPipeline(config=self.config)
                    future = executor.submit(
                        pipeline.run_from_dataframe,
                        normalized_trade_data[symbol],
                        symbol,
                    )
                    futures[future] = (symbol, pipeline)

            for future in as_completed(futures):
                symbol, pipeline = futures[future]
                try:
                    future.result()
                    vpin_df = pipeline.get_results_dataframe()
                    results[symbol] = vpin_df

                    # Cache latest value
                    if not vpin_df.empty:
                        latest = vpin_df.iloc[-1]
                        vpin_data = vpin_data_from_row(latest)
                        if vpin_data is not None:
                            self._vpin_cache[symbol] = vpin_data
                            self._last_update[symbol] = datetime.now(timezone.utc)

                except Exception as e:
                    self.logger.error(f"VPIN calculation failed for {symbol}: {e}")
                    results[symbol] = pd.DataFrame()

        return results

    def get_latest_vpin(self, symbol: str) -> Optional[VPINData]:
        """
        Get latest cached VPIN value for a symbol.

        Args:
            symbol: Trading symbol

        Returns:
            Latest VPINData or None
        """
        symbol = self.normalizer.normalize(symbol)
        return self._vpin_cache.get(symbol)

    def get_all_latest(self) -> Dict[str, float]:
        """
        Get latest VPIN values for all symbols.

        Returns:
            Dictionary of symbol -> VPIN value
        """
        return {symbol: data.vpin for symbol, data in self._vpin_cache.items()}

    def get_high_vpin_symbols(self, threshold: float = 0.7) -> List[Tuple[str, float]]:
        """
        Get symbols with VPIN above threshold.

        Args:
            threshold: VPIN threshold

        Returns:
            List of (symbol, vpin) tuples, sorted by VPIN descending
        """
        high_vpin = [
            (symbol, data.vpin)
            for symbol, data in self._vpin_cache.items()
            if data.vpin >= threshold
        ]

        return sorted(high_vpin, key=lambda x: x[1], reverse=True)

    def get_low_vpin_symbols(self, threshold: float = 0.3) -> List[Tuple[str, float]]:
        """
        Get symbols with VPIN below threshold.

        Args:
            threshold: VPIN threshold

        Returns:
            List of (symbol, vpin) tuples, sorted by VPIN ascending
        """
        low_vpin = [
            (symbol, data.vpin)
            for symbol, data in self._vpin_cache.items()
            if data.vpin <= threshold
        ]

        return sorted(low_vpin, key=lambda x: x[1])

    def get_vpin_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics across all symbols.

        Returns:
            Dictionary with summary statistics
        """
        if not self._vpin_cache:
            return {
                "symbol_count": 0,
                "avg_vpin": 0.0,
                "max_vpin": 0.0,
                "min_vpin": 0.0,
                "high_vpin_count": 0,
                "low_vpin_count": 0,
            }

        vpins = [data.vpin for data in self._vpin_cache.values()]

        return {
            "symbol_count": len(vpins),
            "avg_vpin": sum(vpins) / len(vpins),
            "max_vpin": max(vpins),
            "min_vpin": min(vpins),
            "max_vpin_symbol": max(self._vpin_cache.items(), key=lambda x: x[1].vpin)[
                0
            ],
            "min_vpin_symbol": min(self._vpin_cache.items(), key=lambda x: x[1].vpin)[
                0
            ],
            "high_vpin_count": len([v for v in vpins if v >= 0.7]),
            "low_vpin_count": len([v for v in vpins if v <= 0.3]),
            "symbols": {s: d.vpin for s, d in self._vpin_cache.items()},
        }

    def add_symbol(self, symbol: str) -> None:
        """Add a symbol to monitor."""
        symbol = self.normalizer.normalize(symbol)
        if symbol not in self.symbols:
            self.symbols.append(symbol)
            self.logger.info(f"Added symbol: {symbol}")

    def remove_symbol(self, symbol: str) -> None:
        """Remove a symbol from monitoring."""
        symbol = self.normalizer.normalize(symbol)
        if symbol in self.symbols:
            self.symbols.remove(symbol)
            self._vpin_cache.pop(symbol, None)
            self._last_update.pop(symbol, None)
            self.logger.info(f"Removed symbol: {symbol}")
