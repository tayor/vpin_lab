#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command-line interface for VPIN Lab.
"""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Optional
import os

import pandas as pd

from .analysis.plotter import VPINPlotter
from .config import VPINConfig, load_config_from_file
from .data_sources.base_connector import BaseDataConnector
from .data_sources.ccxt_connector import CCXTConnector
from .pipeline import VPINPipeline


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    parsed = pd.to_datetime(value, utc=True)
    return parsed.to_pydatetime()


def _build_connector(args: argparse.Namespace, config: VPINConfig) -> BaseDataConnector:
    source = args.source or config.data_source_type

    if source == "ccxt":
        exchange_id = args.exchange_id or config.ccxt_exchange_id
        sandbox = config.ccxt_sandbox
        if args.ccxt_sandbox is not None:
            sandbox = args.ccxt_sandbox
        return CCXTConnector(
            exchange_id=exchange_id,
            api_key=args.api_key or os.environ.get("VPIN_CCXT_API_KEY") or config.ccxt_api_key,
            secret=args.api_secret or os.environ.get("VPIN_CCXT_SECRET") or config.ccxt_secret,
            password=config.ccxt_password,
            sandbox=sandbox,
            rate_limit=config.ccxt_rate_limit,
            enable_rate_limit=config.ccxt_enable_rate_limit,
        )

    raise ValueError(f"Unsupported data source type: {source}")


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vpin-analyze", description="Run VPIN analysis on trade data."
    )
    parser.add_argument("--config", help="Path to config JSON/YAML")
    parser.add_argument(
        "--source",
        choices=["ccxt"],
        help="Data source type (overrides config)",
    )
    parser.add_argument("--exchange-id", help="CCXT exchange id")
    parser.add_argument("--api-key", help="CCXT API key (or set VPIN_CCXT_API_KEY env var)")
    parser.add_argument("--api-secret", help="CCXT API secret (or set VPIN_CCXT_SECRET env var)")
    parser.set_defaults(ccxt_sandbox=None)
    parser.add_argument(
        "--ccxt-sandbox",
        dest="ccxt_sandbox",
        action="store_true",
        help="Enable CCXT sandbox mode",
    )
    parser.add_argument(
        "--no-ccxt-sandbox",
        dest="ccxt_sandbox",
        action="store_false",
        help="Disable CCXT sandbox mode",
    )
    parser.add_argument("--symbol", required=True, help="Trading symbol")
    parser.add_argument(
        "--start-date", dest="start_date", help="Start date (ISO format)"
    )
    parser.add_argument("--end-date", dest="end_date", help="End date (ISO format)")
    parser.add_argument("--output", help="Output CSV path for VPIN results")
    parser.add_argument("--plot", action="store_true", help="Save VPIN plot to file")

    args = parser.parse_args(argv)

    config = load_config_from_file(args.config) if args.config else VPINConfig()
    connector = _build_connector(args, config)

    start_date = _parse_date(args.start_date)
    end_date = _parse_date(args.end_date)

    pipeline = VPINPipeline(config=config, data_connector=connector)
    result = pipeline.run(symbol=args.symbol, start_date=start_date, end_date=end_date)
    vpin_df = pipeline.get_results_dataframe()

    print(f"Symbol: {result.symbol}")
    print(f"Trades: {result.total_trades}")
    print(f"Buckets: {result.total_buckets}")
    print(f"Mean VPIN: {result.mean_vpin:.6f}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        vpin_df.to_csv(output_path, index=False)
        print(f"Saved results to {output_path}")

    if args.plot:
        plot_path = (
            Path(args.output).with_suffix(".png")
            if args.output
            else Path(f"{args.symbol}_vpin.png")
        )
        plotter = VPINPlotter()
        plotter.plot_vpin_timeseries(vpin_df, save_path=str(plot_path))
        print(f"Saved plot to {plot_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
