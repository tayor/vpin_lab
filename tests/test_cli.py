#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for CLI entrypoint.
"""

import json
import sys
from types import SimpleNamespace

import pandas as pd

from vpin_lab import cli


def test_cli_main_with_ccxt_source_mocked(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "bucket_volume_size": 1.0,
                "window_length": 1,
                "classifier_type": "tick_rule",
                "data_source_type": "ccxt",
                "ccxt_exchange_id": "binance",
            }
        )
    )

    class DummyConnector:
        def fetch_trades(self, **kwargs):
            return pd.DataFrame()

    class DummyPipeline:
        def __init__(self, config, data_connector):
            self._result_df = pd.DataFrame(
                [{"timestamp": "2024-01-01T00:00:00Z", "vpin": 0.5}]
            )

        def run(self, symbol, start_date=None, end_date=None):
            return SimpleNamespace(
                symbol=symbol,
                total_trades=10,
                total_buckets=2,
                mean_vpin=0.5,
            )

        def get_results_dataframe(self):
            return self._result_df

    monkeypatch.setattr(cli, "CCXTConnector", lambda **kwargs: DummyConnector())
    monkeypatch.setattr(cli, "VPINPipeline", DummyPipeline)

    output_path = tmp_path / "results.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vpin-analyze",
            "--config",
            str(config_path),
            "--source",
            "ccxt",
            "--exchange-id",
            "binance",
            "--symbol",
            "BTC/USDT",
            "--output",
            str(output_path),
        ],
    )

    exit_code = cli.main()
    assert exit_code == 0
    assert output_path.exists()


def test_cli_ccxt_env_var_credentials(tmp_path, monkeypatch):
    """Verify that env vars VPIN_CCXT_API_KEY and VPIN_CCXT_SECRET are used as fallbacks."""
    import argparse

    monkeypatch.setenv("VPIN_CCXT_API_KEY", "env-key-123")
    monkeypatch.setenv("VPIN_CCXT_SECRET", "env-secret-456")

    captured = {}

    def fake_ccxt_connector(**kwargs):
        captured.update(kwargs)

        class _Conn:
            def fetch_trades(self, **kw):
                return pd.DataFrame()
        return _Conn()

    monkeypatch.setattr(cli, "CCXTConnector", fake_ccxt_connector)

    from vpin_lab.config import VPINConfig
    config = VPINConfig.__new__(VPINConfig)
    object.__setattr__(config, "ccxt_api_key", None)
    object.__setattr__(config, "ccxt_secret", None)
    object.__setattr__(config, "ccxt_password", None)
    object.__setattr__(config, "ccxt_sandbox", False)
    object.__setattr__(config, "ccxt_rate_limit", True)
    object.__setattr__(config, "ccxt_enable_rate_limit", True)
    object.__setattr__(config, "ccxt_exchange_id", "binance")

    args = argparse.Namespace(
        source="ccxt",
        exchange_id=None,
        api_key=None,
        api_secret=None,
        ccxt_sandbox=None,
    )

    cli._build_connector(args, config)
    assert captured["api_key"] == "env-key-123"
    assert captured["secret"] == "env-secret-456"
