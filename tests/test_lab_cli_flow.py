#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""End-to-end lab CLI regression tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import yaml

from vpin_lab.lab import cli as lab_cli
from vpin_lab.lab.tracking.store import TrackingStore


def _seed_run_for_reporting(db_path: Path, run_id: str = "run-123") -> None:
    with TrackingStore(str(db_path)) as store:
        store.upsert_config("cfg", "experiment: {}\n")
        store.upsert_dataset(
            "dataset-1",
            {
                "source": "ccxt",
                "symbol": "BTCUSDT",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
        )
        store.create_run(run_id, "cfg", "dataset-1", "deadbeef", 42)
        store.finish_run(run_id, "completed", objective=1.25)


def test_lab_init_then_run_template_flow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    periods = 3 * 24 * 60

    timestamps = pd.date_range("2024-01-01", periods=periods, freq="min", tz="UTC")
    trades = pd.DataFrame(
        {
            "timestamp": [int(ts.value // 10**6) for ts in timestamps],
            "price": [100.0] * periods,
            "quantity": [1.0] * periods,
            "side": ["buy", "sell"] * (periods // 2),
        }
    )
    config_path = tmp_path / "generated.yaml"
    assert lab_cli.main(["init", "--output", str(config_path)]) == 0

    payload = yaml.safe_load(config_path.read_text())
    payload["data"]["source"] = "ccxt"
    payload["data"]["connector_kwargs"] = {"exchange_id": "binance"}
    payload["data"]["start_date"] = "2024-01-01"
    payload["data"]["end_date"] = "2024-01-03"
    payload["pipeline"]["bucket_volume_size"] = 5
    payload["pipeline"]["window_length"] = 2
    payload["pipeline"]["classifier_type"] = "direct_side"
    payload["splits"]["type"] = "holdout"
    payload["splits"]["train_days"] = 1
    payload["splits"]["val_days"] = 0
    payload["splits"]["test_days"] = 1
    payload["splits"]["embargo_days"] = 0
    payload["splits"]["min_trades"] = 1
    payload["splits"]["min_buckets"] = 1
    payload["search"] = None
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False))

    class _StaticConnector:
        def fetch_trades(self, **kwargs):
            return trades.copy()

    with patch(
        "vpin_lab.lab.runner.CCXTConnector",
        return_value=_StaticConnector(),
    ):
        assert lab_cli.main(["run", "--config", str(config_path)]) == 0
    assert Path("output/lab/tracking.db").exists()


def test_lab_report_supports_json_and_yaml_formats(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "output" / "lab" / "tracking.db"
    _seed_run_for_reporting(db_path, run_id="run-report")

    assert lab_cli.main(["report", "--run-id", "run-report", "--format", "json"]) == 0
    json_out = capsys.readouterr().out.strip()
    parsed_json = json.loads(json_out)
    assert parsed_json["run_id"] == "run-report"

    assert lab_cli.main(["report", "--run-id", "run-report", "--format", "yaml"]) == 0
    yaml_out = capsys.readouterr().out.strip()
    parsed_yaml = yaml.safe_load(yaml_out)
    assert parsed_yaml["run_id"] == "run-report"


def test_lab_export_shows_promotion_rejection_reasons(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    db_path = tmp_path / "output" / "lab" / "tracking.db"
    _seed_run_for_reporting(db_path, run_id="run-bad")

    config_path = tmp_path / "exp.yaml"
    assert lab_cli.main(["init", "--output", str(config_path)]) == 0

    with pytest.raises(SystemExit, match="Run does not meet promotion policy"):
        lab_cli.main(
            [
                "export",
                "--run-id",
                "run-bad",
                "--config",
                str(config_path),
                "--output",
                str(tmp_path / "exports"),
            ]
        )


def test_lab_dataset_snapshot_command_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    config_path = tmp_path / "exp.yaml"
    assert lab_cli.main(["init", "--output", str(config_path)]) == 0
    capsys.readouterr()

    class _RunnerStub:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def prepare_dataset(self, config):
            assert config is not None
            return {"dataset_id": "ds-1", "row_count": 10}

    with patch("vpin_lab.lab.cli.ExperimentRunner", return_value=_RunnerStub()):
        assert (
            lab_cli.main(["dataset", "snapshot", "--config", str(config_path)]) == 0
        )

    out = capsys.readouterr().out.strip()
    manifest = json.loads(out)
    assert manifest["dataset_id"] == "ds-1"
