#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from datetime import date

import pytest
import yaml

from vpin_lab.lab.config_schema import ExperimentConfig


def test_experiment_config_load():
    raw = {
        "experiment": {"name": "test"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
        },
        "pipeline": {
            "bucket_volume_size": 1000.0,
            "window_length": 10,
            "classifier_type": "tick_rule",
        },
        "strategy": {
            "name": "vpin_threshold",
            "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
        },
        "backtest": {"initial_capital": 1000.0},
        "splits": {"type": "holdout", "train_days": 1, "val_days": 1, "test_days": 1},
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 0.2},
        "runtime": {"seed": 1},
    }

    payload = yaml.safe_dump(raw)
    config = ExperimentConfig(**yaml.safe_load(payload))
    assert config.data.source == "ccxt"
    assert config.strategy.name == "vpin_threshold"


def test_experiment_config_accepts_yaml_dates_and_normalizes_to_strings():
    raw = {
        "experiment": {"name": "test"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": date(2024, 1, 1),
            "end_date": date(2024, 1, 2),
        },
        "pipeline": {
            "bucket_volume_size": 1000.0,
            "window_length": 10,
            "classifier_type": "tick_rule",
        },
        "strategy": {
            "name": "vpin_threshold",
            "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
        },
        "backtest": {"initial_capital": 1000.0},
        "splits": {"type": "holdout", "train_days": 1, "val_days": 1, "test_days": 1},
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 0.2},
        "runtime": {"seed": 1},
    }

    config = ExperimentConfig(**raw)
    assert config.data.start_date == "2024-01-01"
    assert config.data.end_date == "2024-01-02"


def test_experiment_config_rejects_unsupported_runtime_keys():
    raw = {
        "experiment": {"name": "test"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
        },
        "pipeline": {
            "bucket_volume_size": 1000.0,
            "window_length": 10,
            "classifier_type": "tick_rule",
        },
        "strategy": {
            "name": "vpin_threshold",
            "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
        },
        "backtest": {"initial_capital": 1000.0},
        "splits": {"type": "holdout", "train_days": 1, "val_days": 1, "test_days": 1},
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 0.2},
        "runtime": {"seed": 1, "smoke": True},
    }

    with pytest.raises(Exception):
        ExperimentConfig(**raw)


def test_experiment_config_rejects_unknown_split_execution_mode():
    raw = {
        "experiment": {"name": "test"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
        },
        "pipeline": {
            "bucket_volume_size": 1000.0,
            "window_length": 10,
            "classifier_type": "tick_rule",
        },
        "strategy": {
            "name": "vpin_threshold",
            "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
        },
        "backtest": {"initial_capital": 1000.0},
        "splits": {
            "type": "holdout",
            "train_days": 1,
            "val_days": 1,
            "test_days": 1,
            "execution_mode": "unknown_mode",
        },
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 0.2},
        "runtime": {"seed": 1},
    }

    with pytest.raises(Exception):
        ExperimentConfig(**raw)
