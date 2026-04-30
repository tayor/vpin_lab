#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import yaml

from vpin_lab.lab import runner as lab_runner
from vpin_lab.lab.config_schema import ExperimentConfig, RunContext
from vpin_lab.lab.runner import ExperimentRunner, SweepRunner
from vpin_lab.lab.splits import SplitWindow


class _StaticConnector:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def fetch_trades(self, **kwargs):
        return self._df.copy()


def test_lab_runner_smoke(tmp_path, monkeypatch):
    timestamps = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    trades = pd.DataFrame(
        {
            "timestamp": [int(ts.value // 10**6) for ts in timestamps],
            "price": [100.0] * 48,
            "quantity": [1.0] * 48,
            "side": ["buy", "sell"] * 24,
        }
    )
    config = {
        "experiment": {"name": "smoke"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-01-03",
            "connector_kwargs": {"exchange_id": "binance"},
        },
        "pipeline": {
            "bucket_volume_size": 5.0,
            "window_length": 2,
            "classifier_type": "direct_side",
        },
        "strategy": {
            "name": "vpin_threshold",
            "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
        },
        "backtest": {"initial_capital": 1000.0, "position_size_pct": 0.1},
        "splits": {
            "type": "holdout",
            "train_days": 1,
            "val_days": 0,
            "test_days": 1,
            "min_trades": 1,
            "min_buckets": 1,
        },
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 1.0},
        "runtime": {"seed": 1},
    }

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    monkeypatch.setattr(
        lab_runner, "CCXTConnector", lambda **_kwargs: _StaticConnector(trades)
    )
    runner = ExperimentRunner(output_dir=str(tmp_path / "lab_output"))
    run_id = runner.run(str(config_path))
    assert run_id
    tracking_db = Path(runner.output_dir / "tracking.db")
    assert tracking_db.exists()


def test_sweep_runner_cleans_generated_variant_configs(tmp_path):
    config = {
        "experiment": {"name": "sweep_smoke"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
        },
        "pipeline": {
            "bucket_volume_size": 1.0,
            "window_length": 2,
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
            "val_days": 0,
            "test_days": 1,
            "min_trades": 1,
            "min_buckets": 1,
        },
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 1.0},
        "runtime": {"seed": 1},
        "search": {
            "algorithm": "grid",
            "parameters": {
                "strategy.params.upper_threshold": [0.6, 0.7],
            },
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    runner = SweepRunner(output_dir=str(tmp_path / "lab_output"))

    def _fake_run(path):
        return f"run_{Path(path).stem}"

    runner.runner.run = _fake_run  # type: ignore[assignment]
    run_ids = runner.run(str(config_path))
    assert run_ids
    assert not list(tmp_path.glob("*_sweep_*.yaml"))


def test_sweep_runner_accepts_heuristic_search_names(tmp_path):
    config = {
        "experiment": {"name": "sweep_aliases"},
        "data": {
            "source": "ccxt",
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-01-02",
        },
        "pipeline": {
            "bucket_volume_size": 1.0,
            "window_length": 2,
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
            "val_days": 0,
            "test_days": 1,
            "min_trades": 1,
            "min_buckets": 1,
        },
        "metrics": {"primary": "sharpe_ratio"},
        "risk": {"max_drawdown_pct": 1.0},
        "runtime": {"seed": 1},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    runner = SweepRunner(output_dir=str(tmp_path / "lab_output"))
    search_params = {
        "strategy.params.upper_threshold": [0.6, 0.7],
        "strategy.params.lower_threshold": [0.2, 0.3],
    }

    for algorithm in (
        "bayes_heuristic",
        "hyperband_heuristic",
        "bayes",
        "hyperband",
    ):
        out_dir = tmp_path / algorithm
        paths = runner._expand_params(
            config_path=str(config_path),
            params=search_params,
            algorithm=algorithm,
            n_samples=2,
            seed=1,
            objective_direction="maximize",
            output_dir=out_dir,
        )
        assert paths
    runner.close()


def test_sweep_runner_defaults_to_bayes_algorithm(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("experiment: {}\n")
    sweep = SweepRunner(output_dir=str(tmp_path / "lab_output"))
    config = SimpleNamespace(
        runtime=SimpleNamespace(seed=7),
        search={"parameters": {}},
        metrics={"primary": "sharpe_ratio"},
    )
    monkeypatch.setattr(sweep.runner, "load_config", lambda _path: config)
    monkeypatch.setattr(sweep.runner, "run", lambda _path: "run-1")

    captured = {}

    def _fake_expand(config_path, params, algorithm, n_samples, seed, objective_direction, output_dir):
        captured["algorithm"] = algorithm
        captured["objective_direction"] = objective_direction
        return [config_path]

    monkeypatch.setattr(sweep, "_expand_params", _fake_expand)
    run_ids = sweep.run(str(config_path))
    assert run_ids == ["run-1"]
    assert captured["algorithm"] == "bayes_heuristic"
    assert captured["objective_direction"] == "maximize"
    sweep.close()


def test_execute_splits_runs_simulator_on_test_window_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    dataset_id = "ds_split_contract"
    dataset_dir = Path("data_snapshots") / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)
    data_path = dataset_dir / "trades.csv"

    timestamps = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    trades = pd.DataFrame(
        {
            "timestamp": [int(ts.value // 10**6) for ts in timestamps],
            "price": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "quantity": [1.0] * 6,
            "side": ["buy", "sell"] * 3,
        }
    )
    trades.to_csv(data_path, index=False)

    manifest = {
        "dataset_id": dataset_id,
        "source": "ccxt",
        "symbol": "BTCUSDT",
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "format": "csv",
        "data_path": str(data_path),
    }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest))

    train_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"], utc=True
            ),
            "price": [100.0, 101.0],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )
    val_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01T02:00:00Z", "2024-01-01T03:00:00Z"], utc=True
            ),
            "price": [102.0, 103.0],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )
    test_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01T04:00:00Z", "2024-01-01T05:00:00Z"], utc=True
            ),
            "price": [104.0, 105.0],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )

    class _StubSplitter:
        def generate(self, _trades):
            return [
                SplitWindow(name="split_0", train=train_df, val=val_df, test=test_df)
            ]

    simulated_frames = []

    class _StubResult:
        final_capital = 1001.0
        equity_curve = [1000.0, 1001.0]
        metrics = {
            "sharpe_ratio": 1.0,
            "max_drawdown_pct": 0.0,
            "total_return_pct": 0.1,
        }
        metadata = {}

    class _StubSimulator:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, df, symbol):
            simulated_frames.append(df.copy())
            return _StubResult()

        def get_bucket_count(self):
            return 2

    monkeypatch.setattr(lab_runner, "build_splitter", lambda *args: _StubSplitter())
    monkeypatch.setattr(lab_runner, "SimulationEngine", _StubSimulator)

    config = ExperimentConfig(
        **{
            "experiment": {"name": "split_contract"},
            "data": {
                "source": "ccxt",
                "symbol": "BTCUSDT",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
            "pipeline": {
                "bucket_volume_size": 5.0,
                "window_length": 2,
                "classifier_type": "direct_side",
            },
            "strategy": {
                "name": "vpin_threshold",
                "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
            },
            "backtest": {"initial_capital": 1000.0, "position_size_pct": 0.1},
            "splits": {
                "type": "holdout",
                "train_days": 1,
                "val_days": 1,
                "test_days": 1,
                "min_trades": 1,
                "min_buckets": 1,
            },
            "metrics": {"primary": "sharpe_ratio"},
            "risk": {"max_drawdown_pct": 1.0},
            "runtime": {"seed": 1},
        }
    )

    run_context = RunContext(
        run_id="run_split_contract",
        config_hash="hash",
        dataset_id=dataset_id,
        git_commit="unknown",
        seed=1,
        output_dir=str(tmp_path / "artifacts"),
    )

    with ExperimentRunner(output_dir=str(tmp_path / "lab_output")) as runner:
        with runner.tracking_store.transaction():
            runner.tracking_store.upsert_config(run_context.config_hash, "")
            runner.tracking_store.upsert_dataset(dataset_id, manifest)
            runner.tracking_store.create_run(
                run_context.run_id,
                run_context.config_hash,
                dataset_id,
                run_context.git_commit,
                run_context.seed,
            )
        metrics = runner._execute_splits(config, run_context)

    assert metrics
    assert len(simulated_frames) == 1
    pd.testing.assert_frame_equal(
        simulated_frames[0].reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def test_execute_splits_train_val_test_mode_runs_all_partitions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    dataset_id = "ds_train_val_test_mode"
    dataset_dir = Path("data_snapshots") / dataset_id
    dataset_dir.mkdir(parents=True, exist_ok=True)
    data_path = dataset_dir / "trades.csv"

    timestamps = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    trades = pd.DataFrame(
        {
            "timestamp": [int(ts.value // 10**6) for ts in timestamps],
            "price": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "quantity": [1.0] * 6,
            "side": ["buy", "sell"] * 3,
        }
    )
    trades.to_csv(data_path, index=False)

    manifest = {
        "dataset_id": dataset_id,
        "source": "ccxt",
        "symbol": "BTCUSDT",
        "start_date": "2024-01-01",
        "end_date": "2024-01-02",
        "format": "csv",
        "data_path": str(data_path),
    }
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest))

    train_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"], utc=True
            ),
            "price": [100.0, 101.0],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )
    val_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01T02:00:00Z", "2024-01-01T03:00:00Z"], utc=True
            ),
            "price": [102.0, 103.0],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )
    test_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01T04:00:00Z", "2024-01-01T05:00:00Z"], utc=True
            ),
            "price": [104.0, 105.0],
            "quantity": [1.0, 1.0],
            "side": ["buy", "sell"],
        }
    )

    class _StubSplitter:
        def generate(self, _trades):
            return [
                SplitWindow(name="split_0", train=train_df, val=val_df, test=test_df)
            ]

    simulated_frames = []

    class _StubResult:
        final_capital = 1001.0
        equity_curve = [1000.0, 1001.0]
        metrics = {
            "sharpe_ratio": 1.0,
            "max_drawdown_pct": 0.0,
            "total_return_pct": 0.1,
        }
        metadata = {}

    class _StubSimulator:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, df, symbol):
            simulated_frames.append(df.copy())
            return _StubResult()

        def get_bucket_count(self):
            return 2

    monkeypatch.setattr(lab_runner, "build_splitter", lambda *args: _StubSplitter())
    monkeypatch.setattr(lab_runner, "SimulationEngine", _StubSimulator)

    config = ExperimentConfig(
        **{
            "experiment": {"name": "train_val_test_mode"},
            "data": {
                "source": "ccxt",
                "symbol": "BTCUSDT",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
            "pipeline": {
                "bucket_volume_size": 5.0,
                "window_length": 2,
                "classifier_type": "direct_side",
            },
            "strategy": {
                "name": "vpin_threshold",
                "params": {"upper_threshold": 0.7, "lower_threshold": 0.3},
            },
            "backtest": {"initial_capital": 1000.0, "position_size_pct": 0.1},
            "splits": {
                "type": "holdout",
                "train_days": 1,
                "val_days": 1,
                "test_days": 1,
                "execution_mode": "train_val_test",
                "min_trades": 1,
                "min_buckets": 1,
            },
            "metrics": {"primary": "sharpe_ratio"},
            "risk": {"max_drawdown_pct": 1.0},
            "runtime": {"seed": 1},
        }
    )

    run_context = RunContext(
        run_id="run_train_val_test_mode",
        config_hash="hash",
        dataset_id=dataset_id,
        git_commit="unknown",
        seed=1,
        output_dir=str(tmp_path / "artifacts"),
    )

    with ExperimentRunner(output_dir=str(tmp_path / "lab_output")) as runner:
        with runner.tracking_store.transaction():
            runner.tracking_store.upsert_config(run_context.config_hash, "")
            runner.tracking_store.upsert_dataset(dataset_id, manifest)
            runner.tracking_store.create_run(
                run_context.run_id,
                run_context.config_hash,
                dataset_id,
                run_context.git_commit,
                run_context.seed,
            )
        split_metrics = runner._execute_splits(config, run_context)

    assert split_metrics
    assert len(simulated_frames) == 3
    pd.testing.assert_frame_equal(
        simulated_frames[0].reset_index(drop=True),
        train_df.reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        simulated_frames[1].reset_index(drop=True),
        val_df.reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        simulated_frames[2].reset_index(drop=True),
        test_df.reset_index(drop=True),
    )
    assert "train_sharpe_ratio" in split_metrics[0].metrics
    assert "val_sharpe_ratio" in split_metrics[0].metrics
