#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment runners for VPIN Lab Lab.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from ..analysis.metrics import PerformanceMetrics
from ..config import VPINConfig
from ..data_sources.base_connector import BaseDataConnector
from ..data_sources.ccxt_connector import CCXTConnector
from ..exceptions import DataValidationError, PipelineError
from ..risk.models import RiskLimits
from ..risk.risk_manager import RiskManager
from ..utils.timestamps import parse_timestamp_series
from .config_schema import ExperimentConfig, RunContext
from .dataset import build_dataset_id, load_manifest, snapshot_dataset
from .registry import STRATEGY_REGISTRY, FILL_MODEL_REGISTRY
from .simulator.base import SimulationEngine
from .splits import build_splitter
from .tracking.store import TrackingStore


@dataclass
class SplitMetrics:
    split_id: str
    metrics: Dict[str, float]


class ExperimentRunner:
    """Run a single experiment config."""

    def __init__(self, output_dir: str = "output/lab"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.output_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir = self.output_dir / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.tracking_store = TrackingStore(str(self.output_dir / "tracking.db"))
        self.logger = logging.getLogger("vpin_lab.lab.ExperimentRunner")

    def close(self) -> None:
        """Close runner resources."""
        self.tracking_store.close()

    def __enter__(self) -> "ExperimentRunner":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def load_config(self, config_path: str) -> ExperimentConfig:
        try:
            raw = Path(config_path).read_text()
        except FileNotFoundError as exc:
            raise ValueError(f"Config file not found: {config_path}") from exc

        try:
            data = yaml.safe_load(raw)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in config {config_path}: {exc}") from exc

        if not isinstance(data, dict):
            raise ValueError("Config must be a YAML mapping/object")

        try:
            return ExperimentConfig(**data)
        except Exception as exc:
            if exc.__class__.__name__ == "ValidationError":
                raise ValueError(f"Invalid lab config: {exc}") from exc
            raise

    def run(self, config_path: str) -> str:
        config = self.load_config(config_path)
        config_yaml = Path(config_path).read_text()
        config_hash = self._hash_config(config_yaml)
        run_id = f"run_{uuid.uuid4().hex[:8]}"
        seed = int(config.runtime.seed)
        random.seed(seed)
        np.random.seed(seed)

        dataset_manifest = self.prepare_dataset(config)
        dataset_id = dataset_manifest["dataset_id"]

        run_context = RunContext(
            run_id=run_id,
            config_hash=config_hash,
            dataset_id=dataset_id,
            git_commit=self._git_commit(),
            seed=seed,
            output_dir=str(self.artifacts_dir / run_id),
        )

        with self.tracking_store.transaction():
            self.tracking_store.upsert_config(config_hash, config_yaml)
            self.tracking_store.upsert_dataset(dataset_id, dataset_manifest)
            self.tracking_store.create_run(
                run_id, config_hash, dataset_id, run_context.git_commit, seed
            )

        try:
            split_metrics = self._execute_splits(config, run_context)
            objective = self._aggregate_objective(split_metrics, config)
            with self.tracking_store.transaction():
                self.tracking_store.finish_run(run_id, "completed", objective=objective)
            return run_id
        except Exception as exc:
            with self.tracking_store.transaction():
                self.tracking_store.finish_run(run_id, "failed", error=str(exc))
            raise

    def prepare_dataset(self, config: ExperimentConfig) -> Dict[str, Any]:
        data_spec = config.data
        dataset_id = build_dataset_id(
            data_spec.source,
            data_spec.symbol,
            data_spec.start_date,
            data_spec.end_date,
            data_spec.connector_kwargs,
        )
        snapshot_dir = Path("data_snapshots")
        dataset_dir = snapshot_dir / dataset_id
        manifest_path = dataset_dir / "manifest.json"
        if manifest_path.exists():
            return load_manifest(manifest_path)

        connector = self._build_connector(data_spec)
        return snapshot_dataset(
            connector=connector,
            source=data_spec.source,
            symbol=data_spec.symbol,
            start_date=data_spec.start_date,
            end_date=data_spec.end_date,
            connector_kwargs=data_spec.connector_kwargs,
            output_dir=snapshot_dir,
        )

    # Backward-compatible private alias.
    def _prepare_dataset(self, config: ExperimentConfig) -> Dict[str, Any]:
        return self.prepare_dataset(config)

    def _build_connector(self, data_spec) -> BaseDataConnector:
        source = data_spec.source
        connector_kwargs = dict(data_spec.connector_kwargs or {})
        if source == "ccxt":
            exchange_id = connector_kwargs.pop("exchange_id", "binance")
            return CCXTConnector(exchange_id=exchange_id, **connector_kwargs)
        raise DataValidationError(f"Unknown data source: {source}")

    def _execute_splits(
        self, config: ExperimentConfig, run_context: RunContext
    ) -> List[SplitMetrics]:
        data_spec = config.data
        dataset_dir = Path("data_snapshots") / run_context.dataset_id
        manifest_path = dataset_dir / "manifest.json"
        manifest = load_manifest(manifest_path)
        trades_df = self._load_snapshot(manifest)
        trades_df["timestamp"] = parse_timestamp_series(
            trades_df["timestamp"], utc=True
        )

        splitter = build_splitter(
            config.splits.type,
            config.splits.train_days,
            config.splits.val_days,
            config.splits.test_days,
            config.splits.embargo_days,
        )

        split_windows = splitter.generate(trades_df)
        if not split_windows:
            raise PipelineError("No splits generated")

        execution_mode = config.splits.execution_mode
        metrics_list: List[SplitMetrics] = []
        for window in split_windows:
            history_frame = window.train
            test_frame = window.test
            evaluation_frames = self._resolve_evaluation_frames(window, execution_mode)
            if len(history_frame) < config.splits.min_trades or history_frame.empty:
                raise PipelineError("Split failed minimum trade count guardrail")
            if len(test_frame) < config.splits.min_trades or test_frame.empty:
                raise PipelineError("Split failed minimum trade count guardrail")

            split_id = f"{run_context.run_id}_{window.name}"
            with self.tracking_store.transaction():
                self.tracking_store.record_split(
                    split_id,
                    run_context.run_id,
                    window.name,
                    history_frame["timestamp"].min().isoformat()
                    if not history_frame.empty
                    else None,
                    test_frame["timestamp"].max().isoformat()
                    if not test_frame.empty
                    else None,
                )

            strategy_cls = STRATEGY_REGISTRY.get(config.strategy.name)
            if strategy_cls is None:
                raise PipelineError(f"Unknown strategy: {config.strategy.name}")

            partition_metrics: Dict[str, Dict[str, float]] = {}
            test_result = None

            for partition_name, evaluation_frame in evaluation_frames:
                if (
                    len(evaluation_frame) < config.splits.min_trades
                    or evaluation_frame.empty
                ):
                    raise PipelineError("Split failed minimum trade count guardrail")

                strategy = strategy_cls(**config.strategy.params)
                vpin_config = VPINConfig.from_dict(config.pipeline)
                fill_model_cls = FILL_MODEL_REGISTRY.get(config.backtest.fill_model, None)
                fill_model = fill_model_cls() if fill_model_cls else None

                simulator = SimulationEngine(
                    strategy,
                    config.backtest,
                    vpin_config=vpin_config,
                    fill_model=fill_model,
                )
                risk_limits = self._build_risk_limits(config)
                risk_manager = RiskManager(
                    capital=config.backtest.initial_capital, limits=risk_limits
                )
                result = simulator.run(evaluation_frame, symbol=data_spec.symbol)
                bucket_count = simulator.get_bucket_count()
                if bucket_count and bucket_count < config.splits.min_buckets:
                    raise PipelineError("Split failed minimum bucket count guardrail")
                risk_manager.update_capital(result.final_capital)
                if not self._passes_risk(result, risk_manager):
                    raise PipelineError("Run failed risk guardrails")

                partition_metrics[partition_name] = self._compute_metrics(result, config)
                if partition_name == "test":
                    test_result = result

            if test_result is None:
                raise PipelineError("Missing test partition results for split")

            metrics = dict(partition_metrics["test"])
            if execution_mode == "train_val_test":
                for partition_name in ("train", "val"):
                    extra_metrics = partition_metrics.get(partition_name, {})
                    for name, value in extra_metrics.items():
                        metrics[f"{partition_name}_{name}"] = value

            metrics_list.append(SplitMetrics(split_id=split_id, metrics=metrics))

            with self.tracking_store.transaction():
                for name, value in metrics.items():
                    self.tracking_store.record_metric(
                        metric_id=f"{split_id}_{name}",
                        run_id=run_context.run_id,
                        split_id=split_id,
                        name=name,
                        value=float(value),
                    )

                self._save_artifacts(run_context, window.name, test_result)

        return metrics_list

    @staticmethod
    def _resolve_evaluation_frames(window, execution_mode: str) -> List[Tuple[str, pd.DataFrame]]:
        if execution_mode == "train_val_test":
            return [
                ("train", window.train),
                ("val", window.val),
                ("test", window.test),
            ]
        return [("test", window.test)]

    def _compute_metrics(self, result, config: ExperimentConfig) -> Dict[str, float]:
        metrics = result.metrics or PerformanceMetrics().calculate_from_equity(
            result.equity_curve
        )
        vpin_mean = 0.0
        vpin_df = (
            result.metadata.get("vpin_df") if hasattr(result, "metadata") else None
        )
        if vpin_df is not None and not vpin_df.empty and "vpin" in vpin_df.columns:
            vpin_mean = float(vpin_df["vpin"].mean())

        def _safe_value(value: Any) -> float:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return 0.0
            if np.isnan(numeric) or np.isinf(numeric):
                return 0.0
            return numeric

        summary = {
            "sharpe_ratio": _safe_value(metrics.get("sharpe_ratio", 0.0)),
            "max_drawdown_pct": _safe_value(metrics.get("max_drawdown_pct", 0.0)),
            "total_return_pct": _safe_value(metrics.get("total_return_pct", 0.0)),
            "mean_vpin": _safe_value(vpin_mean),
        }
        return summary

    @staticmethod
    def _load_snapshot(manifest: Dict[str, Any]) -> pd.DataFrame:
        data_path = Path(manifest.get("data_path", ""))
        data_format = manifest.get("format", "parquet")
        if data_format == "parquet" and data_path.exists():
            return pd.read_parquet(data_path)
        if data_path.exists():
            return pd.read_csv(data_path)
        fallback_dir = Path("data_snapshots") / manifest["dataset_id"]
        if data_format == "parquet":
            return pd.read_parquet(fallback_dir / "trades.parquet")
        return pd.read_csv(fallback_dir / "trades.csv")

    def _aggregate_objective(
        self, split_metrics: List[SplitMetrics], config: ExperimentConfig
    ) -> float:
        if not split_metrics:
            return 0.0
        sharpe = np.mean([m.metrics.get("sharpe_ratio", 0.0) for m in split_metrics])
        max_drawdown = np.mean(
            [m.metrics.get("max_drawdown_pct", 0.0) for m in split_metrics]
        )
        return float(sharpe - 0.5 * max_drawdown)

    def _save_artifacts(self, run_context: RunContext, split_name: str, result) -> None:
        output_dir = Path(run_context.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        equity_path = output_dir / f"{split_name}_equity.csv"
        pd.DataFrame({"equity": result.equity_curve}).to_csv(equity_path, index=False)
        self.tracking_store.record_artifact(
            artifact_id=f"{run_context.run_id}_{split_name}_equity",
            run_id=run_context.run_id,
            kind="equity_curve",
            path=str(equity_path),
            metadata={"split": split_name},
        )

    @staticmethod
    def _build_risk_limits(config: ExperimentConfig) -> RiskLimits:
        risk_payload = config.risk or {}
        return RiskLimits(**risk_payload)

    @staticmethod
    def _passes_risk(result, risk_manager: RiskManager) -> bool:
        metrics = result.metrics or {}
        max_drawdown_pct = metrics.get("max_drawdown_pct", 0.0)
        if max_drawdown_pct > risk_manager.limits.max_drawdown_pct * 100:
            return False
        return True

    @staticmethod
    def _hash_config(config_yaml: str) -> str:
        canonical = json.dumps(yaml.safe_load(config_yaml), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _git_commit() -> str:
        try:
            import subprocess

            result = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
            )
            return result.stdout.strip()
        except Exception:
            return "unknown"


class SweepRunner:
    """Run parameter sweeps based on search algorithms."""

    def __init__(self, output_dir: str = "output/lab"):
        self.output_dir = output_dir
        self.runner = ExperimentRunner(output_dir=output_dir)
        self.logger = logging.getLogger("vpin_lab.lab.SweepRunner")

    def close(self) -> None:
        self.runner.close()

    def __enter__(self) -> "SweepRunner":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def run(self, config_path: str) -> List[str]:
        config = self.runner.load_config(config_path)
        search = config.search or {}
        params = search.get("parameters", {})
        algorithm = search.get("algorithm", "bayes_heuristic")
        objective_direction = search.get(
            "objective_direction", self._default_objective_direction(config)
        )
        n_samples = int(search.get("n_samples", 1))
        seed = int(config.runtime.seed)

        run_ids = []
        sweep_dir = Path(self.output_dir) / "tmp_sweeps"
        sweep_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="sweep_", dir=str(sweep_dir)
        ) as temp_dir:
            configs = self._expand_params(
                config_path,
                params,
                algorithm,
                n_samples,
                seed,
                objective_direction,
                output_dir=Path(temp_dir),
            )
            for path in configs:
                run_ids.append(self.runner.run(path))
        return run_ids

    def _expand_params(
        self,
        config_path: str,
        params: Dict[str, list],
        algorithm: str,
        n_samples: int,
        seed: int,
        objective_direction: str,
        output_dir: Optional[Path] = None,
    ) -> List[str]:
        from .search.grid import generate_grid
        from .search.random import generate_random
        from .search.bayes import generate_bayes
        from .search.hyperband import generate_hyperband

        base_yaml = Path(config_path).read_text()
        base_config = yaml.safe_load(base_yaml)
        algorithm_key = algorithm.lower()

        if algorithm_key == "grid":
            combos = generate_grid(params)
        elif algorithm_key == "random":
            combos = generate_random(params, n_samples=n_samples, seed=seed)
        elif algorithm_key in ("bayes_heuristic", "bayes"):
            combos = generate_bayes(
                params,
                n_samples=n_samples,
                seed=seed,
                objective_direction=objective_direction,
            )
        elif algorithm_key in ("hyperband_heuristic", "hyperband"):
            combos = generate_hyperband(params, n_samples=n_samples, seed=seed)
        else:
            raise ValueError(
                "Unknown search algorithm: "
                f"{algorithm}. Expected one of: grid, random, "
                "bayes_heuristic, hyperband_heuristic"
            )

        variants_dir = output_dir or Path(config_path).parent
        variants_dir.mkdir(parents=True, exist_ok=True)
        output_paths = []
        for idx, combo in enumerate(combos):
            config = json.loads(json.dumps(base_config))
            for key, value in combo.items():
                self._assign_param(config, key.split("."), value)
            base_name = Path(config_path).stem
            variant_path = variants_dir / f"{base_name}_sweep_{idx}.yaml"
            variant_path.write_text(yaml.safe_dump(config, sort_keys=False))
            output_paths.append(str(variant_path))
        return output_paths

    @staticmethod
    def _default_objective_direction(config: ExperimentConfig) -> str:
        primary_metric = str((config.metrics or {}).get("primary", "")).lower()
        if any(token in primary_metric for token in ("drawdown", "loss", "error", "var", "risk")):
            return "minimize"
        return "maximize"

    @staticmethod
    def _assign_param(config: Dict[str, Any], path: List[str], value: Any) -> None:
        cursor = config
        for key in path[:-1]:
            cursor = cursor.setdefault(key, {})
        cursor[path[-1]] = value
