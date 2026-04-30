#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset snapshotting utilities.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from ..data_sources.base_connector import BaseDataConnector
from ..exceptions import DataValidationError


def _hash_payload(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compute_dataframe_digest(df: pd.DataFrame) -> str:
    normalized = df.copy()
    if "timestamp" in normalized.columns:
        normalized = normalized.sort_values("timestamp")
    normalized = normalized.reset_index(drop=True)
    normalized = normalized.reindex(sorted(normalized.columns), axis=1)
    row_hashes = pd.util.hash_pandas_object(normalized, index=False)
    return hashlib.sha256(row_hashes.values.tobytes()).hexdigest()


def _compute_dataset_digest(data_path: Path, data_format: str) -> str:
    if data_format == "parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)
    return _compute_dataframe_digest(df)


def build_dataset_id(
    source: str,
    symbol: str,
    start_date: str,
    end_date: str,
    connector_kwargs: Dict[str, Any],
) -> str:
    payload = {
        "source": source,
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "connector_kwargs": connector_kwargs,
    }
    return f"ds_{_hash_payload(payload)[:12]}"


def snapshot_dataset(
    connector: BaseDataConnector,
    source: str,
    symbol: str,
    start_date: str,
    end_date: str,
    connector_kwargs: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    start_ts = pd.to_datetime(start_date, utc=True)
    end_ts = pd.to_datetime(end_date, utc=True)

    df = connector.fetch_trades(
        symbol=symbol,
        start_date=start_ts.to_pydatetime(),
        end_date=end_ts.to_pydatetime(),
        **connector_kwargs,
    )
    if df.empty:
        raise DataValidationError("No trades returned for dataset snapshot")

    dataset_id = build_dataset_id(source, symbol, start_date, end_date, connector_kwargs)
    dataset_path = output_dir / dataset_id
    dataset_path.mkdir(parents=True, exist_ok=True)
    data_format = "parquet" if _parquet_available() else "csv"

    if data_format == "parquet":
        data_path = dataset_path / "trades.parquet"
        df.to_parquet(data_path, index=False)
    else:
        data_path = dataset_path / "trades.csv"
        df.to_csv(data_path, index=False)

    manifest = {
        "dataset_id": dataset_id,
        "source": source,
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "connector_kwargs": connector_kwargs,
        "row_count": len(df),
        "content_hash": _compute_dataset_digest(data_path, data_format),
        "format": data_format,
        "data_path": str(data_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest["hash"] = _hash_payload(
        {"dataset_id": dataset_id, "content_hash": manifest["content_hash"]}
    )

    manifest_path = dataset_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return manifest


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Load a dataset manifest and validate stored content hash."""
    manifest = json.loads(manifest_path.read_text())
    data_format = manifest.get("format", "parquet")
    data_path = Path(manifest.get("data_path", ""))
    if not data_path.exists():
        dataset_id = manifest.get("dataset_id")
        if not dataset_id:
            raise DataValidationError("Manifest missing dataset_id")
        fallback_dir = manifest_path.parent
        data_path = (
            fallback_dir / "trades.parquet"
            if data_format == "parquet"
            else fallback_dir / "trades.csv"
        )

    if not data_path.exists():
        raise DataValidationError(f"Dataset file missing for manifest: {data_path}")

    expected_content_hash = manifest.get("content_hash")
    if expected_content_hash:
        actual_content_hash = _compute_dataset_digest(data_path, data_format)
        if actual_content_hash != expected_content_hash:
            raise DataValidationError(
                f"Dataset content hash mismatch for {manifest_path}: "
                f"expected {expected_content_hash}, got {actual_content_hash}"
            )

    return manifest


def _parquet_available() -> bool:
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )
