#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SQLite tracking store for lab experiments.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrackingStore:
    """SQLite-backed tracking store."""

    def __init__(self, db_path: str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._in_transaction = False
        self._init_schema()

    def _init_schema(self) -> None:
        schema_path = Path(__file__).with_name("schema.sql")
        schema_sql = schema_path.read_text()
        self._conn.executescript(schema_sql)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TrackingStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @contextmanager
    def transaction(self):
        """Context manager for batched transactional writes."""
        if self._in_transaction:
            yield
            return

        self._in_transaction = True
        self._conn.execute("BEGIN")
        try:
            yield
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        finally:
            self._in_transaction = False

    def _commit_if_needed(self) -> None:
        if not self._in_transaction:
            self._conn.commit()

    def upsert_config(self, config_hash: str, config_yaml: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO configs (config_hash, config_yaml, created_at) VALUES (?, ?, ?)",
            (config_hash, config_yaml, self._now()),
        )
        self._commit_if_needed()

    def upsert_dataset(self, dataset_id: str, manifest: Dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO datasets (dataset_id, source, symbol, start_date, end_date, manifest_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                dataset_id,
                manifest.get("source"),
                manifest.get("symbol"),
                manifest.get("start_date"),
                manifest.get("end_date"),
                json.dumps(manifest, sort_keys=True),
                self._now(),
            ),
        )
        self._commit_if_needed()

    def create_run(
        self, run_id: str, config_hash: str, dataset_id: str, git_commit: str, seed: int
    ) -> None:
        self._conn.execute(
            "INSERT INTO runs (run_id, config_hash, dataset_id, git_commit, seed, status, started_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, config_hash, dataset_id, git_commit, seed, "running", self._now()),
        )
        self._commit_if_needed()

    def finish_run(
        self,
        run_id: str,
        status: str,
        objective: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        self._conn.execute(
            "UPDATE runs SET status = ?, finished_at = ?, objective = ?, error = ? WHERE run_id = ?",
            (status, self._now(), objective, error, run_id),
        )
        self._commit_if_needed()

    def record_split(
        self,
        split_id: str,
        run_id: str,
        split_name: str,
        start_time: Optional[str],
        end_time: Optional[str],
    ) -> None:
        self._conn.execute(
            "INSERT INTO splits (split_id, run_id, split_name, start_time, end_time) VALUES (?, ?, ?, ?, ?)",
            (split_id, run_id, split_name, start_time, end_time),
        )
        self._commit_if_needed()

    def record_metric(
        self,
        metric_id: str,
        run_id: str,
        split_id: Optional[str],
        name: str,
        value: float,
    ) -> None:
        self._conn.execute(
            "INSERT INTO metrics (metric_id, run_id, split_id, name, value) VALUES (?, ?, ?, ?, ?)",
            (metric_id, run_id, split_id, name, value),
        )
        self._commit_if_needed()

    def record_artifact(
        self,
        artifact_id: str,
        run_id: str,
        kind: str,
        path: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO artifacts (artifact_id, run_id, kind, path, metadata_json) VALUES (?, ?, ?, ?, ?)",
            (
                artifact_id,
                run_id,
                kind,
                path,
                json.dumps(metadata or {}, sort_keys=True),
            ),
        )
        self._commit_if_needed()

    def get_run(self, run_id: str) -> Dict[str, Any]:
        cursor = self._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        row = cursor.fetchone()
        if not row:
            return {}
        columns = [desc[0] for desc in cursor.description]
        return dict(zip(columns, row))

    def count_splits(self, run_id: str) -> int:
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM splits WHERE run_id = ?", (run_id,)
        )
        row = cursor.fetchone()
        return int(row[0]) if row else 0

    def get_metric_values(self, run_id: str, metric_name: str) -> List[float]:
        cursor = self._conn.execute(
            "SELECT value FROM metrics WHERE run_id = ? AND name = ?",
            (run_id, metric_name),
        )
        return [float(row[0]) for row in cursor.fetchall()]

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
