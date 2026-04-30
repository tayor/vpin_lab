#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for tracking store transaction and lifecycle behavior."""

from vpin_lab.lab.tracking.store import TrackingStore


def test_tracking_store_transaction_batches_writes(tmp_path):
    db_path = tmp_path / "tracking.db"
    with TrackingStore(str(db_path)) as store:
        with store.transaction():
            store.upsert_config("cfg", "experiment: {}")
            store.upsert_dataset(
                "ds",
                {
                    "source": "ccxt",
                    "symbol": "BTCUSDT",
                    "start_date": "2024-01-01",
                    "end_date": "2024-01-02",
                },
            )
            store.create_run("run_1", "cfg", "ds", "deadbeef", 1)

        run = store.get_run("run_1")
        assert run["run_id"] == "run_1"


def test_tracking_store_transaction_rolls_back_on_error(tmp_path):
    db_path = tmp_path / "tracking.db"
    with TrackingStore(str(db_path)) as store:
        try:
            with store.transaction():
                store.upsert_config("cfg", "experiment: {}")
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        cursor = store._conn.execute("SELECT COUNT(*) FROM configs")
        assert cursor.fetchone()[0] == 0
