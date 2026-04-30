#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for lab export promotion policy checks."""

from vpin_lab.lab.export import Exporter, PromotionPolicy
from vpin_lab.lab.tracking.store import TrackingStore


def _seed_run(store: TrackingStore, run_id: str, objective: float = 1.0) -> None:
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
    store.create_run(run_id, "cfg", "ds", "deadbeef", 42)
    store.finish_run(run_id, "completed", objective=objective)


def test_promotion_policy_enforces_all_guardrails(tmp_path):
    with TrackingStore(str(tmp_path / "tracking.db")) as store:
        _seed_run(store, "run_good", objective=1.5)
        store.record_split("run_good_split_0", "run_good", "split_0", None, None)
        store.record_metric(
            "run_good_dd",
            "run_good",
            "run_good_split_0",
            "max_drawdown_pct",
            15.0,
        )

        exporter = Exporter(store, str(tmp_path / "exports"))
        policy = PromotionPolicy(min_objective=1.0, max_drawdown_pct=0.2, min_splits=1)
        promotable, reasons = exporter.evaluate_promotion("run_good", policy)
        assert promotable is True
        assert reasons == []


def test_promotion_policy_returns_failure_reasons(tmp_path):
    with TrackingStore(str(tmp_path / "tracking.db")) as store:
        _seed_run(store, "run_bad", objective=0.1)
        exporter = Exporter(store, str(tmp_path / "exports"))
        policy = PromotionPolicy(min_objective=1.0, max_drawdown_pct=0.2, min_splits=2)

        promotable, reasons = exporter.evaluate_promotion("run_bad", policy)
        assert promotable is False
        assert any("Objective" in reason for reason in reasons)
        assert any("Split count" in reason for reason in reasons)
        assert any(
            "max_drawdown_pct" in reason or "drawdown" in reason for reason in reasons
        )
