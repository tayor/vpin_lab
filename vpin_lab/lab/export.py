#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export utilities for lab results.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from .tracking.store import TrackingStore


@dataclass
class PromotionPolicy:
    min_objective: float = 0.0
    max_drawdown_pct: float = 0.2
    min_splits: int = 1


class Exporter:
    """Export production configs."""

    def __init__(self, store: TrackingStore, output_dir: str):
        self.store = store
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_run(self, run_id: str, config: Dict[str, object]) -> Path:
        export_dir = self.output_dir / run_id
        export_dir.mkdir(parents=True, exist_ok=True)
        yaml_path = export_dir / "production_config.yaml"
        json_path = export_dir / "production_config.json"
        yaml_path.write_text(yaml.safe_dump(config, sort_keys=False))
        json_path.write_text(json.dumps(config, indent=2))
        return export_dir

    def is_promotable(self, run_id: str, policy: PromotionPolicy) -> bool:
        is_promotable, _ = self.evaluate_promotion(run_id, policy)
        return is_promotable

    def evaluate_promotion(
        self, run_id: str, policy: PromotionPolicy
    ) -> Tuple[bool, List[str]]:
        """Evaluate promotion policy and return decision with failure reasons."""
        reasons: List[str] = []
        run = self.store.get_run(run_id)
        if not run:
            return False, [f"Run not found: {run_id}"]

        objective = run.get("objective")
        if objective is None:
            reasons.append("Objective metric is missing")
        elif float(objective) < policy.min_objective:
            reasons.append(
                f"Objective {float(objective):.6f} is below minimum {policy.min_objective:.6f}"
            )

        split_count = self.store.count_splits(run_id)
        if split_count < policy.min_splits:
            reasons.append(
                f"Split count {split_count} is below minimum {policy.min_splits}"
            )

        drawdown_values = self.store.get_metric_values(run_id, "max_drawdown_pct")
        if not drawdown_values:
            reasons.append("No max_drawdown_pct metrics recorded")
        else:
            worst_drawdown = max(drawdown_values)
            normalized_drawdown = (
                worst_drawdown / 100.0 if worst_drawdown > 1.0 else worst_drawdown
            )
            if normalized_drawdown > policy.max_drawdown_pct:
                reasons.append(
                    "Max drawdown "
                    f"{normalized_drawdown:.4f} exceeds policy limit {policy.max_drawdown_pct:.4f}"
                )

        return len(reasons) == 0, reasons
