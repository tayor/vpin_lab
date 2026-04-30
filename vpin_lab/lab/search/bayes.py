#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heuristic Bayesian-like search utilities.
"""

from __future__ import annotations

import random
from numbers import Real
from typing import Dict, Iterable, List


def _ordered_values(values: List, objective_direction: str) -> List:
    if not values:
        return values
    if all(isinstance(value, Real) for value in values):
        return sorted(values, reverse=objective_direction != "minimize")
    return list(values)


def generate_bayes(
    parameters: Dict[str, List],
    n_samples: int,
    seed: int = 0,
    objective_direction: str = "maximize",
) -> Iterable[Dict[str, object]]:
    """Generate parameter sets using balanced Bayesian-like exploration.

    This is a lightweight surrogate algorithm: it balances sampling across each
    parameter's domain and adds randomized tie-breaking to mimic exploration.
    """

    if not parameters:
        for _ in range(n_samples):
            yield {}
        return

    rng = random.Random(seed)
    ordered_values = {
        key: _ordered_values(values, objective_direction)
        for key, values in parameters.items()
        if values
    }
    value_counts = {key: [0 for _ in values] for key, values in ordered_values.items()}

    for sample_idx in range(n_samples):
        combo: Dict[str, object] = {}
        for key, values in ordered_values.items():
            if not values:
                continue
            counts = value_counts[key]
            if sample_idx == 0:
                choice_idx = 0
            else:
                min_count = min(counts)
                candidate_indices = [
                    idx for idx, count in enumerate(counts) if count == min_count
                ]
                if 0 in candidate_indices and rng.random() < 0.65:
                    choice_idx = 0
                else:
                    choice_idx = rng.choice(candidate_indices)
            value_counts[key][choice_idx] += 1
            combo[key] = values[choice_idx]
        yield combo
