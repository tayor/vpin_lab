#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heuristic Hyperband-style search utilities.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Dict, Iterable, List


def _score_config(config: Dict[str, object]) -> int:
    payload = json.dumps(config, sort_keys=True, default=str)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def _random_config(
    rng: random.Random, parameters: Dict[str, List]
) -> Dict[str, object]:
    return {key: rng.choice(values) for key, values in parameters.items() if values}


def generate_hyperband(
    parameters: Dict[str, List], n_samples: int, seed: int = 0
) -> Iterable[Dict[str, object]]:
    """Generate parameter sets using a lightweight successive-halving routine."""

    if not parameters:
        for _ in range(n_samples):
            yield {}
        return

    eta = 3
    rng = random.Random(seed)
    candidate_pool = max(n_samples * eta, eta)
    candidates = [_random_config(rng, parameters) for _ in range(candidate_pool)]

    selected: List[Dict[str, object]] = []
    while candidates and len(selected) < n_samples:
        ranked = sorted(candidates, key=_score_config)
        keep = max(1, len(ranked) // eta)
        survivors = ranked[:keep]
        selected.extend(survivors)

        # Refill candidate pool around survivors for the next rung.
        next_candidates: List[Dict[str, object]] = []
        for survivor in survivors:
            for _ in range(eta):
                child = dict(survivor)
                mutate_key = rng.choice(list(parameters.keys()))
                values = parameters.get(mutate_key, [])
                if values:
                    child[mutate_key] = rng.choice(values)
                next_candidates.append(child)
        candidates = next_candidates

    deduped: List[Dict[str, object]] = []
    seen = set()
    for config in selected:
        key = json.dumps(config, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(config)

    for config in deduped[:n_samples]:
        yield config

    while len(deduped) < n_samples:
        config = _random_config(rng, parameters)
        deduped.append(config)
        yield config
