#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Random search utilities.
"""

from __future__ import annotations

import random
from typing import Dict, Iterable, List


def generate_random(parameters: Dict[str, List], n_samples: int, seed: int) -> Iterable[Dict[str, object]]:
    """Generate random parameter combinations."""

    rng = random.Random(seed)
    keys = list(parameters.keys())
    values = [parameters[k] for k in keys]
    for _ in range(n_samples):
        yield {key: rng.choice(values[idx]) for idx, key in enumerate(keys)}
