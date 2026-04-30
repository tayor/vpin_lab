#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Grid search utilities.
"""

from __future__ import annotations

from itertools import product
from typing import Dict, Iterable, List


def generate_grid(parameters: Dict[str, List]) -> Iterable[Dict[str, object]]:
    """Generate parameter grid combinations."""

    keys = list(parameters.keys())
    values = [parameters[k] for k in keys]
    for combo in product(*values):
        yield dict(zip(keys, combo))
