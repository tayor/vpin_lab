#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Metric utilities for lab evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass
class MetricSpec:
    """Specifies a metric calculation callable."""

    name: str
    compute: Callable[[Dict[str, Any]], float]
