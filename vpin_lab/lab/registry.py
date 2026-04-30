#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Registries for lab strategies, fill models, and metrics.
"""

from __future__ import annotations

from typing import Dict, Type

from ..strategy.base_strategy import BaseStrategy
from ..strategy.vpin_threshold import VPINThresholdStrategy
from .simulator.fill_models import BaseFillModel, MarketFillModel, SlippageFillModel
from .metrics import MetricSpec


STRATEGY_REGISTRY: Dict[str, Type[BaseStrategy]] = {
    "vpin_threshold": VPINThresholdStrategy,
}

FILL_MODEL_REGISTRY: Dict[str, Type[BaseFillModel]] = {
    "market": MarketFillModel,
    "slippage": SlippageFillModel,
}

METRIC_REGISTRY: Dict[str, MetricSpec] = {}


def register_strategy(name: str, strategy_cls: Type[BaseStrategy]) -> None:
    """Register a strategy class."""

    STRATEGY_REGISTRY[name] = strategy_cls


def register_fill_model(name: str, fill_model_cls: Type[BaseFillModel]) -> None:
    """Register a fill model."""

    FILL_MODEL_REGISTRY[name] = fill_model_cls


def register_metric(name: str, metric: MetricSpec) -> None:
    """Register a metric spec."""

    METRIC_REGISTRY[name] = metric
