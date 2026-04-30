#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VPIN Lab Lab package.

Provides YAML-driven experiment orchestration, tracking, and export tooling.
"""

from .config_schema import (
    DataSpec,
    StrategySpec,
    BacktestSpec,
    SplitSpec,
    RuntimeSpec,
    ExperimentConfig,
    RunContext,
)
from .registry import (
    STRATEGY_REGISTRY,
    FILL_MODEL_REGISTRY,
    METRIC_REGISTRY,
    register_strategy,
    register_fill_model,
    register_metric,
)
from .runner import ExperimentRunner, SweepRunner
from .export import Exporter, PromotionPolicy

__all__ = [
    "DataSpec",
    "StrategySpec",
    "BacktestSpec",
    "SplitSpec",
    "RuntimeSpec",
    "ExperimentConfig",
    "RunContext",
    "STRATEGY_REGISTRY",
    "FILL_MODEL_REGISTRY",
    "METRIC_REGISTRY",
    "register_strategy",
    "register_fill_model",
    "register_metric",
    "ExperimentRunner",
    "SweepRunner",
    "Exporter",
    "PromotionPolicy",
]
