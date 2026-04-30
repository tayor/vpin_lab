#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core processing package for VPIN Lab

This package provides the core functionality for VPIN analysis including
data preprocessing, trade classification, volume bucketing, and VPIN calculation.
"""

from .preprocessor import DataPreprocessor
from .bucketing import VolumeBucketer
from .vpin_calculator import VPINCalculator
from .volatility import BaseVolatilityEstimator, EWMAVolatility, RollingStdVolatility

# Import trade classifiers
from .trade_classifier import (
    BaseTradeClassifier,
    TickRuleClassifier,
    BVCClassifier,
    DirectSideClassifier
)

__all__ = [
    # Core processing
    'DataPreprocessor',
    'VolumeBucketer',
    'VPINCalculator',
    
    # Volatility estimators
    'BaseVolatilityEstimator',
    'EWMAVolatility',
    'RollingStdVolatility',
    
    # Trade classifiers
    'BaseTradeClassifier',
    'TickRuleClassifier',
    'BVCClassifier',
    'DirectSideClassifier'
]
