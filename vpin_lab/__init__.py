#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VPIN Lab - Volume-Synchronized Probability of Informed Trading research tools.

The package provides CCXT-backed crypto trade ingestion, VPIN pipelines,
backtesting, and a lightweight lab for parameter search.
"""

__version__ = "0.1.0"
__author__ = "VPIN Lab Contributors"
__email__ = "contact@vpin-lab.org"

# Core imports
from .config import VPINConfig, get_default_config
from .pipeline import VPINPipeline
from .live_pipeline import LiveVPINPipeline
from . import lab

# Data source imports
from .data_sources.base_connector import BaseDataConnector
from .data_sources.ccxt_connector import CCXTConnector
from .data_sources.models import TradeData

# Core processing imports
from .core.preprocessor import DataPreprocessor
from .core.bucketing import VolumeBucketer
from .core.vpin_calculator import VPINCalculator

# Trade classifier imports
from .core.trade_classifier.base_classifier import BaseTradeClassifier
from .core.trade_classifier.tick_rule import TickRuleClassifier
from .core.trade_classifier.bulk_volume_classification import BVCClassifier
from .core.trade_classifier.direct_side import DirectSideClassifier

# Volatility estimator imports
from .core.volatility import EWMAVolatility, RollingStdVolatility

# Analysis imports
from .analysis.plotter import VPINPlotter
from .analysis.stats import VPINStats

# Strategy imports
from .strategy.signal import Signal, SignalDirection, SignalHistory
from .strategy.base_strategy import BaseStrategy
from .strategy.vpin_threshold import VPINThresholdStrategy

# Exception imports
from .exceptions import VPINError, DataError, ConfigError, CalculationError

__all__ = [
    # Core classes
    'VPINPipeline',
    'LiveVPINPipeline',
    'VPINConfig',
    'get_default_config',
    
    # Data sources
    'BaseDataConnector',
    'CCXTConnector',
    'TradeData',
    
    # Core processing
    'DataPreprocessor',
    'VolumeBucketer', 
    'VPINCalculator',
    
    # Trade classifiers
    'BaseTradeClassifier',
    'TickRuleClassifier',
    'BVCClassifier',
    'DirectSideClassifier',
    
    # Volatility estimators
    'EWMAVolatility',
    'RollingStdVolatility',
    
    # Analysis tools
    'VPINPlotter',
    'VPINStats',
    
    # Strategy
    'Signal',
    'SignalDirection',
    'SignalHistory',
    'BaseStrategy',
    'VPINThresholdStrategy',
    
    # Exceptions
    'VPINError',
    'DataError', 
    'ConfigError',
    'CalculationError',
    'lab',
]
