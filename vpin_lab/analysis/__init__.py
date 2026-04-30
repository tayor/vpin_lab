#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analysis package for VPIN Lab

This package provides analysis and visualization tools for VPIN results
including plotting utilities, statistical analysis functions, and 
performance metrics for strategy evaluation.
"""

from .plotter import VPINPlotter
from .stats import VPINStats
from .metrics import PerformanceMetrics, TradeRecord

__all__ = [
    'VPINPlotter',
    'VPINStats',
    'PerformanceMetrics',
    'TradeRecord'
]
