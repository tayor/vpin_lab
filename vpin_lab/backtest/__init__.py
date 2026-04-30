#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtesting module for VPIN Lab

This module provides event-driven backtesting capabilities for
testing trading strategies with historical data.
"""

from .engine import BacktestEngine
from .result import BacktestResult

__all__ = [
    'BacktestEngine',
    'BacktestResult',
]
