#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Strategy module for VPIN Lab

This module provides the strategy abstraction layer for algo trading,
including base strategy interface, signal models, and example strategies.
"""

from .signal import Signal, SignalDirection, SignalHistory
from .base_strategy import BaseStrategy
from .vpin_threshold import VPINThresholdStrategy

__all__ = [
    'Signal',
    'SignalDirection',
    'SignalHistory',
    'BaseStrategy',
    'VPINThresholdStrategy',
]
