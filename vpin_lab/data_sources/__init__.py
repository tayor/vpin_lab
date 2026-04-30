#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data sources package for VPIN Lab.

CCXT is the only packaged external trade data connector. Use
``VPINPipeline.run_from_dataframe`` for already-loaded in-memory trade data.
"""

from .base_connector import BaseDataConnector
from .ccxt_connector import CCXTConnector
from .models import TradeData, QuoteData, BucketData, VPINData, AnalysisResult

__all__ = [
    'BaseDataConnector',
    'CCXTConnector',
    'TradeData',
    'QuoteData',
    'BucketData',
    'VPINData',
    'AnalysisResult'
]

