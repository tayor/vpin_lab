#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulation wrapper around BacktestEngine.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from ...backtest.engine import BacktestEngine
from ...backtest.result import BacktestResult
from ...config import VPINConfig
from ...strategy.base_strategy import BaseStrategy
from ..config_schema import BacktestSpec
from ..simulator.fill_models import BaseFillModel


class SimulationEngine:
    """Wrapper for BacktestEngine with pluggable fill models."""

    def __init__(
        self,
        strategy: BaseStrategy,
        backtest_spec: BacktestSpec,
        vpin_config: Optional[VPINConfig] = None,
        fill_model: Optional[BaseFillModel] = None,
    ):
        self.strategy = strategy
        self.backtest_spec = backtest_spec
        self.vpin_config = vpin_config or VPINConfig()
        self.fill_model = fill_model
        self._engine: Optional[BacktestEngine] = None

    def run(self, trade_data: pd.DataFrame, symbol: str) -> BacktestResult:
        engine = BacktestEngine(
            strategy=self.strategy,
            initial_capital=self.backtest_spec.initial_capital,
            commission_rate=self.backtest_spec.commission_rate,
            slippage_rate=self.backtest_spec.slippage_rate,
            vpin_config=self.vpin_config,
            position_size_pct=self.backtest_spec.position_size_pct,
            fill_model=self.fill_model,
        )
        self._engine = engine
        if self.fill_model is not None:
            self.fill_model.attach(engine)
        return engine.run(trade_data=trade_data, symbol=symbol)

    def get_bucket_count(self) -> int:
        """Return the number of VPIN buckets produced by the latest run."""
        if self._engine is None:
            return 0
        return self._engine.last_bucket_count
