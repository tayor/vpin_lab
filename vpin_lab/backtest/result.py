#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtest Result model for VPIN Lab

This module defines the BacktestResult class for storing and
analyzing backtest results.
"""

from datetime import datetime
from typing import List, Dict, Any
from ..utils.pydantic_compat import BaseModel, Field, ConfigDict, PYDANTIC_V2
import pandas as pd

from ..analysis.metrics import PerformanceMetrics, TradeRecord


class BacktestResult(BaseModel):
    """
    Container for backtest results and analysis.

    Stores equity curve, trade history, and performance metrics.
    """

    # Identification
    strategy_name: str = Field(..., description="Name of tested strategy")
    symbol: str = Field(..., description="Traded symbol")

    # Time range
    start_date: datetime = Field(..., description="Backtest start date")
    end_date: datetime = Field(..., description="Backtest end date")

    # Capital
    initial_capital: float = Field(..., description="Starting capital")
    final_capital: float = Field(default=0.0, description="Ending capital")

    # Results
    trades: List[Dict[str, Any]] = Field(
        default_factory=list, description="Trade history"
    )
    equity_curve: List[float] = Field(
        default_factory=list, description="Equity values over time"
    )
    metrics: Dict[str, Any] = Field(
        default_factory=dict, description="Performance metrics"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    # Configuration
    commission_rate: float = Field(default=0.001, description="Commission rate used")
    slippage_rate: float = Field(default=0.0, description="Slippage rate used")

    # Metadata
    execution_time_seconds: float = Field(default=0.0, description="Backtest runtime")

    if PYDANTIC_V2:
        model_config = ConfigDict(arbitrary_types_allowed=True)
    else:  # pragma: no cover
        class Config:
            arbitrary_types_allowed = True

    @property
    def total_return(self) -> float:
        """Calculate total return."""
        if self.initial_capital == 0:
            return 0.0
        return (self.final_capital - self.initial_capital) / self.initial_capital

    @property
    def total_return_pct(self) -> float:
        """Total return as percentage."""
        return self.total_return * 100

    @property
    def trade_count(self) -> int:
        """Number of trades."""
        return len(self.trades)

    def calculate_metrics(self) -> Dict[str, Any]:
        """
        Calculate full performance metrics.

        Returns:
            Dictionary of metrics
        """
        calculator = PerformanceMetrics()

        if self.trades:
            # Convert trades to TradeRecord
            trade_records = [TradeRecord(**t) for t in self.trades]
            self.metrics = calculator.calculate_from_trades(
                trade_records, initial_capital=self.initial_capital
            )
        elif self.equity_curve:
            self.metrics = calculator.calculate_from_equity(
                self.equity_curve, initial_capital=self.initial_capital
            )

        return self.metrics

    def get_summary(self) -> Dict[str, Any]:
        """
        Get concise result summary.

        Returns:
            Dictionary with key results
        """
        return {
            "strategy": self.strategy_name,
            "symbol": self.symbol,
            "period": f"{self.start_date.date()} to {self.end_date.date()}",
            "initial_capital": self.initial_capital,
            "final_capital": self.final_capital,
            "total_return": f"{self.total_return_pct:.2f}%",
            "trade_count": self.trade_count,
            "sharpe_ratio": self.metrics.get("sharpe_ratio", 0),
            "max_drawdown": f"{self.metrics.get('max_drawdown_pct', 0):.2f}%",
            "win_rate": f"{self.metrics.get('win_rate_pct', 0):.1f}%",
        }

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert equity curve to DataFrame.

        Returns:
            DataFrame with equity curve
        """
        return pd.DataFrame({"equity": self.equity_curve})
