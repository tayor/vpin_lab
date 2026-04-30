#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Performance metrics module for VPIN Lab

This module provides comprehensive performance metrics calculations
for trading strategy evaluation, including risk-adjusted returns,
drawdown analysis, and trade statistics.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Any, Union
from datetime import datetime
import logging

from ..utils.pydantic_compat import BaseModel, Field


logger = logging.getLogger(__name__)


class TradeRecord(BaseModel):
    """
    Record of a completed trade for performance analysis.
    """

    entry_time: datetime = Field(..., description="Trade entry timestamp")
    exit_time: datetime = Field(..., description="Trade exit timestamp")
    symbol: str = Field(..., description="Trading symbol")
    side: str = Field(..., description="Trade side: 'long' or 'short'")
    entry_price: float = Field(..., gt=0, description="Entry price")
    exit_price: float = Field(..., gt=0, description="Exit price")
    quantity: float = Field(..., gt=0, description="Trade quantity")
    pnl: float = Field(..., description="Profit/Loss in quote currency")
    pnl_percent: float = Field(..., description="Profit/Loss as percentage")
    commission: float = Field(default=0.0, ge=0, description="Total commission paid")

    @property
    def is_winner(self) -> bool:
        """Check if trade was profitable."""
        return self.pnl > 0

    @property
    def duration_seconds(self) -> float:
        """Trade duration in seconds."""
        return (self.exit_time - self.entry_time).total_seconds()


class PerformanceMetrics:
    """
    Calculate comprehensive trading performance metrics.

    Supports both trade-level and equity curve analysis.

    Example usage:
        metrics = PerformanceMetrics()

        # From equity curve
        result = metrics.calculate_from_equity(equity_series)
        print(f"Sharpe Ratio: {result['sharpe_ratio']:.2f}")
        print(f"Max Drawdown: {result['max_drawdown']:.2%}")

        # From trades
        result = metrics.calculate_from_trades(trade_list)
        print(f"Win Rate: {result['win_rate']:.1%}")
        print(f"Profit Factor: {result['profit_factor']:.2f}")
    """

    def __init__(
        self,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,  # Trading days
    ):
        """
        Initialize performance metrics calculator.

        Args:
            risk_free_rate: Annual risk-free rate for Sharpe/Sortino
            periods_per_year: Number of periods per year for annualization
        """
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

    def calculate_from_equity(
        self, equity: Union[pd.Series, List[float]], initial_capital: float = 100000.0
    ) -> Dict[str, Any]:
        """
        Calculate performance metrics from equity curve.

        Args:
            equity: Equity values over time (index should be datetime)
            initial_capital: Starting capital

        Returns:
            Dictionary with performance metrics
        """
        if isinstance(equity, list):
            equity = pd.Series(equity)

        if len(equity) < 2:
            return self._empty_metrics()

        # Calculate returns
        returns = equity.pct_change().dropna()

        if returns.empty:
            return self._empty_metrics()

        # Basic metrics
        total_return = (equity.iloc[-1] - equity.iloc[0]) / equity.iloc[0]

        # Risk metrics
        sharpe = self._calculate_sharpe(returns)
        sortino = self._calculate_sortino(returns)

        # Drawdown analysis
        dd_metrics = self._calculate_drawdown(equity)

        # Volatility
        volatility = returns.std() * np.sqrt(self.periods_per_year)

        # Calmar ratio
        calmar = (
            total_return / abs(dd_metrics["max_drawdown"])
            if dd_metrics["max_drawdown"] != 0
            else 0
        )

        return {
            # Returns
            "total_return": total_return,
            "total_return_pct": total_return * 100,
            "annualized_return": self._annualize_return(total_return, len(equity)),
            # Risk-adjusted returns
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            # Volatility
            "volatility": volatility,
            "volatility_pct": volatility * 100,
            # Drawdown
            "max_drawdown": dd_metrics["max_drawdown"],
            "max_drawdown_pct": dd_metrics["max_drawdown"] * 100,
            "max_drawdown_duration": dd_metrics["max_drawdown_duration"],
            "current_drawdown": dd_metrics["current_drawdown"],
            # Capital
            "initial_capital": initial_capital,
            "final_capital": equity.iloc[-1],
            "peak_capital": equity.max(),
            # Time
            "periods": len(equity),
        }

    def calculate_from_trades(
        self,
        trades: Union[List[TradeRecord], List[Dict]],
        initial_capital: float = 100000.0,
    ) -> Dict[str, Any]:
        """
        Calculate performance metrics from trade records.

        Args:
            trades: List of TradeRecord objects or dicts

        Returns:
            Dictionary with trade-based metrics
        """
        if not trades:
            return self._empty_trade_metrics()

        # Convert dicts to TradeRecord if needed
        if trades and isinstance(trades[0], dict):
            trades = [TradeRecord(**t) for t in trades]

        # Create equity curve from trades
        pnls = [t.pnl for t in trades]
        equity = pd.Series([initial_capital])
        for pnl in pnls:
            equity = pd.concat(
                [equity, pd.Series([equity.iloc[-1] + pnl])], ignore_index=True
            )

        # Get equity-based metrics
        equity_metrics = self.calculate_from_equity(
            equity, initial_capital=initial_capital
        )

        # Trade-specific metrics
        winners = [t for t in trades if t.is_winner]
        losers = [t for t in trades if not t.is_winner]

        total_trades = len(trades)
        win_count = len(winners)
        loss_count = len(losers)

        # Win rate
        win_rate = win_count / total_trades if total_trades > 0 else 0

        # Average win/loss
        avg_win = np.mean([t.pnl for t in winners]) if winners else 0
        avg_loss = np.mean([t.pnl for t in losers]) if losers else 0

        # Largest win/loss
        largest_win = max([t.pnl for t in winners]) if winners else 0
        largest_loss = min([t.pnl for t in losers]) if losers else 0

        # Profit factor
        gross_profit = sum(t.pnl for t in winners)
        gross_loss = abs(sum(t.pnl for t in losers))
        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else float("inf")
            if gross_profit > 0
            else 0
        )

        # Expected value per trade
        expected_value = np.mean(pnls) if pnls else 0

        # Trade duration stats
        durations = [t.duration_seconds for t in trades]
        avg_duration = np.mean(durations) if durations else 0

        # Risk/reward ratio
        risk_reward = (
            abs(avg_win / avg_loss)
            if avg_loss != 0
            else float("inf")
            if avg_win > 0
            else 0
        )

        # Expectancy (expected R)
        expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

        # Commission analysis
        total_commission = sum(t.commission for t in trades)

        # Combine with equity metrics
        return {
            **equity_metrics,
            # Trade counts
            "total_trades": total_trades,
            "winning_trades": win_count,
            "losing_trades": loss_count,
            # Win/loss analysis
            "win_rate": win_rate,
            "win_rate_pct": win_rate * 100,
            "loss_rate": 1 - win_rate,
            # Profit/loss
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "net_profit": gross_profit - gross_loss,
            "profit_factor": profit_factor,
            # Per-trade stats
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "largest_win": largest_win,
            "largest_loss": largest_loss,
            "expected_value": expected_value,
            "expectancy": expectancy,
            # Ratios
            "risk_reward_ratio": risk_reward,
            # Duration
            "avg_trade_duration_seconds": avg_duration,
            "avg_trade_duration_hours": avg_duration / 3600,
            # Costs
            "total_commission": total_commission,
        }

    def _calculate_sharpe(self, returns: pd.Series) -> float:
        """
        Calculate annualized Sharpe ratio.

        Args:
            returns: Series of period returns

        Returns:
            Sharpe ratio
        """
        if returns.empty or returns.std() == 0:
            return 0.0

        excess_return = returns.mean() - (self.risk_free_rate / self.periods_per_year)
        sharpe = (excess_return / returns.std()) * np.sqrt(self.periods_per_year)

        return float(sharpe)

    def _calculate_sortino(self, returns: pd.Series) -> float:
        """
        Calculate annualized Sortino ratio.

        Args:
            returns: Series of period returns

        Returns:
            Sortino ratio
        """
        if returns.empty:
            return 0.0

        # Downside returns only
        downside_returns = returns[returns < 0]

        if downside_returns.empty or downside_returns.std() == 0:
            # No downside - return high value if positive excess return
            excess = returns.mean() - (self.risk_free_rate / self.periods_per_year)
            return float("inf") if excess > 0 else 0.0

        excess_return = returns.mean() - (self.risk_free_rate / self.periods_per_year)
        downside_std = downside_returns.std()
        sortino = (excess_return / downside_std) * np.sqrt(self.periods_per_year)

        return float(sortino)

    def _calculate_drawdown(self, equity: pd.Series) -> Dict[str, Any]:
        """
        Calculate drawdown metrics.

        Args:
            equity: Equity curve series

        Returns:
            Dictionary with drawdown metrics
        """
        # Running maximum
        running_max = equity.expanding().max()

        # Drawdown series
        drawdown = (equity - running_max) / running_max

        # Max drawdown
        max_drawdown = drawdown.min()

        # Current drawdown
        current_drawdown = drawdown.iloc[-1]

        # Max drawdown duration (periods in drawdown from peak to recovery)
        in_drawdown = drawdown < 0
        if in_drawdown.any():
            # Find longest drawdown period
            drawdown_periods = []
            current_period = 0
            for is_dd in in_drawdown:
                if is_dd:
                    current_period += 1
                else:
                    if current_period > 0:
                        drawdown_periods.append(current_period)
                    current_period = 0
            if current_period > 0:  # Ongoing drawdown
                drawdown_periods.append(current_period)

            max_duration = max(drawdown_periods) if drawdown_periods else 0
        else:
            max_duration = 0

        return {
            "max_drawdown": float(max_drawdown),
            "current_drawdown": float(current_drawdown),
            "max_drawdown_duration": max_duration,
            "drawdown_series": drawdown,
        }

    def _annualize_return(self, total_return: float, periods: int) -> float:
        """
        Annualize total return.

        Args:
            total_return: Total return as decimal
            periods: Number of periods

        Returns:
            Annualized return
        """
        if periods <= 0 or total_return <= -1:
            return 0.0

        years = periods / self.periods_per_year
        if years <= 0:
            return total_return

        annualized = (1 + total_return) ** (1 / years) - 1
        return float(annualized)

    def _empty_metrics(self) -> Dict[str, Any]:
        """Return empty metrics dictionary."""
        return {
            "total_return": 0.0,
            "total_return_pct": 0.0,
            "annualized_return": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "volatility": 0.0,
            "volatility_pct": 0.0,
            "max_drawdown": 0.0,
            "max_drawdown_pct": 0.0,
            "max_drawdown_duration": 0,
            "current_drawdown": 0.0,
            "initial_capital": 0.0,
            "final_capital": 0.0,
            "peak_capital": 0.0,
            "periods": 0,
        }

    def _empty_trade_metrics(self) -> Dict[str, Any]:
        """Return empty trade metrics dictionary."""
        return {
            **self._empty_metrics(),
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "win_rate_pct": 0.0,
            "loss_rate": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "net_profit": 0.0,
            "profit_factor": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "largest_win": 0.0,
            "largest_loss": 0.0,
            "expected_value": 0.0,
            "expectancy": 0.0,
            "risk_reward_ratio": 0.0,
            "avg_trade_duration_seconds": 0.0,
            "avg_trade_duration_hours": 0.0,
            "total_commission": 0.0,
        }

    def generate_report(
        self, metrics: Dict[str, Any], title: str = "Performance Report"
    ) -> str:
        """
        Generate a formatted text report from metrics.

        Args:
            metrics: Metrics dictionary
            title: Report title

        Returns:
            Formatted report string
        """
        lines = [
            f"\n{'=' * 50}",
            f"{title:^50}",
            f"{'=' * 50}",
            "",
            "RETURNS",
            f"  Total Return:      {metrics.get('total_return_pct', 0):.2f}%",
            f"  Annualized Return: {metrics.get('annualized_return', 0) * 100:.2f}%",
            "",
            "RISK-ADJUSTED METRICS",
            f"  Sharpe Ratio:      {metrics.get('sharpe_ratio', 0):.2f}",
            f"  Sortino Ratio:     {metrics.get('sortino_ratio', 0):.2f}",
            f"  Calmar Ratio:      {metrics.get('calmar_ratio', 0):.2f}",
            "",
            "RISK",
            f"  Volatility:        {metrics.get('volatility_pct', 0):.2f}%",
            f"  Max Drawdown:      {metrics.get('max_drawdown_pct', 0):.2f}%",
            f"  Max DD Duration:   {metrics.get('max_drawdown_duration', 0)} periods",
        ]

        # Add trade metrics if present
        if "total_trades" in metrics:
            lines.extend(
                [
                    "",
                    "TRADE STATISTICS",
                    f"  Total Trades:      {metrics.get('total_trades', 0)}",
                    f"  Win Rate:          {metrics.get('win_rate_pct', 0):.1f}%",
                    f"  Profit Factor:     {metrics.get('profit_factor', 0):.2f}",
                    f"  Avg Win:           ${metrics.get('avg_win', 0):,.2f}",
                    f"  Avg Loss:          ${metrics.get('avg_loss', 0):,.2f}",
                    f"  Expected Value:    ${metrics.get('expected_value', 0):,.2f}",
                ]
            )

        lines.append(f"\n{'=' * 50}")

        return "\n".join(lines)
