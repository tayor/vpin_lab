#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Risk models for VPIN Lab

This module defines risk-related data models and enums.
"""

from enum import Enum

from ..utils.pydantic_compat import BaseModel, Field


class RiskLevel(str, Enum):
    """Risk level classification."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class RiskLimits(BaseModel):
    """
    Configuration for risk limits.
    """

    max_position_size_pct: float = Field(
        default=0.1, ge=0, le=1, description="Max position size as % of capital"
    )
    max_total_exposure_pct: float = Field(
        default=0.5, ge=0, le=2, description="Max total exposure as % of capital"
    )
    max_single_loss_pct: float = Field(
        default=0.02, ge=0, le=1, description="Max loss per trade as % of capital"
    )
    max_daily_loss_pct: float = Field(
        default=0.05, ge=0, le=1, description="Max daily loss as % of capital"
    )
    max_drawdown_pct: float = Field(
        default=0.1, ge=0, le=1, description="Max drawdown before risk-off"
    )
    max_positions: int = Field(
        default=5, ge=1, description="Maximum number of concurrent positions"
    )
    min_trade_interval_seconds: int = Field(
        default=60, ge=0, description="Minimum time between trades"
    )
