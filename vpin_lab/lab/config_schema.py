#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Experiment configuration schemas for VPIN Lab Lab.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, Optional, Union

from ..utils.pydantic_compat import (
    BaseModel,
    Field,
    ConfigDict,
    PYDANTIC_V2,
    field_validator,
)


class DataSpec(BaseModel):
    """Specification for data retrieval."""

    source: str = Field("ccxt", description="ccxt")
    symbol: str
    start_date: Union[str, date, datetime]
    end_date: Union[str, date, datetime]
    connector_kwargs: Dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def _normalize_date(value: Union[str, date, datetime]) -> str:
        if isinstance(value, datetime):
            return value.date().isoformat()
        if isinstance(value, date):
            return value.isoformat()
        return str(value)

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def normalize_date_fields(cls, value: Union[str, date, datetime]) -> str:
        """Normalize incoming date-like values to ISO strings."""
        return cls._normalize_date(value)

    @field_validator("source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        source = str(value).strip().lower()
        if source != "ccxt":
            raise ValueError("data.source must be 'ccxt'")
        return source


class StrategySpec(BaseModel):
    """Strategy specification."""

    name: str = Field(..., description="strategy registry key")
    params: Dict[str, Any] = Field(default_factory=dict)


class BacktestSpec(BaseModel):
    """Backtest configuration."""

    initial_capital: float = 100000.0
    commission_rate: float = 0.001
    slippage_rate: float = 0.0005
    position_size_pct: float = 0.1
    fill_model: str = "market"


class SplitSpec(BaseModel):
    """Time-based split configuration."""

    type: str = "walk_forward"
    train_days: int = Field(
        ...,
        description=(
            "History window length used to anchor split chronology and guardrails."
        ),
    )
    val_days: int = Field(
        ...,
        description=(
            "Gap/validation window between train and test ranges. "
            "Can be executed when execution_mode=train_val_test."
        ),
    )
    test_days: int = Field(
        ...,
        description="Out-of-sample evaluation window used by simulator execution.",
    )
    execution_mode: str = Field(
        "test_only",
        description="Execution mode: 'test_only' or 'train_val_test'",
    )
    embargo_days: int = 0
    min_trades: int = 10000
    min_buckets: int = 200

    @field_validator("execution_mode")
    @classmethod
    def validate_execution_mode(cls, value: str) -> str:
        mode = str(value).strip().lower()
        valid_modes = {"test_only", "train_val_test"}
        if mode not in valid_modes:
            raise ValueError(f"execution_mode must be one of {sorted(valid_modes)}")
        return mode


class RuntimeSpec(BaseModel):
    """Runtime execution controls."""

    seed: int = 0

    if PYDANTIC_V2:
        model_config = ConfigDict(extra="forbid")
    else:  # pragma: no cover

        class Config:
            extra = "forbid"


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    experiment: Dict[str, Any]
    data: DataSpec
    pipeline: Dict[str, Any]
    strategy: StrategySpec
    backtest: BacktestSpec
    splits: SplitSpec
    metrics: Dict[str, Any]
    risk: Dict[str, Any]
    runtime: RuntimeSpec
    search: Optional[Dict[str, Any]] = None

    if PYDANTIC_V2:
        model_config = ConfigDict(extra="allow")
    else:  # pragma: no cover

        class Config:
            extra = "allow"


class RunContext(BaseModel):
    """Run lineage context."""

    run_id: str
    config_hash: str
    dataset_id: str
    git_commit: str
    seed: int
    output_dir: str

    if PYDANTIC_V2:
        model_config = ConfigDict(extra="allow")
    else:  # pragma: no cover

        class Config:
            extra = "allow"
