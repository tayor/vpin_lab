#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Time-based splitters for lab evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable, List

import pandas as pd

from ..exceptions import DataValidationError


@dataclass
class SplitWindow:
    name: str
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class BaseSplitter:
    """Base splitter interface."""

    def __init__(self, embargo_days: int = 0):
        self.embargo_days = embargo_days

    def generate(self, trades: pd.DataFrame) -> Iterable[SplitWindow]:
        raise NotImplementedError

    @staticmethod
    def _apply_embargo(df: pd.DataFrame, end_time: pd.Timestamp, days: int) -> pd.DataFrame:
        if days <= 0:
            return df
        embargo_end = end_time + timedelta(days=days)
        return df[df["timestamp"] >= embargo_end]


class WalkForwardSplitter(BaseSplitter):
    """Walk-forward splitter with fixed windows."""

    def __init__(self, train_days: int, val_days: int, test_days: int, embargo_days: int = 0):
        super().__init__(embargo_days=embargo_days)
        self.train_days = train_days
        self.val_days = val_days
        self.test_days = test_days

    def generate(self, trades: pd.DataFrame) -> Iterable[SplitWindow]:
        if trades.empty:
            return []
        df = trades.sort_values("timestamp").reset_index(drop=True)
        start = df["timestamp"].min()
        end = df["timestamp"].max()

        windows: List[SplitWindow] = []
        cursor = start
        idx = 0
        while True:
            train_end = cursor + timedelta(days=self.train_days)
            val_end = train_end + timedelta(days=self.val_days)
            test_end = val_end + timedelta(days=self.test_days)

            if test_end > end:
                break

            train_df = df[(df["timestamp"] >= cursor) & (df["timestamp"] < train_end)]
            val_df = df[(df["timestamp"] >= train_end) & (df["timestamp"] < val_end)]
            test_df = df[(df["timestamp"] >= val_end) & (df["timestamp"] < test_end)]

            if self.embargo_days > 0:
                val_df = self._apply_embargo(val_df, train_end, self.embargo_days)
                test_df = self._apply_embargo(test_df, val_end, self.embargo_days)

            windows.append(
                SplitWindow(name=f"split_{idx}", train=train_df, val=val_df, test=test_df)
            )
            cursor = cursor + timedelta(days=self.test_days)
            idx += 1
        return windows


class ExpandingSplitter(BaseSplitter):
    """Expanding window splitter."""

    def __init__(self, train_days: int, val_days: int, test_days: int, embargo_days: int = 0):
        super().__init__(embargo_days=embargo_days)
        self.train_days = train_days
        self.val_days = val_days
        self.test_days = test_days

    def generate(self, trades: pd.DataFrame) -> Iterable[SplitWindow]:
        if trades.empty:
            return []
        df = trades.sort_values("timestamp").reset_index(drop=True)
        start = df["timestamp"].min()
        end = df["timestamp"].max()

        windows: List[SplitWindow] = []
        cursor = start
        idx = 0
        while True:
            train_end = cursor + timedelta(days=self.train_days)
            val_end = train_end + timedelta(days=self.val_days)
            test_end = val_end + timedelta(days=self.test_days)

            if test_end > end:
                break

            train_df = df[df["timestamp"] < train_end]
            val_df = df[(df["timestamp"] >= train_end) & (df["timestamp"] < val_end)]
            test_df = df[(df["timestamp"] >= val_end) & (df["timestamp"] < test_end)]

            if self.embargo_days > 0:
                val_df = self._apply_embargo(val_df, train_end, self.embargo_days)
                test_df = self._apply_embargo(test_df, val_end, self.embargo_days)

            windows.append(
                SplitWindow(name=f"split_{idx}", train=train_df, val=val_df, test=test_df)
            )
            cursor = cursor + timedelta(days=self.test_days)
            idx += 1
        return windows


class HoldoutSplitter(BaseSplitter):
    """Single holdout split."""

    def __init__(self, train_days: int, val_days: int, test_days: int, embargo_days: int = 0):
        super().__init__(embargo_days=embargo_days)
        self.train_days = train_days
        self.val_days = val_days
        self.test_days = test_days

    def generate(self, trades: pd.DataFrame) -> Iterable[SplitWindow]:
        if trades.empty:
            return []
        df = trades.sort_values("timestamp").reset_index(drop=True)
        start = df["timestamp"].min()
        train_end = start + timedelta(days=self.train_days)
        val_end = train_end + timedelta(days=self.val_days)
        test_end = val_end + timedelta(days=self.test_days)

        train_df = df[(df["timestamp"] >= start) & (df["timestamp"] < train_end)]
        val_df = df[(df["timestamp"] >= train_end) & (df["timestamp"] < val_end)]
        test_df = df[(df["timestamp"] >= val_end) & (df["timestamp"] < test_end)]

        if self.embargo_days > 0:
            val_df = self._apply_embargo(val_df, train_end, self.embargo_days)
            test_df = self._apply_embargo(test_df, val_end, self.embargo_days)

        return [SplitWindow(name="split_0", train=train_df, val=val_df, test=test_df)]


def build_splitter(split_type: str, train_days: int, val_days: int, test_days: int, embargo_days: int) -> BaseSplitter:
    split_type = split_type.lower()
    if split_type == "walk_forward":
        return WalkForwardSplitter(train_days, val_days, test_days, embargo_days)
    if split_type == "expanding":
        return ExpandingSplitter(train_days, val_days, test_days, embargo_days)
    if split_type == "holdout":
        return HoldoutSplitter(train_days, val_days, test_days, embargo_days)
    raise DataValidationError(f"Unknown split type: {split_type}")
