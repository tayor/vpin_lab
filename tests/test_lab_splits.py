#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from datetime import datetime, timedelta

import pandas as pd

from vpin_lab.lab.splits import WalkForwardSplitter, ExpandingSplitter, HoldoutSplitter


def _sample_df() -> pd.DataFrame:
    start = datetime(2024, 1, 1)
    timestamps = [start + timedelta(hours=i) for i in range(200)]
    return pd.DataFrame({"timestamp": timestamps, "price": [1.0] * 200, "quantity": [1.0] * 200})


def test_walk_forward_splitter():
    df = _sample_df()
    splitter = WalkForwardSplitter(train_days=2, val_days=1, test_days=1)
    splits = list(splitter.generate(df))
    assert splits
    assert splits[0].train is not None


def test_expanding_splitter():
    df = _sample_df()
    splitter = ExpandingSplitter(train_days=2, val_days=1, test_days=1)
    splits = list(splitter.generate(df))
    assert splits


def test_holdout_splitter():
    df = _sample_df()
    splitter = HoldoutSplitter(train_days=2, val_days=1, test_days=1)
    splits = splitter.generate(df)
    assert len(splits) == 1
