#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regression tests for pipeline exception typing and chaining."""

import pytest

from vpin_lab.config import VPINConfig
from vpin_lab.data_sources.base_connector import BaseDataConnector
from vpin_lab.exceptions import DataSourceError, PipelineError
from vpin_lab.pipeline import VPINPipeline


class _FailingConnector(BaseDataConnector):
    def connect(self):
        return True

    def fetch_trades(self, symbol, start_date, end_date, **kwargs):
        raise DataSourceError("boom")

    def get_available_symbols(self):
        return []

    def validate_symbol(self, symbol):
        return True


def test_pipeline_preserves_underlying_exception_context():
    pipeline = VPINPipeline(
        config=VPINConfig(bucket_volume_size=10.0, window_length=2),
        data_connector=_FailingConnector(),
    )

    with pytest.raises(PipelineError) as exc_info:
        pipeline.run("BTCUSDT")

    assert isinstance(exc_info.value.__cause__, DataSourceError)
    assert "Data loading failed" in str(exc_info.value)
