#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for pydantic compatibility shims."""

from __future__ import annotations

import pytest

from vpin_lab.utils.pydantic_compat import (
    BaseModel,
    Field,
    PYDANTIC_V2,
    field_validator,
    model_validator,
    root_validator,
)


def test_field_validator_before_mode_strips_and_normalizes():
    """Before-mode field validation should run on raw input."""

    class TrimmedModel(BaseModel):
        value: str = Field(...)

        @field_validator("value", mode="before")
        @classmethod
        def strip_value(cls, raw):
            return raw.strip()

    model = TrimmedModel(value="  hello  ")
    assert model.value == "hello"


def test_model_validator_after_mode_enforces_relation():
    """Model-level validation should enforce cross-field constraints."""

    if PYDANTIC_V2:

        class RangeModel(BaseModel):
            start: int
            end: int

            @model_validator(mode="after")
            def check_order(self):
                if self.end < self.start:
                    raise ValueError("end must be >= start")
                return self

    else:

        class RangeModel(BaseModel):
            start: int
            end: int

            @model_validator(mode="after")
            def check_order(cls, values):
                if values["end"] < values["start"]:
                    raise ValueError("end must be >= start")
                return values

    assert RangeModel(start=2, end=5).end == 5

    with pytest.raises(ValueError):
        RangeModel(start=5, end=1)


def test_compatibility_exports_root_validator_callable():
    """Compatibility module must expose root_validator for model-side validation."""
    assert callable(root_validator)
