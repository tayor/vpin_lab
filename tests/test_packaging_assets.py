#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime asset availability tests for packaged installs."""

import importlib.resources
from pathlib import Path


def test_lab_template_asset_is_packaged():
    content = (
        importlib.resources.files("vpin_lab.lab.templates")
        .joinpath("baseline_tick_rule.yaml")
        .read_text(encoding="utf-8")
    )
    assert "start_date" in content
    assert '"2024-01-01"' in content


def test_tracking_schema_asset_is_packaged():
    content = (
        importlib.resources.files("vpin_lab.lab.tracking")
        .joinpath("schema.sql")
        .read_text(encoding="utf-8")
    )
    assert "CREATE TABLE IF NOT EXISTS runs" in content


def test_repository_license_file_present():
    assert Path("LICENSE").exists()
