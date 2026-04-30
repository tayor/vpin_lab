#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI validation error handling tests for vpin-lab."""

from vpin_lab.lab import cli as lab_cli


def test_lab_run_returns_nonzero_for_malformed_yaml(tmp_path):
    config_path = tmp_path / "bad.yaml"
    config_path.write_text("data: [unterminated")

    exit_code = lab_cli.main(["run", "--config", str(config_path)])
    assert exit_code != 0


def test_lab_run_returns_nonzero_for_missing_required_fields(tmp_path):
    config_path = tmp_path / "incomplete.yaml"
    config_path.write_text("experiment: {}\n")

    exit_code = lab_cli.main(["run", "--config", str(config_path)])
    assert exit_code != 0
