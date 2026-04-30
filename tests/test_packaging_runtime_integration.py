#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Packaging/runtime integration smoke tests (wheel install)."""

import importlib.util
import subprocess
import sys

import pytest


@pytest.mark.integration
def test_wheel_contains_runtime_assets(tmp_path):
    if importlib.util.find_spec("build.__main__") is None:
        pytest.skip("python-build CLI module is not installed")

    dist_dir = tmp_path / "dist"
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_dir)],
        check=True,
    )

    wheels = list(dist_dir.glob("*.whl"))
    assert wheels, "Expected a wheel artifact"
    wheel_path = wheels[0]

    venv_dir = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    python_bin = venv_dir / "bin" / "python"
    pip_bin = venv_dir / "bin" / "pip"
    vpin_lab_bin = venv_dir / "bin" / "vpin-lab"

    subprocess.run([str(pip_bin), "install", str(wheel_path)], check=True)

    generated_config = tmp_path / "generated.yaml"
    subprocess.run(
        [str(vpin_lab_bin), "init", "--output", str(generated_config)],
        check=True,
    )
    assert generated_config.exists()

    tracking_db = tmp_path / "tracking.db"
    subprocess.run(
        [
            str(python_bin),
            "-c",
            (
                "from vpin_lab.lab.tracking.store import TrackingStore;"
                f"store = TrackingStore(r'{tracking_db}');"
                "store.close()"
            ),
        ],
        check=True,
    )
    assert tracking_db.exists()
