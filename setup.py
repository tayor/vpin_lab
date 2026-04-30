#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Setup script for VPIN Lab
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (
    (this_directory / "README.md").read_text()
    if (this_directory / "README.md").exists()
    else ""
)

requirements = [
    "ccxt>=4.0.0",
    "numpy>=1.21.0",
    "pandas>=1.3.0",
    "pydantic>=1.10.0",
    "PyYAML>=6.0",
    "scipy>=1.7.0",
    "matplotlib>=3.5.0",
]

setup(
    name="vpin_lab",
    version="0.1.0",
    author="Tayor",
    author_email="m@tayor.net",
    license="MIT",
    description="Standalone CCXT-backed VPIN research lab and analysis toolkit",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/tayor/vpin_lab",
    packages=find_packages(exclude=("tests", "tests.*", "examples", "examples.*")),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Financial and Insurance Industry",
        "Intended Audience :: Science/Research",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Office/Business :: Financial",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-mock>=3.6.0",
            "pytest-cov>=4.0.0",
            "pytest-asyncio>=0.23.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
            "ruff>=0.6.0",
            "build>=1.2.0",
        ],
        "docs": [
            "sphinx>=4.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
        "parquet": [
            "pyarrow>=12.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "vpin-analyze=vpin_lab.cli:main",
            "vpin-lab=vpin_lab.lab.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "vpin_lab.lab.tracking": ["schema.sql"],
        "vpin_lab.lab.templates": ["*.yaml"],
    },
    zip_safe=False,
    keywords="vpin, trading, market microstructure, informed trading, volume, finance, cryptocurrency",
    project_urls={
        "Bug Reports": "https://github.com/tayor/vpin_lab/issues",
        "Source": "https://github.com/tayor/vpin_lab",
        "Documentation": "https://github.com/tayor/vpin_lab#readme",
    },
)
