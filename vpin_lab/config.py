#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration management for VPIN Lab

This module provides configuration classes and default settings for VPIN analysis.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Dict, Any, Union, List
from pathlib import Path


@dataclass
class VPINConfig:
    """
    Configuration class for VPIN analysis parameters.

    This class contains all configurable parameters for VPIN calculation,
    data processing, and analysis.
    """

    # === VPIN Calculation Parameters ===
    bucket_volume_size: float = 1000.0  # Volume per bucket
    window_length: int = 50  # Number of buckets for rolling VPIN calculation
    vpin_method: str = "actual_volume"  # VPIN calculation method

    # === Data Source Configuration ===
    data_source_type: str = "ccxt"

    # CCXT settings
    ccxt_exchange_id: str = "binance"  # Exchange identifier
    ccxt_api_key: Optional[str] = None
    ccxt_secret: Optional[str] = None
    ccxt_password: Optional[str] = None  # For some exchanges
    ccxt_sandbox: bool = False
    ccxt_rate_limit: bool = True
    ccxt_enable_rate_limit: bool = True

    # === Trade Classification Configuration ===
    classifier_type: str = "tick_rule"  # "tick_rule", "bvc", "direct_side"

    # BVC-specific settings
    bvc_volatility_estimator: str = "ewma"  # "ewma", "rolling_std"
    bvc_volatility_decay: float = 0.94
    bvc_volatility_window: int = 50

    # === Data Preprocessing Configuration ===
    preprocess_remove_duplicates: bool = True
    preprocess_sort_by_timestamp: bool = True
    preprocess_handle_missing: str = "drop"  # "drop", "ffill", "error"
    preprocess_timezone: str = "UTC"

    # === Bucketing Configuration ===
    bucketing_method: str = "volume_synchronized"  # Currently only this method
    bucketing_handle_partial_buckets: str = "include"  # "include", "drop", "pad"
    bucketing_split_oversized_trades: bool = False

    # === Volatility Estimation Configuration ===
    volatility_estimator_type: str = "ewma"  # "ewma", "rolling_std"
    volatility_decay: float = 0.94  # For EWMA
    volatility_window: int = 50  # For rolling std
    volatility_value_type: str = "log"  # "pnl", "simple", "log"

    # === Logging Configuration ===
    log_level: str = "INFO"
    log_file: Optional[str] = None
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # === Output Configuration ===
    output_dir: str = "./output"

    def __post_init__(self):
        """Validate configuration after initialization."""
        self._validate_config()
        self._setup_logging()

    def _validate_config(self):
        """Validate configuration parameters."""
        # Validate bucket volume size
        if self.bucket_volume_size <= 0:
            raise ValueError("bucket_volume_size must be positive")

        # Validate window length
        if self.window_length <= 0:
            raise ValueError("window_length must be positive")

        # Validate VPIN method
        valid_vpin_methods = ["actual_volume", "target_volume", "prado_original"]
        if self.vpin_method not in valid_vpin_methods:
            raise ValueError(f"vpin_method must be one of {valid_vpin_methods}")

        # Validate data source type
        valid_sources = ["ccxt"]
        if self.data_source_type not in valid_sources:
            raise ValueError(f"data_source_type must be one of {valid_sources}")

        # Validate classifier type
        valid_classifiers = ["tick_rule", "bvc", "direct_side"]
        if self.classifier_type not in valid_classifiers:
            raise ValueError(f"classifier_type must be one of {valid_classifiers}")

        # Validate volatility parameters
        if self.volatility_estimator_type == "ewma":
            if not 0 < self.volatility_decay < 1:
                raise ValueError(
                    "volatility_decay must be between 0 and 1 (exclusive) for EWMA"
                )
        if self.bvc_volatility_estimator == "ewma":
            if not 0 < self.bvc_volatility_decay < 1:
                raise ValueError(
                    "bvc_volatility_decay must be between 0 and 1 (exclusive) for EWMA"
                )

        if self.volatility_window <= 0:
            raise ValueError("volatility_window must be positive")

        # Validate log level
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if self.log_level not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")

    def _setup_logging(self, force: bool = False):
        """Setup logging configuration."""
        handlers: List[logging.Handler] = []
        handlers.append(logging.StreamHandler())

        if self.log_file:
            file_handler: logging.Handler = logging.FileHandler(self.log_file)
            handlers.append(file_handler)

        logging.basicConfig(
            level=getattr(logging, self.log_level),
            format=self.log_format,
            handlers=handlers,
            force=force,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "VPINConfig":
        """Create configuration from dictionary."""
        return cls(**config_dict)

    def update(self, refresh_logging: bool = False, **kwargs):
        """Update configuration parameters."""
        unknown_keys = [key for key in kwargs if not hasattr(self, key)]
        if unknown_keys:
            unknown_list = ", ".join(sorted(unknown_keys))
            raise ValueError(f"Unknown configuration parameter(s): {unknown_list}")

        original_values = {
            field_name: getattr(self, field_name)
            for field_name in self.__dataclass_fields__.keys()
        }

        for key, value in kwargs.items():
            setattr(self, key, value)

        try:
            # Re-validate after update
            self._validate_config()
            if refresh_logging:
                self._setup_logging(force=True)
        except Exception:
            for field_name, original_value in original_values.items():
                setattr(self, field_name, original_value)
            raise


def get_default_config() -> VPINConfig:
    """
    Get default VPIN configuration.

    Returns:
        VPINConfig: Default configuration instance
    """
    return VPINConfig()


def load_config_from_file(file_path: Union[str, Path]) -> VPINConfig:
    """
    Load configuration from file.

    Args:
        file_path: Path to configuration file (JSON or YAML)

    Returns:
        VPINConfig: Configuration instance

    Raises:
        FileNotFoundError: If configuration file doesn't exist
        ValueError: If configuration file format is invalid
    """
    import json

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")

    with open(file_path, "r") as f:
        if file_path.suffix.lower() == ".json":
            config_dict = json.load(f)
        elif file_path.suffix.lower() in [".yml", ".yaml"]:
            try:
                import yaml

                config_dict = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML is required to load YAML configuration files")
        else:
            raise ValueError(
                f"Unsupported configuration file format: {file_path.suffix}"
            )

    return VPINConfig.from_dict(config_dict)


def save_config_to_file(config: VPINConfig, file_path: Union[str, Path]):
    """
    Save configuration to file.

    Args:
        config: Configuration instance to save
        file_path: Path to save configuration file
    """
    import json

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w") as f:
        if file_path.suffix.lower() == ".json":
            json.dump(config.to_dict(), f, indent=2)
        elif file_path.suffix.lower() in [".yml", ".yaml"]:
            try:
                import yaml

                yaml.dump(config.to_dict(), f, default_flow_style=False)
            except ImportError:
                raise ImportError("PyYAML is required to save YAML configuration files")
        else:
            raise ValueError(
                f"Unsupported configuration file format: {file_path.suffix}"
            )
