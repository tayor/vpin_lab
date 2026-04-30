#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Custom exceptions for VPIN Lab

This module defines custom exception classes for better error handling
and debugging throughout the VPIN analysis pipeline.
"""

from __future__ import annotations

from functools import wraps
import numbers


class VPINError(Exception):
    """Base exception class for VPIN Lab."""

    def __init__(self, message: str, details: str | None = None):
        """
        Initialize VPIN error.

        Args:
            message: Error message
            details: Additional error details
        """
        self.message = message
        self.details = details
        super().__init__(self.message)

    def __str__(self):
        if self.details:
            return f"{self.message}\nDetails: {self.details}"
        return self.message


class ConfigError(VPINError):
    """Exception raised for configuration-related errors."""

    pass


class DataError(VPINError):
    """Exception raised for data-related errors."""

    pass


class DataSourceError(DataError):
    """Exception raised for data source connection/loading errors."""

    pass


class DataValidationError(DataError):
    """Exception raised for data validation errors."""

    pass


class PreprocessingError(DataError):
    """Exception raised during data preprocessing."""

    pass


class CalculationError(VPINError):
    """Exception raised during VPIN calculation."""

    pass


class ClassificationError(CalculationError):
    """Exception raised during trade classification."""

    pass


class BucketingError(CalculationError):
    """Exception raised during volume bucketing."""

    pass


class VolatilityError(CalculationError):
    """Exception raised during volatility estimation."""

    pass


class AnalysisError(VPINError):
    """Exception raised during analysis operations."""

    pass


class PlottingError(AnalysisError):
    """Exception raised during plotting operations."""

    pass


class PipelineError(VPINError):
    """Exception raised during pipeline execution."""

    pass


# Utility functions for error handling
def handle_data_error(func):
    """
    Decorator to handle data-related errors gracefully.

    Args:
        func: Function to wrap

    Returns:
        Wrapped function that catches and re-raises data errors
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except VPINError:
            raise
        except (FileNotFoundError, IOError) as e:
            raise DataSourceError(f"Data source error in {func.__name__}", str(e))
        except (ValueError, TypeError) as e:
            raise DataValidationError(
                f"Data validation error in {func.__name__}", str(e)
            )
        except Exception as e:
            raise DataError(f"Unexpected data error in {func.__name__}", str(e))

    return wrapper


def handle_calculation_error(func):
    """
    Decorator to handle calculation-related errors gracefully.

    Args:
        func: Function to wrap

    Returns:
        Wrapped function that catches and re-raises calculation errors
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except VPINError:
            raise
        except (ZeroDivisionError, ArithmeticError) as e:
            raise CalculationError(f"Arithmetic error in {func.__name__}", str(e))
        except (ValueError, TypeError) as e:
            raise CalculationError(f"Value error in {func.__name__}", str(e))
        except Exception as e:
            raise CalculationError(
                f"Unexpected calculation error in {func.__name__}", str(e)
            )

    return wrapper


def _is_real_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def validate_positive_number(value, name: str):
    """
    Validate that a value is a positive number.

    Args:
        value: Value to validate
        name: Name of the parameter for error messages

    Raises:
        DataValidationError: If value is not a positive number
    """
    if not _is_real_number(value):
        raise DataValidationError(f"{name} must be a number, got {type(value)}")

    if value <= 0:
        raise DataValidationError(f"{name} must be positive, got {value}")


def validate_non_negative_number(value, name: str):
    """
    Validate that a value is a non-negative number.

    Args:
        value: Value to validate
        name: Name of the parameter for error messages

    Raises:
        DataValidationError: If value is not a non-negative number
    """
    if not _is_real_number(value):
        raise DataValidationError(f"{name} must be a number, got {type(value)}")

    if value < 0:
        raise DataValidationError(f"{name} must be non-negative, got {value}")


def validate_probability(value, name: str):
    """
    Validate that a value is a valid probability (between 0 and 1).

    Args:
        value: Value to validate
        name: Name of the parameter for error messages

    Raises:
        DataValidationError: If value is not a valid probability
    """
    if not _is_real_number(value):
        raise DataValidationError(f"{name} must be a number, got {type(value)}")

    if not 0 <= value <= 1:
        raise DataValidationError(f"{name} must be between 0 and 1, got {value}")


def validate_dataframe_columns(df, required_columns: list, name: str = "DataFrame"):
    """
    Validate that a DataFrame has required columns.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        name: Name of the DataFrame for error messages

    Raises:
        DataValidationError: If DataFrame is missing required columns
    """
    if df is None:
        raise DataValidationError(f"{name} cannot be None")

    missing_columns = set(required_columns) - set(df.columns)
    if missing_columns:
        raise DataValidationError(
            f"{name} is missing required columns: {missing_columns}"
        )


def validate_non_empty_dataframe(df, name: str = "DataFrame"):
    """
    Validate that a DataFrame is not empty.

    Args:
        df: DataFrame to validate
        name: Name of the DataFrame for error messages

    Raises:
        DataValidationError: If DataFrame is empty
    """
    if df is None:
        raise DataValidationError(f"{name} cannot be None")

    if df.empty:
        raise DataValidationError(f"{name} cannot be empty")
