#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VPIN analysis pipeline for VPIN Lab

This module provides the main pipeline class that orchestrates the complete
VPIN analysis workflow from data loading to final results.
"""

import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any
import logging

from .config import VPINConfig
from .data_sources.base_connector import BaseDataConnector
from .data_sources.models import AnalysisResult
from .core.preprocessor import DataPreprocessor
from .core.trade_classifier.base_classifier import BaseTradeClassifier
from .core.trade_classifier.tick_rule import TickRuleClassifier
from .core.trade_classifier.bulk_volume_classification import BVCClassifier
from .core.trade_classifier.direct_side import DirectSideClassifier
from .core.bucketing import VolumeBucketer
from .core.vpin_calculator import VPINCalculator
from .core.volatility import EWMAVolatility, RollingStdVolatility
from .exceptions import (
    BucketingError,
    CalculationError,
    ClassificationError,
    ConfigError,
    DataSourceError,
    DataValidationError,
    PipelineError,
    PreprocessingError,
)
from .utils.timestamps import normalize_datetime


class VPINPipeline:
    """
    Main VPIN analysis pipeline.

    This class orchestrates the complete VPIN analysis workflow:
    1. Data loading from various sources
    2. Data preprocessing and validation
    3. Trade classification (buy/sell volume determination)
    4. Volume bucketing
    5. VPIN calculation
    6. Results analysis and output
    """

    def __init__(
        self,
        config: Optional[VPINConfig] = None,
        data_connector: Optional[BaseDataConnector] = None,
        trade_classifier: Optional[BaseTradeClassifier] = None,
        **kwargs,
    ):
        """
        Initialize VPIN pipeline.

        Args:
            config: VPIN configuration object
            data_connector: Data connector for loading trading data
            trade_classifier: Trade classifier for buy/sell volume determination
            **kwargs: Additional configuration parameters
        """
        self.logger = logging.getLogger(self.__class__.__name__)

        # Initialize configuration
        self.config = config or VPINConfig()

        # Update config with any provided kwargs
        if kwargs:
            self.config.update(**kwargs)

        # Initialize components
        self.data_connector = data_connector
        self.trade_classifier = trade_classifier
        self._explicit_trade_classifier = trade_classifier is not None
        self._active_trade_classifier = trade_classifier

        # Initialize processing components
        self._initialize_components()

        # Pipeline state
        self.raw_data = None
        self.processed_data = None
        self.classified_data = None
        self.buckets = None
        self.vpin_results = None
        self.analysis_result = None

        self.logger.info("Initialized VPIN pipeline")

    def _initialize_components(self):
        """Initialize processing components based on configuration."""
        # Initialize preprocessor
        self.preprocessor = DataPreprocessor(
            remove_duplicates=self.config.preprocess_remove_duplicates,
            sort_by_timestamp=self.config.preprocess_sort_by_timestamp,
            handle_missing=self.config.preprocess_handle_missing,
            timezone=self.config.preprocess_timezone,
        )

        # Initialize trade classifier if not provided
        if self.trade_classifier is None:
            self.trade_classifier = self._create_trade_classifier()

        # Initialize bucketer
        self.bucketer = VolumeBucketer(
            bucket_volume_size=self.config.bucket_volume_size,
            handle_partial_buckets=self.config.bucketing_handle_partial_buckets,
            split_oversized_trades=self.config.bucketing_split_oversized_trades,
        )

        # Initialize VPIN calculator
        self.vpin_calculator = VPINCalculator(
            window_length=self.config.window_length,
            bucket_volume_size=self.config.bucket_volume_size,
            calculate_cdf=True,
            vpin_method=self.config.vpin_method,
        )

    def _create_trade_classifier(self) -> BaseTradeClassifier:
        """Create trade classifier based on configuration."""
        classifier_type = self.config.classifier_type.lower()

        if classifier_type == "tick_rule":
            return TickRuleClassifier()

        elif classifier_type == "bvc":
            # Create volatility estimator for BVC
            if self.config.bvc_volatility_estimator == "ewma":
                vol_estimator = EWMAVolatility(
                    decay=self.config.bvc_volatility_decay,
                    value_type=self.config.volatility_value_type,
                )
            else:  # rolling_std
                vol_estimator = RollingStdVolatility(
                    window=self.config.bvc_volatility_window,
                    value_type=self.config.volatility_value_type,
                )

            return BVCClassifier(volatility_estimator=vol_estimator)

        elif classifier_type == "direct_side":
            return DirectSideClassifier()

        else:
            raise ConfigError(f"Unknown classifier type: {classifier_type}")

    def _has_side_information(self, df: pd.DataFrame) -> bool:
        """Check if DataFrame contains usable side information."""
        if "side" in df.columns:
            side_values = df["side"].astype(str).str.strip().str.lower()
            if side_values.isin(["buy", "sell"]).any():
                return True
        if "is_buyer_maker" in df.columns:
            if df["is_buyer_maker"].notna().any():
                return True
        return False

    def run(
        self,
        symbol: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        **kwargs,
    ) -> AnalysisResult:
        """
        Run the complete VPIN analysis pipeline.

        Args:
            symbol: Trading symbol to analyze
            start_date: Start date for analysis (optional)
            end_date: End date for analysis (optional)
            **kwargs: Additional parameters for data loading

        Returns:
            AnalysisResult: Complete analysis results

        Raises:
            PipelineError: If pipeline execution fails
        """
        try:
            self.logger.info(f"Starting VPIN analysis for {symbol}")
            normalized_start = self._normalize_filter_date(start_date)
            normalized_end = self._normalize_filter_date(end_date)

            if (
                normalized_start is not None
                and normalized_end is not None
                and normalized_start > normalized_end
            ):
                raise PipelineError("start_date must be earlier than or equal to end_date")

            # Step 1: Load data
            self.logger.info("Step 1: Loading data")
            self._load_data(symbol, normalized_start, normalized_end, **kwargs)

            # Step 2: Preprocess data
            self.logger.info("Step 2: Preprocessing data")
            self._preprocess_data()

            # Step 3: Classify trades
            self.logger.info("Step 3: Classifying trades")
            self._classify_trades()

            # Step 4: Create volume buckets
            self.logger.info("Step 4: Creating volume buckets")
            self._create_buckets()

            # Step 5: Calculate VPIN
            self.logger.info("Step 5: Calculating VPIN")
            self._calculate_vpin()

            # Step 6: Create analysis result
            self.logger.info("Step 6: Finalizing results")
            self._create_analysis_result(symbol, normalized_start, normalized_end)

            self.logger.info("VPIN analysis completed successfully")
            return self.analysis_result

        except PipelineError:
            raise
        except (
            ConfigError,
            DataSourceError,
            DataValidationError,
            PreprocessingError,
            ClassificationError,
            BucketingError,
            CalculationError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            raise PipelineError(f"Pipeline execution failed: {str(exc)}") from exc

    def run_from_dataframe(
        self,
        trades_df: pd.DataFrame,
        symbol: str = "",
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> AnalysisResult:
        """
        Run the VPIN analysis pipeline from a provided DataFrame.

        Args:
            trades_df: DataFrame with trade data
            symbol: Trading symbol to associate with the analysis
            start_date: Optional start date filter
            end_date: Optional end date filter

        Returns:
            AnalysisResult: Complete analysis results

        Raises:
            PipelineError: If pipeline execution fails
        """
        try:
            if trades_df is None or trades_df.empty:
                raise PipelineError("No trade data provided for analysis")

            self.logger.info(f"Starting VPIN analysis from DataFrame for {symbol}")

            self.raw_data = trades_df.copy()

            self.logger.info("Step 2: Preprocessing data")
            self._preprocess_data()

            normalized_start = self._normalize_filter_date(start_date)
            normalized_end = self._normalize_filter_date(end_date)

            if (
                normalized_start is not None
                and normalized_end is not None
                and normalized_start > normalized_end
            ):
                raise PipelineError("start_date must be earlier than or equal to end_date")

            if normalized_start is not None or normalized_end is not None:
                self.processed_data = self._filter_by_date(
                    self.processed_data, normalized_start, normalized_end
                )

                if self.processed_data.empty:
                    raise PipelineError("No data remaining after date filtering")
                start_date = normalized_start
                end_date = normalized_end

            self.logger.info("Step 3: Classifying trades")
            self._classify_trades()

            self.logger.info("Step 4: Creating volume buckets")
            self._create_buckets()

            self.logger.info("Step 5: Calculating VPIN")
            self._calculate_vpin()

            self.logger.info("Step 6: Finalizing results")
            self._create_analysis_result(symbol, start_date, end_date)

            self.logger.info("VPIN analysis completed successfully")
            return self.analysis_result

        except PipelineError:
            raise
        except (
            ConfigError,
            DataValidationError,
            PreprocessingError,
            ClassificationError,
            BucketingError,
            CalculationError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            raise PipelineError(f"Pipeline execution failed: {str(exc)}") from exc

    def _load_data(
        self,
        symbol: str,
        start_date: Optional[datetime],
        end_date: Optional[datetime],
        **kwargs,
    ):
        """Load trading data."""
        if self.data_connector is None:
            raise PipelineError("No data connector provided")

        try:
            self.raw_data = self.data_connector.fetch_trades(
                symbol=symbol, start_date=start_date, end_date=end_date, **kwargs
            )

            if self.raw_data.empty:
                raise PipelineError("No data loaded from data connector")

            self.logger.info(f"Loaded {len(self.raw_data)} trades")

        except (DataSourceError, DataValidationError, ValueError, TypeError) as exc:
            raise PipelineError(f"Data loading failed: {str(exc)}") from exc

    @staticmethod
    def _normalize_filter_date(
        filter_date: Optional[datetime],
    ) -> Optional[pd.Timestamp]:
        return normalize_datetime(filter_date)

    @staticmethod
    def _filter_by_date(
        df: pd.DataFrame, start_date: Optional[datetime], end_date: Optional[datetime]
    ) -> pd.DataFrame:
        if start_date:
            df = df[df["timestamp"] >= start_date]
        if end_date:
            df = df[df["timestamp"] <= end_date]
        return df

    def _preprocess_data(self):
        """Preprocess the loaded data."""
        try:
            self.processed_data = self.preprocessor.preprocess(self.raw_data)

            if self.processed_data.empty:
                raise PipelineError("No data remaining after preprocessing")

            self.logger.info(f"Preprocessed to {len(self.processed_data)} trades")

        except (PreprocessingError, DataValidationError, ValueError, TypeError) as exc:
            raise PipelineError(f"Data preprocessing failed: {str(exc)}") from exc

    def _classify_trades(self):
        """Classify trades into buy/sell volumes."""
        try:
            if self.trade_classifier is None:
                raise PipelineError("Trade classifier is not initialized")

            # Reset configured classifier state between independent pipeline runs.
            self.trade_classifier.reset()
            classifier_for_run = self.trade_classifier

            if (
                not self._explicit_trade_classifier
                and self.config.classifier_type.lower() == "tick_rule"
                and self._has_side_information(self.processed_data)
            ):
                classifier_for_run = DirectSideClassifier()
                self.logger.info(
                    "Side information detected; using DirectSideClassifier for this run"
                )

            self.classified_data = classifier_for_run.classify(self.processed_data)
            self._active_trade_classifier = classifier_for_run

            # Validate classification results
            if (
                "buy_volume" not in self.classified_data.columns
                or "sell_volume" not in self.classified_data.columns
            ):
                raise PipelineError(
                    "Trade classification did not produce buy_volume and sell_volume columns"
                )

            stats = classifier_for_run.get_classification_stats(self.classified_data)
            self.logger.info(
                f"Classified trades: buy_ratio={stats['buy_volume_ratio']:.3f}"
            )

        except (ClassificationError, DataValidationError, ValueError, TypeError) as exc:
            raise PipelineError(f"Trade classification failed: {str(exc)}") from exc

    def _create_buckets(self):
        """Create volume-synchronized buckets."""
        try:
            self.buckets = self.bucketer.create_buckets(self.classified_data)

            if not self.buckets:
                raise PipelineError("No volume buckets created")

            self.logger.info(f"Created {len(self.buckets)} volume buckets")

        except (BucketingError, DataValidationError, ValueError, TypeError) as exc:
            raise PipelineError(f"Volume bucketing failed: {str(exc)}") from exc

    def _calculate_vpin(self):
        """Calculate VPIN values."""
        try:
            self.vpin_results = self.vpin_calculator.calculate_vpin(self.buckets)

            if not self.vpin_results:
                self.logger.warning("No VPIN values calculated (insufficient buckets)")
                return

            stats = self.vpin_calculator.get_vpin_statistics(self.vpin_results)
            self.logger.info(
                f"Calculated {len(self.vpin_results)} VPIN values (mean: {stats['mean']:.4f})"
            )

        except (CalculationError, ValueError, TypeError) as exc:
            raise PipelineError(f"VPIN calculation failed: {str(exc)}") from exc

    def _create_analysis_result(
        self, symbol: str, start_date: Optional[datetime], end_date: Optional[datetime]
    ):
        """Create the final analysis result."""
        try:
            # Determine actual time range from data
            actual_start = self.processed_data["timestamp"].min()
            actual_end = self.processed_data["timestamp"].max()
            start_time = start_date or actual_start
            end_time = end_date or actual_end

            # Normalize Timestamp objects for model validation
            if hasattr(start_time, "to_pydatetime"):
                start_time = start_time.to_pydatetime()
            if hasattr(end_time, "to_pydatetime"):
                end_time = end_time.to_pydatetime()

            self.analysis_result = AnalysisResult(
                symbol=symbol,
                start_time=start_time,
                end_time=end_time,
                total_trades=len(self.processed_data),
                total_buckets=len(self.buckets),
                bucket_volume_size=self.config.bucket_volume_size,
                window_length=self.config.window_length,
                vpin_values=self.vpin_results,
            )

        except (ValueError, TypeError, KeyError) as exc:
            raise PipelineError(
                f"Failed to create analysis result: {str(exc)}"
            ) from exc

    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get VPIN results as a DataFrame.

        Returns:
            pd.DataFrame: DataFrame with VPIN results
        """
        if self.vpin_results is None:
            raise PipelineError("No VPIN results available. Run the pipeline first.")

        return self.vpin_calculator.vpin_to_dataframe(self.vpin_results)

    def get_buckets_dataframe(self) -> pd.DataFrame:
        """
        Get volume buckets as a DataFrame.

        Returns:
            pd.DataFrame: DataFrame with bucket data
        """
        if self.buckets is None:
            raise PipelineError("No buckets available. Run the pipeline first.")

        return self.bucketer.buckets_to_dataframe(self.buckets)

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """
        Get comprehensive pipeline statistics.

        Returns:
            Dict[str, Any]: Pipeline statistics
        """
        stats = {
            "config": self.config.to_dict(),
            "data_connector": type(self.data_connector).__name__
            if self.data_connector
            else None,
            "trade_classifier": type(self._active_trade_classifier).__name__
            if self._active_trade_classifier
            else None,
        }

        if self.raw_data is not None:
            stats["raw_data_rows"] = len(self.raw_data)

        if self.processed_data is not None:
            stats["processed_data_rows"] = len(self.processed_data)
            stats["preprocessing_stats"] = self.preprocessor.get_preprocessing_stats()

        if self.classified_data is not None:
            stats["classification_stats"] = (
                self._active_trade_classifier.get_classification_stats(self.classified_data)
            )

        if self.buckets is not None:
            stats["bucketing_stats"] = self.bucketer.get_bucketing_stats()

        if self.vpin_results is not None:
            stats["vpin_stats"] = self.vpin_calculator.get_vpin_statistics(
                self.vpin_results
            )

        return stats

    def reset(self):
        """Reset the pipeline state."""
        self.raw_data = None
        self.processed_data = None
        self.classified_data = None
        self.buckets = None
        self.vpin_results = None
        self.analysis_result = None

        # Reset component states
        if self.trade_classifier:
            self.trade_classifier.reset()
        self._active_trade_classifier = self.trade_classifier

        self.logger.info("Pipeline state reset")
