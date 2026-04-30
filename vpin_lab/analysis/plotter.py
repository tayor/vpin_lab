#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plotting utilities for VPIN Lab

This module provides plotting functions for visualizing VPIN analysis results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import matplotlib.dates as mdates
from typing import Optional, List, Tuple
import logging

from ..exceptions import PlottingError


class VPINPlotter:
    """
    VPIN plotting utilities.

    This class provides various plotting functions for visualizing
    VPIN analysis results and related data.
    """

    def __init__(self, style: str = "default", figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize VPIN plotter.

        Args:
            style: Matplotlib style to use
            figsize: Default figure size
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        self.style = style
        self.figsize = figsize

        # Set matplotlib style
        if style != "default":
            plt.style.use(style)

        self.logger.info(f"Initialized VPIN plotter (style={style}, figsize={figsize})")

    def plot_vpin_timeseries(
        self,
        vpin_df: pd.DataFrame,
        title: str = "VPIN Time Series",
        save_path: Optional[str] = None,
        show_cdf: bool = True,
        threshold_lines: Optional[List[float]] = None,
    ) -> Figure:
        """
        Plot VPIN values over time.

        Args:
            vpin_df: DataFrame with VPIN data (must have 'timestamp' and 'vpin' columns)
            title: Plot title
            save_path: Path to save the plot (optional)
            show_cdf: Whether to show VPIN CDF as well
            threshold_lines: List of VPIN threshold values to show as horizontal lines

        Returns:
            Figure: The created figure
        """
        try:
            # Validate input
            required_columns = ["timestamp", "vpin"]
            missing_columns = [
                col for col in required_columns if col not in vpin_df.columns
            ]
            if missing_columns:
                raise PlottingError(f"Missing required columns: {missing_columns}")

            if vpin_df.empty:
                raise PlottingError("Empty DataFrame provided")

            # Create figure
            if show_cdf and "vpin_cdf" in vpin_df.columns:
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=self.figsize, sharex=True)
            else:
                fig, ax1 = plt.subplots(1, 1, figsize=self.figsize)
                ax2 = None

            # Plot VPIN
            ax1.plot(
                vpin_df["timestamp"], vpin_df["vpin"], "b-", linewidth=1.5, label="VPIN"
            )
            ax1.set_ylabel("VPIN")
            ax1.set_title(title)
            ax1.grid(True, alpha=0.3)

            # Add threshold lines if specified
            if threshold_lines:
                for threshold in threshold_lines:
                    ax1.axhline(
                        y=threshold,
                        color="r",
                        linestyle="--",
                        alpha=0.7,
                        label=f"Threshold {threshold:.2f}",
                    )

            ax1.legend()

            # Plot VPIN CDF if available and requested
            if ax2 is not None and "vpin_cdf" in vpin_df.columns:
                ax2.plot(
                    vpin_df["timestamp"],
                    vpin_df["vpin_cdf"],
                    "g-",
                    linewidth=1.5,
                    label="VPIN CDF",
                )
                ax2.set_ylabel("VPIN CDF")
                ax2.set_xlabel("Time")
                ax2.grid(True, alpha=0.3)
                ax2.legend()

            # Format x-axis
            if ax2 is not None:
                ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
                ax2.xaxis.set_major_locator(mdates.HourLocator(interval=1))
            else:
                ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
                ax1.xaxis.set_major_locator(mdates.HourLocator(interval=1))

            plt.xticks(rotation=45)
            plt.tight_layout()

            # Save if requested
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                self.logger.info(f"Saved VPIN time series plot to {save_path}")

            return fig

        except Exception as e:
            if isinstance(e, PlottingError):
                raise
            raise PlottingError(f"Failed to plot VPIN time series: {str(e)}")

    def plot_vpin_distribution(
        self,
        vpin_df: pd.DataFrame,
        title: str = "VPIN Distribution",
        save_path: Optional[str] = None,
        bins: int = 50,
    ) -> Figure:
        """
        Plot VPIN value distribution.

        Args:
            vpin_df: DataFrame with VPIN data
            title: Plot title
            save_path: Path to save the plot (optional)
            bins: Number of histogram bins

        Returns:
            Figure: The created figure
        """
        try:
            if "vpin" not in vpin_df.columns:
                raise PlottingError("DataFrame must have 'vpin' column")

            if vpin_df.empty:
                raise PlottingError("Empty DataFrame provided")

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize)

            vpin_values = vpin_df["vpin"].dropna()

            # Histogram
            ax1.hist(vpin_values, bins=bins, alpha=0.7, color="blue", edgecolor="black")
            ax1.set_xlabel("VPIN")
            ax1.set_ylabel("Frequency")
            ax1.set_title("VPIN Histogram")
            ax1.grid(True, alpha=0.3)

            # Add statistics text
            mean_vpin = vpin_values.mean()
            std_vpin = vpin_values.std()
            ax1.axvline(
                mean_vpin, color="red", linestyle="--", label=f"Mean: {mean_vpin:.4f}"
            )
            ax1.axvline(
                mean_vpin + std_vpin,
                color="orange",
                linestyle="--",
                alpha=0.7,
                label="Mean + σ",
            )
            ax1.axvline(
                mean_vpin - std_vpin,
                color="orange",
                linestyle="--",
                alpha=0.7,
                label="Mean - σ",
            )
            ax1.legend()

            # Q-Q plot (approximate)
            sorted_vpin = np.sort(vpin_values)
            theoretical_quantiles = np.linspace(0, 1, len(sorted_vpin))

            ax2.scatter(theoretical_quantiles, sorted_vpin, alpha=0.6, s=10)
            ax2.plot([0, 1], [sorted_vpin.min(), sorted_vpin.max()], "r--", alpha=0.7)
            ax2.set_xlabel("Theoretical Quantiles")
            ax2.set_ylabel("Sample Quantiles (VPIN)")
            ax2.set_title("Q-Q Plot")
            ax2.grid(True, alpha=0.3)

            plt.suptitle(title)
            plt.tight_layout()

            # Save if requested
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                self.logger.info(f"Saved VPIN distribution plot to {save_path}")

            return fig

        except Exception as e:
            if isinstance(e, PlottingError):
                raise
            raise PlottingError(f"Failed to plot VPIN distribution: {str(e)}")

    def plot_price_and_vpin(
        self,
        price_df: pd.DataFrame,
        vpin_df: pd.DataFrame,
        title: str = "Price and VPIN",
        save_path: Optional[str] = None,
    ) -> Figure:
        """
        Plot price and VPIN on the same time axis.

        Args:
            price_df: DataFrame with price data (must have 'timestamp' and 'price' columns)
            vpin_df: DataFrame with VPIN data
            title: Plot title
            save_path: Path to save the plot (optional)

        Returns:
            Figure: The created figure
        """
        try:
            # Validate input
            if "timestamp" not in price_df.columns or "price" not in price_df.columns:
                raise PlottingError(
                    "price_df must have 'timestamp' and 'price' columns"
                )

            if "timestamp" not in vpin_df.columns or "vpin" not in vpin_df.columns:
                raise PlottingError("vpin_df must have 'timestamp' and 'vpin' columns")

            fig, ax1 = plt.subplots(figsize=self.figsize)

            # Plot price
            color1 = "tab:blue"
            ax1.set_xlabel("Time")
            ax1.set_ylabel("Price", color=color1)
            ax1.plot(
                price_df["timestamp"],
                price_df["price"],
                color=color1,
                linewidth=1,
                alpha=0.8,
            )
            ax1.tick_params(axis="y", labelcolor=color1)
            ax1.grid(True, alpha=0.3)

            # Create second y-axis for VPIN
            ax2 = ax1.twinx()
            color2 = "tab:red"
            ax2.set_ylabel("VPIN", color=color2)
            ax2.plot(vpin_df["timestamp"], vpin_df["vpin"], color=color2, linewidth=1.5)
            ax2.tick_params(axis="y", labelcolor=color2)

            # Format x-axis
            ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax1.xaxis.set_major_locator(mdates.HourLocator(interval=1))
            plt.xticks(rotation=45)

            plt.title(title)
            plt.tight_layout()

            # Save if requested
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                self.logger.info(f"Saved price and VPIN plot to {save_path}")

            return fig

        except Exception as e:
            if isinstance(e, PlottingError):
                raise
            raise PlottingError(f"Failed to plot price and VPIN: {str(e)}")

    def plot_bucket_analysis(
        self,
        buckets_df: pd.DataFrame,
        title: str = "Volume Bucket Analysis",
        save_path: Optional[str] = None,
    ) -> Figure:
        """
        Plot volume bucket analysis.

        Args:
            buckets_df: DataFrame with bucket data
            title: Plot title
            save_path: Path to save the plot (optional)

        Returns:
            Figure: The created figure
        """
        try:
            required_columns = ["total_volume", "buy_volume", "sell_volume"]
            missing_columns = [
                col for col in required_columns if col not in buckets_df.columns
            ]
            if missing_columns:
                raise PlottingError(f"Missing required columns: {missing_columns}")

            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=self.figsize)

            # Volume distribution
            ax1.hist(
                buckets_df["total_volume"],
                bins=30,
                alpha=0.7,
                color="blue",
                edgecolor="black",
            )
            ax1.set_xlabel("Total Volume")
            ax1.set_ylabel("Frequency")
            ax1.set_title("Bucket Volume Distribution")
            ax1.grid(True, alpha=0.3)

            # Buy vs Sell volume
            ax2.scatter(
                buckets_df["buy_volume"], buckets_df["sell_volume"], alpha=0.6, s=20
            )
            ax2.plot(
                [0, buckets_df[["buy_volume", "sell_volume"]].max().max()],
                [0, buckets_df[["buy_volume", "sell_volume"]].max().max()],
                "r--",
                alpha=0.7,
            )
            ax2.set_xlabel("Buy Volume")
            ax2.set_ylabel("Sell Volume")
            ax2.set_title("Buy vs Sell Volume")
            ax2.grid(True, alpha=0.3)

            # Order imbalance over time
            if "start_time" in buckets_df.columns:
                order_imbalance = np.abs(
                    buckets_df["buy_volume"] - buckets_df["sell_volume"]
                )
                ax3.plot(buckets_df["start_time"], order_imbalance, "g-", linewidth=1)
                ax3.set_xlabel("Time")
                ax3.set_ylabel("Order Imbalance")
                ax3.set_title("Order Imbalance Over Time")
                ax3.grid(True, alpha=0.3)
                ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
                plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

            # Buy ratio distribution
            buy_ratio = buckets_df["buy_volume"] / buckets_df["total_volume"]
            ax4.hist(buy_ratio, bins=30, alpha=0.7, color="green", edgecolor="black")
            ax4.set_xlabel("Buy Ratio")
            ax4.set_ylabel("Frequency")
            ax4.set_title("Buy Ratio Distribution")
            ax4.grid(True, alpha=0.3)
            ax4.axvline(0.5, color="red", linestyle="--", alpha=0.7, label="50%")
            ax4.legend()

            plt.suptitle(title)
            plt.tight_layout()

            # Save if requested
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                self.logger.info(f"Saved bucket analysis plot to {save_path}")

            return fig

        except Exception as e:
            if isinstance(e, PlottingError):
                raise
            raise PlottingError(f"Failed to plot bucket analysis: {str(e)}")

    def create_summary_dashboard(
        self,
        price_df: pd.DataFrame,
        vpin_df: pd.DataFrame,
        buckets_df: pd.DataFrame,
        title: str = "VPIN Analysis Dashboard",
        save_path: Optional[str] = None,
    ) -> Figure:
        """
        Create a comprehensive dashboard with multiple plots.

        Args:
            price_df: DataFrame with price data
            vpin_df: DataFrame with VPIN data
            buckets_df: DataFrame with bucket data
            title: Dashboard title
            save_path: Path to save the plot (optional)

        Returns:
            Figure: The created figure
        """
        try:
            fig = plt.figure(figsize=(16, 12))

            # Price and VPIN (top)
            ax1 = plt.subplot(3, 2, (1, 2))
            color1 = "tab:blue"
            ax1.set_ylabel("Price", color=color1)
            ax1.plot(
                price_df["timestamp"],
                price_df["price"],
                color=color1,
                linewidth=1,
                alpha=0.8,
            )
            ax1.tick_params(axis="y", labelcolor=color1)
            ax1.grid(True, alpha=0.3)

            ax1_twin = ax1.twinx()
            color2 = "tab:red"
            ax1_twin.set_ylabel("VPIN", color=color2)
            ax1_twin.plot(
                vpin_df["timestamp"], vpin_df["vpin"], color=color2, linewidth=1.5
            )
            ax1_twin.tick_params(axis="y", labelcolor=color2)

            ax1.set_title("Price and VPIN Over Time")

            # VPIN distribution
            ax2 = plt.subplot(3, 2, 3)
            vpin_values = vpin_df["vpin"].dropna()
            ax2.hist(vpin_values, bins=30, alpha=0.7, color="red", edgecolor="black")
            ax2.set_xlabel("VPIN")
            ax2.set_ylabel("Frequency")
            ax2.set_title("VPIN Distribution")
            ax2.grid(True, alpha=0.3)

            # Bucket volume distribution
            ax3 = plt.subplot(3, 2, 4)
            ax3.hist(
                buckets_df["total_volume"],
                bins=30,
                alpha=0.7,
                color="blue",
                edgecolor="black",
            )
            ax3.set_xlabel("Bucket Volume")
            ax3.set_ylabel("Frequency")
            ax3.set_title("Bucket Volume Distribution")
            ax3.grid(True, alpha=0.3)

            # Buy vs Sell volume
            ax4 = plt.subplot(3, 2, 5)
            ax4.scatter(
                buckets_df["buy_volume"], buckets_df["sell_volume"], alpha=0.6, s=10
            )
            max_vol = buckets_df[["buy_volume", "sell_volume"]].max().max()
            ax4.plot([0, max_vol], [0, max_vol], "r--", alpha=0.7)
            ax4.set_xlabel("Buy Volume")
            ax4.set_ylabel("Sell Volume")
            ax4.set_title("Buy vs Sell Volume")
            ax4.grid(True, alpha=0.3)

            # Buy ratio over time
            ax5 = plt.subplot(3, 2, 6)
            buy_ratio = buckets_df["buy_volume"] / buckets_df["total_volume"]
            if "start_time" in buckets_df.columns:
                ax5.plot(
                    buckets_df["start_time"], buy_ratio, "g-", linewidth=1, alpha=0.8
                )
                ax5.axhline(0.5, color="red", linestyle="--", alpha=0.7)
                ax5.set_xlabel("Time")
                ax5.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
                plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45)
            else:
                ax5.plot(buy_ratio, "g-", linewidth=1, alpha=0.8)
                ax5.axhline(0.5, color="red", linestyle="--", alpha=0.7)
                ax5.set_xlabel("Bucket Index")

            ax5.set_ylabel("Buy Ratio")
            ax5.set_title("Buy Ratio Over Time")
            ax5.grid(True, alpha=0.3)

            plt.suptitle(title, fontsize=16)
            plt.tight_layout()

            # Save if requested
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                self.logger.info(f"Saved dashboard to {save_path}")

            return fig

        except Exception as e:
            if isinstance(e, PlottingError):
                raise
            raise PlottingError(f"Failed to create summary dashboard: {str(e)}")
