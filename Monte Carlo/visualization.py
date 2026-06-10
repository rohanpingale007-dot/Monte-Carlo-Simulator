"""
visualization.py

Visualization utilities for actuarial Monte Carlo simulations.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go


class Visualizer:
    """
    Visualization class for portfolio simulations.
    """

    def __init__(self):
        sns.set_style("whitegrid")

    def plot_histogram(
        self,
        final_values: np.ndarray,
        bins: int = 50
    ) -> None:
        """
        Histogram of final portfolio values.
        """

        plt.figure(figsize=(10, 6))

        plt.hist(
            final_values,
            bins=bins,
            alpha=0.7
        )

        plt.xlabel("Portfolio Value")
        plt.ylabel("Frequency")
        plt.title("Distribution of Final Portfolio Values")

        plt.show()

    def plot_density(
        self,
        final_values: np.ndarray
    ) -> None:
        """
        KDE density plot.
        """

        plt.figure(figsize=(10, 6))

        sns.kdeplot(
            final_values,
            fill=True
        )

        plt.xlabel("Portfolio Value")
        plt.ylabel("Density")
        plt.title("Density Curve")

        plt.show()

    def plot_boxplot(
        self,
        final_values: np.ndarray
    ) -> None:
        """
        Boxplot.
        """

        plt.figure(figsize=(10, 2))

        sns.boxplot(
            x=final_values
        )

        plt.title("Boxplot of Final Portfolio Values")

        plt.show()

    def plot_spaghetti(
        self,
        paths: np.ndarray,
        max_paths: int = 100
    ) -> None:
        """
        Plot sample portfolio paths.
        """

        plt.figure(figsize=(12, 6))

        n_paths = min(max_paths, paths.shape[1])

        for i in range(n_paths):
            plt.plot(
                paths[:, i],
                alpha=0.15
            )

        plt.xlabel("Time Period")
        plt.ylabel("Portfolio Value")
        plt.title("Monte Carlo Simulation Paths")

        plt.show()

    def plot_average_growth(
        self,
        paths: np.ndarray
    ) -> None:
        """
        Mean growth path.
        """

        mean_path = np.mean(
            paths,
            axis=1
        )

        plt.figure(figsize=(12, 6))

        plt.plot(
            mean_path,
            linewidth=3
        )

        plt.xlabel("Time Period")
        plt.ylabel("Portfolio Value")
        plt.title("Average Portfolio Growth")

        plt.show()

    def plot_fan_chart(
        self,
        paths: np.ndarray
    ) -> None:
        """
        Fan chart using percentiles.
        """

        p5 = np.percentile(paths, 5, axis=1)
        p25 = np.percentile(paths, 25, axis=1)
        p50 = np.percentile(paths, 50, axis=1)
        p75 = np.percentile(paths, 75, axis=1)
        p95 = np.percentile(paths, 95, axis=1)

        x = np.arange(paths.shape[0])

        plt.figure(figsize=(12, 6))

        plt.fill_between(
            x,
            p5,
            p95,
            alpha=0.2,
            label="5-95%"
        )

        plt.fill_between(
            x,
            p25,
            p75,
            alpha=0.4,
            label="25-75%"
        )

        plt.plot(
            x,
            p50,
            linewidth=2,
            label="Median"
        )

        plt.xlabel("Time Period")
        plt.ylabel("Portfolio Value")
        plt.title("Fan Chart")

        plt.legend()

        plt.show()

    def plot_correlation_heatmap(
        self,
        correlation_matrix: np.ndarray,
        labels: list
    ) -> None:
        """
        Correlation matrix heatmap.
        """

        plt.figure(figsize=(8, 6))

        sns.heatmap(
            correlation_matrix,
            annot=True,
            xticklabels=labels,
            yticklabels=labels,
            cmap="coolwarm"
        )

        plt.title("Correlation Matrix")

        plt.show()

    def plot_interactive_growth(
        self,
        paths: np.ndarray,
        max_paths: int = 50
    ) -> None:
        """
        Interactive Plotly plot.
        """

        fig = go.Figure()

        n_paths = min(max_paths, paths.shape[1])

        for i in range(n_paths):

            fig.add_trace(
                go.Scatter(
                    y=paths[:, i],
                    mode="lines",
                    opacity=0.2,
                    showlegend=False
                )
            )

        fig.update_layout(
            title="Interactive Monte Carlo Paths",
            xaxis_title="Time Period",
            yaxis_title="Portfolio Value"
        )

        fig.show()

    def compare_portfolios(
        self,
        portfolios: dict
    ) -> None:
        """
        Compare expected returns.
        """

        names = list(portfolios.keys())
        returns = list(portfolios.values())

        plt.figure(figsize=(8, 5))

        plt.bar(
            names,
            returns
        )

        plt.ylabel("Expected Return")
        plt.title("Portfolio Comparison")

        plt.show()