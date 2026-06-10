"""
portfolio.py

Portfolio construction and analysis.
"""

from typing import Dict
import numpy as np
from assets import Asset


class Portfolio:
    """
    Represents a portfolio consisting of multiple assets
    and their corresponding weights.
    """

    def __init__(
        self,
        assets: Dict[str, Asset],
        weights: Dict[str, float]
    ):
        self.assets = assets
        self.weights = weights

        self._validate_weights()

    def _validate_weights(self) -> None:
        """
        Ensure weights sum to 1.
        """

        total_weight = sum(self.weights.values())

        if not np.isclose(total_weight, 1.0):
            raise ValueError(
                f"Weights must sum to 1. Current sum = {total_weight}"
            )

        for asset_name in self.weights:

            if asset_name not in self.assets:

                raise ValueError(
                    f"{asset_name} does not exist in asset universe."
                )

    def expected_return(self) -> float:
        """
        Calculate weighted expected return.
        """

        return sum(
            self.weights[name] * self.assets[name].expected_return
            for name in self.weights
        )

    def portfolio_variance(
        self,
        correlation_matrix: np.ndarray
    ) -> float:
        """
        Compute portfolio variance.
        """

        volatilities = np.array([
            self.assets[name].volatility
            for name in self.weights
        ])

        covariance_matrix = (
            np.outer(volatilities, volatilities)
            * correlation_matrix
        )

        weights_array = np.array(list(self.weights.values()))

        variance = (
            weights_array.T
            @ covariance_matrix
            @ weights_array
        )

        return variance

    def portfolio_volatility(
        self,
        correlation_matrix: np.ndarray
    ) -> float:
        """
        Compute portfolio standard deviation.
        """

        return np.sqrt(
            self.portfolio_variance(correlation_matrix)
        )

    def covariance_matrix(
        self,
        correlation_matrix: np.ndarray
    ) -> np.ndarray:
        """
        Generate covariance matrix.
        """

        volatilities = np.array([
            self.assets[name].volatility
            for name in self.weights
        ])

        covariance = (
            np.outer(volatilities, volatilities)
            * correlation_matrix
        )

        return covariance

    def generate_correlated_returns(
        self,
        correlation_matrix: np.ndarray,
        periods: int
    ) -> np.ndarray:
        """
        Generate correlated annual returns using
        Cholesky decomposition.
        """

        means = np.array([
            self.assets[name].expected_return
            for name in self.weights
        ])

        covariance_matrix = self.covariance_matrix(
            correlation_matrix
        )

        L = np.linalg.cholesky(covariance_matrix)

        random_normals = np.random.normal(
            size=(len(self.weights), periods)
        )

        correlated_shocks = L @ random_normals

        returns = means.reshape(-1, 1) + correlated_shocks

        return returns

    def portfolio_returns(
        self,
        correlation_matrix: np.ndarray,
        periods: int
    ) -> np.ndarray:
        """
        Generate portfolio returns.
        """

        asset_returns = self.generate_correlated_returns(
            correlation_matrix,
            periods
        )

        weights_array = np.array(
            list(self.weights.values())
        )

        portfolio_returns = (
            weights_array.reshape(1, -1)
            @ asset_returns
        )

        return portfolio_returns.flatten()

    def summary(
        self,
        correlation_matrix: np.ndarray
    ) -> dict:
        """
        Portfolio summary.
        """

        return {
            "Expected Return": self.expected_return(),
            "Volatility": self.portfolio_volatility(
                correlation_matrix
            ),
            "Variance": self.portfolio_variance(
                correlation_matrix
            )
        }