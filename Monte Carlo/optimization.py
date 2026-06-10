"""
optimization.py

Portfolio optimization and efficient frontier.
"""

from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt


class PortfolioOptimizer:
    """
    Portfolio optimization class.
    """

    def __init__(
        self,
        expected_returns: np.ndarray,
        covariance_matrix: np.ndarray,
        risk_free_rate: float = 0.03
    ):

        self.expected_returns = expected_returns
        self.covariance_matrix = covariance_matrix
        self.risk_free_rate = risk_free_rate

        self.n_assets = len(expected_returns)

    def portfolio_statistics(
        self,
        weights: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Return:
        expected return,
        volatility,
        Sharpe ratio
        """

        portfolio_return = (
            weights @ self.expected_returns
        )

        portfolio_volatility = np.sqrt(
            weights.T
            @ self.covariance_matrix
            @ weights
        )

        sharpe_ratio = (
            portfolio_return
            - self.risk_free_rate
        ) / portfolio_volatility

        return (
            portfolio_return,
            portfolio_volatility,
            sharpe_ratio
        )

    def random_portfolios(
        self,
        n_portfolios: int = 10000
    ):
        """
        Generate random portfolios.
        """

        results = np.zeros(
            (3, n_portfolios)
        )

        weights_record = []

        for i in range(n_portfolios):

            weights = np.random.random(
                self.n_assets
            )

            weights /= np.sum(weights)

            weights_record.append(
                weights
            )

            ret, vol, sharpe = (
                self.portfolio_statistics(
                    weights
                )
            )

            results[0, i] = ret
            results[1, i] = vol
            results[2, i] = sharpe

        return results, weights_record

    def minimum_variance_portfolio(
        self,
        n_portfolios: int = 100000
    ):
        """
        Approximate minimum variance portfolio.
        """

        results, weights_record = (
            self.random_portfolios(
                n_portfolios
            )
        )

        index = np.argmin(
            results[1]
        )

        return (
            weights_record[index],
            results[:, index]
        )

    def maximum_sharpe_portfolio(
        self,
        n_portfolios: int = 100000
    ):
        """
        Approximate maximum Sharpe portfolio.
        """

        results, weights_record = (
            self.random_portfolios(
                n_portfolios
            )
        )

        index = np.argmax(
            results[2]
        )

        return (
            weights_record[index],
            results[:, index]
        )

    def plot_efficient_frontier(
        self,
        n_portfolios: int = 20000
    ) -> None:
        """
        Plot efficient frontier.
        """

        results, weights_record = (
            self.random_portfolios(
                n_portfolios
            )
        )

        min_weights, min_stats = (
            self.minimum_variance_portfolio()
        )

        max_weights, max_stats = (
            self.maximum_sharpe_portfolio()
        )

        plt.figure(
            figsize=(12, 8)
        )

        scatter = plt.scatter(
            results[1],
            results[0],
            c=results[2],
            alpha=0.5
        )

        plt.colorbar(
            scatter,
            label="Sharpe Ratio"
        )

        # Minimum variance
        plt.scatter(
            min_stats[1],
            min_stats[0],
            marker="*",
            s=400,
            label="Minimum Variance"
        )

        # Maximum Sharpe
        plt.scatter(
            max_stats[1],
            max_stats[0],
            marker="*",
            s=400,
            label="Maximum Sharpe"
        )

        plt.xlabel(
            "Volatility"
        )

        plt.ylabel(
            "Expected Return"
        )

        plt.title(
            "Efficient Frontier"
        )

        plt.legend()

        plt.show()

    def summary(
        self
    ) -> dict:

        min_weights, min_stats = (
            self.minimum_variance_portfolio()
        )

        max_weights, max_stats = (
            self.maximum_sharpe_portfolio()
        )

        return {

            "Minimum Variance Portfolio":

            {
                "Weights":
                    min_weights,

                "Expected Return":
                    min_stats[0],

                "Volatility":
                    min_stats[1],

                "Sharpe Ratio":
                    min_stats[2]
            },

            "Maximum Sharpe Portfolio":

            {
                "Weights":
                    max_weights,

                "Expected Return":
                    max_stats[0],

                "Volatility":
                    max_stats[1],

                "Sharpe Ratio":
                    max_stats[2]
            }
        }