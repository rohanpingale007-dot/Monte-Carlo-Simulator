"""
simulation.py

Core Monte Carlo simulation engine for portfolio analysis.
"""

from typing import Optional
import numpy as np


class MonteCarloEngine:
    """
    Monte Carlo simulation engine for portfolio growth.
    """

    def __init__(
        self,
        initial_investment: float,
        mean_return: float,
        volatility: float,
        years: int,
        simulations: int,
        monthly_contribution: float = 0.0,
    ) -> None:
        self.initial_investment = initial_investment
        self.mean_return = mean_return
        self.volatility = volatility
        self.years = years
        self.simulations = simulations
        self.monthly_contribution = monthly_contribution

        self.paths: Optional[np.ndarray] = None
        self.final_values: Optional[np.ndarray] = None

    def run_simulation(self) -> np.ndarray:
        """
        Run Monte Carlo simulation and store portfolio paths.
        """

        months = self.years * 12

        monthly_mean = self.mean_return / 12
        monthly_volatility = self.volatility / np.sqrt(12)

        portfolio_paths = np.zeros((months + 1, self.simulations))

        portfolio_paths[0] = self.initial_investment

        for sim in range(self.simulations):

            value = self.initial_investment

            for month in range(1, months + 1):

                random_return = np.random.normal(
                    monthly_mean,
                    monthly_volatility
                )

                value *= (1 + random_return)

                value += self.monthly_contribution

                portfolio_paths[month, sim] = value

        self.paths = portfolio_paths
        self.final_values = portfolio_paths[-1]

        return portfolio_paths

    def get_final_values(self) -> np.ndarray:
        """
        Return final portfolio values.
        """

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run yet."
            )

        return self.final_values

    def probability_of_reaching_target(
        self,
        target: float
    ) -> float:
        """
        Compute probability of reaching a target amount.
        """

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run yet."
            )

        success_count = np.sum(self.final_values >= target)

        return success_count / self.simulations

    def percentile(self, p: float) -> float:
        """
        Return a given percentile of final values.
        """

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run yet."
            )

        return np.percentile(self.final_values, p)

    def summary_statistics(self) -> dict:
        """
        Return key statistics.
        """

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run yet."
            )

        stats = {
            "mean": np.mean(self.final_values),
            "median": np.median(self.final_values),
            "minimum": np.min(self.final_values),
            "maximum": np.max(self.final_values),
            "standard_deviation": np.std(self.final_values),
            "variance": np.var(self.final_values),
            "5th_percentile": np.percentile(self.final_values, 5),
            "95th_percentile": np.percentile(self.final_values, 95)
        }

        return stats