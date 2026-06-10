"""
retirement.py

Retirement planning module for Monte Carlo analysis.
"""

from typing import Optional
import numpy as np


class RetirementPlanner:
    """
    Retirement planning using Monte Carlo simulation.
    """

    def __init__(
        self,
        current_age: int,
        retirement_age: int,
        initial_investment: float,
        monthly_contribution: float,
        annual_contribution_growth: float,
        mean_return: float,
        volatility: float,
        simulations: int = 10000
    ):

        self.current_age = current_age
        self.retirement_age = retirement_age
        self.initial_investment = initial_investment
        self.monthly_contribution = monthly_contribution
        self.annual_contribution_growth = annual_contribution_growth
        self.mean_return = mean_return
        self.volatility = volatility
        self.simulations = simulations

        self.years = retirement_age - current_age
        self.months = self.years * 12

        self.paths: Optional[np.ndarray] = None
        self.final_values: Optional[np.ndarray] = None

    def run_simulation(self) -> np.ndarray:
        """
        Run retirement simulation.
        """

        monthly_mean = self.mean_return / 12
        monthly_volatility = self.volatility / np.sqrt(12)

        paths = np.zeros(
            (self.months + 1, self.simulations)
        )

        paths[0] = self.initial_investment

        for sim in range(self.simulations):

            value = self.initial_investment
            contribution = self.monthly_contribution

            for month in range(1, self.months + 1):

                random_return = np.random.normal(
                    monthly_mean,
                    monthly_volatility
                )

                value *= (1 + random_return)

                value += contribution

                # increase contribution every year
                if month % 12 == 0:
                    contribution *= (
                        1 + self.annual_contribution_growth
                    )

                paths[month, sim] = value

        self.paths = paths
        self.final_values = paths[-1]

        return paths

    def probability_of_reaching_target(
        self,
        target_corpus: float
    ) -> float:

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run."
            )

        successes = np.sum(
            self.final_values >= target_corpus
        )

        return successes / self.simulations

    def expected_retirement_wealth(self) -> float:

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run."
            )

        return np.mean(self.final_values)

    def median_retirement_wealth(self) -> float:

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run."
            )

        return np.median(self.final_values)

    def wealth_percentiles(self) -> dict:

        if self.final_values is None:
            raise ValueError(
                "Simulation has not been run."
            )

        return {
            "5th": np.percentile(self.final_values, 5),
            "25th": np.percentile(self.final_values, 25),
            "50th": np.percentile(self.final_values, 50),
            "75th": np.percentile(self.final_values, 75),
            "95th": np.percentile(self.final_values, 95)
        }

    def summary(
        self,
        target_corpus: float
    ) -> dict:

        return {
            "Expected Wealth":
                self.expected_retirement_wealth(),

            "Median Wealth":
                self.median_retirement_wealth(),

            "Probability of Success":
                self.probability_of_reaching_target(
                    target_corpus
                ),

            "5th Percentile":
                np.percentile(
                    self.final_values,
                    5
                ),

            "95th Percentile":
                np.percentile(
                    self.final_values,
                    95
                )
        }