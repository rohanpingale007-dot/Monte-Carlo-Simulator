"""
claims.py

Insurance claim simulation module.
"""

from typing import Optional
import numpy as np


class ClaimSimulator:
    """
    Simulates aggregate insurance claims.
    """

    def __init__(
        self,
        simulations: int = 10000,
        frequency_lambda: float = 50,
        severity_distribution: str = "gamma",
        gamma_shape: float = 2.0,
        gamma_scale: float = 10000,
        lognormal_mean: float = 9.0,
        lognormal_sigma: float = 0.8,
        exponential_scale: float = 10000
    ):

        self.simulations = simulations
        self.frequency_lambda = frequency_lambda
        self.severity_distribution = severity_distribution.lower()

        self.gamma_shape = gamma_shape
        self.gamma_scale = gamma_scale

        self.lognormal_mean = lognormal_mean
        self.lognormal_sigma = lognormal_sigma

        self.exponential_scale = exponential_scale

        self.aggregate_losses: Optional[np.ndarray] = None

    def generate_frequency(self) -> int:
        """
        Generate claim count using Poisson distribution.
        """

        return np.random.poisson(
            self.frequency_lambda
        )

    def generate_severity(
        self,
        n_claims: int
    ) -> np.ndarray:
        """
        Generate claim amounts.
        """

        if n_claims == 0:
            return np.array([])

        if self.severity_distribution == "gamma":

            return np.random.gamma(
                shape=self.gamma_shape,
                scale=self.gamma_scale,
                size=n_claims
            )

        elif self.severity_distribution == "lognormal":

            return np.random.lognormal(
                mean=self.lognormal_mean,
                sigma=self.lognormal_sigma,
                size=n_claims
            )

        elif self.severity_distribution == "exponential":

            return np.random.exponential(
                scale=self.exponential_scale,
                size=n_claims
            )

        else:
            raise ValueError(
                "Unsupported severity distribution."
            )

    def run_simulation(self) -> np.ndarray:
        """
        Simulate aggregate losses.
        """

        losses = np.zeros(
            self.simulations
        )

        for i in range(self.simulations):

            n_claims = self.generate_frequency()

            severities = self.generate_severity(
                n_claims
            )

            losses[i] = np.sum(
                severities
            )

        self.aggregate_losses = losses

        return losses

    def expected_loss(self) -> float:

        if self.aggregate_losses is None:
            raise ValueError(
                "Run simulation first."
            )

        return np.mean(
            self.aggregate_losses
        )

    def variance(self) -> float:

        if self.aggregate_losses is None:
            raise ValueError(
                "Run simulation first."
            )

        return np.var(
            self.aggregate_losses
        )

    def standard_deviation(self) -> float:

        if self.aggregate_losses is None:
            raise ValueError(
                "Run simulation first."
            )

        return np.std(
            self.aggregate_losses
        )

    def percentiles(self) -> dict:

        if self.aggregate_losses is None:
            raise ValueError(
                "Run simulation first."
            )

        return {
            "5th": np.percentile(
                self.aggregate_losses,
                5
            ),
            "25th": np.percentile(
                self.aggregate_losses,
                25
            ),
            "50th": np.percentile(
                self.aggregate_losses,
                50
            ),
            "75th": np.percentile(
                self.aggregate_losses,
                75
            ),
            "95th": np.percentile(
                self.aggregate_losses,
                95
            ),
            "99th": np.percentile(
                self.aggregate_losses,
                99
            )
        }

    def probability_exceeding(
        self,
        threshold: float
    ) -> float:

        if self.aggregate_losses is None:
            raise ValueError(
                "Run simulation first."
            )

        count = np.sum(
            self.aggregate_losses > threshold
        )

        return count / self.simulations

    def summary(self) -> dict:

        if self.aggregate_losses is None:
            raise ValueError(
                "Run simulation first."
            )

        return {
            "Expected Loss":
                self.expected_loss(),

            "Variance":
                self.variance(),

            "Standard Deviation":
                self.standard_deviation(),

            "Minimum Loss":
                np.min(
                    self.aggregate_losses
                ),

            "Maximum Loss":
                np.max(
                    self.aggregate_losses
                ),

            "95th Percentile":
                np.percentile(
                    self.aggregate_losses,
                    95
                ),

            "99th Percentile":
                np.percentile(
                    self.aggregate_losses,
                    99
                )
        }