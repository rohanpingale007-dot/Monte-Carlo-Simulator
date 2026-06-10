"""
risk_metrics.py

Risk metrics for Monte Carlo portfolio analysis.
"""

import numpy as np
from scipy.stats import skew, kurtosis


class RiskAnalyzer:
    """
    Computes risk and performance metrics.
    """

    def __init__(self, returns: np.ndarray, risk_free_rate: float = 0.03):
        """
        Parameters
        ----------
        returns : np.ndarray
            Array of periodic returns.
        risk_free_rate : float
            Annual risk-free rate.
        """
        self.returns = returns
        self.risk_free_rate = risk_free_rate

    def mean_return(self) -> float:
        return np.mean(self.returns)

    def standard_deviation(self) -> float:
        return np.std(self.returns)

    def variance(self) -> float:
        return np.var(self.returns)

    def skewness(self) -> float:
        return skew(self.returns)

    def excess_kurtosis(self) -> float:
        return kurtosis(self.returns)

    def coefficient_of_variation(self) -> float:
        return self.standard_deviation() / self.mean_return()

    def sharpe_ratio(self) -> float:
        excess_return = self.mean_return() - self.risk_free_rate
        return excess_return / self.standard_deviation()

    def downside_deviation(self) -> float:
        downside_returns = self.returns[self.returns < 0]

        if len(downside_returns) == 0:
            return 0.0

        return np.std(downside_returns)

    def sortino_ratio(self) -> float:
        downside_dev = self.downside_deviation()

        if downside_dev == 0:
            return np.inf

        excess_return = self.mean_return() - self.risk_free_rate
        return excess_return / downside_dev

    def value_at_risk(self, confidence_level: float = 0.95) -> float:
        """
        Historical VaR
        """
        percentile = (1 - confidence_level) * 100
        return np.percentile(self.returns, percentile)

    def conditional_value_at_risk(
        self,
        confidence_level: float = 0.95
    ) -> float:
        """
        Expected Shortfall (CVaR)
        """
        var = self.value_at_risk(confidence_level)

        tail_losses = self.returns[self.returns <= var]

        return np.mean(tail_losses)

    def maximum_drawdown(self) -> float:
        cumulative = np.cumprod(1 + self.returns)

        running_max = np.maximum.accumulate(cumulative)

        drawdowns = (cumulative - running_max) / running_max

        return np.min(drawdowns)

    def summary(self) -> dict:
        return {
            "Mean Return": self.mean_return(),
            "Standard Deviation": self.standard_deviation(),
            "Variance": self.variance(),
            "Skewness": self.skewness(),
            "Excess Kurtosis": self.excess_kurtosis(),
            "Coefficient of Variation": self.coefficient_of_variation(),
            "Sharpe Ratio": self.sharpe_ratio(),
            "Sortino Ratio": self.sortino_ratio(),
            "Value at Risk (95%)": self.value_at_risk(),
            "Conditional VaR (95%)": self.conditional_value_at_risk(),
            "Maximum Drawdown": self.maximum_drawdown()
        }