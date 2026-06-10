"""
utils.py

Utility functions used throughout the project.
"""

import numpy as np
from tabulate import tabulate


def format_currency(
    value: float,
    currency_symbol: str = "₹"
) -> str:
    """
    Format a number as currency.
    """

    return f"{currency_symbol}{value:,.2f}"


def print_dictionary(
    dictionary: dict,
    title: str = "Summary"
) -> None:
    """
    Pretty print a dictionary.
    """

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    table = []

    for key, value in dictionary.items():

        if isinstance(
            value,
            (int, float)
        ):

            table.append(
                [
                    key,
                    f"{value:,.4f}"
                ]
            )

        else:

            table.append(
                [
                    key,
                    value
                ]
            )

    print(
        tabulate(
            table,
            headers=["Metric", "Value"],
            tablefmt="grid"
        )
    )


def annual_to_monthly_rate(
    annual_rate: float
) -> float:
    """
    Convert annual rate to monthly rate.
    """

    return (
        (1 + annual_rate)
        ** (1 / 12)
        - 1
    )


def monthly_to_annual_rate(
    monthly_rate: float
) -> float:
    """
    Convert monthly rate to annual rate.
    """

    return (
        (1 + monthly_rate)
        ** 12
        - 1
    )


def probability_of_ruin(
    values: np.ndarray,
    threshold: float
) -> float:
    """
    Probability portfolio ends below threshold.
    """

    failures = np.sum(
        values < threshold
    )

    return failures / len(values)