"""
assets.py

Defines asset classes used in portfolio simulations.
"""

from dataclasses import dataclass
from typing import Dict


@dataclass
class Asset:
    """
    Represents an asset with an expected annual return
    and annual volatility.
    """

    name: str
    expected_return: float
    volatility: float

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "expected_return": self.expected_return,
            "volatility": self.volatility
        }


# Predefined assets

EQUITY = Asset(
    name="Equity",
    expected_return=0.12,
    volatility=0.18
)

BONDS = Asset(
    name="Bonds",
    expected_return=0.06,
    volatility=0.07
)

GOLD = Asset(
    name="Gold",
    expected_return=0.08,
    volatility=0.15
)

CASH = Asset(
    name="Cash",
    expected_return=0.03,
    volatility=0.01
)


class AssetUniverse:
    """
    Stores and manages all available assets.
    """

    def __init__(self):
        self.assets = {
            "Equity": EQUITY,
            "Bonds": BONDS,
            "Gold": GOLD,
            "Cash": CASH
        }

    def add_asset(
        self,
        name: str,
        expected_return: float,
        volatility: float
    ) -> None:
        """
        Add a custom asset.
        """

        self.assets[name] = Asset(
            name=name,
            expected_return=expected_return,
            volatility=volatility
        )

    def remove_asset(self, name: str) -> None:
        """
        Remove an asset.
        """

        if name in self.assets:
            del self.assets[name]

    def get_asset(self, name: str) -> Asset:
        """
        Retrieve an asset by name.
        """

        if name not in self.assets:
            raise ValueError(f"{name} not found.")

        return self.assets[name]

    def list_assets(self):
        """
        Print all assets.
        """

        for asset in self.assets.values():
            print(
                f"{asset.name}: "
                f"Return={asset.expected_return:.2%}, "
                f"Volatility={asset.volatility:.2%}"
            )

    def get_all_assets(self):
        """
        Return dictionary of assets.
        """

        return self.assets