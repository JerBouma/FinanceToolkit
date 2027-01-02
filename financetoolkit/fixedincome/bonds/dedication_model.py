"""Bond Dedication Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from financetoolkit.utilities.error_model import InvalidArgumentError

CASH = "Cash"


def _collect_payments(
    bond_cash_flows: pd.DataFrame, liability_years: np.ndarray, reinvestment_rate: float
) -> np.ndarray:
    """
    What the payments of each bond are worth on the date of the liability they can pay: the
    first one on or after the payment, with the reinvestment rate earned until then. Payments
    after the last liability are left out.

    Args:
        bond_cash_flows (pd.DataFrame): The cash flows by the years until they are paid
            (index) and bond (columns).
        liability_years (np.ndarray): The years until each liability, in order.
        reinvestment_rate (float): The annual rate earned on cash, as a decimal.

    Returns:
        np.ndarray: The payments by liability date (rows) and bond (columns).
    """
    payment_years = bond_cash_flows.index.to_numpy(dtype=float)
    # A payment on the date of a liability is in time for it, floating point noise aside: the
    # last coupon of a bond of 0.3 years can be paid at 0.30000000000000004 years.
    dates = np.searchsorted(liability_years, payment_years - 1e-9)
    in_time = dates < liability_years.size
    growth = (1 + reinvestment_rate) ** (
        liability_years[dates[in_time]] - payment_years[in_time]
    )

    collected = np.zeros((liability_years.size, bond_cash_flows.shape[1]))
    np.add.at(
        collected,
        dates[in_time],
        bond_cash_flows.to_numpy(dtype=float)[in_time] * growth[:, np.newaxis],
    )

    return collected


def _check_liabilities(liabilities: pd.Series, reinvestment_rate: float) -> pd.Series:
    """
    The liabilities in the order they are due, one per date.

    Raises:
        InvalidArgumentError: If there are no liabilities, one is not above zero or not in the
            future, or the reinvestment rate is not above -1.
    """
    liabilities = liabilities.astype(float).groupby(level=0).sum().sort_index()
    if liabilities.empty or not (liabilities > 0).all():
        raise InvalidArgumentError(
            "The liabilities must be at least one amount, all above 0."
        )
    if not liabilities.index[0] > 0:
        raise InvalidArgumentError("Every liability must be due in the future.")
    if not reinvestment_rate > -1:
        raise InvalidArgumentError(
            f"reinvestment_rate must be above -1, not {reinvestment_rate!r}."
        )

    return liabilities


def get_dedicated_portfolio(
    bond_prices: pd.Series,
    bond_cash_flows: pd.DataFrame,
    liabilities: pd.Series,
    reinvestment_rate: float = 0.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Find the cheapest portfolio of bonds whose coupons and principal pay a series of future
    amounts on time, a dedicated portfolio: how many of each bond to buy today, so that no bond
    has to be sold and no money has to be added later.

    Cash that is not needed yet is kept for the next liability and earns the reinvestment rate.
    The number of each bond is solved for as a linear program, as in chapter 3 of Cornuejols
    and Tütüncü.

    The formula is as follows:

    - Cost = sum(Price_j * Bonds_j) + Cash_0
    - Cash_t = Cash_{t-1} * (1 + r)^(Years_t - Years_{t-1}) + sum(Payments_{j,t} * Bonds_j) - Liability_t

    Where the Cost is as low as possible while no $$Bonds_j$$ and no $$Cash_t$$ is below zero.
    $$Payments_{j,t}$$ is what one bond j has paid since the previous liability, with the
    reinvestment rate r earned until liability t.

    The discount factor of a liability is what one more dollar on its date adds to the cost.
    Multiplied with the liabilities they add up to the cost of the portfolio.

    For more information, see Cornuejols, G. and Tütüncü, R. (2006). "Optimization Methods in
    Finance." Cambridge University Press.

    Referenced against:
    - AMPL, Bond dedication (example 3.1 of the second edition):
      https://ampl.com/colab/notebooks/optimization-methods-in-finance-chapter-3.html

    Args:
        bond_prices (pd.Series): What one bond costs today, with the accrued interest, by bond.
        bond_cash_flows (pd.DataFrame): What one bond pays, by the years until it is paid
            (index) and bond (columns).
        liabilities (pd.Series): The amounts to pay, by the years until they are due.
        reinvestment_rate (float, optional): The annual rate earned on cash, as a decimal.
            Defaults to 0.

    Returns:
        tuple[pd.Series, pd.Series]: The number of each bond, followed by the Cash to set aside
        on top (above 0 when no bond pays before the first liabilities, or when cash is
        cheaper than the bonds, as with negative yields), and the discount factor of every
        liability.

    Raises:
        InvalidArgumentError: If a price or liability is not above zero, a liability is not in
            the future, or the reinvestment rate is not above -1.
    """
    if not (bond_prices > 0).all():
        raise InvalidArgumentError("Every bond price must be above 0.")
    liabilities = _check_liabilities(liabilities, reinvestment_rate)

    years = liabilities.index.to_numpy(dtype=float)
    payments = _collect_payments(
        bond_cash_flows[bond_prices.index], years, reinvestment_rate
    )

    # The cash before and after each liability: what is left of the one before, with its
    # interest, comes in and what is left after this one goes on to the next.
    cash = np.zeros((years.size, years.size + 1))
    dates = np.arange(years.size)
    cash[dates, dates] = (1 + reinvestment_rate) ** np.diff(years, prepend=0.0)
    cash[dates, dates + 1] = -1.0

    # Solved for the largest liability as 1, so the size of the amounts does not matter.
    scale = liabilities.max()
    result = linprog(
        np.concatenate(
            [bond_prices.to_numpy(dtype=float), [1.0], np.zeros(years.size)]
        ),
        A_eq=np.hstack([payments, cash]),
        b_eq=liabilities.to_numpy() / scale,
        method="highs",
    )
    amounts = np.clip(result.x[: bond_prices.size + 1], 0, None) * scale

    return (
        pd.Series(amounts, index=[*bond_prices.index, CASH]),
        pd.Series(result.eqlin.marginals, index=liabilities.index),
    )


def get_dedicated_cash_flows(
    bond_holdings: pd.Series,
    bond_cash_flows: pd.DataFrame,
    liabilities: pd.Series,
    reinvestment_rate: float = 0.0,
) -> pd.DataFrame:
    """
    Follow the money of a dedicated portfolio (`get_dedicated_portfolio`) from one liability to
    the next: what the bonds pay, what the cash earns and what is left after each payment.

    The formula is as follows:

    - Reinvestment Income_t = Cash_{t-1} * ((1 + r)^(Years_t - Years_{t-1}) - 1) + sum(CF_s * ((1 + r)^(Years_t - s) - 1))
    - Cash_t = Cash_{t-1} + sum(CF_s) + Reinvestment Income_t - Liability_t

    Where $$CF_s$$ is what the bonds pay s years from today, for every s after the previous
    liability and up to liability t, and r is the reinvestment rate.

    Args:
        bond_holdings (pd.Series): The number of each bond, by bond, with the Cash set aside on
            top (0 when it is left out).
        bond_cash_flows (pd.DataFrame): What one bond pays, by the years until it is paid
            (index) and bond (columns).
        liabilities (pd.Series): The amounts to pay, by the years until they are due.
        reinvestment_rate (float, optional): The annual rate earned on cash, as a decimal.
            Defaults to 0.

    Returns:
        pd.DataFrame: By the years until each liability the Bond Payments since the one before,
        the Reinvestment Income, the Liability and the Cash that is left after it, below zero
        when the portfolio does not cover the liabilities.

    Raises:
        InvalidArgumentError: If a liability is not above zero or not in the future, or the
            reinvestment rate is not above -1.
    """
    liabilities = _check_liabilities(liabilities, reinvestment_rate)

    years = liabilities.index.to_numpy(dtype=float)
    bonds = bond_holdings.drop(CASH, errors="ignore")
    holdings = bonds.to_numpy(dtype=float)
    payments = _collect_payments(bond_cash_flows[bonds.index], years, 0.0) @ holdings
    collected = (
        _collect_payments(bond_cash_flows[bonds.index], years, reinvestment_rate)
        @ holdings
    )
    growth = (1 + reinvestment_rate) ** np.diff(years, prepend=0.0)

    balance = float(bond_holdings.get(CASH, 0.0))
    income = np.zeros(years.size)
    cash = np.zeros(years.size)
    for date, liability in enumerate(liabilities):
        income[date] = balance * (growth[date] - 1) + collected[date] - payments[date]
        balance += payments[date] + income[date] - liability
        cash[date] = balance

    return pd.DataFrame(
        {
            "Bond Payments": payments,
            "Reinvestment Income": income,
            "Liability": liabilities,
            "Cash": cash,
        },
        index=liabilities.index,
    )
