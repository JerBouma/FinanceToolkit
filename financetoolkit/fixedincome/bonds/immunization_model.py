"""Bond Immunization Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from financetoolkit.fixedincome.helpers import discount_factors
from financetoolkit.utilities.error_model import InvalidArgumentError


def get_fisher_weil_measures(
    cash_flows: pd.DataFrame, zero_curve: pd.Series, rate_shift: float = 0.0
) -> pd.DataFrame:
    """
    What series of payments are worth on a zero-coupon curve and how that changes when the whole
    curve moves: the Fisher-Weil duration and convexity.

    Every payment is discounted with the zero rate of its own date, where the Macaulay duration
    uses one yield for all of them. That way bonds and liabilities are measured on the same curve.

    The formulas are as follows:

    - Value = sum(CF_t * P(t) * e^(-h * t))
    - Duration = sum(t * CF_t * P(t) * e^(-h * t)) / Value
    - Convexity = sum(t^2 * CF_t * P(t) * e^(-h * t)) / Value

    Where $$P(t)$$ is the discount factor of the curve for a payment in t years and h the shift of the
    continuously compounded zero rates. For a small further shift x the value changes by about
    $$-Duration * x + Convexity * x^2 / 2$$ of itself.

    For more information, see Fisher, L. and Weil, R.L. (1971). "Coping with the Risk of
    Interest-Rate Fluctuations." The Journal of Business, 44(4), 408-431.

    Referenced against:
    - GAMSPy model library, Immunization (Consiglio, Nielsen and Zenios, section 4.4):
      https://gamspy.readthedocs.io/en/latest/examples/model_lib/Immunization.html

    Args:
        cash_flows (pd.DataFrame): The payments, by the years until they are paid (index) and
            bond or liability (columns).
        zero_curve (pd.Series): The annually compounded zero-coupon rates (decimals) by maturity
            in years.
        rate_shift (float, optional): The shift of every continuously compounded zero rate, as a
            decimal (0.01 for one percentage point). Defaults to 0.

    Returns:
        pd.DataFrame: The Value, Duration (in years) and Convexity (in years squared), one row per
        column of the payments.
    """
    years = cash_flows.index.to_numpy(dtype=float)
    factors = discount_factors(zero_curve, years) * np.exp(-rate_shift * years)
    values = cash_flows.to_numpy(dtype=float) * factors[:, np.newaxis]
    total = values.sum(axis=0)

    return pd.DataFrame(
        {
            "Value": total,
            "Duration": years @ values / total,
            "Convexity": years**2 @ values / total,
        },
        index=cash_flows.columns,
    )


def _measure_liabilities(
    liabilities: pd.Series, zero_curve: pd.Series, rate_shift: float = 0.0
) -> pd.Series:
    """
    The Fisher-Weil measures of the liabilities together.

    Raises:
        InvalidArgumentError: If there are no liabilities, or one is not above zero or not in the
            future.
    """
    if liabilities.empty or not (liabilities > 0).all():
        raise InvalidArgumentError(
            "The liabilities must be at least one amount, all above 0."
        )
    if not liabilities.index.min() > 0:
        raise InvalidArgumentError("Every liability must be due in the future.")

    return get_fisher_weil_measures(
        liabilities.to_frame("Liabilities"), zero_curve, rate_shift
    ).loc["Liabilities"]


def get_immunized_portfolio(
    bond_prices: pd.Series,
    bond_cash_flows: pd.DataFrame,
    liabilities: pd.Series,
    zero_curve: pd.Series,
) -> pd.Series:
    """
    Find the portfolio of bonds that keeps up with the value of a series of future amounts when
    interest rates change, an immunized portfolio: how many of each bond to buy today.

    When all rates move together, bonds with the same value and duration as the liabilities gain
    or lose the same amount as they do. With at least their convexity the bonds end up ahead,
    whichever way the rates go (Redington). More convexity than needed means that the payments of
    the bonds are spread out further than the liabilities, so a change of the slope of the curve
    hurts more. The portfolio is therefore the one with the lowest convexity that is still enough
    and, among those, the cheapest one. Both are solved for as a linear program.

    The formulas are as follows:

    - Portfolio Convexity = sum(Weight_j * Convexity_j)
    - Portfolio Convexity >= Liability Convexity
    - sum(Weight_j * Duration_j) = Liability Duration
    - sum(Weight_j) = 1
    - Weight_j = Bonds_j * Value_j / Liability Value
    - Cost = sum(Bonds_j * Price_j)

    Where the Portfolio Convexity is as low as possible, then the Cost, while no $$Weight_j$$ is
    below zero. The values, durations and convexities are those on the zero-coupon curve, see
    `get_fisher_weil_measures`. The price only decides which bonds are cheap for their value.

    For more information, see:

    - Redington, F.M. (1952). "Review of the Principles of Life-Office Valuations." Journal of the
      Institute of Actuaries, 78(3), 286-340.
    - Zenios, S.A. (2007). "Practical Financial Optimization." Blackwell.

    Referenced against:
    - Y.K. Kwok, Duration and immunization (example 3.10 of Luenberger's Investment Science):
      https://www.math.hkust.edu.hk/~maykwok/Web_ppt/Duration/tsld016.htm

    Args:
        bond_prices (pd.Series): What one bond costs today, with the accrued interest, by bond.
        bond_cash_flows (pd.DataFrame): What one bond pays, by the years until it is paid (index)
            and bond (columns).
        liabilities (pd.Series): The amounts to pay, by the years until they are due.
        zero_curve (pd.Series): The annually compounded zero-coupon rates (decimals) by maturity
            in years.

    Returns:
        pd.Series: The number of each bond.

    Raises:
        InvalidArgumentError: If a price or liability is not above zero, a liability is not in the
            future, or no mix of the bonds has the duration and the convexity of the liabilities.
    """
    if not (bond_prices > 0).all():
        raise InvalidArgumentError("Every bond price must be above 0.")
    target = _measure_liabilities(liabilities, zero_curve)
    bonds = get_fisher_weil_measures(bond_cash_flows[bond_prices.index], zero_curve)

    matched = {
        "A_eq": np.vstack([np.ones(len(bonds)), bonds["Duration"]]),
        "b_eq": [1.0, target["Duration"]],
        "method": "highs",
    }
    lowest = linprog(
        bonds["Convexity"],
        A_ub=-bonds[["Convexity"]].T,
        b_ub=[-target["Convexity"]],
        **matched,
    )
    if not lowest.success:
        raise InvalidArgumentError(
            f"No mix of the bonds has the duration of the liabilities, {target['Duration']:.2f} years, "
            f"and at least their convexity, {target['Convexity']:.2f}. The durations of the bonds are "
            f"{bonds['Duration'].min():.2f} to {bonds['Duration'].max():.2f} years. Please choose from "
            "more bonds."
        )

    # The tolerance leaves room for the rounding of the solver.
    cheapest = linprog(
        bond_prices / bonds["Value"],
        A_ub=np.vstack([-bonds["Convexity"], bonds["Convexity"]]),
        b_ub=[-target["Convexity"], lowest.fun * (1 + 1e-9)],
        **matched,
    )
    weights = (cheapest if cheapest.success else lowest).x

    return np.clip(weights, 0, None) * target["Value"] / bonds["Value"]


def get_immunized_surplus(
    bond_holdings: pd.Series,
    bond_cash_flows: pd.DataFrame,
    liabilities: pd.Series,
    zero_curve: pd.Series,
    rate_shifts: list[float] | np.ndarray,
) -> pd.DataFrame:
    """
    What is left of an immunized portfolio (`get_immunized_portfolio`) after the liabilities when
    every interest rate rises or falls by the same amount at once.

    The formula is as follows:

    - Surplus_h = sum(Bonds_j * Value_{j,h}) - Liability Value_h

    Where h is the shift of the continuously compounded zero rates and both values are those on
    the shifted curve, see `get_fisher_weil_measures`.

    Args:
        bond_holdings (pd.Series): The number of each bond, by bond.
        bond_cash_flows (pd.DataFrame): What one bond pays, by the years until it is paid (index)
            and bond (columns).
        liabilities (pd.Series): The amounts to pay, by the years until they are due.
        zero_curve (pd.Series): The annually compounded zero-coupon rates (decimals) by maturity
            in years.
        rate_shifts (list[float] | np.ndarray): The shifts of the zero rates, as decimals.

    Returns:
        pd.DataFrame: By Rate Shift the Bond Value, the Liability Value, the Surplus and the
        durations of both, which move apart as the rates change.

    Raises:
        InvalidArgumentError: If a liability is not above zero or not in the future.
    """
    payments = (bond_cash_flows[bond_holdings.index] @ bond_holdings).to_frame("Bonds")

    rows = {}
    for rate_shift in rate_shifts:
        bonds = get_fisher_weil_measures(payments, zero_curve, rate_shift).loc["Bonds"]
        target = _measure_liabilities(liabilities, zero_curve, rate_shift)
        rows[rate_shift] = {
            "Bond Value": bonds["Value"],
            "Liability Value": target["Value"],
            "Surplus": bonds["Value"] - target["Value"],
            "Bond Duration": bonds["Duration"],
            "Liability Duration": target["Duration"],
        }

    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Rate Shift")
