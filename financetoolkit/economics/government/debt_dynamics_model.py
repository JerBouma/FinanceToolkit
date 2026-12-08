"""Government Debt Dynamics Model"""

__docformat__ = "google"

import pandas as pd


def get_effective_interest_rate(
    interest_to_gdp: pd.Series | pd.DataFrame,
    previous_debt_to_gdp: pd.Series | pd.DataFrame,
    nominal_gdp_growth: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the effective interest rate on government debt: the interest paid in a year as a share of the debt at
    the end of the year before.

    Working with ratios to GDP avoids mixing currencies and units: the interest of year t over the debt of year
    $$t - 1$$ equals the interest-to-GDP ratio of year t times the growth of nominal GDP, over the debt-to-GDP ratio of
    year $$t - 1$$.

    - International Monetary Fund (2013). "Staff Guidance Note for Public Debt Sustainability Analysis in
      Market-Access Countries." IMF Policy Paper, 9 May 2013.

    The formula is as follows, with Debt to GDP(t-1) the ratio of the year before:

    - Effective Interest Rate = Interest to GDP * (1 + Nominal GDP Growth) / Debt to GDP(t-1)

    Args:
        interest_to_gdp (pd.Series | pd.DataFrame): The interest expenditure as a share of GDP, as a decimal.
        previous_debt_to_gdp (pd.Series | pd.DataFrame): The debt-to-GDP ratio of the year before, as a decimal.
        nominal_gdp_growth (pd.Series | pd.DataFrame): The growth of nominal GDP, as a decimal.

    Returns:
        pd.Series | pd.DataFrame: The effective interest rate as a decimal.
    """
    return interest_to_gdp * (1 + nominal_gdp_growth) / previous_debt_to_gdp


def get_debt_stabilizing_primary_balance(
    effective_interest_rate: pd.Series | pd.DataFrame,
    nominal_gdp_growth: pd.Series | pd.DataFrame,
    previous_debt_to_gdp: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the debt-stabilizing primary balance: the budget balance before interest that keeps the debt-to-GDP
    ratio where it was, given the interest-growth differential ($$r - g$$).

    The debt-to-GDP ratio follows d(t) = d(t - 1) x (1 + r) / (1 + g) - pb(t), so it stays at $$d(t - 1)$$ when the
    primary balance pb(t) equals the formula below. When the interest rate is below the growth rate ($$r < g$$), as
    Blanchard (2019) documents for most of US history, a primary deficit can still keep the ratio stable.

    - Blanchard, O. (2019). "Public Debt and Low Interest Rates." American Economic Review, 109(4), 1197-1229.
    - International Monetary Fund (2013). "Staff Guidance Note for Public Debt Sustainability Analysis in
      Market-Access Countries." IMF Policy Paper, 9 May 2013.

    The formula is as follows, with r the effective interest rate, g the nominal GDP growth and Debt to GDP(t-1) the
    ratio of the year before:

    - Debt Stabilizing Primary Balance = (r - g) / (1 + g) * Debt to GDP(t-1)

    Args:
        effective_interest_rate (pd.Series | pd.DataFrame): The effective interest rate on the debt, as a decimal.
        nominal_gdp_growth (pd.Series | pd.DataFrame): The growth of nominal GDP, as a decimal.
        previous_debt_to_gdp (pd.Series | pd.DataFrame): The debt-to-GDP ratio of the year before, as a decimal.

    Returns:
        pd.Series | pd.DataFrame: The debt-stabilizing primary balance as a decimal fraction of GDP (positive for a
        surplus).
    """
    return (
        (effective_interest_rate - nominal_gdp_growth)
        / (1 + nominal_gdp_growth)
        * previous_debt_to_gdp
    )
