"""Monetary Policy Model"""

__docformat__ = "google"

import pandas as pd
from scipy.special import ndtr

# The New York Fed's probit of a US recession twelve months ahead on the term spread in
# percentage points. These coefficients reproduce every probability of the New York Fed's
# published recession probability file (allmonth.xls); Estrella and Trubin (2006) estimate
# -0.6045 and -0.7374 on 1959-2005 data instead.
NEW_YORK_FED_INTERCEPT = -0.5333
NEW_YORK_FED_SLOPE = -0.6330


def get_taylor_rule(
    inflation_rate: pd.Series | pd.DataFrame,
    output_gap: pd.Series | pd.DataFrame,
    neutral_rate: float = 0.02,
    inflation_target: float = 0.02,
    output_gap_weight: float = 0.5,
    inflation_gap_weight: float = 0.5,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Taylor rule rate: the policy rate that the inflation rate and the output gap call for.

    Taylor (1993) described US monetary policy from 1987 to 1992 with a rule that sets the nominal policy rate at
    the neutral real rate plus inflation, raised by half of the gap of inflation to its target and by half of the
    output gap. The balanced-approach rule (Yellen, 2012) weighs the output gap fully (a weight of 1.0).

    - Taylor, J. B. (1993). "Discretion versus Policy Rules in Practice." Carnegie-Rochester Conference Series on
      Public Policy, 39, 195-214.
    - Yellen, J. L. (2012). "Perspectives on Monetary Policy." Speech at the Boston Economic Club, 6 June 2012.

    The formula is as follows:

    - Taylor Rule Rate = `neutral_rate` + Inflation Rate + `inflation_gap_weight` * (Inflation Rate - `inflation_target`)
      + `output_gap_weight` * Output Gap

    Args:
        inflation_rate (pd.Series | pd.DataFrame): The inflation rate as a decimal (0.03 for 3%).
        output_gap (pd.Series | pd.DataFrame): The output gap as a decimal fraction of potential output.
        neutral_rate (float, optional): The neutral real policy rate as a decimal. Defaults to 0.02.
        inflation_target (float, optional): The inflation target as a decimal. Defaults to 0.02.
        output_gap_weight (float, optional): The weight of the output gap. Defaults to 0.5 (Taylor, 1993).
        inflation_gap_weight (float, optional): The weight of the gap of inflation to its target. Defaults to 0.5.

    Returns:
        pd.Series | pd.DataFrame: The Taylor rule rate as a decimal.
    """
    return (
        neutral_rate
        + inflation_rate
        + inflation_gap_weight * (inflation_rate - inflation_target)
        + output_gap_weight * output_gap
    )


def get_inertial_taylor_rule(
    taylor_rule_rate: pd.Series | pd.DataFrame,
    previous_policy_rate: pd.Series | pd.DataFrame,
    smoothing: float = 0.85,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the inertial Taylor rule rate: a Taylor rule rate that moves the policy rate only part of the way from
    where it was, as central banks adjust rates gradually.

    The Federal Reserve Board shows the inertial rule with a weight of 0.85 on the previous quarter's federal funds
    rate and the balanced-approach rule for the rest.

    - Board of Governors of the Federal Reserve System. "Policy Rules and How Policymakers Use Them."
      https://www.federalreserve.gov/monetarypolicy/policy-rules-and-how-policymakers-use-them.htm

    The formula is as follows, with Policy Rate(t-1) the policy rate of the previous period:

    - Inertial Taylor Rule Rate = `smoothing` * Policy Rate(t-1) + (1 - `smoothing`) * Taylor Rule Rate

    Args:
        taylor_rule_rate (pd.Series | pd.DataFrame): The Taylor rule rate as a decimal (see `get_taylor_rule`).
        previous_policy_rate (pd.Series | pd.DataFrame): The policy rate of the previous period, aligned with the
            Taylor rule rate, as a decimal.
        smoothing (float, optional): The weight on the previous policy rate, between 0 and 1. Defaults to 0.85
            (per quarter, as the Federal Reserve Board shows it).

    Returns:
        pd.Series | pd.DataFrame: The inertial Taylor rule rate as a decimal.
    """
    return smoothing * previous_policy_rate + (1 - smoothing) * taylor_rule_rate


def get_yield_curve_recession_probability(
    term_spread: pd.Series | pd.DataFrame,
    intercept: float = NEW_YORK_FED_INTERCEPT,
    slope: float = NEW_YORK_FED_SLOPE,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the yield curve recession probability: the chance of a US recession twelve months ahead that the
    spread of the 10-year Treasury yield over the 3-month Treasury bill implies.

    Estrella and Mishkin (1996, 1998) showed that the term spread predicts US recessions two to six quarters ahead
    better than other financial and macroeconomic indicators. The Federal Reserve Bank of New York publishes the
    probability each month from a probit on the monthly average spread, the form Estrella and Trubin (2006) use.

    - Estrella, A. and Mishkin, F. S. (1996). "The Yield Curve as a Predictor of U.S. Recessions." Current Issues in
      Economics and Finance, 2(7), Federal Reserve Bank of New York.
    - Estrella, A. and Mishkin, F. S. (1998). "Predicting U.S. Recessions: Financial Variables as Leading
      Indicators." Review of Economics and Statistics, 80(1), 45-61.
    - Estrella, A. and Trubin, M. R. (2006). "The Yield Curve as a Leading Indicator: Some Practical Issues."
      Current Issues in Economics and Finance, 12(5), Federal Reserve Bank of New York. Its probit is estimated
      on Treasury data from January 1959 to December 2005 with a constant of -0.6045 and a slope of -0.7374.
    - Federal Reserve Bank of New York. Recession probability file (allmonth.xls), the source of the default
      coefficients of -0.5333 and -0.6330.

    The term spread is a decimal and the coefficients are those of the spread in percentage points, hence the 100.
    N is the standard normal cumulative distribution function. The formula is as follows:

    - Recession Probability(t+12) = N(`intercept` + `slope` * 100 * Term Spread)

    Args:
        term_spread (pd.Series | pd.DataFrame): The monthly average 10-year Treasury yield minus the 3-month Treasury
            bill yield on a bond-equivalent basis, as a decimal (0.01 for 1 percentage point).
        intercept (float, optional): The intercept of the probit. Defaults to -0.5333 (New York Fed).
        slope (float, optional): The slope of the probit on the spread in percentage points. Defaults to -0.6330
            (New York Fed).

    Returns:
        pd.Series | pd.DataFrame: The probability of a recession twelve months later, between 0 and 1.
    """
    # The coefficients are estimated on the spread in percentage points.
    return ndtr(intercept + slope * term_spread * 100)


def get_net_liquidity(
    total_assets: pd.Series,
    treasury_general_account: pd.Series,
    overnight_reverse_repo: pd.Series,
) -> pd.DataFrame:
    """
    Calculate US net liquidity: the Federal Reserve's balance sheet less the cash the Treasury and money market funds
    hold at the Fed, the part of the Fed's assets that reaches banks and markets as reserves.

    The Federal Reserve's assets are matched on the liability side mainly by bank reserves, currency, the Treasury
    General Account (TGA) and overnight reverse repurchase agreements (ON RRP). Money in the TGA and the ON RRP
    facility is drained from the banking system, so a rising TGA or ON RRP lowers reserves even when the balance sheet
    does not change, as the H.4.1 release's factors supplying and absorbing reserve balances show. Market
    practitioners track the difference as a measure of the dollar liquidity available to markets; it is a market
    convention, not an official statistic, followed widely since 2021-2022, when the TGA and the ON RRP facility each
    swung by more than a trillion dollars while the Fed's assets grew and then shrank.

    Board of Governors of the Federal Reserve System. Factors Affecting Reserve Balances (H.4.1), table 1.

    The formula is as follows:

    - Net Liquidity = Federal Reserve Total Assets - Treasury General Account - Overnight Reverse Repo

    The total assets are the Wednesday level of the weekly H.4.1 release, held from each Wednesday until the next,
    and the TGA and ON RRP are the daily balances. A business day without an overnight reverse repo operation (before
    the facility opened in 2013) has nothing outstanding in it.

    Args:
        total_assets (pd.Series): The Federal Reserve's total assets, indexed by the Wednesday of each week.
        treasury_general_account (pd.Series): The closing balance of the Treasury General Account, indexed by business
            day.
        overnight_reverse_repo (pd.Series): The amount accepted in the overnight reverse repo operations, indexed by
            the day of the operation.

    Returns:
        pd.DataFrame: The total assets, the Treasury General Account, the overnight reverse repo and the net liquidity
        in the unit of the inputs, indexed by the business days of the Treasury General Account from the first
        Wednesday of the total assets up to the last day of the overnight reverse repo.
    """
    days = treasury_general_account.dropna().index
    days = days[
        (days >= total_assets.dropna().index.min())
        & (days <= overnight_reverse_repo.dropna().index.max())
    ]

    # The balance sheet holds from its Wednesday until the next one is published.
    assets = (
        total_assets.dropna()
        .reindex(total_assets.dropna().index.union(days))
        .ffill()
        .reindex(days)
    )
    treasury = treasury_general_account.reindex(days)
    reverse_repo = overnight_reverse_repo.reindex(days).fillna(0)

    return pd.DataFrame(
        {
            "Fed Total Assets": assets,
            "Treasury General Account": treasury,
            "Overnight Reverse Repo": reverse_repo,
            "Net Liquidity": assets - treasury - reverse_repo,
        },
        index=days,
    )


def get_velocity_of_money(
    nominal_gdp: pd.DataFrame | pd.Series, money_supply: pd.DataFrame | pd.Series
) -> pd.DataFrame | pd.Series:
    """
    Calculate the velocity of money: how many times a year the money stock turns over to buy what the economy
    produces, from the quantity equation M × V = P × Y.

    A falling velocity means money is held rather than spent, so money growth passes less into prices; Friedman
    (1956) treats velocity as a stable function of a few variables, which made money growth a guide to inflation, and
    Hallman, Porter and Small (1991) build their P-star model of the price level on the long-run velocity of M2.

    - Friedman, M. (1956). "The Quantity Theory of Money: A Restatement." In Studies in the Quantity Theory of
      Money, University of Chicago Press.
    - Hallman, J. J., Porter, R. D., & Small, D. H. (1991). "Is the Price Level Tied to the M2 Monetary Aggregate in
      the Long Run?" American Economic Review, 81(4), 841-858.

    The formula is as follows:

    - Velocity of Money = Nominal GDP / Money Supply

    Args:
        nominal_gdp (pd.DataFrame | pd.Series): The nominal GDP of a year (a flow).
        money_supply (pd.DataFrame | pd.Series): The money supply (a stock) in the same currency and unit.

    Returns:
        pd.DataFrame | pd.Series: The velocity of money, the times a year money turns over.
    """
    return nominal_gdp / money_supply.where(money_supply != 0)


def get_excess_money_growth(
    nominal_gdp: pd.DataFrame | pd.Series, money_supply: pd.DataFrame | pd.Series
) -> pd.DataFrame | pd.Series:
    """
    Calculate the excess money growth: how much faster the money supply grows than nominal GDP, the money that is not
    needed for the growth of spending at a stable velocity, the monetarist signal of future inflation or asset price
    rises.

    - Friedman, M. (1956). "The Quantity Theory of Money: A Restatement." In Studies in the Quantity Theory of
      Money, University of Chicago Press.

    The formula is as follows:

    - Excess Money Growth = Money Supply / Money Supply(t-1) - Nominal GDP / Nominal GDP(t-1)

    It is the negative of the growth of velocity, to first order.

    Args:
        nominal_gdp (pd.DataFrame | pd.Series): The nominal GDP per period, on consecutive periods.
        money_supply (pd.DataFrame | pd.Series): The money supply per period, on the same periods.

    Returns:
        pd.DataFrame | pd.Series: The excess money growth as a decimal (0.03 for 3 percentage points).
    """
    return money_supply.pct_change(fill_method=None) - nominal_gdp.pct_change(
        fill_method=None
    )
