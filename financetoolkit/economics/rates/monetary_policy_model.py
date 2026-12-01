"""Monetary Policy Model"""

__docformat__ = "google"

import pandas as pd
from scipy.special import ndtr

# The New York Fed's probit of a US recession twelve months ahead on the term spread in
# percentage points, estimated on 1959-2009 (Estrella and Trubin, 2006) and published with
# every update of its recession probability file.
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

    - Taylor Rule Rate = Neutral Rate + Inflation Rate + Inflation Gap Weight x (Inflation Rate - Inflation Target)
      + Output Gap Weight x Output Gap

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

    The formula is as follows:

    - Inertial Taylor Rule Rate (t) = Smoothing x Policy Rate (t - 1) + (1 - Smoothing) x Taylor Rule Rate (t)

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
    probability each month from a probit fitted on the monthly average spread (Estrella and Trubin, 2006).

    - Estrella, A. and Mishkin, F. S. (1996). "The Yield Curve as a Predictor of U.S. Recessions." Current Issues in
      Economics and Finance, 2(7), Federal Reserve Bank of New York.
    - Estrella, A. and Mishkin, F. S. (1998). "Predicting U.S. Recessions: Financial Variables as Leading
      Indicators." Review of Economics and Statistics, 80(1), 45-61.
    - Estrella, A. and Trubin, M. R. (2006). "The Yield Curve as a Leading Indicator: Some Practical Issues."
      Current Issues in Economics and Finance, 12(5), Federal Reserve Bank of New York.

    The formula is as follows:

    - Recession Probability (t + 12) = N(Intercept + Slope x Term Spread (t)), with N the standard normal
      cumulative distribution function and the Term Spread in percentage points (1.0 for 1%)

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
