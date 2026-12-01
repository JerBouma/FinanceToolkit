"""Labour Market Model"""

__docformat__ = "google"

import pandas as pd

# The Sahm rule compares the three-month average with its low over the twelve months before.
SAHM_AVERAGE_MONTHS = 3
SAHM_LOOKBACK_MONTHS = 12


def get_sahm_rule(
    unemployment_rate: pd.Series, threshold: float = 0.005
) -> pd.DataFrame:
    """
    Calculate the Sahm rule recession indicator: how far the three-month average unemployment rate has risen above
    its low of the previous twelve months, a recession signal at 0.5 percentage points.

    Sahm (2019) found that every US recession since 1970 began within a few months of the three-month average
    unemployment rate rising 0.5 percentage points above its low of the previous year, with no false signal over
    that period outside recessions.

    - Sahm, C. (2019). "Direct Stimulus Payments to Individuals." In Recession Ready: Fiscal Policies to Stabilize
      the American Economy, The Hamilton Project and the Washington Center for Equitable Growth.

    The formula is as follows:

    - Three-Month Average (t) = (Unemployment Rate (t) + Unemployment Rate (t - 1) + Unemployment Rate (t - 2)) / 3
    - Prior Twelve-Month Low (t) = the lowest Three-Month Average of the months t - 12 to t - 1
    - Sahm Rule (t) = Three-Month Average (t) - Prior Twelve-Month Low (t)
    - Recession Signal (t) = 1 when Sahm Rule (t) >= threshold, else 0

    The low excludes the current month, so the indicator turns negative when the average falls to a new low. A
    month without a figure is left out of the three-month average, which then covers the other two months.

    Args:
        unemployment_rate (pd.Series): The monthly unemployment rate as a decimal (0.041 for 4.1%), indexed by
            consecutive months.
        threshold (float, optional): The rise that signals a recession, as a decimal. Defaults to 0.005
            (0.5 percentage points).

    Returns:
        pd.DataFrame: The Three-Month Average, Prior Twelve-Month Low, Sahm Rule and Recession Signal per month,
        empty (NaN) until fifteen months of data are available.
    """
    # A month without a figure (the US October 2025, not published during the government
    # shutdown) is averaged over the other two months, as the St. Louis Fed does.
    # Only within the figures published: from the third one up to the last one, so the
    # months after the latest release are not averaged over the two before them.
    published = (
        unemployment_rate.notna().cumsum() >= SAHM_AVERAGE_MONTHS
    ) & unemployment_rate.bfill().notna()
    three_month_average = (
        unemployment_rate.rolling(
            SAHM_AVERAGE_MONTHS, min_periods=SAHM_AVERAGE_MONTHS - 1
        )
        .mean()
        .where(published)
    )
    prior_low = three_month_average.shift(1).rolling(SAHM_LOOKBACK_MONTHS).min()
    # Rounded to 12 decimals: 0.043 - 0.038 is 0.00499999... in floating point, which would
    # miss a rise of exactly 0.5 percentage points and show an unchanged rate as -7e-18.
    sahm_rule = (three_month_average - prior_low).round(12)
    recession_signal = (sahm_rule >= threshold).astype(float).where(sahm_rule.notna())

    return pd.DataFrame(
        {
            "Three-Month Average": three_month_average,
            "Prior Twelve-Month Low": prior_low,
            "Sahm Rule": sahm_rule,
            "Recession Signal": recession_signal,
        }
    )
