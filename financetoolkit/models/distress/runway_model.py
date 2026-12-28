"""Runway Model"""

__docformat__ = "google"

import pandas as pd


def get_cash_runway(
    cash_and_short_term_investments: pd.Series | pd.DataFrame,
    monthly_cash_burn: pd.Series | pd.DataFrame,
) -> pd.Series | pd.DataFrame:
    """
    The cash runway: how many months the cash of a company lasts when it keeps using as much
    cash per month as it did over the period.

    The formula is as follows:

        - Cash Runway = Cash and Short Term Investments / Monthly Cash Burn

    Args:
        cash_and_short_term_investments (pd.Series | pd.DataFrame): The cash, cash equivalents
            and short term investments at the end of the period.
        monthly_cash_burn (pd.Series | pd.DataFrame): The cash used per month over the period, a
            positive number when cash is used.

    Returns:
        pd.Series | pd.DataFrame: The cash runway in months, NaN where no cash is used.

    References:
    - ASX (2020). Listing Rules Appendix 4C, "Quarterly cash flow report for entities subject to
      Listing Rule 4.7B", item 8.5.
    """
    return cash_and_short_term_investments / monthly_cash_burn.where(
        monthly_cash_burn > 0
    )
