"""Inflation Model"""

__docformat__ = "google"

import pandas as pd

MONTHS_PER_YEAR = 12


def get_annualized_inflation_rate(
    price_index: pd.DataFrame | pd.Series, months: int = 12
) -> pd.DataFrame | pd.Series:
    """
    Calculate the annualized inflation rate over a number of months: the yearly rate at which prices would rise if
    they kept rising as fast as over the last months, the short-horizon inflation momentum central banks and markets
    follow (the three and six-month annualized rates).

    The formula is as follows, with Price Index(t-months) the index `months` months earlier:

    - Annualized Inflation Rate = (Price Index / Price Index(t-months))^(12 / `months`) - 1

    Over twelve months it is the year-over-year rate. Over fewer months it reacts sooner to a change in the trend, but
    it needs a seasonally adjusted index: on an index that is not, the seasonal pattern of prices (sales, holidays,
    energy) would be compounded into the annual rate. The comparison is on consecutive months, so a month a source
    skipped leaves its rate empty rather than compare the wrong months.

    Args:
        price_index (pd.DataFrame | pd.Series): The monthly price index, indexed by a monthly PeriodIndex.
        months (int, optional): The number of months to compare over. Defaults to 12.

    Returns:
        pd.DataFrame | pd.Series: The annualized inflation rate as a decimal (0.031 for 3.1%).
    """
    if price_index.empty:
        return price_index

    consecutive = price_index.reindex(
        pd.period_range(
            price_index.index.min(),
            price_index.index.max(),
            freq="M",
            name=price_index.index.name,
        )
    )

    return (consecutive / consecutive.shift(months)) ** (MONTHS_PER_YEAR / months) - 1
