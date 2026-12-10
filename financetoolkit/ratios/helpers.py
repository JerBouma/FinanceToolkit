"""Ratios Helper Module"""

import numpy as np
import pandas as pd

from financetoolkit.utilities import logger_model
from financetoolkit.utilities.statistics_model import shift_periods

logger = logger_model.get_logger()

# The days after the next period is expected that the figures of the last reported period are
# still carried forward: a filing deadline (at most four months after a fiscal year).
STALE_FIGURES_GRACE_DAYS = 120


def map_period_data_to_daily_data(
    period_data: pd.DataFrame,
    daily_dates: pd.DatetimeIndex,
    quarterly: bool = False,
    period_end_dates: pd.DataFrame | None = None,
):
    """
    Map period data, such as quarterly or yearly financial statement figures, to daily dates, so each day carries the
    figures of the last period that closed on or before it.

    Each period's value applies from the last day of its fiscal period onwards, until the
    next period ends. A day therefore only sees the figures of periods that have closed on
    or before it, never those of the period it falls in. By default the figures apply from
    the period end, not from the (later) date they were filed, so a day shortly after a
    period end already uses figures the market only learns of weeks later; a point-in-time
    Toolkit passes the filing days as the period end dates, so each day only uses filed
    figures. The period ratios price each period at the close on the same date (or the last
    trading day before it), so on a trading day that a period's figures start to apply, the
    daily ratio equals the period ratio. Days before the end of the first period have no
    value (NaN): the figures are not filled backwards.

    The figures of a period are carried forward until the next period with figures, but not
    past the day its successor is expected plus a grace period: one reporting interval (the
    ticker's typical spacing between periods, at least a quarter or a year) and
    `STALE_FIGURES_GRACE_DAYS` (120) days after the day they apply from. A company that stops
    reporting, or misses a period for longer than that, therefore has NaN on those days rather
    than figures that are older than any filing deadline, and the tickers and the first such
    day are logged. A single missing quarter is bridged by the quarter before it, which is the
    latest balance or flow known at the time.

    The statement columns are calendar periods, which for a fiscal year ending in January
    through May is the calendar year before the one it ends in (and for an off-cycle quarter
    the calendar quarter before), so the end of the label can lie before the end of the
    fiscal period. The period end dates give the actual end of each ticker's fiscal periods;
    without it, or for a ticker or period it does not cover, the end of the labelled
    calendar period is used.

    Args:
        period_data (pandas.DataFrame): The period data to map to daily dates, with the
            tickers as index and the periods as columns.
        daily_dates (pandas.DatetimeIndex): The daily dates to map the period data to.
        quarterly (bool, optional): Whether the period data is quarterly or yearly. Defaults to False.
        period_end_dates (pandas.DataFrame | None, optional): The last day of the fiscal period
            behind each column, with the tickers as index and the periods as columns. Defaults
            to None, which uses the end of each labelled calendar period.

    Returns:
        pandas.DataFrame: Daily values with the daily dates as index and the tickers as columns.
    """
    period_values = period_data.T.astype(float)
    periods = pd.PeriodIndex(period_values.index, freq="Q" if quarterly else "Y")

    # The last calendar day of each labelled period, used where no fiscal end date is known.
    label_ends = pd.Series(periods.to_timestamp(how="end").normalize(), index=periods)

    daily_index = pd.DatetimeIndex(
        daily_dates.to_timestamp()
        if isinstance(daily_dates, pd.PeriodIndex)
        else daily_dates
    ).normalize()

    # The longest calendar quarter or year: a ticker reports at least this far apart.
    nominal_spacing = pd.Timedelta(days=92 if quarterly else 366)
    grace = pd.Timedelta(days=STALE_FIGURES_GRACE_DAYS)

    daily_columns = {}
    stale_from = {}

    for column in period_values.columns:
        if period_end_dates is not None and column in period_end_dates.index:
            ends = (
                pd.to_datetime(period_end_dates.loc[column].reindex(periods))
                .fillna(label_ends)
                .dt.normalize()
            )
        else:
            ends = label_ends

        # The first day each period's figures apply to is the end of its fiscal period. Periods
        # without figures are dropped, so a day takes the last period that has them.
        values = pd.Series(
            period_values[column].to_numpy(), index=pd.DatetimeIndex(ends)
        ).dropna()
        values = values[~values.index.duplicated(keep="last")].sort_index()

        if values.empty:
            daily_columns[column] = np.full(len(daily_index), np.nan)
            continue

        # Only forward fill: a period's figures carry over the days after its end, and days
        # before the first period end stay empty instead of borrowing later figures.
        position = values.index.searchsorted(daily_index, side="right") - 1
        applies_from = values.index[position.clip(min=0)]

        # A ticker that reports half-yearly in a quarterly Toolkit is spaced further apart than
        # a quarter, so the interval is its own typical spacing between periods.
        typical_spacing = pd.Series(values.index).diff().median()
        spacing = (
            nominal_spacing
            if pd.isna(typical_spacing)
            else max(nominal_spacing, typical_spacing)
        )
        stale = (position >= 0) & (daily_index > applies_from + spacing + grace)

        # The first day of every stretch of stale days: a gap, or the end of the reporting.
        stale_starts = daily_index[stale & ~np.concatenate([[False], stale[:-1]])]
        if len(stale_starts):
            stale_from[column] = " and ".join(f"{day:%Y-%m-%d}" for day in stale_starts)

        daily_columns[column] = np.where(
            (position >= 0) & ~stale, values.to_numpy()[position.clip(min=0)], np.nan
        )

    if stale_from:
        logger.warning(
            "No financial statement data is available for %s: no period was reported within a "
            "reporting interval and %s days of the last one, so those days are left empty "
            "instead of carrying stale figures forward.",
            ", ".join(f"{ticker} from {days}" for ticker, days in stale_from.items()),
            STALE_FIGURES_GRACE_DAYS,
        )

    daily_period = pd.DataFrame(
        daily_columns, index=daily_dates, columns=period_values.columns
    )

    return daily_period


def align_employee_count(
    employee_count: pd.DataFrame,
    period_end_dates: pd.DataFrame,
    quarterly: bool = False,
) -> pd.DataFrame:
    """
    Place the employee counts of the annual filings on the statement periods, so a figure per employee divides each
    period's figures by that period's headcount.

    The employee counts are labelled with the calendar year of the fiscal year end of the
    annual filing they come from (the period of report; a 52/53-week year ending in the first
    week of January counts as the December before), which for a fiscal year ending in
    January through May is the year after the statement label (NVIDIA's fiscal year ending
    January 2024 is the statement column 2023). They are therefore matched on the period
    end dates of the statements, not on the labels:

    - Yearly: a period gets the count of the filing whose fiscal year ends in the same
      calendar year as the period (with the same first week of January rule), the
      headcount the annual report of that period states.
    - Quarterly: a quarter gets the count of the latest fiscal year that ended in a calendar
      year before the one the quarter ends in, or in the same one for a quarter ending in
      December (a period ending in the first days of January counts as December). A count
      of a fiscal year ending within the calendar year of the quarter is not yet used, as
      the quarter can end before that fiscal year does; with a fiscal year ending in
      September, the quarters ending in March, June and September use the count of the
      previous fiscal year.

    Args:
        employee_count (pd.DataFrame): The employee counts with the calendar years of the
            fiscal year ends as index (a PeriodIndex or years) and the tickers as columns,
            as `Toolkit.get_employee_count` returns them.
        period_end_dates (pd.DataFrame): The fiscal period end date of every statement
            column, with the tickers as index and the periods as columns.
        quarterly (bool, optional): Whether the statement periods are quarters. Defaults
            to False.

    Returns:
        pd.DataFrame: The employee counts with the tickers as index and the statement
        periods as columns, NaN for a period without a count.
    """
    years = pd.Index(
        [
            year.year if isinstance(year, pd.Period) else int(year)
            for year in employee_count.index
        ]
    )
    counts = employee_count.set_axis(years).groupby(level=0).last()

    end_dates = period_end_dates.apply(pd.to_datetime)

    if quarterly:
        # The calendar year the quarter ends in, minus one unless it ends in December, so a
        # 52/53-week year ending on 24 December or in the first days of January takes the
        # count of the December it belongs to.
        count_years = end_dates.apply(
            lambda dates: dates.dt.year - (dates.dt.month != 12)  # noqa: PLR2004
        )
    else:
        # A fiscal year ending in the first week of January belongs to the year before, as
        # the counts are labelled (get_employee_count).
        count_years = end_dates.apply(
            lambda dates: (dates - pd.Timedelta(days=7)).dt.year
        )

    aligned = pd.DataFrame(
        float("nan"), index=period_end_dates.index, columns=period_end_dates.columns
    )

    for ticker in aligned.index.intersection(counts.columns):
        aligned.loc[ticker] = (
            counts[ticker].reindex(count_years.loc[ticker].to_numpy()).to_numpy()
        )

    return aligned


def report_unreported_interest_paid(
    interest_paid: pd.DataFrame, ratio_name: str
) -> None:
    """
    Log which tickers report no interest paid in cash (0) in a period, which the ratios built on it leave out.

    FinancialModelingPrep gives 0 where a cash flow statement does not state the interest paid, which is common
    (most quarterly statements, and many yearly ones), so a 0 means unknown rather than nothing paid. The ratios
    that use it are NaN in those periods; this names the tickers so an empty answer has its reason.

    Args:
        interest_paid (pd.DataFrame): The interest paid in cash, tickers as rows and periods as columns.
        ratio_name (str): The name of the ratio, used in the message.
    """
    unreported = (interest_paid == 0).any(axis=1)

    if unreported.any():
        logger.warning(
            "No interest paid data is available for %s in some or all periods: the cash flow statement does not "
            "report it, so the %s is left out in those periods.",
            ", ".join(unreported.index[unreported].astype(str)),
            ratio_name,
        )


def unreported_as_missing(
    values: pd.DataFrame,
    item: str,
    ratio_name: str,
    unreported: pd.DataFrame | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """
    Leaves out the periods in which a statement does not report an item, naming the tickers.

    FinancialModelingPrep gives 0 where a statement does not state an item, so a 0 means unknown rather than
    nothing: stock based compensation lumped into the other non-cash items, or the selling and marketing
    expenses of a company that reports only its selling, general and administrative expenses together. A ratio
    on it would read 0 instead of missing.

    Args:
        values (pd.DataFrame): The item, tickers as rows and periods as columns.
        item (str): The name of the item, used in the message.
        ratio_name (str): The name of the ratio, used in the message.
        unreported (pd.DataFrame | None, optional): Where the item is not reported, on the same
            rows and columns. Defaults to None, which is where it is 0.
        start_date (str | None, optional): The first date of the answer: earlier periods, fetched
            for growth and averages, are left out without naming them. Defaults to None.
        end_date (str | None, optional): The last date of the answer. Defaults to None.

    Returns:
        pd.DataFrame: The item, NaN where it is not reported.
    """
    unreported = (values == 0) if unreported is None else unreported.fillna(False)
    shown = unreported.loc[:, start_date:end_date]
    tickers = shown.index[shown.any(axis=1)]

    if len(tickers):
        logger.warning(
            "No %s data is available for %s in some or all periods: the statements do not report it, so the %s "
            "is left out in those periods.",
            item,
            ", ".join(tickers.astype(str)),
            ratio_name,
        )

    return values.mask(unreported)


def expected_change(values: pd.DataFrame, year: int) -> pd.DataFrame:
    """
    The change of a statement item against the average of the two years before (or the year
    before when only that is known), as a decimal, the expected change of Abarbanell and
    Bushee (1997); an expectation of zero or less gives NaN.

    Args:
        values (pd.DataFrame): The item per ticker (rows) and period (columns).
        year (int): The number of periods in a year (4 for quarterly data).

    Returns:
        pd.DataFrame: The change against the expectation.
    """
    previous = shift_periods(values, year)
    expected = ((previous + shift_periods(values, 2 * year)) / 2).fillna(previous)
    expected = expected.where(expected > 0)

    return (values - expected) / expected
