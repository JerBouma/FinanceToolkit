"""Significance Module"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.econometrics import data_model
from financetoolkit.econometrics.diagnostics import diagnostics_model
from financetoolkit.econometrics.helpers import get_observations_per_year
from financetoolkit.helpers import split_values
from financetoolkit.risk import risk_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
    validate_alpha,
    validate_window,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import PERIODS_PER_YEAR, apply_rounding

# ruff: noqa: E501


@filter_shown_columns
@track_sources
class SignificanceEconometrics:
    """
    How unusual a level or a change is: the level and move significance, the change over the same window every year and streaks.
    """

    @staticmethod
    def _get_spreads(
        levels: pd.DataFrame, spread_over: str | None, ratio: bool = False
    ) -> pd.DataFrame:
        """
        Every series of `levels` minus the `spread_over` series (matched without regard to
        case), named "<series> - <spread_over>", or divided by it with `ratio`, named
        "<series> / <spread_over>", or `levels` itself without `spread_over` --
        shared by the methods that measure a level, so a spread of two series (producer over
        consumer price inflation) is measured like any series. A date either series misses is
        NaN, which the per-series methods leave out.
        """
        if spread_over is None:
            return levels

        names = {str(name).lower(): name for name in levels.columns}
        if str(spread_over).lower() not in names:
            raise InvalidArgumentError(
                f"The spread_over series '{spread_over}' is not one of the series: "
                f"{', '.join(str(name) for name in levels.columns)}."
            )
        base = names[str(spread_over).lower()]
        others = levels.drop(columns=[base])
        if others.empty:
            raise ValueError(
                "A spread needs a second series next to the spread_over series."
            )

        if ratio:
            spreads = others.div(levels[base].replace(0, np.nan), axis=0)
            spreads.columns = [f"{name} / {base}" for name in others.columns]
        else:
            spreads = others.sub(levels[base], axis=0)
            spreads.columns = [f"{name} - {base}" for name in others.columns]
        return spreads

    @handle_errors
    def get_level_significance(
        self,
        period: str | None = None,
        column: str = "Close",
        spread_over: str | None = None,
        ratio: bool = False,
        include_benchmark: bool = False,
        level: float | None = None,
        bins: list[float] | str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how unusual the latest value of every series is: its percentile in the series'
        own history and the last dates the series was at least as high ("the highest since") and at
        least as low ("the lowest since"), next to its change since the first observation and the
        highest and lowest values of the range with their dates and the change from them.

        The significance of a level is how unusual the latest value of a series is against its own history: its
        percentile among the earlier values, the last date the series was at least as high ("the highest since") or at
        least as low ("the lowest since"), and how far it has come from the start, the peak and the trough of the
        range. It suits rates and macroeconomic series, where the level can matter more than any single move: a 10-year
        yield of 5.13% is "the highest since May 2002" when no month since then was as high, and an unemployment rate
        can be the lowest in decades without any single large move.

        The formula for the level significance is as follows:

        - Percentile = (N_below + 0.5 * N_equal) / N
        - Rank = 1 + N_above
        - Change Since Start = (x(T) - x(0)) / abs(x(0))
        - Change From Highest = (x(T) - max(x)) / abs(max(x))
        - Change From Lowest = (x(T) - min(x)) / abs(min(x))
        - Multiple Since Start = x(T) / x(0)
        - Annualised Change = (x(T) / x(0))^(1 / Years) - 1
        - Largest Drawdown = min((x(t) - Peak(t)) / abs(Peak(t)))
        - Peak(t) = max(x(s))

        Where x(T) is the latest value of a series, x(0) its first observation and s runs over its earlier
        observations. N is the number of earlier observations s < T, and N_below, N_equal and N_above are those below,
        equal to and above x(T), so Rank is 1 for the highest of the history. Years are the years between the first
        and the latest date, Peak(t) is the highest value up to t (s <= t) and the Largest Drawdown is the lowest over
        every t. The dates and counts are defined as follows:

        - Highest Since: the last date s < T with x(s) >= x(T).
        - Lowest Since: the last date s < T with x(s) <= x(T).
        - Recovery Date: the first date after the trough with x >= the peak before it.
        - First Above Level: the first date s with x(s) > level.
        - Above Level Since: the first date of the run above the level the latest value is in.
        - Last Above Level: the last date s < T with x(s) > level.
        - Last At Or Below Level: the last date s < T with x(s) <= level.
        - Observations Above Level: the number of s <= T with x(s) > level.
        - Observations At Or Below Level: the number of s <= T with x(s) <= level.

        An earlier value equal to the latest one counts as half (the percentile rank), so a policy rate that has not
        changed for years sits in the middle of its own ties. Highest Since is NaN when no earlier value was as high,
        which makes the latest value the highest of the history; Lowest Since likewise.

        The Change Since Start is the change between the first and the latest observation in the range, so the start
        and end date choose the two dates to compare (housing starts from January 2021 to their latest month, in
        monthly data). The Highest and Lowest are the peak and trough of the range, the latest value included, with
        the first dates they were reached, so the start date works as the anchor of an event window: the rise from the
        start to the peak, the date of the peak and the fall from it to the latest value.

        Also known as: highest since, lowest since, record high, multi-year high, level percentile, historical
        percentile, how unusual is the latest value, change since, change between two dates, cumulative change, event
        window, peak, trough, drawdown from the peak, change from the high, change from the low, multiple, compound
        annual growth rate (CAGR), annualised change, peak to trough, time to recover the peak, change in percentage
        points, how often at or below a level, the last time above a level.

        Referenced against:
        - scipy, percentileofscore (kind="mean"): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.percentileofscore.html

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly); the weekly to yearly periods take the last value of each period. Defaults to
                None, which is "daily": the series at the dates they are observed, so a monthly
                series is compared month by month.
            column (str, optional): The historical data column to measure. Defaults to "Close", the
                traded close of the tickers and the series themselves with data=.
            spread_over (str | None, optional): The name of a series to subtract from every
                other series, so the spreads over it are measured instead (named "<series> -
                <spread_over>"), e.g. producer price inflation over consumer price inflation.
                The spread exists on the dates both series have, so with period="daily" a weekly
                series minus a daily one is measured on the weekly dates. Defaults to None, which
                measures the series themselves.
            ratio (bool, optional): Whether to divide every other series by the spread_over
                series instead of subtracting it (named "<series> / <spread_over>"), e.g.
                exports over GDP or one country's yield over another's. Defaults to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            level (float | None, optional): A level to compare every series with, such as an
                earlier peak, which adds the Level, the First Above Level (the first date the
                series exceeded it), Above Level Since (the date it has been above it since
                without a break, empty when the latest value is not above it), the Last Above
                Level and Last At Or Below Level (the last date before the latest observation
                on either side of it, empty when there is none) and the Observations Above
                Level and Observations At Or Below Level (how many observations of the range,
                the latest included, are on either side of it: "6 weeks at or below 203,000
                between 1970 and 2020"). Defaults to None, which leaves them out.
            bins (list[float] | str | None, optional): The edges of ranges to count the
                observations in, a list or comma-separated text such as "0,0.5,1", which adds
                the Observations At Or Below 0, Above 0 To 0.5, Above 0.5 To 1 and Above 1: the
                distribution of the series over the ranges, the latest observation included, so
                the counts add up to the Observations. A value at an edge counts in the range
                below it. Defaults to None, which leaves them out.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per series the Start Date, Start Value and number of Observations of its
            history, the Latest Date and Latest Value, the Change Since Start (decimal), the
            Multiple Since Start and Annualised Change (decimal, the compound annual rate, NaN
            unless both values are positive), the Percentile (decimal), the Rank (1 for the
            highest of the history: "the 3rd highest since" the Start Date), the Highest Since and
            Lowest Since dates, the Highest and Lowest with their Highest Date and Lowest Date
            and the Change From Highest and Change From Lowest (decimals), and the Largest
            Drawdown (decimal) with its Drawdown Peak Date (the last date at the peak before the
            trough), Drawdown Trough Date and Recovery Date (NaN while it has not recovered),
            and with a level the Level, First Above
            Level, Above Level Since, Last Above Level, Last At Or Below Level, Observations
            Above Level and Observations At Or Below Level, and with bins the observations per
            range between them. The dates are text: the dates of the observations, e.g.
            2002-05-31 for a monthly series, or the periods, e.g. 2002-05 with period="monthly".

        Notes:
        - The answer depends on the history it is measured against: the history starts at the start
          date of the data, so "the highest since" can at most reach back to that date, and a
          later start date gives a higher percentile for a value near the top. Choose a start date
          far enough back, and read the Start Date column to see where each history begins.
        - Each series uses its own history, so a series that starts later has a shorter one.
        - The latest value is the last observation up to the end date, which can be older than the
          end date for a series published with a lag; Latest Date says which it is.
        - Through the Toolkit it measures the prices of the tickers ("the highest close since"); with
          Econometrics(data=...) any series, such as the interest rates, inflation or unemployment of Economics and
          the yield curves of FixedIncome.
        - The changes are relative to the absolute first value, peak or trough, so a rise from a negative value is
          positive, and they are NaN when that value is zero. When the Econometrics data takes differences as its
          changes, every change, the Largest Drawdown included, is a difference in the unit of the series instead
          (percentage points for a rate: a 10-year yield from 5.29% to 4.94% is -0.0035), and the Multiple Since Start
          and Annualised Change are NaN.
        - A value within 1e-9 times max(1, |y|) of a value y it is compared with (the level, the latest value or the
          peak to recover) counts as equal to it, so an inflation rate that reaches the model as 3.7 / 100 =
          0.037000000000000005 is at the level 0.037 and not above it.
        - Related measures: get_move_significance, get_window_change_by_year, get_streaks.

        As an example:

        ```python
        from financetoolkit import Economics, Econometrics

        economics = Economics(start_date='2000-01-01', end_date='2026-10-31', rounding=None)

        long_term_rates = economics.get_long_term_interest_rate(
            countries=['United States', 'Germany', 'Japan'], period='monthly'
        )

        econometrics = Econometrics(data=long_term_rates)

        econometrics.get_level_significance(level=0.05).T
        ```

        Which returns:

        |                                | United States   | Germany    | Japan      |
        |:-------------------------------|:----------------|:-----------|:-----------|
        | Start Date                     | 2000-01-31      | 2000-01-31 | 2000-01-31 |
        | Start Value                    | 0.0666          | 0.0554     | 0.0169     |
        | Observations                   | 322             | 322        | 322        |
        | Latest Date                    | 2026-10-31      | 2026-10-31 | 2026-10-31 |
        | Latest Value                   | 0.0513          | 0.0342     | 0.0276     |
        | Change Since Start             | -0.2297         | -0.3834    | 0.6292     |
        | Multiple Since Start           | 0.7703          | 0.6166     | 1.6292     |
        | Annualised Change              | -0.0097         | -0.0179    | 0.0184     |
        | Percentile                     | 0.9377          | 0.6854     | 0.9907     |
        | Rank                           | 21              | 102        | 4          |
        | Highest Since                  | 2002-05-31      | 2026-09-30 | 2026-09-30 |
        | Lowest Since                   | 2026-09-30      | 2026-08-31 | 2026-06-30 |
        | Highest                        | 0.0666          | 0.0554     | 0.0305     |
        | Highest Date                   | 2000-01-31      | 2000-01-31 | 2026-09-30 |
        | Change From Highest            | -0.2297         | -0.3834    | -0.0967    |
        | Lowest                         | 0.0062          | -0.0065    | -0.0028    |
        | Lowest Date                    | 2020-07-31      | 2019-08-31 | 2019-08-31 |
        | Change From Lowest             | 7.2742          | 6.2626     | 10.8393    |
        | Largest Drawdown               | -0.9069         | -1.1172    | -1.1431    |
        | Drawdown Peak Date             | 2000-01-31      | 2000-01-31 | 2006-04-30 |
        | Drawdown Trough Date           | 2020-07-31      | 2019-08-31 | 2019-08-31 |
        | Recovery Date                  | nan             | nan        | 2025-12-31 |
        | Level                          | 0.05            | 0.05       | 0.05       |
        | First Above Level              | 2000-01-31      | 2000-01-31 | nan        |
        | Above Level Since              | 2026-10-31      | nan        | nan        |
        | Last Above Level               | 2007-06-30      | 2002-06-30 | nan        |
        | Last At Or Below Level         | 2026-09-30      | 2026-09-30 | 2026-09-30 |
        | Observations Above Level       | 28              | 17         | 0          |
        | Observations At Or Below Level | 294             | 305        | 322        |
        """
        period = period if period else "daily"
        levels = self._get_spreads(
            self._filter_benchmark(
                self._get_series_column(period, column),
                include_benchmark=include_benchmark,
            ),
            spread_over,
            ratio,
        )

        level_significance = pd.DataFrame(
            {
                series: diagnostics_model.get_level_significance(
                    levels[series],
                    level=level,
                    difference=self._changes == "difference",
                    bins=(
                        [float(edge) for edge in split_values(bins)]
                        if bins is not None
                        else None
                    ),
                )
                for series in levels.columns
            }
        ).T.infer_objects()

        return apply_rounding(
            level_significance, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_move_significance(
        self,
        period: str | None = None,
        window: int | None = None,
        alpha: float = 0.05,
        horizon: int = 1,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate how unusual each move of every series is: the change in units of its trailing
        volatility and of its trailing Value at Risk, its percentile among the earlier moves and
        the date of the last move at least as large in the same direction ("the largest one-day
        rise since"), for a move of one period or of several ("the largest five-day fall since").

        The significance of a move is how unusual a change of a series is for that series. A return only says how far
        a price moved, not whether that is a lot for the asset: a 3% day can be ordinary for a volatile stock and
        exceptional for a calm one. Dividing the change by the volatility of the changes before it (the
        "sigma" of a move) makes moves comparable across series and across calm or turbulent markets, and dividing it
        by the trailing Value at Risk does the same against the size of a bad move. The percentile says how many
        earlier moves were smaller, and "largest since" gives the familiar headline ("the biggest one-day fall since
        March 2020"). Where the significance of a level asks how unusual a level is, this asks how unusual a change
        is.

        The formula for the move significance is as follows:

        - Volatility Multiple(t) = Change(t) / sigma(t)
        - VaR Multiple(t) = Change(t) / abs(VaR(t))
        - Percentile(t) = (N_smaller(t) + 0.5 * N_equal(t)) / N(t)

        Where Change(t) is the change of the series in period t, sigma(t) the sample standard deviation (n - 1 degrees
        of freedom) and VaR(t) the historic Value at Risk, the alpha quantile interpolated linearly, both of the w
        changes Change(t - w), ..., Change(t - 1). N(t) is the number of earlier changes s < t, and N_smaller(t) and
        N_equal(t) are those with an absolute change below and equal to abs(Change(t)). Largest Since(t) is the last s
        < t with Change(s) <= Change(t) when Change(t) < 0, and with Change(s) >= Change(t) when Change(t) > 0.

        Each measure only uses the changes before the period itself (no look-ahead), and Largest Since compares falls
        with falls and rises with rises, as a headline does. An earlier change of the same size counts as half in the
        percentile (the mid-rank), so a rate that is unchanged on most days puts an unchanged day in the middle of its
        ties. The VaR Multiple is NaN when the trailing alpha quantile is zero or positive, as there is no loss to
        scale the change by.

        Also known as: sigma move, largest move since, biggest daily rise since, standardized change, yield move
        significance.

        Referenced against:
        - scipy, percentileofscore (kind="mean"): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.percentileofscore.html

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly
                or yearly). Defaults to None, which is daily.
            window (int | None, optional): The number of earlier changes the volatility is
                measured over, which the percentile also needs at least. Defaults to None, which
                uses a year of observations with a minimum of 20 (252 daily, 52 weekly and 20
                monthly, quarterly or yearly changes). With `Econometrics(data=...)` and the
                "daily" period, a year is counted in each series' own observations, from the
                median spacing of its dates: 20 changes for a monthly or quarterly series and
                52 for a weekly one.
            alpha (float, optional): The tail probability of the trailing historic Value at Risk
                the VaR Multiple divides by (0.05 for the 95% VaR). Defaults to 0.05.
            horizon (int, optional): The number of periods a move spans: 5 with daily data measures
                the change over the last five observations of each series on every date, against the
                earlier five-day changes. The change follows the data's own definition (the
                difference, percentage or log change of the levels, the total return over the
                periods through the Toolkit). Defaults to 1, the change from one period to the next.
            include_benchmark (bool, optional): Whether to include the benchmark of a Toolkit.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Return (the change), Volatility Multiple, VaR Multiple, Percentile and
            Largest Since (the date as text, NaN when there is none) per series, with time as the
            index and the measures and series as the column levels.

        Notes:
        - The history a move is compared with starts at the start of the data: the volatility,
          the VaR and the percentile are NaN until `window` changes are available, and Largest
          Since is NaN when no earlier move was as large, which makes the move the largest since
          the start. Choose an early start date for a long history.
        - Each series uses its own history and only the dates it has a value for, so a market
          holiday is not a move of zero.
        - The Change is the series' change as the Econometrics data defines it: a percentage change by default, or the
          difference or the series itself. Through the Toolkit the changes are the returns of its tickers (total
          returns from Adj Close, compounded within each period for a period other than daily), and of the benchmark
          when it is included. With Econometrics(data=...) it measures any series, and when the data takes differences
          as its changes a yield, rate or spread moves in points, so a rise of the 2-year Treasury yield from 4.56% to
          4.73% is a move of 0.0017, measured against the earlier daily moves of the same yield.
        - With a horizon of h periods, Change(t) is the change from t - h to t and the moves overlap, one per
          date: the volatility, the VaR and the percentile compare it with the earlier h-period changes, and
          Largest Since names the end date of the last h-period move at least as large. A horizon needs the
          levels, so data given as changes (changes=None) only take a horizon of 1.
        - w is the window and alpha the quantile of the Value at Risk.
        - Related measures: get_level_significance.

        As an example:

        ```python
        from financetoolkit import Econometrics, FixedIncome

        fixedincome = FixedIncome(start_date='2025-01-01', end_date='2026-11-10', rounding=None)

        treasury_rates = fixedincome.get_treasury_rates(maturities=['2Y', '10Y'])

        econometrics = Econometrics(data=treasury_rates, changes='difference')

        econometrics.get_move_significance().loc['2026-11-10'].unstack(level=0)
        ```

        Which returns:

        |         |   Return |   Volatility Multiple |   VaR Multiple |   Percentile | Largest Since   |
        |:--------|---------:|----------------------:|---------------:|-------------:|:----------------|
        | 2 Year  |   0.0017 |                3.5345 |         2.4286 |       0.9935 | 2025-04-09      |
        | 10 Year |   0.001  |                2.2808 |         1.6667 |       0.9633 | 2026-09-23      |
        """
        validate_alpha(alpha)
        period = period if period else "daily"

        # A volatility needs at least 2 changes.
        validate_window("window", window, 2)
        if not 0 < alpha < 1:
            raise InvalidArgumentError(
                "alpha must be between 0 and 1, e.g. 0.05 for the 95% VaR."
            )

        validate_window("horizon", horizon, 1)
        if horizon == 1:
            changes = self._get_series_column(period, "Return")
        elif self._changes is None:
            raise InvalidArgumentError(
                "A horizon above 1 needs the levels of the series, and the data were given as "
                "changes (changes=None). Pass the levels with changes='percentage', 'log' or "
                "'difference', or use horizon=1."
            )
        else:
            # From the levels, so the change over the horizon is defined as a one-period change
            # is: the difference of a rate over five days rather than the sum of five rounded
            # differences, and the total return from Adj Close as the Toolkit's returns are.
            changes = data_model.get_changes(
                self._get_series_column(period, "Adj Close"),
                self._changes,
                periods=horizon,
            )
        changes = self._filter_benchmark(changes, include_benchmark=include_benchmark)

        def default_window(series_changes: pd.Series) -> int:
            # The "daily" period of data= holds every series at its own dates, so a monthly
            # series would need 252 months (21 years) before its first measure: a year is
            # counted in the series' own observations instead. The Toolkit's daily prices
            # are trading days, which PERIODS_PER_YEAR already counts.
            observations_per_year = (
                get_observations_per_year(series_changes.index)
                if period == "daily" and not self._fills_non_trading_days
                else PERIODS_PER_YEAR[period]
            )
            return max(observations_per_year, 20)

        move_significance = pd.concat(
            {
                series: risk_model.get_move_significance(
                    changes[series].dropna(),
                    (
                        window
                        if window is not None
                        else default_window(changes[series].dropna())
                    ),
                    alpha,
                )
                for series in changes.columns
            },
            axis=1,
            # Each series keeps its own dates and pd.concat joins daily periods in the order it
            # meets them, so a date only a later series has would come after the last date.
            sort=True,
        ).swaplevel(1, 0, axis=1)

        # The measures in reading order, each with the series in their own order.
        move_significance = move_significance[
            pd.MultiIndex.from_product(
                [
                    [
                        "Return",
                        "Volatility Multiple",
                        "VaR Multiple",
                        "Percentile",
                        "Largest Since",
                    ],
                    changes.columns,
                ]
            )
        ].dropna(how="all", axis=0)

        return apply_rounding(
            move_significance, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_window_change_by_year(
        self,
        from_month: int = 1,
        to_month: int = 12,
        column: str = "Close",
        spread_over: str | None = None,
        ratio: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the change of every series over the same months of every year, such as
        February to October, with the rank of every year's change and the last earlier year
        with a change at least as large ("the largest since").

        The change over the same window of every year, such as from February to October, compares one stretch of the
        calendar across years. It answers a headline such as "US consumer prices rose 3.3% from February to October,
        the most since 2022", which is the Change, Rank and Largest Since of the latest year. Where the significance
        of a level measures one window, from the start date to the latest value, this compares the same window across
        years, which also shows a seasonal pattern, such as the return from May to October.

        The formula for the window change is as follows:

        - Change(y) = (x(`to_month`, y) - x(`from_month`, y)) / abs(x(`from_month`, y))

        Where x(m, y) is the value of month m in year y, the last value of the month for a daily series. Rank (y) is
        the position of Change(y) among the changes of every year, 1 for the largest, and Largest Since (y) the last
        year s < y with Change(s) >= Change(y), empty (<NA>) when no earlier year had a change as large.

        A window that ends in an earlier month than it starts (November to February) runs into the next year and is
        labelled by the year it ends; the same month for both gives the change over twelve months. A year without the
        value of either month has no change, so the current year is empty until its last month is published.

        Also known as: same period each year, seasonal change, year-to-date comparison, change from February to
        October, largest since, fastest since, seasonality.

        Args:
            from_month (int, optional): The month the window starts, 1 (January) to 12
                (December). Defaults to 1.
            to_month (int, optional): The month the window ends, 1 to 12. Defaults to 12,
                which with from_month=1 is the change from January to December.
            column (str, optional): The historical data column to measure. Defaults to
                "Close", the traded close of the tickers and the series themselves with data=.
            spread_over (str | None, optional): The name of a series to subtract from every
                other series, so the spreads over it are measured instead. Defaults to None.
            ratio (bool, optional): Whether to divide every other series by the spread_over
                series instead of subtracting it (named "<series> / <spread_over>"). Defaults
                to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the
                assets. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class (4 unless set
                otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per year (rows) and series the Start Value, End Value, Change
            (decimal), Rank and Largest Since (columns, a level per series); the Rank and
            Largest Since are whole numbers, <NA> when there is none.

        Notes:
        - The ranks and "largest since" depend on the history: start the data early enough,
          as a year before the start date is not compared.
        - The change uses the levels, so the series should be an index or a price, not a
          rate: the change in an inflation rate is a relative change of a rate.
        - Through the Toolkit it measures the prices of the tickers; with Econometrics(data=...) any series, such as
          the consumer price indices of Economics.
        - When the Econometrics data takes differences as its changes, the Change is x(to_month, y) - x(from_month,
          y), in percentage points for a rate.
        - Related measures: get_level_significance.

        As an example:

        ```python
        from financetoolkit import Economics, Econometrics

        economics = Economics(start_date='2019-01-01', end_date='2026-10-31')

        consumer_price_index = economics.get_consumer_price_index(
            countries=['United States', 'Euro Area']
        )

        econometrics = Econometrics(data=consumer_price_index)

        econometrics.get_window_change_by_year(from_month=2, to_month=10)['United States']
        ```

        Which returns:

        |   Year |   Start Value |   End Value |   Change | Rank   | Largest Since   |
        |-------:|--------------:|------------:|---------:|:-------|:----------------|
        |   2019 |       115.923 |     118.019 |   0.0181 | 5      | <NA>            |
        |   2020 |       118.629 |     119.414 |   0.0066 | 7      | 2019            |
        |   2021 |       120.618 |     126.843 |   0.0516 | 1      | <NA>            |
        |   2022 |       130.112 |     136.668 |   0.0504 | 2      | 2021            |
        |   2023 |       137.965 |     141.098 |   0.0227 | 4      | 2022            |
        |   2024 |       142.315 |     144.763 |   0.0172 | 6      | 2023            |
        |   2025 |       146.331 |     nan     | nan      | <NA>   | <NA>            |
        |   2026 |       149.863 |     154.782 |   0.0328 | 3      | 2022            |
        """
        levels = self._get_spreads(
            self._filter_benchmark(
                self._get_series_column("monthly", column),
                include_benchmark=include_benchmark,
            ),
            spread_over,
            ratio,
        )

        window_change = pd.concat(
            {
                series: diagnostics_model.get_window_change_by_year(
                    levels[series],
                    from_month,
                    to_month,
                    difference=self._changes == "difference",
                )
                for series in levels.columns
            },
            axis=1,
            # A year only a later series has would otherwise come after the last year.
            sort=True,
        )

        return apply_rounding(
            window_change, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_streaks(
        self,
        period: str | None = None,
        column: str = "Close",
        spread_over: str | None = None,
        ratio: bool = False,
        level: float | None = None,
        runs: bool = False,
        sign: str | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the streak every series is on: whether its latest value is positive,
        negative or zero, since when it has been without a break and how long that is, the
        run before it, and the longest earlier run of the same sign, or with runs every run of
        the history.

        A streak is how long a series has been on one side of zero, or of a level, without a break. Streaks answer
        questions about inflation, growth and spreads: producer prices that fell year over year for 41 months in a row, a
        spread between two series that turned positive after three years, or a yield curve that has been inverted since a
        given month. On the changes of a series a streak counts rises and falls: a price that rose for eight days in a
        row, or an unemployment rate that rose for six months in a row.

        A run is a stretch of consecutive observations with the same sign (positive, negative or zero, or above, below
        or at a level), counted in observations: months for a monthly series. The current run is the one the latest
        observation belongs to, the previous run the one just before it and the longest earlier run the longest run of
        the current sign before the current one (the most recent of them when several are as long). The full list of
        runs gives every run of the history, the most recent last, with the furthest value each reached from the
        level: every stretch of euro area inflation above 3.7% since 1997, and how high it went.

        The formula for the streaks is as follows:

        - Sign(t) = 1 if x(t) - Level > Tolerance
        - Sign(t) = -1 if x(t) - Level < -Tolerance
        - Sign(t) = 0 if abs(x(t) - Level) <= Tolerance
        - Tolerance = 1e-9 * max(1, abs(Level))
        - Run Length = End - Start + 1

        Where x(t) is the value of a series at date t, T its latest date and Level the level, 0 without one. A run is
        a maximal stretch of consecutive t with the same Sign(t), and its length is in observations. The Longest
        Earlier Run is the longest run with the sign of T that ended before the current one started. The Peak is the
        highest x(t) over a positive or above-level run, the lowest over a negative or below-level run and the level
        (0 without one) for a run at it; the Peak Date is the first date of the run the Peak was reached.

        The tolerance makes a value within a rounding error of the level equal to it, so an inflation rate that
        reaches the model as 3.7 / 100 = 0.037000000000000005 is "At Level" for the level 0.037 and not above it.

        Also known as: streak, run length, consecutive months, months in a row, how long has it been negative, first
        positive since, every run above a level, spells, episodes above a threshold, how high did it get.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly); the weekly to yearly periods take the last value of each period. Defaults to
                None, which is "daily": the series at the dates they are observed, so a monthly
                series is counted month by month.
            column (str, optional): The historical data column to measure. Defaults to "Close", the
                traded close of the tickers and the series themselves with data=; "Return" measures
                their changes.
            spread_over (str | None, optional): The name of a series to subtract from every
                other series, so the streaks of the spreads over it are measured instead (named
                "<series> - <spread_over>"), e.g. producer price inflation over consumer price
                inflation. The spread exists on the dates both series have, so with
                period="daily" a weekly series minus a daily one is measured on the weekly dates.
                Defaults to None, which measures the series themselves.
            ratio (bool, optional): Whether to divide every other series by the spread_over
                series instead of subtracting it (named "<series> / <spread_over>"). Defaults
                to False.
            level (float | None, optional): The level the runs are measured against, so the
                runs are above or below it ("27 years below 2%") with the signs "Above Level",
                "Below Level" and "At Level". Defaults to None, which is zero: the sign of the
                values.
            runs (bool, optional): Whether to return every run of every series instead of
                the current, previous and longest earlier run: per run its Sign, Start, End,
                Length, Peak and Peak Date. Defaults to False.
            sign (str | None, optional): The sign of the runs to keep, which returns the runs
                as runs=True does. Options are: "Positive", "Negative", "Zero" without a
                level, and "Above Level", "Below Level", "At Level" with one. Defaults to None,
                which keeps every run.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the class (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per series the Start Date and number of Observations of its history,
            the Latest Date and Latest Value, the Sign of the current run with its Run Start and
            Run Length, the Previous Sign, Previous Run Start, Previous Run End and Previous Run
            Length, and the Longest Earlier Run Start, End and Length. With runs (or a sign),
            per series and run, numbered from 1 for the earliest of each series, the Sign, Start,
            End, Length, Peak and Peak Date, the most recent run last. The dates are text (the
            dates of the observations, or the periods, e.g. 2022-10 with period="monthly"), the
            lengths are numbers of observations and a run that does not exist is NaN.

        Notes:
        - The runs are counted within the history, which starts at the start date of the data:
          a run that began before it is counted from the first observation, which the Run Start
          or Previous Run Start then equals.
        - A value at zero or at the level is a run of its own, so it ends a run above or below.
        - Each series uses its own history, and the latest value is the last observation up to
          the end date, which Latest Date shows.
        - Through the Toolkit it measures the prices of the tickers, and on the returns their rises and falls; with
          Econometrics(data=...) any series, such as the inflation rates of Economics or the yield curves of
          FixedIncome. When the Econometrics data takes differences as its changes, the runs of the changes are rises
          and falls in the unit of the series.
        - With runs=True the answer lists every run of the history instead of the current streak.
        - Related measures: get_level_significance.

        As an example:

        ```python
        from financetoolkit import Economics, Econometrics

        economics = Economics(start_date="1997-01-01", end_date="2026-11-30", rounding=None)

        inflation = economics.get_inflation_rate(countries="Euro Area")

        econometrics = Econometrics(data=inflation)

        econometrics.get_streaks(level=0.037, runs=True)
        ```

        Which returns:

        |                  | Sign        | Start      | End        |   Length |   Peak | Peak Date   |
        |:-----------------|:------------|:-----------|:-----------|---------:|-------:|:------------|
        | ('Euro Area', 1) | Below Level | 1997-01-31 | 2008-04-30 |      136 |  0.007 | 1999-02-28  |
        | ('Euro Area', 2) | At Level    | 2008-05-31 | 2008-05-31 |        1 |  0.037 | 2008-05-31  |
        | ('Euro Area', 3) | Above Level | 2008-06-30 | 2008-08-31 |        3 |  0.041 | 2008-07-31  |
        | ('Euro Area', 4) | At Level    | 2008-09-30 | 2008-09-30 |        1 |  0.037 | 2008-09-30  |
        | ('Euro Area', 5) | Below Level | 2008-10-31 | 2021-09-30 |      156 | -0.007 | 2009-07-31  |
        | ('Euro Area', 6) | Above Level | 2021-10-31 | 2023-09-30 |       24 |  0.106 | 2022-10-31  |
        | ('Euro Area', 7) | Below Level | 2023-10-31 | 2026-08-31 |       35 |  0.017 | 2024-09-30  |
        | ('Euro Area', 8) | Above Level | 2026-09-30 | 2026-10-31 |        2 |  0.04  | 2026-10-31  |
        | ('Euro Area', 9) | At Level    | 2026-11-30 | 2026-11-30 |        1 |  0.037 | 2026-11-30  |
        """
        period = period if period else "daily"
        if sign is not None:
            check_option(
                "sign",
                sign,
                list(
                    (
                        diagnostics_model.RUN_SIGNS
                        if level is None
                        else diagnostics_model.LEVEL_RUN_SIGNS
                    ).values()
                ),
            )

        levels = self._get_spreads(
            self._filter_benchmark(
                self._get_series_column(period, column),
                include_benchmark=include_benchmark,
            ),
            spread_over,
            ratio,
        )

        if runs or sign is not None:
            streaks = pd.concat(
                {
                    series: diagnostics_model.get_runs(levels[series], level=level)
                    for series in levels.columns
                },
                names=["Series", "Run"],
            )
            if sign is not None:
                streaks = streaks[streaks["Sign"] == sign]
        else:
            streaks = pd.DataFrame(
                {
                    series: diagnostics_model.get_streaks(levels[series], level=level)
                    for series in levels.columns
                }
            ).T.infer_objects()

        return apply_rounding(
            streaks, rounding if rounding is not None else self._rounding
        )
