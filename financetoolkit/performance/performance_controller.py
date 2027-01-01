"""Performance Module"""

__docformat__ = "google"

import warnings
from collections.abc import Callable
from functools import cached_property
from typing import Literal

import numpy as np
import pandas as pd

from financetoolkit.econometrics.testing import hypothesis_testing_model
from financetoolkit.helpers import (
    LazyDict,
    empty_statistics,
    handle_portfolio,
    mask_non_trading_days,
)
from financetoolkit.performance import (
    characteristics_model,
    factor_data_model,
    performance_model,
)
from financetoolkit.performance.helpers import (
    ASSET,
    combine_returns_with_factors,
    determine_within_dataset,
    pair_returns,
)
from financetoolkit.risk.drawdown import drawdown_model
from financetoolkit.risk.helpers import (
    check_rolling,
    determine_within_historical_data,
    get_days_per_period,
    get_observations_per_year,
    get_risk_free_rate_per_date,
    get_risk_free_rate_per_ticker,
)
from financetoolkit.risk.risk_model import (
    get_conditional_drawdown_at_risk,
    get_downside_deviation,
    get_kurtosis,
    get_max_drawdown,
    get_pain_index,
    get_skewness,
    get_ui,
    get_volatility,
)
from financetoolkit.utilities import factor_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    check_period,
    handle_errors,
    validate_alpha,
    validate_window,
)
from financetoolkit.utilities.logger_model import (
    QUALIFIES_ANSWER,
    get_logger,
    log_each_message_once,
)
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    PERIOD_TRANSLATION,
    PERIODS_PER_YEAR,
    WHOLE_RANGE_PERIOD,
    apply_rounding,
    convert_annualized_rate_to_period,
    finalize_dataset,
    get_period_labels,
    get_returns_between_shared_dates,
    record_whole_range_dates,
    to_multi_index,
    to_period_index,
    warn_about_short_histories,
    whole_range_period,
)
from financetoolkit.utilities.transform_model import transform_result

# The examples' output tables are wider than the line length.
# ruff: noqa: E501

logger = get_logger()

# The fewest days a bull or bear regression is fitted on, about a trading month: the Alpha is
# compounded over a year, so that of a handful of days (a week) is amplified to extremes.
MINIMUM_BULL_BEAR_OBSERVATIONS = 20

# The fewest returns a Covariance or Correlation Matrix is calculated from without a warning.
MINIMUM_MATRIX_OBSERVATIONS = 3

# The periods of the returns of Kenneth R. French's data library.
DATA_LIBRARY_PERIODS = (
    "daily",
    "weekly",
    "monthly",
    "quarterly",
    "yearly",
    WHOLE_RANGE_PERIOD,
)


# The performance metrics that get_factor_analysis compares across tickers with "all", each
# measured within every evaluation period: the return itself (momentum and reversal), the
# market sensitivity (the low-beta anomaly) and the risk-adjusted returns.
FACTOR_COLLECTIONS = {
    "all": [
        "get_returns",
        "get_excess_return",
        "get_beta",
        "get_sharpe_ratio",
        "get_sortino_ratio",
        "get_treynor_ratio",
        "get_information_ratio",
        "get_tracking_error",
        ("get_alpha", {"method": "jensen"}),
        "get_calmar_ratio",
        "get_omega_ratio",
        "get_win_rate",
    ],
}


# The style indices get_style_analysis uses by default, Sharpe's (1992) asset classes as
# funds: US large cap value and growth (Russell 1000), small cap value and growth (Russell
# 2000), investment grade bonds (Bloomberg US Aggregate) and cash (1-3 month Treasury bills).
STYLE_TICKERS = ["IWD", "IWF", "IWN", "IWO", "AGG", "BIL"]


@filter_shown_columns
@track_sources
@whole_range_period
class Performance:
    """
    The Performance module is meant to calculate important performance metrics such
    as Sharpe Ratio, Sortino Ratio, Treynor Ratio, Information Ratio, Jensen’s
    Alpha, Beta, Capital Asset Pricing Model, R-Squared and more.
    """

    def __init__(
        self,
        tickers: list[str] | Callable[[], list[str]],
        historical_data: dict[str, pd.DataFrame],
        risk_free_rate_data: dict[str, pd.Series],
        quarterly: bool | None = None,
        rounding: int | None = 4,
        start_date: str | None = None,
        end_date: str | None = None,
        intraday_period: str | None = None,
        progress_bar: bool = True,
        returns_function: Callable[[list[str], str], pd.DataFrame] | None = None,
        market_cap_function: Callable[[], pd.DataFrame] | None = None,
        profile: pd.DataFrame | Callable[[], pd.DataFrame] | None = None,
        currency_returns_function: (
            Callable[[], tuple[pd.DataFrame, pd.DataFrame, list[str]]] | None
        ) = None,
        default_start_date: bool = False,
    ):
        """
        Initializes the Performance Controller Class.

        The Toolkit passes the tickers as a function without arguments and the period
        dictionaries as a LazyDict (financetoolkit.helpers), so a metric retrieves the data of
        the period it is calculated over when it is first needed, and nothing else.

        Args:
            tickers (list[str] | Callable[[], list[str]]): The tickers to use for the calculations.
            historical_data (dict[str, pd.DataFrame]): The historical data to use for the calculations.
            risk_free_rate_data (dict[str, pd.Series]): The annualized risk free rate per period frequency. The
                daily rate is compounded into the risk free return of every period; the other periods are
                only used without daily historical data.
            quarterly (bool | None, optional): Whether to use quarterly data. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to 4.
            start_date (str | None, optional): The start date to use for the calculations. Defaults to None.
            end_date (str | None, optional): The end date to use for the calculations. Defaults to None.
            intraday_period (str | None, optional): The intraday period used for within-period calculations.
                Defaults to None.
            progress_bar (bool, optional): Whether to show a progress bar. Defaults to True.
            returns_function (Callable[[list[str], str], pd.DataFrame] | None, optional): Returns the returns of
                tickers outside the Toolkit for a period, such as the style indices of
                `get_style_analysis`. Defaults to None, which only allows the Toolkit's tickers.
            market_cap_function (Callable[[], pd.DataFrame] | None, optional): Returns the daily market
                capitalization of the tickers, as `get_beta_implied_return` values the Residual with.
                Defaults to None, which leaves the Residual Value empty.
            profile (pd.DataFrame | Callable | None, optional): The company profiles, with
                the tickers as columns and the profile items (such as "Sector" and
                "Industry") as rows, or a function that retrieves them when first needed,
                for the groups of get_factor_analysis. Defaults to None, which leaves
                group="sector" and group="industry" unavailable.
            currency_returns_function (Callable | None, optional): For a Toolkit with a currency,
                returns what `get_currency_contribution` splits: the daily returns in the currency
                each ticker is listed in, the daily returns in the currency of the Toolkit (of the
                same prices) and the tickers listed in that currency. Defaults to None, the
                historical data is as listed.
            default_start_date (bool, optional): Whether the start date is the Toolkit's default rather
                than a date it was given, in which case the returns of Kenneth R. French's data library
                (`get_factor_returns`, `get_fama_and_french_portfolios`) start at the start of their files.
                Defaults to False.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_capital_asset_pricing_model(period='quarterly')
        ```

        Which returns:

        | Date   |    AAPL |    TSLA |
        |:-------|--------:|--------:|
        | 2021Q2 |  0.1155 |  0.1366 |
        | 2021Q3 |  0.0067 |  0.0052 |
        | 2021Q4 |  0.1214 |  0.1869 |
        | 2022Q1 | -0.0576 | -0.1007 |
        | 2022Q2 | -0.2134 | -0.332  |
        | 2022Q3 | -0.0594 | -0.0819 |
        | 2022Q4 |  0.106  |  0.0999 |
        | 2023Q1 |  0.0829 |  0.1514 |
        | 2023Q2 |  0.1032 |  0.1765 |
        | 2023Q3 | -0.0414 | -0.101  |
        | 2023Q4 |  0.1021 |  0.2458 |
        | 2024Q1 |  0.1037 |  0.1407 |
        | 2024Q2 |  0.0524 |  0.0589 |
        | 2024Q3 |  0.0571 |  0.1512 |
        | 2024Q4 |  0.0216 |  0.0529 |
        | 2025Q1 | -0.0387 | -0.1505 |
        | 2025Q2 |  0.1472 |  0.2034 |
        | 2025Q3 |  0.103  |  0.1764 |
        | 2025Q4 |  0.0235 |  0.0496 |
        """
        self._tickers_source = tickers
        self._profile_source = profile
        self._benchmark_name = "Benchmark"
        self._quarterly: bool | None = quarterly
        self._rounding: int | None = rounding
        self._start_date: str | None = start_date
        self._end_date: str | None = end_date
        self._default_start_date = default_start_date
        self._progress_bar: bool = progress_bar
        self._intraday_period: str | None = intraday_period
        self._portfolio_weights: dict | None = None
        self._returns_function = returns_function
        self._market_cap_function = market_cap_function
        self._currency_returns_function = currency_returns_function

        # Historical Data
        self._historical_data = historical_data
        # The risk free rate is quoted as an annualized yield, so it is converted to the risk free return of each ticker per period: compounded over the ticker's own dates in each period that hold a return, as the period's return compounds them, so a partial period (such as the current year) earns the rate of the dates it covers and a stock next to a cryptocurrency earns the same rate as on its own. Without this, a daily return would have a full year of risk free rate subtracted from it.  # noqa: E501
        self._annualized_risk_free_rate_data = risk_free_rate_data
        self._risk_free_rate_data = LazyDict(self._get_risk_free_rate)

        # Fama and French
        # The Fama and French factors per region, retrieved once each.
        self._fama_and_french_datasets: dict[str, pd.DataFrame] = {}
        self._fama_and_french_model: pd.DataFrame = pd.DataFrame()
        self._fama_and_french_residuals: pd.DataFrame = pd.DataFrame()
        self._carhart_four_factor_model: pd.DataFrame = pd.DataFrame()
        self._factor_asset_correlations: pd.DataFrame = pd.DataFrame()
        self._factor_correlations: pd.DataFrame = pd.DataFrame()

        # The daily and intraday data with their excess returns, and the within period data
        # built from them, each made when a metric first asks for it.
        self._excess_historical_data = LazyDict(self._add_excess_return)
        self._within_historical_data = LazyDict(
            lambda period: determine_within_historical_data(
                period, self._excess_historical_data, self._intraday_period
            )
        )

        # Memo for the column slices handed to the calculations, keyed by (period,
        # column, within_period, benchmark): nearly every metric starts from the same
        # few slices and the MCP server collects many metrics per session. Neither
        # frame is mutated after this point and callers treat the slices as read-only.
        self._data_cache: dict[
            tuple[str, str, bool, bool], pd.DataFrame | pd.Series
        ] = {}

    @cached_property
    def _tickers(self) -> list[str]:
        """The tickers, retrieved when first needed."""
        return (
            self._tickers_source()
            if callable(self._tickers_source)
            else self._tickers_source
        )

    @cached_property
    def _tickers_with_returns(self) -> list[str]:
        """
        The tickers the metrics are calculated for, each from its own returns. The Toolkit of a
        Portfolio holds the Portfolio's own return series as the "Portfolio" ticker, so its
        ratios are those of that series, which include how the holdings move together; a
        weighted average of the holdings' ratios is not the ratio of the Portfolio. A Portfolio
        without returns in the historical data is left out, and `handle_portfolio` gives it the
        weighted average of the tickers' results instead.
        """
        historical_tickers = self._historical_data["daily"].columns.get_level_values(-1)

        return list(
            dict.fromkeys(
                ticker
                for ticker in self._tickers
                if ticker != "Portfolio" or ticker in historical_tickers
            )
        )

    @cached_property
    def _daily_returns(self) -> pd.DataFrame:
        """The daily returns of every column, including the Benchmark."""
        daily_historical_data = self._historical_data["daily"]

        if daily_historical_data.empty or "Return" not in daily_historical_data:
            return pd.DataFrame()

        return daily_historical_data["Return"]

    def _get_risk_free_rate(self, period: str) -> pd.DataFrame:
        """
        The risk free return per period of each ticker (and the Benchmark) on its own
        calendar, see `financetoolkit.risk.helpers.get_risk_free_rate_per_ticker`.
        """
        return get_risk_free_rate_per_ticker(
            self._annualized_risk_free_rate_data, self._historical_data, period
        )

    def _add_excess_return(self, period: str) -> pd.DataFrame:
        """
        The daily or intraday historical data with an "Excess Return" block, the data the
        within-period calculations nest.

        Args:
            period (str): "daily" or "intraday".

        Returns:
            pd.DataFrame: The historical data with its "Excess Return" columns; intraday data
            stays empty without intraday bars.
        """
        if period == "intraday":
            intraday_historical_data = self._historical_data["intraday"]
            if intraday_historical_data.empty:
                return intraday_historical_data
            return self._add_intraday_excess_return(intraday_historical_data.copy())

        # Historical data supplied with an "Excess Return" block of its own gets the one of this
        # risk free rate instead, as the intraday data does: two blocks would duplicate every ticker.
        daily_historical_data = self._historical_data["daily"].drop(
            columns="Excess Return", level=0, errors="ignore"
        )
        # Each ticker earns the risk free rate per observation of its own calendar: a
        # trading day of it per return, or the calendar days since its previous return
        # for a ticker that trades on weekends.
        excess_return = (
            daily_historical_data["Return"] - self._risk_free_rate_data["daily"]
        )
        excess_return.columns = pd.MultiIndex.from_product(
            [["Excess Return"], excess_return.columns]
        )

        return pd.concat([daily_historical_data, excess_return], axis=1)

    def _add_intraday_excess_return(self, intraday_data: pd.DataFrame) -> pd.DataFrame:
        """
        Add an "Excess Return" block to the intraday data, the return of each bar minus
        the risk free rate earned over one bar, so the within-period ratios (Sharpe,
        Sortino, ...) also work on the intraday bars within a day.

        The per-bar rate spreads the daily risk free rate of the bar's day over the
        median number of bars in a trading day:

            - Bar Risk Free Rate = (1 + Daily Risk Free Rate)^(1 / Bars per Day) - 1

        Days without a daily rate (e.g. a bar on a day the treasury data has no
        quote) take the most recent earlier rate.

        Args:
            intraday_data (pd.DataFrame): The intraday historical data, PeriodIndexed.

        Returns:
            pd.DataFrame: The intraday data with its "Excess Return" columns.
        """
        intraday_data = intraday_data.drop(
            columns="Excess Return", level=0, errors="ignore"
        )
        bars = to_period_index(intraday_data.index)
        bar_days = bars.asfreq("D")
        bars_per_day = float(pd.Series(1, index=bars).groupby(bar_days).size().median())

        # The bars of a day share the risk free rate of the dates of the daily returns.
        daily_rate = (
            get_risk_free_rate_per_date(
                self._annualized_risk_free_rate_data["daily"], self._daily_returns
            )
            if not self._daily_returns.empty
            else convert_annualized_rate_to_period(
                self._annualized_risk_free_rate_data["daily"], "daily"
            )
        ).sort_index()
        daily_rate = daily_rate[~daily_rate.index.duplicated(keep="last")]
        bar_rate = (1 + daily_rate.reindex(bar_days, method="ffill")) ** (
            1 / bars_per_day
        ) - 1

        excess_return = intraday_data["Return"].sub(bar_rate.to_numpy(), axis=0)
        excess_return.columns = pd.MultiIndex.from_product(
            [["Excess Return"], excess_return.columns]
        )

        return pd.concat([intraday_data, excess_return], axis=1)

    def _get_observations_per_year(self, period: str) -> pd.Series:
        """
        The number of observations in a year of the returns nested within `period`, per
        ticker, used to annualize a ratio computed from them. Those are daily returns: 252 a
        year for a ticker that trades on trading days, and the observations per year of its
        365 for a ticker that also trades on weekends, such as a cryptocurrency
        (see `financetoolkit.risk.helpers.get_observations_per_year`). For
        period="daily" and "intraday", which nest the intraday bars, a year holds those days
        times the median number of bars per day.

        Args:
            period (str): The period whose within-period observations are annualized.

        Returns:
            pd.Series: The number of within-period observations per year, indexed by ticker.
        """
        observations_per_year = (
            get_observations_per_year(self._daily_returns)
            if not self._daily_returns.empty
            else pd.Series(
                float(PERIODS_PER_YEAR["daily"]), index=self._tickers_with_returns
            )
        )

        if (
            period not in ("daily", "intraday")
            or self._historical_data["intraday"].empty
        ):
            return observations_per_year

        bars = self._get_within_historical_data(period).index.get_level_values(1)
        bars_per_day = (
            pd.Series(1, index=bars).groupby(bars.asfreq("D")).size().median()
        )

        return observations_per_year * float(bars_per_day)

    def _get_ratio_observations_per_year(
        self,
        period: str,
        rolling: int | None,
        columns: pd.Index,
        relative: bool = False,
    ) -> pd.Series:
        """
        The observations in a year of the returns a Sharpe or Sortino ratio is computed from,
        per ticker, to annualize it with: the periods in a year for a rolling ratio (the daily
        observations of each ticker for period="daily", as a ticker trading on weekends has
        more), the daily (or intraday) returns within each period otherwise.

        Args:
            period (str): The period of the ratio.
            rolling (int | None): The rolling window, None for a ratio per period.
            columns (pd.Index): The tickers of the ratio.
            relative (bool): Whether the ratio is measured against the benchmark, over the dates both
                trade: a cryptocurrency next to a stock index has 252 such dates a year, not 365.

        Returns:
            pd.Series: The observations per year, indexed by ticker.
        """
        if rolling:
            observations_per_year = (
                get_observations_per_year(self._daily_returns)
                if period == "daily"
                else pd.Series(float(PERIODS_PER_YEAR[period]), index=columns)
            )
        else:
            observations_per_year = self._get_observations_per_year(period)

        observations_per_year = pd.Series(observations_per_year)

        if relative and self._benchmark_name in observations_per_year.index:
            observations_per_year = observations_per_year.clip(
                upper=float(observations_per_year[self._benchmark_name])
            )

        return observations_per_year.reindex(columns).fillna(
            float(PERIODS_PER_YEAR["daily"])
        )

    def _get_window_return(
        self,
        returns: pd.DataFrame,
        period: str,
        rolling: int,
        excess: bool = False,
        annualized: bool = False,
    ) -> pd.DataFrame:
        """
        The return compounded over every rolling window of `rolling` returns of `period`, each
        ticker over its own returns: less the risk free return compounded over the same
        periods with `excess`, the way the return of a period is less that of the risk free
        rate, and annualized with the periods in a year with `annualized`.
        """
        window_return = performance_model.get_returns(returns, period, window=rolling)

        if excess:
            # The risk free rate only of the periods the ticker has a return, so both windows hold the same periods.  # noqa: E501
            risk_free_rate = (
                self._risk_free_rate_data[period][returns.columns]
                .reindex(returns.index)
                .where(returns.notna())
            )
            window_return = window_return - performance_model.get_returns(
                risk_free_rate, period, window=rolling
            )

        if annualized:
            window_return = (1 + window_return) ** (
                self._get_ratio_observations_per_year(
                    period, rolling, returns.columns
                ).to_numpy()
                / rolling
            ) - 1

        return window_return

    def _get_whole_sample_returns(
        self, benchmark: bool = False
    ) -> tuple[pd.DataFrame | pd.Series, pd.Series | float]:
        """
        The daily returns over the date range and their annualized return over that whole
        sample (see `performance_model.get_annualized_return`), the inputs of the reference
        libraries' Calmar, Sterling and Active Premium. Each ticker is annualized with the
        observations in a year of its own calendar, 252 or 365 for one that trades on
        weekends.

        Args:
            benchmark (bool, optional): Whether to return the benchmark instead of the
                tickers. Defaults to False.

        Returns:
            tuple: The daily returns and their annualized return.
        """
        daily_returns = self._get_column(
            "daily", "Return", within_period=False, benchmark=benchmark
        ).loc[self._start_date : self._end_date]

        return daily_returns, performance_model.get_annualized_return(
            daily_returns, get_observations_per_year(daily_returns)
        )

    def _get_benchmark_volatility(
        self, period: str, rolling: int | None
    ) -> pd.Series | pd.DataFrame:
        """
        The volatility of the benchmark per period, the systematic risk of the modified Treynor
        ratio and the alternative Jensen's alpha divided by Beta: the standard deviation of its
        daily returns within each period scaled to the period (see
        `financetoolkit.risk.risk_model.get_volatility`), or of its period returns over the
        rolling window.

        Args:
            period (str): The period of the ratio.
            rolling (int | None): The rolling window, None for a ratio per period.

        Returns:
            pd.Series | pd.DataFrame: The benchmark volatility, indexed by period, with a column per
            ticker for a ratio per period (see `_get_benchmark_per_ticker`).
        """
        if rolling:
            return self._get_benchmark_per_ticker(period).rolling(rolling).std()

        return get_volatility(self._get_benchmark_per_ticker("daily"), period)

    def _get_downside_deviation(
        self,
        period: str,
        column: str,
        minimum_acceptable_return: float = 0.0,
        benchmark: bool = False,
    ) -> pd.DataFrame | pd.Series:
        """
        The downside deviation of the daily returns within each period below a minimum
        acceptable return, scaled to the period like a volatility: times the square root of
        the daily returns in a period (252 a year, 365 for a ticker that trades on weekends,
        see `financetoolkit.risk.helpers.get_days_per_period`).

        Args:
            period (str): The period to measure the downside deviation over.
            column (str): "Return" or "Excess Return", the latter for a downside deviation
                below the risk-free rate.
            minimum_acceptable_return (float, optional): The minimum acceptable return per
                day. Defaults to 0.0.
            benchmark (bool, optional): Whether to return the benchmark instead of the
                tickers. Defaults to False.

        Returns:
            pd.DataFrame | pd.Series: The downside deviation per period (and ticker).
        """
        within_returns = self._get_column(
            period, column, within_period=True, benchmark=benchmark
        )
        downside_deviation = get_downside_deviation(
            within_returns.to_frame() if benchmark else within_returns,
            minimum_acceptable_return,
        )
        # The calendar of each ticker, which the daily returns hold.
        days_per_period = get_days_per_period(
            self._get_column(
                "daily", "Return", within_period=False, benchmark=benchmark
            ),
            period,
        )
        downside_deviation = downside_deviation * np.sqrt(days_per_period)

        return downside_deviation.iloc[:, 0] if benchmark else downside_deviation

    def _get_within_historical_data(self, period: str) -> pd.DataFrame:
        """
        The within-period historical data for `period`, with the one impossible
        combination turned into a clear error: a single day only nests observations
        when intraday data was fetched, so without it the daily entry does not exist
        and a plain lookup would surface as an unhelpful KeyError. Guarding at the
        access point (rather than per method) keeps the rolling code paths, which
        read the regular historical data, free to use period="daily".
        """
        if period == "daily" and self._historical_data["intraday"].empty:
            raise InvalidArgumentError(
                "Intraday data is required for within-period daily calculations. "
                "Initialise the Toolkit with an intraday_period to use period='daily' here."
            )

        return self._within_historical_data[period]

    def _get_matrix_returns(self, period: str) -> pd.DataFrame:
        """
        The daily returns of the Covariance and Correlation Matrix, which the model compounds per
        period for every pair, as `get_returns` does, so the first period of the range has a return
        too: the close-to-close Return of the period data has no close before it to start from.
        A warning is logged when the date range holds fewer than three periods: a yearly default
        over a few years leaves a handful of points per pair, or none (a matrix of NaN).
        """
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._historical_data["daily"]["Return"].loc[
            self._start_date : self._end_date
        ]
        observations = len(
            (
                returns
                if period == "daily"
                else performance_model.get_returns(returns, period)
            ).dropna(how="all")
        )

        if observations < MINIMUM_MATRIX_OBSERVATIONS:
            logger.warning(
                "There are %s %s returns between %s and %s, too few for a covariance or correlation. "  # noqa: E501
                "Use a longer date range or a higher frequency period than %s.",
                observations,
                period,
                self._start_date,
                self._end_date,
                period,
            )

        return returns

    def _get_column(
        self, period: str, column: str, within_period: bool, benchmark: bool = False
    ) -> pd.DataFrame | pd.Series:
        """
        The `column` slice for the tickers (a DataFrame) or the benchmark (a Series),
        memoized per (period, column, `within_period`, benchmark) pair -- see
        `_data_cache` in `__init__`. Within-period lookups go through
        `_get_within_historical_data` so the daily-without-intraday error still
        surfaces from the call site that asked for it.
        """
        key = (period, column, within_period, benchmark)

        if key not in self._data_cache:
            frame = (
                self._get_within_historical_data(period)
                if within_period
                else self._historical_data[period]
            )
            columns = frame.loc[:, column]
            # The Return of a period compounds the daily returns within it, as get_returns
            # does, so the first period of the range has one too: the close-to-close Return
            # of the period data has no close before the first period to start from.
            if column == "Return" and not within_period and period != "daily":
                columns = performance_model.get_returns(
                    self._historical_data["daily"]["Return"].loc[
                        self._start_date : self._end_date
                    ],
                    period,
                )[columns.columns]
            self._data_cache[key] = columns[
                self._benchmark_name if benchmark else self._tickers_with_returns
            ]

        return self._data_cache[key]

    def _get_benchmark_per_ticker(self, period: str) -> pd.DataFrame:
        """
        The Return of the benchmark per period next to each ticker: its daily returns compounded
        from the first to the last return of that ticker. A ticker that listed (or stopped trading)
        within a period is then compared with the benchmark over the dates it traded instead of the
        whole period, as the risk free rate and the Active Premium are. It is the benchmark's own
        Return for every period the ticker traded throughout.

        Args:
            period (str): The period to compound the daily returns over.

        Returns:
            pd.DataFrame: The benchmark returns, one column per ticker.
        """
        returns = self._get_column("daily", "Return", within_period=False)
        benchmark_returns = self._get_column(
            "daily", "Return", within_period=False, benchmark=True
        )

        # From the first to the last return of each ticker, gaps in between included; a ticker
        # without any return has no benchmark return at all.
        traded = returns.ffill().notna() & returns.bfill().notna()
        benchmark_per_ticker = pd.DataFrame(
            {ticker: benchmark_returns for ticker in returns.columns},
            index=returns.index,
        ).where(traded)

        if period == "daily":
            return benchmark_per_ticker

        return performance_model.get_returns(
            benchmark_per_ticker.loc[self._start_date : self._end_date], period
        )

    def _get_whole_periods(self, period: str) -> pd.DataFrame:
        """
        Whether each ticker traded through each period, so that the benchmark next to it
        (see `_get_benchmark_per_ticker`) covers that whole period.

        Args:
            period (str): The period the returns are compounded over.

        Returns:
            pd.DataFrame: True per period and ticker when no benchmark return falls before the
            ticker's first or after its last return.
        """
        returns = self._get_column("daily", "Return", within_period=False)
        benchmark_returns = self._get_column(
            "daily", "Return", within_period=False, benchmark=True
        )

        traded = returns.ffill().notna() & returns.bfill().notna()
        missed = ~traded & benchmark_returns.notna().to_numpy().reshape(-1, 1)

        if period == "daily":
            return ~missed

        missed = missed.loc[self._start_date : self._end_date]

        return ~missed.groupby(get_period_labels(missed.index, period)).any()

    @handle_errors
    @log_each_message_once()
    def collect_all_metrics(
        self,
        period: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate all performance metrics in one table: the Alpha, Beta, CAPM and the risk-adjusted
        return ratios of every ticker, to compare the tickers on each of them side by side.

        A performance overview puts the main measures of return and risk of every ticker in one table. It starts
        with how a ticker relates to its benchmark: the Alpha it earned above it, its Beta and the return the Capital
        Asset Pricing Model (CAPM) expects for that Beta. It then adds the risk-adjusted return ratios, such as the
        Sharpe, Sortino, Treynor, Calmar and Omega ratios, the capture ratios, the Tracking Error and the
        Information Ratio, and the return and excess return of each period.

        No single measure tells the whole story. One ratio judges the return against the volatility, another
        against the losses only or against the deepest drawdown, so a ticker can rank first on one and last on
        another. Reading them side by side shows where the tickers differ and which kind of risk drives the result.

        Data source:
        - FinancialModelingPrep, Stock Price and Volume Data (historical-price-eod/full):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-full
        - FinancialModelingPrep, Dividend Adjusted Price Chart (historical-price-eod/dividend-adjusted):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-price-eod-dividend-adjusted
        - FinancialModelingPrep, Dividends Company (dividends):
          https://site.financialmodelingprep.com/developer/docs/stable/dividends-company
        - Yahoo Finance, historical prices (Ticker.history):
          https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.history.html

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Performance metrics calculated based on the specified parameters, with a
            Multi Index of (metric, ticker) as the columns. For a single-ticker Toolkit the ticker
            level is dropped. `Returns` and `Excess Return` are only included when `period` is not
            "daily".

        Notes:
        - The method calculates various performance metrics for each asset in the Toolkit instance.
        - Related measures: `get_alpha`, `get_beta`, `get_capital_asset_pricing_model`, `get_sharpe_ratio`,
          `get_sortino_ratio`, `get_treynor_ratio`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.collect_all_metrics().xs("AAPL", level=1, axis=1)
        ```

        Which returns:

        |      |   Alpha |   Beta |    CAPM |   Jensen's Alpha |   Treynor Ratio |   Sharpe Ratio |   Safety-First Ratio |   Sortino Ratio |   Upside Potential Ratio |   Ulcer Performance Index |   Calmar Ratio |   Sterling Ratio |   Burke Ratio |   Pain Ratio |   Omega Ratio |   Kappa Ratio |   Gain to Pain Ratio |   d Ratio |   Prospect Ratio |   Win Rate |   Upside Capture Ratio |   Downside Capture Ratio |   M2 Ratio |   Omega Excess Return |   Tracking Error |   Information Ratio |   Appraisal Ratio |   STARR Ratio |   Rachev Ratio |   Returns |   Excess Return |
        |:-----|--------:|-------:|--------:|-----------------:|----------------:|---------------:|---------------------:|----------------:|-------------------------:|--------------------------:|---------------:|-----------------:|--------------:|-------------:|--------------:|--------------:|---------------------:|----------:|-----------------:|-----------:|-----------------------:|-------------------------:|-----------:|----------------------:|-----------------:|--------------------:|------------------:|--------------:|---------------:|----------:|----------------:|
        | 2021 |  0.0756 | 1.3195 |  0.398  |          -0.0173 |          0.2776 |         0.0858 |               0.0894 |          0.1289 |                   0.642  |                    4.7492 |         2.0464 |           1.7511 |        0.2998 |       6.0746 |        1.2629 |        0.0942 |               0.2629 |    0.6913 |          -0.5054 |     0.494  |                 1.3706 |                   1.4316 |     0.2036 |                0.3377 |           0.0118 |              0.0267 |           -0.095  |        0.6857 |         0.9961 |    0.3806 |          0.3663 |
        | 2022 | -0.0823 | 1.3027 | -0.2457 |          -0.0184 |         -0.2253 |        -0.0483 |              -0.0431 |         -0.0676 |                   0.5071 |                   -1.7999 |        -0.87   |          -0.6544 |       -0.1136 |      -1.9984 |        0.8941 |       -0.0521 |              -0.1059 |    1.2511 |          -0.7774 |     0.4781 |                 1.3037 |                   1.3243 |    -0.1699 |               -0.3974 |           0.0115 |             -0.025  |           -0.1105 |       -0.4074 |         1.0649 |   -0.264  |         -0.2935 |
        | 2023 |  0.2283 | 1.1139 |  0.2871 |           0.203  |          0.4045 |         0.1191 |               0.1312 |          0.1843 |                   0.6867 |                    8.175  |         3.282  |           2.6653 |        0.517  |      12.346  |        1.4108 |        0.1286 |               0.4108 |    0.5519 |          -0.4187 |     0.588  |                 1.1755 |                   0.9847 |     0.3297 |                0.4572 |           0.009  |              0.0797 |            1.4414 |        1.0738 |         1.0942 |    0.4901 |          0.4505 |
        | 2024 |  0.0582 | 0.9687 |  0.2424 |           0.0646 |          0.2732 |         0.0701 |               0.0815 |          0.1072 |                   0.6117 |                    4.1633 |         1.9997 |           1.457  |        0.2623 |       5.4831 |        1.251  |        0.0767 |               0.251  |    0.6136 |          -0.5007 |     0.504  |                 1.1048 |                   1.0687 |     0.1891 |                0.2688 |           0.0121 |              0.0208 |            0.3379 |        0.5637 |         1.1444 |    0.3071 |          0.2646 |
        | 2025 | -0.0867 | 1.2551 |  0.2114 |          -0.1209 |          0.0379 |         0.0189 |               0.027  |          0.0283 |                   0.4827 |                    0.3943 |         0.2913 |           0.3806 |        0.0249 |       0.4983 |        1.0903 |        0.0187 |               0.0903 |    0.8331 |          -0.5231 |     0.472  |                 1.015  |                   1.1072 |     0.0715 |                0.0073 |           0.0139 |             -0.0126 |           -0.5667 |        0.0659 |         1.0731 |    0.0905 |          0.0476 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        rounding = rounding if rounding is not None else self._rounding

        performance_metrics = {
            "Alpha": self.get_alpha(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Beta": self.get_beta(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "CAPM": self.get_capital_asset_pricing_model(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Jensen's Alpha": self.get_alpha(
                period=period,
                method="jensen",
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Treynor Ratio": self.get_treynor_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Sharpe Ratio": self.get_sharpe_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Safety-First Ratio": self.get_safety_first_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Sortino Ratio": self.get_sortino_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Upside Potential Ratio": self.get_upside_potential_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Ulcer Performance Index": self.get_ulcer_performance_index(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Calmar Ratio": self.get_calmar_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Sterling Ratio": self.get_sterling_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Burke Ratio": self.get_burke_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Pain Ratio": self.get_pain_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Omega Ratio": self.get_omega_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Kappa Ratio": self.get_kappa_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Gain to Pain Ratio": self.get_gain_to_pain_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "d Ratio": self.get_d_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Prospect Ratio": self.get_prospect_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Win Rate": self.get_win_rate(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Upside Capture Ratio": self.get_upside_capture_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Downside Capture Ratio": self.get_downside_capture_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "M2 Ratio": self.get_m2_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Omega Excess Return": self.get_omega_excess_return(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Tracking Error": self.get_tracking_error(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Information Ratio": self.get_information_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Appraisal Ratio": self.get_appraisal_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "STARR Ratio": self.get_starr_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
            "Rachev Ratio": self.get_rachev_ratio(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            ),
        }

        if period != "daily":
            performance_metrics["Returns"] = self.get_returns(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            )
            performance_metrics["Excess Return"] = self.get_excess_return(
                period=period,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            )

        performance_metrics = pd.concat(performance_metrics, axis=1)

        if len(self._tickers) == 1:
            performance_metrics = performance_metrics.xs(
                self._tickers[0], level=1, axis=1
            )

        return performance_metrics

    @handle_portfolio
    @handle_errors
    def get_beta(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "ols",
            "blume",
            "vasicek",
            "dimson",
            "scholes_williams",
            "upside",
            "downside",
            "frazzini_pedersen",
            "fama",
        ] = "ols",
        lags: int = 1,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Beta: how strongly an asset's returns move with those of the benchmark, the
        systematic risk that diversification cannot remove.

        Beta is how strongly an asset tends to move with the market: the slope of its returns on those of a
        benchmark such as the S&P 500. It answers how much market risk the asset carries, the risk that
        diversification cannot remove.

        In the Capital Asset Pricing Model (CAPM) of Sharpe, Lintner and Mossin this is the only risk that earns a
        premium, so Beta sets the return investors require and enters the cost of equity. Every estimate rests on a
        sample of returns and moves from one window to the next, which is why the estimators differ in how they deal
        with estimation noise, late reactions to the market and asymmetry between rising and falling markets.

        The Ordinary Least Squares Beta (OLS Beta) is the textbook Beta: the slope of the least squares regression of
        the asset returns on the benchmark returns.

        The formula for the Ordinary Least Squares Beta is as follows:

        - Beta = cov(R_a, R_m) / var(R_m)

        Where $$R_a$$ are the returns of the asset and $$R_m$$ those of the benchmark over the same dates, for example the
        daily returns within a year for a yearly Beta. Each period's Beta comes from the daily returns within that
        period, so a yearly figure rests on about 250 observations and can swing with a single turbulent month; monthly
        returns over a rolling window of 36 give a steadier estimate. A stock that trades
        thinly or reacts to the market a day late gets too low an Ordinary Least Squares Beta, as part of its reaction
        falls on the next day.

        Beta is read against 1, the benchmark's own Beta: above 1 the asset tends to amplify market moves, below 1
        to dampen them, and a negative Beta means it tends to move against the market. A Beta close to zero can come
        from a low correlation with the market rather than from low volatility, so it is worth checking both before
        calling a stock defensive.

        The Blume Adjusted Beta pulls the Ordinary Least Squares Beta a third of the way towards 1. Blume (1971)
        found that Betas estimated in one window drift towards 1 in the next, about a third of the way, as an extreme
        estimate is partly noise. The adjustment forecasts that drift.

        The formula for the Blume Adjusted Beta is as follows:

        - Beta_Blume = 0.67 * Beta_OLS + 0.33

        Where $$Beta_OLS$$ is the Ordinary Least Squares Beta, the covariance of the asset and benchmark returns over the
        variance of the benchmark returns.

        Read the Blume Adjusted Beta as the Ordinary Least Squares Beta moved a third of the way towards 1: an
        estimate above 1 comes down and one below 1 comes up, and the ranking of the assets does not change. It is
        built to forecast the next window's Beta rather than to describe this one, so judge it against the Beta that
        follows.

        The Vasicek Beta shrinks the Ordinary Least Squares Beta towards the average Beta of the assets, by how
        uncertain the estimate is. Vasicek (1973) treated the Beta of an asset as a draw from the Betas of all assets
        (the prior) and combined it with the asset's own estimate in a Bayesian way, so a noisy estimate moves further
        towards the average than a precise one, where the Blume Adjusted Beta moves every estimate by the same fraction.

        The formula for the Vasicek Beta first takes the uncertainty of the $$Ordinary Least Squares Beta Beta_OLS$$, the
        squared standard error SE^2 of the slope, from the residuals $$e_t$$ of the regression of the asset returns
        $$R_a$$ on the benchmark returns $$R_m$$ over the n dates:

        - SE^2 = sum(t=1..n, e_t^2) / ((n - 2) * sum(t=1..n, (R_{m,t} - mean(R_m))^2))

        It then weighs $$Beta_OLS$$ against the prior mean $$Beta_prior$$ by the precisions, with $$sigma_prior^2$$ the
        variance of the prior:

        - Beta_Vasicek = (sigma_prior^2 * Beta_OLS + SE^2 * Beta_prior) / (sigma_prior^2 + SE^2)

        Where $$Beta_prior$$ and $$sigma_prior^2$$ are the mean and the sample variance of the Ordinary Least Squares
        Betas of the assets over the same period. A Beta estimated from few or noisy returns ends up close to the average
        of the assets, one estimated precisely stays close to its own value.

        Read a Vasicek Beta between the Ordinary Least Squares Beta and the average Beta of the assets: the more an
        estimate is pulled towards that average, the less its own sample was trusted. The gap to the Ordinary Least
        Squares Beta therefore reflects how noisy the estimate is rather than a change in the market risk of the asset,
        so compare the two instead of reading the Vasicek Beta against 1. With fewer than two assets there is no set of
        other betas to average over, and the prior becomes a Beta of 1 with a variance of 0.25, which pulls the estimate
        towards the market.

        The Dimson Beta adds the slopes on the benchmark returns of the periods before and after to the slope on the
        same period. Dimson (1979) showed that shares that trade infrequently react to market news with a delay, so
        their prices only catch up in later periods and the Ordinary Least Squares Beta understates their market risk;
        summing the slopes collects the delayed part of the reaction.

        The formula for the Dimson Beta starts from a multiple regression of the asset return $$R_{a,t}$$ of every date t
        on the benchmark returns $$R_{m,t+k}$$ from L periods before ($$k = -L$$) to L periods after ($$k = L$$), with
        intercept a, slopes $$b_k$$ and residual $$e_t$$:

        - R_{a,t} = a + sum(k=-L..L, b_k * R_{m,t+k}) + e_t

        The Dimson Beta is the sum of those slopes:

        - Beta_Dimson = sum(k=-L..L, b_k)

        Read the Dimson Beta against the Ordinary Least Squares Beta: the gap is the slope on the lagged and leading
        benchmark returns, the part of the reaction that arrives late. For a liquid stock those slopes are close to
        zero and the two Betas are close; a Dimson Beta well above the Ordinary Least Squares Beta points to a
        delayed reaction. Only the leads and lags set by the number of lags are summed, so a reaction that takes
        longer than that is not captured.

        The Scholes-Williams Beta corrects for nonsynchronous trading with three simple regressions. Scholes and Williams
        (1977) showed that the slopes on the previous, the same and the next benchmark return, divided by one plus twice
        the autocorrelation of the benchmark, give a consistent Beta when prices are recorded at different times than the
        market's.

        The formula for the Scholes-Williams Beta starts from three simple slopes of the asset return $$R_{a,t}$$ on the
        benchmark return $$R_m$$ of the previous, the same and the next period:

        - Beta_lag = cov(R_{a,t}, R_{m,t-1}) / var(R_{m,t-1})
        - Beta_0 = cov(R_{a,t}, R_{m,t}) / var(R_{m,t})
        - Beta_lead = cov(R_{a,t}, R_{m,t+1}) / var(R_{m,t+1})

        It adds them up and divides by one plus twice $$rho_m$$, the first-order autocorrelation of the benchmark returns:

        - Beta_SW = (Beta_lag + Beta_0 + Beta_lead) / (1 + 2 * rho_m)

        Read the Scholes-Williams Beta against the Ordinary Least Squares Beta: the lagged and leading slopes carry
        the late part of the reaction, so a value above the Ordinary Least Squares Beta points to a delayed
        reaction, as with the Dimson Beta. The sum is divided by one plus twice the benchmark's autocorrelation, so
        a positively autocorrelated benchmark shrinks the estimate; that is a correction for timing, not a change in
        risk.

        The Upside Beta is the Ordinary Least Squares Beta over the periods in which the benchmark rose only. Together
        with the Downside Beta it shows whether an asset follows the market more closely in one direction than in the
        other, which a single Beta averages away.

        The formula for the Upside Beta is as follows:

        - Beta_up = cov(R_a, R_m) / var(R_m)

        Where $$R_a$$ are the returns of the asset and $$R_m$$ those of the benchmark, both taken over the periods in
        which the benchmark return was positive only.

        Read the Upside Beta as the asset's market exposure on the days the market rose: a higher value means it
        takes part in rising markets more strongly. Each half holds fewer observations than the full sample, so a
        gap between the Upside and Downside Betas can be noise; one that holds over several windows is more telling.

        The Downside Beta is the Ordinary Least Squares Beta over the periods in which the benchmark fell only. Bawa and
        Lindenberg (1977) built an asset pricing model on downside risk alone, and Ang, Chen and Xing (2006) found that
        stocks that fall more with the market than they rise with it earn higher average returns, a premium for downside
        risk that the ordinary Beta does not capture.

        The formula for the Downside Beta is as follows:

        - Beta_down = cov(R_a, R_m) / var(R_m)

        Where $$R_a$$ are the returns of the asset and $$R_m$$ those of the benchmark, both taken over the periods in
        which the benchmark return was negative only.

        Read the Downside Beta as the exposure on the days the market fell: a value above the Upside Beta means the
        asset falls harder in down markets than it rises in up markets. Both halves hold fewer observations than the
        full sample, so both are noisier than the Ordinary Least Squares Beta.

        The Frazzini-Pedersen Beta is the Beta of the betting against beta factor of Frazzini and Pedersen (2014): a
        correlation with the benchmark over five years times the ratio of the volatilities over one year, shrunk towards
        1. Correlations move more slowly than volatilities, hence the longer window for the correlation, and three-day
        returns allow for a late reaction to the market.

        The formula for the Frazzini-Pedersen Beta starts from a time series Beta, the correlation rho of the overlapping
        three-day log returns $$x_a$$ and $$x_m$$ of the asset and the benchmark over the last five years, times the ratio
        of the standard deviations $$sigma_a$$ and $$sigma_m$$ of their daily log returns over the last year:

        - Beta_TS = rho(x_a, x_m) * sigma_a / sigma_m

        It then shrinks that Beta towards 1, the average Beta of all stocks, with a weight of 0.6 on the estimate:

        - Beta_FP = 0.6 * Beta_TS + 0.4

        Read the Frazzini-Pedersen Beta as the Beta the betting against beta factor uses: a high value means the
        asset is treated as a high-Beta stock, the kind the factor sells against the low-Beta stocks it buys. The
        0.4 weight on 1 pulls every value towards the market Beta, so the values differ less than the time series
        Beta and are best compared as a ranking.

        Frazzini and Pedersen found that stocks with a low Beta earned more, and those with a high Beta less, than the
        Capital Asset Pricing Model predicts, as investors who cannot borrow buy high-Beta stocks for leverage. The
        Beta is an estimate at a date from the daily returns up to it, so it needs years of history before its first
        value.

        The Fama Beta is the Beta the asset would have if it moved perfectly with the benchmark: its total risk in units
        of market risk. Fama (1972) used it to split a portfolio's return for selectivity into net selectivity and the
        return the portfolio needs for being undiversified.

        The formula for the Fama Beta is as follows:

        - Beta_Fama = sigma_a / sigma_m

        Where $$sigma_a$$ and $$sigma_m$$ are the standard deviations of the asset and benchmark returns over the same
        dates. It equals the Ordinary Least Squares Beta divided by the correlation of the two, so it is never below the
        absolute value of that Beta and is far above it for an asset with a low correlation to the market.

        Read the Fama Beta as the asset's total risk in units of market risk: 1 means its standard deviation equals
        the market's, above 1 it is more volatile than the market and below 1 less. It carries no sign, so a
        negative correlation with the market gives the same value as a positive one; read it next to the Ordinary
        Least Squares Beta for the direction.

        For more information, see the following sources:

        - Blume Adjusted Beta: Blume, M.E. (1971). "On the Assessment of Risk." Journal of Finance, 26(1), 1-10.
        - Vasicek Beta, Frazzini-Pedersen Beta: Vasicek, O.A. (1973). "A Note on Using Cross-Sectional Information in
        Bayesian Estimation of Security Betas." Journal of Finance, 28(5), 1233-1239.
        - Dimson Beta: Dimson, E. (1979). "Risk Measurement When Shares Are Subject to Infrequent Trading." Journal of
        Financial Economics, 7(2), 197-226.
        - Scholes-Williams Beta: Scholes, M. and Williams, J. (1977). "Estimating Betas from Nonsynchronous Data."
        Journal of Financial Economics, 5(3), 309-327.
        - Downside Beta: Bawa, V.S. and Lindenberg, E.B. (1977). "Capital Market Equilibrium in a Mean-Lower Partial
        Moment Framework." Journal of Financial Economics, 5(2), 189-200.
        - Upside Beta, Downside Beta: Ang, A., Chen, J. and Xing, Y. (2006). "Downside Risk." Review of Financial
        Studies, 19(4), 1191-1239.
        - Frazzini-Pedersen Beta: Frazzini, A. and Pedersen, L.H. (2014). "Betting Against Beta." Journal of Financial
        Economics, 111(1), 1-25.
        - Fama Beta: Fama, E.F. (1972). "Components of Investment Performance." Journal of Finance, 27(3), 551-567.
        - Fama Beta: Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition,
        John Wiley & Sons.
        - Ordinary Least Squares Beta: Sharpe, W.F. (1964). "Capital Asset Prices: A Theory of Market Equilibrium
        under Conditions of Risk." Journal of Finance, 19(3), 425-442.
        - Ordinary Least Squares Beta: Lintner, J. (1965). "The Valuation of Risk Assets and the Selection of Risky
        Investments in Stock Portfolios and Capital Budgets." Review of Economics and Statistics, 47(1), 13-37.
        - Ordinary Least Squares Beta: Mossin, J. (1966). "Equilibrium in a Capital Asset Market." Econometrica, 34(4),
        768-783.

        Also known as:
        - Ordinary Least Squares Beta: OLS Beta, market beta, CAPM beta
        - Blume Adjusted Beta: Blume Beta, adjusted Beta, Bloomberg adjusted Beta
        - Vasicek Beta: Bayesian Beta, shrinkage Beta
        - Dimson Beta: aggregated coefficients Beta, lead-lag Beta
        - Scholes-Williams Beta: nonsynchronous trading Beta
        - Upside Beta: up-market Beta, bull Beta
        - Downside Beta: down-market Beta, bear Beta
        - Frazzini-Pedersen Beta: betting against beta, BAB Beta
        - Fama Beta: total risk Beta, Fama's beta

        Shares similar logic:
        - empyrical, roll_alpha_beta (Ordinary Least Squares Beta): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1058
        - PerformanceAnalytics (R), CAPM.beta (Ordinary Least Squares Beta): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L89
        - empyrical, beta (Ordinary Least Squares Beta): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1314

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If you select
                period = 'monthly' and set rolling to 12 you obtain the rolling 12-month Beta. At least 2. Defaults to None.
            method (str, optional): The estimator of the Beta. Options are: "ols" (Ordinary Least Squares Beta,
                the covariance over the benchmark variance), "blume" (Blume Adjusted Beta, pulled a third of the
                way towards 1), "vasicek" (Vasicek Beta, shrunk towards the mean Beta of the tickers),
                "dimson" (Dimson Beta, the sum of the lagged, same and leading slopes), "scholes_williams"
                (Scholes-Williams Beta, three slopes over the benchmark autocorrelation), "upside" (Upside Beta,
                the periods the benchmark rose), "downside" (Downside Beta, the periods the benchmark fell),
                "frazzini_pedersen" (Frazzini-Pedersen Beta, at the end of each period), "fama" (Fama Beta, the
                ratio of the standard deviations). Defaults to "ols".
            lags (int, optional): The number of leads and lags of the Dimson Beta. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Beta values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the Beta
        per day is then estimated from the intraday bars within each day, and with `rolling` it runs over a rolling
        window of daily returns. Without either, a single day holds one return, so the call raises an error.
        - The OLS Beta of a stock that trades thinly or reacts to the market a day late understates its market
        risk, because part of the reaction falls on the next day. Dimson and Scholes-Williams add the slopes on
        the neighbouring benchmark returns to correct for that; their leads and lags come from the full history,
        so the first day of a period uses the benchmark return of the day before.
        - Blume found that Betas move towards 1 between estimation windows by about a third. Vasicek shrinks each Beta
        in proportion to its uncertainty: the prior is the mean and sample variance (with $$n - 1$$ in the denominator) of
        the OLS Betas of the tickers in the same period, so it depends on which tickers are passed, also when tickers
        on exchanges with other holidays are each estimated on their own trading days. A single ticker gets a prior
        mean of 1 (the market's Beta) with a variance of 0.25.
        - The upside and downside Betas show asymmetric market exposure: a stock with a downside Beta above
        its upside Beta falls harder in down markets than it rises in up markets. The benchmark's direction
        picks the observations: upside uses the periods the benchmark rose, downside those it fell. The split is
        at a benchmark return of 0, where Ang, Chen and Xing (2006) split at the benchmark's mean return.
        - Every estimator needs at least three observations in a period (Dimson: more than the number of
        slopes plus one), otherwise the period is NaN.
        - The Frazzini-Pedersen Beta is the Beta of their betting against beta factor: Beta = 0.6 x ρ x σ_i / σ_m
        + 0.4, with ρ the correlation of the overlapping three-day log returns (the sum of three consecutive
        daily log returns) of the ticker and the benchmark over the last five years (1260 days, at least 750)
        and σ the standard deviations of their daily log returns over the last year (252 days, at least 120).
        Correlations move more slowly than volatilities, hence the longer window, and the three-day returns
        allow for a late reaction to the market. It is an estimate at a date from the daily returns up to
        it, so each period shows the Beta of its last day, `rolling` does not apply, and the first values
        need three years of daily returns from the start date (Frazzini, A. and Pedersen, L.H. (2014).
        "Betting Against Beta." Journal of Financial Economics, 111(1), 1-25).

        - Fama's (1972) beta, σ_asset / σ_benchmark, is the Beta the asset would have if it moved perfectly with
        the benchmark: its total risk in units of market risk. Fama's decomposition of a portfolio's return uses
        it to split the return for selectivity into net selectivity and the return the portfolio needs for
        being undiversified (Fama, E.F. (1972). "Components of Investment Performance." The Journal of Finance,
        27(3), 551-567; Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        Wiley, 2nd edition).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "TSLA", "JPM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_beta()
        ```

        Which returns:

        | Date   |   NVDA |   TSLA |    JPM |
        |:-------|-------:|-------:|-------:|
        | 2021   | 2.0431 | 1.9545 | 0.8376 |
        | 2022   | 2.2013 | 1.7403 | 0.8815 |
        | 2023   | 2.0205 | 2.2476 | 0.8718 |
        | 2024   | 2.6586 | 2.3796 | 0.8006 |
        | 2025   | 1.873  | 2.2344 | 0.9481 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if method == "frazzini_pedersen":
            if rolling:
                raise InvalidArgumentError(
                    "The Frazzini-Pedersen Beta has its own windows (five years for the correlation, one year "
                    "for the volatilities), so rolling does not apply. Please leave rolling at None."
                )
            # An estimate at a date from the daily returns up to it, so each period shows that of its last day.
            daily_beta = performance_model.get_frazzini_pedersen_beta(
                self._get_column("daily", "Return", within_period=False),
                self._get_column(
                    "daily", "Return", within_period=False, benchmark=True
                ),
            )
            beta = factor_model.sample_by_period(daily_beta, period)
        else:
            returns = self._get_column(period, "Return", within_period=not rolling)
            benchmark_returns = (
                self._get_benchmark_per_ticker(period)
                if rolling
                else self._get_column(
                    period, "Return", within_period=True, benchmark=True
                )
            )

            if method != "ols":
                beta = performance_model.get_beta_estimate(
                    returns,
                    benchmark_returns,
                    method=method,
                    lags=lags,
                    window_size=rolling,
                )
            elif rolling:
                beta = performance_model.get_beta(
                    returns, benchmark_returns, window=rolling
                )
            else:
                beta = performance_model.get_beta(returns, benchmark_returns)

        return finalize_dataset(
            dataset=beta,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_beta_implied_return(
        self,
        period: str = "daily",
        beta_window: int = 252,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Beta-Implied Return, the part of an asset's return that its Beta to the
        benchmark explains, and the Residual, the part that is the asset's own.

        The Beta-Implied Return is the part of a return that the market explains: the benchmark's return times the
        asset's Beta. What remains, the Residual, is specific to the asset: news, earnings or sector moves that the
        market as a whole did not share. When the market falls 4% and a stock with a Beta of 1.8 falls 9%, the Beta
        accounts for about 7.2% of the fall (1.8 × 4%) and the remaining 1.8% is specific to the stock. This is the
        market model of Sharpe (1963) without its intercept, the split behind event studies and return attribution,
        which reads a move against what the market alone would have produced.

        The formula for the Beta-Implied Return and the Residual is as follows:

        - Implied Return = Beta * Benchmark Return
        - Residual = Actual Return - Implied Return

        Where the Beta of each period is estimated from the daily returns over a window of trading days that ends on
        the day before the period starts. The move being explained never helps estimate the Beta that explains it, so
        the figure is what an investor could have known at the start of the period.

        Three measures put the Residual in context. The Residual Value is the Residual in money: the market value the
        asset's own move added or took away. The Residual Percentile and the Residual Largest Since measure the
        Residual against the earlier residuals, in the same way as the move significance does for the return itself.
        The Percentile is the share of the earlier residuals that were smaller in size, and Largest Since the date of
        the last residual at least as large in the same direction ("the largest stock-specific fall since"), so the
        whole history counts without being part of the result.

        The formula for these measures is as follows:

        - Residual Value = Residual * Market Cap(t-1)
        - Residual Percentile = (N_Smaller + 0.5 * N_Equal) / N_Earlier

        Where Market Cap(t-1) is the market capitalization at the previous close, $$N_Earlier$$ the number of
        residuals before the date t, $$N_Smaller$$ the number of those with $$abs(Residual(s)) < abs(Residual(t))$$ and
        $$N_Equal$$ the number with $$abs(Residual(s)) = abs(Residual(t))$$. The Residual Largest Since of a date t is
        the last earlier date s with $$Residual(s) <= Residual(t)$$ when $$Residual(t) < 0$$, and with Residual(s) >=
        Residual(t) when $$Residual(t) > 0$$.

        Read the Residual as the part of the return the market did not explain: a large residual means the asset moved
        for its own reasons in that period, while the Beta-Implied Return is what the market move alone would have
        produced. The Residual Percentile places that residual against the asset's own earlier residuals, so a value
        near one marks a move that is unusual for this stock, and the Residual Value puts the same move in money. The
        trap is that a Beta which changed during the period leaves that change in the residual, as the Beta is estimated
        before the period starts.

        Also known as: beta-adjusted return, market-implied move, idiosyncratic return, abnormal return.

        For more information, see the following sources:

        - Sharpe, W.F. (1963). "A Simplified Model for Portfolio Analysis." Management Science, 9(2),
          277-293.

        Args:
            period (str, optional): The period whose returns are explained. Options are: "daily", "weekly",
                "monthly", "quarterly", "yearly". Defaults to "daily".
            beta_window (int, optional): The number of daily returns the Beta is estimated on. Defaults
                to 252, about one year of trading days, a common length for a market model's
                estimation window that is long enough for a stable Beta and short enough to follow
                changes in the business.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The periods as rows and a MultiIndex of (measure, ticker) as columns, with the
            measures Beta, Benchmark Return, Implied Return, Actual Return, Residual, Residual Value,
            Residual Percentile and Residual Largest Since (the date as text). All returns are decimals.

        Notes:
        - Returns are total returns (Adj Close), the asset's and the benchmark's over the same period.
        - The Implied Return leaves out the risk free rate: the CAPM's expected return, Risk Free Rate +
          Beta × (Benchmark Return — Risk Free Rate), differs from it by (1 — Beta) × the risk free rate,
          a few basis points per day, and is available through `get_capital_asset_pricing_model`.
        - A period whose window has fewer than `beta_window` daily returns before it (the start of the
          data or a recent listing) has no Beta, so its Implied Return and Residual are empty. Start the
          Toolkit at least `beta_window` trading days before the first period of interest.
        - The Beta is the ordinary least squares Beta of `get_beta`, on the daily returns of the window.
        - The market cap is that of the daily `get_market_cap`: the traded split-adjusted Close
          times the weighted average diluted shares of the latest fiscal period that ended on or before
          that day, so no shares are used before their period closes. It is in the currency the ticker
          trades in, and so is the Residual Value. Without shares, as for an ETF or an index, the Residual
          Value is empty.
        - The Percentile needs a year of earlier residuals (252 days, 52 weeks or 20 periods otherwise),
          and Largest Since is empty when no earlier residual was as large, which makes the Residual the
          largest since the first residual. The residuals start `beta_window` trading days after the
          Toolkit's `start_date`, so choose an early `start_date` for a long history.
        - The Beta window holds `beta_window` trading days. With the default daily period every row explains
          one day's move; a monthly or yearly period explains that month or year with the Beta known when it
          began.
        - The Residual Value is the Residual times the market capitalization at the close before the period.
        - Related measures: `get_move_significance`, `get_beta`, `get_capital_asset_pricing_model`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NVDA", "KO", "AMD", "TSLA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2022-01-01",
            end_date="2026-11-05",
        )

        toolkit.performance.get_beta_implied_return().loc["2026-11-05"].unstack(sort=False)
        ```

        Which returns:

        |                        | NVDA              | KO               | AMD               | TSLA              |
        |:-----------------------|:------------------|:-----------------|:------------------|:------------------|
        | Beta                   | 1.8764            | -0.2779          | 3.2862            | 2.1033            |
        | Benchmark Return       | -0.0441           | -0.0441          | -0.0441           | -0.0441           |
        | Implied Return         | -0.0827           | 0.0123           | -0.1449           | -0.0927           |
        | Actual Return          | -0.0926           | -0.0007          | -0.1726           | -0.1077           |
        | Residual               | -0.0099           | -0.013           | -0.0277           | -0.015            |
        | Residual Value         | -48347376007.3639 | -5363936838.6103 | -22181189698.2545 | -20387201396.1837 |
        | Residual Percentile    | 0.422             | 0.8482           | 0.7588            | 0.4896            |
        | Residual Largest Since | 2026-11-04        | 2026-10-27       | 2026-11-04        | 2026-11-04        |
        """
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        returns = self._get_column("daily", "Return", within_period=False)

        implied_returns = performance_model.get_beta_implied_return(
            returns,
            self._get_column("daily", "Return", within_period=False, benchmark=True),
            period,
            beta_window,
        )

        # The market cap is empty (an empty Series) when no ticker has statements.
        market_cap = self._market_cap_function() if self._market_cap_function else None
        residual_value = performance_model.get_residual_value(
            implied_returns["Residual"],
            (
                market_cap.reindex(columns=returns.columns).astype(float)
                if isinstance(market_cap, pd.DataFrame) and not market_cap.empty
                else pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
            ),
            period,
        )

        measures = list(implied_returns.columns.get_level_values(0).unique())
        measures.insert(measures.index("Residual") + 1, "Residual Value")

        implied_returns = pd.concat(
            [implied_returns, pd.concat({"Residual Value": residual_value}, axis=1)],
            axis=1,
        )[pd.MultiIndex.from_product([measures, returns.columns])]

        implied_returns = implied_returns.loc[self._start_date : self._end_date]

        return apply_rounding(
            implied_returns.dropna(how="all", axis=0),
            rounding if rounding is not None else self._rounding,
        )

    @handle_portfolio
    @handle_errors
    def get_capital_asset_pricing_model(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Capital Asset Pricing Model (CAPM): the return an asset should have earned given
        its Beta and what the market returned, the yardstick its actual return is judged against.

        The Capital Asset Pricing Model (CAPM) is a financial model that determines the expected return
        of an investment, such as a stock or a portfolio of stocks, from its systematic risk and the prevailing
        risk-free rate. It shows how an asset should be priced to offer an appropriate rate of return for its level
        of risk compared to the overall market, and rests on the following key components:

            - Risk-Free Rate (Rf): This is the theoretical return an investor could earn from an investment
            with no risk of financial loss. The Toolkit takes it from the yield of a government bond.
            - Market Risk Premium (Rm - Rf): This represents the additional return of the overall market over
            a risk-free asset, the difference between the return of the market (Rm) and the risk-free rate (Rf).
            - Beta (β): Beta is a measure of an asset's or portfolio's sensitivity to market movements. It
            quantifies how much an asset's returns tend to move with the overall market. A beta of 1 indicates
            that the asset moves in line with the market, above 1 that it tends to amplify market moves and below
            1 that it tends to dampen them. A low beta can come from a low correlation with the market rather
            than a low volatility.

        The formula for the CAPM is as follows:

        - Capital Asset Pricing Model = Risk Free Rate + Beta * (Benchmark Returns - Risk Free Rate)

        Where the Benchmark Returns are the daily returns within each period compounded, so the first period of the
        date range has a value as well.

        The CAPM here uses the benchmark's realised return of each period, so the result is the return the asset
        should have earned given what the market actually did. That makes it a yardstick for Jensen's Alpha rather
        than a forward-looking expected return. A cost of equity needs an expected market risk premium instead of
        the realised one. In periods in which the benchmark
        returns less than the risk-free rate, a high-Beta asset gets a lower required return than a low-Beta one.

        Also known as: CAPM, Sharpe-Lintner CAPM.

        For more information, see the following sources:

        - Sharpe, W.F. (1964). "Capital Asset Prices: A Theory of Market Equilibrium under Conditions of
        Risk." Journal of Finance, 19(3), 425-442.
        - Lintner, J. (1965). "The Valuation of Risk Assets and the Selection of Risky Investments in Stock
        Portfolios and Capital Budgets." Review of Economics and Statistics, 47(1), 13-37.

        Shares similar logic:
        - empyrical, roll_alpha_beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1058
        - PerformanceAnalytics (R), CAPM.beta: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L89
        - empyrical, beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1314

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the Beta component of the
            calculation. If set, Beta is estimated over a rolling window of this many periods across
            the full return history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: CAPM values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the CAPM
        per day is then based on the Beta of the intraday bars within each day, and with `rolling` it runs over a
        rolling window of daily returns. Without either, a single day holds one return, so the call raises an error.
        - Related measures: `get_returns`, `get_market_risk_premium` (economics module, an expected market risk
        premium for a cost of equity), `get_alpha`.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM", "GS", "MS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_capital_asset_pricing_model()
        ```

        Which returns:

        | Date   |     JPM |      GS |      MS |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.2425 |  0.2807 |  0.3174 |
        | 2022   | -0.1567 | -0.173  | -0.1912 |
        | 2023   |  0.2333 |  0.2759 |  0.3056 |
        | 2024   |  0.2077 |  0.28   |  0.2632 |
        | 2025   |  0.1702 |  0.221  |  0.2173 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            benchmark_returns = self._get_benchmark_per_ticker(period)

            beta = performance_model.get_beta(
                returns, benchmark_returns, window=rolling
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            benchmark_returns = self._get_column(
                period, "Return", within_period=True, benchmark=True
            )

            beta = performance_model.get_beta(returns, benchmark_returns)

        risk_free_rate = self._risk_free_rate_data[period]

        capm = performance_model.get_capital_asset_pricing_model(
            risk_free_rate, beta, self._get_benchmark_per_ticker(period)
        )

        return finalize_dataset(
            dataset=capm,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    def _get_fama_and_french_dataset(
        self, region: str, model: str = "fama_french"
    ) -> pd.DataFrame:
        """
        The Fama and French 5 factors of a region, or the q-factors of Hou, Xue and Zhang (US
        stocks only), retrieved once per region and model.

        Args:
            region (str): The region, see performance_model.FACTOR_REGIONS.
            model (str, optional): "fama_french", or "q" or "q5" for the q-factors. Defaults to
                "fama_french".

        Returns:
            pd.DataFrame: The daily factors as decimals.
        """
        key = region if model == "fama_french" else "q-factors"

        if key not in self._fama_and_french_datasets:
            self._fama_and_french_datasets[key] = (
                performance_model.obtain_fama_and_french_dataset(region=region)
                if model == "fama_french"
                else factor_data_model.obtain_q_factor_dataset()
            )
        return self._fama_and_french_datasets[key]

    def _get_rolling_factor_model(
        self,
        factor_dataset: pd.DataFrame,
        factors: list[str],
        rolling: int,
        rounding: int | None,
        growth: bool,
        lag: int | list[int],
        standardize: bool,
    ) -> pd.DataFrame:
        """
        The rolling factor regression of every ticker's daily excess returns (its return minus
        the factor dataset's RF) on the factors, see `performance_model.get_factor_regression`.

        Args:
            factor_dataset (pd.DataFrame): The daily factors and RF.
            factors (list[str]): The factors to regress on.
            rolling (int): The number of daily observations in each window.
            rounding (int | None): The number of decimals to round the results to.
            growth (bool): Whether to calculate the growth of the values.
            lag (int | list[int]): The lag of the growth calculation.
            standardize (bool): Whether to standardize the result.

        Returns:
            pd.DataFrame: The regression of each window with the dates as the index and (ticker,
            parameter) as the columns.
        """
        returns = self._get_column("daily", "Return", within_period=False)
        factor_dataset = factor_dataset.reindex(returns.index)

        rolling_model = pd.concat(
            {
                ticker: performance_model.get_factor_regression(
                    returns[ticker] - factor_dataset["RF"],
                    factor_dataset[factors],
                    window=rolling,
                )
                for ticker in self._tickers_with_returns
            },
            axis=1,
        )

        return finalize_dataset(
            dataset=rolling_model,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
        )

    @handle_errors
    @transform_result
    def get_factor_asset_correlations(
        self,
        period: str | None = None,
        factors_to_calculate: str | list[str] | None = None,
        region: str = "United States",
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the factor asset correlations: how closely each asset's excess returns move with each
        of the Fama and French five factors within each period.

        The factor asset correlation shows how closely an asset's excess returns move with each of the Fama and
        French five factors: the market, size, value, profitability and investment factors. Where the Fama and
        French model runs a linear regression and reads the exposure to each factor from its R-squared or slope,
        this measure takes the correlation instead.

        The formula for the factor asset correlation is as follows:

        - Excess Return = Daily Asset Return - RF
        - Factor Asset Correlation = corr(Excess Return, Factor Return)

        Where RF is the daily risk free rate of the Fama and French dataset, corr the Pearson correlation and the
        factor returns the daily Fama and French 5 Factor returns, all within each period (such as each year).

        A correlation close to 1 with the market factor means the asset moves mostly with the market; a positive
        correlation with the size factor (SMB) points to a small-company tilt, with the value factor (HML) to a value
        tilt and a negative one to a growth tilt, and likewise for profitability (RMW) and investment (CMA). The
        square of a correlation is the R-squared of a regression on that factor alone. Unlike the slopes of the Fama
        and French model, the correlations look at every factor on its own, so factors that move together, such as
        value and investment, can both show a high correlation where the regression credits only one of them. They
        say how closely the asset follows a factor, not how much it moves with it: a slope (Beta) gives the size.

        For more information, see the following paper:

        - Fama, E.F. and French, K.R. (2015). "A Five-Factor Asset Pricing Model." Journal of
          Financial Economics, 116(1), 1-22.

        Data source:
        - Kenneth R. French Data Library, Fama/French 5 Factors (2x3) [Daily] (F-F_Research_Data_5_Factors_2x3_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_5_factors_2x3.html
        - Kenneth R. French Data Library, Developed and regional 5 Factors [Daily] (Developed_5_Factors_Daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            factors_to_calculate (str | list[str], optional): A factor or a list of factors to calculate scores and
                residuals for.
                Defaults to ["Mkt-RF", "SMB", "HML", "RMW", "CMA"].
            region (str, optional): The region whose factors to use (the factors of Ken French's library
                for that region's stocks). Options are: "United States", "Developed", "Developed ex US",
                "Europe", "Japan", "Asia Pacific ex Japan", "North America". Every region's factors are
                U.S. dollar returns with the U.S. one-month Treasury bill as the risk-free rate (RF),
                so a ticker quoted in another currency is best analysed with its U.S. dollar returns;
                otherwise the exchange rate's moves end up in the factor loadings, mostly the market
                beta. Defaults to "United States".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Factor Asset Correlations, with a Multi Index of (ticker, factor)
            as the columns and one row per period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CAT", "PFE", "ORCL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_factor_asset_correlations()["CAT"]
        ```

        Which returns:

        |      |   Mkt-RF |    SMB |    HML |     RMW |     CMA |
        |:-----|---------:|-------:|-------:|--------:|--------:|
        | 2025 |   0.6981 | 0.2883 | -0.228 | -0.2868 | -0.0244 |
        """

        factors_to_calculate = (
            [factors_to_calculate]
            if isinstance(factors_to_calculate, str)
            else factors_to_calculate or ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
        )

        for factor in factors_to_calculate:
            if factor not in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]:
                raise InvalidArgumentError(
                    f"Factor {factor} is not a valid factor. Please select from: Mkt-RF, SMB, HML, RMW, CMA."
                )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)

        fama_and_french_dataset = self._get_fama_and_french_dataset(region)

        fama_and_french_period = determine_within_dataset(
            dataset=fama_and_french_dataset, period=period, correlation=False
        )

        # Returns without rows have no index names to merge on.
        merged_df = (
            fama_and_french_period.merge(returns, left_index=True, right_index=True)
            if len(returns)
            else pd.DataFrame()
        )

        if merged_df.empty:
            logger.warning(
                "The returns and the factor data share no dates, so the result is empty."
            )
            self._factor_asset_correlations = empty_statistics(
                returns, factors_to_calculate
            )
            return self._factor_asset_correlations

        factor_correlations: dict = {}

        # The first index level repeats once per row, so it has to be de-duplicated before iterating or every period is recomputed once per day it contains.  # noqa: E501
        dataset_periods = merged_df.index.get_level_values(0).unique()

        logger.info("Calculating Factor Asset Correlations")
        for ticker in self._tickers_with_returns:
            ticker_df = combine_returns_with_factors(
                returns[ticker], fama_and_french_period
            ).reindex(merged_df.index)
            factor_correlations[ticker] = {}
            for dataset_period in dataset_periods:
                factor_data = ticker_df.loc[dataset_period][factors_to_calculate]
                excess_returns = (
                    ticker_df.loc[dataset_period][ASSET]
                    - ticker_df.loc[dataset_period]["RF"]
                )

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    factor_correlations[ticker][dataset_period] = (
                        performance_model.get_factor_asset_correlations(
                            factors=factor_data, excess_return=excess_returns
                        )
                    )
        factor_asset_correlations = pd.DataFrame.from_dict(
            {
                (ticker, dataset_period): value
                for ticker, factor_scores_ticker in factor_correlations.items()
                for dataset_period, value in factor_scores_ticker.items()
            },
        )

        factor_order = factor_asset_correlations.index

        factor_asset_correlations = (
            factor_asset_correlations.stack(level=1, future_stack=True)
            .unstack(level=0)
            .reindex(factor_order, level=1, axis=1)
            .reindex(self._tickers_with_returns, level=0, axis=1)
        )

        self._factor_asset_correlations = apply_rounding(
            factor_asset_correlations,
            rounding if rounding is not None else self._rounding,
        ).loc[self._start_date : self._end_date]

        return self._factor_asset_correlations

    @handle_errors
    def get_factor_correlations(
        self,
        period: str | None = None,
        factors_to_calculate: str | list[str] | None = None,
        exclude_risk_free: bool = True,
        region: str = "United States",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the factor correlations: how closely the Fama and French five factors move with each
        other within each period, which shows how much of what one factor captures another one captures
        as well.

        The Fama and French five factors are the daily returns of portfolios that each capture one source of stock
        returns: the market (Mkt-RF, the realized return of the market over the risk-free rate), size (SMB, small
        minus big companies), value (HML, high minus low book-to-market), profitability (RMW, robust minus weak
        profitability) and investment (CMA, conservative minus aggressive investment).

        The formula for the factor correlation is as follows:

        - Factor Correlation = corr(Factor A Return, Factor B Return)

        Where corr is the Pearson correlation of the daily Fama and French 5 Factor returns within each period
        (such as each year).

        A high factor correlation means the two factors move closely together, so an exposure to one largely comes with
        an exposure to the other. A factor correlation near zero means the two carry different sources of return. The
        trap is to read the matrix as how much an asset moves with each factor: it only shows how the factors relate to
        each other, and the slopes of a regression on the factors answer that other question. The matrix also shows how
        the risk-free rate correlates with each factor.

        For more information, see the following paper:

        - Fama, E.F. and French, K.R. (2015). "A Five-Factor Asset Pricing Model." Journal of
          Financial Economics, 116(1), 1-22.

        Data source:
        - Kenneth R. French Data Library, Fama/French 5 Factors (2x3) [Daily] (F-F_Research_Data_5_Factors_2x3_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_5_factors_2x3.html
        - Kenneth R. French Data Library, Developed and regional 5 Factors [Daily] (Developed_5_Factors_Daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

        Args:
            period (str, optional): The period to use for the calculation, each period's correlation taken over its
                daily factor returns. Options are: "weekly", "monthly", "quarterly", "yearly", "all" (one value over the
                whole date range). Defaults to "quarterly" if the Toolkit is initialised with quarterly=True, otherwise
                "yearly".
            factors_to_calculate (str | list[str], optional): A factor or a list of factors to calculate scores and
                residuals for.
                Defaults to ["Mkt-RF", "SMB", "HML", "RMW", "CMA"].
            exclude_risk_free (bool, optional): Whether to exclude the risk-free rate from the results. Defaults to True.
            region (str, optional): The region whose factors to use (the factors of Ken French's library
                for that region's stocks). Options are: "United States", "Developed", "Developed ex US",
                "Europe", "Japan", "Asia Pacific ex Japan", "North America". Every region's factors are
                U.S. dollar returns with the U.S. one-month Treasury bill as the risk-free rate (RF).
                Defaults to "United States".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Factor Correlations. One correlation matrix per period, stacked
            into a Multi Index of (period, factor) rows with the factors as the columns and
            restricted to the Toolkit's date range.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.performance.get_factor_correlations()
        ```

        Which returns:

        |                                     |   Mkt-RF |     SMB |     HML |     RMW |    CMA |
        |:------------------------------------|---------:|--------:|--------:|--------:|-------:|
        | (Period('2025', 'Y-DEC'), 'Mkt-RF') |   1      |  0.1744 | -0.3814 | -0.4273 | 0.0586 |
        | (Period('2025', 'Y-DEC'), 'SMB')    |   0.1744 |  1      |  0.2143 | -0.2924 | 0.2143 |
        | (Period('2025', 'Y-DEC'), 'HML')    |  -0.3814 |  0.2143 |  1      |  0.3573 | 0.2218 |
        | (Period('2025', 'Y-DEC'), 'RMW')    |  -0.4273 | -0.2924 |  0.3573 |  1      | 0.0657 |
        | (Period('2025', 'Y-DEC'), 'CMA')    |   0.0586 |  0.2143 |  0.2218 |  0.0657 | 1      |
        """
        factors_to_calculate = (
            [factors_to_calculate]
            if isinstance(factors_to_calculate, str)
            else factors_to_calculate or ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
        )

        for factor in factors_to_calculate:
            if factor not in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]:
                raise InvalidArgumentError(
                    f"Factor {factor} is not a valid factor. Please select from: Mkt-RF, SMB, HML, RMW, CMA."
                )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        # A day has a single factor return, so a correlation needs at least a week of them.
        check_period(
            period, ("weekly", "monthly", "quarterly", "yearly", WHOLE_RANGE_PERIOD)
        )

        factors_to_calculate = (
            factors_to_calculate + ["RF"]
            if not exclude_risk_free
            else factors_to_calculate
        )

        fama_and_french_dataset = self._get_fama_and_french_dataset(region)

        # The correlations are calculated for the whole periods within the date range
        # only, rather than for every period since 1963 and then sliced. The whole date
        # range runs from the start to the end date itself.
        period_symbol = (
            "D" if period == WHOLE_RANGE_PERIOD else PERIOD_TRANSLATION[period]
        )
        first_period_start = (
            pd.Period(self._start_date, freq=period_symbol).start_time
            if self._start_date
            else None
        )
        last_period_end = (
            pd.Period(self._end_date, freq=period_symbol).end_time
            if self._end_date
            else None
        )
        factor_dataset = fama_and_french_dataset[factors_to_calculate]
        factor_dates = factor_dataset.index.to_timestamp()
        within_range = np.ones(len(factor_dataset), dtype=bool)

        if first_period_start is not None:
            within_range &= factor_dates >= first_period_start
        if last_period_end is not None:
            within_range &= factor_dates <= last_period_end

        # With period="all" the result is named after the dates of the factors it measured,
        # not after the price history of the Toolkit's tickers.
        record_whole_range_dates(factor_dataset.index[within_range])

        fama_and_french_period = determine_within_dataset(
            factor_dataset.loc[within_range],
            period,
            correlation=True,
        )

        # The Ken French dataset starts in 1963, so without this slice the result covers six decades regardless of the date range the Toolkit was initialised with.  # noqa: E501
        self._factor_correlations = apply_rounding(
            fama_and_french_period, rounding if rounding is not None else self._rounding
        ).loc[self._start_date : self._end_date]

        if self._factor_correlations.empty:
            logger.warning(
                "No factor data falls within the date range, so the result is empty."
            )

        return self._factor_correlations

    def _get_data_library_returns(
        self,
        returns: pd.DataFrame,
        period: str,
        cumulative: bool,
        rounding: int | None,
        long_short: dict | None = None,
    ) -> pd.DataFrame:
        """
        The daily or monthly returns of Kenneth R. French's data library within the date range,
        compounded into the returns of every period. Without a start date given to the Toolkit they
        start at the start of the file. A column that starts later than the others is named in a
        warning, which the MCP server passes on as a note.

        Args:
            returns (pd.DataFrame): The daily or monthly returns as decimals.
            period (str): The period, daily, weekly, monthly, quarterly, yearly or all.
            cumulative (bool): Whether to return the growth of 1 over the date range.
            rounding (int | None): The rounding, None for the Toolkit's.
            long_short (dict | None, optional): The legs of the long-short returns to add, see
                performance_model.LONG_SHORT_PORTFOLIOS. Defaults to None, none added.

        Returns:
            pd.DataFrame: The returns per period.
        """
        start_date = None if self._default_start_date else self._start_date
        returns = returns.loc[start_date : self._end_date].dropna(how="all")

        # With period="all" the result is named after the dates of these returns, not after the
        # price history of the Toolkit's tickers.
        record_whole_range_dates(returns.index)

        if not returns.empty:
            first_dates = returns.apply(pd.Series.first_valid_index)
            later = first_dates[first_dates > returns.index[0]]
            if not later.empty:
                logger.warning(
                    "Not every column starts on %s: %s, each empty before its start.",
                    returns.index[0],
                    ", ".join(
                        f"{column} starts on {date}" for column, date in later.items()
                    ),
                    extra=QUALIFIES_ANSWER,
                )

        same_period = period == "daily" or (
            period == "monthly" and returns.index.freqstr == "M"
        )
        period_returns = (
            returns if same_period else performance_model.get_returns(returns, period)
        )

        if long_short is not None:
            period_returns = pd.concat(
                [
                    period_returns,
                    performance_model.get_long_short_returns(
                        period_returns,
                        long_short["long"],
                        long_short["short"],
                        long_short["names"],
                    ),
                ],
                axis=1,
            )

        if cumulative:
            # Each column compounds from its own first return; the dates before it stay empty.
            period_returns = (1 + period_returns).cumprod()

        return apply_rounding(
            period_returns, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    @transform_result
    def get_factor_returns(
        self,
        factors_to_calculate: str | list[str] | None = None,
        region: str = "United States",
        period: str = "daily",
        cumulative: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Obtain the factor returns of Kenneth R. French's data library: the returns of the Fama and French
        five factors, the momentum factor and the risk-free rate of a region, each over the whole history
        published for it.

        A factor is the return of a portfolio that is long the stocks with much of a characteristic and short
        those with little of it, so its return is the premium the characteristic earned. The factors are the
        market (Mkt-RF, the return of the market over the one-month Treasury bill), size (SMB, small minus big
        companies), value (HML, high minus low book-to-market), profitability (RMW, robust minus weak operating
        profitability), investment (CMA, conservative minus aggressive investment) and momentum (MOM, the
        stocks with the highest returns over the prior twelve months, skipping the last one, minus those with
        the lowest). The risk-free rate (RF) is the return of the one-month U.S. Treasury bill.

        Ken French publishes the factors of the United States and of six international regions (Developed,
        Developed ex US, Europe, Japan, Asia Pacific ex Japan and North America). The U.S. market, value and
        risk-free returns start in July 1926, momentum in November 1926 (January 1927 in the monthly file) and
        size, profitability and investment in July 1963; the regional factors start in July 1990 and their
        momentum in November 1990. Each factor keeps its own history, so a factor is empty (NaN) on the dates
        before it starts.

        Ken French builds every factor per frequency from the returns of its portfolios at that frequency: the
        monthly HML is the monthly return of the value portfolios minus that of the growth portfolios. That is
        not the daily HML compounded over the month, which is the return of a long-short position rebalanced
        every day, and the two differ most when the legs move far apart: the U.S. momentum factor of August 1932
        is -52.6% in the monthly file and -26.8% compounded from the daily one, that of April 2009 -34.4% and
        -26.8%, and the U.S. HML of the 1930s averages 4.0% a year in the monthly file and 1.3% compounded from
        the daily one. The monthly, quarterly, yearly and whole-range returns therefore come from the monthly
        files, compounded into quarters, years or the whole range, and the daily and weekly returns from the
        daily files.

        The formulas for a factor return, the return of a period and the cumulative return are as follows:

        - Factor Return = Return of Long Side - Return of Short Side
        - Period Return = prod(i=1..N, 1 + Return_i) - 1
        - Cumulative Return = prod(j=1..M, 1 + Period Return_j)

        Where each side of a factor is a portfolio, or an average of portfolios, that Ken French forms, the short side
        of the market factor being the one-month Treasury bill, N is the number of monthly returns in the quarter, year
        or whole range (or of daily returns in the week) and M the number of periods so far.

        A positive factor return means the stocks with much of the characteristic did better than those with little
        of it over that period, and a negative one that the premium ran the other way. A single month or year says
        little about whether a premium exists, so compare long periods and regions, and note that the returns are
        before trading costs.

        For more information, see the following papers:

        - Fama, E.F. and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds."
          Journal of Financial Economics, 33(1), 3-56.
        - Jegadeesh, N. and Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for
          Stock Market Efficiency." Journal of Finance, 48(1), 65-91.
        - Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance." Journal of Finance, 52(1), 57-82.
        - Fama, E.F. and French, K.R. (2012). "Size, Value, and Momentum in International Stock Returns."
          Journal of Financial Economics, 105(3), 457-472.
        - Fama, E.F. and French, K.R. (2015). "A Five-Factor Asset Pricing Model." Journal of
          Financial Economics, 116(1), 1-22.

        Data source:
        - Kenneth R. French Data Library, Fama/French 5 Factors (2x3) [Daily] (F-F_Research_Data_5_Factors_2x3_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_5_factors_2x3.html
        - Kenneth R. French Data Library, Fama/French 3 Factors [Daily] (F-F_Research_Data_Factors_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/f-f_factors.html
        - Kenneth R. French Data Library, Momentum Factor (Mom) [Daily] (F-F_Momentum_Factor_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_mom_factor_daily.html
        - Kenneth R. French Data Library, Developed and regional 5 Factors and Momentum Factor [Daily]:
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
        - Kenneth R. French Data Library, the same 5 Factors, 3 Factors and Momentum Factor [Monthly]
          (F-F_Research_Data_5_Factors_2x3, F-F_Research_Data_Factors, F-F_Momentum_Factor and the regional files):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html

        Args:
            factors_to_calculate (str | list[str] | None, optional): A factor or a list of factors to return.
                Options are: "Mkt-RF" (market), "SMB" (size), "HML" (value), "RMW" (profitability), "CMA"
                (investment), "MOM" (momentum), "RF" (risk-free rate). Defaults to None, which returns all seven.
            region (str, optional): The region whose factors to return. Options are: "United States",
                "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex Japan", "North America".
                Defaults to "United States".
            period (str, optional): The period of the returns: daily from the daily files, weekly compounded
                from them, monthly from the monthly files and quarterly, yearly and all (one return over the
                whole months of the date range) compounded from those. Options are: "daily", "weekly",
                "monthly", "quarterly", "yearly", "all". Defaults to "daily".
            cumulative (bool, optional): Whether to return the cumulative return as the growth of 1 over the date
                range (each column from its own first return) instead of the return of every period. Defaults to
                False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied in order to the returns,
                such as "sma:12" (moving average), "zscore:60" or "compound" (the cumulative return), or with
                cumulative=True "drawdown" (the fall of the growth of 1 from its running peak). Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The factor returns as decimals, a column per factor and a row per period.

        Notes:
        - Every region's factors are U.S. dollar returns, with the U.S. one-month Treasury bill as the
        risk-free rate.
        - The market, value and risk-free returns come from the three factor file, which holds the same values
        as the five factor file (the monthly U.S. market return differs by at most 0.07% in a month) and starts
        earlier for the United States. SMB is that of the five factor file
        (the average of its size legs of the book-to-market, profitability and investment sorts), which differs
        from the SMB of the three factor file that `get_carhart_four_factor_model` uses.
        - The momentum file names its factor "Mom" for the United States and "WML" (winners minus losers) for the
        other regions; both are returned as MOM.
        - The returns cover the whole history of the file unless the Toolkit is given a start date, from which they
        then start (with the monthly files, from the month of the start date); they end at the Toolkit's end date
        or the last month Ken French published (he updates the files monthly). A period that is only partly
        covered (the first year of a factor) compounds the months or days it has. A factor that starts after the
        others is named in a warning.
        - The weekly returns compound the daily long-short returns, as Ken French publishes no weekly files for
        every region and factor.
        - Ken French marks a missing value with -99.99 or -999, which is returned as NaN.
        - Related measures: `get_fama_and_french_portfolios`, `get_factor_correlations`,
        `get_fama_and_french_model`, `get_carhart_four_factor_model`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
            benchmark_ticker=None,
        )

        toolkit.performance.get_factor_returns(period="monthly")
        ```

        Which returns:

        | Date    |   Mkt-RF |     SMB |     HML |     RMW |     CMA |     MOM |     RF |
        |:--------|---------:|--------:|--------:|--------:|--------:|--------:|-------:|
        | 2025-01 |   0.0283 | -0.0127 |  0.0197 | -0.0248 | -0.0328 |  0.0095 | 0.0037 |
        | 2025-02 |  -0.0246 | -0.0478 |  0.0443 |  0.012  |  0.0331 | -0.0098 | 0.0033 |
        | 2025-03 |  -0.064  | -0.0136 |  0.0271 |  0.0221 | -0.0045 | -0.0273 | 0.0034 |
        | 2025-04 |  -0.0081 | -0.0198 | -0.031  | -0.032  | -0.0257 |  0.0506 | 0.0035 |
        | 2025-05 |   0.0615 | -0.0073 | -0.0282 |  0.0089 |  0.0202 |  0.0212 | 0.0038 |
        | 2025-06 |   0.0492 | -0.0008 | -0.0101 | -0.0349 |  0.0085 | -0.0273 | 0.0034 |
        """
        factors_to_calculate = (
            [factors_to_calculate]
            if isinstance(factors_to_calculate, str)
            else factors_to_calculate or performance_model.FACTOR_RETURN_COLUMNS
        )

        for factor in factors_to_calculate:
            check_option(
                "factors_to_calculate", factor, performance_model.FACTOR_RETURN_COLUMNS
            )

        check_period(period, DATA_LIBRARY_PERIODS)

        # French builds a monthly factor from the monthly returns of its long and short
        # portfolios, which differs from the daily long-short returns compounded, so the monthly
        # and coarser returns come from his monthly files.
        factor_returns = performance_model.obtain_factor_returns_dataset(
            region,
            monthly=period in ("monthly", "quarterly", "yearly", WHOLE_RANGE_PERIOD),
        )

        return self._get_data_library_returns(
            factor_returns[factors_to_calculate], period, cumulative, rounding
        )

    @handle_errors
    @transform_result
    def get_fama_and_french_portfolios(
        self,
        portfolios: str = "industries_49",
        weighting: str = "value",
        period: str = "daily",
        long_short: bool = False,
        cumulative: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Obtain the portfolio returns of Kenneth R. French's data library: the returns of the 12 or 49 industry
        portfolios, of the six portfolios formed on size and book-to-market or on size and momentum, of the five
        portfolios formed on operating profitability or of the 25 portfolios formed on book-to-market and operating
        profitability. These are the U.S. stock portfolios the Fama and French factors are built from and tested on.

        The 49 industry portfolios of Fama and French (1997) assign every NYSE, AMEX and NASDAQ stock to an
        industry by its four-digit SIC code at the end of June of each year. The six portfolios formed on size and
        book-to-market are the 2x3 sort of Fama and French (1993): the stocks are split at the end of June by the
        median NYSE market capitalization into small and big, and by the 30th and 70th NYSE percentiles of
        book-to-market into low (growth), middle and high (value). The six portfolios formed on size and prior
        return split the stocks every day by the median NYSE market capitalization and by the 30th and 70th NYSE
        percentiles of their return from 250 to 21 trading days before (the prior 2-12 month return of the momentum
        strategies of Jegadeesh and Titman (1993) and Carhart (1997)) into losers, middle and winners.

        The value-weighted returns weigh the stocks of a portfolio by their market capitalization and the
        equal-weighted returns weigh them equally. The industry and size and book-to-market portfolios start in
        July 1926, the size and prior return portfolios in November 1926. Each portfolio keeps its own history, so
        an industry without stocks on a date (such as Soda and Hlth in the 1920s) is empty (NaN) on that date.

        The six portfolios are the legs of the Fama and French factors. With the long-short returns, the value
        premium (HML) of the size and book-to-market portfolios and the momentum premium (WML, winners minus
        losers) of the size and prior return portfolios are added as Fama and French define them: the long leg
        is the average of the small and the big long portfolio, the short leg that of the small and the big short
        portfolio, and the premium the long leg minus the short leg. The middle portfolios (ME1 BM2, ME2 BM2, ME1
        PRIOR2 and ME2 PRIOR2) are in neither leg. Each leg is compounded over the period first and the premium
        is the difference of the legs' period returns, as Ken French builds his monthly factors, which is not the
        daily premium compounded.

        The formula for the return of a period, the long-short returns and the cumulative return is as follows:

        - Period Return = prod(i=1..N, 1 + Daily Return_i) - 1
        - Value = 1/2 * (SMALL HiBM + BIG HiBM)
        - Growth = 1/2 * (SMALL LoBM + BIG LoBM)
        - HML = Value - Growth
        - HML Small = SMALL HiBM - SMALL LoBM
        - HML Big = BIG HiBM - BIG LoBM
        - Winners = 1/2 * (SMALL HiPRIOR + BIG HiPRIOR)
        - Losers = 1/2 * (SMALL LoPRIOR + BIG LoPRIOR)
        - WML = Winners - Losers
        - WML Small = SMALL HiPRIOR - SMALL LoPRIOR
        - WML Big = BIG HiPRIOR - BIG LoPRIOR
        - Cumulative Return = prod(j=1..M, 1 + Period Return_j)

        Where N is the number of daily returns in the period, every portfolio return in the long-short formulas is
        a Period Return of the same period and M the number of periods so far.

        A portfolio with a higher return than another did better over the period, which is not evidence that its
        sort earns a premium. Compare the two legs over long histories, read a positive HML or WML as value or
        winners ahead of growth or losers, and remember that an industry portfolio with few stocks can be driven by
        one company.

        The columns carry Ken French's own names. The 49 industries are Agric (Agriculture), Food (Food Products),
        Soda (Candy and Soda), Beer (Beer and Liquor), Smoke (Tobacco Products), Toys (Recreation), Fun
        (Entertainment), Books (Printing and Publishing), Hshld (Consumer Goods), Clths (Apparel), Hlth
        (Healthcare), MedEq (Medical Equipment), Drugs (Pharmaceutical Products), Chems (Chemicals), Rubbr (Rubber
        and Plastic Products), Txtls (Textiles), BldMt (Construction Materials), Cnstr (Construction), Steel (Steel
        Works), FabPr (Fabricated Products), Mach (Machinery), ElcEq (Electrical Equipment), Autos (Automobiles and
        Trucks), Aero (Aircraft), Ships (Shipbuilding and Railroad Equipment), Guns (Defense), Gold (Precious
        Metals), Mines (Non-Metallic and Industrial Metal Mining), Coal (Coal), Oil (Petroleum and Natural Gas),
        Util (Utilities), Telcm (Communication), PerSv (Personal Services), BusSv (Business Services), Hardw
        (Computers), Softw (Computer Software), Chips (Electronic Equipment), LabEq (Measuring and Control
        Equipment), Paper (Business Supplies), Boxes (Shipping Containers), Trans (Transportation), Whlsl
        (Wholesale), Rtail (Retail), Meals (Restaurants, Hotels and Motels), Banks (Banking), Insur (Insurance),
        RlEst (Real Estate), Fin (Trading) and Other (Almost Nothing). The size and book-to-market portfolios are
        SMALL LoBM, ME1 BM2, SMALL HiBM, BIG LoBM, ME2 BM2 and BIG HiBM, and the size and prior return portfolios
        SMALL LoPRIOR, ME1 PRIOR2, SMALL HiPRIOR, BIG LoPRIOR, ME2 PRIOR2 and BIG HiPRIOR, where ME1 and ME2 are
        the small and big halves and BM2 and PRIOR2 the middle groups.

        For more information, see the following papers:

        - Fama, E.F. and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds."
          Journal of Financial Economics, 33(1), 3-56.
        - Jegadeesh, N. and Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for
          Stock Market Efficiency." Journal of Finance, 48(1), 65-91.
        - Fama, E.F. and French, K.R. (1997). "Industry Costs of Equity." Journal of Financial Economics,
          43(2), 153-193.
        - Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance." Journal of Finance, 52(1), 57-82.

        Data source:
        - Kenneth R. French Data Library, 49 Industry Portfolios [Daily] (49_Industry_Portfolios_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html
        - Kenneth R. French Data Library, 6 Portfolios Formed on Size and Book-to-Market (2 x 3) [Daily]
          (6_Portfolios_2x3_daily): https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/six_portfolios.html
        - Kenneth R. French Data Library, 6 Portfolios Formed on Size and Momentum (2 x 3) [Daily]
          (6_Portfolios_ME_Prior_12_2_Daily): https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_6_port_form_sz_pr_12_2_daily.html
        - Kenneth R. French Data Library, 12 Industry Portfolios [Daily] (12_Industry_Portfolios_daily):
          https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_12_ind_port.html
        - Kenneth R. French Data Library, Portfolios Formed on Operating Profitability [Daily]
          (Portfolios_Formed_on_OP_Daily): https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_port_form_op.html
        - Kenneth R. French Data Library, 25 Portfolios Formed on Book-to-Market and Operating Profitability (5 x 5) [Daily]
          (25_Portfolios_BEME_OP_5x5_daily): https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/tw_5_ports_beme_op.html

        Args:
            portfolios (str, optional): The set of portfolios. Options are: "industries_49" (49 industry
                portfolios), "industries_12" (12 industry portfolios), "size_book_to_market_6" (six portfolios
                formed on size and book-to-market), "size_momentum_6" (six portfolios formed on size and the prior
                2-12 month return), "operating_profitability_5" (five portfolios formed on operating profitability,
                the quintiles), "book_to_market_operating_profitability_25" (25 portfolios formed on book-to-market
                and operating profitability). Defaults to "industries_49".
            weighting (str, optional): How the stocks within a portfolio are weighted. Options are: "value"
                (value-weighted, by market capitalization), "equal" (equal-weighted). Defaults to "value".
            period (str, optional): The period of the returns, compounded from the daily returns. Options are:
                "daily", "weekly", "monthly", "quarterly", "yearly", "all" (one return over the whole date range).
                Defaults to "daily".
            long_short (bool, optional): Whether to add the long-short returns after the six portfolios: "HML",
                "HML Small", "HML Big", "Value" and "Growth" for the size and book-to-market portfolios, "WML",
                "WML Small", "WML Big", "Winners" and "Losers" for the size and prior return portfolios. Only for
                those two sets. Defaults to False.
            cumulative (bool, optional): Whether to return the cumulative return as the growth of 1 over the date
                range (each column from its own first return) instead of the return of every period. Defaults to
                False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            transform (str | list[str] | None, optional): Time series steps applied in order to the returns,
                such as "sma:12" (moving average), "zscore:60" or "compound" (the cumulative return), or with
                cumulative=True "drawdown" (the fall of the growth of 1 from its running peak). Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The portfolio returns as decimals, a column per portfolio (and long-short return) and a
            row per period.

        Notes:
        - The returns are U.S. dollar returns of U.S. stocks; Ken French publishes these daily portfolios for the
        United States only.
        - The returns cover the whole history of the file unless the Toolkit is given a start date, from which they
        then start; they end at the Toolkit's end date or the last month Ken French published (he updates the
        files monthly). A period that is only partly covered (the first year of a portfolio) compounds the days it has.
        A portfolio that starts after the others is named in a warning.
        - Ken French marks a missing value with -99.99 or -999, which is returned as NaN.
        - The long-short returns follow Ken French's factors without being them: the monthly HML of the size and
        book-to-market portfolios is within 0.06% of the HML of his monthly three factor file in 1,162 of 1,204
        months (at most 1.7%, in March 1937), as his monthly factor comes from monthly rather than compounded
        daily portfolio returns, and the WML of the size and prior return portfolios, which are formed every day,
        differs more from his momentum factor, which is formed every month (a correlation of 0.95 of their
        monthly returns).
        The size factor is the average of the three small portfolios minus the average of the three big ones.
        - Related measures: `get_factor_returns`, `get_fama_and_french_model`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.performance.get_fama_and_french_portfolios(
            period="yearly", show_columns=["Hlth", "Softw", "Banks", "Oil", "Util"]
        )
        ```

        Which returns:

        | Date   |    Hlth |   Softw |   Banks |     Oil |    Util |
        |:-------|--------:|--------:|--------:|--------:|--------:|
        | 2021   |  0.0331 |  0.2841 |  0.2699 |  0.6116 |  0.1947 |
        | 2022   | -0.2566 | -0.3694 | -0.1608 |  0.6522 |  0.0387 |
        | 2023   |  0.0422 |  0.6051 |  0.1645 | -0.0188 | -0.0449 |
        | 2024   | -0.0479 |  0.2585 |  0.3254 |  0.0164 |  0.2883 |
        | 2025   |  0.4202 |  0.213  |  0.2575 |  0.0769 |  0.1437 |
        """
        check_period(period, DATA_LIBRARY_PERIODS)
        if long_short and portfolios not in performance_model.LONG_SHORT_PORTFOLIOS:
            raise InvalidArgumentError(
                "long_short adds the long-short returns of the six portfolios formed on size and "
                "book-to-market or on size and momentum. Please pass portfolios="
                "'size_book_to_market_6' or 'size_momentum_6' with it, or leave it out."
            )

        portfolio_returns = performance_model.obtain_fama_and_french_portfolios(
            portfolios, weighting
        )

        return self._get_data_library_returns(
            portfolio_returns,
            period,
            cumulative,
            rounding,
            (
                performance_model.LONG_SHORT_PORTFOLIOS[portfolios]
                if long_short
                else None
            ),
        )

    @handle_errors
    def get_fama_and_french_model(
        self,
        period: str | None = None,
        method: str = "multi",
        factors_to_calculate: str | list[str] | None = None,
        include_daily_residuals: bool = False,
        region: str = "United States",
        model: str = "fama_french",
        rolling: int | None = None,
        show_full_results: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Fama and French five factor model: how much of each asset's excess return the
        market, size, value, profitability and investment factors explain, and its exposure to each of
        them.

        The Fama and French five factor model explains the excess return of a financial asset, such as a stock or a
        portfolio, with five factors:

            - Market (Mkt-RF): The realized return of the market over the risk-free rate in each period, not
            the return investors expect.
            - Size (SMB): The return of small-cap stocks over large-cap stocks.
            - Value (HML): The return of value stocks (high book-to-market) over growth stocks.
            - Profitability (RMW): The return of stocks with robust profitability over those with weak
            profitability.
            - Investment (CMA): The return of stocks of companies that invest conservatively over those that invest
            aggressively.

        The model is a linear regression of the excess return on the factors, which gives the exposure of each asset
        to each factor over time, together with the residuals. Usually all factors enter one multiple linear
        regression; a simple linear regression on each factor separately shows the R-squared of every factor on its
        own.

        The formula for the multiple linear regression is as follows:

        - Excess Return = Intercept + Beta_1 * (Mkt - RF) + Beta_2 * SMB + Beta_3 * HML + Beta_4 * RMW +
          Beta_5 * CMA + Residuals

        The formula for the simple linear regression is as follows:

        - Excess Return = Intercept + Slope * Factor Value + Residuals

        The Excess Return is the asset return minus the risk-free rate of the Fama and French dataset, so it differs from
        the excess return of the historical data, which uses the risk-free rate the Toolkit is initialised with.

        The slopes show how much influence each factor has on a stock and how much of its return each explains. The
        market factor (Mkt-RF) is the one factor of the CAPM, while the other factors can differ greatly from one
        stock to another.

        The other slopes are read as tilts: a positive HML slope is a value tilt and a negative one a growth tilt, a
        negative SMB slope marks a large-cap profile, and RMW and CMA show exposure to profitable and conservatively
        investing firms. With about 250 daily observations per year the slopes of the smaller factors are noisy, so
        only loadings that are large and persist across periods say much about a stock or fund. The R Squared shows
        how much of the daily excess return the factors explain; a low value leaves most of the return to
        stock-specific news.

        The q5 Model of Hou, Mo, Xue and Zhang (2021) adds expected growth to the q-factor model of Hou, Xue and Zhang
        (2015), which replaces the factors with those of investment-based asset pricing:

            - Market (MKT): The excess return of the value-weighted market.
            - Size (ME): The return of small companies minus big companies.
            - Investment (IA): The return of companies with a low investment-to-assets ratio minus high.
            - Return on Equity (ROE): The return of companies with a high quarterly return on equity minus low.
            - Expected Growth (EG): The return of companies with high expected investment-to-assets growth
            minus low (q5 only).

        The formula for the q5 Model is as follows:

        - Excess Return = Intercept + Beta_1 * MKT + Beta_2 * ME + Beta_3 * IA + Beta_4 * ROE + Beta_5 * EG +
          Residuals

        Where MKT, ME, IA, ROE and EG are the factors above; the q-factor model leaves out EG.

        Read the q5 loadings as tilts, as with the Fama and French slopes: a positive ME slope is a small-company tilt,
        a positive IA slope a tilt towards firms that invest conservatively, a positive ROE slope a tilt towards
        profitable firms and a positive EG slope one towards firms with high expected investment growth. The EG slope is
        the factor the q-factor model does not have, so it shows what expected growth adds to the explanation. As with
        any factor regression, the R Squared is the share of the daily excess return the factors explain, and the rest
        is stock-specific news.

        For more information, see the following papers:

        - Fama, E.F. and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds." Journal of
        Financial Economics, 33(1), 3-56.
        - Fama, E.F. and French, K.R. (2015). "A Five-Factor Asset Pricing Model." Journal of Financial Economics,
        116(1), 1-22.
        - q5 Model: Hou, K., Xue, C. and Zhang, L. (2015). "Digesting Anomalies: An Investment Approach." Review of
        Financial Studies, 28(3), 650-705.
        - q5 Model: Hou, K., Mo, H., Xue, C. and Zhang, L. (2021). "An Augmented q-Factor Model with Expected
        Growth." Review of Finance, 25(1), 1-41.

        Also known as: Fama-French model, three-factor model, five-factor model, FF3, FF5, q-factor model, q5 model,
        Hou-Xue-Zhang model.

        Referenced against:
        - pyfolio, rolling_regression: https://github.com/stefan-jansen/pyfolio-reloaded/blob/0.10.2/src/pyfolio/timeseries.py#L550

        Shares similar logic:
        - statsmodels, RollingOLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.rolling.RollingOLS.html

        Args:
            period (str, optional): The period for the calculation. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            method (str, optional): The regression. Options are: "multi" (one regression on all factors
                together), "simple" (a separate regression per factor). Defaults to "multi".
            factors_to_calculate (str | list[str], optional): A factor or a list of factors to calculate scores and
                residuals for.
                Options are: "Mkt-RF", "SMB", "HML", "RMW", "CMA" for the Fama and French model and "MKT", "ME",
                "IA", "ROE", "EG" (q5 only) for the q-factor models. Defaults to None, which takes every factor
                of the model.
            include_daily_residuals (bool, optional): Whether to also return the pointwise (daily)
                regression residuals as a second DataFrame. Defaults to False.
            region (str, optional): The region whose factors to use (the factors of Ken French's library
                for that region's stocks). Options are: "United States", "Developed", "Developed ex US",
                "Europe", "Japan", "Asia Pacific ex Japan", "North America". Every region's factors are
                U.S. dollar returns with the U.S. one-month Treasury bill as the risk-free rate (RF),
                so a ticker quoted in another currency is best analysed with its U.S. dollar returns;
                otherwise the exchange rate's moves end up in the factor loadings, mostly the market
                beta. Defaults to "United States".
            model (str, optional): The factors. Options are: "fama_french" (the five factors of Fama and French
                from Ken French's library), "q" (the q-factors of Hou, Xue and Zhang), "q5" (q5 Model, the q-factors and
                expected growth). The q-factors are of US stocks only, from global-q.org. Defaults to "fama_french".
            rolling (int | None, optional): The number of trading days of a rolling regression: the multi
                linear regression is fitted on the last `rolling` daily observations at every date instead of
                once per period, so the factor loadings show how the exposures move over time (e.g. 126 for
                the six months pyfolio uses). Only with the multi method. At least 2. Defaults to None.
            show_full_results (bool, optional): Whether to add the standard error, t-statistic and p-value of the
                Intercept and of every factor's slope (the multi method, without rolling; the simple method always
                gives the slope's p-value and standard error). Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratio values. Defaults to False.
            lag (int or list of int, optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Fama and French 5 Factor model scores for the specified assets, with a
            Multi Index of (ticker, parameter) as the columns and one row per period. When
            `include_daily_residuals` is True a tuple of (scores, residuals) is returned instead.

        Notes:
        - The dataset from Fama and French is not always fully up to date. Therefore, some periods could be excluded.
        - The q-factors of global-q.org (Hou, Xue and Zhang) are updated once a year, through December of the year
        before, so the periods of the current year are empty with model="q" or "q5". Their risk-free rate (RF) is
        the one-month Treasury bill rate as well.
        - There is no regression per day, as a single day holds one daily return and a regression needs many;
        `rolling` fits the regression at every date on the last `rolling` daily observations instead.
        - The regression is estimated on the daily observations falling inside each period, so its Intercept, Slope
        and Residuals are all on a daily scale. The `Factor Value` and `Residuals` columns reported by the Simple
        Linear Regression therefore describe the **last daily observation** within the period, which is the only
        reading for which the regression identity holds; they are not period-aggregated quantities.
        - With `rolling` the result has a row per date, the last date of each window, and leaves out the residuals.
        It agrees with pyfolio's `timeseries.rolling_regression` of the excess returns on the factors with a
        `rolling_window` one shorter (pyfolio's windows hold `rolling_window` + 1 days).
        - The risk-free rate is typically represented by the return of a risk-free investment, such as a Treasury bond.
        In this case, the Risk Free Rate from the Fama and French dataset is used.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["IWM", "VTV", "MTUM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        # Calculate Fama and French 5 Factor model scores
        toolkit.performance.get_fama_and_french_model()["IWM"].drop(columns="Mean Squared Error (MSE)")
        ```

        Which returns:

        |      |   Intercept |   Mkt-RF Slope |   SMB Slope |   HML Slope |   RMW Slope |   CMA Slope |   R Squared |
        |:-----|------------:|---------------:|------------:|------------:|------------:|------------:|------------:|
        | 2021 |     -0.0003 |         1.0531 |      0.827  |      0.0728 |     -0.1205 |     -0.0333 |      0.9868 |
        | 2022 |     -0.0001 |         1.0346 |      0.8939 |      0.064  |     -0.0552 |      0.0663 |      0.9917 |
        | 2023 |     -0.0001 |         1.0292 |      0.864  |      0.1416 |     -0.0731 |      0.0793 |      0.9871 |
        | 2024 |      0      |         1.0402 |      0.8721 |      0.1572 |     -0.0685 |      0.014  |      0.9838 |
        | 2025 |      0      |         0.9702 |      0.8647 |      0.1317 |     -0.1869 |     -0.0232 |      0.9826 |
        """
        check_rolling(rolling, self._historical_data, "daily")
        check_option("method", method, ["simple", "multi"])
        check_option("model", model, ["fama_french", "q", "q5"])

        model_factors = (
            ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
            if model == "fama_french"
            else factor_data_model.Q_FACTOR_MODELS[model]
        )

        if model != "fama_french" and region != "United States":
            raise InvalidArgumentError(
                f"The q-factors are of US stocks only, so model='{model}' takes region='United States'. "
                "Please leave out region or use model='fama_french'."
            )

        factors_to_calculate = (
            [factors_to_calculate]
            if isinstance(factors_to_calculate, str)
            else factors_to_calculate or model_factors
        )

        for factor in factors_to_calculate:
            if factor not in model_factors:
                raise InvalidArgumentError(
                    f"Factor {factor} is not a factor of model='{model}'. Please select from: "
                    f"{', '.join(model_factors)}."
                )

        if rolling:
            if method != "multi":
                raise InvalidArgumentError(
                    "A rolling regression requires method='multi'. Please pass method='multi' or leave out rolling."
                )
            if show_full_results:
                raise InvalidArgumentError(
                    "show_full_results gives the statistics of a regression per period, which a rolling regression "
                    "does not have. Please leave out rolling or show_full_results."
                )

            return self._get_rolling_factor_model(
                self._get_fama_and_french_dataset(region, model),
                factors_to_calculate,
                rolling,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)

        fama_and_french_dataset = self._get_fama_and_french_dataset(region, model)

        fama_and_french_period = determine_within_dataset(
            fama_and_french_dataset, period, correlation=False
        )

        # Returns without rows have no index names to merge on.
        merged_df = (
            fama_and_french_period.merge(returns, left_index=True, right_index=True)
            if len(returns)
            else pd.DataFrame()
        )

        if merged_df.empty:
            logger.warning(
                "The returns and the factor data share no dates, so the result is empty."
            )
            empty = pd.Series(index=pd.PeriodIndex([], freq="D"), dtype=float)
            factor_data = fama_and_french_dataset[factors_to_calculate].iloc[:0]

            if method == "multi":
                levels = [
                    performance_model.get_fama_and_french_model_multi(
                        excess_returns=empty,
                        factor_dataset=factor_data,
                        show_full_results=show_full_results,
                    )[0].keys()
                ]
                residual_columns = returns.columns
            else:
                statistics = performance_model.get_fama_and_french_model_single(
                    excess_returns=empty, factor=factor_data[factors_to_calculate[0]]
                )[0]
                levels = [
                    factors_to_calculate,
                    [*statistics, "Factor Value", "Residuals"],
                ]
                residual_columns = pd.MultiIndex.from_product(
                    [factors_to_calculate, returns.columns]
                )

            self._fama_and_french_model = empty_statistics(returns, *levels)

            if include_daily_residuals:
                self._fama_and_french_residuals = pd.DataFrame(
                    index=returns.index.get_level_values(1)[:0],
                    columns=residual_columns,
                    dtype=float,
                )
                return self._fama_and_french_model, self._fama_and_french_residuals

            return finalize_dataset(
                dataset=self._fama_and_french_model,
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                growth=growth,
                lag=lag,
                rounding=rounding,
                standardize=standardize,
                axis="rows",
                row_slice=True,
                transform=transform,
            )

        factor_scores: dict = {}
        daily_residuals: dict = {}

        # The first index level repeats once per row, so it has to be de-duplicated before iterating or every period is regressed once per day it contains.  # noqa: E501
        dataset_periods = merged_df.index.get_level_values(0).unique()

        logger.info(
            "Calculating %s Factor Exposures",
            "Multi" if method == "multi" else "Individual",
        )
        for ticker in self._tickers_with_returns:
            ticker_df = combine_returns_with_factors(
                returns[ticker], fama_and_french_period
            ).reindex(merged_df.index)
            factor_scores[ticker] = {}
            daily_residuals[ticker] = {}

            if method == "multi":
                for dataset_period in dataset_periods:
                    factor_data = ticker_df.loc[dataset_period][factors_to_calculate]
                    excess_returns = (
                        ticker_df.loc[dataset_period][ASSET]
                        - ticker_df.loc[dataset_period]["RF"]
                    )

                    (
                        factor_scores[ticker][dataset_period],
                        daily_residuals[ticker][dataset_period],
                        error_message,
                    ) = performance_model.get_fama_and_french_model_multi(
                        excess_returns=excess_returns,
                        factor_dataset=factor_data,
                        show_full_results=show_full_results,
                    )

                    if error_message:
                        logger.warning(
                            "%s for %s in %s.", error_message, ticker, dataset_period
                        )

            elif method == "simple":
                for factor in factors_to_calculate:
                    factor_scores[ticker][factor] = {}
                    daily_residuals[ticker][factor] = {}
                    for dataset_period in dataset_periods:
                        factor_data = ticker_df.loc[dataset_period][factor]
                        excess_returns = (
                            ticker_df.loc[dataset_period][ASSET]
                            - ticker_df.loc[dataset_period]["RF"]
                        )

                        (
                            factor_scores[ticker][factor][dataset_period],
                            daily_residuals[ticker][factor][dataset_period],
                        ) = performance_model.get_fama_and_french_model_single(
                            excess_returns=excess_returns, factor=factor_data
                        )

                        observed = excess_returns.notna() & factor_data.notna()
                        last_factor_value, last_excess_return = (
                            (
                                factor_data[observed].iloc[-1],
                                excess_returns[observed].iloc[-1],
                            )
                            if observed.any()
                            else (np.nan, np.nan)
                        )
                        # The regression is fitted on the observations within the period, so the reported Factor Value and Residual describe the last observation of that period, on the same scale.  # noqa: E501
                        factor_scores[ticker][factor][dataset_period][
                            "Factor Value"
                        ] = last_factor_value

                        factor_scores[ticker][factor][dataset_period]["Residuals"] = (
                            last_excess_return
                            - (
                                factor_scores[ticker][factor][dataset_period]["Slope"]
                                * last_factor_value
                                + factor_scores[ticker][factor][dataset_period][
                                    "Intercept"
                                ]
                            )
                        )

        if method == "multi":
            fama_and_french_model = pd.DataFrame.from_dict(
                {
                    (ticker_name, dataset_period): value
                    for ticker_name, factor_scores_ticker in factor_scores.items()
                    for dataset_period, value in factor_scores_ticker.items()
                },
                orient="index",
            )

            fama_and_french_model = fama_and_french_model.unstack(level=0, sort=False)
            fama_and_french_model.columns = to_multi_index(
                fama_and_french_model.columns
            ).swaplevel(0, 1)

            # Sort the DataFrame with respect to the original column order
            tickers_column_order = fama_and_french_model.columns.get_level_values(
                0
            ).unique()
            parameters_column_order = fama_and_french_model.columns.get_level_values(
                1
            ).unique()

            fama_and_french_model = (
                fama_and_french_model.sort_index(axis=1)
                .reindex(tickers_column_order, level=0, axis=1)
                .reindex(parameters_column_order, level=1, axis=1)
            )
        else:
            fama_and_french_model = pd.DataFrame.from_dict(
                {
                    (dataset_period, factor, ticker_name): value
                    for ticker_name, factor_scores_ticker in factor_scores.items()
                    for factor, factor_scores_factor in factor_scores_ticker.items()
                    for dataset_period, value in factor_scores_factor.items()
                },
                orient="index",
            )

            # Sort the DataFrame with respect to the original column order
            parameters_column_order = fama_and_french_model.columns.unique()
            factor_column_order = fama_and_french_model.index.get_level_values(
                1
            ).unique()
            ticker_column_order = fama_and_french_model.index.get_level_values(
                2
            ).unique()

            fama_and_french_model = fama_and_french_model.stack().unstack(
                level=[2, 1, 3]
            )

            fama_and_french_model = (
                fama_and_french_model.sort_index(axis=1)
                .reindex(parameters_column_order, level=2, axis=1)
                .reindex(factor_column_order, level=1, axis=1)
                .reindex(ticker_column_order, level=0, axis=1)
            )

        self._fama_and_french_model = apply_rounding(
            fama_and_french_model, rounding if rounding is not None else self._rounding
        ).loc[self._start_date : self._end_date]

        if include_daily_residuals:
            if method == "multi":
                daily_residuals_df = pd.DataFrame.from_dict(
                    {
                        (ticker_name, dataset_period): value
                        for ticker_name, residuals_ticker in daily_residuals.items()
                        for dataset_period, value in residuals_ticker.items()
                    },
                    orient="index",
                )

                daily_residuals_df = (
                    daily_residuals_df.stack()
                    .unstack(level=0)
                    .sort_index(axis=1, sort_remaining=False)
                )
            else:
                daily_residuals_df = pd.DataFrame.from_dict(
                    {
                        (dataset_period, factor, ticker_name): value
                        for ticker_name, residuals_ticker in daily_residuals.items()
                        for factor, residuals_factor in residuals_ticker.items()
                        for dataset_period, value in residuals_factor.items()
                    },
                    orient="index",
                )

                daily_residuals_df = (
                    daily_residuals_df.unstack(level=[1, 2])
                    .stack(level=0)
                    .sort_index(axis=1, sort_remaining=False)
                )

            # Reshaping pairs every period with every date in the whole sample, so all but the dates actually inside a period come back as fully empty rows. Dropping them (and sorting what is left) is what makes the date slice below possible at all: it otherwise raises on the non-monotonic index of repeated dates.  # noqa: E501
            daily_residuals_df = (
                daily_residuals_df.dropna(how="all")
                .sort_index()
                .reset_index(level=0, drop=True)
            )

            self._fama_and_french_residuals = apply_rounding(
                daily_residuals_df, rounding if rounding is not None else self._rounding
            ).loc[self._start_date : self._end_date]

            return (
                self._fama_and_french_model,
                self._fama_and_french_residuals,
            )

        return finalize_dataset(
            dataset=self._fama_and_french_model,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_grs_test(
        self,
        factors_to_calculate: str | list[str] | None = None,
        region: str = "United States",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series:
        """
        Calculate the Gibbons, Ross and Shanken (GRS) test: whether the Fama and French factors
        explain the returns of all the Toolkit's tickers together, judged by whether their
        alphas are jointly zero.

        The Gibbons, Ross and Shanken (GRS) test checks whether a factor model prices a set of assets, by testing
        whether the alphas of all of them are jointly zero. One alpha can look significant by chance when many tickers
        are tested; the GRS statistic tests all of them at once, taking into account that the tickers' residuals are
        correlated. With only the market factor it is the original test of whether the market portfolio is mean-variance
        efficient (the CAPM).

        The formula for the GRS test is as follows:

        - r_{i,t} - RF_t = alpha_i + beta_i' * f_t + epsilon_{i,t}
        - hat(Sigma) = hat(epsilon)' * hat(epsilon) / T
        - hat(Omega) = sum(t=1..T, d_t * d_t') / T
        - d_t = f_t - bar(f)
        - GRS = (T - N - L) / N * hat(alpha)' * hat(Sigma)^(-1) * hat(alpha) / (1 + bar(f)' * hat(Omega)^(-1) * bar(f))
        - hat(theta_p)^2 = bar(f)' * hat(Omega)^(-1) * bar(f)
        - hat(theta)^2 = hat(theta_p)^2 + hat(alpha)' * hat(Sigma)^(-1) * hat(alpha)

        Where the first line regresses the daily excess return of each ticker i on the factors, as in the Fama and
        French model, fitted by least squares on the T days all tickers and factors have, with $$f_t$$ the factors (by
        default Mkt-RF, SMB, HML, RMW and CMA) and RF the risk-free rate of the Fama and French dataset. $$hat(Sigma)$$
        is the covariance of the residuals and $$hat(Omega)$$ the covariance of the factors. GRS is F-distributed with
        N and $$T - N - L$$ degrees of freedom, for N tickers and L factors. $$hat(theta_p)^2$$ is the squared (daily)
        Sharpe ratio of the factors and $$hat(theta)^2$$ that of the factors and tickers together: the GRS statistic is
        large when adding the tickers improves the best Sharpe ratio.

        A low p-value means that at least one ticker earns a return the factors do not explain, so the factor model does
        not price this set of assets. A high p-value does not show that the factors price them, only that the data give
        no reason to reject it. The test pools all tickers, so one ticker with a large alpha can drive it, and the
        alphas of the tickers are worth reading one by one.

        For more information about the method, see the following papers:

        - Gibbons, M.R., Ross, S.A. and Shanken, J. (1989). "A Test of the Efficiency of a Given
        Portfolio." Econometrica, 57(5), 1121-1152.
        - Fama, E.F. and French, K.R. (2015). "A Five-Factor Asset Pricing Model." Journal of
        Financial Economics, 116(1), 1-22.

        Also known as: GRS test, Gibbons-Ross-Shanken test, joint alpha test, test of
        mean-variance efficiency.

        Shares similar logic:
        - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

        Args:
            factors_to_calculate (str | list[str] | None, optional): A factor or a list of factors. Options are:
                "Mkt-RF", "SMB", "HML", "RMW", "CMA". Defaults to None, which takes all five; ["Mkt-RF"] tests the CAPM
                and ["Mkt-RF", "SMB", "HML"] the three-factor model.
            region (str, optional): The region whose factors to use (the factors of Ken French's library
                for that region's stocks). Options are: "United States", "Developed", "Developed ex US",
                "Europe", "Japan", "Asia Pacific ex Japan", "North America". Every region's factors are
                U.S. dollar returns. Defaults to "United States".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The GRS statistic, its p-value, the mean absolute daily alpha, the squared
            daily Sharpe ratios of the factors and of the factors and tickers together, and the
            number of days, tickers and factors.

        Notes:
        - The test needs a balanced panel, so it uses the days every ticker and factor has; a
        ticker with a short history shortens the test for all of them.
        - The F distribution is exact for normal residuals; with daily returns, which have fat
        tails, it is an approximation.
        - The test needs more days than tickers and factors together, and is most informative for
        portfolios (such as sector or style ETFs) rather than single stocks.
        - Related measures: `get_fama_and_french_model`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLK", "XLF", "XLE", "XLV", "XLU", "XLP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_grs_test(factors_to_calculate=["Mkt-RF", "SMB", "HML"])
        ```

        Which returns:

        |                                         |     Value |
        |:----------------------------------------|----------:|
        | GRS Statistic                           |    0.532  |
        | P-Value                                 |    0.7843 |
        | Mean Absolute Alpha                     |    0.0001 |
        | Squared Sharpe Ratio Factors            |    0.0061 |
        | Squared Sharpe Ratio Factors and Assets |    0.0087 |
        | Observations                            | 1254      |
        | Assets                                  |    6      |
        | Factors                                 |    3      |
        """
        factors = (
            [factors_to_calculate]
            if isinstance(factors_to_calculate, str)
            else factors_to_calculate or ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
        )

        for factor in factors:
            check_option(
                "factors_to_calculate", factor, ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
            )

        returns = self._get_column("daily", "Return", within_period=False)[
            self._tickers_with_returns
        ].loc[self._start_date : self._end_date]
        # Under two keys, as RF and CMA are tickers as well as factors, and from the first return
        # on, as the factors have a value on the date the prices start too.
        first = returns.first_valid_index()
        combined = get_returns_between_shared_dates(
            pd.concat(
                {
                    "Returns": returns.loc[first:],
                    "Factors": self._get_fama_and_french_dataset(region)
                    .reindex(returns.index)
                    .loc[first:],
                },
                axis=1,
            )
        )
        returns, factor_dataset = combined["Returns"], combined["Factors"]

        result = hypothesis_testing_model.get_grs_test(
            returns.sub(factor_dataset["RF"], axis=0), factor_dataset[factors]
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_carhart_four_factor_model(
        self,
        period: str | None = None,
        region: str = "United States",
        rolling: int | None = None,
        show_full_results: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Carhart four factor model: how much of each asset's excess return the market,
        size, value and momentum factors explain, and its exposure to each of them.

        The Carhart Four Factor model extends the Fama and French Three Factor model with a
        momentum factor, based on the observation that stocks with high prior returns (winners)
        tend to keep outperforming stocks with low prior returns (losers) over the medium term:

            - Market (Mkt-RF): The realized return of the market over the risk-free rate in each period.
            - Size (SMB): The return of small-cap stocks over large-cap stocks.
            - Value (HML): The return of value stocks over growth stocks.
            - Momentum (MOM): The return of prior winner stocks over prior loser stocks.

        The model is a multiple linear regression (ordinary least squares) of the excess return on all four
        factors, which gives the exposure of each asset to these factors over time.

        The formula for the Carhart four factor model is as follows:

        - Excess Return = Intercept + Beta_1 * (Mkt - RF) + Beta_2 * SMB + Beta_3 * HML + Beta_4 * MOM + Residuals

        Where Excess Return is the daily asset return minus RF, the daily risk free rate of the Fama and French
        dataset, so that Mkt - RF is the market factor (Mkt-RF). The regression is fitted on the daily returns within
        each period (such as each quarter).

        A positive Momentum slope means the asset's returns move with the prior winners, a negative one with the prior
        losers, so the slope shows whether the asset takes part in the momentum premium. A Momentum slope that stays
        large next to the Size and Value slopes shows exposure to momentum that the Fama and French three factors do not
        capture. The slope is estimated over short periods, so it can swing with a few months of returns and is worth
        judging over several periods.

        For more information about the method, see the following paper:

        - Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance." The Journal of
        Finance, 52(1), 57-82.

        Also known as: Carhart model, four-factor model, momentum-augmented Fama-French model.

        Referenced against:
        - pyfolio, rolling_regression: https://github.com/stefan-jansen/pyfolio-reloaded/blob/0.10.2/src/pyfolio/timeseries.py#L550

        Shares similar logic:
        - statsmodels, RollingOLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.rolling.RollingOLS.html

        Args:
            period (str, optional): The period for the calculation. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            region (str, optional): The region whose factors to use (the factors of Ken French's library
                for that region's stocks). Options are: "United States", "Developed", "Developed ex US",
                "Europe", "Japan", "Asia Pacific ex Japan", "North America". Every region's factors are
                U.S. dollar returns with the U.S. one-month Treasury bill as the risk-free rate (RF),
                so a ticker quoted in another currency is best analysed with its U.S. dollar returns;
                otherwise the exchange rate's moves end up in the factor loadings, mostly the market
                beta. Defaults to "United States".
            rolling (int | None, optional): The number of trading days of a rolling regression: the regression
                is fitted on the last `rolling` daily observations at every date instead of once per period, so
                the factor loadings show how the exposures move over time (e.g. 126 for the six months pyfolio
                uses). At least 2. Defaults to None.
            show_full_results (bool, optional): Whether to add the standard error, t-statistic and p-value of the
                Intercept and of every factor's slope (without rolling). Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratio values. Defaults to False.
            lag (int or list of int, optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Carhart Four Factor model scores for the specified assets, with a Multi
            Index of (ticker, parameter) as the columns and one row per period.

        Notes:
        - The dataset from Ken French is not always fully up to date. Therefore, some periods could be excluded.
        - There is no regression per day, as a single day holds one daily return and a regression needs many.
        - The factors come from the Fama and French **three** factor file rather than the five factor file
        used by `get_fama_and_french_model`. The two files agree on Mkt-RF, HML and RF but not on SMB: the
        five factor SMB averages three separate size legs, while Carhart (1997) extends the three factor
        model and therefore requires the three factor SMB.
        - The risk-free rate is the Risk Free Rate reported in the Fama and French dataset (used here, rather
        than the Toolkit's own risk-free rate, to stay consistent with the momentum factor's construction).
        - With `rolling` the result has a row per date, the last date of each window. It agrees with pyfolio's
        `timeseries.rolling_regression` of the excess returns on the factors with a `rolling_window` one shorter
        (pyfolio's windows hold `rolling_window` + 1 days).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "HD", "ADBE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_carhart_four_factor_model(period="quarterly")["XOM"].drop(
            columns="Mean Squared Error (MSE)"
        )
        ```

        Which returns:

        |        |   Intercept |   Mkt-RF Slope |   SMB Slope |   HML Slope |   MOM Slope |   R Squared |
        |:-------|------------:|---------------:|------------:|------------:|------------:|------------:|
        | 2025Q1 |      0.0021 |         0.7348 |      0.2724 |      0.4821 |     -0.7229 |      0.3174 |
        | 2025Q2 |     -0.0002 |         0.8878 |     -0.7307 |      1.6059 |     -0.7251 |      0.6806 |
        | 2025Q3 |      0.0003 |         0.3253 |     -0.1809 |      0.6486 |     -0.2372 |      0.2176 |
        | 2025Q4 |      0.0005 |         0.4864 |     -0.2203 |      0.6775 |     -0.0938 |      0.1938 |
        """
        # Carhart (1997) extends the *three* factor model. The three and five factor files share Mkt-RF, HML and RF but their SMB series differ, so the three factor file is the correct source here.  # noqa: E501
        check_rolling(rolling, self._historical_data, "daily")
        if rolling and show_full_results:
            raise InvalidArgumentError(
                "show_full_results gives the statistics of a regression per period, which a rolling regression "
                "does not have. Please leave out rolling or show_full_results."
            )
        three_factor_dataset = (
            performance_model.obtain_fama_and_french_three_factor_dataset(region=region)
        )
        momentum_dataset = performance_model.obtain_carhart_momentum_dataset(
            region=region
        )

        carhart_dataset = three_factor_dataset[["Mkt-RF", "SMB", "HML", "RF"]].merge(
            momentum_dataset, left_index=True, right_index=True
        )
        carhart_dataset = carhart_dataset.rename(columns={"Mom": "MOM"})

        factors_to_calculate = ["Mkt-RF", "SMB", "HML", "MOM"]

        if rolling:
            return self._get_rolling_factor_model(
                carhart_dataset,
                factors_to_calculate,
                rolling,
                rounding=rounding,
                growth=growth,
                lag=lag,
                standardize=standardize,
            )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)

        carhart_period = determine_within_dataset(
            carhart_dataset, period, correlation=False
        )

        # Returns without rows have no index names to merge on.
        merged_df = (
            carhart_period.merge(returns, left_index=True, right_index=True)
            if len(returns)
            else pd.DataFrame()
        )

        if merged_df.empty:
            logger.warning(
                "The returns and the factor data share no dates, so the result is empty."
            )
            statistics = performance_model.get_fama_and_french_model_multi(
                excess_returns=pd.Series(dtype=float),
                factor_dataset=carhart_dataset[factors_to_calculate].iloc[:0],
                show_full_results=show_full_results,
            )[0]
            self._carhart_four_factor_model = empty_statistics(
                returns, statistics.keys()
            )

            return finalize_dataset(
                dataset=self._carhart_four_factor_model,
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                growth=growth,
                lag=lag,
                rounding=rounding,
                standardize=standardize,
                axis="rows",
                row_slice=True,
                transform=transform,
            )

        factor_scores: dict = {}

        # The first index level repeats once per row, so it has to be de-duplicated before iterating or every period is regressed once per day it contains.  # noqa: E501
        dataset_periods = merged_df.index.get_level_values(0).unique()

        logger.info("Calculating Carhart Four Factor Exposures")
        for ticker in self._tickers_with_returns:
            ticker_df = combine_returns_with_factors(
                returns[ticker], carhart_period
            ).reindex(merged_df.index)
            factor_scores[ticker] = {}

            for dataset_period in dataset_periods:
                factor_data = ticker_df.loc[dataset_period][factors_to_calculate]
                excess_returns = (
                    ticker_df.loc[dataset_period][ASSET]
                    - ticker_df.loc[dataset_period]["RF"]
                )

                (
                    factor_scores[ticker][dataset_period],
                    _,
                    error_message,
                ) = performance_model.get_fama_and_french_model_multi(
                    excess_returns=excess_returns,
                    factor_dataset=factor_data,
                    show_full_results=show_full_results,
                )

                if error_message:
                    logger.warning(
                        "%s for %s in %s.", error_message, ticker, dataset_period
                    )

        carhart_model = pd.DataFrame.from_dict(
            {
                (ticker_name, dataset_period): value
                for ticker_name, factor_scores_ticker in factor_scores.items()
                for dataset_period, value in factor_scores_ticker.items()
            },
            orient="index",
        )

        carhart_model = carhart_model.unstack(level=0, sort=False)
        carhart_model.columns = to_multi_index(carhart_model.columns).swaplevel(0, 1)

        tickers_column_order = carhart_model.columns.get_level_values(0).unique()
        parameters_column_order = carhart_model.columns.get_level_values(1).unique()

        carhart_model = (
            carhart_model.sort_index(axis=1)
            .reindex(tickers_column_order, level=0, axis=1)
            .reindex(parameters_column_order, level=1, axis=1)
        )

        self._carhart_four_factor_model = apply_rounding(
            carhart_model, rounding if rounding is not None else self._rounding
        ).loc[self._start_date : self._end_date]

        return finalize_dataset(
            dataset=self._carhart_four_factor_model,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_style_analysis(
        self,
        style_tickers: str | list[str] | None = None,
        period: str = "monthly",
        rolling: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the returns-based style analysis (Sharpe, 1992) of every ticker: the mix of
        style indices, such as growth and value, large and small caps or bonds, whose returns
        track the ticker's returns most closely.

        Returns-based style analysis, introduced by Sharpe (1992), reads the effective asset mix of a fund from its
        returns alone, without knowing its holdings. It finds the mix of style indices, such as growth and value,
        large and small caps or bonds, whose weighted returns track the fund's returns most closely. The weights
        minimize the variance of the difference between the fund's return and the weighted style returns, with
        every weight between 0 and 1 and the weights adding up to 1.

        The R Squared is the share of the fund's variance the styles explain. What they do not explain is the
        Selection Return, the return of the manager's own choices, with its volatility, the Tracking Error. These
        three are in-sample: they are measured over the same returns the weights are fitted to, which flatters the
        fit, as the weights are chosen to explain exactly those returns.

        Estimating the weights over a rolling window shows how a fund's style drifts over time, and gives Sharpe's
        out-of-sample measure of selection. The Out-of-Sample Selection Return of a period is the fund's return of
        that period minus the return of the style mix estimated over the window that ends one period earlier
        (Sharpe uses the previous 60 months). Its average shows whether the manager added value beyond a passive mix
        of the styles the fund was known to follow.

        For more information, see the following paper:

        - Sharpe, W.F. (1992). "Asset Allocation: Management Style and Performance
          Measurement." The Journal of Portfolio Management, 18(2), 7-19.

        Also known as: returns-based style analysis, RBSA, Sharpe style analysis.

        Args:
            style_tickers (str | list[str] | None, optional): The tickers of the style indices, as a
                list or a comma-separated string. Defaults to None, which uses IWD, IWF, IWN, IWO,
                AGG and BIL.
            period (str, optional): The return frequency. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "monthly".
            rolling (int | None, optional): The number of periods of a rolling window to estimate
                the weights over, which adds the Out-of-Sample Selection Return. At least 2. Defaults to None,
                which uses every period.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per ticker the weight of every style, the R Squared, the Selection Return
            and the Tracking Error, or with a rolling window the same and the Out-of-Sample Selection
            Return per date (the last date of every window) and ticker. A ticker with no more
            returns than there are styles (in a window) is NaN.

        Notes:
        - The Selection Return is annualized. The Out-of-Sample Selection Return is a return per period, not
          annualized, and NaN for the first window, which has no earlier estimate.
        - By default the styles are Sharpe's asset classes as ETFs: IWD and IWF for US large cap value and
          growth, IWN and IWO for small cap value and growth, AGG for bonds and BIL for cash. Style tickers
          that are not in the Toolkit are retrieved for the same dates, and every Toolkit ticker that is not a
          style is analyzed against them. "Benchmark" can be one of them.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ARKK", "BRK-B"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2019-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_style_analysis()
        ```

        Which returns:

        |       |    IWD |    IWF |   IWN |    IWO |   AGG |    BIL |   R Squared |   Selection Return |   Tracking Error |
        |:------|-------:|-------:|------:|-------:|------:|-------:|------------:|-------------------:|-----------------:|
        | ARKK  | 0      | 0.0089 |     0 | 0.9911 |     0 | 0      |      0.6125 |             0.0638 |           0.2631 |
        | BRK-B | 0.8794 | 0      |     0 | 0      |     0 | 0.1206 |      0.5662 |             0.0423 |           0.1304 |
        """
        check_rolling(rolling, self._historical_data, period)
        check_period(period, PERIODS_PER_YEAR)
        # A comma-separated string (as the MCP server passes a list) is split.
        style_tickers = (
            STYLE_TICKERS
            if style_tickers is None
            else (
                [
                    ticker.strip()
                    for ticker in style_tickers.split(",")
                    if ticker.strip()
                ]
                if isinstance(style_tickers, str)
                else list(style_tickers)
            )
        )
        returns = self._historical_data[period].loc[:, "Return"]
        if missing := [ticker for ticker in style_tickers if ticker not in returns]:
            if self._returns_function is None:
                raise InvalidArgumentError(
                    f"The style tickers {', '.join(missing)} are not part of the Toolkit; add "
                    "them to its tickers."
                )
            # Sorted, as the dates only the style tickers have would otherwise follow all the others (pandas keeps the order of a PeriodIndex union) and break the date range and the rolling windows.  # noqa: E501
            returns = pd.concat(
                [
                    returns,
                    self._returns_function(missing, period).reindex(columns=missing),
                ],
                axis=1,
            ).sort_index()
        funds = [
            ticker
            for ticker in self._tickers_with_returns
            if ticker not in style_tickers
        ]
        if not funds:
            raise InvalidArgumentError(
                "Every ticker is a style ticker, so there is nothing to analyze; add the fund "
                "tickers to the Toolkit or pass fewer style_tickers."
            )

        returns = returns.loc[
            self._start_date : self._end_date, [*funds, *style_tickers]
        ]
        # When the prices start within the range, their first period has no prior close and so no return for any ticker; leaving it in would give the first window one observation fewer than `rolling`.  # noqa: E501
        if (first_return := returns.first_valid_index()) is not None:
            returns = returns.loc[first_return:]
        periods_per_year = PERIODS_PER_YEAR[period]

        # A fund with too few returns (a recent listing, say) comes back as NaN in the model, so it does not empty the result of every other fund.  # noqa: E501
        if rolling is None:
            result = pd.DataFrame(
                {
                    fund: performance_model.get_style_analysis(
                        returns[fund], returns[style_tickers], periods_per_year
                    )
                    for fund in funds
                }
            ).T
            # Sharpe's weights need more returns than styles, on the dates the fund and every style have one.  # noqa: E501
            warn_about_short_histories(
                result.notna().any(axis=1),
                pd.Series(
                    {
                        fund: len(returns[[fund, *style_tickers]].dropna())
                        for fund in funds
                    }
                ),
                "style analysis",
                f"the weights of {len(style_tickers)} styles need {len(style_tickers) + 1} {period} "
                "returns on dates the fund and every style have one",
                "Pass an earlier start_date, fewer style_tickers or a shorter period, such as monthly.",
                needed=len(style_tickers) + 1,
            )
        else:
            result = pd.concat(
                {
                    fund: performance_model.get_style_analysis(
                        returns[fund],
                        returns[style_tickers],
                        periods_per_year,
                        window=rolling,
                    )
                    for fund in funds
                },
                axis=1,
            )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_alpha(
        self,
        period: str | None = None,
        show_full_results: bool = False,
        rolling: int | None = None,
        method: Literal["standard", "annualized", "jensen"] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Alpha: how much an asset returned above (or below) its benchmark, as the plain
        difference of the returns, the annualized Active Premium or Jensen's Alpha above the return its
        Beta explains.

        Alpha is the part of a return that the benchmark does not explain: what an investment earned above or below
        what holding the benchmark would have given. As the benchmark itself can be held passively, Alpha measures
        whether stock selection or timing added value. The measures differ in what they take as the return the
        investment should have earned: the benchmark's own return, or the return the Capital Asset Pricing Model
        (CAPM) expects for the investment's market risk.

        The Alpha is the plain difference between the return of an asset and that of its benchmark over the same period,
        also called the active return. It makes no adjustment for risk: an asset with a Beta of 2 shows a large positive
        Alpha in a rising market without any skill.

        The formula for the Alpha is as follows:

        - Alpha = R_a - R_m

        Where $$R_a$$ is the return of the asset and $$R_m$$ that of the benchmark over the period, each the daily returns
        within the period compounded. Over a rolling window the Alpha is the average of that difference over the periods
        of the window.

        A positive Alpha means the investment beat the return it is measured against, a negative one that it fell
        short of it. One period of outperformance is weak evidence of skill, as Alpha is noisy, so look at it over
        several periods or next to its risk (the Appraisal Ratio and the Information Ratio scale it by that).

        The Active Premium is the difference between the annualized return of an asset and that of its benchmark over the
        whole date range, the annualized active return of Bacon (2008). Where the Alpha compares the returns of each
        period, the Active Premium compares the growth rates over the full history in one number per asset, so it says by
        how much a year the asset grew faster or slower than the benchmark.

        The formula for the Active Premium first annualizes the N daily returns $$R_i$$ of each series, with q the number
        of returns in a year:

        - Annualized Return = prod(i=1..N, 1 + R_i)^(q / N) - 1

        It then takes the difference of the annualized returns of the asset and the benchmark:

        - Active Premium = Annualized Return_a - Annualized Return_m

        Where q is 252 for a stock, or 365 for a ticker that trades on weekends such as a cryptocurrency. As it compounds
        the returns, it is not the annualized average of the Alpha of each period: an asset can beat its benchmark in most
        years and still show a negative Active Premium after one large loss.

        The Jensen Alpha is the return of an asset above the return that the Capital Asset Pricing Model expects for its
        Beta. Jensen (1968) introduced it to test whether mutual funds beat the market once their market risk is taken
        into account, and found that on average they did not. Where the Alpha credits a manager for simply holding more
        market risk in a rising market, the Jensen Alpha does not.

        The formula for the Jensen Alpha is as follows:

        - Jensen Alpha = R_a - (R_f + Beta * (R_m - R_f))

        Where $$R_a$$ is the return of the asset, $$R_m$$ that of the benchmark and $$R_f$$ the risk free rate over the
        period, and Beta the slope of the asset returns on the benchmark returns from the daily returns within the period.
        The term in parentheses is the CAPM expected return. A positive Jensen Alpha means the asset earned more than its
        market risk alone justifies; it depends on the benchmark and on the Beta, so a poor proxy for the market or a
        noisy Beta shifts it.

        For more information, see the following sources:

        - Alpha, Active Premium: Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons.
        - Jensen Alpha: Jensen, M.C. (1968). "The Performance of Mutual Funds in the Period 1945-1964." The Journal
        of Finance, 23(2), 389-416.

        Also known as:
        - Alpha: active return, outperformance
        - Active Premium: annualized active return
        - Jensen Alpha: Jensen's alpha, CAPM alpha

        Referenced against:
        - PerformanceAnalytics (R), Return.annualized (Active Premium): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.annualized.R#L39

        Shares similar logic:
        - PerformanceAnalytics (R), CAPM.jensenAlpha (Jensen Alpha): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.jensenAlpha.R#L34
        - empyrical, alpha (Jensen Alpha): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1154
        - empyrical, annual_return (Active Premium): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L408
        - empyrical, roll_alpha_beta (Jensen Alpha): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1058
        - PerformanceAnalytics (R), CAPM.beta (Jensen Alpha): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L89
        - empyrical, beta (Jensen Alpha): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1314
        - PerformanceAnalytics (R), ActivePremium (Active Premium): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ActivePremium.R#L35

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            show_full_results (bool, optional): Whether to show the actual and benchmark returns next to the
                Alpha. Only used when method="standard" or "annualized". Defaults to False.
            rolling (int, optional): The rolling window size to use for the calculation, in periods, across
            the full return history instead of per `period`. With the standard method Alpha is the rolling
            mean excess return over this many periods; with the Jensen method it is the window of the Beta,
            estimated from the period returns of the last `rolling` periods instead of from the daily
            returns within each period. Not used with the annualized method. At least 2. Defaults to None.
            method (str, optional): The Alpha. Options are: "standard" (Alpha, the difference of the returns of
                each period), "annualized" (Active Premium, the difference of the annualized returns
                over the whole date range, one value per ticker; `period` and `rolling` are then not used),
                "jensen" (Jensen Alpha, the return of each period above the CAPM expected return).
                Defaults to "standard".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Alpha values. With the annualized method a Series with the Active Premium per
            ticker, or with show_full_results=True a DataFrame with the annualized return of each
            ticker and of the benchmark next to it. With the Jensen method Jensen's Alpha values, with
            the periods without a value left out.

        Notes:
        - A ticker that listed (or stopped trading) within a period is compared with the benchmark over the dates it
        traded, not over the whole period. The full results show the benchmark return of the whole period.
        - The annualized method agrees with PerformanceAnalytics' ActivePremium on the daily returns (252 observations
        a year). PerformanceAnalytics compares on the dates both have a return; the Toolkit annualizes each on
        its own calendar within the ticker's history, so a cryptocurrency keeps its weekend returns.
        - With the Jensen method, a daily period has no Beta within it, as the standard deviation of a single day is
        close to zero, so it gives no useful insights. The risk-free rate is the Toolkit's risk free rate, the 10-year
        US Treasury yield by default. Many textbook definitions (Sharpe, 1994; the Ken French factors) use a
        short-term Treasury bill instead, which the Toolkit uses when initialised with the 13-week Treasury bill as
        its risk free rate.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["COST", "WMT", "TGT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_alpha()
        ```

        Which returns:

        | Date   |    COST |     WMT |     TGT |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.2309 | -0.2676 |  0.0418 |
        | 2022   | -0.0087 |  0.177  | -0.1607 |
        | 2023   |  0.2283 | -0.1329 | -0.2753 |
        | 2024   |  0.1474 |  0.491  | -0.2715 |
        | 2025   | -0.2311 |  0.0677 | -0.4222 |
        """
        check_rolling(
            rolling,
            self._historical_data,
            period or ("quarterly" if self._quarterly else "yearly"),
        )
        check_option("method", method, ("standard", "annualized", "jensen"))

        if method == "jensen":
            period = period if period else "quarterly" if self._quarterly else "yearly"

            # With a rolling window the Beta comes from the period returns of the window,
            # otherwise from the daily returns within each period.
            within_period = not rolling
            returns = self._get_column(period, "Return", within_period=within_period)
            benchmark_returns = (
                self._get_benchmark_per_ticker(period)
                if rolling
                else self._get_column(
                    period, "Return", within_period=True, benchmark=True
                )
            )
            beta = (
                performance_model.get_beta(returns, benchmark_returns, window=rolling)
                if rolling
                else performance_model.get_beta(returns, benchmark_returns)
            )

            jensens_alpha = performance_model.get_jensens_alpha(
                self._get_column(period, "Return", within_period=False),
                self._risk_free_rate_data[period],
                beta,
                self._get_benchmark_per_ticker(period),
            )

            return finalize_dataset(
                dataset=jensens_alpha,
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                growth=growth,
                lag=lag,
                rounding=rounding,
                standardize=standardize,
                axis="rows",
                row_slice=True,
                dropna=True,
                transform=transform,
            )

        if method == "annualized":
            daily_returns, annualized_return = self._get_whole_sample_returns()
            benchmark_daily_returns, _ = self._get_whole_sample_returns(benchmark=True)
            benchmark_observations_per_year = get_observations_per_year(
                benchmark_daily_returns
            )

            # The benchmark over the history of each ticker.
            benchmark_annualized_return = pd.Series(
                {
                    ticker: performance_model.get_annualized_return(
                        benchmark_daily_returns.loc[
                            daily_returns[ticker]
                            .first_valid_index() : daily_returns[ticker]
                            .last_valid_index()
                        ],
                        benchmark_observations_per_year,
                    )
                    for ticker in daily_returns.columns
                },
                dtype=float,
            )
            active_premium = annualized_return - benchmark_annualized_return

            if show_full_results:
                active_premium = pd.concat(
                    {
                        "Annualized Return": annualized_return,
                        "Benchmark Annualized Return": benchmark_annualized_return,
                        "Active Premium": active_premium,
                    },
                    axis=1,
                )

            return finalize_dataset(
                dataset=active_premium,
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                rounding=rounding,
                apply_slice=False,
                transform=transform,
            )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=False)
        benchmark_returns = self._get_benchmark_per_ticker(period)

        if rolling:
            alpha = performance_model.get_alpha(
                returns, benchmark_returns, window=rolling
            )
        else:
            alpha = performance_model.get_alpha(returns, benchmark_returns)

        alpha = apply_rounding(
            alpha, rounding if rounding is not None else self._rounding
        ).loc[self._start_date : self._end_date]

        alpha = alpha.dropna(how="all", axis=0)

        if show_full_results:
            full_results = pd.concat(
                [
                    returns,
                    self._get_column(
                        period, "Return", within_period=False, benchmark=True
                    ),
                    alpha,
                ],
                axis=1,
            ).loc[self._start_date : self._end_date]
            full_results.columns = (
                [f"Actual Return {ticker}" for ticker in self._tickers_with_returns]
                + ["Benchmark Returns"]
                + [f"Alpha {ticker}" for ticker in self._tickers_with_returns]
            )

            return full_results

        return finalize_dataset(
            dataset=alpha,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_treynor_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        modified: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Treynor Ratio: the excess return an asset earns per unit of market risk (Beta),
        which judges its return against the risk that diversification cannot remove.

        The Treynor Ratio, introduced by Treynor (1965), evaluates the performance of an investment in relation to
        its market risk exposure: the return above the risk-free rate it earns for each unit of Beta. Where the
        Sharpe ratio divides by the total volatility, the Treynor Ratio divides by the market risk only, as the rest
        of the risk disappears in a diversified portfolio.

        The formula for the Treynor Ratio is as follows:

        - Treynor Ratio = (Portfolio Return - Risk Free Rate) / Portfolio Beta

        Where the Portfolio Return is the daily returns within each period compounded, so the first period of the
        date range has a value as well.

        A higher Treynor Ratio means more excess return per unit of market risk. Because it divides by the market
        risk only, it suits a holding within a larger, diversified portfolio. Compare it with the benchmark's own
        Treynor Ratio, its return above the risk free rate, as the benchmark has a Beta of 1. The main trap is a
        Beta close to zero or below it, which makes the ratio very large or turns its sign around, so it no longer
        ranks investments.

        The Modified Treynor Ratio of Bacon (2008) is the return above the risk-free rate per unit of systematic risk,
        Beta times the volatility of the benchmark, which expresses the excess return per unit of market-driven
        volatility like a Sharpe ratio.

        The formula for the Modified Treynor Ratio is as follows:

        - Modified Treynor Ratio = (Portfolio Return - Risk Free Rate) / (Portfolio Beta * Benchmark Volatility)

        Where the Portfolio Return is the daily returns within each period compounded and the benchmark volatility is
        the standard deviation of its daily returns within the period scaled to the period ($$sqrt(252)$$ for a year),
        or the standard deviation of its returns over the rolling window.

        A higher Modified Treynor Ratio means more excess return per unit of market-driven volatility. Compare it with
        the benchmark's own value, which is its Sharpe ratio, as the benchmark's Beta is 1. A Beta close to zero or
        below it makes the ratio very large or turns its sign around.

        Also known as: Treynor's measure, reward-to-volatility ratio.

        For more information, see the following sources:

        - Treynor, J.L. (1965). "How to Rate Management of Investment Funds." Harvard Business
        Review, 43(1), 63-75.
        - Modified Treynor Ratio: Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and
        Attribution." 2nd edition, John Wiley & Sons, p. 77.

        Referenced against:
        - PerformanceAnalytics (R), TreynorRatio (Modified Treynor Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/TreynorRatio.R#L47

        Shares similar logic:
        - quantstats, treynor_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1469
        - empyrical, roll_alpha_beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1058
        - PerformanceAnalytics (R), CAPM.beta: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L89
        - empyrical, beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1314

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set, Beta
            is estimated over a rolling window of this many periods across the full return history
            instead of per `period`, and the excess return is the mean excess return of the `period`
            returns over the same window, as for the rolling Sharpe ratio. At least 2. Defaults to None.
            modified (bool, optional): Whether to return the modified Treynor ratio, the excess return
            divided by Beta times the benchmark volatility. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Treynor Ratio values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the
        Treynor Ratio per day is then computed from the intraday bars within each day, and with `rolling` it runs over
        a rolling window of daily returns. Without either, a single day holds one return, so the call raises an error.
        - PerformanceAnalytics' TreynorRatio annualizes the excess return over the whole sample and estimates
        Beta on excess returns; the Toolkit takes the return and Beta of each period (Beta on the daily returns
        within it). The modified ratio follows the same formula.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["UNP", "UPS", "FDX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_treynor_ratio()
        ```

        Which returns:

        | Date   |     UNP |     UPS |     FDX |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.2343 |  0.3679 | -0.0076 |
        | 2022   | -0.2787 | -0.2133 | -0.3425 |
        | 2023   |  0.2005 | -0.0898 |  0.4281 |
        | 2024   | -0.1635 | -0.339  |  0.1565 |
        | 2025   | -0.0065 | -0.265  |  0.008  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            benchmark_returns = self._get_benchmark_per_ticker(period)

            beta = performance_model.get_beta(
                returns, benchmark_returns, window=rolling
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            benchmark_returns = self._get_column(
                period, "Return", within_period=True, benchmark=True
            )

            beta = performance_model.get_beta(returns, benchmark_returns)

        period_returns = self._get_column(period, "Return", within_period=False)
        risk_free_rate = self._risk_free_rate_data[period][period_returns.columns]

        treynor_ratio = performance_model.get_treynor_ratio(
            period_returns,
            risk_free_rate,
            beta,
            self._get_benchmark_volatility(period, rolling) if modified else None,
            window=rolling,
        )

        return finalize_dataset(
            dataset=treynor_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_sharpe_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "standard",
            "smart",
            "lo",
            "adjusted",
            "probabilistic",
            "deflated",
        ] = "standard",
        benchmark_sharpe_ratio: float = 0.0,
        trials_window: int | None = None,
        n_trials: int | None = None,
        lags: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        annualize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Sharpe ratio: the excess return an asset earns per unit of volatility, the
        risk-adjusted return that makes assets with different risks comparable.

        The Sharpe Ratio is the return an asset earns above the risk free rate for each unit of its volatility. It
        answers whether a higher return is worth the extra risk, so that a calm and a volatile asset can be
        compared.

        The formula for the Sharpe Ratio is as follows:

        - Sharpe Ratio = mean(R - R_f) / std(R - R_f)

        Where R is the return of the asset and $$R_f$$ the risk free rate over the same period, and the mean and the
        standard deviation run over the returns of the sample, for example the daily returns within a year. A higher
        Sharpe Ratio is a better risk-adjusted return; a negative one means the asset earned less than the risk free
        rate. The ratio of daily returns is much smaller than the annualized figures usually quoted, by about the square
        root of the number of returns in a year, so compare ratios on the same frequency. It penalizes upside and
        downside volatility alike, and it can be raised by strategies that sell tail risk, whose rare large losses barely
        show in the standard deviation of a short sample.

        Sharpe (1966) first ranked mutual funds this way and called the measure the reward-to-variability ratio. The
        standard deviation treats every return as drawn from the same normal distribution, independent of the one
        before. Returns can be skewed, fat-tailed and serially correlated, and a ratio estimated from a few years of
        data is uncertain, so the variants correct the ratio for the shape of the returns, for their serial
        correlation or for the uncertainty of the estimate.

        The Smart Sharpe Ratio of quantstats divides the Sharpe Ratio by an autocorrelation penalty, so that
        serially correlated returns no longer flatter it. When returns are positively autocorrelated, as for the
        smoothed prices of illiquid assets, the standard deviation of one return understates the risk of holding the
        asset over several periods.

        The formula for the Smart Sharpe Ratio is as follows:

        - Smart Sharpe Ratio = SR / sqrt(1 + 2 * sum(k=1..n-1, (n - k) / n * abs(rho)^k))

        Where SR is the Sharpe Ratio, n the number of excess returns and $$rho$$ their first-order autocorrelation, so
        the autocorrelation at lag k is taken as rho to the power k. It simplifies the correction of Lo (2002), which
        uses the autocorrelation at every lag rather than powers of the first one, and it penalizes negative
        autocorrelation as well, which in fact lowers the risk over several periods.

        The Smart Sharpe Ratio is never larger in size than the Sharpe Ratio, as the penalty is at least 1, so the gap
        between the two for the same asset is how much positive autocorrelation flatters the plain ratio. Without
        autocorrelation the two are equal, and the stronger the positive autocorrelation, the lower the Smart Sharpe
        Ratio is. Negative autocorrelation raises the penalty as well, although it lowers the risk of holding the asset
        over several periods, so a Smart Sharpe Ratio below the Sharpe Ratio can overstate that risk when the
        autocorrelation is negative.

        The Lo Annualized Sharpe Ratio is the Sharpe Ratio annualized as Lo (2002) proposes, with the annualization
        corrected for serially correlated returns. Multiplying a Sharpe Ratio by the square root of the number of returns
        in a year assumes independent returns; with autocorrelated returns (smoothed prices of illiquid assets and hedge
        funds, momentum or mean reversion) the variance of a yearly return is no longer that many times the variance of
        one return, and the usual annualization overstates or understates the ratio.

        The formula for the Lo Annualized Sharpe Ratio first sets the annualization factor $$eta(q)$$, from the number q
        of returns in a year and the sample autocorrelations $$rho_k$$ of the excess returns at every lag k:

        - eta(q) = q / sqrt(q + 2 * sum(k=1..q-1, (q - k) * rho_k))

        It then scales the Sharpe Ratio SR of one return with that factor in place of the square root of q:

        - Lo Annualized Sharpe Ratio = eta(q) * SR

        Without autocorrelation $$eta(q)$$ equals the square root of q. Positive autocorrelation lowers the ratio below
        the usual annualized Sharpe Ratio and negative autocorrelation raises it. Lo found that for hedge funds with
        smoothed returns the usual annualization overstates the Sharpe Ratio considerably. It needs a long sample, as the
        autocorrelations at many lags are themselves estimated with error.

        The Adjusted Sharpe Ratio of Pezier and White (2008) corrects the Sharpe Ratio for the skewness and kurtosis of
        the returns. An investor with an exponential utility does not only care about the mean and the variance: negative
        skewness (large, infrequent losses) and fat tails reduce the utility of a return stream. The adjustment, a
        Taylor expansion of that utility, lowers the ratio of a strategy with such a profile and raises that of one with
        positive skewness, so two strategies with the same Sharpe Ratio but different tails are no longer scored alike.

        The formula for the Adjusted Sharpe Ratio is as follows:

        - Adjusted Sharpe Ratio = SR * (1 + S / 6 * SR - (K - 3) / 24 * SR^2)

        Where SR is the Sharpe Ratio, S the skewness and K the kurtosis of the excess returns (3 for a normal
        distribution).

        Compare the Adjusted Sharpe Ratio with the Sharpe Ratio of the same asset: a lower value means that negative
        skewness or fat tails cost it, a higher one that positive skewness helps it. For normal returns the two are
        equal, and the gap grows with the ratio itself, so it matters most for high ratios and hardly at all for a ratio
        of daily returns.

        The Probabilistic Sharpe Ratio (PSR) of Bailey and López de Prado (2012) is the probability that the true Sharpe
        Ratio of an asset is above a benchmark Sharpe Ratio, given the length of the sample and the skewness and kurtosis
        of the returns. A Sharpe Ratio is an estimate: a short, lumpy sample can show a high ratio by chance, and skewed,
        fat-tailed returns make the estimate less precise than the normal distribution suggests. The PSR folds that
        uncertainty into one number.

        The formula for the Probabilistic Sharpe Ratio is as follows:

        - PSR(SR_star) = Phi((hat(SR) - SR_star) * sqrt(n - 1) / sqrt(1 - gamma_3 * hat(SR) + (gamma_4 - 1) / 4 *
          hat(SR)^2))

        Where $$hat(SR)$$ is the observed Sharpe Ratio, $$SR_star$$ the benchmark Sharpe Ratio (0 tests for any skill at
        all), n the number of returns, $$gamma_3$$ the skewness and $$gamma_4$$ the kurtosis of the returns (3 for a
        normal distribution), and $$Phi$$ the standard normal distribution function. It is a probability between 0 and 1,
        and it does not depend on the time scale, as long as the observed and the benchmark Sharpe Ratio share it.

        Read the PSR as the confidence that the true Sharpe Ratio beats the benchmark: close to 1 it is very likely
        above, near 0.5 the sample cannot tell it from the benchmark, and a low value means the observed ratio could
        be noise. For a positive Sharpe Ratio a longer sample raises it, while negative skewness or fat tails lower
        it, since both widen the denominator.

        The Deflated Sharpe Ratio (DSR) of Bailey and López de Prado (2014) is the Probabilistic Sharpe Ratio against the
        best Sharpe Ratio that luck alone would give among the strategies tried. A reported Sharpe Ratio is often the
        best of many variations, parameter combinations or lookback windows tried in a backtest, and the more are tried,
        the higher the best one is by chance even without skill (selection bias, or backtest overfitting).

        The formula for the Deflated Sharpe Ratio first estimates the expected maximum $$Sharpe Ratio SR_star$$ of N
        independent trials without skill, from the variance of the Sharpe Ratios across the trials, with $$gamma$$ the
        Euler-Mascheroni constant (about 0.5772), e Euler's number and $$Phi_inv$$ the inverse of the standard normal
        distribution function:

        - SR_star = sqrt(Var(SR Trials)) * ((1 - gamma) * Phi_inv(1 - 1 / N) + gamma * Phi_inv(1 - 1 / (N * e)))

        It then takes the Probabilistic Sharpe Ratio of the observed Sharpe Ratio against that benchmark, with the same
        skewness, kurtosis and number of returns:

        - DSR = PSR(SR_star)

        As $$SR_star$$ grows with the number of trials, the DSR is never above the Probabilistic Sharpe Ratio against a
        benchmark of 0, and the more trials, the more a backtest has to show before it is convincing. The correction is
        only as good as the number of trials, which only the person who ran the backtest knows.

        For more information, see the following sources:

        - Sharpe Ratio: Sharpe, W.F. (1966). "Mutual Fund Performance." Journal of Business, 39(1), 119-138.
        - Sharpe Ratio: Sharpe, W.F. (1994). "The Sharpe Ratio." Journal of Portfolio Management, 21(1), 49-58.
        - Smart Sharpe Ratio, Lo Annualized Sharpe Ratio: Lo, A.W. (2002). "The Statistics of Sharpe Ratios." Financial
        Analysts Journal, 58(4), 36-52.
        - Lo Annualized Sharpe Ratio: Moran, P.A.P. (1948). "Some Theorems on Time Series: II. The Significance of the
        Serial Correlation Coefficient." Biometrika, 35(3/4), 255-260.
        - Lo Annualized Sharpe Ratio: Newey, W.K. and West, K.D. (1994). "Automatic Lag Selection in Covariance Matrix
        Estimation." Review of Economic Studies, 61(4), 631-653.
        - Adjusted Sharpe Ratio: Pezier, J. and White, A. (2008). "The Relative Merits of Alternative Investments in
        Passive Portfolios." Journal of Alternative Investments, 10(4), 37-49.
        - Probabilistic Sharpe Ratio: Bailey, D.H. and López de Prado, M. (2012). "The Sharpe Ratio Efficient
        Frontier." Journal of Risk, 15(2), 3-44.
        - Deflated Sharpe Ratio: Bailey, D.H. and López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for
        Selection Bias, Backtest Overfitting, and Non-Normality." Journal of Portfolio Management, 40(5), 94-107.

        Also known as:
        - Sharpe Ratio: SR, reward-to-variability ratio
        - Smart Sharpe Ratio: smart Sharpe, autocorrelation-penalized Sharpe ratio
        - Lo Annualized Sharpe Ratio: Lo Sharpe ratio, Lo adjusted Sharpe ratio, autocorrelation-adjusted Sharpe ratio
        - Adjusted Sharpe Ratio: ASR, Pezier-White adjusted Sharpe ratio, skewness and kurtosis adjusted Sharpe ratio
        - Probabilistic Sharpe Ratio: PSR, Sharpe ratio significance probability
        - Deflated Sharpe Ratio: DSR, selection-bias-adjusted Sharpe ratio

        Referenced against:
        - quantstats, smart_sharpe (Smart Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1000
        - quantstats, autocorr_penalty (Smart Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L875
        - quantstats, probabilistic_sortino_ratio (Probabilistic Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1404
        - quantstats, probabilistic_adjusted_sortino_ratio (Probabilistic Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1434

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess (Sharpe Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - quantstats, rolling_sharpe (Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1030
        - PerformanceAnalytics (R), SharpeRatio (Sharpe Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SharpeRatio.R#L80
        - empyrical, sharpe_ratio (Sharpe Ratio): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L652
        - quantstats, sharpe (Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L938
        - PerformanceAnalytics (R), AdjustedSharpeRatio (Adjusted Sharpe Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/AdjustedSharpeRatio.R#L35
        - quantstats, probabilistic_ratio (Probabilistic Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1297
        - quantstats, probabilistic_sharpe_ratio (Probabilistic Sharpe Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1369
        - PerformanceAnalytics (R), ProbSharpeRatio (Probabilistic Sharpe Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ProbSharpeRatio.R#L47
        - RiskLabAI, probabilistic_sharpe_ratio (Probabilistic Sharpe Ratio): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/probabilistic_sharpe_ratio.py#L16
        - ffn, calc_deflated_sharpe_ratio (Deflated Sharpe Ratio): https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L3077
        - ffn, calc_expected_max_sharpe (Deflated Sharpe Ratio): https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L3048

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling period to use for the calculation. If you select
            period = 'monthly' and set rolling to 12 you obtain the rolling 12-month Sharpe Ratio.
            At least 2. Defaults to None, which calculates the Sharpe ratio within each period.
            method (str, optional): Which Sharpe ratio to calculate, as described above. Options are:
                "standard" (Sharpe Ratio), "smart" (Smart Sharpe Ratio, with an autocorrelation penalty), "lo"
                (Lo Annualized Sharpe Ratio, always annualized), "adjusted" (Adjusted Sharpe Ratio, for skewness and
                kurtosis), "probabilistic" (Probabilistic Sharpe Ratio, a probability), "deflated" (Deflated
                Sharpe Ratio, a probability). Defaults to "standard".
            benchmark_sharpe_ratio (float, optional): The hypothesized or benchmark Sharpe ratio
            (SR*) to test the observed Sharpe ratio against. Only used when method="probabilistic".
            It is a per-observation Sharpe ratio, or an annualized one when annualize=True.
            Defaults to 0.0, i.e. testing whether the strategy has any skill at all above doing nothing.
            trials_window (int, optional): The window size of the auxiliary rolling Sharpe ratio
            series that approximates `Var[SR_trials]` and the default `n_trials`, see the Notes. Only
            used when method="deflated". It counts observations of the returns the Sharpe ratio is
            computed from: daily (or intraday) observations for the Sharpe ratio per period, and
            observations of `period` when `rolling` is set. Defaults to None, which uses, per ticker,
            the median number of its observations in a period (so each trial spans about one period)
            for the Sharpe ratio per period, and half of its return history for a rolling Sharpe
            ratio so that enough overlapping windows exist regardless of `period` or date range.
            n_trials (int, optional): The number of independent (or effectively independent)
            strategy variations, parameter combinations, or lookback windows tried before
            arriving at the reported Sharpe ratio. Only used when method="deflated". Defaults to
            None, which falls back to the number of non-overlapping windows of `trials_window`
            observations the returns hold (at least 1), since the overlapping windows of the
            auxiliary rolling Sharpe ratio series are not independent trials. Pass this explicitly
            whenever the actual number of trials is known.
            lags (int, optional): The number of autocorrelation lags in Lo's η(q). Only used when
            method="lo". Defaults to None, which uses the Newey and West (1994) rule
            floor(4 * (n / 100)^(2/9)) on the n observations (4 for a year of daily returns),
            capped at q − 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            annualize (bool, optional): Whether to annualize the Sharpe ratio, multiplying it by
                the square root of the number of observations in a year: 252 for the daily
                returns within each period (365 for a ticker that trades on weekends, such as a
                cryptocurrency), those
                days times the median number of bars per day for the intraday returns within a
                day (period="daily" with an intraday_period), or the periods in a year for a
                rolling Sharpe ratio (e.g. 12 for monthly, and the daily observations per year
                of each ticker for daily). This applies to method="standard", "smart" and
                "adjusted" (which adjusts the annualized Sharpe ratio); method="lo" is annualized
                either way. The probabilistic and deflated
                methods return probabilities, which do not depend on the time scale as long as the
                observed and the benchmark Sharpe ratio share it (Bailey and López de Prado, 2012),
                so annualize=True returns the same probability; for method="probabilistic" it reads
                `benchmark_sharpe_ratio` as an annualized Sharpe ratio. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Sharpe ratio values. For the Probabilistic and Deflated Sharpe Ratios
            these are probabilities between 0 and 1 rather than ratios.

        Notes:
        - By default one Sharpe ratio is reported per `period`, computed from the daily excess returns within that
        period. With `rolling`, `period` sets the frequency of the returns themselves and the ratio is computed over
        a rolling window of `rolling` such returns.
        - The result is not annualized by default: it is a per-observation Sharpe ratio, so a value computed from
        daily returns is roughly $$sqrt(252)$$ smaller than the annualized figure usually quoted ($$sqrt(52)$$,
        $$sqrt(12)$$ and $$sqrt(4)$$ for weekly, monthly and quarterly returns). `annualize` multiplies by that factor.
        - The Lo Annualized Sharpe Ratio sums the autocorrelations over `lags` lags and takes those beyond them as 0,
        as sample autocorrelations at lags close to the sample size rest on a handful of pairs. Each ρ_k is
        corrected for its small-sample bias −(n − k) / (n · (n − 1)) (Moran, 1948), which the (q − k) weights
        would otherwise turn into an overstated ratio on short samples. Fewer than 30 observations give NaN: a week or a
        month of daily returns, or a rolling window below 30, so use quarterly or yearly periods or a longer
        window. The result is always annualized.
        - The Deflated Sharpe Ratio needs the variance of the Sharpe ratios of the trials and their number, which
        the Toolkit has no record of. As an approximation, the variance is that of an auxiliary rolling Sharpe ratio
        over a `trials_window`-sized window across the full return history, built from the same returns as the
        Sharpe ratio being deflated (the daily excess returns for the Sharpe ratio per period, the excess returns of
        `period` for a rolling one). `n_trials` defaults to the number of non-overlapping `trials_window`-sized
        windows (at least 1), as overlapping windows share most of their returns and counting each as a trial would
        overstate N (Bailey and López de Prado, 2014). Pass `n_trials` whenever the number of variations tried is
        known, as the quality of the correction depends directly on it.
        - The daily period needs intraday data (initialise the Toolkit with an intraday period): the ratio per day
        is then computed from the intraday bars within each day, with the daily risk free rate spread over the
        bars of a day. Without intraday data a single day holds one return, so the call raises an error.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default, while Sharpe
        (1994) and the Ken French factor files use a short-term Treasury bill; initialise the Toolkit with the 13-week
        Treasury bill as its risk free rate (the 5, 10 and 30 year yields are the other choices) for a short rate.
        - With annualize=True the Adjusted Sharpe Ratio adjusts the annualized Sharpe ratio, as Pezier and White
        (2008) and PerformanceAnalytics' AdjustedSharpeRatio do, with the skewness and kurtosis of the returns
        within the period (or the rolling window). Without it the per-observation Sharpe ratio is adjusted, where
        the corrections are small. The skewness and kurtosis are the bias-corrected sample estimates, where
        PerformanceAnalytics takes the moment (population) estimates, so the two differ slightly on short samples.
        - The Adjusted, Probabilistic and Deflated Sharpe Ratios use the **non-excess (raw)** kurtosis
        convention, i.e. a Normal distribution has a kurtosis of 3, not 0, the non-excess kurtosis of
        `risk_model.get_kurtosis`.
        - The Probabilistic Sharpe Ratio is the probability that each Sharpe ratio is genuine,
        i.e. above `benchmark_sharpe_ratio` once the sample length, skewness and kurtosis are accounted for.
        - The Smart Sharpe ratio agrees with quantstats' `smart_sharpe` on the same excess returns; quantstats returns a
        penalty of 1 where the autocorrelation is undefined (fewer than two returns, or returns without variation),
        the Toolkit NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "TLT", "GLD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.performance.get_sharpe_ratio(annualize=True)
        ```

        Which returns:

        | Date   |     SPY |     TLT |     GLD |   BTCUSD |
        |:-------|--------:|--------:|--------:|---------:|
        | 2021   |  2.022  | -0.3656 | -0.5163 |   0.9441 |
        | 2022   | -0.8297 | -1.8879 | -0.1655 |  -1.3294 |
        | 2023   |  1.5607 |  0.03   |  0.6757 |   2.2623 |
        | 2024   |  1.5036 | -0.811  |  1.375  |   1.666  |
        | 2025   |  0.7247 |  0.0591 |  2.3919 |  -0.0457 |
        """
        check_option(
            "method",
            method,
            (
                "standard",
                "smart",
                "lo",
                "adjusted",
                "probabilistic",
                "deflated",
            ),
        )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            full_excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )

        if rolling:
            excess_return = full_excess_return
            sharpe_ratio = performance_model.get_sharpe_ratio(
                excess_return, window=rolling
            )
        else:
            excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )
            sharpe_ratio = performance_model.get_sharpe_ratio(excess_return)

        observations_per_year = self._get_ratio_observations_per_year(
            period, rolling, excess_return.columns
        )

        if method == "standard":
            result = sharpe_ratio
        elif method == "smart":
            result = sharpe_ratio / (
                performance_model.get_autocorrelation_penalty(
                    excess_return, window=rolling
                )
                if rolling
                else performance_model.get_autocorrelation_penalty(excess_return)
            )
        elif method == "lo":
            # Lo's ratio is annualized by construction, with q the observations in a year
            # of each ticker.
            result = pd.concat(
                [
                    (
                        performance_model.get_lo_sharpe_ratio(
                            excess_return[[column]],
                            observations_per_year[column],
                            lags,
                            window=rolling,
                        )
                        if rolling
                        else performance_model.get_lo_sharpe_ratio(
                            excess_return[[column]],
                            observations_per_year[column],
                            lags,
                        )
                    )
                    for column in excess_return.columns
                ],
                axis=1,
            ).set_axis(excess_return.columns, axis=1)
        else:
            if rolling:
                skewness = get_skewness(excess_return, window=rolling)
                kurtosis = get_kurtosis(excess_return, fisher=False, window=rolling)
                n_observations = rolling
            else:
                skewness = get_skewness(excess_return)
                kurtosis = get_kurtosis(excess_return, fisher=False)
                n_observations = excess_return.groupby(level=0).count()

            if method == "adjusted":
                # Pezier and White (2008) adjust the annualized Sharpe ratio: the corrections grow with the ratio,  # noqa: E501
                # so adjusting the per-observation ratio and annualizing afterwards would barely adjust it.  # noqa: E501
                result = performance_model.get_adjusted_sharpe_ratio(
                    sharpe_ratio=(
                        sharpe_ratio
                        * np.sqrt(
                            observations_per_year.reindex(
                                sharpe_ratio.columns
                            ).to_numpy()
                        )
                        if annualize
                        else sharpe_ratio
                    ),
                    skewness=skewness,
                    kurtosis=kurtosis,
                )
            elif method == "probabilistic":
                # The probability is the same on any time scale as long as both Sharpe
                # ratios share it, so an annualized benchmark is taken to the
                # per-observation scale of the Sharpe ratio of each ticker.
                result = performance_model.get_probabilistic_sharpe_ratio(
                    sharpe_ratio=sharpe_ratio,
                    benchmark_sharpe_ratio=(
                        benchmark_sharpe_ratio / np.sqrt(observations_per_year)
                        if annualize
                        else benchmark_sharpe_ratio
                    ),
                    skewness=skewness,
                    kurtosis=kurtosis,
                    n_observations=n_observations,
                )
            else:
                # The trials are built from the same returns as the Sharpe ratio being
                # deflated: comparing a daily-scale Sharpe ratio with the dispersion of
                # Sharpe ratios of period returns (a much larger scale) would push the
                # expected maximum far above it and the deflated ratio to 0.
                # The default window counts the returns of each ticker rather than the
                # rows, which also hold the dates only other tickers traded on (the
                # weekends of a cryptocurrency next to a stock): half of its returns for a
                # rolling ratio, the median number of its returns in a period otherwise.
                if rolling:
                    trials_returns = full_excess_return
                    default_window = trials_returns.count() // 2
                else:
                    trials_returns = excess_return.droplevel(0)
                    period_counts = excess_return.groupby(level=0).count()
                    default_window = period_counts.where(period_counts > 0).median()

                window = (
                    pd.Series(trials_window, index=trials_returns.columns)
                    if trials_window is not None
                    else default_window.fillna(2).astype(int).clip(lower=2)
                )
                trials_sharpe_ratio_variance = pd.Series(
                    {
                        column: performance_model.get_sharpe_ratio(
                            trials_returns[column], window=int(window[column])
                        ).var()
                        for column in trials_returns.columns
                    },
                    dtype=float,
                )
                # Overlapping windows share most of their returns, so they are not
                # independent trials (Bailey and Lopez de Prado, 2014): the default counts
                # the non-overlapping windows the returns hold.
                trials = (
                    n_trials
                    if n_trials is not None
                    else (trials_returns.count() // window).clip(lower=1)
                )

                result = performance_model.get_deflated_sharpe_ratio(
                    sharpe_ratio=sharpe_ratio,
                    sharpe_ratio_variance=trials_sharpe_ratio_variance,
                    n_trials=trials,
                    n_observations=n_observations,
                    skewness=skewness,
                    kurtosis=kurtosis,
                )

        if annualize and method in ("standard", "smart"):
            # The probabilistic and deflated ratios are probabilities, which annualizing
            # does not change, Lo's ratio is annualized by construction and the adjusted
            # ratio adjusts the Sharpe ratio after annualizing it.
            # The rolling ratio uses the returns of each period, the one per period the
            # observations within it: daily returns, or intraday bars within a day.
            result = result * np.sqrt(
                observations_per_year.reindex(result.columns).to_numpy()
            )

        return finalize_dataset(
            dataset=result,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_sortino_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal[
            "standard",
            "smart",
            "adjusted",
            "probabilistic",
            "probabilistic_adjusted",
        ] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        annualize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Sortino Ratio: the excess return an asset earns per unit of downside risk, so that
        only the volatility of losses counts against it.

        The Sortino Ratio is the average excess return of an asset over the risk free rate divided by the downside
        deviation of that excess return: the excess return per unit of downside risk. Investors do not mind returns that
        are higher than expected, yet the standard deviation in the Sharpe ratio counts them as
        risk just as much as losses. Sortino and van der Meer (1991) argued that risk is the chance of falling short of
        a target, the minimum acceptable return, and measured it with the downside deviation, which only counts the
        returns below that target. A ratio built on it rewards an asset whose volatility lies mostly on the upside,
        which suits investors who are primarily concerned with the downside of their investments. Here the target is the
        risk free rate, so the returns below it are the negative excess returns. The variants correct the ratio for
        serially correlated returns, scale it to compare with the Sharpe ratio, or turn it into the probability that it
        is above zero.

        The formula for the Sortino Ratio first takes the downside deviation, the root mean square of the excess returns
        $$R - R_f$$ below zero, where the returns above zero count as zero but still count towards the number of returns
        N:

        - Downside Deviation = sqrt(sum(i=1..N, min(R_i - R_f, 0)^2) / N)

        It then divides the average excess return by it:

        - Sortino Ratio = mean(R - R_f) / Downside Deviation

        Where R is the return of the asset and $$R_f$$ the risk free rate over the same period, for example the daily
        returns within a year. A higher Sortino Ratio is a better return for the downside risk taken; for symmetric
        returns it is about the square root of 2 times the Sharpe ratio, so a Sortino Ratio well above that points to
        returns skewed to the upside. The size also depends on the period of the returns. The example below uses daily
        returns, while fund reports usually annualize the ratio by multiplying it by the square root of 252, the trading
        days in a year. A daily Sortino Ratio of 0.19 is then about 3.0 a year, so only compare ratios that are on the
        same scale. A sample with few returns below zero gives a small, imprecise downside deviation, and a sample
        without any has no Sortino Ratio at all.

        The Smart Sortino Ratio of quantstats divides the Sortino Ratio by the autocorrelation penalty that also gives
        the Smart Sharpe Ratio, so that serially correlated returns no longer flatter it. Positively autocorrelated
        returns, as for the smoothed prices of illiquid assets, make the risk of one return understate that of holding
        the asset over several periods.

        The formula for the Smart Sortino Ratio is as follows:

        - Smart Sortino Ratio = Sortino Ratio / sqrt(1 + 2 * sum(k=1..n-1, (n - k) / n * abs(rho)^k))

        Where n is the number of excess returns and $$rho$$ their first-order autocorrelation, so the autocorrelation at
        lag k is taken as rho to the power k.

        The Smart Sortino Ratio divides the Sortino Ratio by the same penalty as the Smart Sharpe Ratio, which is at
        least 1, so it is never above the Sortino Ratio in size. The gap between the two is the part of the plain
        ratio that positive autocorrelation flatters, and it is zero without autocorrelation. The penalty also
        applies to negative autocorrelation, so a low Smart Sortino Ratio can overstate the risk of holding the
        asset over several periods.

        The Adjusted Sortino Ratio is the Sortino Ratio divided by the square root of 2, as Jack Schwager proposed to make
        it comparable with the Sharpe ratio: for symmetric returns the downside deviation is about $$1 / sqrt(2)$$ times
        the standard deviation, so the Sortino Ratio is about $$sqrt(2)$$ times the Sharpe ratio.

        The formula for the Adjusted Sortino Ratio is as follows:

        - Adjusted Sortino Ratio = Sortino Ratio / sqrt(2)

        Where the Sortino Ratio is the average excess return divided by the downside deviation.

        An Adjusted Sortino Ratio above the Sharpe ratio of the same returns points to returns skewed to the upside, one
        below it to returns skewed to the downside. Read it next to the Sharpe ratio of the same returns, as the
        adjustment is only meant to make the two comparable.

        The Probabilistic Sortino Ratio is the probability that the true Sortino Ratio of an asset is above zero, with the
        standard error of the Probabilistic Sharpe Ratio of Bailey and López de Prado (2012) applied to it, as quantstats
        does. It weighs the observed ratio against the length of the sample and the skewness and kurtosis of the returns.

        The formula for the Probabilistic Sortino Ratio is as follows:

        - PSoR = Phi(SoR * sqrt(n - 1) / sqrt(1 - gamma_3 * SoR + (gamma_4 - 1) / 4 * SoR^2))

        Where SoR is the Sortino Ratio of one return, n the number of excess returns, $$gamma_3$$ their skewness,
        $$gamma_4$$ their kurtosis (3 for a normal distribution) and $$Phi$$ the standard normal distribution function.

        Close to 1 the true Sortino Ratio is very likely positive, near 0.5 its sign is uncertain, and close to 0 it is
        very likely negative. That standard error was derived for the Sharpe ratio; for the Sortino ratio it has no
        formal justification, so read the probability as indicative.

        The Probabilistic Adjusted Sortino Ratio is the probability that the true Adjusted Sortino Ratio of an asset is
        above zero, with the standard error of the Probabilistic Sharpe Ratio of Bailey and López de Prado (2012) applied
        to it. The Adjusted Sortino Ratio is the Sortino Ratio divided by the square root of 2, as quantstats defines it.

        The formula for the Probabilistic Adjusted Sortino Ratio is as follows:

        - PASoR = Phi(ASoR * sqrt(n - 1) / sqrt(1 - gamma_3 * ASoR + (gamma_4 - 1) / 4 * ASoR^2))

        Where ASoR is the Adjusted Sortino Ratio of one return, n the number of excess returns, $$gamma_3$$ their
        skewness, $$gamma_4$$ their kurtosis (3 for a normal distribution) and $$Phi$$ the standard normal distribution
        function.

        As the Adjusted Sortino Ratio is smaller in size than the Sortino Ratio, its probability lies closer to 0.5
        than the Probabilistic Sortino Ratio of the same returns. Read it as the probability that the true Adjusted
        Sortino Ratio is positive: close to 1 it is very likely positive, close to 0 very likely negative. The
        standard error is the Sharpe one, so the same caveat applies.

        For more information, see the following sources:

        - Sortino Ratio: Sortino, F.A. and van der Meer, R. (1991). "Downside Risk." Journal of Portfolio Management,
        17(4), 27-31.
        - Sortino Ratio: Sortino, F.A., & Price, L.N. (1994). "Performance Measurement in a Downside Risk
        Framework." Journal of Investing, 3(3), 59-64.
        - Adjusted Sortino Ratio: Schwager, J.D. (2012). "Hedge Fund Market Wizards: How Winning Traders Win." John
        Wiley & Sons.
        - Smart Sortino Ratio: Lo, A.W. (2002). "The Statistics of Sharpe Ratios." Financial Analysts Journal, 58(4),
        36-52.
        - Probabilistic Sortino Ratio, Probabilistic Adjusted Sortino Ratio: Bailey, D.H., & López de Prado, M. (2012).
        "The Sharpe Ratio Efficient Frontier." Journal of Risk, 15(2), 3-44.

        Also known as:
        - Sortino Ratio: downside Sharpe ratio
        - Smart Sortino Ratio: smart Sortino, autocorrelation-penalized Sortino ratio
        - Adjusted Sortino Ratio: Schwager adjusted Sortino ratio
        - Probabilistic Sortino Ratio: PSoR, Sortino ratio significance probability
        - Probabilistic Adjusted Sortino Ratio: probabilistic adjusted Sortino

        Referenced against:
        - quantstats, smart_sortino (Smart Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1158
        - quantstats, adjusted_sortino (Adjusted Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1258
        - quantstats, probabilistic_sortino_ratio (Probabilistic Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1404
        - quantstats, probabilistic_adjusted_sortino_ratio (Probabilistic Adjusted Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1434
        - quantstats, autocorr_penalty (Smart Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L875

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess (Sortino Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - quantstats, rolling_sortino (Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1188
        - PerformanceAnalytics (R), SortinoRatio (Sortino Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SortinoRatio.R#L48
        - empyrical, sortino_ratio (Sortino Ratio): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L727
        - quantstats, sortino (Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1085
        - quantstats, probabilistic_ratio (Probabilistic Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1297
        - quantstats, probabilistic_sharpe_ratio (Probabilistic Sortino Ratio): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1369
        - PerformanceAnalytics (R), ProbSharpeRatio (Probabilistic Sortino Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ProbSharpeRatio.R#L47
        - RiskLabAI, probabilistic_sharpe_ratio (Probabilistic Sortino Ratio): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/probabilistic_sharpe_ratio.py#L16

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            the Sortino ratio is calculated over a rolling window of this many periods across the
            full return history instead of per `period`. At least 2. Defaults to None.
            method (str, optional): Which Sortino ratio to calculate, as described above. Options are:
                "standard" (Sortino Ratio), "smart" (Smart Sortino Ratio, with an autocorrelation penalty),
                "adjusted" (Adjusted Sortino Ratio, divided by SQRT(2)), "probabilistic" (Probabilistic Sortino
                Ratio, a probability), "probabilistic_adjusted" (Probabilistic Adjusted Sortino Ratio, a
                probability). Defaults to "standard".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            annualize (bool, optional): Whether to annualize the Sortino ratio, multiplying it by
                the square root of the number of observations in a year, as `get_sharpe_ratio`
                does (252 for the daily returns within each period, 365 for a ticker that trades
                on weekends, or the periods in a year for a rolling ratio). The probabilistic
                methods return probabilities, which annualizing does not change. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Sortino ratio values. For the probabilistic and
            probabilistic adjusted methods these are probabilities between 0 and 1.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period): the ratio per day
        is then computed from the intraday bars within each day, with the daily risk free rate spread over the
        bars of a day. Without intraday data a single day holds one return, so the call raises an error.
        - By default one Sortino ratio is reported per `period`, computed from the daily excess returns within that
        period. With `rolling`, `period` sets the frequency of the returns themselves and the ratio is computed over
        a rolling window of `rolling` such returns. A period needs at least two observations for a Sortino ratio,
        with a single one the ratio would only show its sign, so such periods are left out.
        - The downside deviation divides by the total number of observations, not only the negative ones, following
        Sortino and Price (1994): it is the root mean square distance below 0, not the standard deviation of the
        negative excess returns around their own mean.
        - As with the Sharpe ratio, the result is not annualized by default: it is a per-observation ratio, roughly
        $$sqrt(252)$$, $$sqrt(52)$$, $$sqrt(12)$$ or $$sqrt(4)$$ smaller than the annualized figure for daily, weekly,
        monthly or quarterly returns. `annualize` multiplies by that factor.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - The variants agree with quantstats' sortino, `smart_sortino`, `adjusted_sortino` and the probabilistic Sortino
        ratios (not annualized) on the same excess returns. quantstats returns a penalty of 1 where the
        autocorrelation is undefined (fewer than two returns, or returns without variation), the Toolkit NaN.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["V", "MA", "AXP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_sortino_ratio()
        ```

        Which returns:

        | Date   |       V |      MA |     AXP |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.0057 |  0.0164 |  0.1224 |
        | 2022   | -0.0051 | -0.0011 | -0.0138 |
        | 2023   |  0.1287 |  0.1004 |  0.0924 |
        | 2024   |  0.0911 |  0.1066 |  0.1908 |
        | 2025   |  0.0374 |  0.0273 |  0.0726 |
        """
        check_option(
            "method",
            method,
            (
                "standard",
                "smart",
                "adjusted",
                "probabilistic",
                "probabilistic_adjusted",
            ),
        )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )
            sortino_ratio = performance_model.get_sortino_ratio(
                excess_return, window=rolling
            )
        else:
            excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )

            sortino_ratio = performance_model.get_sortino_ratio(excess_return)

        if method == "smart":
            sortino_ratio = sortino_ratio / (
                performance_model.get_autocorrelation_penalty(
                    excess_return, window=rolling
                )
                if rolling
                else performance_model.get_autocorrelation_penalty(excess_return)
            )
        elif method in ("adjusted", "probabilistic_adjusted"):
            sortino_ratio = sortino_ratio / np.sqrt(2)

        if method in ("probabilistic", "probabilistic_adjusted"):
            if rolling:
                skewness = get_skewness(excess_return, window=rolling)
                kurtosis = get_kurtosis(excess_return, fisher=False, window=rolling)
                n_observations = rolling
            else:
                skewness = get_skewness(excess_return)
                kurtosis = get_kurtosis(excess_return, fisher=False)
                n_observations = excess_return.groupby(level=0).count()

            sortino_ratio = performance_model.get_probabilistic_sharpe_ratio(
                sharpe_ratio=sortino_ratio,
                benchmark_sharpe_ratio=0.0,
                skewness=skewness,
                kurtosis=kurtosis,
                n_observations=n_observations,
            )
        elif annualize:
            sortino_ratio = sortino_ratio * np.sqrt(
                self._get_ratio_observations_per_year(
                    period, rolling, sortino_ratio.columns
                ).to_numpy()
            )

        return finalize_dataset(
            dataset=sortino_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_safety_first_ratio(
        self,
        period: str | None = None,
        minimum_acceptable_return: float = 0.0,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate Roy's Safety-First Ratio: how many standard deviations the mean return lies above a
        minimum acceptable return; the higher the ratio, the lower the probability of falling below that
        threshold.

        Roy's Safety-First Ratio is the number of standard deviations the expected return of a portfolio lies above
        a threshold, the minimum acceptable return. Roy (1952) argues that an investor first of all wants to avoid a
        disaster, a return below that threshold, and so prefers the portfolio with the lowest probability of falling
        below it. For normally distributed returns that probability is $$N(-Safety-First Ratio)$$, so the best portfolio
        is the one with the highest ratio.

        The formula for the Safety-First Ratio is as follows:

        - Safety-First Ratio = (Mean(Return) - MAR per Observation) / Standard Deviation(Return)
        - MAR per Observation = (1 + MAR)^(1 / Observations per Year) - 1

        Where MAR is the minimum acceptable return, the threshold, an annual return compounded down to the
        frequency of the returns the ratio is computed from. The standard deviation is the sample one (with $$n - 1$$
        in the denominator).

        With the risk-free rate as the threshold the ratio is the Sharpe Ratio, while a threshold of 0 is Roy's
        disaster of losing money. A higher ratio means a lower probability of a return below the threshold.

        For more information, see the following paper:

        - Roy, A.D. (1952). "Safety First and the Holding of Assets." Econometrica, 20(3),
        431-449.

        Also known as: SFRatio, Roy's safety-first criterion.

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            minimum_acceptable_return (float, optional): The minimum acceptable (shortfall) return as an annual
                decimal return, e.g. 0.02 for 2% a year. Defaults to 0.0.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                ratio is calculated over a rolling window of this many periods across the full return history
                instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Safety-First Ratio values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period): the ratio per day
        is then computed from the intraday bars within each day, with the threshold compounded over the bars
        of a year. Without intraday data a single day holds one return, so the call raises an error.
        - The threshold is compounded down to the returns the ratio is computed from: by default the **daily**
        returns falling inside each `period`, 252 a year for a ticker that trades on trading days and 365 for one
        that also trades on weekends (such as a cryptocurrency). With `rolling`, `period` instead sets the
        frequency of the returns and the ratio is computed over a rolling window of `rolling` such returns, with
        the threshold compounded to that frequency. The default threshold is 0.
        - As with the Sharpe Ratio, the result is **not annualized**: it is a per-observation ratio, so multiply
        by $$sqrt(252)$$, $$sqrt(52)$$, $$sqrt(12)$$ or $$sqrt(4)$$ for daily, weekly, monthly or quarterly returns
        respectively before comparing against published annualized figures.
        - Related measures: `get_sharpe_ratio`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "MDLZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_safety_first_ratio(minimum_acceptable_return=0.02)
        ```

        Which returns:

        | Date   |      KO |     PEP |    MDLZ |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.0589 |  0.0893 |  0.0602 |
        | 2022   |  0.0323 |  0.0211 |  0.0093 |
        | 2023   | -0.0264 | -0.0177 |  0.0366 |
        | 2024   |  0.0361 | -0.0329 | -0.0637 |
        | 2025   |  0.0509 | -0.0036 | -0.0195 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        returns = self._get_column(period, "Return", within_period=not rolling)

        # The observations in a year of the returns the ratio is computed from, per ticker,
        # as in get_sharpe_ratio: the periods in a year for a rolling ratio (the daily
        # observations of each ticker for period="daily"), the daily (or intraday)
        # returns within each period otherwise.
        if rolling:
            observations_per_year = (
                get_observations_per_year(self._daily_returns)
                if period == "daily"
                else pd.Series(float(PERIODS_PER_YEAR[period]), index=returns.columns)
            )
        else:
            observations_per_year = self._get_observations_per_year(period)
        observations_per_year = observations_per_year.reindex(returns.columns).fillna(
            float(PERIODS_PER_YEAR["daily"])
        )
        threshold_per_observation = (1 + minimum_acceptable_return) ** (
            1 / observations_per_year
        ) - 1

        safety_first_ratio = (
            performance_model.get_safety_first_ratio(
                returns, threshold_per_observation, window=rolling
            )
            if rolling
            else performance_model.get_safety_first_ratio(
                returns, threshold_per_observation
            )
        )

        return finalize_dataset(
            dataset=safety_first_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_upside_potential_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        upside_order: float = 1.0,
        downside_order: float = 2.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Upside Potential Ratio: the average gain above a minimum acceptable return per
        unit of downside deviation below it, how much upside an asset offers for the downside it
        carries.

        The Upside Potential Ratio of Sortino, van der Meer & Plantinga (1999) divides the
        expected return above a minimum acceptable return (MAR) by the downside deviation below
        it. Where the Sortino Ratio rewards the mean excess return, which the losses lower, this
        ratio rewards only the potential above the MAR and penalizes only the risk below it,
        each counted once.

        The formula for the Upside Potential Ratio is as follows:

        - Upside Potential Ratio = Upside Potential / Downside Deviation
        - Upside Potential = (1 / N) * SUM( MAX(Excess Return, 0) )
        - Downside Deviation = SQRT( (1 / N) * SUM( MIN(Excess Return, 0)^2 ) )

        Where N is the *total* number of observations in both, as the paper weighs every outcome
        by its probability, and the Excess Return is the return minus the risk-free rate, the
        MAR of the Sortino Ratio (whose Downside Deviation this is).

        A higher Upside Potential Ratio means more of the return sits above the minimum acceptable return for each unit
        of the downside below it. Read it against the Sortino Ratio of the same asset: this ratio counts only the upside
        and the downside, while the Sortino Ratio uses the whole mean excess return. The threshold is the main trap, as
        a different minimum acceptable return changes both sides of the ratio and can rank assets differently.

        The Farinelli-Tibiletti Ratio of Farinelli and Tibiletti (2008) generalizes the Upside
        Potential Ratio with free orders for the gains and the losses, of which the Upside Potential
        Ratio is the case $$p = 1$$ and $$q = 2$$.

        The formula for the Farinelli-Tibiletti Ratio is as follows:

        - Farinelli-Tibiletti Ratio = ((1 / N) * SUM( MAX(Excess Return, 0)^p ))^(1/p) /
          ((1 / N) * SUM( MAX(-Excess Return, 0)^q ))^(1/q)

        Where p is the order of the gains, q the order of the losses, and N and the Excess Return are those of the
        Upside Potential Ratio.

        Read the Farinelli-Tibiletti Ratio like the Upside Potential Ratio: a higher value means more gain per unit of
        loss, but its ranking depends on the orders p and q chosen, so compare assets at the same orders. A higher q
        weighs large losses more, so an asset that ranks well at a high q is one whose losses stay small even in the
        tail.

        For more information, see the following papers:

        - Sortino, F.A., van der Meer, R., & Plantinga, A. (1999). "The Dutch Triangle."
        Journal of Portfolio Management, 26(1), 50-57.
        - Farinelli-Tibiletti Ratio: Farinelli, S. and Tibiletti, L. (2008). "Sharpe Thinking in Asset
        Ranking with One-Sided Measures." European Journal of Operational Research, 185(3), 1542-1547.

        Also known as: UPR, Farinelli-Tibiletti ratio, one-sided variability ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - PerformanceAnalytics (R), UpsidePotentialRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpsidePotentialRatio.R#L72

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                ratio is calculated over a rolling window of this many periods across the full return history
                instead of per `period`. At least 2. Defaults to None.
            upside_order (float, optional): The order p of the gains, above 0. Defaults to 1, the Upside
                Potential Ratio.
            downside_order (float, optional): The order q of the losses, above 0. Defaults to 2, the Upside
                Potential Ratio.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Upside Potential Ratio values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period): the ratio per day
        is then computed from the intraday bars within each day, with the daily risk free rate spread over the
        bars of a day. Without intraday data a single day holds one return, so the call raises an error.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - By default one ratio is reported per `period`, computed from the **daily** excess returns falling
        inside that period. For a rolling period, `period` instead sets the frequency of the returns themselves
        and the ratio is computed over a rolling window of `rolling` such returns.
        - A period needs at least two observations, and a period without a return below the MAR has no downside
        to divide by; both are left out.
        - As with the Sortino Ratio, the result is a ratio of the observations within the period and is not
        annualized.
        - Related measures: `get_sortino_ratio`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NKE", "LULU", "ADDYY"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_upside_potential_ratio()
        ```

        Which returns:

        | Date   |    NKE |   LULU |   ADDYY |
        |:-------|-------:|-------:|--------:|
        | 2021   | 0.6044 | 0.5902 |  0.493  |
        | 2022   | 0.4878 | 0.513  |  0.4846 |
        | 2023   | 0.4598 | 0.6448 |  0.6168 |
        | 2024   | 0.3159 | 0.4143 |  0.5526 |
        | 2025   | 0.464  | 0.3496 |  0.4248 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )
            upside_potential_ratio = performance_model.get_upside_potential_ratio(
                excess_return,
                window=rolling,
                upside_order=upside_order,
                downside_order=downside_order,
            )
        else:
            excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )
            upside_potential_ratio = performance_model.get_upside_potential_ratio(
                excess_return,
                upside_order=upside_order,
                downside_order=downside_order,
            )

        return finalize_dataset(
            dataset=upside_potential_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_ulcer_performance_index(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Ulcer Performance Index (UPI), also called the Martin ratio: the excess return an
        asset earns per unit of the Ulcer Index, the depth and length of its drawdowns.

        The Ulcer Performance Index (UPI), also called the Martin ratio, measures the excess return earned per unit of
        drawdown pain. Its measure of risk is the Ulcer Index of Martin and McCann (1989), in which both the depth and
        the duration of the declines weigh in, where the Sharpe Ratio treats upward and downward swings alike. It
        answers what an investor earned above cash for the stress of watching the investment sit below its previous
        high.

        The formula for the Ulcer Performance Index is as follows:

        - Ulcer Performance Index = (Period Return - Risk Free Rate) / Ulcer Index
        - Ulcer Index = sqrt(mean(Drawdown_t^2))

        Where Period Return is the return of the year (or quarter), the Risk Free Rate that of the same period, and each
        day's $$Drawdown_t$$ is the decline of the compounded value from the highest value since the start of the period
        (Martin's definition), or of a trailing window of days within the period, as a decimal. The Ulcer Index is the
        root mean square of these daily drawdowns over the period.

        Similar to the Sharpe Ratio, a higher UPI is better than a lower one, and a negative UPI means the asset earned
        less than the risk free rate. Squaring the drawdowns makes deep declines count much more than shallow ones, and
        averaging them over every day makes long declines count more than short ones: an asset that drops 20% and
        recovers within a week has a far lower Ulcer Index than one that stays 10% below its high for months. Days at a
        new high count as zero, so an asset that only rises has an Ulcer Index of zero and no UPI.

        The UPI depends on the window the drawdowns are measured in: within one year, a decline that started the year
        before only counts from the high of this year on, so the Ulcer Index of a year can understate the pain of a long
        bear market, and it rests on one price path, so it varies a lot from year to year. The Ulcer Index itself is in
        the risk module. The Calmar, Sterling, Burke and pain ratios divide the return by other drawdown measures.

        For more information, see the following source:

        - Martin, P.G., & McCann, B.B. (1989). "The Investor's Guide to Fidelity Funds." John Wiley & Sons (the Ulcer
          Index and the Ulcer Performance Index).

        Also known as: UPI, Martin ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), MartinRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MartinRatio.R#L33
        - quantstats, ulcer_performance_index: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1855
        - ffn, to_ulcer_performance_index: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L2989
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The number of trailing days whose highest value each day's drawdown
                is measured from. At least 2. Defaults to None, which measures it from the highest value since the start of
                the period, as Martin (1987) defines the Ulcer Index.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Ulcer Performance Index values.

        Notes:
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - With `rolling`, each day's drawdown is measured from the highest value of the trailing `rolling` days
        within the period.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VZ", "T", "TMUS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_ulcer_performance_index()
        ```

        Which returns:

        | Date   |      VZ |       T |    TMUS |
        |:-------|--------:|--------:|--------:|
        | 2021   | -1.3281 | -0.5668 | -1.2681 |
        | 2022   | -1.25   |  0.2849 |  3.6935 |
        | 2023   | -0.0995 | -0.3592 |  1.6567 |
        | 2024   |  1.8691 | 11.6194 | 11.5337 |
        | 2025   |  0.7602 |  1.2863 | -0.7896 |
        """

        check_rolling(rolling, self._historical_data, "daily")
        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)

        period_returns = self._get_column(period, "Return", within_period=False)
        excess_return = (
            period_returns
            if period == "intraday"
            else performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )
        )

        ulcer_index = get_ui(returns, rolling)

        ulcer_performance_index = performance_model.get_ulcer_performance_index(
            excess_return, ulcer_index
        )

        return finalize_dataset(
            dataset=ulcer_performance_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_calmar_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        method: Literal["standard", "annualized"] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Calmar Ratio: the return an asset earns per unit of its Maximum Drawdown, how well
        the return pays for the worst fall.

        The Calmar Ratio is a risk-adjusted return metric that divides the return of an investment
        portfolio or asset over each period (a calendar-year return for the yearly period, a quarterly
        return for the quarterly one) by its Maximum Drawdown, providing insight into the return
        achieved per unit of the worst historical loss of value.

        The formula for the Calmar Ratio is as follows:

        - Calmar Ratio = Return / abs(Maximum Drawdown)

        A higher Calmar Ratio means more return for each unit of the deepest loss along the way. As it rests on a
        single drawdown, one bad episode decides the ratio of a whole period.

        For more information, see the following sources:

        - Young, T.W. (1991). "Calmar Ratio: A Smoother Tool." Futures, 20(1), 40.

        Also known as: Drawdown ratio.

        Referenced against:
        - PerformanceAnalytics (R), Return.annualized: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.annualized.R#L39

        Shares similar logic:
        - PerformanceAnalytics (R), CalmarRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CalmarRatio.R#L50
        - empyrical, calmar_ratio: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L548
        - quantstats, calmar: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1788
        - ffn, calc_calmar_ratio: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L2945
        - empyrical, annual_return: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L408

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the Maximum Drawdown within the
            specified period or for the entire period. Thus whether to look at the Maximum Drawdown
            within a specific year (if period = 'yearly') or look at the entirety of all years.
            Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Calmar Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            method (str, optional): The ratio. Options are: "standard" (the ratio per period),
                "annualized" (the annualized return over the whole date range divided by the Maximum
                Drawdown over it, one value per ticker; `period` and `within_period` are then not used).
                Defaults to "standard".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Calmar Ratio values, or with the annualized method a Series with one value
            per ticker.

        Notes:
        - The annualized method agrees with PerformanceAnalytics' CalmarRatio, empyrical's `calmar_ratio` and quantstats'
        calmar on the daily returns (252 observations a year, 365 for a ticker that trades on weekends). ffn (`calc_calmar_ratio`) counts the years of the
        annualized return in calendar days, which differs slightly.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns. The return is that of the window, compounded,
        and the drawdowns are measured from a wealth of 1 at the start of every window. The annualized ratio
        then annualizes the return of every window.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VTI", "VEA", "VWO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_calmar_ratio()
        ```

        Which returns:

        | Date   |     VTI |     VEA |     VWO |
        |:-------|--------:|--------:|--------:|
        | 2021   |  4.9369 |  1.64   |  0.0956 |
        | 2022   | -0.7698 | -0.5333 | -0.6115 |
        | 2023   |  2.4291 |  1.4811 |  0.7935 |
        | 2024   |  2.7782 |  0.3338 |  1.1753 |
        | 2025   |  0.8858 |  2.6139 |  1.7639 |
        """
        check_option("method", method, ("standard", "annualized"))

        if method == "annualized" and not rolling:
            daily_returns, annualized_return = self._get_whole_sample_returns()

            return finalize_dataset(
                dataset=performance_model.get_calmar_ratio(
                    annualized_return, get_max_drawdown(daily_returns)
                ),
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                rounding=rounding,
                apply_slice=False,
                transform=transform,
            )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            calmar_ratio = performance_model.get_calmar_ratio(
                self._get_window_return(
                    period_returns, period, rolling, annualized=method == "annualized"
                ),
                drawdown_model.get_maximum_drawdown(
                    period_returns, window_size=rolling
                ),
            )
        else:
            returns = self._get_column(period, "Return", within_period=within_period)

            maximum_drawdown = get_max_drawdown(returns)

            period_returns = self._get_column(period, "Return", within_period=False)

            calmar_ratio = performance_model.get_calmar_ratio(
                period_returns, maximum_drawdown
            )

        return finalize_dataset(
            dataset=calmar_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_sterling_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        adjustment: float = 0.1,
        largest_drawdowns: int = 3,
        method: Literal["standard", "annualized"] = "standard",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Sterling Ratio: the return an asset earns per unit of the average depth of its
        deepest drawdowns, a Calmar ratio that rests on more than one drawdown.

        The Sterling Ratio is a risk-adjusted return metric that divides the return of an investment
        portfolio or asset over each period (a calendar-year return for the yearly period, a quarterly
        return for the quarterly one) by the average depth of its deepest drawdowns plus a fixed
        adjustment (conventionally 10%), so that it reflects the typical size of its large drawdowns
        rather than only the single worst one (as the Calmar Ratio does).

        The formula for the Sterling Ratio is as follows (Bacon, 2008):

        - Sterling Ratio = Return / (abs(D_Lar) + Adjustment)
        - D_Lar = sum(j=1..d, Trough_j) / d

        Where $$Trough_j$$ is the depth of the j-th of the d deepest drawdowns. Each drawdown runs from a peak to the
        trough before wealth is back at that peak, as in the drawdown table of the risk module, measured on the
        daily returns within the period (a drawdown that has not recovered by the end of the period included). The
        number d is 3 unless set otherwise, or the number of drawdowns when there are fewer. A period without a
        drawdown has a $$D_Lar$$ of 0.

        The annualized Sterling Ratio is taken once over the whole date range instead, one value per ticker. The
        formula for the annualized Sterling Ratio is as follows:

        - Sterling Ratio = Annualized Return / (abs(D_Lar) + Adjustment)
        - Annualized Return = prod(i=1..N, 1 + Daily Return_i)^(Observations per Year / N) - 1

        Where both are measured over the daily returns of the whole date range, N is their number and
        the observations per year are 252 (365 for a ticker that trades on weekends). With
        one largest drawdown, $$D_Lar$$ is the Maximum Drawdown.

        A higher Sterling Ratio means more return for each unit of the typical large drawdown, the idea of the Calmar
        Ratio with the few deepest drawdowns averaged rather than the single worst one, so compare it with the Calmar
        Ratio of the same asset. The fixed adjustment is a convention that keeps the ratio finite for a period without a
        drawdown, and a different adjustment can change the ranking of assets.

        The original form of Deane Sterling Jones, popularised by Kestner (1996), divides the compound annual
        return of the last three years by the average of the maximum drawdown of each of those three years
        plus 10%: an average of annual maxima, one per year, where $$D_Lar$$ averages the deepest drawdowns
        wherever they fall (two of them can lie in the same year).

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons.
        - Kestner, L.N. (1996). "Getting a Handle on True Performance." Futures, 25(1), 44-46.

        Also known as: Sterling-Calmar ratio.

        Referenced against:
        - PerformanceAnalytics (R), Return.annualized: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.annualized.R#L39

        Shares similar logic:
        - PerformanceAnalytics (R), SterlingRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CalmarRatio.R#L85
        - empyrical, annual_return: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L408

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to measure the drawdowns on the daily returns within
            each period, or on the period returns of the whole history, one D_Lar for every period. Thus
            whether to look at the drawdowns within a specific year (if period = 'yearly') or at the
            entirety of all years. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Sterling Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            adjustment (float, optional): The fixed adjustment added to the Average Largest Drawdown,
            conventionally 0.1 (10%). Defaults to 0.1.
            largest_drawdowns (int, optional): The number d of deepest drawdowns averaged into D_Lar;
            1 gives the Maximum Drawdown. Defaults to 3.
            method (str, optional): The ratio. Options are: "standard" (the ratio per period),
                "annualized" (the annualized return over the whole date range divided by the Average
                Largest Drawdown over it plus the adjustment, one value per ticker; `period` and
                `within_period` are then not used). Defaults to "standard".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Sterling Ratio values, or with the annualized method a Series with one value
            per ticker.

        Notes:
        - The annualized method with one largest drawdown agrees with PerformanceAnalytics' SterlingRatio on the
        daily returns (252 observations a year, excess = `adjustment`).
        - The number of drawdowns d is set with `largest_drawdowns`.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns. The return is that of the window,
        compounded, and the drawdowns are measured from a wealth of 1 at the start of every window. The
        annualized ratio then annualizes the return of every window.
        - Related measures: `get_calmar_ratio`, `risk.get_drawdown_table`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["NEE", "DUK", "SO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_sterling_ratio()
        ```

        Which returns:

        | Date   |     NEE |     DUK |     SO |
        |:-------|--------:|--------:|-------:|
        | 2021   |  1.1204 |  1.0689 | 0.9206 |
        | 2022   | -0.236  |  0.0903 | 0.3255 |
        | 2023   | -1.0256 | -0.0856 | 0.1095 |
        | 2024   |  0.8937 |  0.8331 | 1.1689 |
        | 2025   |  0.7371 |  0.7028 | 0.4876 |
        """
        check_option("method", method, ("standard", "annualized"))

        if method == "annualized" and not rolling:
            daily_returns, annualized_return = self._get_whole_sample_returns()

            return finalize_dataset(
                dataset=performance_model.get_sterling_ratio(
                    annualized_return,
                    performance_model.get_average_largest_drawdown(
                        daily_returns, largest_drawdowns
                    ),
                    adjustment,
                ),
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                rounding=rounding,
                apply_slice=False,
                transform=transform,
            )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            sterling_ratio = performance_model.get_sterling_ratio(
                self._get_window_return(
                    period_returns, period, rolling, annualized=method == "annualized"
                ),
                performance_model.get_average_largest_drawdown(
                    period_returns, largest_drawdowns, window=rolling
                ),
                adjustment,
            )
        else:
            returns = self._get_column(period, "Return", within_period=within_period)

            average_largest_drawdown = performance_model.get_average_largest_drawdown(
                returns, largest_drawdowns
            )

            period_returns = self._get_column(period, "Return", within_period=False)

            sterling_ratio = performance_model.get_sterling_ratio(
                period_returns, average_largest_drawdown, adjustment
            )

        return finalize_dataset(
            dataset=sterling_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_burke_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        modified: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Burke Ratio: the excess return an asset earns per unit of the square root of its
        summed squared drawdowns, which weighs deep drawdowns more than shallow ones.

        The Burke Ratio is a risk-adjusted return metric that divides the excess return (return
        minus the risk-free rate) of an investment portfolio or asset by the square root of the
        sum of its squared drawdowns, penalizing both the frequency and depth of drawdowns more
        heavily than the Calmar or Sterling Ratios.

        The formula for the Burke Ratio is as follows:

        - Burke Ratio = (Return - Risk Free Rate) / sqrt(sum(d=1..D, Drawdown_d^2))

        Where $$Drawdown_d$$ is the drawdown from the running peak at every one of the D observations on which
        the asset is below that peak, which by default is every such day within the period. This weighs
        the time spent under water as well as the depth, so the ratio differs from the version that
        sums one drawdown per episode.

        Read the Burke Ratio as excess return per unit of drawdown risk: a higher value means the asset earned more
        above the risk free rate for the drawdowns it suffered. The sum grows with every day spent under water, so the
        ratio falls as an asset stays below its peak longer, and it is only comparable across assets measured over the
        same period and frequency.

        The Modified Burke Ratio of Bacon (2008) is the return above the risk-free rate divided by the root mean square
        of the drawdowns from the running peak, so that it does not shrink as the number of observations grows.

        The formula for the Modified Burke Ratio is as follows:

        - Modified Burke Ratio = (Return - Risk Free Rate) / sqrt(sum(d=1..D, Drawdown_d^2) / N)

        Where $$Drawdown_d$$ is the drawdown from the running peak at every observation on which the asset is below that
        peak and N is the number of observations the drawdowns are measured over, so the Modified Burke Ratio equals the
        Burke Ratio times $$sqrt(N)$$.

        A higher Modified Burke Ratio means more excess return per unit of typical drawdown depth, and it does not
        shrink with the length of the sample. Since it equals the Burke Ratio times the square root of N, the two rank
        assets the same way only over the same number of observations.

        For more information, see the following sources:

        - Burke, G. (1994). "A Sharper Sharpe Ratio." Futures, 23(3), 56.
        - Modified Burke Ratio: Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons, pp. 90-91.

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - PerformanceAnalytics (R), BurkeRatio (Modified Burke Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/BurkeRatio.R#L37

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the drawdowns within the specified
            period or for the entire period. Thus whether to look at the drawdowns within a specific
            year (if period = 'yearly') or look at the entirety of all years. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Burke Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            modified (bool, optional): Whether to return the modified Burke ratio, the Burke ratio
            times the square root of the number of observations the drawdowns are measured over.
            Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Burke Ratio values.

        Notes:
        - PerformanceAnalytics' BurkeRatio sums one drawdown per episode (consecutive negative returns) and
        annualizes the return over the whole sample, so its values differ; the modified ratio relates to the
        plain one by the same factor $$sqrt(N)$$ in both.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns. The excess return is the return of the
        window, compounded, less the risk free rate compounded over the same periods, and the drawdowns are
        measured from a wealth of 1 at the start of every window. The modified ratio then takes the `rolling`
        returns of the window as the number of observations.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BA", "LMT", "RTX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_burke_ratio()
        ```

        Which returns:

        | Date   |      BA |     LMT |     RTX |
        |:-------|--------:|--------:|--------:|
        | 2021   | -0.0305 |  0.0141 |  0.3337 |
        | 2022   | -0.0181 |  0.3253 |  0.1089 |
        | 2023   |  0.2139 | -0.0588 | -0.0744 |
        | 2024   | -0.0697 |  0.0506 |  0.662  |
        | 2025   |  0.1202 | -0.0134 |  1.0514 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            burke_ratio = performance_model.get_burke_ratio(
                self._get_window_return(period_returns, period, rolling, excess=True),
                performance_model.get_burke_drawdown_measure(
                    period_returns, window=rolling
                ),
                n_observations=rolling if modified else None,
            )
        else:
            returns = self._get_column(period, "Return", within_period=within_period)

            burke_drawdown_measure = performance_model.get_burke_drawdown_measure(
                returns
            )

            period_returns = self._get_column(period, "Return", within_period=False)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )

            burke_ratio = performance_model.get_burke_ratio(
                excess_return,
                burke_drawdown_measure,
                n_observations=(
                    (
                        returns.groupby(level=0).count()
                        if within_period
                        else returns.count()
                    )
                    if modified
                    else None
                ),
            )

        return finalize_dataset(
            dataset=burke_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_pain_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Pain Ratio: the excess return an asset earns per unit of the Pain Index, the
        average depth of its drawdowns over every day.

        The Pain Ratio divides the excess return (return minus the risk-free rate) of an
        investment portfolio or asset by its Pain Index, the mean depth of its drawdowns. Where
        the Ulcer Performance Index squares the drawdowns, which makes the deep ones dominate,
        the Pain Index weighs every observation under water by its depth alone.

        The formula for the Pain Ratio is as follows:

        - Pain Ratio = (Period Return - Risk Free Rate) / Pain Index
        - Pain Index = sum(t=1..N, abs(Drawdown_t)) / N
        - Drawdown_t = Wealth_t / Peak_t - 1

        Where $$Peak_t$$ is the highest wealth since the first return and N the number of observations. Observations
        at a new high count as a drawdown of 0.

        A higher Pain Ratio means more excess return for each unit of the average drawdown. Bacon (2013) divides the
        annualized return minus the risk-free rate; for the yearly period that is the same for every full year, and
        for other periods the ratio uses the period's own (not annualized) excess return, as the Ulcer Performance
        Index and the Burke Ratio do.

        For more information, see the following source:

        - Bacon, C.R. (2013). "Practical Risk-Adjusted Performance Measurement." John Wiley &
        Sons, chapter 5 (the Pain Index and Pain Ratio of Zephyr Associates).

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - PerformanceAnalytics (R), PainRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/PainRatio.R#L33

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the Pain Index from the daily drawdowns
                within each period (if period = 'yearly', a Pain Index per year) or from the drawdowns of the
                `period` returns over the full history (one Pain Index from the yearly returns of all years).
                Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Pain Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Pain Ratio values.

        Notes:
        - A period without a drawdown has a Pain Index of 0 and no ratio (NaN).
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - Within periods (the default) the observations are the daily returns within each period: N is the
        number of days in the period, and the wealth and its peak restart from 1 before the first return of
        every period, so a loss on its first day is a drawdown as well. Over the whole history the observations
        are the `period` returns (such as the yearly returns) of the full history: N is the number of those
        periods, and every period's excess return is divided by that one Pain Index, as the Calmar, Sterling and
        Burke ratios do.
        - The risk-free rate is compounded over the days of the period, so a partial period (such as the
        current year) earns the rate of the days it covers.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns. The excess return is the return of the
        window, compounded, less the risk free rate compounded over the same periods, and the drawdowns are
        measured from a wealth of 1 at the start of every window.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["HD", "LOW", "TGT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_pain_ratio()
        ```

        Which returns:

        | Date   |      HD |     LOW |     TGT |
        |:-------|--------:|--------:|--------:|
        | 2022   | -1.0217 | -1.1848 | -1.468  |
        | 2023   |  1.0889 |  1.3693 | -0.2573 |
        | 2024   |  1.7048 |  1.3511 | -0.5582 |
        | 2025   | -1.3355 | -0.4223 | -1.0867 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            pain_ratio = performance_model.get_pain_ratio(
                self._get_window_return(period_returns, period, rolling, excess=True),
                get_pain_index(period_returns, window_size=rolling),
            )
        else:
            returns = self._get_column(period, "Return", within_period=within_period)

            pain_index = get_pain_index(returns)

            period_returns = self._get_column(period, "Return", within_period=False)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )

            pain_ratio = performance_model.get_pain_ratio(excess_return, pain_index)

        return finalize_dataset(
            dataset=pain_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_m2_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal["standard", "sortino"] = "standard",
        excess: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the M2 Ratio (Modigliani-Modigliani Measure): the return an asset would have earned at
        the volatility of the benchmark, which puts its risk-adjusted performance in percentage points
        that compare directly with the benchmark's return.

        The M2 Ratio of Modigliani and Modigliani (1997) rescales the (dimensionless) Sharpe ratio back into
        return-space. It asks what return the portfolio would have earned had it been leveraged or de-leveraged, via
        risk-free borrowing or lending, to match the benchmark's volatility exactly. That produces a number directly
        comparable to the benchmark's actual return.

        The formula for the M2 Ratio is as follows:

        - M Squared = Risk Free Rate + (Portfolio Return - Risk Free Rate) / Portfolio Standard Deviation *
          Benchmark Standard Deviation

        Where M Squared is the M2 Ratio. The benchmark's standard deviation is part of the formula, so the measure
        needs a benchmark.

        Read the M2 Ratio in the units of the benchmark's return: above that return the portfolio earned more for each
        unit of risk, below it less, and the difference is read in the same percentage points as the returns. A
        portfolio more volatile than the benchmark is scaled down and a less volatile one is scaled up, so the M2 Ratio
        only compares portfolios measured against the same benchmark.

        The M2 for Sortino of Bacon (2008) is the return the portfolio would have earned had it been leveraged or
        de-leveraged, via risk-free borrowing or lending, until its downside risk matched that of the benchmark.

        The formula for the M2 for Sortino is as follows:

        - M Squared for Sortino = Risk Free Rate + Sortino Ratio * Benchmark Downside Deviation
        - Sortino Ratio = (Portfolio Return - Risk Free Rate) / Portfolio Downside Deviation

        Where the downside deviations are those of the daily excess returns within the period below 0
        (below the risk-free rate), scaled to the period. This equals Bacon's form
        Return + Sortino Ratio × (Benchmark Downside Deviation − Portfolio Downside Deviation) with
        the risk-free rate as the minimum acceptable return.

        The M2 excess return is the M2 measure above the benchmark's return (Bacon, 2008). The formula for the M2
        excess return is as follows:

        - Arithmetic M Squared Excess Return = M Squared - Benchmark Return
        - Geometric M Squared Excess Return = (1 + M Squared) / (1 + Benchmark Return) - 1

        Read the M2 for Sortino against the benchmark's return: above it the portfolio earned more per unit of downside
        risk than the benchmark did. The M2 Ratio and the M2 for Sortino can disagree when the total and the downside
        risk of a portfolio move apart, as the M2 Ratio scales by volatility and the M2 for Sortino by downside
        deviation.

        For more information, see the following sources:

        - Modigliani, F., & Modigliani, L. (1997). "Risk-Adjusted Performance." Journal of
        Portfolio Management, 23(2), 45-54.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons, pp. 68 and 102-103.

        Also known as: M-squared, Modigliani-Modigliani measure, RAP.

        Referenced against:
        - PerformanceAnalytics (R), MSquared: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MSquared.R#L33
        - PerformanceAnalytics (R), MSquaredExcess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MSquaredExcess.R#L35

        Shares similar logic:
        - PerformanceAnalytics (R), Modigliani: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Modigliani.R#L36

        Args:
            period (str, optional): The period to use for the calculation. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            the M2 ratio is calculated over a rolling window of this many periods across the full
            return history instead of per `period`. Only for method="standard". At least 2. Defaults to None.
            method (str, optional): The risk matched, as described above. Options are: "standard" (M2
                Ratio, the benchmark's total risk), "sortino" (M2 for Sortino, its downside risk). Defaults to "standard".
            excess (str | None, optional): The M2 excess return over the benchmark. Options are: None (the
                M2 measure itself), "arithmetic" (the arithmetic excess), "geometric" (the geometric excess).
                Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: M2 ratio values.

        Notes:
        - There is no M2 Ratio per day, as a single day holds one return and has no standard deviation; with
        `rolling`, period="daily" gives the M2 Ratio over a rolling window of daily returns.
        - PerformanceAnalytics annualizes over the whole sample and uses population standard deviations;
        the Toolkit uses the return of each period and sample standard deviations. Its M2Sortino multiplies
        the per-observation Sortino ratio by the difference of the annualized downside deviations; the
        Toolkit keeps return, Sortino ratio and downside deviations on the scale of the period, which on
        PerformanceAnalytics' own example data gives 0.1023 instead of 0.1035.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - The benchmark is the `benchmark_ticker` set on the Toolkit instance. With `excess` the result is the
        M2 excess return.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["HD", "LOW"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_m2_ratio()
        ```

        Which returns:

        | Date   |      HD |     LOW |
        |:-------|--------:|--------:|
        | 2021   |  0.39   |  0.348  |
        | 2022   | -0.1634 | -0.1482 |
        | 2023   |  0.0932 |  0.0955 |
        | 2024   |  0.1084 |  0.0923 |
        | 2025   | -0.0718 |  0.0056 |
        """
        check_option("method", method, ("standard", "sortino"))
        check_option("excess", excess, (None, "arithmetic", "geometric"))
        if rolling and method == "sortino":
            raise InvalidArgumentError(
                "The M2 for Sortino is calculated per period, not rolling; leave out rolling or "
                "pass method='standard'."
            )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        period_returns = self._get_column(period, "Return", within_period=False)
        benchmark_period_returns = self._get_benchmark_per_ticker(period)
        risk_free_rate = self._risk_free_rate_data[period][period_returns.columns]

        if method == "sortino":
            m2_ratio = performance_model.get_m2_ratio(
                period_returns,
                risk_free_rate,
                self._get_downside_deviation(period, "Excess Return"),
                self._get_downside_deviation(period, "Excess Return", benchmark=True),
            )
        elif rolling:
            m2_ratio = performance_model.get_m2_ratio(
                period_returns,
                risk_free_rate,
                benchmark_returns=benchmark_period_returns,
                window=rolling,
            )
        else:
            daily_returns = self._get_column("daily", "Return", within_period=False)
            period_standard_deviation = get_volatility(daily_returns, period)
            benchmark_standard_deviation = get_volatility(
                self._get_benchmark_per_ticker("daily"), period
            )

            m2_ratio = performance_model.get_m2_ratio(
                period_returns,
                risk_free_rate,
                period_standard_deviation,
                benchmark_standard_deviation,
            )

        if excess:
            m2_ratio = performance_model.get_m2_excess_return(
                m2_ratio, self._get_benchmark_per_ticker(period), excess
            )

        return finalize_dataset(
            dataset=m2_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_tracking_error(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Tracking Error: the volatility of the difference between an asset's returns and
        those of its benchmark, how closely the asset follows the benchmark.

        The Tracking Error is the standard deviation of the active return, the difference between the returns of a
        portfolio and those of its benchmark. It is the risk an active manager takes by deviating from the benchmark,
        which is why it is also called active risk, and it is the number mandates set limits on: an index fund aims for
        a tracking error near zero, an active fund needs room to deviate to have any chance of beating its benchmark.

        The formula for the Tracking Error is as follows:

        - Tracking Error = std(Portfolio Returns - Benchmark Returns)

        Where Portfolio Returns and Benchmark Returns are the returns of the asset and of the benchmark on the same dates,
        by default the daily returns within each year (or quarter), and std is the sample standard deviation (with
        $$n - 1$$ in the denominator). With a rolling window it runs over the last returns of the chosen period across the
        whole history instead. The figure is per return and not annualized: a tracking error of daily returns is about the
        square root of the number of trading days in a year smaller than the yearly figure usually quoted in mandates.

        A higher Tracking Error indicates greater divergence from the benchmark, a lower one that the portfolio follows
        it closely. On its own it says nothing about whether the divergence paid off: the information ratio divides the
        average active return by the Tracking Error to answer that, as Grinold and Kahn (2000) set out. Roll (1992)
        shows that a manager who minimizes the Tracking Error for a target active return ends up with a portfolio that
        is not mean-variance efficient in absolute terms, with a higher total risk than needed, so a low Tracking Error
        is not the same as a low risk.

        The Tracking Error depends on the benchmark chosen: a fund measured against a broad market index can show a
        large Tracking Error simply because its style (small caps, a single sector, another country) differs from it,
        which the R-squared against the same benchmark shows as well. It is a standard deviation, so it treats
        outperformance and underperformance alike, and a few large deviations weigh more than many small ones. A
        portfolio that holds the benchmark but trades at different times (or a fund priced at another time of day) shows
        a Tracking Error from timing alone, which falls when the frequency moves from daily to weekly or monthly
        returns. The active share measures the same deviation from the holdings rather than from the returns.

        For more information, see the following sources:

        - Roll, R. (1992). "A Mean/Variance Analysis of Tracking Error." Journal of Portfolio Management, 18(4), 13-22.
        - Grinold, R.C. and Kahn, R.N. (2000). "Active Portfolio Management." 2nd edition, McGraw-Hill.

        Also known as: active risk, tracking risk.

        Shares similar logic:
        - PerformanceAnalytics (R), TrackingError: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/TrackingError.R#L32

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            Tracking Error is calculated over a rolling window of this many periods across the
            full return history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Tracking error values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the
        Tracking Error per day is then computed from the intraday bars within each day, and with `rolling` it runs
        over a rolling window of daily returns. Without either, a single day holds one return, so the call raises an
        error.
        - By default one Tracking Error is reported per `period`, computed from the daily returns within that
        period, so it is a daily figure: multiply by $$sqrt(252)$$ to compare it with the annualized tracking error
        funds report. With `rolling`, the returns of `period` itself are used instead.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VOO", "RSP", "QQQ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_tracking_error()
        ```

        Which returns:

        | Date   |    VOO |    RSP |    QQQ |
        |:-------|-------:|-------:|-------:|
        | 2021   | 0.0002 | 0.0038 | 0.0059 |
        | 2022   | 0.0003 | 0.0034 | 0.0067 |
        | 2023   | 0.0002 | 0.0038 | 0.005  |
        | 2024   | 0.0003 | 0.0046 | 0.0047 |
        | 2025   | 0.001  | 0.0051 | 0.0041 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            benchmark_returns = self._get_benchmark_per_ticker(period)

            tracking_error = performance_model.get_tracking_error(
                returns, benchmark_returns, window=rolling
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            benchmark_returns = self._get_column(
                period, "Return", within_period=True, benchmark=True
            )

            tracking_error = performance_model.get_tracking_error(
                returns, benchmark_returns
            )

        return finalize_dataset(
            dataset=tracking_error,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_information_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Information Ratio (IR): the return an asset earns above its benchmark per unit of
        Tracking Error, how consistently it beats the benchmark.

        The Information Ratio (IR) quantifies how much active return a portfolio generates per unit of the
        volatility of that active return, its Tracking Error. It is used to evaluate the skill of a
        portfolio manager in generating returns beyond what would be expected based on the risk taken: a manager who
        beats the benchmark by a little every period scores higher than one who beats it by the same amount on
        average with large swings.

        The formula for the Information Ratio is as follows:

        - Information Ratio = mean(Portfolio Return - Benchmark Return) / Tracking Error

        The Information Ratio can be interpreted as follows:

        - IR > 0: the asset beat its benchmark on average, more consistently the higher the ratio.
        - IR = 0: the asset earned the benchmark's return on average, whatever its tracking error.
        - IR < 0: the asset lagged its benchmark on average.

        The ratio is only as meaningful as the benchmark: against one that does not match the asset's style, a tilt
        towards small or value stocks can show up as a high Information Ratio without any skill. Over a short sample a
        good ratio is hard to tell from luck, as the t-statistic of the active return is about the annualized ratio
        times the square root of the number of years. On annualized figures, Grinold and Kahn (2000) call an Information
        Ratio of 0.5 good, 0.75 very good and 1.0 exceptional.

        Also known as: IR.

        For more information, see the following sources:

        - Grinold, R.C. and Kahn, R.N. (2000). "Active Portfolio Management." 2nd edition, McGraw-Hill.

        Shares similar logic:
        - PerformanceAnalytics (R), InformationRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/InformationRatio.R#L32
        - quantstats, information_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2884
        - ffn, calc_information_ratio: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1691

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set,
            the Information Ratio is calculated over a rolling window of this many periods across
            the full return history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Information ratio values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the
        Information Ratio per day is then computed from the intraday bars within each day, and with `rolling` it runs
        over a rolling window of daily returns. Without either, a single day holds one return, so the call raises an
        error.
        - By default it is computed from the daily returns within each period and is not annualized: multiply by
        $$sqrt(252)$$ to compare it with the annualized figures in the literature. With `rolling`, the returns of
        `period` itself are used instead.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLK", "XLE", "XLV"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_information_ratio()
        ```

        Which returns:

        | Date   |     XLK |     XLE |     XLV |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.0378 |  0.0469 | -0.0201 |
        | 2022   | -0.0539 |  0.1425 |  0.0776 |
        | 2023   |  0.1476 | -0.0656 | -0.1316 |
        | 2024   | -0.005  | -0.0549 | -0.1087 |
        | 2025   |  0.0421 | -0.0246 | -0.0113 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            benchmark_returns = self._get_benchmark_per_ticker(period)

            information_ratio = performance_model.get_information_ratio(
                returns, benchmark_returns, window=rolling
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            benchmark_returns = self._get_column(
                period, "Return", within_period=True, benchmark=True
            )

            information_ratio = performance_model.get_information_ratio(
                returns, benchmark_returns
            )

        return finalize_dataset(
            dataset=information_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_upside_capture_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal["geometric", "annualized", "arithmetic"] = "geometric",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Upside Capture Ratio: how much of the benchmark's return an asset captures in the
        periods the benchmark rises, above 1 when it gains more than the market in rising markets.

        The Upside Capture Ratio measures how well an investment portfolio or asset performs
        relative to a benchmark during periods in which the benchmark's return is positive. A
        ratio above 1 (or 100%) indicates the asset captured more of the benchmark's gains than
        the benchmark itself.

        The formula for the Upside Capture Ratio is as follows:

        - Upside Capture Ratio = Geometric Average Return in Up Periods / Geometric Average Benchmark Return in Up Periods
        - Geometric Average Return = (PRODUCT(1 + Return))^(1 / n) - 1

        Where the up periods are the observations (days within each period) with a positive benchmark
        return and n is their number, following Morningstar's definition. Geometric rather than arithmetic
        averages make the ratio reflect the compounded return captured, which includes the drag of volatility: of two
        assets with the same arithmetic average in the up periods, the more volatile one has the lower geometric
        average and so the lower capture.

        The Upside Capture Ratio is read together with the Downside Capture Ratio: an upside capture above the
        downside capture means the asset kept more of the benchmark's gains than of its losses, even with both ratios
        below 1.

        For more information, see the following sources:

        - Morningstar. "Upside/Downside Capture Ratio." Morningstar Investment Glossary and methodology documents.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons.

        Referenced against:
        - empyrical, up_capture (annualized): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1887
        - PerformanceAnalytics (R), UpDownRatios (arithmetic): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpDownRatios.R#L44

        Shares similar logic:
        - empyrical, roll_up_capture: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2020
        - empyrical, roll_down_capture: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2045
        - empyrical, roll_up_down_capture: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2070

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If you select
                period = 'monthly' and set rolling to 36 you obtain the rolling three year Upside Capture
                Ratio of the monthly returns, Morningstar's figure. At least 2. Defaults to None, which uses the daily
                returns within each period.
            method (str, optional): How the returns are averaged. Options are:
                - "geometric": the geometric average return per observation (Morningstar).
                - "annualized": the geometric average annualized, (1 + average)^P - 1 with P the
                  observations in a year, the ratio of the annual returns empyrical's up_capture reports.
                - "arithmetic": the sum of the returns, as PerformanceAnalytics' UpDownRatios reports.
                Defaults to "geometric".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Upside Capture Ratio values.

        Notes:
        - The annualized method agrees with empyrical's `up_capture` (and with rolling= its `roll_up_capture`) on the
        same returns. Annualizing compounds both averages over a year, which changes the value but not the
        ranking of tickers against the same benchmark. With the arithmetic method agrees with PerformanceAnalytics'
        UpDownRatios (the Capture method).
        - See `get_capture_ratios` for the overall capture ratio, the Up/Down Capture Ratio and the Up and Down
        Numbers and Percentages in one table.
        - Both capture ratios are computed from the daily returns within each period, while fund factsheets
        usually use monthly returns over three to five years, so the figures are not directly comparable with
        published ones.
        - Related measures: `get_downside_capture_ratio`, `get_capture_ratios`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "SCHD", "USMV"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_upside_capture_ratio()
        ```

        Which returns:

        | Date   |    QQQ |   SCHD |   USMV |
        |:-------|-------:|-------:|-------:|
        | 2021   | 1.1826 | 0.8329 | 0.6966 |
        | 2022   | 1.2844 | 0.7131 | 0.7055 |
        | 2023   | 1.3236 | 0.7637 | 0.6068 |
        | 2024   | 1.337  | 0.5255 | 0.5319 |
        | 2025   | 1.2055 | 0.5024 | 0.4679 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(period, "Return", within_period=not rolling)
        benchmark_returns = (
            self._get_benchmark_per_ticker(period)
            if rolling
            else self._get_column(period, "Return", within_period=True, benchmark=True)
        )
        periods_per_year = self._get_ratio_observations_per_year(
            period, rolling, returns.columns, relative=True
        )

        if rolling:
            upside_capture_ratio = performance_model.get_capture_ratio(
                returns,
                benchmark_returns,
                window=rolling,
                side="up",
                method=method,
                periods_per_year=periods_per_year,
            )
        else:
            upside_capture_ratio = performance_model.get_upside_capture_ratio(
                returns,
                benchmark_returns,
                method=method,
                periods_per_year=periods_per_year,
            )

        return finalize_dataset(
            dataset=upside_capture_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=bool(rolling),
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_downside_capture_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal["geometric", "annualized", "arithmetic"] = "geometric",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Downside Capture Ratio: how much of the benchmark's loss an asset takes in the
        periods the benchmark falls, below 1 when it loses less than the market in falling markets.

        The Downside Capture Ratio measures how much of the benchmark's loss an asset takes in the periods the benchmark
        falls. It answers whether a fund protects in down markets: a ratio of 0.8 means the fund lost on average 80% of
        what the benchmark lost on those days.

        The formula for the Downside Capture Ratio is as follows:

        - Downside Capture Ratio = Geometric Average Return in Down Periods / Geometric Average Benchmark Return in Down
          Periods
        - Geometric Average Return = (PRODUCT(1 + Return))^(1 / n) - 1

        Where the down periods are the observations (days within each period, or the returns of a rolling window such as
        36 months) with a negative benchmark return on which the asset also has a return, and n is their number,
        following Morningstar's definition. The annualized method raises the geometric averages to the number of
        observations in a year, and the arithmetic method divides the sums of the returns; the three give different
        numbers for the same data.

        A ratio below 1 indicates the asset lost less than the benchmark when it fell, above 1 that it lost more. A
        negative ratio means the asset rose on average while the benchmark fell, which a hedge or an asset uncorrelated
        with the market can show. The Downside Capture Ratio is read together with the Upside Capture Ratio: a downside
        capture below the upside capture means the asset took less of the benchmark's losses than of its gains, which
        over a full cycle adds up to outperformance. A low downside capture with an equally low upside capture is a low
        beta rather than skill, so look at both, or at their ratio (the capture ratios).

        The ratio depends on the frequency: Morningstar computes it from monthly returns, and a fund that falls less on
        the day but catches up over the month shows a low daily and a high monthly downside capture. Assets that close
        at another time than the benchmark (foreign stocks against a US index) look like they capture less on a down day
        only because part of their move comes the next day. With few down periods in a strong year the ratio rests on a
        handful of returns and swings a lot. It also depends on the benchmark: against the wrong one, down periods of
        the benchmark are not down periods for the asset's own market.

        For more information, see the following sources:

        - Morningstar. "Upside/Downside Capture Ratio." Morningstar Investment Glossary and methodology documents.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, John Wiley &
          Sons.

        Referenced against:
        - empyrical, down_capture (annualized): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1921

        Shares similar logic:
        - empyrical, roll_up_capture: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2020
        - empyrical, roll_down_capture: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2045
        - empyrical, roll_up_down_capture: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2070
        - PerformanceAnalytics (R), UpDownRatios (arithmetic): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpDownRatios.R#L44

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If you select
                period = 'monthly' and set rolling to 36 you obtain the rolling three year Downside Capture
                Ratio of the monthly returns, Morningstar's figure. At least 2. Defaults to None, which uses the daily
                returns within each period.
            method (str, optional): How the returns are averaged. Options are:
                - "geometric": the geometric average return per observation (Morningstar).
                - "annualized": the geometric average annualized, (1 + average)^P - 1 with P the
                  observations in a year, the ratio of the annual returns empyrical's down_capture reports.
                - "arithmetic": the sum of the returns, as PerformanceAnalytics' UpDownRatios reports.
                Defaults to "geometric".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Downside Capture Ratio values.

        Notes:
        - The annualized method agrees with empyrical's `down_capture` (and with rolling= its `roll_down_capture`) on the
        same returns. Annualizing compounds both averages over a year, which changes the value but not the
        ranking of tickers against the same benchmark. With the arithmetic method agrees with PerformanceAnalytics'
        UpDownRatios (the Capture method), except that PerformanceAnalytics also counts the days the benchmark
        did not move as down days.
        - See `get_capture_ratios` for the overall capture ratio, the Up/Down Capture Ratio and the Up and Down
        Numbers and Percentages in one table.
        - As with the Upside Capture Ratio, both ratios are computed from the daily returns within each period,
        while fund factsheets usually use monthly returns over three to five years.
        - Related measures: `get_upside_capture_ratio`, `get_capture_ratios`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLU", "SPLV", "ARKK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_downside_capture_ratio()
        ```

        Which returns:

        | Date   |    XLU |   SPLV |   ARKK |
        |:-------|-------:|-------:|-------:|
        | 2021   | 0.3643 | 0.5362 | 2.0526 |
        | 2022   | 0.4617 | 0.499  | 2.5003 |
        | 2023   | 0.6907 | 0.6151 | 2.3013 |
        | 2024   | 0.2091 | 0.3145 | 2.5258 |
        | 2025   | 0.3451 | 0.3182 | 2.1212 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(period, "Return", within_period=not rolling)
        benchmark_returns = (
            self._get_benchmark_per_ticker(period)
            if rolling
            else self._get_column(period, "Return", within_period=True, benchmark=True)
        )
        periods_per_year = self._get_ratio_observations_per_year(
            period, rolling, returns.columns, relative=True
        )

        if rolling:
            downside_capture_ratio = performance_model.get_capture_ratio(
                returns,
                benchmark_returns,
                window=rolling,
                side="down",
                method=method,
                periods_per_year=periods_per_year,
            )
        else:
            downside_capture_ratio = performance_model.get_downside_capture_ratio(
                returns,
                benchmark_returns,
                method=method,
                periods_per_year=periods_per_year,
            )

        return finalize_dataset(
            dataset=downside_capture_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=bool(rolling),
            transform=transform,
        )

    @handle_errors
    def get_capture_ratios(
        self,
        period: str | None = None,
        method: Literal["geometric", "annualized", "arithmetic"] = "geometric",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the capture ratios and the up and down statistics of an investment portfolio or asset
        against its benchmark in one table: how much of the benchmark's return it captured overall, in
        rising and in falling markets, and how often it moved with or beat the benchmark in each.

        Capture ratios compare the return of a portfolio or asset with that of its benchmark: the share of the
        benchmark's return it captured over all days, over the days the benchmark rose and over the days it fell.
        The up and down statistics add how often it moved with the market and how often it beat the market, in
        rising and in falling markets. Together they show how an asset behaves in different markets, which a single
        return or Beta averages away.

        The formula for the capture ratios is as follows:

        - Capture Ratio = Average Return / Average Benchmark Return
        - Upside Capture Ratio = Average Return_Up / Average Benchmark Return_Up
        - Downside Capture Ratio = Average Return_Down / Average Benchmark Return_Down
        - Average Return = prod(i=1..n, 1 + Return_i)^(1 / n) - 1

        Where the Capture Ratio averages over every day, the Upside Capture Ratio (Up) over the days the benchmark rose
        and the Downside Capture Ratio (Down) over the days it fell, and the Up Down Capture Ratio is the Upside Capture
        Ratio over the Downside Capture Ratio. The averages are geometric by default (Morningstar), as in the Average
        Return line, over the same n days for the asset and the benchmark, all from the daily returns within each period.
        Of the days with a Benchmark Return above 0, the Up Number is the share with a return above 0 and the Up Percent
        the share with a return above the Benchmark Return. Of the days with a Benchmark Return below 0, the Down Number
        is the share with a return below 0 and the Down Percent the share with a return above the Benchmark Return.

        An Up/Down Capture Ratio above 1 means the asset kept more of the benchmark's gains than of its losses.
        A high Up Number with a low Down Number shows an asset that rises with the market but falls less often;
        the Up and Down Percent are the up and down market win rates (batting averages).

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons.
        - Morningstar. "Upside/Downside Capture Ratio." Morningstar Investment Glossary and methodology documents.

        Also known as: up/down capture, up-market and down-market capture, capture table.

        Referenced against:
        - empyrical, up_capture (annualized): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1887
        - PerformanceAnalytics (R), UpDownRatios (arithmetic): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpDownRatios.R#L44
        - empyrical, down_capture (annualized): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1921
        - empyrical, capture (annualized): https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1531
        - PerformanceAnalytics (R), UpDownRatios (Up Number, Down Number): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpDownRatios.R#L44
        - PerformanceAnalytics (R), UpDownRatios (Up Percent, Down Percent): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpDownRatios.R#L44

        Shares similar logic:
        - quantstats, win_rate: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L564

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            method (str, optional): How the capture ratios average the returns. Options are:
                - "geometric": the geometric average return per day (Morningstar).
                - "annualized": the geometric average annualized, (1 + average)^P - 1 with P the days in a
                  year (252, 365 for a ticker that trades on weekends), empyrical's capture ratios.
                - "arithmetic": the sum of the returns, PerformanceAnalytics' UpDownRatios.
                Defaults to "geometric".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Capture Ratio, Upside Capture Ratio, Downside Capture Ratio, Up/Down Capture
            Ratio, Up Number, Down Number, Up Percent and Down Percent per period, with a Multi Index of
            (ticker, statistic) as the columns.

        Notes:
        - With the annualized method the Capture Ratio, Upside, Downside and Up/Down Capture Ratios equal
        empyrical's capture, `up_capture`, `down_capture` and `up_down_capture` on the same daily returns. With
        the arithmetic method the Upside and Downside Capture Ratios agree with PerformanceAnalytics' UpDownRatios,
        which also counts the days the benchmark did not move as down days for its Down Capture; its Up and
        Down Number and Percent equal the Toolkit's.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series, as a weighted
        average of capture ratios or counts is not the statistic of the portfolio.
        - The Up Down Capture Ratio is the Up/Down Capture Ratio column.
        - Related measures: `get_upside_capture_ratio`, `get_downside_capture_ratio`, `get_win_rate`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "USMV"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_capture_ratios().xs("USMV", level=0, axis=1).T
        ```

        Which returns:

        |                        |   2021 |   2022 |   2023 |   2024 |   2025 |
        |:-----------------------|-------:|-------:|-------:|-------:|-------:|
        | Capture Ratio          | 0.7641 | 0.4938 | 0.4226 | 0.6578 | 0.4517 |
        | Upside Capture Ratio   | 0.6966 | 0.7055 | 0.6068 | 0.5319 | 0.4679 |
        | Downside Capture Ratio | 0.6706 | 0.6789 | 0.6784 | 0.4891 | 0.473  |
        | Up/Down Capture Ratio  | 1.0389 | 1.0392 | 0.8944 | 1.0874 | 0.9892 |
        | Up Number              | 0.8151 | 0.8899 | 0.8214 | 0.7365 | 0.7413 |
        | Down Number            | 0.8    | 0.8652 | 0.8073 | 0.7308 | 0.7383 |
        | Up Percent             | 0.3356 | 0.2018 | 0.2429 | 0.2703 | 0.2727 |
        | Down Percent           | 0.7048 | 0.7801 | 0.6697 | 0.7115 | 0.6822 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)
        benchmark_returns = self._get_column(
            period, "Return", within_period=True, benchmark=True
        )
        periods_per_year = self._get_ratio_observations_per_year(
            period, None, returns.columns, relative=True
        )

        upside_capture_ratio = performance_model.get_upside_capture_ratio(
            returns, benchmark_returns, method, periods_per_year
        )
        downside_capture_ratio = performance_model.get_downside_capture_ratio(
            returns, benchmark_returns, method, periods_per_year
        )

        capture_ratios = pd.concat(
            {
                "Capture Ratio": performance_model.get_capture_ratio(
                    returns, benchmark_returns, method, periods_per_year
                ),
                "Upside Capture Ratio": upside_capture_ratio,
                "Downside Capture Ratio": downside_capture_ratio,
                "Up/Down Capture Ratio": upside_capture_ratio / downside_capture_ratio,
                "Up Number": performance_model.get_up_down_number(
                    returns, benchmark_returns, market="up"
                ),
                "Down Number": performance_model.get_up_down_number(
                    returns, benchmark_returns, market="down"
                ),
                "Up Percent": performance_model.get_win_rate(
                    returns, benchmark_returns, market="up"
                ),
                "Down Percent": performance_model.get_win_rate(
                    returns, benchmark_returns, market="down"
                ),
            },
            axis=1,
        ).replace([np.inf, -np.inf], np.nan)

        # One block of statistics per ticker, as the market timing models show them.
        capture_ratios = capture_ratios.swaplevel(axis=1)[list(returns.columns)]

        return finalize_dataset(
            dataset=capture_ratios,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_win_rate(
        self,
        period: str | None = None,
        rolling: int | None = None,
        market: str = "all",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Win Rate of an investment portfolio or asset against its benchmark: the share of
        days within each period in which the asset's return exceeds the benchmark's return.

        The Win Rate, also called the batting average, is the share of days on which an asset beat its benchmark.

        The formula for the Win Rate is as follows:

        - Win Rate = N_Win / N

        Where N is the number of days within each period (such as each year) with both an asset and a
        benchmark return and $$N_Win$$ the number of those days with an Asset Return above the Benchmark Return,
        as a decimal (0.55 = 55%). Days on which the asset or the benchmark has no return are left out of both
        counts rather than counted as losses.

        The up and down market win rates, the up and down market batting averages, count only the days the
        benchmark rose or fell. A manager who beats a rising market by taking more risk shows a high up market and
        a low down market figure, while one who protects capital shows the reverse.

        The formula for the up market win rate is as follows:

        - Up Market Win Rate = N_{Up,Win} / N_Up

        Where $$N_Up$$ is the number of days with a Benchmark Return above 0 and $$N_{Up,Win}$$ the number of those
        days with an Asset Return above the Benchmark Return; the down market win rate counts the days with a
        Benchmark Return below 0 instead.

        A high Win Rate means the asset beat its benchmark on most days, which is consistency rather than size:
        where the average return can come from a few large wins, the Win Rate shows how often the asset
        outperformed. Read it next to the average excess return, since a high Win Rate with a small average edge is
        steady but thin, and a low one can still come with a large gain from a few big wins.

        Read the up market Win Rate as the share of the benchmark's rising days on which the asset beat it: a high
        value means it keeps pace with the market when the market rises, a low one that it lags even in good
        markets. Read it with the down market Win Rate, where a high value means the asset lost less than the
        benchmark on most days the benchmark fell.

        For more information, see the following source:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons.

        Also known as: batting average.

        Referenced against:
        - PerformanceAnalytics (R), UpDownRatios (Up Percent, Down Percent): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/UpDownRatios.R#L44

        Shares similar logic:
        - quantstats, win_rate: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L564
        - empyrical, batting_average: https://github.com/stefan-jansen/empyrical-reloaded/blob/0.7.3/src/empyrical/stats.py#L1973

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Win Rate is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            market (str, optional): The days counted. Options are: "all" (every day), "up" (the benchmark
                rose), "down" (the benchmark fell). Defaults to "all".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Win Rate values.

        Notes:
        - The overall Win Rate agrees with empyrical's `batting_average` and the up and down market ones its "up market"
        and "down market" values, except that empyrical counts a day the benchmark did not move as an up market
        day, where the Toolkit counts it as neither (as PerformanceAnalytics' Up and Down Percent do).
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the share is
        computed over a rolling window of `rolling` such returns both the ticker and the benchmark have, of
        which the counted ones (every one, up or down markets) give it.
        - The Win Rate of `get_return_statistics` counts the days with a gain instead.
        - Related measures: `get_return_statistics`, `get_capture_ratios`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_win_rate()
        ```

        Which returns:

        | Date   |   AAPL |   MSFT |   GOOGL |
        |:-------|-------:|-------:|--------:|
        | 2021   | 0.494  | 0.5219 |  0.5299 |
        | 2022   | 0.4781 | 0.4622 |  0.4502 |
        | 2023   | 0.588  | 0.512  |  0.524  |
        | 2024   | 0.504  | 0.4921 |  0.5357 |
        | 2025   | 0.472  | 0.484  |  0.564  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(period, "Return", within_period=not rolling)
        benchmark_returns = (
            self._get_benchmark_per_ticker(period)
            if rolling
            else self._get_column(period, "Return", within_period=True, benchmark=True)
        )

        win_rate = performance_model.get_win_rate(
            returns, benchmark_returns, market=market, window=rolling
        )

        return finalize_dataset(
            dataset=win_rate,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            transform=transform,
        )

    @handle_errors
    def get_outperformance_probability(
        self,
        period: str = "monthly",
        windows: list[int] | None = None,
        relative: bool = True,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the probability of outperformance of an investment portfolio or asset: the share of all
        windows of a given number of periods (for example every 12 consecutive months) in which it returned
        more than the benchmark.

        The probability of outperformance is the share of all windows of a given length in which an asset returned
        more than its benchmark. Any single period can flatter or hurt an asset by chance; counting the windows in
        which it came out ahead shows how reliably it does. Looking at windows of different lengths shows whether
        an asset that often lags over a month still tends to come out ahead over one or three years.

        The formula for the probability of outperformance is as follows:

        - Window Return = prod(i=1..W, 1 + Return_i) - 1
        - Probability of Outperformance = N_Above / N_Differ

        Where the product runs over the W returns of the window, $$N_Above$$ is the number of windows with a
        Window Return above the Benchmark Window Return and $$N_Differ$$ the number of windows in which the two
        differ.

        A higher probability of outperformance means the asset beat its benchmark in more windows of this length, which
        is more reliable than the gap of a single period. Consecutive windows share returns, so the probability rests on
        fewer independent periods than the count suggests. Compare windows of different lengths, as an asset can lag
        over a month and still come out ahead over three years.

        The windows end at every period from the first full window onwards, so consecutive windows overlap and
        a longer window has fewer of them. Measured on its own the window return is compared with 0 instead of
        the benchmark's, the share of windows with a gain.

        The measure is defined in PerformanceAnalytics (Peterson and Carl) as table.ProbOutPerformance, and is
        applied here to each ticker against its benchmark.

        Also known as: rolling win rate.

        Referenced against:
        - PerformanceAnalytics (R), table.ProbOutPerformance: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/table.ProbOutperformance.R#L32

        Shares similar logic:
        - ffn, PerformanceStats (twelve_month_win_perc): https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L123

        Args:
            period (str, optional): The period of the returns the windows are made of. Options are: "daily",
                "weekly", "monthly", "quarterly", "yearly". Defaults to "monthly".
            windows (list[int] | None, optional): The window lengths in periods. Defaults to None, which uses
                1, 3, 6, 9, 12, 18 and 36 (PerformanceAnalytics' defaults).
            relative (bool, optional): Whether to compare with the benchmark (True) or with a return of 0
                (False). Defaults to True.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The probability of outperformance per window length (rows) and ticker (columns).

        Notes:
        - Equals the probability column of PerformanceAnalytics' table.ProbOutPerformance on the same returns.
        PerformanceAnalytics reports the counts as well; a window in which both returns are equal counts as
        neither, there as here.
        - Measured on its own over a window of 12 months it agrees with ffn's `twelve_month_win_perc`, except that ffn
        also counts the window that starts at the first price, one window more than the monthly returns hold.
        - Each ticker is measured over its own history, so a later listing has fewer windows.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series, as a weighted
        average of probabilities is not that of the portfolio.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_outperformance_probability()
        ```

        Which returns:

        |   Window |   AAPL |   MSFT |     KO |
        |---------:|-------:|-------:|-------:|
        |        1 | 0.5667 | 0.5917 | 0.4167 |
        |        3 | 0.6525 | 0.6356 | 0.3983 |
        |        6 | 0.6087 | 0.7043 | 0.3217 |
        |        9 | 0.6607 | 0.7768 | 0.3125 |
        |       12 | 0.7156 | 0.7982 | 0.3303 |
        |       18 | 0.8155 | 0.835  | 0.301  |
        |       36 | 0.8941 | 0.9294 | 0.0824 |
        """
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])
        returns = self._get_column(period, "Return", within_period=False)
        benchmark_returns = self._get_benchmark_per_ticker(period) if relative else None

        outperformance_probability = performance_model.get_outperformance_probability(
            returns.loc[self._start_date : self._end_date],
            (
                benchmark_returns.loc[self._start_date : self._end_date]
                if benchmark_returns is not None
                else None
            ),
            windows=windows,
        )

        return apply_rounding(
            outperformance_probability,
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_bull_bear_beta(
        self,
        period: str | None = None,
        market: str = "excess_return",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the bull and bear market Beta and Alpha and the Timing Ratio of an investment portfolio or
        asset: the CAPM regression fitted separately over the days the market rose (bull) and fell (bear).

        The bull and bear market Betas split the regression of the Capital Asset Pricing Model in two: one fitted
        over the days the market rose and one over the days it fell. A single Beta assumes an asset responds to the
        market in the same way in both directions. The split shows whether it moves more with the market when it
        rises than when it falls, and the bull and bear Alphas show what it earned beyond that in each market. The
        Timing Ratio, the bull Beta over the bear Beta, sums up that asymmetry.

        The formula for the bull and bear market Beta and Alpha and the Timing Ratio is as follows:

        - Excess Return = Bull Alpha + Bull Beta * Benchmark Excess Return if Market > 0
        - Excess Return = Bear Alpha + Bear Beta * Benchmark Excess Return if Market < 0
        - Timing Ratio = Bull Beta / Bear Beta
        - Annualized Alpha = (1 + Alpha per Day)^P - 1

        Where the excess returns are the daily returns minus the risk free rate, Market (the days the market rose
        or fell) is the benchmark excess return (by default) or the benchmark return, and P
        is the number of days in a year (252, 365 for a ticker that trades on weekends).

        A Timing Ratio above 1 means the asset moved more with the market when it rose than when it fell, the
        asymmetry a successful market timer shows. Henriksson and Merton (1981) test the same asymmetry with one
        regression, the Henriksson-Merton model of the market timing models.

        For more information, see the following sources:

        - Henriksson, R.D., & Merton, R.C. (1981). "On Market Timing and Investment Performance II: Statistical
        Procedures for Evaluating Forecasting Skills." Journal of Business, 54(4), 513-533.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons.

        Also known as: up-market and down-market beta, bull and bear beta.

        Referenced against:
        - PerformanceAnalytics (R), CAPM.beta.bull: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L133
        - PerformanceAnalytics (R), CAPM.beta.bear: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L184
        - PerformanceAnalytics (R), TimingRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L236
        - empyrical, up_alpha_beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1986
        - empyrical, down_alpha_beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L2004

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            market (str, optional): What splits the bull and bear days. Options are: "excess_return" (the
                sign of the benchmark excess return, PerformanceAnalytics), "return" (the sign of the
                benchmark return, empyrical). Defaults to "excess_return".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Bull Alpha, Bull Beta, Bear Alpha, Bear Beta and Timing Ratio per period, with a
            Multi Index of (ticker, statistic) as the columns.

        Notes:
        - The Bull and Bear Betas and the Timing Ratio agree with PerformanceAnalytics' CAPM.beta.bull, CAPM.beta.bear
        and TimingRatio on the daily returns within each period, and the Alphas and Betas empyrical's `up_alpha_beta`
        and `down_alpha_beta` given the excess returns. empyrical splits the days on the sign of the benchmark return
        it is given, which the return market does with the benchmark's own return; given a risk free rate, empyrical
        computes its Beta from the returns themselves and its Alpha from the excess returns, where the Toolkit uses
        excess returns for both.
        - Unlike the upside or downside Beta of `get_beta`, which regresses the returns themselves, these
        regressions use excess returns, so the Alphas are the CAPM (Jensen's) Alphas of each market.
        - Each side needs at least 20 days with returns in a period (about a trading month), otherwise its values
          are NaN: the Alpha is compounded over a year, which amplifies the Alpha of a few days to extremes. Weekly
          and monthly periods have fewer days per side, so they give no values (an empty result, which is logged);
          quarterly and yearly periods give values.
        - The Portfolio of a Portfolio's Toolkit is regressed on its own daily return series, as the market
        timing models do.
        - The days are split on the benchmark excess return (PerformanceAnalytics) by default, or on the
        benchmark return (empyrical) with the return market.
        - Related measures: `get_market_timing_model`, `get_beta`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XLU", "XLK"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_bull_bear_beta().xs("XLK", level=0, axis=1)
        ```

        Which returns:

        |      |   Bull Alpha |   Bull Beta |   Bear Alpha |   Bear Beta |   Timing Ratio |
        |:-----|-------------:|------------:|-------------:|------------:|---------------:|
        | 2021 |      -0.1213 |      1.4017 |      -0.2457 |      1.1776 |         1.1903 |
        | 2022 |       0.0242 |      1.3213 |      -0.3301 |      1.2077 |         1.0941 |
        | 2023 |       0.0721 |      1.3097 |      -0.0304 |      1.1213 |         1.168  |
        | 2024 |      -0.0049 |      1.5541 |      -0.2769 |      1.5097 |         1.0294 |
        | 2025 |       0.3724 |      1.2526 |      -0.1605 |      1.3238 |         0.9462 |
        """
        check_option("market", market, ("excess_return", "return"))

        period = period if period else "quarterly" if self._quarterly else "yearly"
        excess_return = self._get_column(period, "Excess Return", within_period=True)
        benchmark_excess_return = self._get_column(
            period, "Excess Return", within_period=True, benchmark=True
        )
        benchmark_returns = self._get_column(
            period, "Return", within_period=True, benchmark=True
        )
        observations_per_year = self._get_ratio_observations_per_year(
            period, None, excess_return.columns, relative=True
        )

        paired = {
            ticker: pair_returns(
                asset=excess_return[ticker],
                market=benchmark_excess_return,
                market_return=benchmark_returns,
            )
            for ticker in excess_return.columns
        }

        bull_bear_beta = {
            ticker: pd.DataFrame.from_dict(
                {
                    sub_period: performance_model.get_bull_bear_beta(
                        paired[ticker].loc[sub_period, "asset"],
                        paired[ticker].loc[sub_period, "market"],
                        (
                            paired[ticker].loc[sub_period, "market_return"]
                            if market == "return"
                            else None
                        ),
                        observations_per_year[ticker],
                        minimum_observations=MINIMUM_BULL_BEAR_OBSERVATIONS,
                    )
                    for sub_period in excess_return.index.get_level_values(0).unique()
                },
                orient="index",
            )
            for ticker in excess_return.columns
        }
        bull_bear_beta = pd.concat(bull_bear_beta, axis=1)

        if excess_return.empty:
            no_returns = pd.Series(dtype=float)
            statistics = performance_model.get_bull_bear_beta(
                no_returns, no_returns, no_returns, 1
            )
            bull_bear_beta = empty_statistics(excess_return, statistics.keys())

        # The rows without values are dropped, so a period too short for either side would otherwise give an empty result without a reason.  # noqa: E501
        if not bull_bear_beta.empty and bull_bear_beta.isna().all().all():
            # Quarterly and yearly periods are already the longest, so only a longer date range adds days to them.  # noqa: E501
            advice = (
                "Use a longer date range."
                if period in ("quarterly", "yearly")
                else "Use quarterly or yearly periods."
            )
            logger.warning(
                "The Bull and Bear Betas need at least %s days with returns on each side of the "
                "market in a period, which no %s period holds, so there are no values. %s",
                MINIMUM_BULL_BEAR_OBSERVATIONS,
                period,
                advice,
            )

        return finalize_dataset(
            dataset=bull_bear_beta,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_beta_fragility(
        self,
        period: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the beta fragility heuristic of an investment portfolio or asset, the stress-testing measure
        of Taleb, Canetti, Kinda, Loukoianova and Schmieder (2012): whether its response to the benchmark
        bends at the extremes, so that a linear Beta understates its losses in a large market fall.

        The beta fragility heuristic of Taleb, Canetti, Kinda, Loukoianova and Schmieder (2012) is a stress-testing
        measure that checks whether an asset's response to the benchmark bends at the extremes. A linear Beta
        assumes that a market fall twice as large brings a loss twice as large. When the losses accelerate in a
        large fall instead, the Beta understates them, and the heuristic detects that from the returns on a few
        days.

        The formula for the beta fragility heuristic is as follows:

        - H = w_low * Return_low + w_high * Return_high - Return_middle
        - w_low = (Benchmark_high - Benchmark_middle) / (Benchmark_high - Benchmark_low)
        - w_high = (Benchmark_middle - Benchmark_low) / (Benchmark_high - Benchmark_low)

        Where the daily returns within each period are sorted by the benchmark return, and low, middle and high are the
        days with the lowest, the median (position $$floor(n / 2)$$) and the highest benchmark return. H compares the
        asset's return
        on the median day with the straight line through its returns on the two extreme days. A negative H means the
        returns are concave in the market's returns (fragile: the losses accelerate in a large fall), a positive H that
        they are convex (antifragile).

        For more information, see the following source:

        - Taleb, N.N., Canetti, E., Kinda, T., Loukoianova, E., & Schmieder, C. (2012). "A New Heuristic Measure
        of Fragility and Tail Risks: Application to Stress Testing." IMF Working Paper WP/12/216.

        Also known as: fragility heuristic, beta fragility heuristic.

        Referenced against:
        - empyrical, beta_fragility_heuristic: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1565

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The beta fragility heuristic per period and ticker, a return.

        Notes:
        - Equals empyrical's `beta_fragility_heuristic` on the daily returns within each period. When several days
        share the median benchmark return, the Toolkit takes them in date order (a stable sort), while empyrical
        leaves their order to its sorting algorithm, so the two can pick a different middle day.
        - The heuristic rests on three days of each period, so it is noisy; compare it across tickers or with a
        longer period rather than reading a single value.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM", "KO", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_beta_fragility()
        ```

        Which returns:

        | Date   |     JPM |      KO |    NVDA |
        |:-------|--------:|--------:|--------:|
        | 2021   | -0.0132 |  0.0046 | -0.0032 |
        | 2022   | -0.019  |  0      |  0.0179 |
        | 2023   | -0.0052 |  0.0082 | -0.0109 |
        | 2024   |  0.0417 | -0.0025 | -0.0068 |
        | 2025   | -0.0313 | -0.0263 |  0.033  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)
        benchmark_returns = self._get_column(
            period, "Return", within_period=True, benchmark=True
        )

        beta_fragility = performance_model.get_beta_fragility_heuristic(
            returns, benchmark_returns
        )

        return finalize_dataset(
            dataset=beta_fragility,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_stability_of_returns(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the stability of the returns of an investment portfolio or asset: how closely its growth
        follows a straight line on a logarithmic scale, a constant rate of growth.

        The stability of returns measures how steady the growth of an asset is: how closely its cumulative log
        return follows a straight line over time. A straight line on a logarithmic scale is a constant rate of
        growth, so a stable asset compounds at a steady pace, while an unstable one swings between strong and weak
        stretches.

        The formula for the stability of returns is as follows:

        - Cumulative Log Return_t = sum(s=0..t, ln(1 + Return_s))
        - Stability = R Squared(Cumulative Log Return_t, t)

        Where t counts the returns (0, 1, 2, ...) and R Squared(y, x) is the R squared of the least squares
        regression of y on x. A value close to 1 means the asset grew (or fell) at a
        steady rate; a value close to 0 means its path wandered without a trend. The measure says nothing about
        the direction: a steady decline is as stable as a steady rise, so read it together with the return.

        The measure is defined in empyrical (Quantopian) as `stability_of_timeseries` and reported in pyfolio's
        tear sheets; it is applied here to the returns of each ticker and period.

        Also known as: R-squared of the equity curve.

        Referenced against:
        - empyrical, stability_of_timeseries: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1471

        Shares similar logic:
        - pyfolio, stability_of_timeseries: https://github.com/quantopian/pyfolio/blob/0.9.2/pyfolio/timeseries.py#L368

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the stability from the daily returns within each
                period or from the period returns of the entirety of all periods, one value per ticker.
                Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                stability is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The stability per period and ticker, or with within_period=False a Series with one
            value per ticker.

        Notes:
        - Equals empyrical's (and pyfolio's) `stability_of_timeseries` on the same returns. Each ticker is
        measured over its own returns, missing returns left out.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the stability
        is computed over a rolling window of `rolling` such returns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_stability_of_returns()
        ```

        Which returns:

        | Date   |   AAPL |   MSFT |     KO |
        |:-------|-------:|-------:|-------:|
        | 2021   | 0.7053 | 0.9381 | 0.7069 |
        | 2022   | 0.4067 | 0.7082 | 0.0116 |
        | 2023   | 0.6698 | 0.8243 | 0.1864 |
        | 2024   | 0.7797 | 0.2793 | 0.5094 |
        | 2025   | 0.3558 | 0.6004 | 0.2276 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(
            period, "Return", within_period=within_period and not rolling
        )

        stability = performance_model.get_stability_of_returns(returns, window=rolling)

        return finalize_dataset(
            dataset=stability,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_r_squared(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the R-squared of an investment portfolio or asset against its benchmark: the share of the
        variance of its returns that the market explains in the CAPM regression on the benchmark.

        The R-squared of an asset against its benchmark is the share of the variance of its returns that the market
        explains, from the CAPM regression of its returns on those of the benchmark. It shows how much of the risk of an
        asset comes from moving with the market, and with that how much the Beta and Alpha against that benchmark can be
        trusted to describe it.

        The formula for the R-squared is as follows:

        - R Squared = cov(Returns, Benchmark Returns)^2 / (var(Returns) * var(Benchmark Returns))

        Where Returns and Benchmark Returns are the returns of the asset and the benchmark on the same dates, by default
        the daily returns within each year (or quarter), or the period returns of a rolling window, such as 36 monthly
        returns. With one regressor this is the squared correlation with the benchmark, between 0 and 1, and it does not
        depend on whether the regression uses excess or raw returns as long as the risk free rate is constant within the
        sample. Fewer than three returns give no value.

        An R-squared close to 1 means the asset moves almost entirely with the market, so its Beta and Alpha describe it
        well; a low R-squared means most of its risk is its own (the specific risk of the risk decomposition), and a
        Beta or Treynor ratio says little about it. A diversified fund against its own index shows a high R-squared, a
        single stock or a sector fund against a broad index a lower one. A low value can also mean that the benchmark is
        the wrong yardstick for the asset, so that its Alpha against it measures a difference in style more than skill.
        One minus the R-squared is the share of the variance that is specific risk, which the risk decomposition splits
        out.

        The R-squared is the square of a correlation and so says nothing about the direction or the size of the
        co-movement: an asset with a Beta of 0.3 and one with a Beta of 2 can have the same R-squared. Daily returns of
        assets that trade in other time zones than the benchmark (or that are priced with a delay) have a lower
        R-squared than weekly or monthly returns, as part of their co-movement shows up a day later. One outlier, such
        as a crash day both took part in, can raise it a lot in a short sample. The tracking error measures the same fit
        in return units rather than as a share.

        For more information, see the following source:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, John Wiley &
          Sons.

        Also known as: coefficient of determination, R2.

        Referenced against:
        - quantstats, r_squared: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2828

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If you select
                period = 'monthly' and set rolling to 36 you obtain the rolling three year R-squared of the
                monthly returns. At least 2. Defaults to None, which uses the daily returns within each period.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: R-squared values.

        Notes:
        - Equals quantstats' `r_squared` on the same returns. Each ticker is paired with the benchmark on the days
        both have a return.
        - The R Squared of `get_market_timing_model` includes its timing term,
        so it is at least this one.
        - Related measures: `get_risk_decomposition`, `get_beta`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "QQQ", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_r_squared()
        ```

        Which returns:

        | Date   |    QQQ |    GLD |
        |:-------|-------:|-------:|
        | 2021   | 0.7625 | 0.0365 |
        | 2022   | 0.9351 | 0.0377 |
        | 2023   | 0.8404 | 0      |
        | 2024   | 0.8917 | 0.0707 |
        | 2025   | 0.9449 | 0.0007 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(period, "Return", within_period=not rolling)
        benchmark_returns = (
            self._get_benchmark_per_ticker(period)
            if rolling
            else self._get_column(period, "Return", within_period=True, benchmark=True)
        )

        if rolling:
            r_squared = performance_model.get_r_squared(
                returns, benchmark_returns, window=rolling
            )
        else:
            r_squared = performance_model.get_r_squared(returns, benchmark_returns)

        return finalize_dataset(
            dataset=r_squared,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_risk_return_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        annualize: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the risk-return ratio of an investment portfolio or asset: its mean return per unit of
        volatility, the Sharpe ratio without the risk free rate.

        The risk-return ratio is the mean return of an asset per unit of its volatility: the Sharpe ratio without the
        risk free rate. It answers how much return each unit of fluctuation bought, before asking whether that return
        beat cash, which makes it a quick first screen of assets in one table. The ratio under this name is defined in
        quantstats (Ran Aroussi) and ffn (Philippe Morissette); it is the reward-to-variability ratio of Sharpe (1966)
        with a zero benchmark.

        The formula for the risk-return ratio is as follows:

        - Risk-Return Ratio = Mean(Returns) / Standard Deviation(Returns)

        Where Returns are the returns of the asset, for example the daily returns within each year, and the standard
        deviation is the sample standard deviation (with $$n - 1$$ in the denominator). With a rolling window, the mean
        and standard deviation run over the last returns of the chosen period instead, such as the last twelve monthly
        returns. The ratio is per return: a ratio of daily returns is much smaller than one of yearly returns, by about
        the square root of the number of returns in a year, and annualizing multiplies it by exactly that square root,
        which assumes the returns are independent of each other.

        A higher ratio means a steadier path to the same return; a ratio near zero means the swings dwarf the average
        return. Compare it with the asset's own history, with other assets over the same dates and frequency, and with
        the Sharpe ratio of the same asset: the gap between the two grows with the level of interest rates.

        Leaving out the risk free rate makes the ratio comparable across currencies and rate environments, as no rate
        has to be chosen, but it overstates the reward of a low-risk asset that earns little more than cash: a money
        market fund shows a very high ratio while adding nothing above the rate an investor gets without risk, which the
        Sharpe ratio corrects by subtracting the risk free rate. With a negative mean return the ratio ranks wrongly, as
        a more volatile asset with the same loss gets a ratio closer to zero than a calm one. The standard deviation
        penalizes gains and losses alike and ignores skewness and fat tails, so a strategy that sells tail risk looks
        better on it than it is. The Sortino ratio replaces the standard deviation with the downside deviation, and the
        information ratio measures the return against a benchmark instead of against zero. The coefficient of variation
        is its inverse, the volatility per unit of mean return.

        For more information, see the following sources:

        - Sharpe, W.F. (1966). "Mutual Fund Performance." Journal of Business, 39(1), 119-138.
        - Sharpe, W.F. (1994). "The Sharpe Ratio." Journal of Portfolio Management, 21(1), 49-58.

        Also known as: return to risk ratio.

        Referenced against:
        - quantstats, smart_sharpe (with get_autocorrelation_penalty): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1000

        Shares similar logic:
        - quantstats, rolling_sharpe: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1030
        - PerformanceAnalytics (R), SharpeRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SharpeRatio.R#L80
        - empyrical, sharpe_ratio: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L652
        - quantstats, sharpe: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L938
        - quantstats, risk_return_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2603
        - ffn, calc_risk_return_ratio: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1592

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If you select
                period = 'monthly' and set rolling to 12 you obtain the rolling 12-month ratio. At least 2. Defaults to None.
            annualize (bool, optional): Whether to annualize the ratio, multiplying it by the square root of the
                observations in a year. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Risk-return ratio values.

        Notes:
        - Equals quantstats' `risk_return_ratio` (not annualized) and, annualized, ffn's
        `calc_risk_return_ratio` on the same returns. Returns without variation give NaN.
        - The ratio is computed from the daily returns within each period (or the period returns over a rolling
        window), per observation; annualizing multiplies it by the square root of the observations in a year
        (252 daily returns, 365 for a ticker that trades on weekends, or 52, 12, 4 or 1 for rolling weekly,
        monthly, quarterly or yearly returns).
        - Related measures: `get_sharpe_ratio`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_risk_return_ratio(annualize=True)
        ```

        Which returns:

        | Date   |    AAPL |    MSFT |      KO |
        |:-------|--------:|--------:|--------:|
        | 2021   |  1.4198 |  2.2294 |  1.0697 |
        | 2022   | -0.6845 | -0.7585 |  0.613  |
        | 2023   |  2.083  |  1.9698 | -0.2722 |
        | 2024   |  1.2937 |  0.7093 |  0.7286 |
        | 2025   |  0.4286 |  0.7212 |  0.921  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(period, "Return", within_period=not rolling)

        # The Sharpe ratio of the returns themselves, without a risk free rate.
        if rolling:
            risk_return_ratio = performance_model.get_sharpe_ratio(
                returns, window=rolling
            )
        else:
            risk_return_ratio = performance_model.get_sharpe_ratio(returns)

        if annualize:
            risk_return_ratio = risk_return_ratio * np.sqrt(
                self._get_ratio_observations_per_year(
                    period, rolling, risk_return_ratio.columns
                ).to_numpy()
            )

        return finalize_dataset(
            dataset=risk_return_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_risk_decomposition(
        self,
        period: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the systematic, specific and total risk of an investment portfolio or asset: its volatility
        split into the part that comes from the market, which diversification cannot remove, and the part that
        is its own.

        The total risk of an asset, the volatility of its excess returns, splits into two parts. The systematic
        risk comes from moving with the market and cannot be diversified away; the specific risk is the asset's
        own and disappears in a diversified portfolio. The split shows which of the two drives an asset's
        volatility.

        The formula for the systematic, specific and total risk is as follows:

        - Systematic Risk = Beta * sigma(Benchmark Excess Return)
        - Specific Risk = sigma(Residual)
        - Total Risk = sqrt(Systematic Risk^2 + Specific Risk^2)
        - Excess Return = Alpha + Beta * Benchmark Excess Return + Residual

        Where $$sigma$$ is the volatility and Beta and the Residuals come from the CAPM regression of the daily
        excess returns on the benchmark's within each period, the last line. With the same degrees of freedom the
        regression splits the variance exactly, so the Total Risk equals the volatility of the excess returns.

        A specific risk that dominates the total means the asset's moves are mostly its own, as a low R-squared
        shows.

        For more information, see the following source:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons, pp. 71-72.

        Also known as: market and idiosyncratic risk, diversifiable and non-diversifiable risk, residual risk.

        Referenced against:
        - PerformanceAnalytics (R), SystematicRisk: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SystematicRisk.R#L36
        - PerformanceAnalytics (R), SpecificRisk: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SpecificRisk.R#L27

        Shares similar logic:
        - PerformanceAnalytics (R), TotalRisk: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/TotalRisk.R#L30

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Systematic Risk, Specific Risk and Total Risk per period, with a Multi Index of
            (ticker, risk) as the columns.

        Notes:
        - The Systematic Risk agrees with PerformanceAnalytics' SystematicRisk on the daily returns of a year. Its
        SpecificRisk divides the squared residuals by n instead of $$n - 1$$, so it is $$sqrt((n - 1) / n)$$ times the
        Toolkit's (0.2% lower for a year of daily returns), and its TotalRisk combines the two.
        - The specific risk here is that of the CAPM regression on the benchmark; the idiosyncratic volatility
        of the risk module uses the residuals of the Fama-French factor model instead.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series, as the risks of
        a portfolio do not add up as a weighted average.
        - The volatilities are sample standard deviations of the daily values scaled to the period (times the
        square root of 252 trading days for a year, 365 calendar days for a ticker that trades on weekends), so
        the yearly figures are annualized.
        - Related measures: `get_r_squared`, `get_beta`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_risk_decomposition().xs("XOM", level=0, axis=1)
        ```

        Which returns:

        |      |   Systematic Risk |   Specific Risk |   Total Risk |
        |:-----|------------------:|----------------:|-------------:|
        | 2021 |            0.1274 |          0.2663 |       0.2952 |
        | 2022 |            0.1293 |          0.3262 |       0.3509 |
        | 2023 |            0.0742 |          0.2395 |       0.2508 |
        | 2024 |            0.0233 |          0.191  |       0.1924 |
        | 2025 |            0.1007 |          0.2113 |       0.2341 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        excess_return = self._get_column(period, "Excess Return", within_period=True)
        benchmark_excess_return = self._get_column(
            period, "Excess Return", within_period=True, benchmark=True
        )
        # The daily returns in a period of each ticker's calendar scale the daily risks to it
        # (a Series, as the returns are a DataFrame).
        days_per_period = (
            pd.Series(
                get_days_per_period(
                    self._get_column("daily", "Return", within_period=False), period
                )
            )
            if period != "daily"
            else pd.Series(1.0, index=excess_return.columns)
        )
        if period != "daily":
            # The risks are those of the days on which both the ticker and the benchmark trade.
            days_per_period = days_per_period.clip(
                upper=get_days_per_period(
                    self._get_column(
                        "daily", "Return", within_period=False, benchmark=True
                    ),
                    period,
                )
            )
        paired = {
            ticker: pair_returns(
                asset=excess_return[ticker], market=benchmark_excess_return
            )
            for ticker in excess_return.columns
        }

        risk_decomposition = {
            ticker: pd.DataFrame.from_dict(
                {
                    sub_period: performance_model.get_risk_decomposition(
                        paired[ticker].loc[sub_period, "asset"],
                        paired[ticker].loc[sub_period, "market"],
                        days_per_period[ticker],
                    )
                    for sub_period in excess_return.index.get_level_values(0).unique()
                },
                orient="index",
            )
            for ticker in excess_return.columns
        }

        risk_decomposition = pd.concat(risk_decomposition, axis=1)

        if excess_return.empty:
            no_returns = pd.Series(dtype=float)
            statistics = performance_model.get_risk_decomposition(
                no_returns, no_returns, 1
            )
            risk_decomposition = empty_statistics(excess_return, statistics.keys())

        return finalize_dataset(
            dataset=risk_decomposition,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_capital_market_line(
        self,
        period: str | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Capital Market Line and Security Market Line of the benchmark and where an investment
        portfolio or asset stands against them (Sharpe, 1964), with the regression $$epsilon$$ of Bacon (2008).

        The Capital Market Line (CML) and the Security Market Line (SML) of Sharpe (1964) describe the return the
        market pays for risk. The Capital Market Line gives the return of a mix of the market portfolio and the
        risk free asset at every level of volatility; the Security Market Line gives the return the CAPM expects at
        every level of Beta. Placing an asset against them shows whether it was rewarded for the risk it took. The
        regression $$epsilon$$ of Bacon (2008) adds the part of the return that the CAPM regression does not predict.

        The formula for the Capital Market Line, the Security Market Line and the regression $$epsilon$$ is as follows:

        - Capital Market Line Slope = mean(Benchmark Excess Return) / std(Benchmark Return)
        - Capital Market Line Return = mean(Risk Free Rate) + Capital Market Line Slope * std(Return)
        - Security Market Line Slope = mean(Benchmark Excess Return)
        - Regression Epsilon = Period Excess Return - Alpha - Beta * Period Benchmark Excess Return

        The first three are per day, from the daily returns within each period. The CML slope is the
        benchmark's Sharpe ratio, the extra return the market paid per unit of volatility; the CML return is
        what a mix of the benchmark and the risk free asset with the asset's volatility earned per day, so an
        asset whose mean daily return lies below it was not rewarded for its total risk. The SML slope is the
        market risk premium per day, the extra return the CAPM gives per unit of Beta. The Regression Epsilon
        is the part of the period's excess return the CAPM regression (Alpha and Beta per day, fitted on the
        daily excess returns) does not predict.

        For more information, see the following sources:

        - Sharpe, W.F. (1964). "Capital Asset Prices: A Theory of Market Equilibrium under Conditions of
        Risk." Journal of Finance, 19(3), 425-442.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons, p. 71.

        Also known as: CML.

        Referenced against:
        - PerformanceAnalytics (R), CAPM.CML.slope: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.utils.R#L6
        - PerformanceAnalytics (R), CAPM.SML.slope: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.utils.R#L152
        - PerformanceAnalytics (R), CAPM.epsilon: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.epsilon.R#L33

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Capital Market Line Slope, Capital Market Line Return, Security Market Line Slope
            and Regression Epsilon per period, with a Multi Index of (ticker, statistic) as the columns. The
            slopes belong to the benchmark and repeat for every ticker, measured over the days it has a return.

        Notes:
        - The Capital Market Line Slope agrees with PerformanceAnalytics' CAPM.CML.slope. PerformanceAnalytics
        reports the reciprocal of the market risk premium as its CAPM.SML.slope (the slope with Beta on the
        vertical axis) and its CAPM.CML multiplies the slope by the asset's mean return instead of its volatility;
        the Toolkit follows Sharpe (1964).
        - The Regression Epsilon agrees with PerformanceAnalytics' CAPM.epsilon with a risk free rate of 0, where it
        uses the annualized returns as the period's. With a risk free rate PerformanceAnalytics adds it to the
        asset's return instead of subtracting it; the Toolkit uses excess returns throughout.
        - The Portfolio of a Portfolio's Toolkit is regressed on its own daily return series, as the market
        timing models do.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_capital_market_line().xs("KO", level=0, axis=1).T
        ```

        Which returns:

        |                            |    2021 |    2022 |    2023 |   2024 |   2025 |
        |:---------------------------|--------:|--------:|--------:|-------:|-------:|
        | Capital Market Line Slope  |  0.1274 | -0.0523 |  0.0983 | 0.0947 | 0.0457 |
        | Capital Market Line Return |  0.0012 | -0.0005 |  0.001  | 0.0009 | 0.0007 |
        | Security Market Line Slope |  0.001  | -0.0008 |  0.0008 | 0.0008 | 0.0006 |
        | Regression Epsilon         | -0.0104 |  0.179  | -0.1686 | 0.0357 | 0.1063 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        returns = self._get_column(period, "Return", within_period=True)
        excess_return = self._get_column(period, "Excess Return", within_period=True)
        benchmark_returns = self._get_column(
            period, "Return", within_period=True, benchmark=True
        )
        benchmark_excess_return = self._get_column(
            period, "Excess Return", within_period=True, benchmark=True
        )

        # The period excess returns compound the daily returns within each period, the same
        # returns the regression uses, so the first period has one as well, less the risk free
        # rate of each ticker's own dates, the benchmark measured against the same rate.
        risk_free_rate = self._risk_free_rate_data[period]
        period_returns = (1 + returns).groupby(level=0).prod(min_count=1) - 1
        period_excess_return = period_returns - risk_free_rate[period_returns.columns]
        benchmark_period_excess_return = (
            self._get_benchmark_per_ticker(period)
            - risk_free_rate[period_returns.columns]
        )

        capital_market_line = {}
        for ticker in returns.columns:
            ticker_results = {}
            paired = pair_returns(
                asset=returns[ticker],
                market=benchmark_returns,
                risk_free=returns[ticker] - excess_return[ticker],
                asset_excess=excess_return[ticker],
                market_excess=benchmark_excess_return,
            )

            for sub_period in returns.index.get_level_values(0).unique():
                ticker_results[sub_period] = performance_model.get_capital_market_line(
                    paired.loc[sub_period, "asset"],
                    paired.loc[sub_period, "market"],
                    paired.loc[sub_period, "risk_free"],
                )
                ticker_results[sub_period]["Regression Epsilon"] = (
                    performance_model.get_regression_epsilon(
                        paired.loc[sub_period, "asset_excess"],
                        paired.loc[sub_period, "market_excess"],
                        period_excess_return[ticker].get(sub_period, np.nan),
                        benchmark_period_excess_return[ticker].get(sub_period, np.nan),
                    )
                )

            capital_market_line[ticker] = pd.DataFrame.from_dict(
                ticker_results, orient="index"
            )

        capital_market_line = pd.concat(capital_market_line, axis=1)

        if returns.empty:
            no_returns = pd.Series(dtype=float)
            statistics = performance_model.get_capital_market_line(
                no_returns, no_returns, no_returns
            )
            capital_market_line = empty_statistics(
                returns, [*statistics.keys(), "Regression Epsilon"]
            )

        return finalize_dataset(
            dataset=capital_market_line,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_kappa_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        order: int = 3,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Kappa Ratio: the excess return an asset earns per unit of the lower partial moment
        of a chosen order, a generalization of the Sortino ratio that weighs large losses more as the
        order rises.

        The Kappa Ratio is a generalization of the Sortino Ratio that penalizes downside risk
        using a higher-order lower partial moment. It divides the excess return over the risk free rate by the
        lower partial moment of a chosen order, and the higher that order, the more large losses weigh against
        small ones. The Sortino Ratio is the special case of the Kappa Ratio with an order of 2.

        The formula for the Kappa Ratio is as follows:

        - Daily Excess Return = Daily Return - Daily Risk Free Rate
        - Daily Risk Free Rate = (1 + Annual Risk Free Rate)^(1 / 252) - 1
        - LPM = mean(max(-Daily Excess Return, 0)^`order`)
        - Kappa Ratio = mean(Daily Excess Return) / LPM^(1 / `order`)

        Where LPM is the Lower Partial Moment, averaged over all days in the period (days with a non-negative
        excess return count as 0), and the order defaults to 3.

        Over a rolling window of returns, the risk free rate is subtracted from each return of the window. The
        formula for a rolling window is as follows:

        - Kappa Ratio = mean(Excess Return) / LPM^(1 / `order`)

        Where the mean and the LPM run over the excess returns of the window. A higher Kappa Ratio means more excess
        return for each unit of downside risk.

        Shares similar logic:
        - PerformanceAnalytics (R), Kappa: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Kappa.R#L52

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Kappa Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            order (int, optional): The order of the lower partial moment used in the denominator.
            Defaults to 3.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Kappa Ratio values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the
        Kappa Ratio per day is then computed from the intraday bars within each day, and with `rolling` it runs over a
        rolling window of daily returns. Without either, a single day holds one return, so the call raises an error.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - The ratio is per period and not annualized. For a ticker that trades on weekends the risk free rate is
        compounded over the calendar days since the previous return, on 365 days a year.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["LLY", "MRK", "ABBV"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_kappa_ratio()
        ```

        Which returns:

        | Date   |    LLY |     MRK |    ABBV |
        |:-------|-------:|--------:|--------:|
        | 2021   | 0.1248 |  0.0092 |  0.0812 |
        | 2022   | 0.0846 |  0.1426 |  0.0552 |
        | 2023   | 0.135  | -0.0038 | -0.0058 |
        | 2024   | 0.0652 | -0.0192 |  0.0298 |
        | 2025   | 0.0513 |  0.0194 |  0.0639 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            period_returns = self._get_column(period, "Return", within_period=False)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )
            kappa_ratio = performance_model.get_kappa_ratio(
                excess_return, order, window=rolling
            )
        else:
            excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )

            kappa_ratio = performance_model.get_kappa_ratio(excess_return, order)

        return finalize_dataset(
            dataset=kappa_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_omega_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        minimum_acceptable_return: float = 0.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Omega Ratio: the probability-weighted gains above a threshold divided by the
        probability-weighted losses below it, a ratio of upside to downside that uses the whole
        distribution of the returns.

        The Omega Ratio of Keating and Shadwick (2002) divides the gains above a minimum acceptable return (MAR) by the
        losses below it, so it captures the full shape of the return distribution rather than only its first two
        moments, as the Sharpe ratio does. It answers whether the upside beyond a threshold the investor chooses
        outweighs the downside below it, for a return stream that need not be normal.

        The formula for the Omega Ratio is as follows:

        - Omega Ratio = sum(i=1..N, max(Return_i - MAR, 0)) / sum(i=1..N, max(MAR - Return_i, 0))

        Where the sums run over the N returns, by default the daily returns within each year (or quarter), so the
        numerator adds the gains above the MAR and the denominator the losses below it. The MAR is a return per
        observation, 0 by default: a MAR for daily returns is a daily return, so an annual hurdle of 5% has to be turned
        into its daily equivalent first. Without any loss below the MAR the ratio is undefined and left empty. Keating
        and Shadwick define it with the cumulative distribution of the returns, the area above the threshold over the
        area below it; with the empirical distribution of a sample that equals these sums.

        An Omega Ratio above 1 means the gains above the MAR outweigh the losses below it, and 1 that they balance. As
        the gains and losses weigh in with their full size, a long right tail raises the ratio and a long left tail
        lowers it, which the Sharpe ratio misses for skewed returns. Compare assets at the same MAR and frequency: the
        ratio falls as the MAR rises, and ranking assets at one MAR can give another order than at another MAR, which is
        why Keating and Shadwick present Omega as a function of the threshold rather than as one number.

        Its weak spot is the sample: the ratio leans on the tails, which a short sample holds few returns of, so a
        single large loss or the lack of one moves it a lot. With a MAR of zero and returns that are mostly positive the
        denominator is small and the ratio can become very large. Kazemi, Schneeweis and Gupta (2004) show that the
        Omega Ratio is the ratio of the price of a call to the price of a put on the returns at the MAR, and that the
        Omega Ratio minus 1 is the Omega-Sharpe ratio, the excess return over the MAR per unit of downside below it,
        which the gain-to-pain ratio measures with a MAR. The upside potential ratio and the $$kappa$$ ratio are close
        relatives built from partial moments.

        For more information, see the following sources:

        - Keating, C. and Shadwick, W.F. (2002). "A Universal Performance Measure." Journal of Performance Measurement,
          6(3), 59-84.
        - Kazemi, H., Schneeweis, T., & Gupta, R. (2004). "Omega as a Performance Measure." Journal of Performance
          Measurement, 8(3), 16-25.

        Shares similar logic:
        - PerformanceAnalytics (R), Omega: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Omega.R#L72
        - empyrical, omega_ratio: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L599
        - quantstats, omega: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1508

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the Omega Ratio within the specified
            period or for the entire period. Thus whether to look at the Omega Ratio within a specific
            year (if period = 'yearly') or look at the entirety of all years. Defaults to True.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the
            Omega Ratio is calculated over a rolling window of this many periods across the full
            return history instead of per `period`. At least 2. Defaults to None.
            minimum_acceptable_return (float, optional): The minimum acceptable return (MAR) used as
            the threshold between gains and losses. Defaults to 0.0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Omega Ratio values.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BLK", "SCHW", "BX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_omega_ratio()
        ```

        Which returns:

        | Date   |    BLK |   SCHW |     BX |
        |:-------|-------:|-------:|-------:|
        | 2021   | 1.2445 | 1.3249 | 1.5958 |
        | 2022   | 0.9275 | 1.0319 | 0.8946 |
        | 2023   | 1.1527 | 0.9621 | 1.379  |
        | 2024   | 1.2728 | 1.094  | 1.211  |
        | 2025   | 1.0727 | 1.287  | 0.9946 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            omega_ratio = performance_model.get_omega_ratio(
                returns, minimum_acceptable_return, window=rolling
            )
        else:
            returns = self._get_column(period, "Return", within_period=within_period)

            omega_ratio = performance_model.get_omega_ratio(
                returns, minimum_acceptable_return
            )

        return finalize_dataset(
            dataset=omega_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            transform=transform,
        )

    def _get_morningstar_risk_adjusted_return(
        self,
        gamma: float,
        period: str,
        within_period: bool,
        rolling: int | None,
    ) -> pd.DataFrame | pd.Series:
        """
        The Morningstar Risk-Adjusted Return of every ticker from its monthly geometric excess
        returns, per period, over the whole range or over a rolling window of months.
        """
        if period not in ("yearly", "quarterly"):
            raise InvalidArgumentError(
                "The Morningstar Risk-Adjusted Return groups monthly returns, so the period "
                "must be yearly or quarterly."
            )

        excess_returns = performance_model.get_geometric_excess_return(
            self._get_column("monthly", "Return", within_period=False),
            self._risk_free_rate_data["monthly"][self._tickers_with_returns],
        )

        if rolling:
            return performance_model.get_morningstar_risk_adjusted_return(
                excess_returns, gamma, window=rolling
            )

        if within_period:
            groups = excess_returns.index.asfreq("Y" if period == "yearly" else "Q")
            return excess_returns.groupby(groups).apply(
                lambda group: performance_model.get_morningstar_risk_adjusted_return(
                    group, gamma
                )
            )

        return performance_model.get_morningstar_risk_adjusted_return(
            excess_returns, gamma
        )

    @handle_errors
    def get_morningstar_risk_adjusted_return(
        self,
        gamma: float = 2.0,
        period: str = "yearly",
        within_period: bool = True,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Morningstar Risk-Adjusted Return (MRAR): the return that penalizes the variation
        of the returns as a risk-averse investor would, the measure Morningstar ranks funds on within
        their category for its star rating.

        The Morningstar Risk-Adjusted Return (MRAR) is the annualized certainty equivalent of the monthly geometric
        excess returns for an investor with risk aversion gamma: the return such an investor would accept with
        certainty instead of the uncertain returns. It equals the annualized geometric mean excess return when
        every month returns the same and falls further below it the more the returns vary, penalizing downside
        variation most. Morningstar uses a gamma of 2 and rates funds on 36, 60 and 120 months (three, five and ten
        years), weighting them 20%, 30% and 50% in the overall rating. For US dollar funds its risk-free rate is the
        three-month Treasury bill (auction average). Morningstar also adjusts for tax-advantaged dividends where
        appropriate, which these total returns don't.

        The formula for the Morningstar Risk-Adjusted Return is as follows:

        - Geometric Excess Return_t = (1 + Monthly Total Return_t) / (1 + Monthly Risk Free Rate_t) - 1
        - MRAR(gamma) = (sum(t=1..T, (1 + Geometric Excess Return_t)^(-gamma)) / T)^(-12 / gamma) - 1

        Where T is the number of months. With a gamma of 0 it is the annualized geometric mean of
        the excess returns, Morningstar Return.

        A higher MRAR means more return is left after the variation of the monthly returns is penalized. Compare it with
        the annualized geometric mean excess return of the same fund, which is the MRAR at a gamma of 0: the gap is the
        cost of the variation, and a fund with the same average return but more volatile months shows a lower MRAR.
        Morningstar ranks funds within their category on it, so a value only means something next to funds measured over
        the same window and risk free rate.

        For more information, see the following:

        - Morningstar (2023). "The Morningstar Rating for Funds." Morningstar Methodology, April 2023.
          https://s25.q4cdn.com/634000362/files/doc_downloads/1/1157231.pdf
        - Morningstar (2009). "MRAR Illustrated."
          https://www.morningstar.com/content/dam/marketing/apac/au/pdfs/Legal/MRARIllustrated_Factsheet.pdf

        Args:
            gamma (float, optional): The risk aversion, 0 or higher. Defaults to 2.0, which
                Morningstar uses for its ratings.
            period (str, optional): The period to group the monthly returns by. Options are: "quarterly",
                "yearly". Defaults to "yearly".
            within_period (bool, optional): Whether to calculate the MRAR of the months within
                each period or of all months in the range. Defaults to True.
            rolling (int, optional): The number of months in a rolling window, e.g. 36 for the
                three year MRAR at every month end. Overrides period and within_period.
                At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit (4 unless set
                otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to
                False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The MRAR per period (rows) and ticker (columns) as decimals, or one
            value per ticker over the whole range with within_period=False.

        Notes:
        - The returns are monthly total returns from the adjusted close, so dividends count.
          Morningstar also deducts sales loads, which an exchange-traded fund does not have.
        - Morningstar uses a three-month Treasury bill as the risk-free rate for US funds,
          which `Toolkit(..., risk_free_rate="13w")` matches; the Toolkit's default is the
          10-year Treasury yield, each converted to a monthly return.
        - A month's risk-free return is the month's average yield, compounded to a month.
        - A period is annualized from the months it has: the first month of the range has no
          return (it has no earlier close), so the first year counts eleven months, which is
          why 2021 in the example is above the funds' calendar-year return.
        - Rolling windows of 36, 60 and 120 months give Morningstar's three, five and ten year ratings, and the
          13-week Treasury bill rate of the Toolkit follows its risk-free rate.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VOO", "QQQ", "SCHD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            risk_free_rate="13w",
        )

        toolkit.performance.get_morningstar_risk_adjusted_return()
        ```

        Which returns:

        | Date   |     VOO |     QQQ |    SCHD |
        |:-------|--------:|--------:|--------:|
        | 2021   |  0.2915 |  0.2733 |  0.2969 |
        | 2022   | -0.235  | -0.3836 | -0.0848 |
        | 2023   |  0.1799 |  0.4301 | -0.0227 |
        | 2024   |  0.1789 |  0.1822 |  0.0479 |
        | 2025   |  0.1198 |  0.1351 | -0.0098 |
        """
        check_rolling(rolling, self._historical_data, "monthly")
        mrar = self._get_morningstar_risk_adjusted_return(
            gamma, period, within_period, rolling
        )

        return finalize_dataset(
            dataset=mrar,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            transform=transform,
        )

    @handle_errors
    def get_morningstar_risk(
        self,
        gamma: float = 2.0,
        period: str = "yearly",
        within_period: bool = True,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate Morningstar Risk, the return a risk-averse investor would give up to remove
        the variation of the returns: Morningstar Return (the annualized geometric mean excess
        return) minus the Morningstar Risk-Adjusted Return.

        Morningstar Risk measures how much return the variation of a fund's returns costs a risk-averse investor: the
        gap between Morningstar Return, the annualized geometric mean excess return, and the Morningstar Risk-Adjusted
        Return. It is the risk half of Morningstar's star rating, which ranks funds within their category on the
        risk-adjusted return, and Morningstar labels funds from Low to High on it within their category, over 36, 60 and
        120 months.

        The formula for Morningstar Risk is as follows:

        - Morningstar Risk = MRAR(0) - MRAR(gamma)

        Where MRAR is the Morningstar Risk-Adjusted Return of the monthly geometric excess returns, each month's total
        return relative to the risk free return of that month, $$(1 + Return) / (1 + Risk Free Rate) - 1$$, and $$gamma$$
        the risk aversion, 2 by default as Morningstar uses. MRAR(0) is Morningstar Return, the annualized geometric mean
        of those excess returns, and $$MRAR(gamma)$$ their annualized certainty equivalent for an investor with that risk
        aversion. Both use the same months: those of each year (or quarter), of the whole range, or of a rolling window of
        months such as 36 for the three year figure.

        Morningstar Risk is an annualized return, so 0.02 means the variation of the returns costs the investor 2% a
        year. It is zero for returns that never vary and grows with their variation, most with variation on the
        downside: raising each month's return to the power minus gamma weighs a bad month more than a good month of the
        same size, so two funds with the same volatility can differ in Morningstar Risk when one of them has the larger
        losses. The higher the gamma, the more the downside counts. Compare it with funds of the same category over the
        same months, as Morningstar does, and with the volatility of the same fund, which weighs gains and losses alike.

        The measure rests on monthly returns, so a year gives only twelve observations and a single bad month moves the
        figure a lot; the three, five and ten year windows Morningstar uses are steadier. It looks at the variation of
        the returns, not at their drawdowns or their timing, so a fund that loses slowly over many months can show less
        risk than one with a single sharp drop of the same total. Morningstar adjusts for loads and for tax-advantaged
        dividends where appropriate, which these total returns of the prices do not, so the figures differ from the ones
        Morningstar publishes for a fund.

        For more information, see the following sources:

        - Morningstar (2023). "The Morningstar Rating for Funds." Morningstar Methodology, April 2023.
          https://s25.q4cdn.com/634000362/files/doc_downloads/1/1157231.pdf
        - Morningstar (2009). "MRAR Illustrated."
          https://www.morningstar.com/content/dam/marketing/apac/au/pdfs/Legal/MRARIllustrated_Factsheet.pdf

        Args:
            gamma (float, optional): The risk aversion, 0 or higher. Defaults to 2.0, which
                Morningstar uses for its ratings.
            period (str, optional): The period to group the monthly returns by. Options are: "quarterly",
                "yearly". Defaults to "yearly".
            within_period (bool, optional): Whether to calculate the risk of the months within
                each period or of all months in the range. Defaults to True.
            rolling (int, optional): The number of months in a rolling window, e.g. 36 for the
                three year figure at every month end. Overrides period and within_period.
                At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the rounding of the Toolkit (4 unless set
                otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to
                False.
            lag (int | list[int], optional): The lag to use for the growth calculation.
                Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Morningstar Risk per period (rows) and ticker (columns) as decimals,
            or one value per ticker over the whole range with within_period=False.

        Notes:
        - The returns and the risk-free rate are those of `get_morningstar_risk_adjusted_return`;
          `Toolkit(..., risk_free_rate="13w")` matches Morningstar's three-month Treasury bill.
        - The 36, 60 and 120 month ratings are rolling windows of 36, 60 and 120.
        - Related measures: `get_morningstar_risk_adjusted_return`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["VOO", "QQQ", "SCHD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            risk_free_rate="13w",
        )

        toolkit.performance.get_morningstar_risk()
        ```

        Which returns:

        | Date   |    VOO |    QQQ |   SCHD |
        |:-------|-------:|-------:|-------:|
        | 2021   | 0.0137 | 0.0187 | 0.0198 |
        | 2022   | 0.0375 | 0.0449 | 0.0338 |
        | 2023   | 0.023  | 0.0444 | 0.0183 |
        | 2024   | 0.0122 | 0.0147 | 0.0162 |
        | 2025   | 0.0125 | 0.0256 | 0.0126 |
        """
        check_rolling(rolling, self._historical_data, "monthly")
        morningstar_return = self._get_morningstar_risk_adjusted_return(
            0, period, within_period, rolling
        )
        mrar = self._get_morningstar_risk_adjusted_return(
            gamma, period, within_period, rolling
        )

        return finalize_dataset(
            dataset=morningstar_return - mrar,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_gain_to_pain_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        minimum_acceptable_return: float = 0.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Gain-to-Pain Ratio: the sum of the returns divided by the sum of the absolute
        losses, how much an asset gained for the losses it went through.

        The Gain-to-Pain Ratio, popularized by Jack Schwager in Hedge Fund Market Wizards (2012), divides the sum of all
        returns by the sum of the absolute value of all losses: the net return earned for each unit of loss endured on
        the way. It answers whether a return history paid for the losses an investor had to sit through, in one number
        that does not assume any distribution of the returns.

        The formula for the Gain-to-Pain Ratio is as follows:

        - Gain to Pain Ratio = sum(i=1..N, Return_i) / sum(i=1..N, abs(min(Return_i, 0)))

        Where the sums run over the N returns, by default the daily returns within each year (or quarter), or the period
        returns of the whole range or of a rolling window. Schwager computes it from monthly returns; the ratio of daily
        returns is a different and usually lower figure, as daily returns hold more and smaller losses that partly
        cancel within a month, so compare ratios only at the same frequency. Without any loss the ratio is undefined and
        left empty.

        A higher ratio means more return for the losses endured on the way, a ratio of 1 that the net return equals the
        sum of the losses, and a negative one that the losses outweighed the gains. Since the losses enter with their
        size and not squared, it penalizes many small losses as much as one large loss of the same total, which makes it
        read differently from the Sortino ratio and from drawdown measures such as the Calmar ratio, where one deep loss
        dominates. It ignores the order of the returns: the same losses spread out or in a row give the same ratio,
        while the drawdown an investor lives through is very different.

        The Omega-Sharpe Ratio of Kazemi, Schneeweis and Gupta (2004) is the sum of all returns in excess of a minimum
        acceptable return (MAR) per unit of the shortfalls below it: the net return earned above the MAR for each unit
        of return missed. It equals the Omega Ratio minus 1.

        The formula for the Omega-Sharpe Ratio is as follows:

        - Omega Sharpe Ratio = sum(i=1..N, Return_i - MAR) / sum(i=1..N, max(MAR - Return_i, 0))

        Where MAR is the minimum acceptable return per return, so with daily returns a daily figure; with a MAR of 0 it
        is the Gain-to-Pain Ratio. A higher MAR turns more returns into shortfalls and lowers the ratio. The Omega Ratio
        divides the gains above the MAR by the losses below it instead of the net return, and the d ratio weighs the
        losses and gains by how often they occur.

        For more information, see the following sources:

        - Schwager, J.D. (2012). "Hedge Fund Market Wizards: How Winning Traders Win." John Wiley & Sons.
        - Omega-Sharpe Ratio: Kazemi, H., Schneeweis, T., & Gupta, R. (2004). "Omega as a Performance Measure."
          Journal of Performance Measurement, 8(3), 16-25.

        Also known as: GPR, Schwager's gain to pain ratio.

        Referenced against:
        - PerformanceAnalytics (R), OmegaSharpeRatio (Omega-Sharpe Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/OmegaSharpeRatio.R#L37
        - quantstats, gain_to_pain_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1584

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the Gain-to-Pain Ratio within the
            specified period or for the entire period. Thus whether to look at the Gain-to-Pain Ratio
            within a specific year (if period = 'yearly') or look at the entirety of all years.
            Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Gain-to-Pain Ratio is calculated over a rolling window of this many periods across the full
                return history instead of per `period`. At least 2. Defaults to None.
            minimum_acceptable_return (float, optional): The minimum acceptable return (MAR) per
            daily return (per period return with within_period=False), which turns the ratio into
            the Omega-Sharpe ratio. Defaults to 0.0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Gain-to-Pain Ratio values.

        Notes:
        - Equals quantstats' `gain_to_pain_ratio` and, with a minimum acceptable return, PerformanceAnalytics'
        OmegaSharpeRatio on the same returns.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns.
        - Related measures: `get_omega_ratio`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["GCUSD", "SIUSD", "HGUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_gain_to_pain_ratio()
        ```

        Which returns:

        |      |   GCUSD |   SIUSD |   HGUSD |
        |:-----|--------:|--------:|--------:|
        | 2021 | -0.0615 | -0.0657 |  0.1808 |
        | 2022 |  0.0116 |  0.0414 | -0.0673 |
        | 2023 |  0.1846 |  0.0235 |  0.0328 |
        | 2024 |  0.3108 |  0.1404 |  0.0442 |
        | 2025 |  0.5154 |  0.5698 |  0.2597 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(
            period, "Return", within_period=within_period and not rolling
        )

        gain_to_pain_ratio = performance_model.get_gain_to_pain_ratio(
            returns, minimum_acceptable_return, window=rolling
        )

        return finalize_dataset(
            dataset=gain_to_pain_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_d_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the d ratio of an investment portfolio or asset's returns, the size of its losses
        relative to its gains, each weighted by how often they occur.

        The d ratio of Bacon (2008) compares the losses of an asset with its gains, each weighted by how often it
        occurs: the total size of the losses times their number, over the total size of the gains times their number. It
        answers whether the downside of a return history weighs more than its upside, counting both how large and how
        frequent the losses are.

        The formula for the d ratio is as follows:

        - d Ratio = n_d * sum(i=1..N, abs(min(Return_i, 0))) / (n_u * sum(i=1..N, max(Return_i, 0)))

        Where the sums run over the N daily returns within the period (or the period returns of the whole range or of a
        rolling window), $$n_d$$ is the number of negative and $$n_u$$ the number of positive returns. Returns of exactly
        zero count as neither. Without any gain the ratio is undefined and left empty.

        It is the inverse of the gain-loss ratio of Bernardo and Ledoit (2000), the sum of the gains over the sum of the
        losses, weighted by the frequencies of the losses and gains. Lower is better: 0 means there was no loss at all,
        a value of 1 that the frequency-weighted losses balance the gains, and a value above 1 that the losses weigh
        more than the gains. Because the counts multiply the sums, frequent losses are punished twice: a strategy that
        loses often but little, and gains rarely but a lot, gets a high d ratio even when its total return is positive,
        which is the profile of a trend follower. One that gains often and loses rarely, as an option seller does until
        the crash, gets a low one; the d ratio rewards a high hit rate, which the win rate measures on its own.

        The ratio ignores the order of the returns and their compounding, and with daily returns within a year the
        counts run in the hundreds, so a small shift in the share of up days moves it more than a large single loss
        does. It has no unit and does not annualize, so compare it only across assets at the same frequency over the
        same dates. The Omega Ratio at a threshold of zero is the gain-loss ratio without the frequency weights, and the
        gain-to-pain ratio puts the net return over the losses instead.

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, John Wiley &
          Sons, p. 95.
        - Bernardo, A.E. and Ledoit, O. (2000). "Gain, Loss, and Asset Pricing." Journal of Political Economy, 108(1),
          144-172.
          https://doi.org/10.1086/262114

        Referenced against:
        - PerformanceAnalytics (R), DRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/DRatio.R#L38

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the ratio from the daily returns
            within each period or from the period returns of the entirety of all periods, one value
            per ticker. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the d
                Ratio is calculated over a rolling window of this many periods across the full return history
                instead of per `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: d ratio values, or with within_period=False a Series with one value per ticker.

        Notes:
        - Equals PerformanceAnalytics' DRatio on the same returns. Without a positive return the ratio is NaN,
        where PerformanceAnalytics reports infinity.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["KO", "PEP", "MDLZ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_d_ratio()
        ```

        Which returns:

        | Date   |     KO |    PEP |   MDLZ |
        |:-------|-------:|-------:|-------:|
        | 2021   | 0.6675 | 0.5798 | 0.6805 |
        | 2022   | 0.7072 | 0.8231 | 0.8447 |
        | 2023   | 0.9899 | 1.0095 | 0.7533 |
        | 2024   | 0.7724 | 1.1237 | 1.3704 |
        | 2025   | 0.8631 | 1.0868 | 1.038  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(
            period, "Return", within_period=within_period and not rolling
        )

        d_ratio = performance_model.get_d_ratio(returns, window=rolling)

        return finalize_dataset(
            dataset=d_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_prospect_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        minimum_acceptable_return: float = 0.0,
        loss_aversion: float = 2.25,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Prospect Ratio of an investment portfolio or asset's returns, a Sortino-type
        ratio in which losses weigh more heavily than gains, following the loss aversion of prospect
        theory: people feel a loss about 2.25 times as strongly as a gain of the same size.

        The Prospect Ratio of Watanabe (2006) is a Sortino-type ratio in which losses weigh more heavily than
        gains. It follows the loss aversion of prospect theory, in which people feel a loss about 2.25 times as
        strongly as a gain of the same size (Tversky and Kahneman, 1992).

        The formula for the Prospect Ratio is as follows:

        - Prospect Ratio = (sum(i=1..N, max(Return_i, 0) + lambda * min(Return_i, 0)) / N - MAR) / Downside Deviation
        - Downside Deviation = sqrt(sum(i=1..N, min(Return_i - MAR, 0)^2) / N)

        Where N is the number of daily returns within the period, MAR the minimum acceptable return
        per day and $$lambda$$ the loss aversion (2.25, Tversky and Kahneman, 1992). A higher Prospect Ratio means a
        better return for the downside risk once the losses weigh as heavily as a loss-averse investor feels them.

        For more information, see the following sources:

        - Watanabe, Y. (2006). "Is Sharpe Ratio Still Effective?" Journal of Performance Measurement,
        11(1), 55-66.
        - Tversky, A., & Kahneman, D. (1992). "Advances in Prospect Theory: Cumulative Representation
        of Uncertainty." Journal of Risk and Uncertainty, 5(4), 297-323.
        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution."
        2nd edition, John Wiley & Sons, p. 100.

        Referenced against:
        - PerformanceAnalytics (R), ProspectRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/ProspectRatio.R#L32

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the ratio from the daily returns
            within each period or from the period returns of the entirety of all periods, one value
            per ticker. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Prospect Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            minimum_acceptable_return (float, optional): The minimum acceptable return (MAR) per daily
            return (per period return with within_period=False). Defaults to 0.0.
            loss_aversion (float, optional): The weight λ of the losses relative to the gains.
            Defaults to 2.25.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Prospect Ratio values, or with within_period=False a Series with one value per ticker.

        Notes:
        - Equals PerformanceAnalytics' ProspectRatio for a MAR of 0 (the default). For another MAR the
        PerformanceAnalytics function subtracts MAR / N instead of the MAR from the average return, unlike the
        formula in its documentation and in Bacon (2008), which the Toolkit follows.
        - Without a return below the MAR the downside deviation is 0 and the ratio is undefined (NaN).
        - Like the Sortino ratio it is a per-observation ratio, not annualized.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["JPM", "BAC", "WFC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_prospect_ratio()
        ```

        Which returns:

        | Date   |     JPM |     BAC |     WFC |
        |:-------|--------:|--------:|--------:|
        | 2021   | -0.5512 | -0.4938 | -0.475  |
        | 2022   | -0.7413 | -0.7963 | -0.715  |
        | 2023   | -0.4453 | -0.6298 | -0.5457 |
        | 2024   | -0.3686 | -0.5124 | -0.4513 |
        | 2025   | -0.4087 | -0.4111 | -0.4329 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        returns = self._get_column(
            period, "Return", within_period=within_period and not rolling
        )

        prospect_ratio = performance_model.get_prospect_ratio(
            returns, minimum_acceptable_return, loss_aversion, window=rolling
        )

        return finalize_dataset(
            dataset=prospect_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_omega_excess_return(
        self,
        period: str | None = None,
        minimum_acceptable_return: float = 0.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Omega Excess Return of an investment portfolio or asset, its return minus a
        charge for its downside risk, priced at the downside risk of the benchmark.

        The Omega Excess Return of Bacon (2008) is the return of an asset minus a charge for its downside risk, where
        the charge is priced at the downside risk of the benchmark. It answers what an asset earned once its downside
        risk is paid for at the rate the market charges for downside risk, in the same unit as the return itself.

        The formula for the Omega Excess Return is as follows:

        - Omega Excess Return = Return - 3 * beta_S * sigma_DB^2
        - beta_S = sigma_D / sigma_DB

        Where Return is the return of the period, $$sigma_D$$ and $$sigma_DB$$ are the downside deviations of the daily
        returns of the asset and of the benchmark within the period below the minimum acceptable return (0 by default, a
        daily return), scaled to the period, and $$beta_S$$ is the style beta, the downside risk of the asset relative to
        that of the benchmark. Together the two lines give $$Return - 3 * sigma_D * sigma_DB$$. The factor 3 is Bacon's,
        and
        it makes the charge the price of downside variance that the benchmark sets, times the amount of it the asset
        carries.

        A higher Omega Excess Return is better; it falls below the return as soon as the asset has any downside risk and
        the benchmark has some too. An asset with twice the downside deviation of the benchmark pays twice the charge of
        an asset with the same downside deviation as the benchmark. In a calm year with a low downside deviation of the
        benchmark the charge is small for every asset, in a turbulent one it is large, so the gap between the return and
        the Omega Excess Return grows in years of stress. Compare assets against the same benchmark and period.

        The charge depends on the benchmark through its downside deviation, so a benchmark that barely fell in the
        period makes every asset look cheap in downside risk. The downside deviation counts only returns below the
        threshold, so in a year with few down days it rests on few returns. Being a return, the Omega Excess Return
        mixes performance and risk in one figure, unlike the Sortino ratio, which divides by the downside deviation, or
        the Omega Ratio, which compares the gains above a threshold with the losses below it; the downside deviation
        itself is in the risk module.

        For more information, see the following source:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, John Wiley &
          Sons, p. 103.

        Referenced against:
        - PerformanceAnalytics (R), OmegaExcessReturn: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/OmegaExcessReturn.R#L36

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            minimum_acceptable_return (float, optional): The minimum acceptable return (MAR) per daily
            return that the downside deviations are measured below. Defaults to 0.0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Omega Excess Return values.

        Notes:
        - PerformanceAnalytics' OmegaExcessReturn uses the annualized return and downside deviations over the
        whole sample; the Toolkit uses those of each period, with the same formula.
        - The downside deviations are scaled to the period with $$sqrt(252)$$ for a year, $$sqrt(365)$$ for a ticker
        that trades on weekends.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["XOM", "CVX", "COP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_omega_excess_return()
        ```

        Which returns:

        | Date   |     XOM |     CVX |     COP |
        |:-------|--------:|--------:|--------:|
        | 2022   |  0.7502 |  0.468  |  0.5681 |
        | 2023   | -0.1068 | -0.18   | -0.0297 |
        | 2024   |  0.0781 | -0.024  | -0.1638 |
        | 2025   |  0.0928 |  0.0292 | -0.1214 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        omega_excess_return = performance_model.get_omega_excess_return(
            self._get_column(period, "Return", within_period=False),
            self._get_downside_deviation(period, "Return", minimum_acceptable_return),
            self._get_downside_deviation(
                period, "Return", minimum_acceptable_return, benchmark=True
            ),
        )

        return finalize_dataset(
            dataset=omega_excess_return,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_kelly_criterion(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        method: Literal["discrete", "continuous"] = "discrete",
        fraction: float = 1.0,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Kelly Criterion, the share of capital to put at risk that maximizes the
        expected logarithmic growth of wealth, from the returns of an investment portfolio or
        asset.

        The Kelly Criterion is the share of capital to put at risk that maximizes the expected logarithmic growth of
        wealth: betting more adds risk without adding growth. It comes in two forms. The discrete form is Kelly's
        (1956) bet: a probability of winning and a ratio of the average win to the average loss, calculated from
        the returns. The continuous form is Thorp's (2006) for returns that are close to normally distributed: the
        average excess return over the risk free rate divided by the variance of the excess returns. Investors
        rarely bet the full Kelly amount, whose wealth swings widely, and use a fractional Kelly such as half Kelly
        instead.

        The formulas for the discrete and the continuous Kelly criterion are as follows:

        - Kelly = Win Rate - (1 - Win Rate) / Payoff Ratio
        - Kelly = mean(Excess Return) / var(Excess Return)
        - Win Rate = N_Pos / (N_Pos + N_Neg)
        - Payoff Ratio = Average Positive Return / abs(Average Negative Return)

        Where the first line is the discrete Kelly criterion and the second the continuous one. $$N_Pos$$ is the number
        of positive and $$N_Neg$$ the number of negative returns, so the Win Rate counts the non-zero returns.

        A value of 0.25 means putting a quarter of the capital at risk, a value above 1 means
        borrowing to invest and a negative value means the history shows a negative edge.

        For more information, see the following sources:

        - Kelly, J.L. (1956). "A New Interpretation of Information Rate." Bell System
        Technical Journal, 35(4), 917-926.
        - Thorp, E.O. (2006). "The Kelly Criterion in Blackjack, Sports Betting, and the
        Stock Market." Handbook of Asset and Liability Management, Volume 1, 385-428.
        - MacLean, L.C., Thorp, E.O. & Ziemba, W.T. (2011). "The Kelly Capital Growth
        Investment Criterion." World Scientific.

        Shares similar logic:
        - quantstats, kelly_criterion (discrete): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2786
        - PerformanceAnalytics (R), KellyRatio (continuous): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/KellyRatio.R#L39
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the Kelly Criterion from the daily
                returns within each period (e.g. each year if period = 'yearly') or from the returns
                of the periods themselves over the whole history. Defaults to True.
            rolling (int, optional): The rolling window size to use for the calculation. If set, the
                Kelly Criterion is calculated over a rolling window of this many periods across the
                full return history instead of per `period`. At least 2. Defaults to None.
            method (str, optional): The Kelly Criterion. Options are: "discrete" (Kelly's bet from the win
                rate and payoff ratio), "continuous" (average excess return over its variance). Defaults to
                "discrete".
            fraction (float, optional): The share of the full Kelly bet, e.g. 0.5 for half Kelly.
                Defaults to 1.0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Kelly Criterion values.

        Notes:
        - A zero return counts as neither a win nor a loss. The discrete form is NaN without wins
        or without losses, the continuous form without variance.
        - The continuous form does not depend on the return frequency, since the average and the
        variance of the excess returns scale alike.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series, as a weighted
        average of each asset's Kelly Criterion is not the Kelly Criterion of the portfolio.
        - The fractional Kelly, such as half Kelly, is set with `fraction`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_kelly_criterion()
        ```

        Which returns:

        |      |    AAPL |    MSFT |      KO |
        |:-----|--------:|--------:|--------:|
        | 2021 |  0.1112 |  0.165  |  0.0913 |
        | 2022 | -0.0559 | -0.061  |  0.0559 |
        | 2023 |  0.1637 |  0.154  | -0.0245 |
        | 2024 |  0.1135 |  0.0601 |  0.0606 |
        | 2025 |  0.0434 |  0.0697 |  0.0716 |
        """
        check_option("method", method, ("discrete", "continuous"))

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)

            if method == "continuous":
                returns = performance_model.get_excess_return(
                    returns, self._risk_free_rate_data[period][returns.columns]
                )

            kelly_criterion = performance_model.get_kelly_criterion(
                returns, method, fraction, window=rolling
            )
        else:
            column = "Excess Return" if method == "continuous" else "Return"

            if method == "continuous" and not within_period:
                returns = performance_model.get_excess_return(
                    self._get_column(period, "Return", within_period=False),
                    self._risk_free_rate_data[period][self._tickers_with_returns],
                )
            else:
                returns = self._get_column(period, column, within_period=within_period)

            kelly_criterion = performance_model.get_kelly_criterion(
                returns, method, fraction
            )

        return finalize_dataset(
            dataset=kelly_criterion,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            transform=transform,
        )

    @handle_errors
    def get_return_statistics(
        self,
        period: str | None = None,
        within_period: bool = False,
        confidence_level: float = 0.95,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the statistics traders report about the returns of an investment portfolio or
        asset: how often it wins, how large its wins and losses are, how long its winning and
        losing streaks run, how its gains relate to its drawdown and tails, its best and worst
        returns and outliers, and how precisely its mean return is known.

        Return statistics describe a return history the way traders report it: how often it wins, how large its
        wins and losses are, how long its winning and losing streaks run, how its gains relate to its drawdown and
        tails, its best and worst returns and outliers, and how precisely its mean return is known. They show what
        a single risk-adjusted ratio hides, such as whether a strategy earns through many small wins or a few
        large ones. These statistics are absolute: a win is a positive return, unlike the Win Rate against the
        benchmark, which counts the days an asset beats its benchmark.

        The formulas for the wins and losses are as follows:

        - Average Win = sum(i=1..n, max(Return_i, 0)) / N_Pos
        - Average Loss = sum(i=1..n, min(Return_i, 0)) / N_Neg
        - Profit Factor = sum(i=1..n, max(Return_i, 0)) / abs(sum(i=1..n, min(Return_i, 0)))
        - Expectancy = Win Rate * Average Win + (1 - Win Rate) * Average Loss
        - Profit Ratio = (Average Win / N_Pos) / (abs(Average Loss) / N_Neg)
        - Risk of Ruin = ((1 - Win Rate) / (1 + Win Rate))^n

        Where n is the number of returns, $$N_Pos$$ the number of positive and $$N_Neg$$ the number of negative returns.
        The Win Rate is $$N_Pos$$ as a share of the returns that are not zero, $$N_Pos + N_Neg$$, and the Exposure is that
        number as a share of n. The Payoff Ratio is the Average Win over the absolute Average Loss, the CPC Index the
        Profit Factor times the Win Rate times the Payoff Ratio and the Common Sense Ratio the Profit Factor times the
        Tail Ratio, the absolute 95th percentile of the returns over the absolute 5th percentile. The Outlier Win Ratio is
        the 99th percentile over the Average Win and the Outlier Loss Ratio the 1st percentile over the Average Loss. The
        Best and Worst Return are the highest and the lowest return, and the Max Consecutive Wins (Losses) is the longest
        run of positive (negative) returns.

        The formulas for the annualized return and the confidence limits of the mean return are as follows:

        - Annualized Return = prod(i=1..n, 1 + Return_i)^(P / n) - 1
        - Standard Error = std(Return) / sqrt(n)
        - Lower Confidence Limit = Mean Return - t(1 - (1 - c) / 2, n - 1) * Standard Error
        - Upper Confidence Limit = Mean Return + t(1 - (1 - c) / 2, n - 1) * Standard Error

        Where P is the number of returns in a year (252 daily returns, 365 for a ticker that trades on weekends such as a
        cryptocurrency, or 52, 12, 4 or 1 for weekly, monthly, quarterly or yearly returns), the Mean Return the average
        return, c the confidence level and t the quantile of Student's t distribution. The confidence limits show how far
        the true mean return can lie from the measured one: when they straddle 0, the history does not tell a positive
        mean return from luck. The Risk Adjusted Return is the Annualized Return over the Exposure, and the Recovery
        Factor is the cumulative return over the absolute Maximum Drawdown, with the returns compounded and the sign of
        the cumulative return kept, so a history that lost money does not appear to recover.

        The Expectancy and the Payoff Ratio follow Tharp (2006). The Common Sense Ratio, the CPC Index, the
        Profit Ratio, the Outlier Win and Loss Ratios, the Risk of Ruin, the Exposure and the Risk-Adjusted
        Return are defined in quantstats (Ran Aroussi) and are applied here to the returns of each ticker and
        period.

        For more information, see the following source:

        - Tharp, V.K. (2006). "Trade Your Way to Financial Freedom." 2nd ed., McGraw-Hill.

        Referenced against:
        - quantstats, avg_return (Expectancy): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L640
        - quantstats, best: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L362
        - quantstats, worst: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L395
        - quantstats, exposure: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L514
        - quantstats, cpc_index: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2417
        - quantstats, profit_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2312
        - quantstats, outlier_win_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2484
        - quantstats, outlier_loss_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2523
        - quantstats, risk_of_ruin: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1968
        - PerformanceAnalytics (R), mean.stderr: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/mean.utils.R#L137
        - PerformanceAnalytics (R), mean.LCL: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/mean.utils.R#L169
        - PerformanceAnalytics (R), mean.UCL: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/mean.utils.R#L208

        Shares similar logic:
        - quantstats, win_rate: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L564
        - quantstats, payoff_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2242
        - quantstats, profit_factor: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2370
        - quantstats, consecutive_wins: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L428
        - quantstats, consecutive_losses: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L471
        - quantstats, recovery_factor: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2562
        - quantstats, common_sense_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2451
        - quantstats, rar: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1698
        - ffn, PerformanceStats (best_day to worst_year): https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L123

        Args:
            period (str, optional): The period of the returns over the whole history, or with within_period=True the
                period the daily returns are grouped by. Options are: "daily", "weekly", "monthly", "quarterly", "yearly",
                "all" (one value over the whole date range). Defaults to "daily", or with within_period=True to
                "quarterly" if the Toolkit is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the statistics from the daily returns
                within each period (e.g. each year if period = 'yearly') instead of from the returns of
                `period` over the whole history. Defaults to False.
            confidence_level (float, optional): The confidence level of the Lower and Upper Confidence
                Limits of the mean return. Defaults to 0.95.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Over the whole history, the statistics as the index and the tickers as the
            columns. Within periods, the periods as the index and (statistic, ticker) as the columns.

        Notes:
        - A zero return is neither a win nor a loss: it is left out of the Win Rate and ends a
        streak. Each ticker is measured over its own returns.
        - The Expectancy agrees with quantstats' `avg_return` (the mean of the non-zero returns), Best and Worst
        Return its best and worst (and ffn's best and worst day, month or year with the matching period),
        and the CPC Index, Outlier Win and Loss Ratios, Risk of Ruin and the Standard Error and Confidence
        Limits agree with quantstats' `cpc_index`, `outlier_win_ratio`, `outlier_loss_ratio` and `risk_of_ruin` and
        PerformanceAnalytics' mean.stderr, mean.LCL and mean.UCL. quantstats counts a zero return as a win in
        its Profit Ratio and Outlier Win Ratio, the Toolkit as neither win nor loss, so those two differ when a
        return is exactly 0. quantstats rounds the Exposure up to two decimals, the Toolkit does not, so its
        Risk-Adjusted Return (quantstats' rar, the annualized return over the Exposure) differs by that rounding.
        - The Risk of Ruin raises a ratio below 1 to the number of returns, so over a long daily history it is
        practically 0; it is meant for a series of trades or a short history.
        - A statistic without the returns it needs, such as the Profit Factor or the Payoff Ratio
        without losses, is NaN, as for the Omega Ratio.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series, as a weighted
        average of streak lengths or payoff ratios is not the statistic of the portfolio.
        - Related measures: `get_win_rate`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_return_statistics()
        ```

        Which returns:

        |                        |    AAPL |    MSFT |      KO |
        |:-----------------------|--------:|--------:|--------:|
        | Win Rate               |  0.5316 |  0.5243 |  0.5326 |
        | Average Win            |  0.0125 |  0.012  |  0.0073 |
        | Average Loss           | -0.0126 | -0.0115 | -0.0075 |
        | Payoff Ratio           |  0.9962 |  1.0395 |  0.9771 |
        | Profit Factor          |  1.1306 |  1.1459 |  1.1133 |
        | Expectancy             |  0.0008 |  0.0008 |  0.0004 |
        | Max Consecutive Wins   | 11      |  9      |  9      |
        | Max Consecutive Losses |  8      |  8      |  7      |
        | Recovery Factor        |  3.4713 |  3.5406 |  3.1268 |
        | Common Sense Ratio     |  1.0544 |  1.0959 |  1.1902 |
        | Best Return            |  0.1533 |  0.1013 |  0.0473 |
        | Worst Return           | -0.0925 | -0.0772 | -0.0696 |
        | Exposure               |  0.9976 |  0.9992 |  0.9912 |
        | CPC Index              |  0.5987 |  0.6245 |  0.5793 |
        | Profit Ratio           |  0.8779 |  0.943  |  0.8575 |
        | Outlier Win Ratio      |  3.4485 |  3.4075 |  3.5048 |
        | Outlier Loss Ratio     |  3.3735 |  3.478  |  3.4129 |
        | Risk of Ruin           |  0      |  0      |  0      |
        | Risk-Adjusted Return   |  0.1676 |  0.1839 |  0.0915 |
        | Mean Return            |  0.0008 |  0.0008 |  0.0004 |
        | Standard Error         |  0.0005 |  0.0005 |  0.0003 |
        | Lower Confidence Limit | -0.0002 | -0.0001 | -0.0002 |
        | Upper Confidence Limit |  0.0017 |  0.0017 |  0.0009 |
        """
        if not period:
            # Within periods the daily returns of each year (or quarter) are measured.
            period = (
                ("quarterly" if self._quarterly else "yearly")
                if within_period
                else "daily"
            )

        returns = self._get_column(period, "Return", within_period=within_period)

        # Without returns every statistic is undefined (and the Risk of Ruin would read 1).
        if returns.dropna(how="all").empty:
            logger.warning(
                "There are no %s returns between %s and %s, so the return statistics are empty.",  # noqa: E501
                period,
                self._start_date,
                self._end_date,
            )
            return performance_model.get_return_statistics_table(
                returns.iloc[:0],
                periods_per_year=np.nan,
                confidence_level=confidence_level,
            ).iloc[:0]

        # The returns in a year: the daily returns within each period, or the returns of
        # `period` over the whole history (the daily returns of each ticker's own calendar).
        periods_per_year = self._get_ratio_observations_per_year(
            period, rolling=None if within_period else 1, columns=returns.columns
        )

        return_statistics = performance_model.get_return_statistics_table(
            returns,
            periods_per_year=periods_per_year,
            confidence_level=confidence_level,
        )

        rounding = rounding if rounding is not None else self._rounding

        # A Toolkit without rounding (rounding=None) keeps the full precision.
        return (
            return_statistics.round(rounding)
            if rounding is not None
            else return_statistics
        )

    @handle_portfolio
    @handle_errors
    def get_compound_growth_rate(
        self, rounding: int | None = None, show_columns: str | list[str] | None = None
    ):
        """
        Calculate the Compound Growth Rate (CGR): the constant rate per period at which an investment
        would have grown from its first to its last value, for yearly, quarterly, monthly, weekly or
        daily periods.

        The Compound Growth Rate (CGR) is the mean growth rate of an investment over a period of time: the constant
        rate at which it would have grown from its first to its last value. It is a useful measure for comparing
        the performance of investments over different time periods or across different asset classes, as it
        leaves out the path in between and states the growth as one rate per year, quarter, month, week or day.

        The formula for the Compound Growth Rate is as follows:

        - Years = (Last Date - First Date) / 365.25
        - CAGR = (Final Value / Initial Value)^(1 / Years) - 1
        - Period Rate = (1 + CAGR)^(1 / Periods per Year) - 1

        Where the difference of the dates is in days, and the periods per year are 4 quarters, 12 months, 52 weeks
        and 252 trading days, so the rates are consistent with each other: ($$1 + CDGR$$) ^ 252 equals $$1 + CAGR$$.
        Measured on calendar time, the rate does not depend on how often an asset trades, so a stock (which trades
        on weekdays) and a cryptocurrency (which trades every day) are measured over the same years.

        A higher Compound Growth Rate means the investment grew faster on average per year from its first value to its
        last, and it says nothing about the path in between. Pair it with a measure of volatility or drawdown, since two
        investments with the same rate can have very different paths, and compare rates only over the same dates.

        Also known as: CAGR, compound annual growth rate, annualized return.

        Shares similar logic:
        - quantstats, cagr: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1636
        - ffn, calc_cagr: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1563

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A DataFrame containing the CGR for each period. The DataFrame has the periods
            as the index and the CGR values as the column.

        Notes:
        - When verifying the calculation, note that rounding applies and it could be slightly off because of that
        This is mostly noticeable when looking at the Compound Daily Growth Rate. Adjust the rounding with the
        rounding parameter accordingly to get a more precise figure.
        - The CAGR is measured from each asset's own first to its own last close between the start and end date,
        with the years in between counted in calendar days, so an asset without a close on the first or last
        date of the range is measured over the dates it has.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["BTCUSD", "ETHUSD", "^GSPC"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_compound_growth_rate()
        ```

        Which returns:

        |                                       |   BTCUSD |   ETHUSD |   ^GSPC |   Benchmark |
        |:--------------------------------------|---------:|---------:|--------:|------------:|
        | Compound Annual Growth Rate (CAGR)    |   0.2438 |   0.3236 |  0.1312 |      0.1469 |
        | Compound Quarterly Growth Rate (CQGR) |   0.0561 |   0.0726 |  0.0313 |      0.0348 |
        | Compound Monthly Growth Rate (CMGR)   |   0.0183 |   0.0236 |  0.0103 |      0.0115 |
        | Compound Weekly Growth Rate (CWGR)    |   0.0042 |   0.0054 |  0.0024 |      0.0026 |
        | Compound Daily Growth Rate (CDGR)     |   0.0009 |   0.0011 |  0.0005 |      0.0005 |
        """
        compound_growth_rates = {}

        prices = (
            self._historical_data["daily"]
            .loc[:, "Adj Close"]
            .loc[self._start_date : self._end_date]
        )

        # On calendar time and per asset: the rows of the daily data are the union of every ticker's trading days, so counting rows would stretch the years of a stock by the weekends a cryptocurrency in the same Toolkit trades on, and a ticker without a close on the first or last row would get no rate at all.  # noqa: E501
        compound_annual_growth_rate = performance_model.get_compound_annual_growth_rate(
            prices
        )

        # The shorter periods are the CAGR converted geometrically, so that (1 + CDGR) ^ 252 equals 1 + CAGR.  # noqa: E501
        for period, label in [
            ("yearly", "Compound Annual Growth Rate (CAGR)"),
            ("quarterly", "Compound Quarterly Growth Rate (CQGR)"),
            ("monthly", "Compound Monthly Growth Rate (CMGR)"),
            ("weekly", "Compound Weekly Growth Rate (CWGR)"),
            ("daily", "Compound Daily Growth Rate (CDGR)"),
        ]:
            compound_growth_rates[label] = convert_annualized_rate_to_period(
                compound_annual_growth_rate, period
            )

        compound_growth_rate = pd.DataFrame(compound_growth_rates).T

        compound_growth_rate = apply_rounding(
            compound_growth_rate, rounding if rounding is not None else self._rounding
        )

        return compound_growth_rate

    @handle_portfolio
    @handle_errors
    def get_returns(
        self,
        period: str | None = None,
        cumulative: bool = False,
        logarithmic: bool = False,
        unsmoothed: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the returns of each period: how much the value of each asset changed over each week,
        month, quarter or year, compounded from the daily returns.

        A return is the change in the value of an asset over a period, with the dividends it paid reinvested. The
        return of a week, month, quarter or year compounds the daily returns within it, and the cumulative return
        compounds the period returns further into the growth of 1 over the date range, the path an investment of
        1 would have taken.

        The formula for the period and the cumulative return is as follows:

        - Period Return = prod(i=1..N, 1 + Daily Return_i) - 1
        - Cumulative Return = prod(j=1..M, 1 + Period Return_j)

        Where N is the number of daily returns in the period and M the number of periods so far. The
        compounding starts at 1 at the beginning of the date range, so the first value
        is 1 plus the return of the first period.

        Logarithmic returns are log (continuously compounded) returns, which add up over
        time where simple returns compound. The formula for the logarithmic returns is as follows:

        - Log Return = ln(1 + Period Return)
        - Cumulative Log Return = ln(Cumulative Return)

        Where the Cumulative Log Return equals the sum of the log returns.

        Unsmoothed returns undo the smoothing of assets whose reported returns are smoothed (appraisal-based real
        estate, private equity, illiquid funds), which shows up as positive autocorrelation and understates the
        volatility. Geltner's filter removes it. The formula for the unsmoothed returns is as follows:

        - Unsmoothed Return_t = (Period Return_t - rho_1 * Period Return(t-1)) / (1 - rho_1)

        Where $$rho_1$$ is the first order autocorrelation of each ticker's period returns over the date
        range; the first period has no predecessor and is NaN. The smoothing index measures how smoothed the
        returns are.

        A higher period return means the asset grew more over the period with its dividends reinvested, the figure many
        other measures start from. Read it against the benchmark's return over the same dates, since a return on its own
        says nothing about the risk taken to earn it. A cumulative return above 1 means the investment ended above where
        it started, and two cumulative values are only comparable over the same dates.

        Read the unsmoothed return as the return the asset would show without the smoothing that the lag-one
        autocorrelation of its reported returns reveals. Where that autocorrelation is positive the unsmoothed
        returns swing more than the reported ones, so the reported volatility understates the risk. The Smoothing
        Index is a separate measure: it is 1 for no smoothing and falls as the returns are smoothed more.

        For more information, see the following sources:

        - Geltner, D. (1991). "Smoothing in Appraisal-Based Returns." Journal of Real Estate Finance
        and Economics, 4(3), 327-345.
        - Geltner, D. (1993). "Estimating Market Values from Appraised Values without Assuming an
        Efficient Market." Journal of Real Estate Research, 8(3), 325-345.

        Also known as: periodic return, holding period return.

        Referenced against:
        - PerformanceAnalytics (R), Return.Geltner: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.Geltner.R#L43

        Shares similar logic:
        - ffn, to_log_returns: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1223
        - pandas-ta-classic, log_return: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/performance/log_return.py#L12
        - empyrical, aggregate_returns: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L316
        - PerformanceAnalytics (R), Return.cumulative: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.cumulative.R#L27

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            cumulative (bool, optional): Whether to return the cumulative return over time
            instead of the discrete return per period. Defaults to False.
            logarithmic (bool, optional): Whether to return log returns, ln(1 + return), or with
            cumulative=True the cumulative log return. Defaults to False.
            unsmoothed (bool, optional): Whether to unsmooth the period returns with Geltner's
            first order autocorrelation filter. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Return values over time. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Return values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the Return for
        the specified `period` for each asset in the Toolkit instance.
        - The daily log returns agree with pandas-ta-classic's `log_return` and ffn's `to_log_returns` of the adjusted
        close, the unsmoothed returns PerformanceAnalytics' Return.Geltner of the same returns.
        - With cumulative=True the period returns within the selected date range are compounded further into a
        cumulative return (growth of 1); with unsmoothing, the period returns are unsmoothed with Geltner's
        filter first.
        - The first daily return in the range is that of the second trading day: the prices start at the
        `start_date`, so the move from the previous close into the first day is not part of it. For a
        year-to-date or calendar-year return, set `start_date` to the last trading day of the previous year (e.g.
        `start_date`="2025-12-31" for the return of 2026 so far), so the first period starts from that close.
        - A period without any daily return for a ticker (before it listed, or a gap in its history) is NaN
        rather than 0, and the cumulative return carries the previous value past such a period.
        - Related measures: `get_smoothing_index`, `get_excess_return`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ASML.AS", "SAP.DE", "MC.PA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_returns()
        ```

        Which returns:

        | Date   |   ASML.AS |   SAP.DE |   MC.PA |   Benchmark |
        |:-------|----------:|---------:|--------:|------------:|
        | 2021   |    0.7491 |   0.2057 |  0.435  |      0.3051 |
        | 2022   |   -0.2783 |  -0.207  | -0.0476 |     -0.1818 |
        | 2023   |    0.3666 |   0.4717 |  0.096  |      0.2618 |
        | 2024   |    0.0036 |   0.7156 | -0.1173 |      0.2489 |
        | 2025   |    0.3708 |  -0.1103 |  0.0393 |      0.1772 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )

        returns = self._historical_data["daily"]["Return"]

        # Compounded only after slicing to the date range, so the cumulative return
        # starts at 1 before the first period and that period keeps its own return.
        period_returns = (
            returns
            if period == "daily"
            else performance_model.get_returns(returns, period)
        ).loc[self._start_date : self._end_date]

        if unsmoothed:
            period_returns = performance_model.get_geltner_returns(period_returns)

        if cumulative:
            period_returns = (1 + period_returns).cumprod()

        if logarithmic:
            period_returns = (
                np.log(period_returns)
                if cumulative
                else performance_model.get_log_returns(period_returns)
            )

        return finalize_dataset(
            dataset=period_returns,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_currency_contribution(
        self,
        period: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the currency contribution to the return of each asset: its return in the currency it is
        listed in, the move of the exchange rate and its return in the currency of the Toolkit, over the
        same dates.

        An investor who holds an asset listed in another currency earns two returns at once: that of the asset
        in its own currency, the local return, and that of the currency itself against their own. A Toolkit with a
        currency (e.g. currency="EUR") has the return of every asset it converts in that currency, the two
        compounded. This splits it again: the Local Return, the Currency Return (the change in the value of the
        listing currency in the currency of the Toolkit) and the Return in the currency of the Toolkit, with
        the Currency Contribution, the part of the Return that the currency added or took away.

        The formula is as follows:

        - Return = (1 + Local Return) * (1 + Currency Return) - 1
        - Currency Contribution = Return - Local Return

        Where a Local Return of 10% and a Currency Return of -5% (the listing currency lost 5% against the
        currency of the Toolkit) give a Return of 4.5% and a Currency Contribution of -5.5 percentage points.
        The contribution holds the cross term, the currency move on the local gain, so the three returns of a
        period reconcile.

        A positive Currency Contribution means the exchange rate added to the return in the Toolkit's currency, and a
        negative one that it took away, so read it next to the Local Return, which is the asset's own performance. The
        contribution includes the cross term, so it is the part of the return the currency explains and not the currency
        return on its own, and a short period can be dominated by one move in the exchange rate.

        For more information, see the following sources:

        - Ankrim, E. M. and Hensel, C. R. (1994). "Multicurrency Performance Attribution." Financial
        Analysts Journal, 50(2), 29-35.
        - Karnosky, D. S. and Singer, B. D. (1994). "Global Asset Management and Performance Attribution."
        The Research Foundation of the Institute of Chartered Financial Analysts.

        Also known as: currency effect, currency return, exchange rate effect, FX impact, local return,
        local currency return.

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the
                Toolkit is initialised with quarterly=True, otherwise "yearly".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Local Return, Currency Return, Return and Currency Contribution per period,
            with a Multi Index of (ticker, measure) as the columns, the Benchmark included when its
            currency contribution can be calculated.

        Notes:
        - It needs a Toolkit with a currency; without one the result is empty and the reason is logged.
        - The Return matches `get_returns`, and the Local Return `get_returns` of a Toolkit without a currency,
        calculated from the same prices: both are compounded from the daily returns of the Toolkit's latest
        prices, on the days that have a return in both currencies, so the three returns cover the same dates.
        The days before an exchange rate starts are in none of them.
        - A ticker listed in the currency of the Toolkit, or in a unit of it (pence for pounds), has a
        Currency Return and Currency Contribution of 0. A ticker whose currency is unknown (an index), or that
        is itself a rate (a currency pair), is not converted, so its return is no return in the currency of
        the Toolkit: it is left out and a logged warning names it.
        - The currency is the one a ticker is listed in, not the currencies of what it holds: a fund listed
        in the currency of the Toolkit that holds assets in other currencies has a Currency Return and
        Currency Contribution of 0, as the moves of those currencies are part of its Local Return.
        - A Local Return of -100% leaves the Currency Return of a ticker listed in another currency empty, as
        the two returns do not show it.
        - Returns compound, so the Currency Contributions of several periods do not add up to that of the
        whole range, which period="all" gives.
        - Related measures: `get_returns`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "ASML.AS"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            currency="EUR",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_currency_contribution().xs("AAPL", level=0, axis=1)
        ```

        Which returns:

        | Date   |   Local Return |   Currency Return |   Return |   Currency Contribution |
        |:-------|---------------:|------------------:|---------:|------------------------:|
        | 2021   |         0.3806 |            0.0755 |   0.4849 |                  0.1043 |
        | 2022   |        -0.264  |            0.0639 |  -0.217  |                  0.0471 |
        | 2023   |         0.4901 |           -0.0306 |   0.4444 |                 -0.0456 |
        | 2024   |         0.3071 |            0.0659 |   0.3932 |                  0.0862 |
        | 2025   |         0.0905 |           -0.1184 |  -0.0386 |                 -0.1291 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(
            period, ["daily", "weekly", "monthly", "quarterly", "yearly", "all"]
        )

        if self._currency_returns_function is None:
            raise InvalidArgumentError(
                "The currency contribution compares the returns in the currency of the Toolkit "
                "with those in the currency each ticker is listed in, so it needs a Toolkit with "
                "a currency, e.g. Toolkit(..., currency='EUR')."
            )

        # Both from the Toolkit at once rather than the returns this module holds, which can
        # be of prices from before they were retrieved again.
        listed_returns, returns, same_currency = self._currency_returns_function()
        local_returns = listed_returns.reindex(
            index=returns.index, columns=returns.columns
        )
        # Only the days with a return in both currencies (an exchange rate can start later
        # than the prices), so that both returns are compounded over the same dates.
        on_both = returns.notna() & local_returns.notna()
        returns, local_returns = returns.where(on_both), local_returns.where(on_both)

        if period != "daily":
            returns = performance_model.get_returns(returns, period)
            local_returns = performance_model.get_returns(local_returns, period)

        return finalize_dataset(
            dataset=performance_model.get_currency_contribution(
                local_returns, returns, same_currency
            ),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            rounding=rounding,
            axis="rows",
            row_slice=True,
            dropna=True,
        )

    @handle_portfolio
    @handle_errors
    def get_excess_return(
        self,
        period: str | None = None,
        cumulative: bool = False,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the excess return of each period: how much each asset returned above the risk free
        rate over each week, month, quarter or year, compounded from the daily returns.

        The excess return is the return of an asset above the risk free rate earned over the same period: what an
        investor gained for taking risk rather than holding a risk-free asset. It is the numerator of most
        risk-adjusted ratios, such as the Sharpe ratio. Compounded over the periods, it gives the cumulative excess
        return, the growth of 1 above the risk free rate.

        The formula for the excess return is as follows:

        - Period Return = prod(i=1..N, 1 + Daily Return_i) - 1
        - Daily Risk Free Rate = (1 + Annual Risk Free Rate)^(1 / 252) - 1
        - Daily Risk Free Rate = (1 + Annual Risk Free Rate)^(Calendar Days / 365) - 1
        - Period Risk Free Rate = prod(i=1..N, 1 + Daily Risk Free Rate_i) - 1
        - Excess Return = Period Return - Period Risk Free Rate
        - Cumulative Excess Return = prod(j=1..M, 1 + Excess Return_j)

        Where the Annual Risk Free Rate is the Treasury yield of each day, the second Daily Risk Free Rate line
        applies to a ticker that trades on weekends, with the calendar days since the previous return, and M is
        the number of periods so far. The Period Risk Free Rate runs over the same N days as the Period Return,
        so a period the data covers in part (such as the current year) earns the risk free rate of the days it
        covers. The compounding starts at 1 at the beginning of the date range, so the first cumulative value is
        1 plus the excess return of the first period.

        A positive excess return means the asset beat the risk free rate over the period and a negative one that it fell
        short of it, so the sign shows whether taking the risk paid. Compare it across periods of the same length, as
        the excess return of a longer period is measured over more days.

        Also known as: risk premium.

        Shares similar logic:
        - empyrical, aggregate_returns: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L316
        - PerformanceAnalytics (R), Return.cumulative: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.cumulative.R#L27
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42

        Args:
            period (str, optional): The data frequency for returns. Options are: "weekly", "monthly", "quarterly",
                "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit is
                initialised with quarterly=True, otherwise "yearly".
            cumulative (bool, optional): Whether to return the cumulative excess return over time
            instead of the discrete excess return per period. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Excess Return values over time.
            Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: Excess Return values with time as the index.

        Notes:
        - The method retrieves the daily historical return data and calculates the Excess Return for
        the specified `period` for each asset in the Toolkit instance.
        - The risk-free rate is the Toolkit's risk free rate, the 10-year US Treasury yield by default. Many
        textbook definitions (Sharpe, 1994; the Ken French factors) use a short-term Treasury bill instead, which
        the Toolkit uses when initialised with the 13-week Treasury bill as its risk free rate.
        - With cumulative=True the excess returns within the selected date range are compounded further into a
        cumulative excess return (growth of 1).
        - A period without any daily return for a ticker (before it listed, or a gap in its history) is NaN
        rather than 0, and the cumulative excess return carries the previous value past such a period.
        - Related measures: `get_returns`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["MCD", "SBUX", "CMG"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_excess_return()
        ```

        Which returns:

        | Date   |     MCD |    SBUX |     CMG |   Benchmark |
        |:-------|--------:|--------:|--------:|------------:|
        | 2021   |  0.2901 |  0.139  |  0.3114 |      0.2908 |
        | 2022   | -0.0244 | -0.1612 | -0.2359 |     -0.2112 |
        | 2023   |  0.1111 | -0.0514 |  0.6088 |      0.2222 |
        | 2024   | -0.0411 | -0.0672 |  0.2759 |      0.2064 |
        | 2025   |  0.036  | -0.0956 | -0.4293 |      0.1343 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])

        returns = self._historical_data["daily"]["Return"]
        period_returns = performance_model.get_returns(returns, period)
        risk_free_rate = self._risk_free_rate_data[period][period_returns.columns]

        # Compounded only after slicing to the date range, see get_returns.
        excess_return = performance_model.get_excess_return(
            period_returns, risk_free_rate
        ).loc[self._start_date : self._end_date]

        if cumulative:
            excess_return = (1 + excess_return).cumprod()

        return finalize_dataset(
            dataset=excess_return,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_correlation_matrix(
        self,
        period: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the full pairwise Correlation Matrix across all assets (and the
        benchmark) in the Toolkit instance, based on the returns of the chosen
        frequency.

        A correlation matrix holds the correlation between every pair of assets, and the benchmark, at once, where
        the Beta relates a single asset to the benchmark. It is a prerequisite for portfolio variance calculations
        and any mean-variance optimization work (Markowitz, 1952): the lower the correlations between the holdings,
        the more a portfolio's volatility falls below their average volatility.

        The formula for the correlation is as follows:

        - Correlation(A, B) = cov(Return_A, Return_B) / (sigma_A * sigma_B)

        Where $$sigma_A$$ and $$sigma_B$$ are the standard deviations: the Pearson correlation of the period returns
        (such as monthly) within the Toolkit's date range, using the overlapping (pairwise complete)
        observations of each pair. The period returns compound the daily returns within each period, so the
        first period of the range has one too. Next to an asset that trades on other days, such as a
        cryptocurrency, each pair takes the returns between the days both traded: the returns of the days only
        one of them traded are compounded into the next day both traded, so a coin's week ends on the same day
        as a stock's.

        A correlation near 1 means two assets tended to move together over the period, so holding both diversifies
        little. A correlation near zero means no linear relation between them, and a negative one means they tended to
        move in opposite directions. The frequency of the returns sets the number of observations: yearly returns over
        five years give only a handful of points per pair, which makes the correlations close to meaningless, so monthly
        or weekly returns over the same span give more observations. Correlations between equity markets rise in bear
        markets (Longin and Solnik, 2001), so a matrix estimated over a calm stretch understates how much assets fall
        together when it matters.

        For more information, see the following papers:

        - Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - Longin, F. and Solnik, B. (2001). "Extreme Correlation of International Equity Markets." The Journal of
        Finance, 56(2), 649-676.

        Referenced against:
        - PyPortfolioOpt, cov_to_corr: https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.cov_to_corr

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "quarterly" if the Toolkit is initialised with quarterly=True,
                otherwise "yearly"; fewer than three returns in the date range are logged as a warning.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The N x N Correlation Matrix, with assets as both the index and
            the columns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TLT", "GLD", "EFA", "VNQ"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_correlation_matrix(period="monthly")
        ```

        Which returns:

        |           |    TLT |    GLD |    EFA |    VNQ |   Benchmark |
        |:----------|-------:|-------:|-------:|-------:|------------:|
        | TLT       | 1      | 0.3835 | 0.6206 | 0.6526 |      0.5647 |
        | GLD       | 0.3835 | 1      | 0.3958 | 0.207  |      0.1309 |
        | EFA       | 0.6206 | 0.3958 | 1      | 0.7734 |      0.7996 |
        | VNQ       | 0.6526 | 0.207  | 0.7734 | 1      |      0.8241 |
        | Benchmark | 0.5647 | 0.1309 | 0.7996 | 0.8241 |      1      |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        returns = self._get_matrix_returns(period)

        correlation_matrix = performance_model.get_correlation_matrix(returns, period)

        return apply_rounding(
            correlation_matrix, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_covariance_matrix(
        self,
        period: str | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the full pairwise Covariance Matrix across all assets (and the
        benchmark) in the Toolkit instance, based on the returns of the chosen
        frequency.

        A covariance matrix holds the covariance between every pair of assets, and the benchmark, at once, where the
        covariance with the benchmark alone relates a single asset to it. It answers how the assets move together, the
        input any diversification decision needs: Markowitz (1952) showed that the risk of a portfolio depends not only
        on the risk of each holding but on how the holdings move together, and the variance of a portfolio follows from
        the weights of its holdings and this matrix.

        The formula for the covariance is as follows:

        - Covariance(A, B) = sum(i=1..N, (Return_{A,i} - mean(Return_A)) * (Return_{B,i} - mean(Return_B))) / (N - 1)
        - Portfolio Variance = w^T * Covariance Matrix * w

        Where $$Return_{A,i}$$ and $$Return_{B,i}$$ are the returns of assets A and B in period i, the result is the
        sample covariance (with $$N - 1$$ in the denominator) of the N period returns (such as monthly) within the
        Toolkit's date range, per period and not annualized, using the overlapping (pairwise complete) observations of
        each pair, and w is the vector of portfolio weights. The diagonal holds the variance of each asset, the square of
        its volatility. The period returns compound the daily returns within each period, so the first period of the range
        has one too. Next to an asset that trades on other days, such as a cryptocurrency, each pair takes the returns
        between the days both traded: the returns of the days only one of them traded are compounded into the next day
        both traded, so a coin's week ends on the same day as a stock's.

        A positive covariance means two assets tend to rise and fall together, a negative one that one tends to rise
        when the other falls, which is what diversifies a portfolio. Its size depends on the volatility of both assets,
        so the correlation matrix, the covariance divided by the two standard deviations, is the easier one to read; the
        covariance is the one that goes into portfolio variance and optimization. Monthly covariances are about twelve
        times smaller than yearly ones, under the assumption of independent returns.

        The sample covariance is a noisy estimate: a matrix of many assets from few returns has many more numbers to
        estimate than the data hold, and an optimizer that inverts it leans hardest on its largest errors. Ledoit and
        Wolf (2004) shrink it towards a structured target for that reason, which the covariance estimate of the
        portfolio module offers along with other estimators. Pairwise complete observations let assets with different
        histories share a matrix, but then each entry rests on its own dates, and the matrix can lose the property that
        every portfolio has a non-negative variance. Covariances also change over time and rise in crises, just when
        diversification is needed most, so a matrix from a calm period understates the risk of a portfolio in a stressed
        one.

        For more information, see the following papers:

        - Markowitz, H. (1952). "Portfolio Selection." The Journal of Finance, 7(1), 77-91.
        - Ledoit, O. and Wolf, M. (2004). "Honey, I Shrunk the Sample Covariance Matrix." The Journal of Portfolio
          Management, 30(4), 110-119.
          https://doi.org/10.3905/jpm.2004.110

        Referenced against:
        - PyPortfolioOpt, sample_cov (frequency=1): https://pyportfolioopt.readthedocs.io/en/latest/RiskModels.html#pypfopt.risk_models.sample_cov

        Args:
            period (str, optional): The data frequency for returns. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly". Defaults to "quarterly" if the Toolkit is initialised with quarterly=True,
                otherwise "yearly"; fewer than three returns in the date range are logged as a warning.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The N x N Covariance Matrix, with assets as both the index and
            the columns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["^GSPC", "EURUSD", "GCUSD", "CLUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_covariance_matrix(period="monthly")
        ```

        Which returns:

        |           |   ^GSPC |   EURUSD |   GCUSD |   CLUSD |   Benchmark |
        |:----------|--------:|---------:|--------:|--------:|------------:|
        | ^GSPC     |  0.0019 |   0.0003 |  0.0003 |  0.0003 |      0.0019 |
        | EURUSD    |  0.0003 |   0.0005 |  0.0005 | -0.0002 |      0.0003 |
        | GCUSD     |  0.0003 |   0.0005 |  0.0018 | -0.0008 |      0.0003 |
        | CLUSD     |  0.0003 |  -0.0002 | -0.0008 |  0.0067 |      0.0003 |
        | Benchmark |  0.0019 |   0.0003 |  0.0003 |  0.0003 |      0.0019 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        returns = self._get_matrix_returns(period)

        covariance_matrix = performance_model.get_covariance_matrix(returns, period)

        return apply_rounding(
            covariance_matrix, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_appraisal_ratio(
        self,
        period: str | None = None,
        rolling: int | None = None,
        method: Literal["appraisal", "modified", "alternative"] = "appraisal",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Appraisal Ratio, i.e. Jensen's Alpha divided by the idiosyncratic
        (residual, unsystematic) standard deviation left over from the CAPM regression
        that produced that Alpha.

        The Appraisal Ratio of Treynor and Black (1973) is the Jensen Alpha divided by the specific risk, the standard
        deviation of the residuals of the CAPM regression. The Jensen Alpha measures how much an asset
        returned above what the Capital Asset Pricing Model (CAPM) expects for its Beta, but not how much risk was taken
        to earn it: a large Alpha from wildly noisy bets is worth less than the same Alpha earned consistently, and an
        Alpha from a high Beta position is less impressive than one from a low Beta position. Scaling the Jensen Alpha
        by a measure of risk makes managers with different risks comparable. The measures differ in the risk they divide
        by: the specific risk the market does not explain, the Beta, or the systematic risk.

        Treynor and Black showed that the weight an investor should give an actively managed position next to the market
        portfolio is proportional to its Alpha over its residual variance, and that the squared Sharpe ratio of the
        resulting portfolio is that of the market plus the squared Appraisal Ratio of the active position.

        The formula for the Appraisal Ratio first takes the residuals of the CAPM regression, the excess returns of the
        asset $$R_a - R_f$$ that its Beta to the benchmark excess returns $$R_m - R_f$$ does not explain:

        - CAPM Residual = (R_a - R_f) - Beta * (R_m - R_f)

        It then divides the Jensen Alpha by the standard deviation of those residuals:

        - Appraisal Ratio = Jensen Alpha / std(CAPM Residual)

        Where $$R_a$$ is the return of the asset, $$R_m$$ that of the benchmark, $$R_f$$ the risk free rate, Beta the
        slope of the asset returns on the benchmark returns and the Jensen Alpha the return of the asset above
        $$R_f + Beta * (R_m - R_f)$$.

        Read the Appraisal Ratio as the Alpha earned per unit of specific risk: a higher value means the asset's
        return above the CAPM expectation is large relative to the risk the market does not explain. The residual
        standard deviation is put on the scale of the period, so a yearly Alpha gets a yearly denominator. The ratio
        depends on the benchmark, which sets both the Alpha and the residuals, so compare it only across assets
        measured against the same one.

        The Modified Jensen Alpha is the Jensen Alpha per unit of Beta, one of the ways Bacon (2008) scales the Jensen
        Alpha by risk. Where the Appraisal Ratio divides by the risk the market does not explain, the Modified Jensen
        Alpha divides by the exposure to the market itself, so it compares the Alpha of managers who take different
        amounts of market risk.

        The formula for the Modified Jensen Alpha is as follows:

        - Modified Jensen Alpha = Jensen Alpha / Beta

        Where the Jensen Alpha is the return of the asset above the CAPM expected return $$R_f + Beta * (R_m - R_f)$$,
        with $$R_f$$ the risk free rate and $$R_m$$ the return of the benchmark, and Beta the slope of the asset returns
        on the benchmark returns. It is only meaningful for a clearly positive Beta: with a Beta close to zero it becomes
        very large, and a negative Beta flips its sign.

        Read the Modified Jensen Alpha as the alpha earned per unit of market exposure: a higher value means more
        Jensen Alpha for each unit of Beta, so managers who take different amounts of market risk can be compared.
        Because it divides by Beta, the value is unstable for a Beta near zero and changes sign for a negative one,
        so read it only for an asset with a clearly positive Beta.

        The Alternative Jensen Alpha is the Jensen Alpha per unit of systematic risk, the Beta times the volatility of the
        benchmark, the other way Bacon (2008) scales the Jensen Alpha by risk. It measures the market risk in the unit of
        a return, the volatility the asset takes on through its Beta.

        The formula for the Alternative Jensen Alpha is as follows:

        - Alternative Jensen Alpha = Jensen Alpha / (Beta * sigma_m)

        Where the Jensen Alpha is the return of the asset above the CAPM expected return $$R_f + Beta * (R_m - R_f)$$,
        with $$R_f$$ the risk free rate and $$R_m$$ the return of the benchmark, Beta the slope of the asset returns on
        the benchmark returns and $$sigma_m$$ the standard deviation of the benchmark returns. Like the Modified Jensen
        Alpha it is only meaningful for a clearly positive Beta.

        Read the Alternative Jensen Alpha as a Sharpe-like ratio on the market-driven part of the risk: a higher value
        means more Jensen Alpha for each unit of the volatility the asset takes on through its Beta, and it is unitless,
        so it can be set next to other assets measured against the same benchmark. Since the Beta is in the denominator,
        a Beta close to zero or below it distorts it, as it does the Modified Jensen Alpha.

        For more information, see the following sources:

        - Appraisal Ratio: Treynor, J.L., & Black, F. (1973). "How to Use Security Analysis to Improve Portfolio
        Selection." Journal of Business, 46(1), 66-86.
        - Modified Jensen Alpha, Alternative Jensen Alpha: Bacon, C.R. (2008). "Practical Portfolio Performance
        Measurement and Attribution." 2nd edition, John Wiley & Sons, p. 77.

        Also known as:
        - Appraisal Ratio: Treynor-Black Appraisal Ratio, Treynor-Black ratio
        - Modified Jensen Alpha: modified Jensen's alpha, modified appraisal ratio
        - Alternative Jensen Alpha: alternative Jensen's alpha, alternative appraisal ratio

        Referenced against:
        - PerformanceAnalytics (R), AppraisalRatio (Modified Jensen Alpha, Alternative Jensen Alpha): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/AppraisalRatio.R#L45

        Shares similar logic:
        - PerformanceAnalytics (R), CAPM.jensenAlpha: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.jensenAlpha.R#L34
        - empyrical, alpha: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1154
        - empyrical, roll_alpha_beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1058
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - PerformanceAnalytics (R), CAPM.beta: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L89
        - empyrical, beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1314
        - PerformanceAnalytics (R), AppraisalRatio (Appraisal Ratio): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/AppraisalRatio.R#L45

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set, Beta and
            the residual standard deviation are estimated over a rolling window of this many periods
            across the full return history instead of per `period`, the residuals of each window from
            the regression over that window (see `performance_model.get_appraisal_ratio`).
            At least 3. Defaults to None.
            method (str, optional): The ratio, as described above. Options are: "appraisal" (Appraisal Ratio,
                the Jensen Alpha per unit of residual risk), "modified" (Modified Jensen Alpha, per unit of Beta),
                "alternative" (Alternative Jensen Alpha, per unit of systematic risk). Defaults to "appraisal".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Appraisal Ratio values.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the
        Appraisal Ratio per day is then computed from the intraday bars within each day, and with `rolling` it runs
        over a rolling window of daily returns. Without either, a single day holds one return, so the call raises an
        error.
        - PerformanceAnalytics' AppraisalRatio annualizes the returns over the whole sample and takes the
        population standard deviation of the residuals; the Toolkit uses the return, Beta and residuals of
        each period. The three methods follow the same formulas.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ADBE", "CRM", "ORCL"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_appraisal_ratio()
        ```

        Which returns:

        | Date   |    ADBE |     CRM |    ORCL |
        |:-------|--------:|--------:|--------:|
        | 2021   | -1.1713 | -0.8078 |  0.5274 |
        | 2022   | -0.4645 | -0.6352 |  0.5196 |
        | 2023   |  1.576  |  2.7166 |  0.1372 |
        | 2024   | -1.6888 | -0.1942 |  0.9947 |
        | 2025   | -1.415  | -1.4877 | -0.1032 |
        """
        check_option("method", method, ("appraisal", "modified", "alternative"))

        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period, 3)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            benchmark_returns = self._get_benchmark_per_ticker(period)

            beta = performance_model.get_beta(
                returns, benchmark_returns, window=rolling
            )

            risk_free_rate = self._risk_free_rate_data[period]
            excess_return = performance_model.get_excess_return(
                returns, risk_free_rate[returns.columns]
            )
            # The benchmark over its whole period keeps its own risk free rate; over part of
            # it, as next to a new listing, it takes the rate of the ticker's dates.
            whole_period = self._get_whole_periods(period)
            benchmark_excess_return = performance_model.get_excess_return(
                benchmark_returns,
                risk_free_rate[returns.columns].mask(
                    whole_period, risk_free_rate[self._benchmark_name], axis=0
                ),
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            benchmark_returns = self._get_column(
                period, "Return", within_period=True, benchmark=True
            )

            beta = performance_model.get_beta(returns, benchmark_returns)

            within_excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )
            within_benchmark_excess_return = self._get_column(
                period, "Excess Return", within_period=True, benchmark=True
            )

            capm_residuals = performance_model.get_capm_residuals(
                within_excess_return, beta, within_benchmark_excess_return
            )

        period_returns = self._get_column(period, "Return", within_period=False)

        risk_free_rate = self._risk_free_rate_data[period]
        benchmark_period_returns = self._get_benchmark_per_ticker(period)

        jensens_alpha = performance_model.get_jensens_alpha(
            period_returns, risk_free_rate, beta, benchmark_period_returns
        )

        if method in ("modified", "alternative"):
            return finalize_dataset(
                dataset=performance_model.get_modified_jensens_alpha(
                    jensens_alpha,
                    beta,
                    (
                        self._get_benchmark_volatility(period, rolling)
                        if method == "alternative"
                        else None
                    ),
                ),
                start_date=self._start_date,
                end_date=self._end_date,
                default_rounding=self._rounding,
                growth=growth,
                lag=lag,
                rounding=rounding,
                standardize=standardize,
                axis="rows",
                row_slice=True,
                dropna=True,
                transform=transform,
            )

        # A rolling Alpha is divided by the residual standard deviation of the regression
        # over the same window, so each ratio only uses the returns of its own window.
        appraisal_ratio = (
            performance_model.get_appraisal_ratio(
                jensens_alpha,
                excess_returns=excess_return,
                benchmark_excess_returns=benchmark_excess_return,
                window=rolling,
            )
            if rolling
            else performance_model.get_appraisal_ratio(jensens_alpha, capm_residuals)
        )

        return finalize_dataset(
            dataset=appraisal_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_fama_decomposition(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Fama (1972) decomposition: Jensen's Alpha split into Selectivity, the return above
        what a fully diversified portfolio with the same total risk would have earned, and
        Diversification, the return the risk left undiversified should have earned.

        Fama's (1972) decomposition splits Jensen's Alpha into Selectivity and Diversification. Jensen's Alpha
        alone conflates two very different sources of excess return:
        genuine stock/timing selection skill, and simply carrying more total risk than the
        market by holding an under-diversified portfolio (which, in a CAPM world, should
        be compensated with extra return even absent any skill). Fama's decomposition
        separates the two by comparing the portfolio's actual return against two different
        CAPM-implied return benchmarks: one using the portfolio's actual Beta (systematic
        risk only), and one using the portfolio's actual *total* risk ratio
        ($$Sigma_Portfolio / Sigma_Market$$) in place of Beta.

        The formula for the Selectivity and the Diversification is as follows:

        - Selectivity = Asset Return - Risk Free Rate - Sigma_Portfolio / Sigma_Market * (Benchmark Return -
          Risk Free Rate)
        - Diversification = (Sigma_Portfolio / Sigma_Market - Beta) * (Benchmark Return - Risk Free Rate)

        Where the Diversification is the difference of the two CAPM-implied returns,
        $$Risk Free Rate + (Sigma_Portfolio / Sigma_Market) * (Benchmark Return - Risk Free Rate)$$ minus
        $$Risk Free Rate + Beta * (Benchmark Return - Risk Free Rate)$$.

        Selectivity is the return earned above what would be required for a fully
        diversified portfolio carrying the same total risk, i.e. genuine security
        selection or timing skill. Diversification is the extra return the manager left on
        the table (if positive, it is a cost) by taking on unsystematic risk that a fully
        diversified portfolio of the same total risk would not have. Selectivity plus
        Diversification equals Jensen's Alpha.

        A positive Selectivity means the asset earned more than even its total risk calls for, the stronger sign of
        skill. A positive Jensen's Alpha with a negative Selectivity means the alpha did not cover the diversifiable
        risk the asset carries: a fully diversified portfolio with the same total risk would have done better. For a
        well-diversified fund the total risk ratio is close to its Beta, so Diversification is small and Selectivity
        close to Jensen's Alpha.

        For more information, see the following paper:

        - Fama, E.F. (1972). "Components of Investment Performance." Journal of Finance, 27(3), 551-567.

        Also known as: Fama's Net Selectivity, Fama performance decomposition.

        Shares similar logic:
        - PerformanceAnalytics (R), NetSelectivity: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/NetSelectivity.R#L35
        - PerformanceAnalytics (R), Selectivity: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Selectivity.R#L32
        - empyrical, roll_alpha_beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1058
        - PerformanceAnalytics (R), CAPM.beta: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CAPM.beta.R#L89
        - empyrical, beta: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L1314

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size to use for the calculation. If set, Beta and
            the standard deviations of the asset and the benchmark are estimated from the returns per
            `period` over a rolling window of this many periods across the full return history,
            instead of from the daily returns within each `period`. At least 2. Defaults to None.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Selectivity and Diversification values, with a Multi Index of
            (ticker, component) as the columns.

        Notes:
        - The daily period needs intraday data (initialise the Toolkit with an intraday period) or `rolling`: the Fama
        Decomposition per day is then computed from the intraday bars within each day, and with `rolling` it runs over
        a rolling window of daily returns. Without either, a single day holds one return, so the call raises an error.
        - Related measures: `get_alpha` (the Jensen Alpha).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "IWM", "XLE"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_fama_decomposition().xs("Selectivity", level=1, axis=1)
        ```

        Which returns:

        | Date   |     QQQ |     IWM |     XLE |
        |:-------|--------:|--------:|--------:|
        | 2021   | -0.123  | -0.3306 | -0.1031 |
        | 2022   | -0.0751 |  0.0105 |  0.9386 |
        | 2023   |  0.2054 | -0.2123 | -0.4352 |
        | 2024   | -0.0824 | -0.2696 | -0.2803 |
        | 2025   |  0.0022 | -0.0738 | -0.1335 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            returns = self._get_column(period, "Return", within_period=False)
            benchmark_returns = self._get_benchmark_per_ticker(period)

            beta = performance_model.get_beta(
                returns, benchmark_returns, window=rolling
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            benchmark_returns = self._get_column(
                period, "Return", within_period=True, benchmark=True
            )

            beta = performance_model.get_beta(returns, benchmark_returns)

        period_returns = self._get_column(period, "Return", within_period=False)
        risk_free_rate = self._risk_free_rate_data[period]
        benchmark_period_returns = self._get_benchmark_per_ticker(period)

        if rolling:
            # The standard deviations of the same period returns and rolling window as the
            # rolling Beta, so that Total Risk Beta = Asset Standard Deviation / Benchmark
            # Standard Deviation is at least |Beta| (the correlation is at most 1).
            # Each on its own dates, and the asset on the dates it shares with the benchmark (as Beta), so a stock next to a cryptocurrency keeps full windows on daily data.  # noqa: E501
            asset_standard_deviation = performance_model.get_standard_deviation(
                returns, benchmark_returns, window=rolling
            )
            benchmark_standard_deviation = performance_model.get_standard_deviation(
                benchmark_returns, window=rolling
            )
        else:
            daily_returns = self._get_column("daily", "Return", within_period=False)

            asset_standard_deviation = get_volatility(daily_returns, period)
            benchmark_standard_deviation = get_volatility(
                self._get_benchmark_per_ticker("daily"), period
            )

        selectivity, diversification = performance_model.get_fama_decomposition(
            period_returns,
            risk_free_rate,
            beta,
            benchmark_period_returns,
            asset_standard_deviation,
            benchmark_standard_deviation,
        )

        fama_decomposition = pd.concat(
            {"Selectivity": selectivity, "Diversification": diversification}, axis=1
        ).swaplevel(0, 1, axis=1)

        fama_decomposition = fama_decomposition.reindex(
            self._tickers_with_returns, level=0, axis=1
        )

        return finalize_dataset(
            dataset=fama_decomposition,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_starr_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        alpha: float = 0.05,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the STARR (Stable Tail Adjusted Return Ratio): the excess return an asset earns per
        unit of Conditional Value at Risk, the average loss in the tail.

        The Stable Tail Adjusted Return Ratio (STARR) of Martin, Rachev and Siboulet (2003) scales the excess return by
        the Conditional Value at Risk (CVaR, or Expected Shortfall), the average of the returns beyond a quantile alpha.
        It answers how much return above the risk free rate an asset earns for each unit of loss in its bad periods,
        where the Sharpe ratio uses the standard deviation and with it penalizes upside and downside volatility alike,
        so STARR suits return distributions with fat left tails better than the Sharpe ratio.

        The formula for the STARR Ratio is as follows:

        - STARR Ratio = Excess Return / abs(CVaR(alpha))

        Where Excess Return is the return of the period minus the risk free rate of that period, and $$CVaR(alpha)$$ is
        the average of the daily returns within the period at or below their alpha quantile (the historical CVaR), scaled
        to the period by the square root of the number of daily returns in it, so that numerator and denominator are on
        the same horizon. With a rolling window the excess return and the CVaR run over the last returns of the chosen
        period instead. Alpha is the tail probability, 0.05 by default for the worst 5% of the returns.

        A higher STARR Ratio means more excess return for each unit of tail loss, and a negative one that the asset
        earned less than the risk free rate. Compare it with the Sharpe ratio of the same asset: an asset with a much
        lower STARR than Sharpe ranking has a left tail heavier than its volatility suggests. The CVaR is a coherent
        risk measure in the sense of Artzner, Delbaen, Eber and Heath (1999): the CVaR of a combination is never larger
        than the CVaR of its parts, which the Value at Risk does not guarantee, and Rockafellar and Uryasev (2002) show
        how to estimate and optimize it from a sample, which makes it a natural denominator.

        The CVaR rests on the few returns in the tail: at an alpha of 0.05 a year of daily returns gives only about
        thirteen of them, so a single crash day moves the ratio a lot, and smaller alphas need longer histories. Scaling
        the daily CVaR with the square root of time assumes independent returns, which volatility clustering breaks.
        Compare ratios only at the same alpha and frequency. The Rachev ratio puts the right tail over the left tail
        instead of the return over the left tail, and the Conditional Value at Risk itself is in the value at risk
        module.

        For more information, see the following sources:

        - Martin, R.D., Rachev, S.T. and Siboulet, F. (2003). "Phi-Alpha Optimal Portfolios and Extreme Risk
          Management." Wilmott, 2003(6), 70-83.
        - Artzner, P., Delbaen, F., Eber, J.-M. and Heath, D. (1999). "Coherent Measures of Risk." Mathematical Finance,
          9(3), 203-228.
          https://doi.org/10.1111/1467-9965.00068
        - Rockafellar, R.T. and Uryasev, S. (2002). "Conditional Value-at-Risk for General Loss Distributions." Journal
          of Banking & Finance, 26(7), 1443-1471.
          https://doi.org/10.1016/S0378-4266(02)00271-6

        Also known as: Stable Tail Adjusted Return Ratio, Conditional Sharpe Ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the CVaR within the specified
            period or for the entire period. Thus whether to look at the CVaR within a specific
            year (if period = 'yearly') or look at the entirety of all years. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                STARR Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            alpha (float, optional): The confidence level used for the CVaR calculation (e.g. 0.05
            for the worst 5% of outcomes). Defaults to 0.05.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: STARR Ratio values.

        Notes:
        - Periods with very few return observations (e.g. a partial period at the very start of
        the selected date range) can produce a degenerate (e.g. zero or ±infinite) CVaR, since
        CVaR is not a meaningful statistic with only one or two data points. This mirrors the
        analogous caveat for the Sharpe Ratio needing enough observations for its standard
        deviation to be meaningful.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns: the excess return of the window, compounded
        and less the risk free rate compounded over the same periods, over the CVaR of its returns scaled to
        the window with the square root of `rolling`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["CAT", "DE", "HON"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_starr_ratio()
        ```

        Which returns:

        | Date   |    CAT |      DE |     HON |
        |:-------|-------:|--------:|--------:|
        | 2021   | 0.287  |  0.4695 | -0.0375 |
        | 2022   | 0.2127 |  0.2898 |  0.0391 |
        | 2023   | 0.3702 | -0.1498 | -0.0629 |
        | 2024   | 0.3589 |  0.0622 |  0.1468 |
        | 2025   | 0.8327 |  0.1244 | -0.1883 |
        """
        validate_alpha(alpha)
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        period_returns = self._get_column(period, "Return", within_period=False)

        if rolling:
            starr_ratio = performance_model.get_starr_ratio(
                self._get_window_return(period_returns, period, rolling, excess=True),
                period_returns,
                alpha,
                window=rolling,
            )
        else:
            returns = self._get_column(period, "Return", within_period=within_period)
            risk_free_rate = self._risk_free_rate_data[period][period_returns.columns]

            excess_return = performance_model.get_excess_return(
                period_returns, risk_free_rate
            )

            starr_ratio = performance_model.get_starr_ratio(
                excess_return, returns, alpha
            )

        return finalize_dataset(
            dataset=starr_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_rachev_ratio(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        alpha: float = 0.05,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Rachev Ratio (R-Ratio): the average of the best returns in the right tail divided
        by the average loss in the left tail, how large the extreme gains are compared to the extreme
        losses.

        The Rachev Ratio (R-Ratio) of Biglova, Ortobelli, Rachev and Stoyanov (2004) compares the best outcomes with the
        worst outcomes of an asset by taking the ratio of the right-tail Expected Shortfall to the left-tail Expected
        Shortfall. Where the Sharpe ratio looks at the whole distribution through its standard deviation, the Rachev
        Ratio looks at the tails only, which matters for skewed returns: it answers whether the extreme gains of an
        asset are large enough to make up for its extreme losses.

        The formula for the Rachev Ratio is as follows:

        - Rachev Ratio = ES_right(alpha) / ES_left(alpha)

        Where $$ES_right(alpha)$$ is the average of the best alpha fraction of excess returns and $$ES_left(alpha)$$
        the average magnitude of the worst alpha fraction of excess returns, both the historical Expected Shortfall
        (Conditional Value at Risk) of the returns less the risk free rate, by default the daily excess returns within
        each year (or quarter), as Biglova and others define the ratio, $$ETL_alpha(r_f - r) / ETL_beta(r - r_f)$$.
        Alpha is 0.05 by default for the best and worst 5% of the returns; the original allows a different tail size
        for each side, which this function keeps equal.

        A ratio above 1 indicates that the average size of extreme gains outweighs the average size of extreme losses, a
        positively skewed tail profile, and a ratio below 1 that the losses in the tail are the larger, as for a
        strategy that sells options or for most equity indices in a crash year. As both tails come from the same returns
        and are on the same scale, the ratio has no unit and needs no annualization, but it does depend on the
        frequency: daily and monthly tails differ in shape. Biglova and others use it as the objective of portfolio
        selection, preferring the portfolio with the best trade-off between the tails.

        The two tails each rest on few returns, about thirteen of a year of daily returns at an alpha of 0.05, so a
        single crash day or a single rebound day moves the ratio a lot, and smaller alphas need longer histories. The
        ratio says nothing about the average return: an asset with large swings in both directions and a negative mean
        can score above 1. Compare it at the same alpha and frequency, and read it with the skewness of the returns and
        the tail ratio, which compares a high and a low percentile instead of the averages beyond them.

        For more information, see the following paper:

        - Biglova, A., Ortobelli, S., Rachev, S.T. and Stoyanov, S. (2004). "Different Approaches to Risk Estimation in
          Portfolio Theory." The Journal of Portfolio Management, 31(1), 103-112.

        Also known as: R-Ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), RachevRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/RachevRatio.R#L30

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the Rachev Ratio within the
            specified period or for the entire period. Thus whether to look at the return
            distribution within a specific year (if period = 'yearly') or look at the entirety of
            all years. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Rachev Ratio is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            alpha (float, optional): The confidence level used for both tails (e.g. 0.05 for the
            best/worst 5% of outcomes). Defaults to 0.05.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Rachev Ratio values.

        Notes:
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["TSLA", "AMD", "PLTR"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_rachev_ratio()
        ```

        Which returns:

        |      |   TSLA |    AMD |   PLTR |
        |:-----|-------:|-------:|-------:|
        | 2021 | 1.2052 | 1.1537 | 1.2772 |
        | 2022 | 0.9442 | 0.9371 | 0.9281 |
        | 2023 | 1.1121 | 1.3422 | 1.6177 |
        | 2024 | 1.3031 | 0.8865 | 2.0223 |
        | 2025 | 1.0883 | 1.3969 | 1.0648 |
        """
        validate_alpha(alpha)
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        # The tails are those of the excess returns over the risk free rate (Biglova et al., 2004),
        # as for STARR: the daily excess returns within each period, or those of the period
        # returns over the whole history or a rolling window.
        if within_period and not rolling:
            excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )
        else:
            period_returns = self._get_column(period, "Return", within_period=False)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )

        rachev_ratio = performance_model.get_rachev_ratio(
            excess_return, alpha, window=rolling
        )

        return finalize_dataset(
            dataset=rachev_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_market_timing_model(
        self,
        period: str | None = None,
        method: Literal["treynor_mazuy", "henriksson_merton"] = "treynor_mazuy",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate a market timing model for each asset: whether the manager raised the exposure to the
        market before it rose and lowered it before it fell, with the Treynor-Mazuy or the
        Henriksson-Merton model.

        A market timing model separates the two ways a manager can beat the market: picking securities that do better
        than their market risk predicts (selectivity), and holding more market risk before the market rises and less
        before it falls (market timing). A plain regression of the excess returns on those of the benchmark, which gives
        the Jensen Alpha and the Beta, cannot tell the two apart: successful timing makes the Beta move with the market,
        which the single slope averages away and partly shifts into the Alpha. A market timing model adds a term to that
        regression that picks up a Beta that is higher in rising markets than in falling ones. Its Alpha then measures
        selectivity, and the timing term measures timing ability.

        The Treynor-Mazuy Model of Treynor and Mazuy (1966) adds the square of the benchmark excess return to the
        regression. A manager who raises the market exposure ahead of rising markets and lowers it ahead of falling ones
        earns a return that curves upwards as a function of the market return, like a call option on the market, and the
        quadratic term captures that curvature.

        The formula for the Treynor-Mazuy Model is as follows:

        - Excess Return = Alpha + Beta * Benchmark Excess Return + Gamma * Benchmark Excess Return^2 + Residuals

        Where the Excess Return is the return of the asset above the risk free rate, the Benchmark Excess Return that of
        the benchmark, and Alpha, Beta and Gamma the coefficients of the least squares regression. A Gamma above 0 points
        to market timing ability, the larger the more; a Gamma of 0 or below to none. Treynor and Mazuy found evidence of
        timing in only one of the 57 mutual funds they studied. A fund that holds options or stocks with option-like
        returns shows a positive Gamma without any timing, so read it next to the holdings.

        The Henriksson-Merton Model of Henriksson and Merton (1981) models timing as a switch between two Betas, one for
        falling and one for rising markets, rather than a Beta that moves continuously with the market. It suits a
        manager who makes a call on the direction of the market and chooses between a high and a low exposure.

        The formula for the Henriksson-Merton Model is as follows:

        - Excess Return = Alpha + Beta * Benchmark Excess Return + Up Market Beta * max(Benchmark Excess Return, 0) +
          Residuals

        Where the Excess Return is the return of the asset above the risk free rate, the Benchmark Excess Return that of
        the benchmark, and Alpha, Beta and Up Market Beta the coefficients of the least squares regression. Beta is the
        exposure in falling markets and Beta + Up Market Beta the exposure in rising markets. An Up Market Beta above 0
        points to market timing ability, as the exposure is higher when the market rises; one of 0 or below to none.
        The timing term has the shape of an option payoff: a successful timer's return behaves like a position in the
        benchmark with a put option on it.

        For more information, see the following sources:

        - Treynor-Mazuy Model: Treynor, J., & Mazuy, K. (1966). "Can Mutual Funds Outguess the Market?" Harvard
        Business Review, 44(4), 131-136.
        - Henriksson-Merton Model: Henriksson, R.D., & Merton, R.C. (1981). "On Market Timing and Investment
        Performance II: Statistical Procedures for Evaluating Forecasting Skills." Journal of Business, 54(4), 513-533.

        Also known as:
        - Treynor-Mazuy Model: Treynor-Mazuy quadratic timing model, TM model, quadratic market timing regression
        - Henriksson-Merton Model: Henriksson-Merton piecewise timing model, HM model, dual Beta market timing model

        Shares similar logic:
        - PerformanceAnalytics (R), MarketTiming (Treynor-Mazuy Model): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MarketTiming.R#L52
        - PerformanceAnalytics (R), MarketTiming (Henriksson-Merton Model): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MarketTiming.R#L52

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            method (str, optional): The timing model. Options are: "treynor_mazuy" (Treynor-Mazuy Model, the
                quadratic timing term Gamma), "henriksson_merton" (Henriksson-Merton Model, the piecewise timing
                term Up Market Beta). Defaults to "treynor_mazuy".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Alpha, Beta, Gamma (Treynor-Mazuy) or Up Market Beta
            (Henriksson-Merton) and R Squared values, with a Multi Index of
            (ticker, parameter) as the columns.

        Notes:
        - Daily and weekly results are not an option as there would be too few
        observations within each period to run a meaningful regression.
        - The example shows the Treynor-Mazuy model; the Henriksson-Merton model returns Up Market Beta in
        place of Gamma.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["ARKK", "JEPI"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_market_timing_model().xs("ARKK", level=0, axis=1)
        ```

        Which returns:

        |      |   Alpha |   Beta |    Gamma |   R Squared |
        |:-----|--------:|-------:|---------:|------------:|
        | 2021 | -0.0034 | 1.6646 |  12.345  |      0.2938 |
        | 2022 | -0.0035 | 2.158  |   6.9762 |      0.5962 |
        | 2023 |  0.0015 | 2.2593 | -15.02   |      0.5287 |
        | 2024 | -0.001  | 2.1365 |  -3.1027 |      0.5657 |
        | 2025 |  0.0006 | 1.8989 |  -1.3408 |      0.6766 |
        """
        check_option("method", method, ("treynor_mazuy", "henriksson_merton"))

        timing_model = (
            performance_model.get_treynor_mazuy_model
            if method == "treynor_mazuy"
            else performance_model.get_henriksson_merton_model
        )

        period = period if period else "quarterly" if self._quarterly else "yearly"
        excess_return = self._get_column(period, "Excess Return", within_period=True)
        benchmark_excess_return = self._get_column(
            period, "Excess Return", within_period=True, benchmark=True
        )

        logger.info("Calculating the %s Market Timing Model", method)

        regression_results: dict[str, pd.DataFrame] = {}

        for ticker in self._tickers_with_returns:
            ticker_results: dict = {}
            paired = pair_returns(
                asset=excess_return[ticker], market=benchmark_excess_return
            )

            for sub_period in excess_return.index.get_level_values(0).unique():
                period_returns = paired.loc[sub_period]

                result, _ = timing_model(
                    period_returns["asset"], period_returns["market"]
                )
                ticker_results[sub_period] = result

            regression_results[ticker] = pd.DataFrame.from_dict(
                ticker_results, orient="index"
            )

        market_timing_model = pd.concat(regression_results, axis=1)

        if excess_return.empty:
            no_returns = pd.Series(dtype=float)
            statistics = timing_model(no_returns, no_returns)[0]
            market_timing_model = empty_statistics(excess_return, statistics.keys())

        return finalize_dataset(
            dataset=market_timing_model,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_factor_analysis(
        self,
        metrics: str | list[str] | pd.DataFrame = "all",
        period: str = "monthly",
        horizons: list[int] | int | None = None,
        quantiles: int = 5,
        periods_apart: int = 1,
        detail: str | None = None,
        column: str | None = None,
        group: str | dict | None = None,
        demeaned: bool = False,
        binning: str = "quantile",
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Calculate the factor analysis (predictive power) of the performance metrics, or of a factor of your own:
        whether the tickers that score high on a metric go on to return more than those that score low.

        A factor analysis tests whether a metric predicts returns: whether the tickers that score high on it go on
        to return more than those that score low. Per period, the information coefficient (IC) is the Spearman rank
        correlation between the metric of the tickers in the period and their return over the following horizon:
        1 means the metric ranks the later returns perfectly, -1 in reverse and 0 that it says nothing about them.
        The IC measures skill in Grinold and Kahn's fundamental law of active management, IR ≈ IC × √breadth: a
        small but consistent IC across many tickers and periods gives a high information ratio.

        Next to the IC, the analysis builds a factor-weighted long-short portfolio, long the tickers with a high
        metric and short those with a low one, and measures its alpha and beta against the equally weighted
        tickers, the spread between the highest and the lowest quantile and how quickly the quantiles turn over.

        The formula for the factor analysis is as follows:

        - IC_t = Spearman(f_{i,t}, R_{i,t})
        - w_{i,t} = (f_{i,t} - mean(f_t)) / sum(j=1..N, abs(f_{j,t} - mean(f_t)))
        - R_F(t) = sum(i=1..N, w_{i,t} * R_{i,t})
        - R_F(t) = alpha + beta * R_U(t) + epsilon(t)
        - Annualized Alpha = (1 + alpha)^(P / h) - 1
        - Mean Return per Period = (1 + Mean Return)^(1 / h) - 1

        Where $$f_{i,t}$$ is the factor of ticker i at period t, $$R_{i,t}$$ its forward return from t over the horizon h,
        Spearman the rank correlation over the N tickers (the information coefficient IC), $$w_{i,t}$$ the weight of the
        factor-weighted portfolio with return $$R_F$$, $$R_U$$ the mean return of the equally weighted tickers, $$alpha$$
        and $$beta$$ the least squares intercept and slope and P the number of periods in a year. The demeaned return is
        $$R_{i,t}$$ less the mean return over the tickers of the group of i (all tickers without groups). The Standard
        Error of a quantile is the standard deviation $$sigma$$ of its returns over the T periods divided by $$sqrt(T)$$,
        and the Standard Error per Period divides it by $$sqrt(h)$$.

        A positive Information Coefficient means that tickers with a higher value of the factor tended to earn higher
        forward returns over the horizon, and a positive alpha of the factor-weighted portfolio over the equally weighted
        tickers means the factor paid in the sample. Read the IC period by period, as a single period is noisy, and
        judge the quantile returns by their Standard Error, the standard deviation of their returns over the periods
        divided by the square root of their number. The alpha ignores costs, and the weights can be dominated by a few
        extreme values of the factor.

        Shares similar logic:
        - alphalens, factor_information_coefficient: https://github.com/stefan-jansen/alphalens-reloaded/blob/v0.4.4/src/alphalens/performance.py#L28
        - alphalens, factor_returns: https://github.com/stefan-jansen/alphalens-reloaded/blob/v0.4.4/src/alphalens/performance.py#L210
        - alphalens, mean_return_by_quantile: https://github.com/stefan-jansen/alphalens-reloaded/blob/v0.4.4/src/alphalens/performance.py#L461

        Args:
            metrics (str | list[str] | pd.DataFrame): A performance method name with a value per ticker and
                period, e.g. "get_sharpe_ratio", a list of them, "all", or a factor of your own
                as a DataFrame. "all" holds the returns, excess return, beta, Sharpe, Sortino,
                Treynor and information ratios, tracking error, Jensen's alpha, Calmar and
                Omega ratios and the win rate. Defaults to "all".
            period (str, optional): The frequency at which the metrics are measured and
                evaluated. Options are: "weekly", "monthly", "quarterly", "yearly". Each metric is calculated
                within each period from that period's daily returns, so use monthly or longer
                for enough returns per period. Defaults to "monthly".
            horizons (list[int] | int | None, optional): The number of periods the forward
                returns cover. Defaults to None, which uses about a period, a quarter and a
                year ahead (1, 3 and 12 months for monthly).
            quantiles (int, optional): The number of quantiles the tickers are sorted into per
                period. Defaults to 5.
            periods_apart (int, optional): The number of periods between the dates the
                quantile turnover and the rank autocorrelation compare. Defaults to 1.
            detail (str | None, optional): Returns one part of the analysis of a single metric
                instead of the summary: "information_coefficient" (per period and horizon),
                "information_coefficient_by_month" or "information_coefficient_by_year" (the mean IC
                per calendar month or year), "group_information_coefficient" (the IC statistics
                within each group, needs group), "quantile_returns" (the mean forward return per
                quantile and horizon), "quantile_returns_by_date" (per period),
                "quantile_return_statistics" (the mean, its standard error and both per single
                period), "quantile_statistics" (the range, mean and count of the factor values in
                each quantile), "quantile_turnover" (per period and quantile),
                "rank_autocorrelation" (per period), "factor_weights" (the weights of the
                factor-weighted long-short portfolio per period and ticker), "factor_returns" (its
                return per period and horizon), "cumulative_returns" (the growth of 1 in it and in
                each quantile) or "event_returns" (the mean price path of each quantile from the
                longest horizon before to the longest horizon after the periods it is formed).
                Defaults to None.
            column (str | None, optional): The output to use of a metric with several.
                Defaults to None, which uses the first.
            group (str | dict | None, optional): The group of each ticker for the group options:
                "sector" or "industry" (or another company profile item) from the company profiles
                of Financial Modeling Prep, or a dictionary of tickers and their groups. Defaults to
                None.
            demeaned (bool, optional): Whether to compare the forward returns with the mean of
                the tickers in each period, or with group with the mean of the ticker's group:
                a group-neutral analysis, in which the IC is group-adjusted and the
                factor-weighted portfolio neutral within each group. Without group the IC
                stays the same, as subtracting one mean from every ticker keeps their ranks.
                Defaults to False.
            binning (str, optional): How the tickers are sorted into quantiles per period. Options are:
                "quantile" (equally sized), "equal_width" (bins of equal width between the lowest
                and highest value), "zero_aware" (half of the quantiles for the negative and half
                for the zero and positive values, for a signal centred on zero; needs an even number
                of quantiles), "group" (equally sized within each group, needs group). Defaults to
                "quantile".
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None, which uses the Toolkit's rounding.
            **kwargs: Parameters passed to the metrics that take them, e.g. alpha=0.05.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The summary per metric and horizon, or with detail that part of the
            analysis of the metric.

        Notes:
            - The IC is reported as measured: short-term reversal, where last month's
              winners go on to lag, shows as a negative IC for the monthly return. Read the
              sign as the direction of the relationship.
            - The cross-section is the tickers of the Toolkit, so use at least ten and
              preferably twenty or more for a meaningful rank correlation and quantiles.
            - A horizon longer than one period makes consecutive returns overlap, which
              inflates the t-statistic; judge those horizons by their mean IC and IC
              information ratio.
            - The groups from the company profiles are today's sector or industry, applied
              to every period.
            - The factor-weighted portfolio is long-short: its weights sum to zero and their
              absolute values to one. A horizon longer than one period makes its returns
              overlap too, so its alpha and beta are averages rather than tests.
            - The cumulative returns split the capital over as many portfolios as the horizon
              has periods, started on consecutive periods and each rebalanced once per
              horizon; a value shows when its holding period ends, so the series starts at 1.
            - The IC is that of Grinold, R.C. and Kahn, R.N. (2000). "Active Portfolio
              Management." 2nd ed. McGraw-Hill; the factor-weighted portfolio, the demeaned
              and group-neutral returns that of Qian, E., Hua, R. and Sorensen, E. (2007).
              "Quantitative Equity Portfolio Management." Chapman & Hall/CRC; the alpha that
              of Jensen, M.C. (1968). "The Performance of Mutual Funds in the Period
              1945-1964." Journal of Finance 23(2); the event returns follow MacKinlay, A.C.
              (1997). "Event Studies in Economics and Finance." Journal of Economic Literature
              35(1).
            - The top minus bottom spread of alphalens (Stefan Jansen's alphalens-reloaded)
              is half of the one here (a gross exposure of one rather than two), it
              drops a period and ticker without every horizon's return where each horizon
              here uses its own, and its event returns average the single-period returns at
              each offset where these are the price paths rebased to the period itself.
            - The summary has a row per metric and horizon with the mean IC, its standard deviation, the
              IC information ratio (mean divided by standard deviation), the t-statistic of the mean with
              its p-value, the skewness and excess kurtosis of the IC, the share of periods with a
              positive IC, the number of periods, the top minus bottom spread (the mean forward return of
              the highest quantile minus that of the lowest), the annualized alpha and the beta of the
              factor-weighted long-short portfolio against the equally weighted tickers, the mean turnover
              of the top and bottom quantiles and the mean rank autocorrelation of the metric from one
              period to the next. With detail, it returns one part of the analysis per period, quantile or
              group for a single metric.
            - Each metric is measured within each period (e.g. the volatility of a month's daily
              returns) and compared with the returns from the close of the period's last trading day
              onwards, using the dividend and split adjusted close, so a metric never overlaps the
              returns it is compared with. Each ticker keeps its own history: a ticker without a
              value or a return in a period is left out of that period only.
            - A factor of your own is a DataFrame with the dates as index and the tickers as
              columns, applied from each date on, or with the tickers as index and periods as
              columns, applied from the end of each period. Make sure each value was known on the
              date it is given for, or the analysis looks ahead.

        Also known as: information coefficient analysis, IC analysis.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "JNJ",
             "XOM", "PG", "KO", "WMT", "V", "UNH", "HD", "CVX"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        # Momentum: the return over the previous twelve months, without the latest month.
        prices = toolkit.get_historical_data()["Adj Close"]
        momentum = (prices.shift(21) / prices.shift(252) - 1).drop(columns="Benchmark")

        toolkit.performance.get_factor_analysis(momentum, horizons=[1, 12])
        ```

        Which returns:

        |               |           |   Mean IC |   IC Standard Deviation |   IC Information Ratio |   t-Statistic |   P-Value |   IC Skewness |   IC Kurtosis |   Positive Share |   Observations |   Top Minus Bottom |   Annualized Alpha |   Beta |   Quantile Turnover |   Rank Autocorrelation |
        |:--------------|:----------|----------:|------------------------:|-----------------------:|--------------:|----------:|--------------:|--------------:|-----------------:|---------------:|-------------------:|-------------------:|-------:|--------------------:|-----------------------:|
        | Custom Factor | 1 Month   |     0.018 |                  0.374  |                 0.0481 |        0.4979 |    0.6196 |       -0.2886 |       -0.6254 |           0.4953 |            107 |             0.004  |             0.0648 | 0.0264 |              0.2391 |                 0.8821 |
        | Custom Factor | 12 Months |     0.112 |                  0.4193 |                 0.2672 |        2.6176 |    0.0103 |       -0.4194 |       -0.2815 |           0.5729 |             96 |             0.0194 |             0.0152 | 0.1641 |              0.2391 |                 0.8821 |
        """
        if isinstance(metrics, pd.DataFrame):
            factors = {
                "Custom Factor": factor_model.to_daily_factor(
                    metrics, self._tickers, column
                )
            }
        else:
            factors = factor_model.get_daily_factors(
                self,
                factor_model.select_metrics(metrics, FACTOR_COLLECTIONS),
                kwargs,
                {"period": period, "within_period": True},
                self._tickers,
                column,
            )
        result = factor_model.get_factor_analysis(
            factors,
            self._historical_data["daily"]["Adj Close"],
            period,
            horizons,
            quantiles,
            periods_apart,
            detail,
            self._start_date,
            self._end_date,
            returns=self._historical_data["daily"].get("Return"),
            binning=binning,
            demeaned=demeaned,
            groups=factor_model.get_groups(group, self._profile_source, self._tickers),
        )

        return apply_rounding(
            result, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    def get_sharpe_ratio_standard_error(
        self,
        period: str | None = None,
        method: str = "iid",
        lags: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the standard error of the Sharpe ratio: how far the measured Sharpe ratio may
        lie from the true one.

        The standard error of the Sharpe ratio shows how precisely a Sharpe ratio is known. A Sharpe ratio measured
        over a year of daily returns is an estimate, and roughly 95% of the time the true ratio lies within two
        standard errors of it. It depends on the length of the sample and on the shape of the returns.

        The formulas for the standard error of the Sharpe ratio are as follows:

        - SE = sqrt((1 + SR^2 / 2) / n)
        - SE = sqrt((1 - gamma_3 * SR + (gamma_4 - 1) / 4 * SR^2) / (n - 1))
        - SE = sqrt(D' * Sigma * D / n)

        Where SR is the Sharpe ratio of one observation (the Sharpe ratio without annualizing) and n the number of
        observations. The first line is for normally and independently distributed returns (Lo, 2002, equation 9). The
        second is for independent but skewed and fat-tailed returns, with $$gamma_3$$ the skewness and $$gamma_4$$ the
        non-excess (raw) kurtosis (Mertens, 2002; the standard error inside the Probabilistic Sharpe Ratio of
        Bailey and López de Prado, 2012). The third (GMM) is for returns that may also be serially correlated
        and heteroskedastic (Lo, 2002, Appendix): with the parameters $$mu$$ and $$sigma^2$$ and $$g = mu / sigma$$, D
        is the gradient of g in them, with the elements $$1 / sigma$$ and $$-mu / (2 * sigma^3)$$, and Sigma the Newey
        and West (1987) long-run covariance of the moment conditions $$r_t - mu$$ and $$(r_t - mu)^2 - sigma^2$$.

        Negative skewness, fat tails and positive autocorrelation all widen the standard error, so
        the same Sharpe ratio is then less certain.

        For more information about the method, see the following papers:

        - Lo, A.W. (2002). "The Statistics of Sharpe Ratios." Financial Analysts Journal, 58(4),
        36-52.
        - Mertens, E. (2002). "Comments on Variance of the IID Estimator in Lo (2002)." Working
        Paper, University of Basel.
        - Bailey, D.H., & López de Prado, M. (2012). "The Sharpe Ratio Efficient Frontier."
        Journal of Risk, 15(2), 3-44.
        - Newey, W.K., & West, K.D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity
        and Autocorrelation Consistent Covariance Matrix." Econometrica, 55(3), 703-708.

        Also known as: Sharpe ratio confidence interval, Sharpe ratio estimation error.

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            method (str, optional): The standard error, as described above. Options are: "iid" (independent
                normal returns), "non_normal" (independent skewed and fat-tailed returns), "gmm" (serially
                correlated and heteroskedastic returns). Defaults to "iid".
            lags (int, optional): The number of lags in the Newey-West covariance, only used
                when method="gmm". Defaults to None, which uses the Newey and West (1994) rule
                floor(4 * (n / 100)^(2/9)), 4 for a year of daily returns.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the standard errors. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The standard error of the Sharpe ratio per period.

        Notes:
        - The Sharpe ratio is computed from the daily excess returns within each period, as in
        `get_sharpe_ratio`; the daily period needs intraday data (initialise the Toolkit with an
        intraday period).
        - The non-normal error uses the bias-corrected sample skewness and kurtosis, as
        the Probabilistic Sharpe Ratio of `get_sharpe_ratio` does; the GMM error uses the moments of
        GMM (σ² with 1 / n).
        - The standard error is on the scale of the Sharpe ratio of one observation, the Sharpe ratio of
        `get_sharpe_ratio` without annualizing; multiply by $$sqrt(252)$$ to compare it with a Sharpe ratio annualized
        by $$sqrt(252)$$ (exact for the independent normal and non-normal errors, a rescaling of the same estimate
        for the GMM error).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "TLT", "GLD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.performance.get_sharpe_ratio_standard_error(method="gmm")
        ```

        Which returns:

        | Date   |    SPY |    TLT |    GLD |   BTCUSD |
        |:-------|-------:|-------:|-------:|---------:|
        | 2021   | 0.0586 | 0.0584 | 0.0634 |   0.0506 |
        | 2022   | 0.0602 | 0.0567 | 0.0624 |   0.0497 |
        | 2023   | 0.0635 | 0.0564 | 0.0609 |   0.0533 |
        | 2024   | 0.0645 | 0.0629 | 0.0617 |   0.0506 |
        | 2025   | 0.0554 | 0.0611 | 0.0623 |   0.047  |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        standard_error = performance_model.get_sharpe_ratio_standard_error(
            self._get_column(period, "Excess Return", within_period=True),
            method=method,
            lags=lags,
        )

        return finalize_dataset(
            dataset=standard_error,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_sharpe_ratio_difference_test(
        self,
        period: str | None = None,
        method: str = "memmel",
        lags: int | None = None,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Test whether the Sharpe ratio of each asset differs from that of the benchmark: is the difference in
        risk-adjusted return more than the estimation error of two Sharpe ratios measured on the same dates?

        A Sharpe ratio difference test asks whether two Sharpe ratios differ by more than their estimation error. Two
        Sharpe ratios measured over a year of daily returns are both estimates, and because two assets in the same
        market move together, their estimation errors are correlated. Comparing the two separate standard errors ignores
        that correlation, so the test needs the standard error of their difference, measured on the same dates. The null
        hypothesis is that the two true Sharpe ratios are equal; a low p-value rejects it, and the sign of the Sharpe
        Difference says which of the two is higher. With a year of daily returns the standard error of a Sharpe ratio is
        large, so a difference has to be large to be significant.

        The Jobson-Korkie-Memmel Test (JKM test) is the test of Jobson and Korkie (1981) with the correction of Memmel
        (2003): the standard error of the difference of two Sharpe ratios for independent, jointly normal returns. Jobson
        and Korkie derived that standard error by the delta method; Memmel found an error in their formula and gave the
        corrected one, which is the one in use.

        The formula for the Jobson-Korkie-Memmel Test is as follows:

        - z = (SR_a - SR_b) / sqrt((2 - 2 * rho + (SR_a^2 + SR_b^2 - 2 * SR_a * SR_b * rho^2) / 2) / n)
        - P Value = 2 * (1 - Phi(abs(z)))

        Where $$SR_a$$ and $$SR_b$$ are the Sharpe ratios of one return of the asset and the benchmark (the mean excess
        return over its standard deviation), $$rho$$ the correlation of their excess returns, n the number of dates both
        have an excess return and $$Phi$$ the standard normal distribution function. The more the two move together, the
        smaller the standard error and the easier a difference is to detect. It assumes independent normal returns, and
        Ledoit and Wolf (2008) showed that it rejects too often when returns have fat tails or are serially correlated, as
        daily returns usually are.

        The Ledoit-Wolf Test of Ledoit and Wolf (2008) uses a heteroskedasticity and autocorrelation consistent (HAC)
        standard error, so that it stays valid for fat-tailed and serially correlated returns. It works from four moments
        of the two excess return series, their means and the means of their squares, and gets the standard error of the
        difference by the delta method from the long-run covariance of those moments.

        The formula for the Ledoit-Wolf Test starts from the difference Delta of the two Sharpe ratios, written in the
        means $$mu_a$$ and $$mu_b$$ of the excess returns of the asset and the benchmark and the means $$gamma_a$$ and
        $$gamma_b$$ of their squares:

        - Delta = mu_a / sqrt(gamma_a - mu_a^2) - mu_b / sqrt(gamma_b - mu_b^2)

        The delta method needs the gradient G of Delta in those four moments, with the elements $$gamma_a / c_a$$,
        $$-gamma_b / c_b$$, $$-mu_a / (2 * c_a)$$ and $$mu_b / (2 * c_b)$$, with $$c_a = (gamma_a - mu_a^2)^(3 / 2)$$ and
        $$c_b = (gamma_b - mu_b^2)^(3 / 2)$$ the cubed standard deviations.

        The moment conditions $$y_t$$ of date t, with the elements $$r_a(t) - mu_a$$, $$r_b(t) - mu_b$$,
        $$r_a(t)^2 - gamma_a$$ and $$r_b(t)^2 - gamma_b$$,
        with $$r_a$$ and $$r_b$$ the excess returns, give the autocovariances $$Gamma_j$$ at lag j over the n dates, and
        their weighted sum over L lags the long-run covariance $$Psi$$ (the Bartlett kernel of Newey and West, 1987):

        - Gamma_j = sum(t=j+1..n, y_t * y(t-j)') / n
        - Psi = n / (n - 4) * (Gamma_0 + sum(j=1..L, (1 - j / (L + 1)) * (Gamma_j + Gamma_j')))

        The test statistic divides the difference by its standard error, and the p-value follows from the standard normal
        distribution function $$Phi$$:

        - z = Delta / sqrt(G' * Psi * G / n)
        - P Value = 2 * (1 - Phi(abs(z)))

        For independent, normal returns the Ledoit-Wolf Test and the Jobson-Korkie-Memmel Test estimate the same standard
        error as the sample grows; with fat tails or serial correlation only the Ledoit-Wolf Test keeps the chance of a
        false rejection at the chosen level.

        For more information, see the following sources:

        - Jobson-Korkie-Memmel Test: Jobson, J.D. and Korkie, B.M. (1981). "Performance Hypothesis Testing with the
        Sharpe and Treynor Measures." Journal of Finance, 36(4), 889-908.
        - Jobson-Korkie-Memmel Test: Memmel, C. (2003). "Performance Hypothesis Testing with the Sharpe Ratio." Finance
        Letters, 1, 21-23.
        - Jobson-Korkie-Memmel Test, Ledoit-Wolf Test: Ledoit, O. and Wolf, M. (2008). "Robust Performance Hypothesis
        Testing with the Sharpe Ratio." Journal of Empirical Finance, 15(5), 850-859.
        - Ledoit-Wolf Test: Newey, W.K., & West, K.D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and
        Autocorrelation Consistent Covariance Matrix." Econometrica, 55(3), 703-708.

        Also known as:
        - Jobson-Korkie-Memmel Test: JKM test, Jobson-Korkie test, Memmel test, Sharpe ratio equality test
        - Ledoit-Wolf Test: robust Sharpe ratio test, HAC Sharpe ratio test, Sharpe ratio significance test

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            method (str, optional): The test. Options are: "memmel" (Jobson-Korkie-Memmel Test, for independent
                normal returns), "ledoit_wolf" (Ledoit-Wolf Test, with a HAC standard error). Defaults to "memmel".
            lags (int, optional): The number of lags L in the Newey-West covariance, only used when
                method="ledoit_wolf". Defaults to None, which uses the Newey and West (1994) rule
                floor(4 * (n / 100)^(2/9)), 4 for a year of daily returns.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per period, for each ticker the Sharpe Difference (its Sharpe ratio minus that of the
                benchmark, of one observation), the Standard Error of the difference, the Z-Statistic and the
                P-Value.

        Notes:
        - The tests use the daily excess returns within each period, as `get_sharpe_ratio` does; the daily
        period needs intraday data (initialise the Toolkit with an intraday period). A period with fewer than five
        shared dates is NaN.
        - The Jobson-Korkie-Memmel Test takes the Sharpe ratio of one observation, the mean over the standard
        deviation with $$n - 1$$ in the denominator of the daily excess returns, as `get_sharpe_ratio` gives it before
        annualizing.
        - The Ledoit-Wolf Sharpe Difference uses standard deviations with $$1 / n$$, as the delta method of Ledoit
        and Wolf (2008) does, so it is a factor √((n − 1) / n) from the Memmel one.
        - Ledoit and Wolf (2008) use a prewhitened Quadratic Spectral kernel and also propose a studentized bootstrap;
        the Toolkit uses the Bartlett kernel of the GMM standard error of `get_sharpe_ratio_standard_error`, which
        gives the same test with another weighting of the autocovariances. RiskLabAI's `sharpe_difference_test`
        calibrates the p-value with that bootstrap instead.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            "MSFT",
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_sharpe_ratio_difference_test(method="ledoit_wolf")["MSFT"]
        ```

        Which returns:

        |      |   Sharpe Difference |   Standard Error |   Z-Statistic |   P-Value |
        |:-----|--------------------:|-----------------:|--------------:|----------:|
        | 2021 |              0.0088 |           0.0509 |        0.172  |    0.8635 |
        | 2022 |             -0.0007 |           0.0326 |       -0.0218 |    0.9826 |
        | 2023 |              0.016  |           0.0556 |        0.2875 |    0.7737 |
        | 2024 |             -0.063  |           0.046  |       -1.3711 |    0.1704 |
        | 2025 |             -0.0111 |           0.0478 |       -0.2325 |    0.8162 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        difference_test = performance_model.get_sharpe_ratio_difference_test(
            self._get_column(period, "Excess Return", within_period=True),
            self._get_column(
                period, "Excess Return", within_period=True, benchmark=True
            ),
            method=method,
            lags=lags,
        )

        # A period cut to a single date by the start or end date has no test.
        return apply_rounding(
            difference_test.loc[self._start_date : self._end_date].dropna(how="all"),
            rounding if rounding is not None else self._rounding,
        )

    @handle_portfolio
    @handle_errors
    def get_minimum_track_record_length(
        self,
        period: str | None = None,
        rolling: int | None = None,
        benchmark_sharpe_ratio: float = 0.0,
        confidence_level: float = 0.95,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Minimum Track Record Length (MinTRL): how many return observations are
        needed before the measured Sharpe ratio is, with the given confidence, above the
        benchmark Sharpe ratio.

        The Minimum Track Record Length (MinTRL) of Bailey and López de Prado (2012) is the number of return
        observations needed before a measured Sharpe ratio is, with a given confidence, above a benchmark Sharpe
        ratio. A short track record with a high Sharpe ratio can still be luck; the MinTRL says how long the record
        has to be for it not to be, taking the skewness and fat tails of the returns into account.

        The formula for the Minimum Track Record Length is as follows:

        - MinTRL = 1 + (1 - gamma_3 * SR + (gamma_4 - 1) / 4 * SR^2) * (Z_alpha / (SR - SR_star))^2

        Where SR is the Sharpe ratio of one observation (not annualized), $$SR_star$$ the benchmark
        Sharpe ratio on the same scale, $$gamma_3$$ the skewness and $$gamma_4$$ the non-excess (raw) kurtosis
        of the excess returns (3 for a normal distribution) and $$Z_alpha$$ the standard normal quantile
        at the confidence level (1.645 for 95%). With $$n = MinTRL$$ observations, the Probabilistic
        Sharpe Ratio equals the confidence level.

        Negative skewness and fat tails lengthen the record needed. When SR does not exceed SR*, no track record is
        long enough and the value is left out (NaN).

        For more information about the method, see the following paper:

        - Bailey, D.H., & López de Prado, M. (2012). "The Sharpe Ratio Efficient Frontier."
        Journal of Risk, 15(2), 3-44.

        Also known as: MinTRL, minimum track record, required track record length.

        Referenced against:
        - quantstats, smart_sharpe (with get_autocorrelation_penalty): https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1000

        Shares similar logic:
        - PerformanceAnalytics (R), MinTrackRecord: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/MinTRL.R#L49
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - quantstats, rolling_sharpe: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1030
        - PerformanceAnalytics (R), SharpeRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SharpeRatio.R#L80
        - empyrical, sharpe_ratio: https://github.com/quantopian/empyrical/blob/0.5.5/empyrical/stats.py#L652
        - quantstats, sharpe: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L938

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int, optional): The rolling window size, in observations of `period`.
                At least 2. Defaults to None, one value per period.
            benchmark_sharpe_ratio (float, optional): The benchmark Sharpe ratio SR*, on the scale
                of one observation (e.g. 1 / SQRT(252) for an annualized benchmark of 1 on daily
                returns). Defaults to 0.0, i.e. any skill at all.
            confidence_level (float, optional): The confidence level. Defaults to 0.95.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The minimum number of return observations per period.

        Notes:
        - The skewness and kurtosis are the bias-corrected sample estimates, as in
        the Probabilistic Sharpe Ratio of `get_sharpe_ratio`.
        - the daily period without a rolling window needs intraday data (initialise the Toolkit with an
          intraday period).
        - By default one MinTRL is reported per `period`, computed from the daily excess returns within that
        period, so it counts trading days (divide by 252 for years). For a rolling period, `period` sets the
        frequency of the returns and the measure is computed over a rolling window of `rolling` such returns,
        so it counts periods (e.g. months).
        - $$Z_alpha$$ is the quantile at `confidence_level`.
        - Related measures: `get_sharpe_ratio` (the Probabilistic Sharpe Ratio).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["SPY", "TLT", "GLD", "BTCUSD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
            benchmark_ticker=None,
        )

        toolkit.performance.get_minimum_track_record_length()
        ```

        Which returns:

        | Date   |      SPY |    TLT |      GLD |   BTCUSD |
        |:-------|---------:|-------:|---------:|---------:|
        | 2021   |  176.677 |        |          | 1102.59  |
        | 2023   |  282.7   | 756450 | 1474.93  |  178.459 |
        | 2024   |  320.115 |        |  380.965 |  344.55  |
        | 2025   | 1227.17  | 195222 |  134.903 |          |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        if rolling:
            excess_return = performance_model.get_excess_return(
                self._get_column(period, "Return", within_period=False),
                self._risk_free_rate_data[period][self._tickers_with_returns],
            )
            sharpe_ratio = performance_model.get_sharpe_ratio(
                excess_return, window=rolling
            )
            skewness = get_skewness(excess_return, window=rolling)
            kurtosis = get_kurtosis(excess_return, fisher=False, window=rolling)
        else:
            excess_return = self._get_column(
                period, "Excess Return", within_period=True
            )
            sharpe_ratio = performance_model.get_sharpe_ratio(excess_return)
            skewness = get_skewness(excess_return)
            kurtosis = get_kurtosis(excess_return, fisher=False)

        minimum_track_record_length = performance_model.get_minimum_track_record_length(
            sharpe_ratio=sharpe_ratio,
            benchmark_sharpe_ratio=benchmark_sharpe_ratio,
            skewness=skewness,
            kurtosis=kurtosis,
            confidence_level=confidence_level,
        )

        # Without a Sharpe ratio above the benchmark's no track record is long enough, so
        # every value is NaN and the result would otherwise be empty without a reason.
        if (
            minimum_track_record_length.isna().all().all()
            and sharpe_ratio.notna().any().any()
        ):
            logger.warning(
                "The Sharpe ratio does not exceed the benchmark Sharpe ratio of %s in any period, "  # noqa: E501
                "so no track record is long enough and the Minimum Track Record Length is empty.",  # noqa: E501
                benchmark_sharpe_ratio,
            )

        return finalize_dataset(
            dataset=minimum_track_record_length,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_coskewness(
        self,
        period: str | None = None,
        method: Literal["standardized", "residual"] = "standardized",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the co-skewness of each asset with the benchmark: how the asset's return moves
        with the squared, i.e. large, moves of the market in either direction.

        Co-skewness measures how the return of an asset moves with the squared, and so the large, moves of the market in
        either direction.

        The formulas for the standardized and the residual co-skewness are as follows:

        - Co Skewness = E((r_i - mu_i) * (r_m - mu_m)^2) / (sigma_i * sigma_m^2)
        - beta_SKD = E(epsilon_i * epsilon_m^2) / (sqrt(E(epsilon_i^2)) * E(epsilon_m^2))
        - epsilon_m = r_m - mu_m
        - r_i = alpha + beta * r_m + epsilon_i

        Where the first line is the standardized co-skewness and the second the residual co-skewness of Harvey and
        Siddique (2000), $$r_i$$ is the asset return, $$r_m$$ the benchmark return and $$epsilon_i$$ the residual of the
        regression in the last line. The residual version only looks at the part of the asset's return the market
        does not explain, so the market's own skewness does not enter through the beta. For the benchmark itself
        the standardized co-skewness is the benchmark's skewness.

        A negative Co-skewness means the asset does worse when the market makes large moves in either direction, the
        risk investors are paid to bear, and a positive one means it does better then (Kraus and Litzenberger, 1976;
        Harvey and Siddique, 2000). The residual version is the one to read for skewness beyond the market beta, as it
        removes what the beta already explains.

        For more information about the method, see the following papers:

        - Harvey, C.R., & Siddique, A. (2000). "Conditional Skewness in Asset Pricing Tests."
        Journal of Finance, 55(3), 1263-1295.
        - Kraus, A., & Litzenberger, R.H. (1976). "Skewness Preference and the Valuation of Risk
        Assets." Journal of Finance, 31(4), 1085-1100.

        Also known as: coskewness, systematic skewness, co-skewness beta.

        Shares similar logic:
        - PerformanceAnalytics (R), CoSkewness: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CoMoments.R#L391

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            method (str, optional): The co-moment, as described above. Options are: "standardized" (the
                standardized co-moment), "residual" (the residual co-moment). Defaults to "standardized".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The co-skewness of each asset with the benchmark per period.

        Notes:
        - The returns are the total returns (Adj Close), as for `get_beta`; the risk free rate,
        nearly constant within a period, drops out with the means.
        - The daily period needs intraday data (initialise the Toolkit with an intraday period).
        - By default one value is reported per `period`, computed from the daily returns within that period on
        the dates both the asset and the benchmark have a return, each since the previous date both traded, as for
        `get_beta`. The expectations are population moments (1 / n), so σ_i and σ_m use 1 / n as well and the
        measure does not depend on the scale of the returns.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_coskewness()
        ```

        Which returns:

        | Date   |    AAPL |    MSFT |     TLT |     GLD |
        |:-------|--------:|--------:|--------:|--------:|
        | 2021   | -0.1206 | -0.1721 | -0.0689 | -0.0976 |
        | 2022   |  0.1055 |  0.0896 |  0.1361 |  0.0849 |
        | 2023   |  0.1245 |  0.0858 |  0.0815 |  0.0598 |
        | 2024   | -0.423  | -0.601  | -0.0008 | -0.4175 |
        | 2025   |  1.401  |  1.4239 |  0.264  |  0.6821 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        coskewness = performance_model.get_coskewness(
            self._get_column(period, "Return", within_period=True),
            self._get_column(period, "Return", within_period=True, benchmark=True),
            method=method,
        )

        return finalize_dataset(
            dataset=coskewness,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_cokurtosis(
        self,
        period: str | None = None,
        method: Literal["standardized", "residual"] = "standardized",
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the co-kurtosis of each asset with the benchmark: how the asset's return moves
        with the cubed moves of the market, i.e. how much it shares the market's extreme moves.

        Co-kurtosis measures how the return of an asset moves with the cubed moves of the market, and so how much it
        shares the market's extreme moves.

        The formulas for the standardized and the residual co-kurtosis are as follows:

        - Co Kurtosis = E((r_i - mu_i) * (r_m - mu_m)^3) / (sigma_i * sigma_m^3)
        - Residual Co Kurtosis = E(epsilon_i * epsilon_m^3) / (sqrt(E(epsilon_i^2)) * E(epsilon_m^2)^(3 / 2))
        - epsilon_m = r_m - mu_m
        - r_i = alpha + beta * r_m + epsilon_i

        Where the first line is the standardized co-kurtosis and the second the residual co-kurtosis, $$r_i$$ is the
        asset return, $$r_m$$ the benchmark return and $$epsilon_i$$ the residual of the regression in the last line, the
        residual form Harvey and Siddique (2000) use for co-skewness. For the benchmark itself the standardized
        co-kurtosis is the benchmark's non-excess kurtosis (3 for normal returns); for an asset with a correlation
        ρ to normally distributed market returns it is 3ρ.

        Compare the Co-kurtosis with 3 times the correlation with the market, its value for normal returns: above that,
        the asset's large moves line up with the market's large moves more than normal returns would, which amplifies
        the market in its tails, and below it they line up less. Dittmar (2002) shows that investors who dislike
        kurtosis demand a higher return for holding such an asset. The residual version isolates the tail behaviour that
        the market beta does not explain, so it is the one to read for tail risk beyond the beta.

        For more information about the method, see the following papers:

        - Dittmar, R.F. (2002). "Nonlinear Pricing Kernels, Kurtosis Preference, and Evidence
        from the Cross Section of Equity Returns." Journal of Finance, 57(1), 369-403.
        - Harvey, C.R., & Siddique, A. (2000). "Conditional Skewness in Asset Pricing Tests."
        Journal of Finance, 55(3), 1263-1295.

        Also known as: cokurtosis, systematic kurtosis, co-kurtosis beta.

        Shares similar logic:
        - PerformanceAnalytics (R), CoKurtosis: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/CoMoments.R#L466

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            method (str, optional): The co-moment, as described above. Options are: "standardized" (the
                standardized co-moment), "residual" (the residual co-moment). Defaults to "standardized".
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The co-kurtosis of each asset with the benchmark per period.

        Notes:
        - The returns are the total returns (Adj Close), as for `get_beta`; the risk free rate,
        nearly constant within a period, drops out with the means.
        - The daily period needs intraday data (initialise the Toolkit with an intraday period).
        - By default one value is reported per `period`, computed from the daily returns within that period on
        the dates both the asset and the benchmark have a return, each since the previous date both traded, as for
        `get_beta`. The expectations are population moments (1 / n), so σ_i and σ_m use 1 / n as well.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_cokurtosis()
        ```

        Which returns:

        | Date   |    AAPL |    MSFT |     TLT |    GLD |
        |:-------|--------:|--------:|--------:|-------:|
        | 2021   |  2.3168 |  2.43   | -0.3603 | 0.7633 |
        | 2022   |  3.0308 |  2.939  |  0.643  | 1.1715 |
        | 2023   |  2.0728 |  1.5921 |  0.3743 | 0.0192 |
        | 2024   |  2.5057 |  3.5358 | -0.2681 | 1.2684 |
        | 2025   | 22.5333 | 18.9582 |  1.7081 | 7.2891 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        cokurtosis = performance_model.get_cokurtosis(
            self._get_column(period, "Return", within_period=True),
            self._get_column(period, "Return", within_period=True, benchmark=True),
            method=method,
        )

        return finalize_dataset(
            dataset=cokurtosis,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_serenity_index(
        self,
        period: str | None = None,
        rolling: int | None = None,
        alpha: float = 0.05,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Serenity Index (Serenity Ratio) of an investment portfolio or asset, KeyQuant's
        excess return per unit of drawdown risk: the Ulcer Performance Index, penalized further when the
        worst drawdowns are deep compared to the volatility of the returns.

        The Serenity Index of KeyQuant (2017) measures the excess return per unit of drawdown risk. It starts from
        the Ulcer Performance Index, with Martin's Ulcer Index as the measure of drawdown risk, and penalizes it
        further through the Pitfall Indicator when the worst drawdowns are deep compared to the volatility of the
        returns.

        The formula for the Serenity Index is as follows:

        - Ulcer Index = sqrt(mean(Drawdown_t^2))
        - Pitfall Indicator = abs(CDaR) / Volatility
        - Serenity Index = (Period Return - Risk Free Rate) / (Ulcer Index * Pitfall Indicator)

        Where each day's $$Drawdown_t$$ is measured from the highest value since the start of the period. The
        Conditional Drawdown at Risk (CDaR) is the average of the worst $$alpha$$ share of the daily drawdowns
        within the period and the volatility the standard deviation of the daily returns within the period
        scaled to the period (times the square root of the trading days in it), so the Pitfall Indicator
        counts how many standard deviations the worst drawdowns reach.

        Two assets with the same Ulcer Performance Index get a lower Serenity Index when one of them has the deeper
        tail of drawdowns.

        For more information, see the following sources:

        - KeyQuant (2017). "Assessing Performance Through Risk: Part 1." KeyQuant white paper (the Serenity
        Ratio and the Pitfall Indicator).
        - Martin, P.G., & McCann, B.B. (1989). "The Investor's Guide to Fidelity Funds." John Wiley & Sons (the
        Ulcer Index).

        Also known as: Serenity Ratio.

        Shares similar logic:
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42
        - quantstats, serenity_index: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L1906

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Serenity Index is calculated over a rolling window of this many periods across the full return
                history instead of per `period`. At least 2. Defaults to None.
            alpha (float, optional): The share of the worst drawdowns the Conditional Drawdown at Risk averages.
                Defaults to 0.05.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Serenity Index values.

        Notes:
        - quantstats' `serenity_index` divides the sum of the daily returns (not the compounded excess return)
        by its Ulcer Index (the root of the summed squared drawdowns over $$n - 1$$ observations) times a Pitfall
        Indicator built from the gaussian expected shortfall of the drawdown series and the daily (not period)
        standard deviation, over the whole history. The Toolkit follows KeyQuant's definition with its own
        Ulcer Index, historical Conditional Drawdown at Risk and volatility per period, so the values differ
        from quantstats; with quantstats' components the formula gives its value (to 1e-12).
        - A period without a drawdown leaves the index undefined (NaN).
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the index is
        computed over a rolling window of `rolling` such returns: the excess return of the window, compounded
        and less the risk free rate compounded over the same periods, the Ulcer Index and Conditional Drawdown
        at Risk of the window (from a wealth of 1 at its start) and the volatility of its returns scaled to
        the window with the square root of `rolling`.
        - Related measures: `get_ulcer_performance_index`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_serenity_index()
        ```

        Which returns:

        | Date   |    AAPL |    MSFT |      KO |
        |:-------|--------:|--------:|--------:|
        | 2022   | -2.3292 | -1.5965 |  1.6427 |
        | 2023   | 12.9384 | 21.2541 | -1.0582 |
        | 2024   |  6.842  |  1.8838 |  0.7925 |
        | 2025   |  0.5514 |  2.0173 |  4.7907 |
        """
        validate_alpha(alpha)
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        period_returns = self._get_column(period, "Return", within_period=False)

        if rolling:
            serenity_index = performance_model.get_serenity_index(
                self._get_window_return(period_returns, period, rolling, excess=True),
                get_ui(period_returns, rolling=None, window_size=rolling),
                get_conditional_drawdown_at_risk(period_returns, alpha, window=rolling),
                # The Volatility over the window, as that of a period from its daily returns.
                get_volatility(period_returns, period, window=rolling)
                * np.sqrt(rolling),
            )
        else:
            returns = self._get_column(period, "Return", within_period=True)
            excess_return = performance_model.get_excess_return(
                period_returns,
                self._risk_free_rate_data[period][period_returns.columns],
            )
            serenity_index = performance_model.get_serenity_index(
                excess_return,
                get_ui(returns, rolling=None),
                get_conditional_drawdown_at_risk(returns, alpha),
                get_volatility(
                    self._get_column("daily", "Return", within_period=False), period
                ),
            )

        return finalize_dataset(
            dataset=serenity_index,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_risk_measure_ratio(
        self,
        period: str | None = None,
        risk_measure: str = "cvar",
        within_period: bool = True,
        rolling: int | None = None,
        alpha: float = 0.05,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the mean excess return per unit of any risk measure of the risk module: the Sharpe ratio
        with a tail, deviation or drawdown measure in place of the standard deviation.

        A risk measure ratio generalizes the Sharpe ratio: it divides the mean excess return by a measure of risk
        other than the standard deviation, such as a tail, deviation or drawdown measure. Each measure captures a
        different kind of risk, so the ratio judges the return against the risk that matters most to an investor,
        such as the tail losses for one who fears crashes or the drawdowns for one who has to stay invested.

        The formula for the risk measure ratio is as follows:

        - Risk Measure Ratio = Mean(Daily Return - Daily Risk Free Rate) / Risk Measure(Daily Returns)

        Where the risk measures are those of the risk module, each taken as a positive number:

        - Value at Risk: the historical Value at Risk, the alpha quantile of the returns.
        - Conditional Value at Risk: the historical Conditional Value at Risk (Expected Shortfall), the mean of the
          returns at or below it (the Conditional Sharpe or STARR ratio).
        - Entropic Value at Risk: the historical Entropic Value at Risk.
        - Entropic Risk Measure: the Entropic Risk Measure with a risk aversion of 1.
        - Worst Realization: the Worst Realization, the lowest return.
        - Mean Absolute Deviation: the Mean Absolute Deviation from the mean.
        - Lower Partial Moment: the first Lower Partial Moment below the mean, $$mean(max(Mean - Return, 0))$$.
        - Gini Mean Difference: the Gini Mean Difference.
        - Maximum Drawdown: the Maximum Drawdown (a Calmar ratio).
        - Average Drawdown: the Average Drawdown over every day.
        - Drawdown at Risk, Conditional Drawdown at Risk and Entropic Drawdown at Risk: the three drawdown
          measures at alpha.
        - Ulcer Index: the Ulcer Index, the root mean square drawdown.

        A higher ratio means more excess return per unit of the chosen risk. The ratio is per day and not
        annualized, so compare it only with ratios of the same measure and
        frequency.

        For more information, see the following sources:

        - Cajas, D. (2021). "Riskfolio-Lib: Portfolio Optimization in Python", the risk-adjusted return
        ratios.
        - Gregoriou, G.N., & Gueyie, J.P. (2003). "Risk-Adjusted Performance of Funds of Hedge Funds Using a
        Modified Sharpe Ratio." Journal of Wealth Management, 6(3), 77-83.

        Also known as: generalized Sharpe ratio.

        Referenced against:
        - skfolio, RatioMeasure: https://skfolio.org/generated/skfolio.measures.RatioMeasure.html

        Shares similar logic:
        - Riskfolio-Lib, Sharpe: https://riskfolio-lib.readthedocs.io/en/latest/riskfoliolib/risk.html#RiskFunctions.Sharpe
        - PerformanceAnalytics (R), SharpeRatio (VaR and ES): https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SharpeRatio.R#L80
        - PerformanceAnalytics (R), Return.excess: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/Return.excess.R#L42

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            risk_measure (str, optional): The risk measure, as described above. Options are: "var", "cvar",
                "evar", "erm", "worst", "mad", "lpm", "gmd", "max_drawdown", "average_drawdown", "dar", "cdar",
                "edar", "ulcer". Defaults to "cvar".
            within_period (bool, optional): Whether to calculate the ratio from the daily returns within each
                period, or from the returns of `period` over the whole history (one value per ticker).
                Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                ratio is calculated over a rolling window of this many periods across the full return history
                instead of per `period`. At least 2. Defaults to None.
            alpha (float, optional): The tail probability of the VaR, CVaR, EVaR, ERM, DaR, CDaR and EDaR.
                Defaults to 0.05.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | pd.Series: The ratio per period and ticker, or per ticker with within_period=False.

        Notes:
        - The ratio agrees with skfolio's ratio measures where the risk measures are estimated alike: with the mean
        absolute deviation, the first lower partial moment, the worst realization, the Gini mean difference,
        the Entropic Value at Risk, the Entropic Risk Measure and, on the drawdowns, the maximum and average
        drawdown, the Ulcer Index and the Entropic Drawdown at Risk. skfolio measures the drawdowns without
        compounding by default, the Toolkit compounds them. The historical Value at Risk,
        Conditional Value at Risk and their drawdown versions use the interpolated quantile of the risk module,
        where skfolio takes the order statistic and the exact (Rockafellar-Uryasev) Conditional Value at Risk,
        so these differ slightly from skfolio on short samples.
        - `get_starr_ratio` divides the period excess return by the CVaR scaled to the period, `get_calmar_ratio`
        and `get_ulcer_performance_index` the period excess return by the drawdown measure; this ratio keeps the
        mean and the risk measure per day, so every risk measure is on the same scale.
        - A risk measure of 0 (e.g. no drawdown) leaves the ratio undefined (NaN).
        - The ratio is computed from the daily returns within each period (e.g. each year), with the mean and
        the risk measure per day and not annualized, as skfolio's ratio measures are. Over the whole history
        the returns of `period` over the whole history give one ratio per ticker. The drawdowns compound the
        returns and start from a wealth of 1 at the start of each period.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the ratio is
        computed over a rolling window of `rolling` such returns: the average excess return of the window over
        the risk measure of its returns.
        - The risk measures are those of `toolkit.risk`; alpha is set with `alpha`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_risk_measure_ratio(risk_measure="cdar")
        ```

        Which returns:

        |      |    AAPL |    MSFT |      KO |
        |:-----|--------:|--------:|--------:|
        | 2021 |  0.0085 |  0.025  |  0.0072 |
        | 2022 | -0.0039 | -0.0036 |  0.0024 |
        | 2023 |  0.0119 |  0.0153 | -0.0019 |
        | 2024 |  0.0073 |  0.003  |  0.0015 |
        | 2025 |  0.0017 |  0.0031 |  0.0052 |
        """
        validate_alpha(alpha)
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)

        if within_period and not rolling:
            returns = self._get_column(period, "Return", within_period=True)
            excess_returns = self._get_column(
                period, "Excess Return", within_period=True
            )
        else:
            returns = self._get_column(period, "Return", within_period=False)
            excess_returns = performance_model.get_excess_return(
                returns, self._risk_free_rate_data[period][returns.columns]
            )

        risk_measure_ratio = performance_model.get_risk_measure_ratio(
            excess_returns, returns, risk_measure, alpha, window=rolling
        )

        return finalize_dataset(
            dataset=risk_measure_ratio,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            dropna=True,
            transform=transform,
        )

    @handle_portfolio
    @handle_errors
    def get_probabilistic_momentum(
        self,
        period: str | None = None,
        rolling: int | None = None,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Probabilistic Momentum of Varadi (2014): the confidence that an asset outperforms the
        benchmark, the probability under Student's t distribution that the mean of the differences between
        their returns is above 0.

        Probabilistic Momentum, introduced by Varadi (2014), is the confidence that an asset outperforms its
        benchmark. Ordinary momentum switches to whichever of two assets did better, even when the difference is
        noise; Probabilistic Momentum asks how likely it is that the mean of the differences between their returns
        is above 0, under Student's t distribution.

        The formula for Probabilistic Momentum is as follows:

        - Information Ratio = Mean(Asset Return - Benchmark Return) / Standard Deviation(Asset Return - Benchmark Return)
        - Probabilistic Momentum = T(Information Ratio x SQRT(N), N - 1)

        Where N is the number of return differences and T the cumulative Student's t distribution with $$N - 1$$
        degrees of freedom.

        A value above 0.5 means the asset did better than the benchmark, and the more returns and the steadier the
        difference, the closer it gets to 1. Varadi switches between two assets only when the confidence passes a
        threshold such as 0.6, rather than on the sign of the return difference alone, which cuts the number of
        trades a momentum strategy makes on noise.

        For more information, see the following source:

        - Varadi, D. (2014). "Are Simple Momentum Strategies Too Dumb? Introducing Probabilistic Momentum." CSS
        Analytics, 28 January 2014.

        Also known as: probabilistic momentum, momentum confidence.

        Referenced against:
        - ffn, calc_prob_mom: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1739

        Shares similar logic:
        - PerformanceAnalytics (R), InformationRatio: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/InformationRatio.R#L32
        - quantstats, information_ratio: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L2884
        - ffn, calc_information_ratio: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1691

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            rolling (int | None, optional): The number of periods in each rolling window. At least 2. Defaults to None, which
                uses the daily returns within each period.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the ratios. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The probability, between 0 and 1, per period (or date) and ticker.

        Notes:
        - It agrees with ffn's `calc_prob_mom` of the ticker against the benchmark over the same returns.
        - The returns are compared on the dates both the ticker and the benchmark have a return, as in
        `get_information_ratio`.
        - It is computed from the daily returns within each period, or with `rolling` from the returns of
        `period` over every rolling window of that many periods (e.g. daily returns and a rolling window of 60
        for Varadi's 60-day lookback).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_probabilistic_momentum()
        ```

        Which returns:

        | Date   |   AAPL |   MSFT |     KO |
        |:-------|-------:|-------:|-------:|
        | 2021   | 0.6635 | 0.9006 | 0.2077 |
        | 2022   | 0.3459 | 0.2999 | 0.927  |
        | 2023   | 0.8956 | 0.8939 | 0.0311 |
        | 2024   | 0.6292 | 0.255  | 0.217  |
        | 2025   | 0.4214 | 0.4813 | 0.4662 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"
        check_rolling(rolling, self._historical_data, period)

        returns = self._get_column(period, "Return", within_period=not rolling)
        benchmark_returns = (
            self._get_benchmark_per_ticker(period)
            if rolling
            else self._get_column(period, "Return", within_period=True, benchmark=True)
        )

        if rolling:
            information_ratio = performance_model.get_information_ratio(
                returns, benchmark_returns, window=rolling
            )
            observations = information_ratio.notna() * float(rolling)
        else:
            information_ratio = performance_model.get_information_ratio(
                returns, benchmark_returns
            )
            observations = (
                returns.sub(benchmark_returns, axis=0).groupby(level=0).count()
            )

        probabilistic_momentum = performance_model.get_probabilistic_momentum(
            information_ratio, observations.reindex_like(information_ratio)
        )

        return finalize_dataset(
            dataset=probabilistic_momentum,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_maximum_daily_return(
        self,
        period: str = "monthly",
        top: int = 1,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate MAX, the largest daily return of each ticker within each period (or the average of the few largest):
        how lottery-like a stock is, the characteristic of Bali, Cakici and Whitelaw (2011).

        MAX, the maximum daily return of Bali, Cakici and Whitelaw (2011), measures how lottery-like a stock is: the
        largest daily return it had within a period, or the average of its few largest. Investors who like
        lottery-like payoffs overpay for stocks with extreme positive daily returns, so the stocks with the highest
        MAX in a month earned lower returns in the next month: about 1% a month less for the decile with the
        highest MAX than for the one with the lowest in the paper, a result that held after controlling for size,
        value, momentum, short-term reversal, liquidity and idiosyncratic volatility.

        The formula for MAX is as follows:

        - MAX(`top`) = sum(k=1..`top`, R_k) / `top`

        Where $$R_k$$ is the k-th largest daily return within the period and top the number of largest returns
        averaged. With a top of 1, the default, it is the largest daily return of the period; the paper also uses
        the average of the five largest daily returns of the month as a robustness check.

        A high MAX means the stock had an extreme up day within the period, which Bali, Cakici and Whitelaw read as
        lottery-like demand rather than as a trend. In the paper a high MAX went with lower returns in the following
        month, so a high value is a reason for caution, not a sign of strength. A top of 1 makes the measure sensitive
        to a single day, so compare it with the average of the top few days before drawing a conclusion.

        For more information, see the following paper:

        - Bali, T.G., Cakici, N. and Whitelaw, R.F. (2011). "Maxing Out: Stocks as Lotteries and the Cross-Section
        of Expected Returns." Journal of Financial Economics, 99(2), 427-446.

        Also known as: MAX, MAX effect.

        Args:
            period (str, optional): The period the largest daily returns are taken within. Options are: "weekly",
                "monthly", "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "monthly", as
                in the paper.
            top (int, optional): The number of largest daily returns averaged. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The MAX as a return per period and ticker.

        Notes:
        - The returns are the daily returns of the dividend-adjusted close. A period with fewer than `top` daily
        returns of a ticker is NaN.
        - The first and last period of the date range can be partial periods, with fewer days to take the largest
        return from.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2025-01-01",
            end_date="2025-06-30",
        )

        toolkit.performance.get_maximum_daily_return()
        ```

        Which returns:

        | Date    |   AAPL |   TSLA |     KO |
        |:--------|-------:|-------:|-------:|
        | 2025-01 | 0.0365 | 0.0822 | 0.0318 |
        | 2025-02 | 0.0218 | 0.0577 | 0.0473 |
        | 2025-03 | 0.0195 | 0.1193 | 0.0178 |
        | 2025-04 | 0.1533 | 0.2269 | 0.0259 |
        | 2025-05 | 0.0631 | 0.0694 | 0.0354 |
        | 2025-06 | 0.0225 | 0.0823 | 0.0131 |
        """
        check_period(period, ["weekly", "monthly", "quarterly", "yearly", "all"])

        maximum_daily_return = characteristics_model.get_maximum_daily_return(
            self._get_column("daily", "Return", within_period=False),
            period=period,
            top=top,
        )

        return finalize_dataset(
            dataset=maximum_daily_return,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_52_week_high_ratio(
        self,
        period: str = "monthly",
        window: int = 252,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the 52-Week High Ratio of each ticker: its price as a fraction of its highest price of the last
        year, how close it trades to the anchor investors compare it with, the momentum signal of George and Hwang
        (2004).

        The 52-Week High Ratio is the price of a stock as a fraction of its highest price of the last year, the
        momentum signal of George and Hwang (2004). Investors anchor on the 52-week high: near it they are
        reluctant to bid the price higher on good news, and far below it they are slow to let it fall further on
        bad news, so the news is absorbed slowly. In the paper stocks close to their 52-week high kept outperforming
        those far from it over the next 6 to 12 months, the returns did not reverse in the long run, and the ratio
        explained a large part of the profits of ordinary price momentum.

        The formula for the 52-Week High Ratio is as follows:

        - High Ratio = Close_t / Max(Close, 252)

        Where High Ratio is the 52-Week High Ratio and $$max(Close, 252)$$ the highest close of the last 252 trading days,
        day t included. The ratio is at most 1, which is a new 52-week high. Each period shows the ratio of its last
        trading day, as George and Hwang rank the stocks at the end of every month.

        For more information, see the following paper:

        - George, T.J. and Hwang, C.Y. (2004). "The 52-Week High and Momentum Investing." The Journal of Finance,
        59(5), 2145-2176.

        Also known as: 52-week high, 52WH, nearness to the 52-week high, price to 52-week high.

        Args:
            period (str, optional): The period whose last trading day is shown. Options are: "daily", "weekly",
                "monthly", "quarterly", "yearly". Defaults to "monthly".
            window (int, optional): The number of trading days of the high, at least 1. Defaults to 252, a year.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The ratio, between 0 and 1, per period and ticker.

        Notes:
        - The price is the traded close adjusted for splits but not for dividends, the price investors see and
        anchor on, as George and Hwang use the split-adjusted prices of CRSP.
        - The high is taken over each ticker's own trading days, and the first value needs `window` closes from
        the start date, so set `start_date` a year before the dates of interest.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-06-30",
        )

        toolkit.performance.get_52_week_high_ratio()
        ```

        Which returns:

        | Date    |   AAPL |   TSLA |     KO |
        |:--------|-------:|-------:|-------:|
        | 2024-12 | 0.9668 | 0.8416 | 0.8528 |
        | 2025-01 | 0.9111 | 0.8432 | 0.8695 |
        | 2025-02 | 0.9337 | 0.6106 | 0.9753 |
        | 2025-03 | 0.8576 | 0.5401 | 0.981  |
        | 2025-04 | 0.8204 | 0.588  | 0.9817 |
        | 2025-05 | 0.7754 | 0.722  | 0.9756 |
        | 2025-06 | 0.7921 | 0.662  | 0.9574 |
        """
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        prices = mask_non_trading_days(self._historical_data["daily"], "Close")[
            self._tickers_with_returns
        ]
        high_ratio = characteristics_model.get_52_week_high_ratio(prices, window=window)
        warn_about_short_histories(
            high_ratio.notna().any(),
            prices.notna().sum(),
            "52-week high",
            f"the high of the window needs {window} daily prices",
            "Pass an earlier start_date or a shorter window.",
            needed=window,
        )

        return finalize_dataset(
            dataset=factor_model.sample_by_period(high_ratio, period),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_information_discreteness(
        self,
        period: str = "monthly",
        window: int = 252,
        skip: int = 21,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Information Discreteness of each ticker: whether its momentum return of the last year came
        in many small daily moves (continuous information) or in a few large ones (discrete information), the
        "frog in the pan" measure of momentum quality of Da, Gurun and Warachka (2014).

        Information Discreteness, the "frog in the pan" measure of Da, Gurun and Warachka (2014), shows whether the
        momentum return of a stock came in many small daily moves (continuous information) or in a few large ones
        (discrete information). Investors pay less attention to a series of small changes than to a few dramatic
        ones, like the frog that does not notice the water heating slowly, so they underreact to information that
        arrives continuously. In the paper, among stocks with the same past return, momentum earned 5.94% over six
        months for those with continuous information and -2.07% for those with discrete information, and the
        profits of continuous information lasted longer.

        The formula for Information Discreteness is as follows:

        - PRET = prod(i=1..W, 1 + Return_i) - 1
        - Information Discreteness = sign(PRET) * (Negative Share - Positive Share)

        Where the product runs over the W daily returns of the formation period, the 252 trading days up to the date
        without the most recent 21 (the past 12 months without the last month, as for momentum), and the Negative Share
        and Positive Share are the shares of its daily returns below and above zero. A negative value means continuous
        information: a past winner that rose on most of its days, or a past loser that fell on most of them. Each period
        shows the value of its last trading day.

        For more information, see the following paper:

        - Da, Z., Gurun, U.G. and Warachka, M. (2014). "Frog in the Pan: Continuous Information and Momentum." The
        Review of Financial Studies, 27(7), 2171-2218.

        Also known as: ID, frog in the pan, FIP.

        Args:
            period (str, optional): The period whose last trading day is shown. Options are: "daily", "weekly",
                "monthly", "quarterly", "yearly". Defaults to "monthly".
            window (int, optional): The number of trading days back the formation period starts. Defaults to 252.
            skip (int, optional): The number of most recent trading days left out of the formation period, at
                least 0 and below `window`. Defaults to 21.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Information Discreteness, between -1 and 1, per period and ticker.

        Notes:
        - The paper uses calendar months (months t-12 to t-2); 252 and 21 trading days are the same span in
        trading days, so the measure exists on every day.
        - The returns are those of the dividend-adjusted close on each ticker's own trading days. The first value
        needs `window` daily returns from the start date, so set `start_date` a year before the dates of interest.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-06-30",
        )

        toolkit.performance.get_information_discreteness()
        ```

        Which returns:

        | Date    |    AAPL |    TSLA |      KO |
        |:--------|--------:|--------:|--------:|
        | 2025-01 | -0.1732 | -0.039  | -0.0563 |
        | 2025-02 | -0.1732 | -0.0043 | -0.0823 |
        | 2025-03 | -0.1905 |  0.0216 | -0.0909 |
        | 2025-04 | -0.1905 |  0.0043 | -0.0866 |
        | 2025-05 | -0.1732 | -0.0043 | -0.0606 |
        | 2025-06 |  0.1126 | -0.0303 | -0.0563 |
        """
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._get_column("daily", "Return", within_period=False)
        information_discreteness = characteristics_model.get_information_discreteness(
            returns,
            window=window,
            skip=skip,
        )
        warn_about_short_histories(
            information_discreteness.notna().any(),
            returns.notna().sum(),
            "information discreteness",
            f"the formation period needs {window} daily returns",
            "Pass an earlier start_date or a shorter window.",
            needed=window,
        )

        return finalize_dataset(
            dataset=factor_model.sample_by_period(information_discreteness, period),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_time_series_momentum(
        self,
        period: str = "monthly",
        window: int = 252,
        target_volatility: float = 0.4,
        center_of_mass: float = 60,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Time Series Momentum position of each ticker: long when its excess return of the last year
        was positive and short when it was negative, scaled to a target volatility, the trend signal of Moskowitz,
        Ooi and Pedersen (2012).

        Time Series Momentum, the trend signal of Moskowitz, Ooi and Pedersen (2012), takes a long position in an
        asset when its excess return of the last year was positive and a short one when it was negative, scaled to
        a target volatility.

        Where cross-sectional momentum compares assets with each other, time series momentum compares an asset
        with its own past: in the paper the excess return of the last 12 months of each of 58 futures and forwards
        (equity indices, currencies, commodities and bonds) predicted its own return of the next month, and a
        portfolio of the positions did best in extreme up and down markets. Scaling each position by the asset's
        volatility gives every asset the same risk.

        The formula for Time Series Momentum is as follows:

        - Excess Return = prod(i=1..252, 1 + Return_i) - prod(i=1..252, 1 + Risk Free Return_i)
        - sigma_t^2 = Observations per Year * sum(i=0..Infinity, (1 - delta) * delta^i * (Return(t-i) - EWMA Mean_t)^2)
        - Time Series Momentum = sign(Excess Return) * 0.4 / sigma_t

        Where the products run over the last 252 days, $$sigma_t$$ is the annualized exponentially weighted volatility of
        the daily returns, with the decay factor delta set by the center of mass $$delta / (1 - delta) = 60$$ days, the ex
        ante volatility of the paper, and 0.4 the 40% target volatility the paper scales a single position to. A
        position of 0.5 is long half the capital and -2 short twice the capital. Each period shows the position at its
        last trading day, the one held over the next period.

        For more information, see the following paper:

        - Moskowitz, T.J., Ooi, Y.H. and Pedersen, L.H. (2012). "Time Series Momentum." Journal of Financial
        Economics, 104(2), 228-250.

        Also known as: TSMOM, absolute momentum.

        Args:
            period (str, optional): The period whose last trading day is shown. Options are: "daily", "weekly",
                "monthly", "quarterly", "yearly". Defaults to "monthly", as the paper rebalances monthly.
            window (int, optional): The number of daily returns of the lookback. Defaults to 252, 12 months.
            target_volatility (float, optional): The annualized volatility a position is scaled to. Defaults to
                0.4.
            center_of_mass (float, optional): The center of mass of the exponential weights of the volatility, in
                days. Defaults to 60.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The position, as a multiple of the capital (negative for short), per period and ticker.

        Notes:
        - The volatility is annualized with the daily returns in a year of each ticker's own calendar: 252, or 365
        for one that trades every day such as a cryptocurrency (the paper uses 261 weekdays for futures).
        - The risk free return is that of the Toolkit's risk free rate over each daily return. The returns are
        those of the dividend-adjusted close, so the excess return of a stock is its total return over cash, as
        the return of a futures contract is an excess return.
        - The first value needs `window` daily returns from the start date, so set `start_date` a year before the
        dates of interest.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["QQQ", "TLT", "GLD"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-06-30",
        )

        toolkit.performance.get_time_series_momentum()
        ```

        Which returns:

        | Date    |    QQQ |     TLT |    GLD |
        |:--------|-------:|--------:|-------:|
        | 2025-01 | 2.1155 | -3.0156 | 2.6763 |
        | 2025-02 | 2.1096 | -2.884  | 2.703  |
        | 2025-03 | 1.8588 | -3.024  | 2.8193 |
        | 2025-04 | 1.1371 |  2.6146 | 2.0483 |
        | 2025-05 | 1.2718 | -2.7634 | 1.8418 |
        | 2025-06 | 1.459  | -2.8677 | 1.9456 |
        """
        check_period(period, ["daily", "weekly", "monthly", "quarterly", "yearly"])

        returns = self._get_column("daily", "Return", within_period=False)
        risk_free_returns = self._risk_free_rate_data["daily"].reindex(
            index=returns.index, columns=returns.columns
        )

        time_series_momentum = characteristics_model.get_time_series_momentum(
            returns,
            risk_free_returns,
            window=window,
            target_volatility=target_volatility,
            center_of_mass=center_of_mass,
            periods_per_year=get_observations_per_year(returns),
        )
        warn_about_short_histories(
            time_series_momentum.notna().any(),
            returns.notna().sum(),
            "time series momentum",
            f"the lookback needs {window} daily returns",
            "Pass an earlier start_date or a shorter window.",
            needed=window,
        )

        return finalize_dataset(
            dataset=factor_model.sample_by_period(time_series_momentum, period),
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    def _get_three_factors_per_period(
        self, period: str, region: str = "United States"
    ) -> pd.DataFrame:
        """
        The Fama and French three factors and the risk-free rate per month or quarter, compounded
        from the daily factors: the market return (Mkt-RF + RF) and RF are compounded and the
        market excess return is their difference; SMB and HML are compounded as returns.

        Args:
            period (str): "monthly" or "quarterly".
            region (str, optional): The region of the factors. Defaults to "United States".

        Returns:
            pd.DataFrame: The Mkt-RF, SMB, HML and RF columns per period.
        """
        daily_factors = performance_model.obtain_fama_and_french_three_factor_dataset(
            region=region
        )
        daily_factors = daily_factors.set_axis(
            to_period_index(daily_factors.index).asfreq("D"), axis=0
        )

        risk_free = performance_model.get_returns(daily_factors["RF"], period)

        return pd.DataFrame(
            {
                "Mkt-RF": performance_model.get_returns(
                    daily_factors["Mkt-RF"] + daily_factors["RF"], period
                )
                - risk_free,
                "SMB": performance_model.get_returns(daily_factors["SMB"], period),
                "HML": performance_model.get_returns(daily_factors["HML"], period),
                "RF": risk_free,
            }
        )

    @handle_errors
    def get_residual_momentum(
        self,
        region: str = "United States",
        window: int = 36,
        formation: int = 12,
        skip: int = 1,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Residual Momentum of each ticker per month: the momentum of the part of its returns that the
        Fama and French three factors do not explain, standardized by its volatility, the momentum signal of
        Blitz, Huij and Martens (2011).

        Residual Momentum, the momentum signal of Blitz, Huij and Martens (2011), is the momentum of the part of a
        stock's returns that the Fama and French three factors do not explain, standardized by its volatility.

        Ordinary momentum buys the stocks that did well, which tilts it towards whatever factors did well, and it
        suffers when those factors reverse. Ranking on the residual returns of a factor model removes
        these exposures: in the paper residual momentum earned about the same return as ordinary momentum with
        about half the volatility, and its profits were stable over the business cycle.

        The formula for Residual Momentum is as follows:

        - Excess Return_t = alpha + beta_1 * MKT_t + beta_2 * SMB_t + beta_3 * HML_t + epsilon_t
        - Residual Momentum = sum(s=1..F, epsilon_s) / std(epsilon_s)

        Where $$MKT_t$$ is the market factor (Mkt-RF), the regression is ordinary least squares on the monthly excess
        returns of the 36 months up to and including the month shown, and the sum and the standard deviation run
        over the F formation months, the last 12 months without the most recent one (months t-12 to t-2 for a
        signal used in month t). The standard deviation has $$n - 1$$ in the denominator.

        Read Residual Momentum as a ranking signal: a high value means the stock's residual returns rose over the
        formation months relative to their volatility, which the paper found predicts higher returns in the next month.
        It is meant to be compared across stocks in the same month rather than read as a level, and because it is
        standardized, a steady but small residual gain can rank above a large, erratic one.

        For more information, see the following papers:

        - Blitz, D., Huij, J. and Martens, M. (2011). "Residual Momentum." Journal of Empirical Finance, 18(3),
        506-521.
        - Fama, E.F. and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds." Journal of
        Financial Economics, 33(1), 3-56.

        Also known as: residual momentum, idiosyncratic momentum, factor-neutral momentum.

        Args:
            region (str, optional): The region whose Fama and French factors to use. Options are: "United States",
                "Developed", "Developed ex US", "Europe", "Japan", "Asia Pacific ex Japan", "North America".
                Defaults to "United States".
            window (int, optional): The number of months of the regression. Defaults to 36.
            formation (int, optional): The number of months back the formation period starts. Defaults to 12.
            skip (int, optional): The number of most recent months left out of the formation period. Defaults to 1.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Residual Momentum per month and ticker.

        Notes:
        - The monthly returns compound the daily returns of the dividend-adjusted close, and the monthly factors
        compound the daily factors of Kenneth French's data library: the market return and the risk free rate
        each on their own (the market excess return is their difference), SMB and HML as returns. These are close
        to, not equal to, the monthly factor files.
        - A month needs 36 complete months of returns and factors, so set `start_date` three years before the dates
        of interest. Kenneth French publishes the factors about a month after the month ends, so the latest month
        is NaN until then.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2020-01-01",
            end_date="2025-06-30",
        )

        toolkit.performance.get_residual_momentum().loc["2025"]
        ```

        Which returns:

        | Date    |    AAPL |    MSFT |      KO |
        |:--------|--------:|--------:|--------:|
        | 2025-01 |  1.149  | -6.0429 |  0.0573 |
        | 2025-02 |  0.9498 | -5.983  | -0.3925 |
        | 2025-03 |  3.8062 | -7.2231 |  1.4547 |
        | 2025-04 |  3.6228 | -5.3104 |  1.5697 |
        | 2025-05 |  1.8042 | -4.6669 |  1.6358 |
        | 2025-06 | -1.3684 | -1.2424 |  1.9364 |
        """
        monthly_factors = self._get_three_factors_per_period("monthly", region)
        risk_free = monthly_factors.pop("RF")

        monthly_returns = self._get_column("monthly", "Return", within_period=False)
        excess_returns = monthly_returns.sub(
            risk_free.reindex(monthly_returns.index), axis=0
        )

        residual_momentum = characteristics_model.get_residual_momentum(
            excess_returns,
            monthly_factors.reindex(excess_returns.index),
            window=window,
            formation=formation,
            skip=skip,
        )
        # The regression of each month counts the months on which the ticker and every factor have a value.
        warn_about_short_histories(
            residual_momentum.notna().any(),
            excess_returns.notna()
            .mul(
                monthly_factors.reindex(excess_returns.index).notna().all(axis=1),
                axis=0,
            )
            .sum(),
            "residual momentum",
            f"the regression window needs {window} monthly returns on months with the Fama and French factors",
            "Pass an earlier start_date or a shorter window.",
            needed=window,
        )

        return finalize_dataset(
            dataset=residual_momentum,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_liquidity_beta(
        self,
        factor: str = "innovation",
        window: int = 60,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Liquidity Beta of Pastor and Stambaugh (2003) per ticker and month: how much the ticker's
        return moves with shocks to the liquidity of the whole US stock market, beyond the market, size and value
        factors.

        The Liquidity Beta of Pastor and Stambaugh (2003) measures how much a stock's return moves with shocks to
        the liquidity of the whole US stock market, beyond the market, size and value factors.

        Pastor and Stambaugh measure market liquidity as the average order flow reversal of stocks (how much of a
        day's volume-signed return reverses the next day) and take its unexpected changes as the liquidity
        factor. Stocks whose returns fall when liquidity dries up, as it did in October 1987 and in 1998,
        are risky for investors who may need to sell then, and in the paper the stocks with the highest liquidity
        betas earned about 7.5% a year more than those with the lowest, after the market, size, value and
        momentum factors.

        The formula for the Liquidity Beta is as follows:

        - Excess Return_t = beta_0 + beta_L * L_t + beta_M * MKT_t + beta_S * SMB_t + beta_H * HML_t + epsilon_t
        - Liquidity Beta = beta_L

        Where $$L_t$$ is the innovation in aggregate liquidity (the paper's non-traded factor) or the traded
        liquidity factor, MKT, SMB and HML are the Fama and French three factors and the regression is ordinary
        least squares on the monthly excess returns of the 60 months up to and including the month shown, with at
        least 36 of them, as the paper estimates historical liquidity betas.

        A high Liquidity Beta means the stock's return falls when market liquidity dries up and rises when it improves,
        which the paper treats as a risk investors are paid for. Read it next to the market and size betas in the same
        regression: a high value with a low market beta points to an exposure to liquidity rather than to the market.
        The estimate rests on up to 60 months, so the ranking across stocks says more than the exact value.

        For more information, see the following papers:

        - Pastor, L. and Stambaugh, R. F. (2003). "Liquidity Risk and Expected Stock Returns." Journal of
        Political Economy, 111(3), 642-685.
        - Fama, E.F. and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds." Journal of
        Financial Economics, 33(1), 3-56.

        Also known as: Pastor-Stambaugh liquidity beta, liquidity risk beta, BetaLiquidityPS, LIQ beta.

        Shares similar logic:
        - statsmodels, RollingOLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.rolling.RollingOLS.html

        Args:
            factor (str, optional): The liquidity factor. Options are: "innovation" (the innovations in aggregate
                liquidity, the factor of the paper), "traded" (the traded factor, the return of the stocks with the
                highest historical liquidity betas minus the lowest, from 1968). Defaults to "innovation".
            window (int, optional): The number of months of each regression; it needs 60% of them (36 of the
                default 60). At least 6. Defaults to 60.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which
                uses the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Liquidity Beta. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Liquidity Beta per month, with the tickers as columns.

        Notes:
        - The liquidity factors come from Lubos Pastor's data page at Chicago Booth, updated through December of
        the year before (sometimes later in the year), so the most recent months are left out of the regressions.
        - The monthly excess returns are the Adjusted Close returns minus the one-month Treasury bill rate of the
        Fama and French dataset, and the monthly Fama and French factors are compounded from their daily
        returns, the market as the market return minus the risk-free rate.
        - The liquidity factor is of US stocks, so the betas of other stocks measure their exposure to US market
        liquidity.
        - The window counts calendar months: a month without a return is left out but still takes its place.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2015-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_liquidity_beta().loc["2025-07":]
        ```

        Which returns:

        |         |    AAPL |   MSFT |      KO |
        |:--------|--------:|-------:|--------:|
        | 2025-07 | -0.0336 | 0.0605 | -0.1607 |
        | 2025-08 | -0.0313 | 0.0639 | -0.1604 |
        | 2025-09 | -0.0451 | 0.016  | -0.1714 |
        | 2025-10 | -0.0431 | 0.0163 | -0.1743 |
        | 2025-11 | -0.031  | 0.0172 | -0.1755 |
        | 2025-12 | -0.0294 | 0.0173 | -0.173  |
        """
        check_option("factor", factor, ["innovation", "traded"])
        validate_window("window", window, 6)

        liquidity = factor_data_model.obtain_liquidity_factor_dataset()

        if liquidity.empty:
            raise ValueError(
                "The liquidity factors of Pastor and Stambaugh could not be retrieved."
            )

        monthly_factors = self._get_three_factors_per_period("monthly")
        risk_free = monthly_factors.pop("RF")

        monthly_returns = self._get_column("monthly", "Return", within_period=False)
        excess_returns = monthly_returns.sub(
            risk_free.reindex(monthly_returns.index), axis=0
        )

        liquidity_factor = liquidity[
            "Innovation" if factor == "innovation" else "Traded"
        ]
        liquidity_beta = characteristics_model.get_liquidity_beta(
            excess_returns,
            monthly_factors.reindex(excess_returns.index),
            liquidity_factor.reindex(excess_returns.index),
            window=window,
            minimum_observations=int(np.ceil(window * 0.6)),
        )
        # The regression of each month counts the months on which the ticker and every factor have a value.
        factors_present = (
            pd.concat([monthly_factors, liquidity_factor], axis=1)
            .reindex(excess_returns.index)
            .notna()
            .all(axis=1)
        )
        warn_about_short_histories(
            liquidity_beta.notna().any(),
            excess_returns.notna().mul(factors_present, axis=0).sum(),
            "liquidity beta",
            f"the regression window of {window} months needs {int(np.ceil(window * 0.6))} monthly "
            "returns on months with the Fama and French and liquidity factors",
            "Pass an earlier start_date or a shorter window.",
            needed=int(np.ceil(window * 0.6)),
        )

        return finalize_dataset(
            dataset=liquidity_beta,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_intermediary_beta(
        self,
        window: int = 40,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Intermediary (Broker-Dealer Leverage) Beta of Adrian, Etula and Muir (2014) per ticker and
        quarter: how much the ticker's return moves with the leverage of US securities broker-dealers, the risk
        appetite of the intermediaries that set asset prices.

        The Intermediary Beta of Adrian, Etula and Muir (2014) measures how much an asset's return moves with the
        leverage of US securities broker-dealers, the risk appetite of the intermediaries that set asset prices.

        Broker-dealers expand their balance sheets when funding is easy and are forced to deleverage when it
        tightens, when their marginal value of wealth is high. Assets that fall in the quarters in which
        broker-dealers deleverage (a high beta) are therefore risky and should earn a premium: in the paper a
        single factor, the leverage factor, prices the size, book-to-market, momentum and bond portfolios with a
        positive price of risk and small pricing errors.

        The formula for the Intermediary Beta is as follows:

        - Leverage_t = Total Financial Assets_t / (Total Financial Assets_t - Total Liabilities_t)
        - Leverage Factor_t = Delta Log Leverage_t - mean(Delta Log Leverage_s)
        - Excess Return_t = c + beta_Lev * Leverage Factor_t + epsilon_t
        - Intermediary Beta = beta_Lev

        Where $$Delta Log Leverage_t$$ is the log change of the leverage and the mean runs over the quarters $$s <= t$$
        in the same quarter of the year. The total financial assets and liabilities are those of security brokers
        and dealers in the Financial Accounts of the United States (Z.1) of the Federal Reserve, the log changes
        are seasonally adjusted with quarterly dummies estimated on the data up to each quarter (in real time, as
        in the paper) from 1968, and the regression is ordinary least squares on the quarterly excess returns of
        the 40 quarters up to and including the quarter shown, with at least 20 of them.

        A high Intermediary Beta means the stock's return falls when broker-dealer leverage falls, the quarters in which
        intermediaries deleverage and their marginal value of wealth is high, so it is an exposure investors who depend
        on intermediaries will want paid for. Compare the betas across assets over the same quarters, since each one is
        a time series regression on the same leverage factor. With 40 quarters at most, the estimate is noisy, so the
        sign and the ranking say more than the exact value.

        For more information, see the following paper:

        - Adrian, T., Etula, E. and Muir, T. (2014). "Financial Intermediaries and the Cross-Section of Asset
        Returns." Journal of Finance, 69(6), 2557-2596.

        Also known as: broker-dealer leverage beta, leverage factor beta, AEM beta, BetaBDLeverage, intermediary
        leverage beta.

        Shares similar logic:
        - statsmodels, RollingOLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.rolling.RollingOLS.html

        Args:
            window (int, optional): The number of quarters of each regression; it needs half of them (20 of the
                default 40). At least 6. Defaults to 40.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which
                uses the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the Intermediary Beta. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Intermediary Beta per quarter, with the tickers as columns.

        Notes:
        - The Financial Accounts are published about ten weeks after each quarter and revise earlier quarters, so
        the betas use today's figures for every quarter (not those known at the time) and the last quarter is
        left out until it is published.
        - The quarterly excess returns are the Adjusted Close returns minus the one-month Treasury bill rate of the
        Fama and French dataset compounded over the quarter.
        - The leverage factor is of US broker-dealers, so the betas of other assets measure their exposure to US
        intermediary leverage.
        - The window counts calendar quarters: a quarter without a return is left out but still takes its place.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2010-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_intermediary_beta().loc["2024Q1":]
        ```

        Which returns:

        |        |    AAPL |    MSFT |      KO |
        |:-------|--------:|--------:|--------:|
        | 2024Q1 | -0.4549 | -0.5964 | -0.2158 |
        | 2024Q2 | -0.4888 | -0.5898 | -0.2292 |
        | 2024Q3 | -0.4712 | -0.6103 | -0.1928 |
        | 2024Q4 | -0.4144 | -0.507  | -0.0173 |
        | 2025Q1 | -0.5827 | -0.5634 |  0.1124 |
        | 2025Q2 | -0.6406 | -0.4889 |  0.0868 |
        | 2025Q3 | -0.7561 | -0.522  |  0.1034 |
        | 2025Q4 | -0.8226 | -0.3202 |  0.125  |
        """
        validate_window("window", window, 6)

        balance_sheet = factor_data_model.obtain_broker_dealer_balance_sheet()

        if balance_sheet.empty:
            raise ValueError(
                "The broker-dealer balance sheet of the Financial Accounts could not be retrieved."
            )

        leverage_factor = factor_data_model.get_leverage_factor(
            factor_data_model.get_broker_dealer_leverage(
                balance_sheet["Total Financial Assets"],
                balance_sheet["Total Liabilities"],
            )
        )

        risk_free = self._get_three_factors_per_period("quarterly")["RF"]
        quarterly_returns = self._get_column("quarterly", "Return", within_period=False)
        excess_returns = quarterly_returns.sub(
            risk_free.reindex(quarterly_returns.index), axis=0
        )

        intermediary_beta = characteristics_model.get_intermediary_beta(
            excess_returns,
            leverage_factor.reindex(excess_returns.index),
            window=window,
            minimum_observations=int(np.ceil(window / 2)),
        )
        # The regression of each quarter counts the quarters on which the ticker and the leverage factor have a value.  # noqa: E501
        warn_about_short_histories(
            intermediary_beta.notna().any(),
            excess_returns.notna()
            .mul(leverage_factor.reindex(excess_returns.index).notna(), axis=0)
            .sum(),
            "intermediary beta",
            f"the regression window of {window} quarters needs {int(np.ceil(window / 2))} quarterly "
            "returns on quarters with the leverage factor",
            "Pass an earlier start_date or a shorter window.",
            needed=int(np.ceil(window / 2)),
        )

        return finalize_dataset(
            dataset=intermediary_beta,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_momentum(
        self,
        method: Literal[
            "twelve_minus_one",
            "six_minus_one",
            "intermediate",
            "short_term_reversal",
            "medium_term_reversal",
            "long_term_reversal",
            "seasonal",
            "off_season",
        ] = "twelve_minus_one",
        years: tuple[int, int] = (2, 5),
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the price momentum and reversal signals of the asset pricing literature: each ticker's return over
        a window of past months, or its average return in the same calendar month of earlier years.

        The momentum, reversal and seasonality signals are past returns that predict future returns across stocks, in a
        pattern that depends on the horizon. Stocks that rose most over the past year kept outperforming over the next
        months (momentum), while the winners of the last month and of the years before the last one tended to
        underperform (reversal), and a stock's return in a calendar month tends to repeat in that month of later years
        (seasonality). These patterns are anomalies of the asset pricing literature, as the Capital Asset Pricing Model
        does not explain them. Each signal is a stock's return over a window of past months, counted back from month t,
        the month the signal predicts. They are cross-sectional signals: they rank stocks against each other in the same
        month, so they compare the tickers with each other rather than a ticker with its own past, and a signal is a
        tilt in expected returns, not a forecast for one stock.

        The Twelve-Minus-One Momentum is the return over the past twelve months leaving out the most recent one, the
        momentum signal of Jegadeesh and Titman (1993) and of the momentum factor of Carhart (1997). The last month is
        left out because returns over a single month tend to reverse, which would work against the momentum of the year.

        The formula for the Twelve-Minus-One Momentum is as follows:

        - Momentum_{12,2} = prod(m=2..12, 1 + R_{t-m}) - 1

        Where $$R_{t-m}$$ is the return of the month m months before month t, so the signal compounds months t-12 to t-2.
        Stocks with a high value tended to outperform those with a low value over the next three to twelve months
        (Jegadeesh and Titman, 1993).

        The Six-Minus-One Momentum is the return over the past six months leaving out the most recent one, the
        six-month formation period that Jegadeesh and Titman (1993) studied next to the twelve-month one.

        The formula for the Six-Minus-One Momentum is as follows:

        - Momentum_{6,2} = prod(m=2..6, 1 + R_{t-m}) - 1

        Where $$R_{t-m}$$ is the return of the month m months before month t, so the signal compounds months t-6 to t-2.

        A high Six-Minus-One Momentum means the stock gained over the five months from six to two months before the
        current one, and it reads as a ranking signal, not as a forecast for one stock. Because its window is shorter
        than the twelve-month one, it responds faster to a change in trend and carries more noise, so compare it with
        the Twelve-Minus-One Momentum of the same stock before reading a turn into it.

        The Intermediate Momentum is the return over months 12 to 7 before month t, the first half of the momentum year.
        Novy-Marx (2012) found that this intermediate horizon, rather than the recent past, drives most of the
        profitability of momentum strategies: stocks that rose six to twelve months ago kept outperforming more reliably
        than those that rose in the last six months.

        The formula for the Intermediate Momentum is as follows:

        - Intermediate Momentum = prod(m=7..12, 1 + R_{t-m}) - 1

        Where $$R_{t-m}$$ is the return of the month m months before month t, so the signal compounds months t-12 to t-7.
        Next to the Six-Minus-One Momentum it shows whether a stock's momentum comes from the earlier or the later part
        of the year.

        The Short-Term Reversal is the return of the most recent month. Jegadeesh (1990) found that monthly returns are
        negatively correlated with the return of the month before: last month's losers tend to outperform last month's
        winners in the next month.

        The formula for the Short-Term Reversal is as follows:

        - Short Term Reversal = R_{t-1}

        Where $$R_{t-1}$$ is the return of the month before month t. A high value predicts a lower return next month, so
        the signal works in the opposite direction from momentum; trading it turns a portfolio over every month, so its
        costs weigh heavily.

        The Medium-Term Reversal is the return over months 18 to 13 before month t, the half year before the momentum
        year, as defined in the open source asset pricing signals of Chen and Zimmermann (2022), which build it on the
        overreaction of De Bondt and Thaler (1985).

        The formula for the Medium-Term Reversal is as follows:

        - Medium Term Reversal = prod(m=13..18, 1 + R_{t-m}) - 1

        Where $$R_{t-m}$$ is the return of the month m months before month t, so the signal compounds months t-18 to t-13.
        A high value is expected to predict a lower return, as the gains from beyond the momentum year begin to reverse.

        The Long-Term Reversal is the return over months 60 to 13 before month t, the four years before the momentum
        year. De Bondt and Thaler (1985) found that the stocks that lost most over three to five years outperformed the
        biggest winners over the following years, as investors overreact to a long series of good or bad news.

        The formula for the Long-Term Reversal is as follows:

        - Long Term Reversal = prod(m=13..60, 1 + R_{t-m}) - 1

        Where $$R_{t-m}$$ is the return of the month m months before month t, so the signal compounds months t-60 to t-13.
        A high value predicts a lower return; De Bondt and Thaler found much of the effect in January, and the signal
        needs five years of monthly returns before its first value.

        The Return Seasonality is a stock's average return in the same calendar month of earlier years. Heston and Sadka
        (2008) found that a stock that did well in a calendar month tends to do well in that month again, for as long as
        twenty years, a pattern that is not driven by the size, industry or earnings announcements of the stock.

        The formula for the Return Seasonality is as follows:

        - Seasonal = sum(k=K_1..K_2, R_{t-12k}) / (K_2 - K_1 + 1)

        Where $$R_{t-12k}$$ is the return of the month exactly k years before month t and $$K_1$$ and $$K_2$$ are the
        first and last year back, years 2 to 5 in Heston and Sadka's main result. A high value predicts a higher return in
        month t.

        The Off-Season Return is a stock's average return in the other months of the same years, all months of years
        $$K_1$$ to $$K_2$$ back except the same calendar month. Heston and Sadka (2008) found that, unlike the same-month
        return, these returns predict the opposite: a reversal.

        The formula for the Off-Season Return is as follows:

        - Off Season = (sum(m=12 * K_1 - 11..12 * K_2, R_{t-m}) - Seasonal * (K_2 - K_1 + 1)) / (11 * (K_2 - K_1 + 1))

        Where $$R_{t-m}$$ is the return of the month m months before month t, $$K_1$$ and $$K_2$$ the first and last year
        back, and Seasonal the Return Seasonality over the same years, whose months are taken out of the sum. A high value
        predicts a lower return in month t.

        For more information, see the following sources:

        - Twelve-Minus-One Momentum, Six-Minus-One Momentum: Jegadeesh, N. and Titman, S. (1993). "Returns to Buying
        Winners and Selling Losers: Implications for Stock Market Efficiency." The Journal of Finance, 48(1), 65-91.
        - Twelve-Minus-One Momentum: Carhart, M.M. (1997). "On Persistence in Mutual Fund Performance." The Journal of
        Finance, 52(1), 57-82.
        - Short-Term Reversal: Jegadeesh, N. (1990). "Evidence of Predictable Behavior of Security Returns." The Journal
        of Finance, 45(3), 881-898.
        - Intermediate Momentum: Novy-Marx, R. (2012). "Is Momentum Really Momentum?" Journal of Financial Economics,
        103(3), 429-453.
        - Medium-Term Reversal, Long-Term Reversal: De Bondt, W.F.M. and Thaler, R. (1985). "Does the Stock Market
        Overreact?" The Journal of Finance, 40(3), 793-805.
        - Return Seasonality, Off-Season Return: Heston, S.L. and Sadka, R. (2008). "Seasonality in the Cross-Section of
        Stock Returns." Journal of Financial Economics, 87(2), 418-445.
        - Medium-Term Reversal, Off-Season Return: Chen, A.Y. and Zimmermann, T. (2022). "Open Source Cross-Sectional
        Asset Pricing." Critical Finance Review, 11(2), 207-264.

        Also known as:
        - Twelve-Minus-One Momentum: momentum, 12-1 momentum, 2-12 momentum, price momentum, UMD, Mom12m
        - Six-Minus-One Momentum: 6-1 momentum, 2-6 momentum, six-month momentum, Mom6m
        - Intermediate Momentum: 12-7 momentum, echo momentum, intermediate-horizon momentum
        - Short-Term Reversal: one-month reversal, STR, 1-1 reversal
        - Medium-Term Reversal: medium-run reversal, 18-13 reversal
        - Long-Term Reversal: long-run reversal, LTR, 60-13 reversal
        - Return Seasonality: Heston-Sadka seasonality, same-month return
        - Off-Season Return: off-season reversal, other-month return

        Args:
            method (str, optional): The signal. Options are: "twelve_minus_one" (Twelve-Minus-One Momentum, months
                12 to 2), "six_minus_one" (Six-Minus-One Momentum, months 6 to 2), "intermediate" (Intermediate
                Momentum, months 12 to 7), "short_term_reversal" (Short-Term Reversal, month 1),
                "medium_term_reversal" (Medium-Term Reversal, months 18 to 13), "long_term_reversal" (Long-Term
                Reversal, months 60 to 13), "seasonal" (Return Seasonality, the same calendar month), "off_season"
                (Off-Season Return, the other months). Defaults to "twelve_minus_one".
            years (tuple[int, int], optional): The first and last year back of the seasonal and off-season averages,
                such as (1, 1) for the last year or (6, 10). Defaults to (2, 5), the years of Heston and Sadka's
                main result.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None,
                which uses the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When combined with
                growth=True, standardizes the growth values instead of the raw values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The signal per month (rows) and ticker (columns).

        Notes:
        - The monthly returns compound the daily returns of the dividend-adjusted close within each calendar month.
        A month is NaN until every month of its window has a return, so the long-term reversal needs five years of
        data before its first value and the seasonal signal of years 2 to 5 as well: set `start_date` that far back.
        The first month of the data is a part month when `start_date` is not the first trading day of a month.
        - The value of a month is the signal at its end, which predicts the next month's return. The years $$K_1$$ and
        $$K_2$$ of the Return Seasonality and the Off-Season Return are the first and last year of `years`.
        - The windows follow the papers, which count back from the month the signal predicts, so the 12-2 momentum
        skips the last month of the data. Momentum and reversal are cross-sectional signals: compare the tickers
        with each other in the same month (standardize or rank them across tickers) rather than over time.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "NVDA", "KO", "XOM"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2024-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_momentum().tail()
        ```

        Which returns:

        | Date    |    AAPL |   MSFT |   NVDA |      KO |     XOM |
        |:--------|--------:|-------:|-------:|--------:|--------:|
        | 2025-08 | -0.0904 | 0.2864 | 0.4905 | -0.0358 | -0.0282 |
        | 2025-09 |  0.0009 | 0.1864 | 0.4346 | -0.0186 |  0.0103 |
        | 2025-10 |  0.1324 | 0.2842 | 0.4058 |  0.046  |  0.0004 |
        | 2025-11 |  0.1433 | 0.2295 | 0.4651 |  0.0992 | -0.0037 |
        | 2025-12 |  0.1186 | 0.1759 | 0.3183 |  0.2006 |  0.1172 |
        """
        check_option(
            "method",
            method,
            (*characteristics_model.MOMENTUM_WINDOWS, "seasonal", "off_season"),
        )
        returns = self._get_column("monthly", "Return", within_period=False)
        # Named Date here, as the monthly data is named so only once the daily data was retrieved.
        momentum = characteristics_model.get_momentum(
            returns, method=method, years=years
        ).rename_axis("Date")

        # The month t - 12k of the last year back is the furthest a seasonal signal reaches, and the month before it the furthest of the off-season one.  # noqa: E501
        months_needed = (
            sum(characteristics_model.MOMENTUM_WINDOWS[method])
            if method in characteristics_model.MOMENTUM_WINDOWS
            else 12 * years[1] - (method == "off_season")
        )
        warn_about_short_histories(
            momentum.notna().any(),
            returns.notna().sum(),
            "momentum",
            f"the {method.replace('_', ' ')} signal needs {months_needed} monthly returns",
            "Pass an earlier start_date"
            + (
                "."
                if method in characteristics_model.MOMENTUM_WINDOWS
                else " or fewer years."
            ),
            needed=months_needed,
        )

        return finalize_dataset(
            dataset=momentum,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            dropna=True,
            transform=transform,
        )

    @handle_errors
    def get_trailing_returns(
        self, rounding: int | None = None, show_columns: str | list[str] | None = None
    ):
        """
        Calculate the trailing returns of every ticker up to its last close: month to date, the last 3 and 6
        months, year to date, the last year, the last 3, 5 and 10 years (annualized) and since the start of
        the data (annualized), the table of returns fund factsheets show.

        Trailing returns are the returns of an investment over windows that end at its latest close: month to date, the
        last 3 and 6 months, year to date, the last year, the last 3, 5 and 10 years and since the start of the data.
        They are the table of returns fund factsheets show, and tell at a glance how an investment did over short and
        long horizons, which is how investors compare funds and judge whether a recent result fits the long-run record.
        The returns of 3 years and longer are annualized, so they compare with each other as a rate per year.

        The formula for the trailing returns is as follows:

        - Trailing Return = Last Close / Start Close - 1
        - Annualized Trailing Return = (1 + Trailing Return)^(365.25 / Calendar Days) - 1

        Where Last Close is the dividend-adjusted close of the last day, the Calendar Days are the days in the window
        and the Start Close is the close at the start of the window, the last close before it begins. The return since
        inception is the Compound Annual Growth Rate over the date range. The returns use the dividend-adjusted close,
        so they are total returns. A window longer than the history of a ticker is left empty rather than filled with a
        shorter one.

        Trailing returns read best side by side: a fund strong over one year but weak over five had a good recent run,
        one that is steady across all windows has a consistent record. Annualizing turns a ten year return into a yearly
        rate that compares with a three year one and with an interest rate; the shorter windows are not annualized,
        because a strong month raised to a yearly rate says nothing about the year.

        They all end on the same day, so a single bad or good day changes every window at once, and they shift as that
        day moves: a crash that drops out of the three year window raises the three year return a day later without
        anything happening now. The returns of every calendar year, which the GIPS standards ask firms to present, do
        not have this end-point sensitivity; the calendar returns give them. An annualized return is a geometric average
        and hides the path: the same five year figure can come from a steady climb or a crash and recovery, which the
        maximum drawdown and the volatility show. The figures are before any fees an investor pays and in the currency
        of the listing.

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, John Wiley &
          Sons.
        - CFA Institute, Global Investment Performance Standards (GIPS) for Firms:
          https://www.gipsstandards.org/standards/gips-standards-for-firms/

        Also known as: trailing performance, period returns, MTD, YTD, 1Y, 3Y, 5Y, 10Y returns.

        Referenced against:
        - ffn, PerformanceStats: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L123

        Shares similar logic:
        - ffn, calc_mtd: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1426
        - ffn, calc_ytd: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L1437
        - PerformanceAnalytics (R), table.TrailingPeriods: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/table.RollingPeriods.R#L36

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The trailing returns as the index and the tickers (and the Benchmark) as the columns.

        Notes:
        - A window that starts before the first close in the date range is NaN, so set `start_date` at least
        ten years back for the 10 year return.
        - The month to date, 3 and 6 month, year to date and 1 year returns agree with ffn's mtd, `three_month`,
        `six_month`, ytd and `one_year`. ffn starts its 3, 5 and 10 year returns from the first close on or after
        the start of the window and does not use the month end rule for them; the Toolkit starts every window
        the same way, so these can differ by a day of returns.
        - The close at the start of a window (Start Close) is the last close on or before the date the window
        lies before the last close (e.g. 3 months earlier). When the last close falls on the last business day
        of its month, the windows run from month end to month end (a history up to 30 June has its 3 month
        return from the close of 31 March). Month to date and year to date start from the last close of the
        previous month and year. The returns of 3 years and longer are annualized over the calendar days of the
        window.
        - Related measures: `get_compound_growth_rate`, `get_calendar_returns`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2015-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_trailing_returns()
        ```

        Which returns:

        |                              |    AAPL |    MSFT |      KO |   Benchmark |
        |:-----------------------------|--------:|--------:|--------:|------------:|
        | Month to Date                | -0.0251 | -0.0171 | -0.0372 |      0.0008 |
        | 3 Months                     |  0.0687 | -0.0645 |  0.0615 |      0.0267 |
        | 6 Months                     |  0.3278 | -0.0243 |  0.0027 |      0.11   |
        | Year to Date                 |  0.0905 |  0.1558 |  0.156  |      0.1772 |
        | 1 Year                       |  0.0905 |  0.1558 |  0.156  |      0.1772 |
        | 3 Years (Annualized)         |  0.2851 |  0.273  |  0.0634 |      0.2284 |
        | 5 Years (Annualized)         |  0.1605 |  0.1778 |  0.0818 |      0.1434 |
        | 10 Years (Annualized)        |  0.2761 |  0.2583 |  0.0834 |      0.1471 |
        | Since Inception (Annualized) |  0.2459 |  0.2548 |  0.0807 |      0.1343 |
        """
        prices = (
            self._historical_data["daily"]
            .loc[:, "Adj Close"]
            .loc[self._start_date : self._end_date]
        )

        trailing_returns = performance_model.get_trailing_returns(prices)

        return apply_rounding(
            trailing_returns, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_calendar_returns(
        self, rounding: int | None = None, show_columns: str | list[str] | None = None
    ):
        """
        Calculate the calendar returns of every ticker: the return of every month with the years as the rows
        and the months as the columns, and the return of the whole year, the monthly returns table of fund
        factsheets.

        Calendar returns are the returns of an investment per calendar month and per calendar year, laid out as the
        monthly returns table of fund factsheets: the years as the rows, the months as the columns and the return of the
        whole year next to them. The table shows the seasonality and the streaks of a return history, and how a year's
        return was built up month by month, which a single annual figure hides.

        The formula for the calendar returns is as follows:

        - Month Return = prod(i=1..N, 1 + Daily Return_i) - 1
        - Year Return = prod(m=1..12, 1 + Month Return_m) - 1

        Where N is the number of daily returns in the month and $$Daily Return_i$$ the return of day i. A month without
        any return (before the start date or a listing, or after the end date) is NaN, and the Year compounds the months
        it has, so a partial first or last year is the return over the months covered. The returns use the
        dividend-adjusted close, so they are total returns, linked geometrically as time-weighted returns, the way Bacon
        (2008) and the GIPS standards build a period return from shorter ones.

        Read the table across a row to see how a year came about (one strong month or a steady climb), and down a column
        to see whether a month tends to be strong or weak. A month that stands out in many years suggests a seasonal
        pattern, but twenty years give only twenty observations of each month, so a pattern in the table is a hypothesis
        to test rather than evidence; the seasonality and significance tests of the econometrics module are made for
        that.

        The returns are those of the price data, in the currency of the listing, before any fees an investor pays, so
        they differ from the returns a fund reports net of costs. A partial year is not annualized, so a first year that
        starts in November shows the return of two months next to full years. The months compound into the year, so the
        year's return is not the sum of the months, and the average of a column is not the return of holding the asset
        in that month every year. The trailing returns give the same history as windows ending at the last close, and
        the returns of the performance module give the returns of any period.

        For more information, see the following sources:

        - Bacon, C.R. (2008). "Practical Portfolio Performance Measurement and Attribution." 2nd edition, John Wiley &
          Sons.
        - CFA Institute, Global Investment Performance Standards (GIPS) for Firms:
          https://www.gipsstandards.org/standards/gips-standards-for-firms/

        Also known as: monthly returns table, return table, calendar year returns.

        Shares similar logic:
        - quantstats, monthly_returns: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L3190
        - ffn, PerformanceStats (return_table): https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L123
        - PerformanceAnalytics (R), table.CalendarReturns: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/table.CalendarReturns.R#L41

        Args:
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The years as the index and (ticker, month) as the columns, the months Jan to Dec
            followed by Year.

        Notes:
        - quantstats fills a month without returns with 0 and ffn's return table does too; the Toolkit leaves
        it NaN. The months and years otherwise agree with quantstats' `monthly_returns` (compounded) and the Year
        column equals its EOY, and the monthly and yearly `get_returns`.
        - Related measures: `get_trailing_returns`, `get_returns`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_calendar_returns()["AAPL"].T
        ```

        Which returns:

        |      |    2021 |    2022 |    2023 |    2024 |    2025 |
        |:-----|--------:|--------:|--------:|--------:|--------:|
        | Jan  |  0.0197 | -0.0157 |  0.1105 | -0.0422 | -0.0576 |
        | Feb  | -0.0797 | -0.0541 |  0.0232 | -0.0185 |  0.0259 |
        | Mar  |  0.0073 |  0.0575 |  0.1186 | -0.0513 | -0.0815 |
        | Apr  |  0.0762 | -0.0971 |  0.029  | -0.0067 | -0.0434 |
        | May  | -0.0505 | -0.0545 |  0.0461 |  0.1302 | -0.0536 |
        | Jun  |  0.0991 | -0.0814 |  0.0943 |  0.0956 |  0.0215 |
        | Jul  |  0.065  |  0.1886 |  0.0128 |  0.0544 |  0.0117 |
        | Aug  |  0.0425 | -0.0312 | -0.0424 |  0.0324 |  0.1196 |
        | Sep  | -0.068  | -0.121  | -0.0887 |  0.0175 |  0.0969 |
        | Oct  |  0.0587 |  0.1096 | -0.0026 | -0.0304 |  0.0618 |
        | Nov  |  0.1051 | -0.033  |  0.1138 |  0.0517 |  0.0324 |
        | Dec  |  0.0742 | -0.1223 |  0.0136 |  0.0552 | -0.0251 |
        | Year |  0.3806 | -0.264  |  0.4901 |  0.3071 |  0.0905 |
        """
        returns = (
            self._historical_data["daily"]
            .loc[:, "Return"]
            .loc[self._start_date : self._end_date]
        )

        calendar_returns = performance_model.get_calendar_returns(returns)

        return apply_rounding(
            calendar_returns, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_bootstrap_statistics(
        self,
        n_bootstrap: int = 1000,
        method: str = "resample",
        seed: int | None = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate how much the performance statistics of the history could have differed by chance: the
        distribution of the cumulative and annualized return, the volatility, the Sharpe ratio and the
        maximum drawdown over simulated histories drawn from the daily returns (a bootstrap).

        A bootstrap simulates the other histories that could have happened, drawn from the daily returns of the one
        that did, to show how much the performance statistics of the history could have differed by chance. Every
        simulation draws a history of as many daily returns as the date range holds, in one of two ways:

        - Resampling draws the returns with replacement (Efron's bootstrap), so a day can appear
          several times or not at all and every statistic varies across resamples.
        - Shuffling puts the same returns in a random order (a permutation): the cumulative return, the volatility and
          the Sharpe ratio stay those of the history and only the path, so the maximum drawdown, varies. It shows how
          much of a drawdown was the order of the returns rather than their size.

        The formula for the statistics of every simulation is as follows:

        - Cumulative Return = prod(t=1..N, 1 + Return_t) - 1
        - Annualized Return = (1 + Cumulative Return)^(P / N) - 1
        - Annualized Volatility = std(Return) * sqrt(P)
        - Sharpe Ratio = mean(Excess Return) / std(Excess Return) * sqrt(P)
        - Maximum Drawdown = min(Wealth_t / Peak_t - 1)
        - Wealth_t = prod(s=1..t, 1 + Return_s)
        - Peak_t = max(Peak(t-1), Wealth_t)

        Where the wealth and its running peak start at 1 ($$Peak_0 = 1$$), N is the number of daily returns and P
        the daily returns in a year (252, or 365 for a ticker that
        trades on weekends such as a cryptocurrency). The excess return of each day (the return minus the
        daily risk-free rate) is drawn together with the return. Each statistic is summarized by the mean, the
        median, the standard deviation and the 5th, 25th, 75th and 95th percentiles over the resamples; the
        5th to 95th percentile is a 90% bootstrap interval.

        Read the spread of each statistic as the chance variation around the history: a narrow interval means the
        statistic is stable across resamples, a wide one means the history alone says little about it. Resampling
        days independently breaks up any serial correlation, so a resample is a path without the trends or reversals
        of the history, and the spread of the drawdown and the other path statistics describes that world. Shuffling
        keeps the same returns and only shows how much their order mattered.

        For more information, see the following source:

        - Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." The Annals of Statistics, 7(1),
        1-26.

        Also known as: bootstrapped performance statistics.

        Shares similar logic:
        - pyfolio, perf_stats_bootstrap: https://github.com/quantopian/pyfolio/blob/0.9.2/pyfolio/timeseries.py#L742
        - quantstats, montecarlo: https://github.com/ranaroussi/quantstats/blob/v0.0.86/quantstats/stats.py#L3428
        - ffn, resample_returns: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L3293

        Args:
            n_bootstrap (int, optional): The number of bootstrap resamples (simulated histories). Defaults to 1000.
            method (str, optional): The bootstrap. Options are: "resample" (draws with replacement),
                "shuffle" (a random order without replacement). Defaults to "resample".
            seed (int | None, optional): The seed of the random numbers, so that results can be reproduced;
                None draws new ones every time. Defaults to 0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The statistics as the index and (ticker, summary) as the columns, the summaries being
            Mean, Median, Std, 5%, 25%, 75% and 95%.

        Notes:
        - Every ticker draws from its own daily returns with the same seed, so a ticker's result does not
        depend on the other tickers in the Toolkit.
        - The simple bootstrap treats the returns as independent: it keeps their distribution but not their
        autocorrelation or volatility clustering.
        - pyfolio reports the mean, median and 5th and 95th percentiles of the same statistics (its standard deviation
        with n in the denominator). quantstats keeps the history itself as one of the paths, counts 252 returns to a
        year and computes the Sharpe ratio of its paths from their percentage changes, which leaves out the first
        return; on the same paths the statistics otherwise agree.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_bootstrap_statistics()["AAPL"]
        ```

        Which returns:

        |                       |    Mean |   Median |    Std |      5% |     25% |     75% |     95% |
        |:----------------------|--------:|---------:|-------:|--------:|--------:|--------:|--------:|
        | Cumulative Return     |  1.5276 |   1.1649 | 1.5579 | -0.1819 |  0.4564 |  2.1464 |  4.4302 |
        | Annualized Return     |  0.1738 |   0.1679 | 0.135  | -0.0395 |  0.0785 |  0.259  |  0.405  |
        | Annualized Volatility |  0.278  |   0.2777 | 0.0113 |  0.2603 |  0.2703 |  0.2857 |  0.2961 |
        | Sharpe Ratio          |  0.571  |   0.5736 | 0.4096 | -0.1303 |  0.2915 |  0.8507 |  1.2197 |
        | Maximum Drawdown      | -0.3857 |  -0.373  | 0.1035 | -0.5737 | -0.4507 | -0.3084 | -0.2412 |
        """
        returns = self._get_column("daily", "Return", within_period=False).loc[
            self._start_date : self._end_date
        ]
        excess_returns = returns - self._risk_free_rate_data["daily"][
            returns.columns
        ].reindex(returns.index)
        # A Series, as the returns are a DataFrame.
        observations_per_year = pd.Series(get_observations_per_year(returns))

        bootstrap_statistics = pd.concat(
            {
                ticker: performance_model.get_bootstrap_statistics(
                    returns[ticker],
                    excess_returns[ticker],
                    float(observations_per_year[ticker]),
                    n_bootstrap=n_bootstrap,
                    method=method,
                    seed=seed,
                )
                for ticker in returns.columns
            },
            axis=1,
        )

        return apply_rounding(
            bootstrap_statistics, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_forecast_cone(
        self,
        horizon: int = 252,
        standard_deviations: list[float] | None = None,
        simulations: int = 1000,
        seed: int | None = 0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate a forecast cone of the growth of 1 over the coming trading days, bootstrapped from the daily
        returns: the mean path and the bounds a number of standard deviations above and below it, against
        which the performance after the date range can be judged.

        A forecast cone shows the range in which the growth of 1 may move over the coming trading days if the future
        resembles the past. It is bootstrapped from the daily returns: every simulation draws a number of daily
        returns with replacement from the returns in the date range and compounds them into a path of wealth that
        starts at 1.

        The formula for the forecast cone is as follows:

        - Wealth_t = prod(s=1..t, 1 + Simulated Return_s)
        - Mean_t = mean(Wealth_t)
        - Upper_{k,t} = Mean_t + k * std(Wealth_t)
        - Lower_{k,t} = Mean_t - k * std(Wealth_t)

        Where the mean and the standard deviation run over the simulations and k is the number of standard
        deviations of a bound.

        A strategy whose live performance leaves the cone (e.g. below the lower 2 standard deviation bound)
        behaves differently from its history. The cone does not assume normally distributed returns, but it
        does assume that the coming returns are drawn independently from the same distribution as the past
        ones.

        The bootstrap forecast cone is the one pyfolio (Quantopian) draws in its tear sheets.

        For more information, see the following source:

        - Efron, B. (1979). "Bootstrap Methods: Another Look at the Jackknife." The Annals of Statistics, 7(1),
        1-26.

        Also known as: bootstrap cone, probability cone.

        Referenced against:
        - pyfolio, summarize_paths: https://github.com/quantopian/pyfolio/blob/0.9.2/pyfolio/timeseries.py#L1111

        Shares similar logic:
        - pyfolio, forecast_cone_bootstrap: https://github.com/quantopian/pyfolio/blob/0.9.2/pyfolio/timeseries.py#L1147

        Args:
            horizon (int, optional): The number of trading days to forecast. Defaults to 252.
            standard_deviations (list[float] | None, optional): The numbers of standard deviations of the
                bounds. Defaults to None, which uses 1, 1.5 and 2.
            simulations (int, optional): The number of simulated paths. Defaults to 1000.
            seed (int | None, optional): The seed of the random numbers, so that results can be reproduced;
                None draws new ones every time. Defaults to 0.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The trading days ahead (1 to horizon) as the index and (ticker, bound) as the columns,
            the bounds being Lower 2, Lower 1.5, Lower 1, Mean, Upper 1, Upper 1.5 and Upper 2 by default.

        Notes:
        - It agrees with pyfolio's `forecast_cone_bootstrap` on the same simulated paths, apart from the standard
        deviation over the simulations, which pyfolio takes with n and the Toolkit with $$n - 1$$ in the denominator.
        - Every ticker draws from its own daily returns with the same seed, so a ticker's result does not
        depend on the other tickers in the Toolkit.
        - The number of daily returns of every simulation is set with `horizon`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_forecast_cone()["AAPL"].iloc[[0, 20, 62, 125, 251]]
        ```

        Which returns:

        |     |   Lower 2 |   Lower 1.5 |   Lower 1 |   Mean |   Upper 1 |   Upper 1.5 |   Upper 2 |
        |----:|----------:|------------:|----------:|-------:|----------:|------------:|----------:|
        |   1 |    0.9675 |      0.9757 |    0.9839 | 1.0003 |    1.0168 |      1.025  |    1.0332 |
        |  21 |    0.8545 |      0.8947 |    0.9349 | 1.0152 |    1.0955 |      1.1357 |    1.1759 |
        |  63 |    0.7578 |      0.8304 |    0.903  | 1.0483 |    1.1935 |      1.2661 |    1.3387 |
        | 126 |    0.6692 |      0.7766 |    0.8839 | 1.0986 |    1.3132 |      1.4206 |    1.5279 |
        | 252 |    0.5356 |      0.7019 |    0.8683 | 1.201  |    1.5336 |      1.7    |    1.8663 |
        """
        returns = self._get_column("daily", "Return", within_period=False).loc[
            self._start_date : self._end_date
        ]

        forecast_cone = pd.concat(
            {
                ticker: performance_model.get_forecast_cone(
                    returns[ticker],
                    horizon=horizon,
                    standard_deviations=standard_deviations,
                    simulations=simulations,
                    seed=seed,
                )
                for ticker in returns.columns
            },
            axis=1,
        )

        return apply_rounding(
            forecast_cone, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_probability_of_backtest_overfitting(
        self,
        blocks: int = 16,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Probability of Backtest Overfitting (PBO) of picking the ticker with the best Sharpe
        ratio: how often the ticker that looks best on one half of the history ends up in the bottom half of
        the tickers on the other half, with the Combinatorially Symmetric Cross-Validation (CSCV) of Bailey,
        Borwein, López de Prado and Zhu (2017).

        The Probability of Backtest Overfitting (PBO) of Bailey, Borwein, López de Prado and Zhu (2017) estimates
        how likely it is that the best strategy of a backtest only looked best by chance. It measures how often the
        candidate that looks best on one part of the history ends up in the bottom half of the candidates on the
        rest, with Combinatorially Symmetric Cross-Validation (CSCV).

        The tickers are the candidate strategies, for instance funds to choose from or the variants of a
        strategy (such as the Portfolio of every weighting). The daily returns in the date range are split
        into blocks of equal length and for every way c to pick half of the blocks as the in-sample
        history, with the other half out of sample, the ticker with the highest in-sample Sharpe ratio (mean /
        standard deviation of the daily returns) is selected.

        The formula for the Probability of Backtest Overfitting is as follows:

        - omega_c = Rank_c / (N + 1)
        - lambda_c = ln(omega_c / (1 - omega_c))
        - I_c = 1 if lambda_c <= 0
        - I_c = 0 if lambda_c > 0
        - PBO = sum(c=1..C, I_c) / C

        Where $$Rank_c$$ is the rank of the selected ticker's out-of-sample Sharpe ratio among the N tickers and C
        the number of combinations.

        A PBO close to 0 means the ticker that looked best kept doing well out of sample; around 0.5 or above,
        selecting on the past Sharpe ratio adds nothing and the best backtest is likely overfit.

        For more information, see the following source:

        - Bailey, D.H., Borwein, J.M., López de Prado, M., & Zhu, Q.J. (2017). "The Probability of Backtest
        Overfitting." Journal of Computational Finance, 20(4), 39-69.

        Also known as: PBO, CSCV, combinatorially symmetric cross-validation.

        Referenced against:
        - ffn, calc_prob_backtest_overfitting: https://github.com/pmorissette/ffn/blob/v1.4.1/ffn/core.py#L3165

        Shares similar logic:
        - RiskLabAI, probability_of_backtest_overfitting: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/probability_of_backtest_overfitting.py#L80

        Args:
            blocks (int, optional): The number of blocks the history is split into, even and at least 2. 16 gives
                12,870 combinations, as in the paper. Defaults to 16.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.Series: The Probability of Backtest Overfitting, Average Out-of-Sample Rank, Probability of Loss,
            Performance Degradation and Combinations.

        Notes:
        - It needs at least two tickers; the Benchmark is not one of the candidates. The more tickers, the more
        informative the PBO: with two, the selected one is either the best or the worst out of sample.
        - The Probability of Backtest Overfitting and the Average Out-of-Sample Rank agree with ffn's
        `calc_prob_backtest_overfitting` with the same number of blocks. The daily returns beyond a multiple of
        `blocks` are left out from the end, as in ffn.
        - The Sharpe ratios skip missing returns, so a ticker that trades on other days than the rest (such as
        a cryptocurrency next to stocks) is measured on its own days within each block.
        - The number of blocks is set with `blocks`.
        - The table also gives the Average Out-of-Sample Rank (the mean ω, 0.5 for a random choice), the
        Probability of Loss (the share of combinations in which the selected ticker has a negative
        out-of-sample Sharpe ratio), the Performance Degradation (the slope of the regression of the selected
        ticker's out-of-sample Sharpe ratio on its in-sample Sharpe ratio, negative when a high in-sample Sharpe
        ratio is followed by a low one) and the number of Combinations, C(blocks, blocks / 2).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_probability_of_backtest_overfitting()
        ```

        Which returns:

        |                                     |      Value |
        |:------------------------------------|-----------:|
        | Probability of Backtest Overfitting |     0.2036 |
        | Average Out-of-Sample Rank          |     0.7193 |
        | Probability of Loss                 |     0.0037 |
        | Performance Degradation             |    -0.5347 |
        | Combinations                        | 12870      |
        """
        returns = self._get_column("daily", "Return", within_period=False).loc[
            self._start_date : self._end_date
        ]
        # The first date of the range has no return; dates no ticker traded hold no return either. The Portfolio
        # combines the tickers, so it is no candidate strategy of its own.
        returns = returns.drop(columns="Portfolio", errors="ignore").dropna(how="all")

        probability_of_backtest_overfitting = (
            performance_model.get_probability_of_backtest_overfitting(returns, blocks)
        )

        rounding = rounding if rounding is not None else self._rounding

        return (
            probability_of_backtest_overfitting.round(rounding)
            if rounding is not None
            else probability_of_backtest_overfitting
        )

    @handle_errors
    def get_smoothing_index(
        self,
        period: str = "monthly",
        order: int = 2,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Smoothing Index of Getmansky, Lo and Makarov (2004), how much the returns look smoothed:
        the reported return of an illiquid asset (a hedge fund, private equity, real estate or a stale-priced
        bond fund) carries part of the returns of earlier periods, as if it were a weighted average of the
        true returns.

        The Smoothing Index of Getmansky, Lo and Makarov (2004) measures how smoothed the returns of an asset look.
        The reported return of an illiquid asset (a hedge fund, private equity, real estate or a stale-priced bond
        fund) carries part of the returns of earlier periods, as if it were a weighted average of the true returns.

        The formula for the Smoothing Index is as follows:

        - Observed Return_t = theta_0 * True Return_t + theta_1 * True Return(t-1) + theta_2 * True Return(t-2)
        - theta_0 + theta_1 + theta_2 = 1
        - Smoothing Index = theta_0^2 + theta_1^2 + theta_2^2

        Where the weights theta are those of a moving average model fitted by exact maximum likelihood to the
        de-meaned returns over the date range, normalized to add up to 1. The Smoothing Index is the ξ of Getmansky,
        Lo and Makarov.

        A Smoothing Index of 1 ($$theta_0 = 1$$) means the returns show no smoothing; the lower it is, the more of each
        return is carried over from earlier periods, down to 1 / 3 when the three periods weigh the same. Smoothed
        returns understate the volatility and the correlation with the market and so overstate the Sharpe ratio.

        For more information, see the following source:

        - Getmansky, M., Lo, A.W., & Makarov, I. (2004). "An Econometric Model of Serial Correlation and
        Illiquidity in Hedge Fund Returns." Journal of Financial Economics, 74(3), 529-609.

        Also known as: Getmansky-Lo-Makarov smoothing index.

        Referenced against:
        - statsmodels, ARIMA (order (0, 0, k), without a mean): https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html

        Shares similar logic:
        - PerformanceAnalytics (R), SmoothingIndex: https://github.com/braverock/PerformanceAnalytics/blob/v2.0.4/R/SmoothingIndex.R#L96

        Args:
            period (str, optional): The period of the returns. Options are: "weekly", "monthly", "quarterly",
                "yearly". The paper uses monthly returns. Defaults to "monthly".
            order (int, optional): The number of earlier periods a return carries, k in MA(k). Defaults to 2.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The weights Theta 0 to Theta k and the Smoothing Index as the index, the tickers as the
            columns.

        Notes:
        - Negative moving average coefficients are set to 0 before the weights are normalized, as
        PerformanceAnalytics does by default, since a negative weight on a past return is no smoothing.
        - PerformanceAnalytics fits the model without a mean to the returns as given, where Getmansky, Lo and
        Makarov de-mean them first, as the Toolkit does. On the same (raw) returns the Toolkit's maximum
        likelihood estimate equals that of statsmodels' ARIMA to 3e-8 and PerformanceAnalytics' recorded
        examples to 6e-5, the tolerance of R's optimizer.
        - Liquid stocks have a Smoothing Index close to 1. `get_returns` with unsmoothing removes first order
        smoothing from the returns (Geltner).
        - The moving average model is an MA(2) by default, fitted to the returns of `period`.
        - Related measures: `get_returns` (unsmoothed returns).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "VNQ", "HYG", "PSP"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_smoothing_index()
        ```

        Which returns:

        |                 |   AAPL |   VNQ |   HYG |   PSP |
        |:----------------|-------:|------:|------:|------:|
        | Theta 0         | 0.9572 |     1 | 0.977 |     1 |
        | Theta 1         | 0.0428 |     0 | 0     |     0 |
        | Theta 2         | 0      |     0 | 0.023 |     0 |
        | Smoothing Index | 0.918  |     1 | 0.955 |     1 |
        """
        check_period(period, ["weekly", "monthly", "quarterly", "yearly"])

        returns = (
            self._get_column(period, "Return", within_period=False)
            .loc[self._start_date : self._end_date]
            .dropna(how="all")
        )

        smoothing_index = pd.DataFrame(
            {
                ticker: performance_model.get_smoothing_index(
                    returns[ticker] - returns[ticker].mean(), order
                )
                for ticker in returns.columns
            }
        )

        # The fit needs two returns per weight, so a short history leaves it NaN.
        warn_about_short_histories(
            smoothing_index.notna().any(),
            returns.notna().sum(),
            "smoothing index",
            f"the moving average of order {order} needs {2 * (order + 1)} {period} returns",
            "Pass an earlier start_date, a lower order or a shorter period, such as monthly.",
            needed=2 * (order + 1),
        )

        return apply_rounding(
            smoothing_index, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_variability_weighted_return(
        self,
        period: str | None = None,
        within_period: bool = True,
        rolling: int | None = None,
        tau: float = 2.0,
        maximum_deviation: float = 0.2,
        rounding: int | None = None,
        growth: bool = False,
        lag: int | list[int] = 1,
        standardize: bool = False,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the Variability-Weighted Return (VWR) of an investment portfolio or asset: the
        annualized return reduced by how far the value strays from a steady exponential path with
        the same overall growth.

        The Variability-Weighted Return (VWR) is the annualized return reduced by how far the value strays from a
        steady exponential path with the same overall growth. Two assets with the same return score alike only
        when they got there alike; the one that swung more keeps less of its return, and none of it once the
        standard deviation of its deviations from the steady path reaches a maximum deviation. Unlike the Sharpe
        ratio it stays a return, and it judges the path of the value rather than the spread of the single returns.

        The formula for the Variability-Weighted Return is as follows:

        - bar(r) = mean(ln(1 + Return))
        - Annualized Return = exp(bar(r) * P) - 1
        - Deviation_i = V_i / (V_0 * exp(bar(r) * i)) - 1
        - VWR = Annualized Return * (1 - (Std(Deviation) / `maximum_deviation`)^`tau`)

        Where $$bar(r)$$ is the average log return, V the growth of 1 ($$V_0 = 1$$), i runs from 1 to N, P is the
        number of returns in a year (252 daily returns, 365 for a ticker that
        trades on weekends such as a cryptocurrency, or 52, 12, 4 or 1 for weekly, monthly,
        quarterly or yearly returns), N the number of returns and Std the sample standard
        deviation (with $$n - 1$$ in the denominator). The Annualized Return compounds continuously from the average log
        return, which equals the compounded annual growth over the returns.

        Read the VWR against the Annualized Return of the same asset: while the deviation stays within the maximum
        deviation, the penalty only shrinks the return and keeps its sign, and the VWR reaches zero at the maximum
        deviation. Beyond it the penalty turns negative and flips the sign, so a gaining asset can end with a negative
        VWR and a losing one with a positive one, which is why the VWR is read as a ranking and not as a return.

        Also known as: VWR.

        Shares similar logic:
        - backtrader, VWR: https://github.com/backtrader/backtrader/blob/1.9.74.123/backtrader/analyzers/vwr.py#L32

        Args:
            period (str, optional): The period to use for the calculation. Options are: "daily", "weekly", "monthly",
                "quarterly", "yearly", "all" (one value over the whole date range). Defaults to "quarterly" if the Toolkit
                is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the VWR from the daily returns within each
                period (e.g. each year if period = 'yearly') or from the returns of the periods themselves over
                the whole history. Defaults to True.
            rolling (int | None, optional): The rolling window size to use for the calculation. If set, the
                Variability-Weighted Return is calculated over a rolling window of this many periods across
                the full return history instead of per `period`. At least 2. Defaults to None.
            tau (float, optional): The exponent of the penalty for variability: higher values spare small
                deviations and punish large ones. Defaults to 2.0.
            maximum_deviation (float, optional): The standard deviation of the deviations from the steady path
                at which the return is reduced to zero, as a decimal. Defaults to 0.2.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            growth (bool, optional): Whether to calculate the growth of the values. Defaults to False.
            lag (int | list[int], optional): The lag to use for the growth calculation. Defaults to 1.
            standardize (bool, optional): Whether to standardize (Z-Score) the result. When
                combined with growth=True, standardizes the growth values instead of the raw
                values. Defaults to False.
            transform (str | list[str] | None, optional): Time series steps applied in order, such as
                "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), before growth. A window needs that many periods
                of history, so the first periods can be empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame | pd.Series: The VWR per period and ticker as a decimal, or over the whole history
            one value per ticker.

        Notes:
        - backtrader documents a $$tau$$ of 2 and a maximum deviation of 0.20 (as the crystalbull.com article), but its
        parameters set $$tau$$ to 0.20 and `sdev_max` to 2.0, which makes the penalty $$(s / 2)^0.2$$ and leaves far less
        of the return than the documented definition. The defaults here are the documented ones; a $$tau$$ of 0.2 and a
        maximum deviation of 2.0 give backtrader's default output, which backtrader reports in percent.
        - With a maximum deviation that the deviations exceed, the VWR changes sign: a gain turns into a
        negative value, so compare it only between assets of similar variability or raise `maximum_deviation`.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series, as a weighted
        average of the holdings' VWR is not the VWR of the portfolio.
        - For a rolling period, `period` instead sets the frequency of the returns themselves and the return is
        computed over a rolling window of `rolling` such returns, annualized with the number of such returns
        in a year.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_variability_weighted_return()
        ```

        Which returns:

        |      |    AAPL |    MSFT |      KO |
        |:-----|--------:|--------:|--------:|
        | 2021 |  0.3558 |  0.5444 |  0.1549 |
        | 2022 | -0.2281 | -0.2632 |  0.1007 |
        | 2023 |  0.4289 |  0.5329 | -0.0434 |
        | 2024 |  0.2772 |  0.1237 |  0.0816 |
        | 2025 |  0.0731 |  0.1284 |  0.1487 |
        """
        period = period if period else "quarterly" if self._quarterly else "yearly"

        check_rolling(rolling, self._historical_data, period)
        within_period = within_period and not rolling
        returns = self._get_column(period, "Return", within_period=within_period)
        periods_per_year = self._get_ratio_observations_per_year(
            period,
            rolling=None if within_period else rolling or 1,
            columns=returns.columns,
        )

        variability_weighted_return = performance_model.get_variability_weighted_return(
            (
                returns
                if within_period or rolling
                else returns.loc[self._start_date : self._end_date]
            ),
            periods_per_year,
            tau,
            maximum_deviation,
            window=rolling,
        )

        return finalize_dataset(
            dataset=variability_weighted_return,
            start_date=self._start_date,
            end_date=self._end_date,
            default_rounding=self._rounding,
            growth=growth,
            lag=lag,
            rounding=rounding,
            standardize=standardize,
            axis="rows",
            row_slice=True,
            apply_slice=bool(rolling) or within_period,
            transform=transform,
        )

    @handle_errors
    def get_return_concentration(
        self,
        period: str | None = None,
        within_period: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the concentration of the returns of an investment portfolio or asset, as López de Prado
        measures a strategy's bets: how much of the gains come from a few returns, how much of the losses
        do, and how much the returns cluster in a few months.

        Return concentration, as López de Prado measures a strategy's bets, shows how much of the gains come from a
        few returns, how much of the losses do, and how much the returns cluster in a few months. Each is a
        normalized Herfindahl-Hirschman Index between 0, where every return contributes the same, and 1, where one
        return holds everything. A strategy whose gains rest on a handful of days is more fragile than one that
        earns them steadily, even with the same total.

        The formula for the return concentration is as follows:

        - h = (sum(j=1..N, w_j^2) - 1 / N) / (1 - 1 / N)
        - w_j = x_j / sum(k=1..N, x_k)

        Where $$x_1$$ to $$x_N$$ are N values. The Positive Concentration is h of the returns of 0 or more, the Negative
        Concentration h of the returns below 0 and the Time Concentration h of the number of returns in each
        calendar month.

        For more information, see the following sources:

        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, section 14.5.1
        (Snippet 14.3).
        - Herfindahl, O.C. (1950). "Concentration in the Steel Industry." Columbia University.

        Also known as: bets concentration, HHI of returns, Herfindahl-Hirschman Index of returns.

        Args:
            period (str, optional): The period of the returns over the whole history, or with within_period=True the
                period the daily returns are grouped by. Options are: "daily", "weekly", "monthly", "quarterly", "yearly",
                "all" (one value over the whole date range). Defaults to "daily", or with within_period=True to
                "quarterly" if the Toolkit is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the concentration from the daily returns
                within each period (e.g. each year if period = 'yearly') instead of from the returns of
                `period` over the whole history. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Over the whole history, the concentrations as the index and the tickers as the
            columns. Within periods, the periods as the index and (concentration, ticker) as the columns.

        Notes:
        - A return of exactly 0 counts with the positive returns, as in López de Prado's Snippet 14.3.
        - Every return is a bet, so the Time Concentration of an asset held every day is close to 0 (the
        months differ only in their number of trading days); it tells more about a strategy's returns, where
        the days out of the market are left out of the returns. With weekly or longer returns over the whole
        history, few months hold more than one return.
        - A concentration needs at least three values and is NaN otherwise.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_return_concentration()
        ```

        Which returns:

        |                        |   AAPL |   MSFT |     KO |
        |:-----------------------|-------:|-------:|-------:|
        | Positive Concentration | 0.0015 | 0.0014 | 0.0012 |
        | Negative Concentration | 0.0015 | 0.0015 | 0.0015 |
        | Time Concentration     | 0.0001 | 0.0001 | 0.0001 |
        """
        if not period:
            period = (
                ("quarterly" if self._quarterly else "yearly")
                if within_period
                else "daily"
            )

        returns = self._get_column(period, "Return", within_period=within_period)
        if not within_period:
            returns = returns.loc[self._start_date : self._end_date]

        concentration = performance_model.get_backtest_statistics_table(
            returns, performance_model.get_return_concentration
        )

        return apply_rounding(
            concentration, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_strategy_risk(
        self,
        period: str | None = None,
        within_period: bool = False,
        target_sharpe_ratio: float = 2.0,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ):
        """
        Calculate the strategy risk of López de Prado for an investment portfolio or asset: its returns read as
        bets that either win the average gain or lose the average loss, the Sharpe ratio such a strategy has,
        the precision (share of winning bets) and the number of bets a year it needs to reach a target Sharpe
        ratio, and the probability that its true precision falls short of the one needed, the probability of
        failure.

        Strategy risk, as López de Prado (2018) defines it, is the risk that a strategy does not deliver its target
        Sharpe ratio. It reads the returns as bets that either win the average gain or lose the average loss, and
        asks which precision (share of winning bets) and how many bets a year the strategy needs to reach the
        target, and how likely it is that its true precision falls short of the one needed, the probability of
        failure. Unlike the volatility, which measures the risk of the asset, it measures the risk that the
        strategy does not deliver its target: a small drop of the precision can take a strategy with a high target
        from success to failure.

        The formula for the strategy risk is as follows:

        - Binomial Sharpe Ratio = ((pi_plus - pi_minus) * p + pi_minus) / ((pi_plus - pi_minus) * sqrt(p * (1 - p))) *
          sqrt(n)
        - p_star = (-b + sqrt(b^2 - 4 * a * c)) / (2 * a)
        - a = (n + theta^2) * (pi_plus - pi_minus)^2
        - b = (2 * n * pi_minus - theta^2 * (pi_plus - pi_minus)) * (pi_plus - pi_minus)
        - c = n * (pi_minus)^2
        - n_star = theta^2 * (pi_plus - pi_minus)^2 * p * (1 - p) / ((pi_plus - pi_minus) * p + pi_minus)^2
        - Probability of Failure = Phi((p_star - p) / sqrt(p * (1 - p) / N))

        Where p is the precision, the share of the N returns that are above 0, $$pi_plus$$ the Average Gain, the average
        of the returns above 0, $$pi_minus$$ the Average Loss, the average of the returns of 0 or below, $$p_star$$ the
        Implied Precision, $$n_star$$ the Implied Frequency, n the number of bets a year (252 daily returns, 365 for a
        ticker that trades on weekends such as a cryptocurrency, or 52, 12, 4 or 1 for weekly, monthly, quarterly or
        yearly returns), $$theta$$ the target Sharpe ratio, N the number of returns and $$Phi$$ the standard normal
        distribution function. The Implied Precision is the precision that reaches theta at the measured gains, losses and
        frequency, the Implied Frequency the number of bets a year that reaches theta at the measured precision, gains and
        losses.

        A high Probability of Failure means the measured precision is unlikely to reach the Implied Precision, so the
        strategy is unlikely to deliver the target Sharpe ratio with the bets it makes. Compare the Implied Precision
        with the precision p: the closer they are, the less room for error there is, and the Implied Frequency gives the
        number of bets a year the strategy would need at its current gains and losses. The probability rests on N
        returns, so a short history gives a wide, less reliable estimate.

        For more information, see the following sources:

        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, chapter 15 (Snippets 15.1
        to 15.5).
        - Bailey, D.H. and López de Prado, M. (2014). "The Sharpe Ratio Efficient Frontier." Journal of Risk,
        15(2), 3-44.

        Also known as: probability of strategy failure.

        Shares similar logic:
        - RiskLabAI, implied_precision: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/strategy_risk.py#L82
        - RiskLabAI, bin_frequency: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/strategy_risk.py#L134
        - RiskLabAI, binomial_sharpe_ratio: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/strategy_risk.py#L193
        - RiskLabAI, failure_probability: https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/backtest/strategy_risk.py#L281

        Args:
            period (str, optional): The period of the returns over the whole history, or with within_period=True the
                period the daily returns are grouped by. Options are: "daily", "weekly", "monthly", "quarterly", "yearly",
                "all" (one value over the whole date range). Defaults to "daily", or with within_period=True to
                "quarterly" if the Toolkit is initialised with quarterly=True, otherwise "yearly".
            within_period (bool, optional): Whether to calculate the strategy risk from the daily returns
                within each period (e.g. each year if period = 'yearly') instead of from the returns of
                `period` over the whole history. Defaults to False.
            target_sharpe_ratio (float, optional): The annualized Sharpe ratio the strategy should reach.
                Defaults to 2.0, as López de Prado.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Over the whole history, the Precision, Average Gain, Average Loss, Bets per Year,
            Binomial Sharpe Ratio, Implied Precision, Implied Frequency and Probability of Failure as the index
            and the tickers as the columns. Within periods, the periods as the index and (measure, ticker) as the
            columns.

        Notes:
        - A return of exactly 0 counts as a losing bet, as in López de Prado's Snippet 15.5, so every bet either
        wins or loses.
        - The probability of failure compares the implied precision with the distribution of the measured
        precision over the N bets, whose standard error is $$sqrt(p * (1 - p) / N)$$, the spread of its bootstrap
        distribution. López de Prado's Snippet 15.5 approximates it with a normal distribution with a standard
        deviation of p x ($$1 - p$$), which does not shrink with the number of bets; RiskLabAI uses the standard error
        but returns N((p - p*) / SE), the probability of success, and solves the implied precision with the loss
        as a positive number.
        - The Implied Precision is NaN when no precision reaches the target with these gains and losses, the
        Implied Frequency when the average bet loses money (or makes money for a negative target).
        - The Binomial Sharpe Ratio has no risk free rate, as López de Prado's.
        - The Portfolio of a Portfolio's Toolkit is measured on its own daily return series.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT", "KO"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.performance.get_strategy_risk()
        ```

        Which returns:

        |                        |      AAPL |     MSFT |        KO |
        |:-----------------------|----------:|---------:|----------:|
        | Precision              |    0.5303 |   0.5239 |    0.5279 |
        | Average Gain           |    0.0125 |   0.012  |    0.0073 |
        | Average Loss           |   -0.0125 |  -0.0115 |   -0.0074 |
        | Bets per Year          |  252      | 252      |  252      |
        | Binomial Sharpe Ratio  |    0.9746 |   1.0813 |    0.8521 |
        | Implied Precision      |    0.5622 |   0.5525 |    0.5636 |
        | Implied Frequency      | 1061.26   | 862.049  | 1388.41   |
        | Probability of Failure |    0.9881 |   0.9788 |    0.9943 |
        """
        if not period:
            period = (
                ("quarterly" if self._quarterly else "yearly")
                if within_period
                else "daily"
            )

        returns = self._get_column(period, "Return", within_period=within_period)
        if not within_period:
            returns = returns.loc[self._start_date : self._end_date]

        if returns.dropna(how="all").empty:
            logger.warning(
                "There are no %s returns between %s and %s, so the strategy risk is empty.",  # noqa: E501
                period,
                self._start_date,
                self._end_date,
            )
            return performance_model.get_backtest_statistics_table(
                returns.iloc[:0],
                performance_model.get_strategy_risk,
                frequency=np.nan,
                target_sharpe_ratio=target_sharpe_ratio,
            ).iloc[:0]

        # The bets in a year: the daily returns within each period, or the returns of `period`
        # over the whole history (the daily returns of each ticker's own calendar).
        bets_per_year = self._get_ratio_observations_per_year(
            period, rolling=None if within_period else 1, columns=returns.columns
        )

        strategy_risk = performance_model.get_backtest_statistics_table(
            returns,
            performance_model.get_strategy_risk,
            frequency=bets_per_year,
            target_sharpe_ratio=target_sharpe_ratio,
        )

        return apply_rounding(
            strategy_risk, rounding if rounding is not None else self._rounding
        )
