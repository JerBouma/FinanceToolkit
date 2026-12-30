"""Statistics Module"""

__docformat__ = "google"

from typing import Literal

import pandas as pd

from financetoolkit.econometrics.helpers import BENCHMARK_TICKER, calculate_per_series
from financetoolkit.econometrics.statistics import (
    entropy_model,
    spectral_model,
    statistics_model,
)
from financetoolkit.helpers import calculate_per_window, handle_portfolio
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
    validate_window,
)
from financetoolkit.utilities.logger_model import QUALIFIES_ANSWER, get_logger
from financetoolkit.utilities.sources_model import track_sources
from financetoolkit.utilities.statistics_model import (
    apply_rounding,
    get_shared_observations,
    warn_about_short_histories,
)
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

logger = get_logger()


@filter_shown_columns
@track_sources
class StatisticsEconometrics:
    """
    Statistics of a series, over its full history or a rolling window: the rolling linear regression and slope, the correlation with another series, the percentile (the median by default), percent rank, z-score, mean absolute deviation and standard error, and the entropies and complexity of a series: sample, approximate, permutation, spectral, SVD, Shannon, Lempel-Ziv, Kontoyiannis and share entropy, the Lempel-Ziv complexity and the Hjorth parameters, and the spectral density and coherence.
    """

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_linear_regression(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        window: int = 14,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the rolling Linear Regression of a price series: the end point of the
        least-squares line over the window, its slope, intercept and angle, and the Time Series
        Forecast one period ahead.

        A rolling linear regression fits a straight line through the prices of every window by ordinary least squares.
        Its end point is a moving average that lags less than a simple average, as it follows the trend of the window
        rather than its middle; Chande and Kroll call it the linear regression indicator. The slope of the line is the
        trend in price per period, and the Time Series Forecast extends the line by one period.

        The formula for the Linear Regression is as follows:

        - b_1 = sum((x - mean(x)) * (Close - mean(Close))) / sum((x - mean(x))^2)
        - b_0 = mean(Close) - b_1 * mean(x)
        - Linear Regression = b_0 + b_1 * (`window` - 1)
        - Time Series Forecast = b_0 + b_1 * `window`
        - Angle = arctan(b_1) * 180 / pi

        Where x is the time, 0, ..., $$n - 1$$ from the oldest price of a window of n prices to the latest, $$b_1$$ the
        Slope and $$b_0$$ the Intercept, the line at the oldest period of the window. The Linear Regression is the line at
        the latest period, the Time Series Forecast the line one period ahead and the Angle is in degrees.

        A price above a rising regression line lies above the trend of the window, and a negative slope means the
        trend of the window points down.

        For more information, see the following sources:

        - Chande, T.S. & Kroll, S. (1994). "The New Technical Trader." Wiley.

        Referenced against:
        - TA-Lib, LINEARREG, LINEARREG_SLOPE, LINEARREG_INTERCEPT, LINEARREG_ANGLE, TSF: https://ta-lib.org/functions/linearreg.html
        - Tulip Indicators, linreg: https://tulipindicators.org/linreg
        - pandas-ta-classic, linreg: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/overlap/linreg.py#L92

        Also known as: LINEARREG, linear regression indicator, end-point moving average, least squares moving average,
        LSMA, TSF, time series forecast.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            window (int, optional): The number of periods the line is fitted over, at least 2.
                Defaults to 14.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.DataFrame:
            Linear Regression, Slope, Intercept, Angle and Time Series Forecast.

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Linear Regression for each
          asset, each over the dates it has a value. The first value needs a full window of data from the start date.
        - The columns agree with TA-Lib's LINEARREG, `LINEARREG_SLOPE`, `LINEARREG_INTERCEPT`, `LINEARREG_ANGLE` and TSF.
        - The slope is in price per period and the angle depends on the scale of the prices, so neither compares
          across securities with different share prices; the Correlation Trend Indicator
          (`toolkit.technicals.get_correlation_trend_indicator`) does.
        - The window is 14 periods by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_linear_regression().xs("AAPL", level=1, axis="columns").tail(5)
        ```

        Which returns:

        | Date       |    Angle |   Intercept |   Linear Regression |   Slope |   Time Series Forecast |
        |:-----------|---------:|------------:|--------------------:|--------:|-----------------------:|
        | 2025-12-24 | -30.142  |     277.998 |             270.449 | -0.5807 |                269.868 |
        | 2025-12-26 | -27.157  |     277.175 |             270.506 | -0.513  |                269.993 |
        | 2025-12-29 | -23.7844 |     276.411 |             270.682 | -0.4407 |                270.241 |
        | 2025-12-30 | -21.4583 |     275.809 |             270.7   | -0.3931 |                270.306 |
        | 2025-12-31 | -17.2038 |     274.774 |             270.749 | -0.3096 |                270.44  |
        """
        validate_window("window", window, 2)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        linear_regression = calculate_per_series(
            data, statistics_model.get_linear_regression, window
        )
        warn_about_short_histories(
            linear_regression.notna().any().groupby(level=1).any(),
            data.notna().sum(),
            "linear regression",
            f"the regression window needs {window} {period} observations",
            "Pass a shorter window, an earlier start_date or a shorter period, such as daily.",
            needed=window,
        )

        return apply_rounding(
            linear_regression, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_slope(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        window: int = 1,
        as_angle: bool = False,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Slope of a price series: the average change in price per period over a
        window.

        The slope of a price series is the rise over the run between the price a window ago and the latest price: the
        average change in price per period over the window. The slope over one period is the change from the previous
        close.

        The formula for the Slope is as follows:

        - Slope = (Close - Close(t-window)) / `window`
        - Angle = arctan(Slope) * 180 / pi

        Where Close is the latest price, Close(t-window) the price a window ago and the Angle is in degrees.

        Only the two ends of the window count, so a single unusual price at either end moves the slope; the
        least-squares slope of a linear regression uses every price of the window.

        Referenced against:
        - pandas-ta-classic, slope: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/momentum/slope.py#L12

        Also known as: rise over run, average change per period.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            window (int, optional): The number of periods between the two prices. Defaults to 1.
            as_angle (bool, optional): Whether to return the angle of the slope in degrees instead
                of the slope. Defaults to False.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.DataFrame:
            Slope values, in price per period, or in degrees with `as_angle`.

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Slope for each asset, each
          over the dates it has a value. The first value needs a full window of data from the start date.
        - The slope agrees with pandas-ta-classic's slope, also as an angle in degrees (pandas-ta-classic
          gives radians unless asked for degrees).
        - The slope is in price per period, so it does not compare across securities with different share
          prices.
        - The window is 1 period by default.
        - Related measures: `get_linear_regression`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_slope(window=5).tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |
        |:-----------|--------:|--------:|
        | 2025-12-24 |  0.3926 |  2.3604 |
        | 2025-12-26 |  0.2412 |  0.7399 |
        | 2025-12-29 |  0.0179 |  0.2341 |
        | 2025-12-30 |  0.4205 |  0.5078 |
        | 2025-12-31 | -0.0997 | -0.6407 |
        """
        validate_window("window", window, 1)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        slope = calculate_per_series(data, statistics_model.get_slope, window, as_angle)

        return apply_rounding(
            slope, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_correlation(
        self,
        period: str | None = None,
        column: str = "Return",
        rolling: int | None = None,
        against: str | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
        lags: int | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Pearson Correlation of every series with another: how closely they move
        together, with the benchmark, another ticker of the Toolkit (or series of the data) or
        another price column of the same ticker, such as the high against the low.

        The Pearson correlation measures how closely two series move together in a straight-line relation. It is +1
        when the two series move up and down together, -1 when they move in opposite directions and around 0 when they
        are unrelated. A series can be correlated with the benchmark, another ticker or another price column of the
        same ticker, such as the high against the low.

        The formula for the correlation is as follows:

        - Correlation = Covariance(X, Y) / (StdDev(X) * StdDev(Y))

        Where X is the series of each asset and Y the series it is compared with, over the whole sample or over every
        rolling window.

        The cross-correlation is the correlation with the other series shifted forward or back, which shows which of
        the two leads:

        - ρ(k) = Corr(Xₜ, Yₜ₊ₖ) for k = -`lags`..`lags`, over the dates where both exist; a large ρ(k)
          at a positive k means the asset moves first and the other series follows k periods later

        By default the correlation is that of the returns, so it shows whether the moves of two assets go together. On
        price levels (the adjusted close), two series that both trend have a high correlation even when their daily
        moves are unrelated, so it then shows whether two prices follow the same course rather than whether their
        returns are related.

        For more information, see the following sources:

        - Pearson, K. (1895). "Notes on Regression and Inheritance in the Case of Two Parents."
          Proceedings of the Royal Society of London, 58, 240-242.
        - Box, G.E.P. and Jenkins, G.M. (1970). "Time Series Analysis: Forecasting and
          Control." Holden-Day, chapter 11.

        Referenced against:
        - TA-Lib, CORREL: https://ta-lib.org/functions/correl.html
        - pandas-ta-classic, correl: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/correl.py#L11

        Also known as: CORREL, Pearson correlation coefficient, cross-correlation, CCF.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column that is correlated: "Return" for the
                returns (the changes of the series), "Adj Close" for the prices (the series as given
                with `Econometrics(data=...)`) or another price column such as "High". Defaults to
                "Return".
            rolling (int | None, optional): The number of periods of a rolling window, at least 2.
                Defaults to None, which calculates one value over the full history of every asset.
            against (str | None, optional): What to correlate with: a ticker of the Toolkit (or a
                series of the data), such as "Benchmark" or "MSFT", or another column of the same
                ticker, such as "Low" with column="High". Defaults to None, which uses the
                Benchmark or, without one, the second series.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            lags (int | None, optional): The largest lag of the cross-correlation, in both
                directions. Defaults to None, which correlates the series on the same dates.

        Returns:
            pd.Series | pd.DataFrame:
            The correlation between -1 and 1 per asset, with `rolling` per date (a column per
            asset) or with `lags` per lag (a column per asset). The series it is correlated with is left out, as its correlation with itself
            is 1.

        Notes:
        - The method takes the `column` series of the specified `period` and correlates each asset with
          `against` over the dates both have a value, so a cryptocurrency's weekends do not count against
          a stock. The returns of two series are those between the dates both traded: the returns of the
          dates only one of them traded are compounded into the next date both traded, so a coin's move
          over the weekend is paired with the stock's move from Friday to Monday. With `rolling`, the first
          value needs a full window of data from the start date.
        - The rolling correlation agrees with TA-Lib's CORREL and pandas-ta-classic's correl, which take the
          series as given; TA-Lib's default compares the high with the low.
        - A window in which either series is flat has no correlation and is missing, where TA-Lib and pandas-ta-
          classic give 0.
        - X is the column series (Return by default) of each asset and Y that of against; the cross-correlation
          applies with lags.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_correlation(rolling=30).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |
        |:-----------|-------:|-------:|
        | 2025-12-24 | 0.4834 | 0.3484 |
        | 2025-12-26 | 0.4882 | 0.3495 |
        | 2025-12-29 | 0.5123 | 0.2947 |
        | 2025-12-30 | 0.5132 | 0.3062 |
        | 2025-12-31 | 0.4705 | 0.315  |
        """
        validate_window("rolling", rolling, 2)
        period = period if period else "daily"

        data = self._get_series_column(period, column)
        series = list(data.columns)

        if against is None:
            against = (
                BENCHMARK_TICKER
                if BENCHMARK_TICKER in series
                else series[1] if len(series) > 1 else None
            )
            # Without a benchmark the second series is the one every other is compared with.
            if against not in (None, BENCHMARK_TICKER):
                logger.warning(
                    "against was not given, so every series is correlated with %s, the second "
                    "one.",
                    against,
                    extra=QUALIFIES_ANSWER,
                )

        if against in series:
            # The same series of another asset, e.g. the returns of the Benchmark.
            others = {name: data[against] for name in series if name != against}
        elif against is not None and against in self._historical_data[
            period
        ].columns.get_level_values(0):
            # Another column of the same asset, e.g. the low against the high.
            other_data = self._get_series_column(period, against)
            others = {name: other_data[name] for name in series}
        else:
            raise InvalidArgumentError(
                f"{against} is neither a series of the data nor one of its columns; choose "
                f"from {', '.join(series)}."
            )

        if not include_benchmark:
            others.pop(BENCHMARK_TICKER, None)

        # The returns of two series are paired over the same span: those of the dates only one
        # traded (a coin's weekend) are compounded into the next date both traded, as for the
        # Beta, rather than a coin's move since Sunday meeting a stock's move since Friday.
        between_shared_dates = against in series

        if lags is not None:
            if rolling is not None or lags < 1:
                raise InvalidArgumentError(
                    "lags takes a positive number of periods and no rolling window."
                )

            cross_correlation = {}
            for name, other in others.items():
                # Shifted along the dates both have, so a lag is a period of both.
                pair = pd.concat([data[name], other], axis=1)
                pair = (
                    get_shared_observations(pair, column, self._changes)
                    if between_shared_dates
                    else pair.dropna()
                )
                cross_correlation[name] = statistics_model.get_cross_correlation(
                    pair.iloc[:, 0], pair.iloc[:, 1], lags
                )

            return apply_rounding(
                pd.DataFrame(cross_correlation),
                rounding if rounding is not None else self._rounding,
            )

        correlation = {}
        for name, other in others.items():
            # Over the dates both have a value, so neither counts the other's holidays.
            pair = pd.concat([data[name], other], axis=1)
            pair = (
                get_shared_observations(pair, column, self._changes)
                if between_shared_dates
                else pair.dropna()
            )
            correlation[name] = statistics_model.get_correlation(
                pair.iloc[:, 0], pair.iloc[:, 1], rolling
            )

        correlation = (
            pd.Series(correlation, dtype=float)
            if rolling is None
            else pd.DataFrame(
                {
                    name: value.reindex(data.index)
                    for name, value in correlation.items()
                },
                index=data.index,
            )
        )

        return apply_rounding(
            correlation, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_percentile(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        rolling: int | None = None,
        percentile: float = 0.5,
        method: str = "linear",
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Percentile of a series: the value below which a given share of the
        observations lies, by default the median (0.5), such as the upper quartile (0.75).

        A percentile of a series is the value below which a given share of its observations lies: the 0.5 quantile (the
        50th percentile) is the median and the 0.75 quantile (the 75th percentile) the upper quartile. The rolling
        median is a moving average that a single outlier, such as one day with a spike, does not pull along, as it
        depends only on the order of the prices.

        The formula for the Percentile is as follows:

        - Position = `percentile` * (n - 1)
        - Linear = y_j + (Position - j) * (y_{j+1} - y_j)
        - j = floor(Position)
        - Nearest Rank = y_{k-1}
        - k = ceil(`percentile` * n)

        Where n is the number of observations of the whole sample or of the rolling window and $$y_0$$ to
        $$y_{n-1}$$ are the values sorted from small to large, positions counted from 0. Linear interpolates between
        the two values around the
        position (Hyndman and Fan's definition 7); the 0.5 quantile is then the median, the middle value or the mean of
        the two middle values. Nearest Rank is the k-th smallest value (Hyndman and Fan's definition 1).

        A percentile is a value on the scale of the series: the 0.05 percentile of returns is the return that only 5% of
        the observations fell below. The method matters for short series, as Linear interpolates between values while
        Nearest Rank jumps from one to the next, so the two differ most when n is small. A rolling percentile moves with
        its window, so compare it over the same window.

        For more information, see the following sources:

        - Hyndman, R.J. & Fan, Y. (1996). "Sample Quantiles in Statistical Packages." The
          American Statistician, 50(4), 361-365.
        - Tukey, J.W. (1977). "Exploratory Data Analysis." Addison-Wesley, for running medians.

        Referenced against:
        - TA-Lib, PERCENTILE: https://ta-lib.org/functions/percentile.html
        - TA-Lib, MEDIAN: https://ta-lib.org/functions/median.html
        - pandas-ta-classic, quantile: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/quantile.py#L12
        - pandas-ta-classic, median: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/median.py#L12
        - finta, SMM: https://github.com/peerchemist/finta/blob/v0.25/finta/finta.py#L13

        Also known as: PERCENTILE, MEDIAN, quantile, rolling quantile, moving percentile, moving median, simple moving
        median, SMM.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            rolling (int | None, optional): The number of periods of a rolling window, at least 1.
                Defaults to None, which calculates one value over the full history of every asset.
            percentile (float, optional): The percentile as a decimal between 0 and 1. Defaults
                to 0.5, the median.
            method (str, optional): The percentile definition. Options are: "linear" (Hyndman and
                Fan's definition 7), "nearest_rank" (Hyndman and Fan's definition 1). Defaults to
                "linear".
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The percentile per asset, or with `rolling` per date (a column per asset).

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Percentile for each asset,
          each over the dates it has a value. With `rolling`, the first value needs a full window of data from the
          start date.
        - The nearest rank agrees with TA-Lib's PERCENTILE, and the linear interpolation with pandas-ta-classic's
          quantile. The linear 0.5 quantile, the median, agrees with TA-Lib's MEDIAN, pandas-ta-classic's median
          and finta's SMM (whose default window is 9).
        - The percentile is a decimal (0.5 is the median) where TA-Lib takes a percentage.
        - The percentile is 0.5 and the method the linear interpolation by default.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_percentile(rolling=30).tail(5)
        ```

        Which returns:

        | Date       |    AAPL |    MSFT |
        |:-----------|--------:|--------:|
        | 2025-12-24 | 273.408 | 481.221 |
        | 2025-12-26 | 273.408 | 481.221 |
        | 2025-12-29 | 273.408 | 481.221 |
        | 2025-12-30 | 273.408 | 481.221 |
        | 2025-12-31 | 273.408 | 480.468 |
        """
        validate_window("rolling", rolling, 1)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        percentile_values = calculate_per_series(
            data, statistics_model.get_percentile, rolling, percentile, method
        )

        return apply_rounding(
            percentile_values, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_percent_rank(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        rolling: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Percent Rank of a price series: the share of the earlier prices that are
        lower than the latest price, over the full history or a rolling window.

        The Percent Rank of a price is the share of the earlier prices that are lower than it, which ranks the price
        within its history. A Percent Rank of 1 means the price is above every earlier price, a new high for the
        window, and 0 that it is at or below all of them. Connors uses it in ConnorsRSI to rank the latest return.

        The formula for the Percent Rank is as follows:

        - Percent Rank = sum(i=1..`window`, I_i) / `window`
        - I_i = 1 if Close(t - i) < Close(t)
        - I_i = 0 if Close(t - i) >= Close(t)

        Where $$Close(t)$$ is the latest price and the window holds the earlier prices it is compared with: every earlier
        observation ($$n - 1$$ of them) over the full history, or the prices of the rolling window.

        A Percent Rank near 1 marks a price close to the top of its range and near 0 one close to the bottom, without
        any assumption about the distribution of the prices, so an outlier moves it no more than any other price.
        Over a rolling window it works as a bounded oscillator: a value above 0.9 says the price is higher than 90% of
        the window, a stretched level for a mean-reversion strategy and a confirmation of strength for a trend follower.
        It only counts the order of the prices, not how far apart they are, so two very different rallies can share
        the same Percent Rank.

        For more information, see the following sources:

        - Connors, L., Alvarez, C. & Radtke, M. (2012). "An Introduction to ConnorsRSI."
          Connors Research Trading Strategy Series.

        Referenced against:
        - TA-Lib, PERCENTRANK: https://ta-lib.org/functions/percentrank.html

        Also known as: PERCENTRANK, percentile rank, percent rank.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            rolling (int | None, optional): The number of previous periods of a rolling window, at least 1.
                Defaults to None, which ranks the latest value among every earlier one of every
                asset.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The Percent Rank of the latest value as a decimal per asset, or with `rolling` per date
            (a column per asset).

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Percent Rank for each asset,
          each over the dates it has a value.
        - The Percent Rank agrees with TA-Lib's PERCENTRANK divided by 100: a decimal between 0 and 1 where TA-Lib
          gives a percentage.
        - With `rolling`, the latest price is compared with the `rolling` prices before it, so the first value needs
          `rolling` + 1 prices from the start date.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_percent_rank(rolling=100).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |
        |:-----------|-------:|-------:|
        | 2025-12-24 |   0.83 |   0.2  |
        | 2025-12-26 |   0.8  |   0.2  |
        | 2025-12-29 |   0.82 |   0.2  |
        | 2025-12-30 |   0.78 |   0.21 |
        | 2025-12-31 |   0.73 |   0.13 |
        """
        validate_window("rolling", rolling, 1)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        percent_rank = calculate_per_series(
            data, statistics_model.get_percent_rank, rolling
        )

        return apply_rounding(
            percent_rank, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_z_score(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        rolling: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Z-Score of a price series: the number of standard deviations the latest
        price lies above or below its average, over the full history or a rolling window.

        The Z-Score of a price is the number of standard deviations it lies above or below its average. A rolling
        Z-Score of 2 puts the price two standard deviations above its average of the window, on the upper Bollinger
        Band of the same window measured with the sample standard deviation.

        The formula for the Z-Score is as follows:

        - Z-Score = (Close - Mean(Close)) / StdDev(Close)

        Where Mean(Close) and StdDev(Close) are the mean and the sample standard deviation (with $$n - 1$$ in the
        denominator) of the full history or of every rolling window.

        A large absolute value marks a price far from its average: for normally distributed prices about 95% of the
        values lie within 2 of it, so a Z-Score beyond 2 or -2 is unusual and one beyond 3 rare. Prices are rarely
        normal and trend over time, so over the full history the Z-Score mostly reflects the trend; a rolling window
        compares the price with its recent range instead, which is how mean-reversion strategies use it, buying below
        -2 and selling above 2 for a price that returns to its average. It is in units of the dispersion of the
        window, so the same move gives a smaller Z-Score after a volatile stretch than after a calm one.

        Referenced against:
        - pandas-ta-classic, zscore: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/zscore.py#L12

        Also known as: standard score, ZSCORE.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            rolling (int | None, optional): The number of periods of a rolling window, at least 2.
                Defaults to None, which scores the latest value against the mean and standard deviation of the
                full history of every asset.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The Z-Score of the latest value per asset, or with `rolling` per date (a column per
            asset).

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Z-Score for each asset, each
          over the dates it has a value. With `rolling`, the first value needs a full window of data from the start
          date.
        - The rolling Z-Score agrees with pandas-ta-classic's zscore; its `cdl_z` applies the same score to the open,
          high, low and close.
        - A window of flat prices has no standard deviation and is missing, where pandas-ta-classic gives 0.
        - The `standardize` parameter instead standardizes every value of the result over the whole date range shown.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_z_score(rolling=30).tail(5)
        ```

        Which returns:

        | Date       |    AAPL |   MSFT |
        |:-----------|--------:|-------:|
        | 2025-12-24 | -0.2834 | 0.1807 |
        | 2025-12-26 | -0.3665 | 0.2499 |
        | 2025-12-29 | -0.2992 | 0.2546 |
        | 2025-12-30 | -0.4439 | 0.4538 |
        | 2025-12-31 | -0.7516 | 0.0311 |
        """
        validate_window("rolling", rolling, 2)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        z_score = calculate_per_series(data, statistics_model.get_z_score, rolling)

        return apply_rounding(
            z_score, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_mean_absolute_deviation(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        rolling: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Mean Absolute Deviation of a price series: the average distance of the
        prices from their mean, over the full history or a rolling window.

        The Mean Absolute Deviation of a price series is the average distance of the prices from their mean. It
        measures the dispersion of the prices like the standard deviation, but without squaring the deviations, so a
        single large deviation weighs less. Lambert's Commodity Channel Index divides by it.

        The formula for the Mean Absolute Deviation is as follows:

        - Mean Absolute Deviation = sum(i=0..n-1, abs(Close(t - i) - mean(Close))) / n

        Where n is the number of observations of the full history or of the rolling window, and $$mean(Close)$$ the
        average of those same observations.

        The Mean Absolute Deviation is in the units of the price, so it compares only between series of a similar
        price level; dividing it by the mean gives a relative figure. For normally distributed prices it is about 0.8
        times the standard deviation, and a ratio well below that points to a few large deviations, fat tails, that
        the standard deviation weighs more heavily. A rising rolling Mean Absolute Deviation shows the prices
        spreading out, as in a breakout or a sell-off, and a falling one a market that is settling into a range.

        For more information, see the following sources:

        - Lambert, D.R. (1980). "Commodity Channel Index: Tool for Trading Cyclic Trends."
          Commodities, October 1980.

        Referenced against:
        - TA-Lib, AVGDEV: https://ta-lib.org/functions/avgdev.html
        - pandas-ta-classic, mad: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/mad.py#L12
        - pandas-ta-classic, md: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/md.py#L12
        - Tulip Indicators, md: https://tulipindicators.org/md

        Also known as: AVGDEV, average deviation, mean deviation, MAD, MD.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            rolling (int | None, optional): The number of periods of a rolling window, at least 1.
                Defaults to None, which calculates one value over the full history of every asset.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The Mean Absolute Deviation in price units per asset, or with `rolling` per date (a
            column per asset).

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Mean Absolute Deviation for
          each asset, each over the dates it has a value. With `rolling`, the first value needs a full window of data
          from the start date.
        - The rolling deviation agrees with TA-Lib's AVGDEV, pandas-ta-classic's mad and md (whose default window is
          30) and Tulip Indicators' md.
        - `toolkit.risk.get_mean_absolute_deviation` measures the daily returns within each period instead of
          the prices of the full history or a rolling window.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_mean_absolute_deviation(rolling=14).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |
        |:-----------|-------:|-------:|
        | 2025-12-24 | 2.5438 | 4.4227 |
        | 2025-12-26 | 2.3046 | 4.653  |
        | 2025-12-29 | 2.0477 | 4.4546 |
        | 2025-12-30 | 1.8328 | 4.2249 |
        | 2025-12-31 | 1.4702 | 3.8222 |
        """
        validate_window("rolling", rolling, 1)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        mean_absolute_deviation = calculate_per_series(
            data, statistics_model.get_mean_absolute_deviation, rolling
        )

        return apply_rounding(
            mean_absolute_deviation,
            rounding if rounding is not None else self._rounding,
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_standard_error(
        self,
        period: str | None = None,
        column: str = "Adj Close",
        rolling: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Standard Error of the mean of a price series: how uncertain the average
        price is as an estimate of the mean, over the full history or a rolling window.

        The standard error of the mean measures how uncertain the average of a series is as an estimate of its true
        mean. It is the standard deviation divided by the square root of the number of observations, so it shrinks as
        more observations are averaged.

        The formula for the Standard Error is as follows:

        - Standard Error = StdDev(Close) / sqrt(n)

        Where StdDev(Close) is the sample standard deviation (with $$n - 1$$ in the denominator) and n the number of
        observations of the full history or of the rolling window.

        For a rolling window it is the uncertainty of the moving average as an estimate of the mean price of the
        window: the moving average plus and minus two standard errors spans roughly where that mean lies.

        Referenced against:
        - pandas-ta-classic, stderr: https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/stderr.py#L12

        Shares similar logic:
        - Tulip Indicators, stderr: https://tulipindicators.org/stderr

        Also known as: STDERR, standard error of the mean, SEM.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the statistic is calculated on: "Adj Close"
                for the prices (the series as given with `Econometrics(data=...)`), "Close" for the
                traded prices or "Return" for the returns (the changes of the series). Defaults to "Adj Close".
            rolling (int | None, optional): The number of periods of a rolling window, at least 2.
                Defaults to None, which calculates one value over the full history of every asset.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The Standard Error in price units per asset, or with `rolling` per date (a column per
            asset).

        Notes:
        - The method takes the `column` series of the specified `period` and calculates the Standard Error for each
          asset, each over the dates it has a value. With `rolling`, the first value needs a full window of data from
          the start date.
        - The rolling standard error agrees with pandas-ta-classic's stderr. Unlike this, Tulip Indicators' stderr uses
          the population standard deviation (with n in the denominator), which is $$sqrt((n - 1) / n)$$ times this value.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_standard_error(rolling=14).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |
        |:-----------|-------:|-------:|
        | 2025-12-24 | 0.7619 | 1.4639 |
        | 2025-12-26 | 0.7182 | 1.4995 |
        | 2025-12-29 | 0.6802 | 1.416  |
        | 2025-12-30 | 0.6541 | 1.2939 |
        | 2025-12-31 | 0.5702 | 1.2523 |
        """
        validate_window("rolling", rolling, 2)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        standard_error = calculate_per_series(
            data, statistics_model.get_standard_error, rolling
        )

        return apply_rounding(
            standard_error, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_entropy(
        self,
        method: Literal[
            "sample",
            "approximate",
            "permutation",
            "spectral",
            "svd",
            "shannon",
            "lempel_ziv",
            "kontoyiannis",
            "share",
        ] = "sample",
        period: str | None = None,
        column: str | None = None,
        rolling: int | None = None,
        order: int | None = None,
        delay: int = 1,
        tolerance: float = 0.2,
        normalize: bool = True,
        base: float = 2.0,
        estimator: str = "periodogram",
        encoding: str = "binary",
        bins: int = 10,
        word_length: int = 1,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Entropy of a series, by default the returns: how irregular and
        unpredictable it is, from the sample entropy of Richman and Moorman to the entropies of
        encoded returns of López de Prado, over the full history or a rolling window.

        An entropy measures how irregular and unpredictable a series is. It is low for a series that repeats itself,
        trends or is driven by a few cycles, and high for a series that looks like noise. The entropies come from
        information theory (Shannon, 1948) and from the study of physiological signals such as heart rate and EEG, where
        they tell regular rhythms from irregular ones; López de Prado (2018) applies them to financial series as
        features of how much structure the returns hold. They differ in what they count: matching stretches of values,
        the order of values, the spread of the power spectrum, or the symbols of encoded returns. On returns that are
        close to noise, the entropies sit near their maximum, so they are of most use to compare assets or
        periods with each other, such as a rolling value over time, rather than as an absolute level.

        The Sample Entropy (SampEn) of Richman and Moorman (2000) is the negative logarithm of the conditional
        probability that two stretches of m values that are alike stay alike at the next value. It improves on the
        Approximate Entropy, which counts every stretch as a match of itself: leaving out these self-matches removes the
        bias towards regularity in short series and makes the value depend less on the length of the series.

        The formula for the Sample Entropy first sets the tolerance r, a multiple c of the sample standard deviation of
        the series x (c is 0.2 by default):

        - r = c * std(x)

        Two templates, the stretches of m values (2 by default) from positions i and j, are alike when their largest
        distance over the positions $$k = 0$$ to $$m - 1$$ is at most r:

        - D_m(i, j) = max(abs(x(i + k) - x(j + k)))

        B counts the pairs of different templates of m values that are alike and A the same for $$m + 1$$ values, both
        over the same $$N - m$$ templates of the N values; the entropy is the negative logarithm of their ratio:

        - SampEn = -ln(A / B)

        A low Sample Entropy means stretches that are alike tend to stay alike, a regular series; a high value an
        irregular one. It has no unit and depends on m and r, so values are only comparable at the same settings. When
        no two templates match, as in a very short series, it is undefined.

        The Approximate Entropy (ApEn) of Pincus (1991) is the average logarithmic likelihood that stretches of m values
        that are alike stay alike at the next value. It was built for the short and noisy series of clinical data, where
        the entropies of dynamical systems theory need far more observations.

        The formula for the Approximate Entropy first sets the tolerance r, a multiple c of the sample standard
        deviation of the series x (c is 0.2 by default):

        - r = c * std(x)

        Two templates, the stretches of m values (2 by default) from positions i and j, are alike when their largest
        distance over the positions $$k = 0$$ to $$m - 1$$ is at most r:

        - D_m(i, j) = max(abs(x(i + k) - x(j + k)))

        $$C_i(m)$$ is the share of the templates of m values within r of template i, itself included, and $$Phi(m)$$ the
        average of their logarithms:

        - Phi(m) = mean(ln(C_i(m)))

        The entropy is the drop in $$Phi$$ from templates of m values to templates of $$m + 1$$ values:

        - ApEn = Phi(m) - Phi(m + 1)

        A low Approximate Entropy means a regular series, a high value an irregular one. Counting every template as a
        match of itself keeps the logarithms finite but biases the value towards regularity in short series and makes it
        depend on the length of the series; the Sample Entropy removes that bias.

        The Permutation Entropy of Bandt and Pompe (2002) is the Shannon entropy of the ordinal patterns of a series:
        the order in which n values $$tau$$ periods apart rank. It only looks at the order of the values, so it is robust
        to outliers and to any monotonic transformation of the series, and it is fast to calculate.

        The formula for the Permutation Entropy takes the share $$p(pi)$$ of the stretches of n values $$tau$$ periods
        apart (3 values and 1 period by default) that have the ordinal pattern pi, and sums the Shannon entropy over the
        patterns:

        - H = -sum(p(pi) * log_2(p(pi)))

        Divided by its maximum, the logarithm of the number of possible patterns n!, it lies between 0 and 1:

        - Normalized H = H / log_2(prod(j=1..n, j))

        A trending or repeating series has few patterns and a low entropy; white noise has every pattern equally often
        and the maximum, 1 when normalized. It ignores the size of the moves, so a series with the same order of values
        but larger swings has the same entropy.

        The Spectral Entropy of Inouye et al. (1991) is the Shannon entropy of the power spectrum of a series, taken as
        a probability distribution over the frequencies. It measures how spread out the variance is over cycles of
        different lengths.

        The formula for the Spectral Entropy turns the one-sided power spectral density $$P(f)$$ of the demeaned series,
        the periodogram or Welch's average of periodograms, into shares $$p(f)$$ of the total power:

        - p(f) = P(f) / sum(P)

        It then sums the Shannon entropy over the frequencies, and divides it by its maximum, the logarithm of the
        number of frequencies K:

        - H = -sum(p(f) * log_2(p(f)))
        - Normalized H = H / log_2(K)

        A series whose variance sits in a few cycles has a low Spectral Entropy; white noise, with the same power at
        every frequency, has the maximum, 1 when normalized. The periodogram is noisy, which raises the entropy of a
        short series; Welch's estimate smooths it at the cost of frequency resolution.

        The Singular Value Decomposition Entropy (SVD Entropy) of Roberts, Penny and Rezek (1999) is the Shannon entropy
        of the singular values of the delay embedding of a series. It counts how many independent directions the
        stretches of n values need: a series driven by one smooth component needs few.

        The formula for the Singular Value Decomposition Entropy takes the singular values $$sigma_k$$, $$k = 1$$ to n, of
        the delay embedding, the matrix whose rows are the stretches of n values $$tau$$ periods apart (3 values and 1
        period by default), as shares $$s_k$$ of their sum:

        - s_k = sigma_k / sum(k=1..n, sigma_k)

        It then sums the Shannon entropy over the shares, and divides it by its maximum, the logarithm of n:

        - H = -sum(k=1..n, s_k * log_2(s_k))
        - Normalized H = H / log_2(n)

        A series with one dominant singular value, such as a smooth trend, has a low entropy; white noise spreads the
        singular values evenly and has the maximum, 1 when normalized.

        The Shannon Entropy is the plug-in (maximum likelihood) estimate of the entropy rate of Shannon (1948) of the
        returns encoded into symbols, as López de Prado (2018) estimates it: the entropy of the words of L symbols, per
        symbol. The returns become symbols first: binary (1 for a rise and 0 for a fall, returns of 0 left out), by
        quantile (the decile of the return with 10 bins) or by standard deviation (the bucket of one standard deviation
        the return falls in).

        The formula for the Shannon Entropy takes the share $$p(w)$$ of the overlapping words of L symbols (1 by default)
        that equal the word w, and divides their Shannon entropy by L:

        - H = -sum(p(w) * log_2(p(w))) / L

        It is in bits per symbol: with the binary encoding the maximum is 1 bit, when rises and falls are equally likely
        and independent. A word length of 1 gives the entropy of the symbols themselves; longer words also capture the
        dependence between consecutive symbols but need a long series, as the estimate is biased downwards when the
        words are not each seen many times.

        The Lempel-Ziv Entropy is the number of distinct phrases of the Lempel-Ziv (1978) parsing of the returns encoded
        into symbols, divided by the number of symbols, as López de Prado (2018) defines it: a measure of how
        compressible the series of symbols is. The returns become symbols first: binary (1 for a rise and 0 for a fall,
        returns of 0 left out), by quantile (the decile of the return with 10 bins) or by standard deviation (the bucket
        of one standard deviation the return falls in).

        The formula for the Lempel-Ziv Entropy cuts the N symbols, from the start, into the shortest phrases not seen
        before, and counts them as $$N_phrases$$:

        - H = N_phrases / N

        A redundant series of symbols is built from few, long phrases and has a low value; a random one needs many short
        phrases. The value has no unit and depends on the length of the series, so compare series of the same length.

        The Kontoyiannis Entropy of Kontoyiannis, Algoet, Suhov and Wyner (1998) estimates the entropy rate of the
        returns encoded into symbols from the lengths of the longest matches with the past. It converges to the entropy
        rate for long series without a model of the dependence between symbols. The returns become symbols first: binary
        (1 for a rise and 0 for a fall, returns of 0 left out), by quantile (the decile of the return with 10 bins) or
        by standard deviation (the bucket of one standard deviation the return falls in).

        The formula for the Kontoyiannis Entropy takes, at every position i of the first half of the N symbols, $$L_i$$:
        one more than the length of the longest stretch from position i that also starts in the i symbols before it. The
        entropy is the average of $$log_2(i + 1) / L_i$$:

        - H = mean(log_2(i + 1) / L_i)

        It is in bits per symbol. In a redundant series the matches are long and the entropy low, in a random series
        short. It runs over the first half of the series only, so it needs a long series.

        The Share Entropy is the Shannon (1948) entropy of the values of a series, by default the prices, taken as
        shares of their sum: a measure of how evenly the series is spread over the window rather than of the order of
        its values.

        The formula for the Share Entropy turns the n values $$x_i$$ into shares $$P_i$$ of their sum:

        - P_i = x_i / sum(j=1..n, x_j)

        It then sums the Shannon entropy over the shares, with the logarithm to the base b (2 by default, in bits), or
        divides the entropy in natural logarithms by its maximum, $$ln(n)$$, when normalized:

        - Share Entropy = -sum(i=1..n, P_i * log_b(P_i))
        - Normalized Share Entropy = -sum(i=1..n, P_i * ln(P_i)) / ln(n)

        It is at its maximum, the logarithm of n, when all values are equal and falls as they spread out, so for prices
        a lower entropy points to a larger move within the window. The shares are only probabilities for positive
        values, such as prices.

        For more information, see the following sources:

        - Sample Entropy: Richman, J.S. & Moorman, J.R. (2000). "Physiological time-series analysis using approximate
        entropy and sample entropy." American Journal of Physiology - Heart and Circulatory Physiology, 278(6),
        H2039-H2049.
        - Approximate Entropy: Pincus, S.M. (1991). "Approximate entropy as a measure of system complexity." Proceedings
        of the National Academy of Sciences, 88(6), 2297-2301.
        - Permutation Entropy: Bandt, C. & Pompe, B. (2002). "Permutation entropy: a natural complexity measure for time
        series." Physical Review Letters, 88(17), 174102.
        - Spectral Entropy: Inouye, T. et al. (1991). "Quantification of EEG irregularity by use of the entropy of the
        power spectrum." Electroencephalography and Clinical Neurophysiology, 79(3), 204-210.
        - Singular Value Decomposition Entropy: Roberts, S.J., Penny, W. & Rezek, I. (1999). "Temporal and spatial
        complexity measures for electroencephalogram based brain-computer interfacing." Medical & Biological Engineering
        & Computing, 37(1), 93-98.
        - Shannon Entropy, Share Entropy: Shannon, C.E. (1948). "A Mathematical Theory of Communication." Bell System
        Technical Journal, 27(3), 379-423.
        - Lempel-Ziv Entropy: Ziv, J. & Lempel, A. (1978). "Compression of individual sequences via variable-rate
        coding." IEEE Transactions on Information Theory, 24(5), 530-536.
        - Kontoyiannis Entropy: Kontoyiannis, I., Algoet, P.H., Suhov, Y.M. & Wyner, A.J. (1998). "Nonparametric entropy
        estimation for stationary processes and random fields, with applications to English text." IEEE Transactions on
        Information Theory, 44(3), 1319-1327.
        - Shannon Entropy, Lempel-Ziv Entropy, Kontoyiannis Entropy: López de Prado, M. (2018). "Advances in Financial
        Machine Learning." Wiley, chapter 18.

        Referenced against:
        - nolds, sampen (Sample Entropy): https://github.com/CSchoel/nolds/blob/0.6.3/nolds/measures.py#L699
        - antropy, sample_entropy (Sample Entropy): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L740
        - antropy, app_entropy (Approximate Entropy): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L638
        - antropy, perm_entropy (Permutation Entropy): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L143
        - antropy, spectral_entropy (Spectral Entropy): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L315
        - antropy, svd_entropy (Singular Value Decomposition Entropy): https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L437
        - pandas-ta-classic, entropy (Share Entropy): https://github.com/xgboosted/pandas-ta-classic/blob/0.9.0/pandas_ta_classic/statistics/entropy.py#L13

        Shares similar logic:
        - RiskLabAI, plug_in_entropy_estimator (Shannon Entropy): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/entropy_features/plug_in.py#L10
        - RiskLabAI, lempel_ziv_entropy (Lempel-Ziv Entropy): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/entropy_features/lempel_ziv.py#L6
        - RiskLabAI, kontoyiannis_entropy (Kontoyiannis Entropy): https://github.com/RiskLabAI/RiskLabAI.py/blob/v3.2.0/src/RiskLabAI/features/entropy_features/kontoyiannis.py#L57

        Also known as:
        - Sample Entropy: SampEn
        - Approximate Entropy: ApEn
        - Permutation Entropy: ordinal pattern entropy
        - Spectral Entropy: power spectral entropy
        - Singular Value Decomposition Entropy: SVD entropy
        - Shannon Entropy: plug-in entropy
        - Lempel-Ziv Entropy: LZ entropy
        - Kontoyiannis Entropy: match-length entropy estimator
        - Share Entropy: ENTP, entropy of prices

        Args:
            method (str, optional): The entropy. Options are: "sample" (Sample Entropy),
                "approximate" (Approximate Entropy), "permutation" (Permutation Entropy),
                "spectral" (Spectral Entropy), "svd" (Singular Value Decomposition Entropy, SVD),
                "shannon" (Shannon Entropy, the entropy rate of the encoded returns), "lempel_ziv"
                (Lempel-Ziv Entropy), "kontoyiannis" (Kontoyiannis Entropy), "share" (Share Entropy,
                the values as shares of their sum). Defaults to "sample".
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str | None, optional): The historical data column the entropy is calculated on.
                Options are: "Return" (the returns, the changes of the series), "Adj Close" (the
                prices, the series as given with `Econometrics(data=...)`), "Close" (the traded
                prices). Defaults to None, which uses "Adj Close" for the share entropy, whose
                values must be positive, and "Return" for the others.
            rolling (int | None, optional): The number of periods of a rolling window, at least the
                shortest window with a value: order + 2 for the sample and approximate entropy (4 by
                default), (order - 1) * delay + 1 for the permutation and SVD entropy (3 by default),
                word_length for the Shannon entropy and 2 otherwise. Defaults to None, which
                calculates one value over the full history of every asset.
            order (int | None, optional): The template length m of the sample and approximate
                entropy or the number of values n of the permutation and SVD entropy. Defaults to
                None, which uses 2 for the sample and approximate and 3 for the permutation and
                SVD entropy.
            delay (int, optional): The number of periods between the values of a pattern of the
                permutation and SVD entropy. Defaults to 1.
            tolerance (float, optional): The tolerance r of the sample and approximate entropy
                as a multiple of the standard deviation (ddof=1). Defaults to 0.2.
            normalize (bool, optional): Whether to divide the permutation, spectral, SVD and share
                entropy by their maximum, so they lie between 0 and 1. Defaults to True.
            base (float, optional): The base of the logarithm of the share entropy when it is not
                normalized. Defaults to 2.0, in bits.
            estimator (str, optional): The power spectrum of the spectral entropy. Options are:
                "periodogram" (the periodogram), "welch" (segments of 256 periods with a Hann
                window). Defaults to "periodogram".
            encoding (str, optional): The encoding of the Shannon, Lempel-Ziv and Kontoyiannis
                entropy. Options are: "binary" (the direction), "quantile" (the quantile of the
                return), "sigma" (the standard deviation bucket of the return). Defaults to
                "binary".
            bins (int, optional): The number of quantiles of the quantile encoding. Defaults to 10.
            word_length (int, optional): The number of symbols per word of the Shannon entropy.
                Defaults to 1.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The entropy per asset, or with `rolling` per date (a column per asset). The sample,
            approximate and Lempel-Ziv entropies have no unit; the others are in bits (per symbol),
            the share entropy in units of its base, or between 0 and 1 when normalized.

        Notes:
        - Each asset is measured over the dates it has a value. With `rolling`, the first value
          needs a full window of data from the start date.
        - The sample and approximate entropy compare every template with every other one, so
          their time grows with the square of the number of observations: about 0.1 seconds for
          ten years of daily returns, and about 2 seconds for a rolling window of a year over ten
          years (6 seconds for a window of two years).
        - The sample entropy is NaN when no two templates match (a very short series), where
          nolds and antropy give infinity. Unlike antropy, the tolerance uses the sample standard deviation
          (with $$n - 1$$ in the denominator) and includes a distance of exactly r, as in Richman and Moorman.
        - The Shannon entropy counts every overlapping word, the last one included.
        - In the formulas c is `tolerance`, m and n are `order`, $$tau$$ is `delay`, L is `word_length` and b
          is `base`; the normalized forms apply with `normalize`. The power spectrum of the Spectral Entropy
          is `estimator`: the periodogram, or Welch's estimate with segments of 256 periods and a Hann
          window. The returns are encoded by `encoding`, with `bins` quantiles for the quantile encoding;
          the standard deviation encoding counts the buckets from the lowest return.
        - The rolling share entropy, not normalized, agrees with pandas-ta-classic's entropy (window 10, base 2). A
          window with a negative value or a sum of 0 has no share entropy.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_entropy(method="permutation", rolling=252).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   NVDA |
        |:-----------|-------:|-------:|-------:|
        | 2025-12-24 | 0.9984 | 0.9911 | 0.9997 |
        | 2025-12-26 | 0.998  | 0.9919 | 0.9995 |
        | 2025-12-29 | 0.9982 | 0.9919 | 0.9993 |
        | 2025-12-30 | 0.998  | 0.9921 | 0.9992 |
        | 2025-12-31 | 0.9981 | 0.9919 | 0.9992 |
        """
        # The shortest window with a value: the sample and approximate entropy compare at least
        # two templates of order + 1 values and a pattern of the permutation and SVD entropy
        # spans (order - 1) * delay + 1 values.
        validate_window(
            "rolling",
            rolling,
            max(
                {
                    "sample": (order or 2) + 2,
                    "approximate": (order or 2) + 2,
                    "permutation": ((order or 3) - 1) * delay + 1,
                    "svd": ((order or 3) - 1) * delay + 1,
                    "shannon": word_length,
                }.get(method, 2),
                2,
            ),
        )
        check_option("estimator", estimator, ("periodogram", "welch"))
        check_option("encoding", encoding, ("binary", "quantile", "sigma"))
        period = period if period else "daily"
        column = column if column else "Adj Close" if method == "share" else "Return"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        rolling_function = None
        if method in ["sample", "approximate"]:
            function = (
                entropy_model.get_sample_entropy
                if method == "sample"
                else entropy_model.get_approximate_entropy
            )
            options = {"order": order or 2, "tolerance": tolerance}
            # The windows share their comparisons of the values, so they are counted at once.
            rolling_function = (
                entropy_model.get_rolling_sample_entropy
                if method == "sample"
                else entropy_model.get_rolling_approximate_entropy
            )
        elif method in ["permutation", "svd"]:
            function = (
                entropy_model.get_permutation_entropy
                if method == "permutation"
                else entropy_model.get_svd_entropy
            )
            options = {"order": order or 3, "delay": delay, "normalize": normalize}
        elif method == "spectral":
            function = entropy_model.get_spectral_entropy
            options = {"estimator": estimator, "normalize": normalize}
        elif method in ["shannon", "lempel_ziv", "kontoyiannis"]:
            estimate = {
                "shannon": lambda symbols: entropy_model.get_shannon_entropy(
                    symbols, word_length=word_length
                ),
                "lempel_ziv": entropy_model.get_lempel_ziv_entropy,
                "kontoyiannis": entropy_model.get_kontoyiannis_entropy,
            }[method]

            def function(values):
                return estimate(entropy_model.encode_series(values, encoding, bins))

            options = {}
        elif method == "share":
            # One function for both: every window is a slice of the same array of shares.
            function = rolling_function = entropy_model.get_share_entropy
            options = {"base": base, "normalize": normalize}
        else:
            raise InvalidArgumentError(
                f"method must be one of 'sample', 'approximate', 'permutation', 'spectral', 'svd', 'shannon', 'lempel_ziv', 'kontoyiannis' or 'share', "
                f"not {method!r}. Please pass one of these as method."
            )

        entropy = calculate_per_window(
            data,
            function,
            rolling,
            rolling=rolling_function,
            **options,
        )

        # A short series or window can leave every value NaN while the data has values, such as a sample entropy without two matching templates; no length guarantees a match, so the result is checked instead.  # noqa: E501
        warn_about_short_histories(
            (
                entropy.notna().any()
                if isinstance(entropy, pd.DataFrame)
                else entropy.notna()
            ),
            data.notna().sum(),
            "entropy",
            f"the {method.replace('_', ' ')} entropy has no value "
            + (
                f"in any rolling window of {rolling} {period} observations"
                if rolling
                else f"over the {period} observations"
            )
            + (
                " (it needs two stretches of values that are alike)"
                if method in ["sample", "approximate"]
                else ""
            ),
            "Pass "
            + ("a longer rolling window, " if rolling else "")
            + "an earlier start_date or a shorter period, such as daily.",
        )

        return apply_rounding(
            entropy, rounding if rounding is not None else self._rounding
        )

    @handle_portfolio
    @handle_errors
    @transform_result
    def get_lempel_ziv_complexity(
        self,
        period: str | None = None,
        column: str = "Return",
        rolling: int | None = None,
        encoding: str = "binary",
        bins: int = 10,
        normalize: bool = True,
        include_benchmark: bool = False,
        rounding: int | None = None,
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate the Lempel-Ziv Complexity of a series, by default of the direction of the
        returns: the number of new patterns needed to write the series down, over the full
        history or a rolling window.

        The Lempel-Ziv Complexity of a series counts the number of new patterns needed to write it down. The series,
        by default the direction of the returns, is encoded into symbols (1 for a rise and 0 for a fall) and parsed
        from the start into phrases, each the longest stretch that can be copied from earlier in the series plus one
        new symbol. A series that repeats itself needs few phrases, a random one many.

        The formula for the normalized Lempel-Ziv Complexity is as follows:

        - Normalized c(N) = c(N) * log_k(N) / N

        Where $$c(N)$$ is the number of phrases of the Lempel-Ziv (1976) parsing of the N symbols and k the number of
        possible symbols: 2 for the binary encoding, the number of bins for the quantile encoding and the number of
        distinct symbols for the $$sigma$$ encoding.

        Normalized, the complexity approaches 1 for independent, equally likely symbols and falls towards 0 for a
        regular series, so on returns that are close to noise it is close to 1 and of use to compare assets or periods
        with each other.

        For more information, see the following sources:

        - Lempel, A. & Ziv, J. (1976). "On the complexity of finite sequences." IEEE Transactions
          on Information Theory, 22(1), 75-81.
        - Kaspar, F. & Schuster, H.G. (1987). "Easily calculable measure for the complexity of
          spatiotemporal patterns." Physical Review A, 36(2), 842-848.
        - López de Prado, M. (2018). "Advances in Financial Machine Learning." Wiley, chapter 18.

        Referenced against:
        - antropy, lziv_complexity: https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L915

        Also known as: LZ complexity, LZ76, LZC.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column that is encoded: "Return" for the
                returns (the changes of the series), "Adj Close" for the prices (the series as given
                with `Econometrics(data=...)`) or "Close" for the traded prices. Defaults to "Return".
            rolling (int | None, optional): The number of periods of a rolling window, at least 2.
                Defaults to None, which calculates one value over the full history of every asset.
            encoding (str, optional): The encoding. Options are: "binary" (1 for a positive and 0 for
                a negative value, values of 0 left out), "quantile" (the quantile of the value),
                "sigma" (the bucket of one standard deviation the value falls in). Defaults to
                "binary".
            bins (int, optional): The number of quantiles of the quantile encoding. Defaults to 10.
            normalize (bool, optional): Whether to normalize the number of phrases by N / log_k(N).
                Defaults to True.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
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
            pd.Series | pd.DataFrame:
            The (normalized) complexity per asset, or with `rolling` per date (a column per asset).

        Notes:
        - Each asset is measured over the dates it has a value. With `rolling`, the first value
          needs a full window of data from the start date.
        - It equals antropy's `lziv_complexity` of the same symbols; antropy leaves the encoding to
          the user (such as above or below the median, which for returns is close to the sign).

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_lempel_ziv_complexity(rolling=252).tail(5)
        ```

        Which returns:

        | Date       |   AAPL |   MSFT |   NVDA |
        |:-----------|-------:|-------:|-------:|
        | 2025-12-24 | 1.0763 | 1.1396 | 1.1396 |
        | 2025-12-26 | 1.0763 | 1.108  | 1.1396 |
        | 2025-12-29 | 1.0763 | 1.108  | 1.1396 |
        | 2025-12-30 | 1.0763 | 1.108  | 1.1396 |
        | 2025-12-31 | 1.0763 | 1.108  | 1.1396 |
        """
        validate_window("rolling", rolling, 2)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )
        alphabet = {"binary": 2, "quantile": bins}.get(encoding)

        def complexity(values):
            return entropy_model.get_lempel_ziv_complexity(
                entropy_model.encode_series(values, encoding, bins),
                normalize=normalize,
                alphabet=alphabet,
            )

        lempel_ziv_complexity = calculate_per_window(data, complexity, rolling)

        return apply_rounding(
            lempel_ziv_complexity,
            rounding if rounding is not None else self._rounding,
        )

    @handle_portfolio
    @handle_errors
    def get_hjorth_parameters(
        self,
        period: str | None = None,
        column: str = "Return",
        rolling: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the Hjorth parameters of a series, by default the returns: its Activity,
        Mobility and Complexity, and the number of times it crosses zero, over the full history
        or a rolling window.

        The Hjorth parameters describe a series, by default the returns, with three numbers that Hjorth (1970)
        introduced for EEG signals: its Activity, Mobility and Complexity. The Activity is the variance. The Mobility,
        the standard deviation of the changes relative to that of the series, is a mean frequency. The Complexity
        compares the Mobility of the changes with that of the series and grows as the series looks less like a single
        smooth wave. The Zero Crossings count how often the series changes sign.

        The formula for the Hjorth parameters is as follows:

        - Activity = var(x)
        - Mobility = sqrt(var(D_1) / var(x))
        - Complexity = sqrt(var(D_2) / var(D_1)) / Mobility

        Where x is the series, $$D_1$$ its first and $$D_2$$ its second differences and var the sample variance (with
        $$n - 1$$ in the denominator). The Zero Crossings are the number of sign changes of x, values of exactly 0
        skipped.

        The Mobility is about Sqrt(2) = 1.41 for independent returns, lower when returns persist and higher when they
        alternate.

        For more information, see the following sources:

        - Hjorth, B. (1970). "EEG analysis based on time domain properties."
          Electroencephalography and Clinical Neurophysiology, 29(3), 306-310.

        Referenced against:
        - antropy, hjorth_params: https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L1126
        - antropy, num_zerocross: https://github.com/raphaelvallat/antropy/blob/v0.2.3/src/antropy/entropy.py#L1033

        Also known as: Hjorth activity, Hjorth mobility, Hjorth complexity.

        Args:
            period (str | None, optional): The data frequency (daily, weekly, monthly, quarterly, or
                yearly). Defaults to None, which uses "daily".
            column (str, optional): The historical data column the parameters are calculated on:
                "Return" for the returns (the changes of the series), "Adj Close" for the prices
                (the series as given with `Econometrics(data=...)`) or "Close" for the traded
                prices. Defaults to "Return".
            rolling (int | None, optional): The number of periods of a rolling window, at least 4.
                Defaults to None, which calculates the parameters over the full history of every asset.
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to. Defaults to None, which uses
                the rounding of the Toolkit (4 unless set otherwise).
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame:
            The Activity, Mobility, Complexity and Zero Crossings per asset (a row per asset), or
            with `rolling` per date ((parameter, asset) columns).

        Notes:
        - Each asset is measured over the dates it has a value. With `rolling`, the first value
          needs a full window of data from the start date.
        - Unlike this, antropy uses the population variance (with n in the denominator), which changes the Mobility and
          Complexity by less than 0.1% for 1,000 observations, and counts a value of 0 as
          positive in its zero crossings.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            tickers=["AAPL", "MSFT", "NVDA"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2021-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_hjorth_parameters()
        ```

        Which returns:

        |      |   Activity |   Mobility |   Complexity |   Zero Crossings |
        |:-----|-----------:|-----------:|-------------:|-----------------:|
        | AAPL |     0.0003 |     1.4058 |       1.228  |              611 |
        | MSFT |     0.0003 |     1.4267 |       1.2057 |              625 |
        | NVDA |     0.0011 |     1.4484 |       1.2098 |              619 |
        """
        # The complexity compares the variance of the second differences, which takes four values.
        validate_window("rolling", rolling, 4)
        period = period if period else "daily"

        data = self._filter_benchmark(
            self._get_series_column(period, column),
            include_benchmark=include_benchmark,
        )

        hjorth_parameters = calculate_per_window(
            data, entropy_model.get_hjorth_parameters, rolling
        )

        return apply_rounding(
            hjorth_parameters, rounding if rounding is not None else self._rounding
        )

    @handle_errors
    def get_spectral_density(
        self,
        method: Literal["periodogram", "welch"] = "periodogram",
        period: str | None = None,
        column: str = "Return",
        segment_length: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the spectral density of every series: how much of its variance comes from
        cycles of each length, so a peak marks a cycle in the series.

        The spectral density splits the variance of a series over frequencies, from slow cycles (a frequency near 0) to
        the fastest one that can be seen, a cycle of two periods (0.5). A frequency f is a cycle of $$1 / f$$ periods:
        0.25 on quarterly data is a yearly season, and 0.03 to 0.17 on quarterly data the business cycle of 1.5 to 8 years
        (6 to 32 quarters, Baxter and King, 1999). Returns without memory have a flat density, as white noise has the same
        power at every frequency; a peak at a frequency shows a cycle, and a density that rises towards 0 shows
        persistence. Where the autocorrelation function shows the dependence of a series lag by lag, the spectral density
        shows it cycle by cycle.

        The Periodogram of Schuster (1898), introduced to search for hidden periodicities in meteorological data, is the
        squared size of the discrete Fourier transform of the series at each frequency: how strongly the series
        correlates with a sine and cosine wave of that frequency.

        The formula for the Periodogram starts from the discrete Fourier transform $$X_k$$ of the demeaned series $$x_t$$,
        $$t = 0$$ to $$n - 1$$, at the frequency $$f_k$$, with i the imaginary unit and pi the circle constant:

        - X_k = sum(t=0..n-1, (x_t - bar(x)) * exp(-2 * pi * i * k * t / n))
        - f_k = k / n

        The density at each frequency, for $$k = 0$$ to $$floor(n / 2)$$, is the squared size of the transform, doubled to
        fold the negative frequencies onto the positive ones:

        - P(f_k) = 2 * abs(X_k)^2 / n

        The frequency 0 and, for an even n, 0.5 are not doubled, so the density summed over the frequencies and divided
        by n equals the variance (with n in the denominator). The Periodogram is unbiased in large samples but noisy:
        its variance at every frequency does not shrink however long the sample, so a single peak can be chance.

        A peak in the Periodogram is read as a candidate cycle of 1 / f periods, not as a confirmed one, since a
        single ordinate is very noisy. Compare it with the Welch Method, where a cycle that is real tends to stay
        visible after averaging.

        The Welch Method of Welch (1967) averages the periodograms of overlapping segments of the series, each tapered
        by a window. It trades frequency resolution for a much lower variance, and the fast Fourier transform of short
        segments made it quick to calculate.

        The formula for the Welch Method first tapers each segment of L values (256 by default) with the Hann window
        $$w_t$$, which falls to zero at both ends of the segment, with pi the circle constant:

        - w_t = 0.5 - 0.5 * cos(2 * pi * t / L)

        It then averages the periodograms of the S segments, which overlap by half, each with its own mean $$bar(x_s)$$
        removed and with i the imaginary unit, scaled by the power of the window:

        - P(f_k) = 2 / (S * sum(t=0..L-1, w_t^2)) * sum(s=1..S, abs(sum(t=0..L-1, w_t * (x_t - bar(x_s)) * exp(-2 * pi *
          i * k * t / L)))^2)
        - f_k = k / L

        A peak in the spectral density means that much of the variance sits in cycles of that length, a frequency $$f$$
        being a cycle of $$1 / f$$ periods. Averaging S segments divides the variance of the estimate by about S, so a
        peak that stands out is less likely to be chance, but the resolution falls to $$1 / L$$, so cycles longer than a
        segment cannot be seen and close frequencies merge.

        For more information, see the following sources:

        - Periodogram, Welch Method: Priestley, M.B. (1981). "Spectral Analysis and Time Series." Academic Press.
        - Periodogram: Schuster, A. (1898). "On the investigation of hidden periodicities with application to a supposed
        26 day period of meteorological phenomena." Terrestrial Magnetism, 3(1), 13-41.
        - Periodogram, Welch Method: Baxter, M. and King, R.G. (1999). "Measuring Business Cycles: Approximate
        Band-Pass Filters for Economic Time Series." The Review of Economics and Statistics, 81(4), 575-593.
        - Welch Method: Welch, P.D. (1967). "The use of fast Fourier transform for the estimation of power spectra: A
        method based on time averaging over short, modified periodograms." IEEE Transactions on Audio and
        Electroacoustics, 15(2), 70-73.

        Also known as:
        - Periodogram: power spectrum, sample spectrum
        - Welch Method: Welch's method, averaged periodogram

        Referenced against:
        - scipy, signal.periodogram (Periodogram): https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html
        - scipy, signal.welch (Welch Method): https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html

        Args:
            method (str, optional): The estimator. Options are: "periodogram" (Periodogram, the raw
                estimate), "welch" (Welch Method, the averaged periodogram). Defaults to "periodogram".
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column. Defaults to "Return".
            segment_length (int | None, optional): The values per segment of Welch's estimate.
                Defaults to None, which takes 256 (or every value of a shorter series).
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets.
                Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The density per frequency (cycles per period, from 0 to 0.5), a column
            per asset.

        Notes:
        - Each series uses its own dates, so series of different lengths have periodograms at
          different frequencies (missing for the others); Welch's estimate with the same segment
          length shares them.
        - The series $$x_t$$ is `column` (Return by default) and L is `segment_length`.
        - `get_long_memory_test` tests the persistence a density rising towards 0 shows.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        toolkit.econometrics.get_spectral_density(method="welch", period="weekly").head(5)
        ```

        Which returns:

        |   Frequency |   AAPL |   MSFT |
        |------------:|-------:|-------:|
        |  0          | 0.0005 | 0      |
        |  0.00390625 | 0.0024 | 0.0011 |
        |  0.0078125  | 0.0012 | 0.0018 |
        |  0.0117188  | 0.0017 | 0.0009 |
        |  0.015625   | 0.0035 | 0.0012 |
        """
        check_option("method", method, ["periodogram", "welch"])
        period = period if period else "daily"
        data = self._filter_benchmark(
            self._get_series_column(period, column), include_benchmark=include_benchmark
        )

        densities = {}
        for ticker in data.columns:
            try:
                densities[ticker] = spectral_model.get_spectral_density(
                    data[ticker], method=method, segment_length=segment_length
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                logger.warning("No spectral density for %s: %s", ticker, error)

        if not densities:
            raise ValueError(
                "None of the assets has enough data for a spectral density."
            )

        return apply_rounding(
            pd.DataFrame(densities),
            rounding if rounding is not None else self._rounding,
        )

    @handle_errors
    def get_coherence(
        self,
        period: str | None = None,
        column: str = "Return",
        against: str | None = None,
        segment_length: int | None = None,
        include_benchmark: bool = False,
        rounding: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Calculate the coherence and phase of every series with another: how strongly the two move
        together at each cycle length, a correlation per frequency, and which one leads.

        The coherence of two series is a correlation per frequency: how strongly they move together at each cycle
        length. Two series can be unrelated from day to day and still share their slow cycles, or the other way
        around; the coherence separates the two. The phase is the shift of the shared cycle, which shows which of the
        two leads.

        The formula for the Coherence is as follows:

        - S_xy(f_k) = 2 / (S * sum(w_t^2)) * sum(s=1..S, Conj(X_s(f_k)) * Y_s(f_k))
        - Coherence(f) = abs(S_xy(f))^2 / (S_xx(f) * S_yy(f))
        - Phase(f) = Arg(S_xy(f))

        Where $$S_xx$$, $$S_yy$$ and $$S_xy$$ are Welch's (1967) estimates of the spectral densities of x (the series) and
        y (the series it is compared with) and of their cross-spectrum, over the S segments of L values that overlap by
        half, each with its mean removed and tapered by a Hann window $$w_t$$. $$X_s$$ and $$Y_s$$ are the Fourier
        transforms of segment s and Conj is the complex conjugate.

        The coherence lies between 0 and 1: near 1 at the frequencies where one series is a linear filter of the other
        (the same cycle, possibly shifted) and near 0 where they are unrelated. The phase, the angle Arg of the
        cross-spectrum, is in radians between -pi and pi, and a negative phase at frequency f means the other series
        lags by -Phase / (2πf) periods.

        For more information, see the following sources:

        - Granger, C.W.J. and Hatanaka, M. (1964). "Spectral Analysis of Economic Time Series."
          Princeton University Press.
        - Priestley, M.B. (1981). "Spectral Analysis and Time Series." Academic Press.
        - Welch, P.D. (1967). "The use of fast Fourier transform for the estimation of power spectra: A method based
          on time averaging over short, modified periodograms." IEEE Transactions on Audio and Electroacoustics,
          15(2), 70-73.

        Also known as: spectral coherence, magnitude-squared coherence, coherency.

        Referenced against:
        - scipy, signal.coherence: https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html
        - scipy, signal.csd (phase): https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.csd.html

        Args:
            period (str, optional): The data frequency (daily, weekly, monthly, quarterly, or yearly). Defaults to
                "daily".
            column (str, optional): The historical data column. Defaults to "Return".
            against (str | None, optional): The series to compare every other series with, a
                ticker of the Toolkit or a series of the data. Defaults to None, which takes the
                Benchmark, or the second series when there is no Benchmark.
            segment_length (int | None, optional): The values per segment of the Welch estimates.
                Defaults to None, which takes 256 (or half of a shorter sample).
            include_benchmark (bool, optional): Whether to include "Benchmark" among the assets
                compared. Defaults to False.
            rounding (int | None, optional): The number of decimals to round the results to.
                Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: Per asset the Coherence and Phase with the series it is compared with,
            per frequency (cycles per period, from 0 to 0.5), over the dates both have.

        Notes:
        - x is the column series (Return by default) and L is `segment_length`. A single segment always gives a
          coherence of 1, so the default segment is 256 values or, for a shorter sample, half of it (three segments).
        - Related measures: `get_spectral_density`.

        As an example:

        ```python
        from financetoolkit import Toolkit

        toolkit = Toolkit(
            ["AAPL", "MSFT"],
            api_key="FINANCIAL_MODELING_PREP_KEY",
            start_date="2016-01-01",
            end_date="2025-12-31",
        )

        coherence = toolkit.econometrics.get_coherence(period="weekly", segment_length=52)

        coherence["AAPL"].head(5)
        ```

        Which returns:

        |   Frequency |   Coherence |   Phase |
        |------------:|------------:|--------:|
        |   0         |      0.5547 |  0      |
        |   0.0192308 |      0.5225 |  0.2078 |
        |   0.0384615 |      0.4737 |  0.2658 |
        |   0.0576923 |      0.6197 |  0.0298 |
        |   0.0769231 |      0.5831 | -0.0916 |
        """
        period = period if period else "daily"
        data = self._get_series_column(period, column)
        series = list(data.columns)

        if against is None:
            against = (
                BENCHMARK_TICKER
                if BENCHMARK_TICKER in series
                else series[1] if len(series) > 1 else None
            )
        check_option("against", against, series)

        compared = [
            name
            for name in series
            if name != against and (include_benchmark or name != BENCHMARK_TICKER)
        ]

        coherences = {}
        for ticker in compared:
            try:
                coherences[ticker] = spectral_model.get_coherence(
                    *self._get_shared_pair(data, ticker, against, column),
                    segment_length=segment_length,
                )
            except InvalidArgumentError:
                raise
            except ValueError as error:
                logger.warning(
                    "No coherence for %s with %s: %s", ticker, against, error
                )

        if not coherences:
            raise ValueError(f"No series has enough dates in common with {against}.")

        return apply_rounding(
            # The frequencies follow each pair's segment length, which follows the dates the
            # pair shares, so the joined frequencies are sorted.
            pd.concat(coherences, axis=1, sort=True),
            rounding if rounding is not None else self._rounding,
        )
