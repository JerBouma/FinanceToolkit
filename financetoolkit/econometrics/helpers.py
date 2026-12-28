"""Econometrics Helpers"""

__docformat__ = "google"

import importlib
from collections.abc import Callable
from types import ModuleType

import numpy as np
import pandas as pd

from financetoolkit.helpers import concat_periods
from financetoolkit.utilities.error_model import InvalidArgumentError

# The synthetic benchmark series, excluded unless `include_benchmark=True`.
BENCHMARK_TICKER = "Benchmark"

# The observations per year of a series by the median number of days between its observations:
# up to 3 days is daily (252 trading days), up to 9 weekly, up to 44 monthly, up to 119
# quarterly and anything longer yearly.
SPACING_OBSERVATIONS_PER_YEAR = ((4, 252), (10, 52), (45, 12), (120, 4))


# The relative distance up to which a value counts as equal to a level: 3.7 / 100 is
# 0.037000000000000005, which is the level 0.037 and not above it.
LEVEL_TOLERANCE = 1e-9


def get_seasonal_periods(index: pd.Index, seasonal_periods: int | None) -> int:
    """
    The periods in a season: `seasonal_periods`, or a year of observations from the spacing of
    the dates (see `get_observations_per_year`: 252 trading days, 52 weeks, 12 months, 4
    quarters).

    Args:
        index (pd.Index): The dates of the observations.
        seasonal_periods (int | None): The periods given, or None for a year of them.

    Returns:
        int: The periods in a season.

    Raises:
        ValueError: For yearly observations without `seasonal_periods`, which have no season
            within the year.
    """
    if seasonal_periods is not None:
        return seasonal_periods

    observations = get_observations_per_year(index)
    if observations == 1:
        raise InvalidArgumentError(
            "Yearly observations have no season within the year; pass seasonal_periods for a longer one."
        )

    return observations


def compare_with_level(values: np.ndarray | float, level: float) -> np.ndarray:
    """
    The side of a level every value is on, with values within a rounding error of the level
    counted as equal to it, so a rate that reaches the model as 3.7 / 100 is at 3.7% and not
    above it.

    The formula is as follows:

    - Side = 0 if abs(x - `level`) <= 1e-9 * max(1, abs(`level`))
    - Side = sign(x - `level`) if abs(x - `level`) > 1e-9 * max(1, abs(`level`))

    Args:
        values (np.ndarray | float): The values to compare.
        level (float): The level to compare them with.

    Returns:
        np.ndarray: 1 for a value above the level, -1 for one below it and 0 for one at it
        (NaN stays NaN).
    """
    differences = np.asarray(values, dtype=float) - level
    tolerance = LEVEL_TOLERANCE * max(1.0, abs(level))

    return np.where(np.abs(differences) <= tolerance, 0.0, np.sign(differences))


def get_observations_per_year(index: pd.Index) -> int:
    """
    The number of observations per year of a series, from the median spacing of its dates,
    so a monthly series given with `Econometrics(data=...)` and held at its own dates (the
    "daily" period) counts 12 observations a year rather than 252.

    Args:
        index (pd.Index): The dates of the observations, a DatetimeIndex or PeriodIndex.

    Returns:
        int: 252, 52, 12, 4 or 1 for a daily, weekly, monthly, quarterly or yearly spacing
        (365 for a daily series with regular Saturday and Sunday observations); 252 when
        there are fewer than two dates.
    """
    dates = (
        index.to_timestamp()
        if isinstance(index, pd.PeriodIndex)
        else pd.DatetimeIndex(index)
    )

    if len(dates) < 2:  # noqa: PLR2004
        return SPACING_OBSERVATIONS_PER_YEAR[0][1]

    spacing = pd.Series(dates).diff().dt.days.median()

    for days, observations in SPACING_OBSERVATIONS_PER_YEAR:
        if spacing < days:
            # A daily series that also trades on weekends, such as a cryptocurrency, has
            # 365 observations a year; a stock with an odd weekend session keeps 252.
            weekdays = dates.dayofweek
            if (
                observations == SPACING_OBSERVATIONS_PER_YEAR[0][1]
                and (weekdays == 5).mean() > 0.1  # noqa: PLR2004
                and (weekdays == 6).mean() > 0.1  # noqa: PLR2004
            ):
                return 365
            return observations

    return 1


def calculate_per_series(
    data: pd.DataFrame,
    function: Callable[..., pd.Series | pd.DataFrame | float],
    *args,
    **kwargs,
) -> pd.Series | pd.DataFrame:
    """
    Calculates a statistic per series over the dates the series has a value: a rolling
    statistic is placed back on every date of the data, NaN on the other dates, and a
    statistic of the whole sample (one number per series) becomes a value per series.

    A window counts observations, so the dates on which a ticker did not trade (NaN in the
    prices the Econometrics module reads, see `mask_non_trading_days`) or a series observed
    at other dates than the others are left out rather than counted as periods without a
    move.

    Args:
        data (pd.DataFrame): The series, a column per series.
        function (Callable[..., pd.Series | pd.DataFrame | float]): The statistic, which
            takes a Series followed by `args` and `kwargs`.
        *args: The further positional arguments of the function, such as the window.
        **kwargs: The further keyword arguments of the function.

    Returns:
        pd.Series | pd.DataFrame: The statistic with a column per series when the function
        returns a Series, (statistic column, series) columns when it returns a DataFrame, and
        a value per series when it returns a number.
    """
    results = {
        series: function(data[series].dropna(), *args, **kwargs)
        for series in data.columns
    }

    if not any(
        isinstance(result, pd.Series | pd.DataFrame) for result in results.values()
    ):
        return pd.Series(results, dtype=float)

    results = {series: result.reindex(data.index) for series, result in results.items()}

    if all(isinstance(result, pd.Series) for result in results.values()):
        return pd.DataFrame(results, index=data.index)

    return pd.concat(results, axis=1).swaplevel(1, 0, axis=1).sort_index(axis=1)


def latest_unless_rolling(result: pd.Series, window: int | None) -> pd.Series | float:
    """
    Returns a statistic per date with a rolling window, or its value on the last date, where
    the window spans every observation, without one. The statistics of the Statistics topic
    calculate the whole sample as one window of all observations, so both share one formula.

    Args:
        result (pd.Series): The statistic per date, over windows of `window` observations or
            of all observations.
        window (int | None): The number of observations of a rolling window, or None for the
            whole sample.

    Returns:
        pd.Series | float: The statistic per date, or one number (NaN for an empty series).
    """
    if window is not None:
        return result

    return float(result.iloc[-1]) if len(result) else np.nan


def import_optional(module_name: str, feature: str) -> ModuleType:
    """
    Imports a module of statsmodels or linearmodels when a method first needs it, so the
    Econometrics module itself works without the optional `financetoolkit[econometrics]`
    extra and only the methods built on these libraries ask for it.

    Args:
        module_name (str): The module, e.g. "statsmodels.tsa.arima.model".
        feature (str): The method or feature that needs it, named in the error.

    Returns:
        ModuleType: The imported module.

    Raises:
        ImportError: When the library is not installed, saying how to install it.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError as error:
        raise ImportError(
            f"{feature} needs {module_name.partition('.')[0]}. Install it with: "
            "pip install financetoolkit[econometrics]"
        ) from error


# Two levels when a 'within period' index nests days inside a period (2020Q1).
MULTI_PERIOD_INDEX_LEVELS = 2


def run_per_series(
    data: pd.Series | pd.DataFrame,
    function: Callable[..., pd.Series],
    **kwargs,
) -> pd.Series | pd.DataFrame:
    """
    Runs a statistical test on every series of the data on its own observations: a column
    per series, and with a 'within period' index (a period and the dates inside it) a block
    of rows per period.

    Args:
        data (pd.Series | pd.DataFrame): The series, a column per series, with dates or
            (period, date) as the index.
        function (Callable[..., pd.Series]): The test, which takes the values of one series
            without missing values (a NumPy array) followed by `kwargs` and returns its
            statistics as a Series.
        **kwargs: The further keyword arguments of the test.

    Returns:
        pd.Series | pd.DataFrame: The statistics of the test, a column per series, with
        (period, statistic) rows for a 'within period' index.
    """
    if isinstance(data, pd.Series):
        return function(data.dropna().to_numpy(dtype=float), **kwargs)

    if data.index.nlevels == MULTI_PERIOD_INDEX_LEVELS:
        periods = data.index.get_level_values(0).unique()

        return concat_periods(
            [
                run_per_series(data.loc[period], function, **kwargs)
                for period in periods
            ],
            pd.MultiIndex.from_arrays([periods[:0], []]),
            data.columns,
            keys=periods,
            axis=0,
        )

    return pd.DataFrame(
        {
            column: function(data[column].dropna().to_numpy(dtype=float), **kwargs)
            for column in data.columns
        }
    )


# The smallest diagonal element of the triangular factor of an ADF design, relative to the
# largest, at which the columns count as independent. Below it the regression is (nearly)
# singular and the test falls back to statsmodels, whose pseudo-inverse handles that case.
ADF_RANK_TOLERANCE = 1e-10


def is_singular_design(triangle: np.ndarray) -> bool:
    """
    Check whether the columns of a regression design are (nearly) linearly dependent, so that
    its coefficients are not identified.

    With the design decomposed as $$X = Q * R$$, it counts as singular when the smallest absolute
    diagonal element of the triangular factor R is at most `ADF_RANK_TOLERANCE` times the
    largest.

    Args:
        triangle (np.ndarray): The triangular factor R of the QR decomposition of the design.

    Returns:
        bool: True when the design is (nearly) singular.
    """
    diagonal = np.abs(np.diag(triangle))

    return bool(diagonal.min() <= ADF_RANK_TOLERANCE * diagonal.max())


# The share of the variance of the dependent series left in the residuals at or below which the
# cointegrating regression counts as an exact fit: only rounding errors are left, so a unit root
# test on them gives an arbitrary (often infinite) statistic.
EXACT_FIT_RESIDUAL_SHARE = np.finfo(float).eps


def get_degenerate_pair_reason(
    dependent: np.ndarray, independent: np.ndarray
) -> str | None:
    """
    Check whether a pair of series leaves a residual-based cointegration test nothing to test:
    a constant series, or two series that are exactly collinear.

    The pair is exactly collinear when the OLS regression of the dependent on the independent
    series and a constant leaves at most `EXACT_FIT_RESIDUAL_SHARE` of the variance of the
    dependent series in its residuals:

    - 1 - R^2 = sum(hat(u_t)^2) / sum((A_t - mean(A))^2)

    with $$hat(u_t)$$ the residuals and $$A_t$$ the dependent series. Its residuals are then only
    rounding errors, on which a unit root test returns an arbitrary statistic (an infinite
    Engle-Granger statistic with a p-value of 0 for a series and twice itself).

    Args:
        dependent (np.ndarray): The dependent series, without missing values.
        independent (np.ndarray): The independent series, without missing values.

    Returns:
        str | None: Why the pair cannot be tested, or None when it can.
    """
    if np.ptp(dependent) == 0 or np.ptp(independent) == 0:
        return "a series is constant, so there is no relation to test"

    design = np.column_stack([np.ones(len(independent)), independent])
    residuals = dependent - design @ np.linalg.lstsq(design, dependent, rcond=None)[0]
    deviations = dependent - dependent.mean()
    if residuals @ residuals <= EXACT_FIT_RESIDUAL_SHARE * (deviations @ deviations):
        return "the series are exactly collinear, so the spread has no variance to test"

    return None
