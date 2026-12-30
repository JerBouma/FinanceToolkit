"""Performance Helpers Module"""

__docformat__ = "google"


import numpy as np
import pandas as pd

from financetoolkit.utilities.error_model import InvalidArgumentError
from financetoolkit.utilities.statistics_model import (
    WHOLE_RANGE_PERIOD,
    WITHIN_PERIOD_TRANSLATION,
    get_period_labels,
    get_returns_between_shared_dates,
    to_datetime_index,
)

# The column of an asset next to the factors: RF and CMA are tickers as well as factors.
ASSET = "Asset Return"

# A ratio whose denominator is 0, or rounding noise of constant returns (about 1e-16 times the numerator once a
# constant risk-free rate is subtracted), is undefined rather than infinite or astronomically large. No Sharpe,
# Sortino, Treynor or drawdown ratio of real returns comes near this size.
RATIO_LIMIT = 1e10


def match_benchmark_columns(
    returns: pd.Series | pd.DataFrame, benchmark_returns: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Order a benchmark with one column per asset as the returns are, so every asset is compared with its own
    benchmark (e.g. its own simulated path). A single benchmark series is returned as it is.

    Args:
        returns (pd.Series | pd.DataFrame): The returns of the assets.
        benchmark_returns (pd.Series | pd.DataFrame): The benchmark returns.

    Returns:
        pd.Series | pd.DataFrame: The benchmark returns.

    Raises:
        InvalidArgumentError: If the benchmark has columns and they are not those of the returns.
    """
    if not isinstance(benchmark_returns, pd.DataFrame):
        return benchmark_returns
    if (
        not isinstance(returns, pd.DataFrame)
        or not returns.columns.is_unique
        or not benchmark_returns.columns.is_unique
        or set(returns.columns) != set(benchmark_returns.columns)
    ):
        raise InvalidArgumentError(
            "A benchmark given as a DataFrame needs the returns as a DataFrame with the same column names."
        )
    return benchmark_returns[returns.columns]


def get_benchmark_frame(
    returns: pd.DataFrame, benchmark_returns: pd.Series | pd.DataFrame
) -> pd.DataFrame:
    """
    The benchmark of every asset, in the shape of the returns.

    Args:
        returns (pd.DataFrame): The returns of the assets.
        benchmark_returns (pd.Series | pd.DataFrame): One benchmark for all assets, or one column per asset.

    Returns:
        pd.DataFrame: The benchmark returns, one column per asset.
    """
    if isinstance(benchmark_returns, pd.DataFrame):
        return benchmark_returns.reindex(returns.index)
    return pd.DataFrame(
        np.repeat(benchmark_returns.to_numpy()[:, None], returns.shape[1], axis=1),
        index=returns.index,
        columns=returns.columns,
    )


def remove_undefined_ratios(
    ratio: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Set a ratio to NaN where its denominator was 0 or rounding noise, i.e. where the ratio
    is infinite or at least `RATIO_LIMIT` in size. A denominator under 1 / `RATIO_LIMIT`
    (1e-10) times the numerator, such as the standard deviation of constant returns or the
    downside deviation of returns without a loss, leaves the ratio undefined.

    Args:
        ratio (pd.Series | pd.DataFrame | float): The ratio, numerator / denominator.

    Returns:
        pd.Series | pd.DataFrame | float: The ratio, NaN where it is undefined.
    """
    if isinstance(ratio, pd.Series | pd.DataFrame):
        return ratio.where(ratio.abs() < RATIO_LIMIT)

    return ratio if abs(ratio) < RATIO_LIMIT else np.nan


# Returns closer together than this are equal: a price ratio minus 1 is off by about 1e-16.
RETURN_ROUNDING = 1e-14


def has_variation(values: np.ndarray) -> bool | np.ndarray:
    """
    Whether returns differ by more than rounding: 1e-14 of the largest one, per observation, and 1e-14 for the
    returns themselves, as a price ratio minus 1 or a return minus a risk-free rate is off by about 1e-16 however
    small it is. The mean of constant returns can round away from their value, which gives them a variance of
    rounding noise instead of 0.

    Args:
        values (np.ndarray): The observations without missing values, one series or one per column.

    Returns:
        bool | np.ndarray: Whether the series varies, per column for more than one. False without observations.
    """
    if len(values) == 0:
        return np.zeros(values.shape[1:], dtype=bool)[()]

    return np.ptp(values, axis=0) > RETURN_ROUNDING * (
        1 + len(values) * np.abs(values).max(axis=0)
    )


def pair_returns(**returns: pd.Series) -> pd.DataFrame:
    """
    The returns of an asset next to those it is measured against on the dates all of them have one, each
    since the previous such date (see `get_returns_between_shared_dates`), for a measure that is calculated
    per period: the returns are paired before they are split, as the first return of a period can hold days
    of the period before. The first pair is the first return of the asset, whose first price is not known here.

    Args:
        **returns (pd.Series): The returns, by the name of the column they get.

    Returns:
        pd.DataFrame: The returns on every date of the first series, NaN on the dates not all of them traded.
    """
    asset = next(iter(returns.values()))
    # The others can go back further than the asset, whose first return has no return before it.
    started = asset.notna().cummax()

    return get_returns_between_shared_dates(pd.DataFrame(returns)[started]).reindex(
        asset.index
    )


def combine_returns_with_factors(
    returns: pd.Series, factors: pd.DataFrame
) -> pd.DataFrame:
    """
    The returns of an asset next to the factors, such as those of Fama and French, on the dates both
    have a value, each since the previous such date (see `get_returns_between_shared_dates`): the
    factors only have the trading days of their own market.

    Args:
        returns (pd.Series): The returns of the asset.
        factors (pd.DataFrame): The factor returns, with the same kind of index.

    Returns:
        pd.DataFrame: The factors and, as `ASSET`, the returns of the asset on the dates both have a value.
    """
    returns = returns.rename(ASSET)
    first = returns.first_valid_index()

    if first is None:
        return factors.join(returns, how="inner").iloc[:0]

    combined = factors.join(returns, how="outer").sort_index()

    # The factors go back further than the asset, whose first return has no return before it.
    return get_returns_between_shared_dates(combined.loc[first:])


def determine_within_dataset(
    dataset: pd.DataFrame, period: str, correlation: bool = False
) -> pd.DataFrame:
    """
    Groups a daily dataset, such as the Fama-French factors, by the period each day falls
    in, the "within period" format the factor models of the Performance controller are
    estimated on.

    Args:
        dataset (pd.DataFrame): The daily dataset, with a PeriodIndex.
        period (str): The period to group by (weekly, monthly, quarterly, yearly or all, the
            whole date range).
        correlation (bool, optional): Whether to return the correlation matrix of the
            columns per period instead of the daily observations. Defaults to False.

    Raises:
        KeyError: If the period is not one of the keys of WITHIN_PERIOD_TRANSLATION.

    Returns:
        pd.DataFrame: The daily observations with the period and the day as the index
        levels, or with correlation=True the correlation matrix per period with the period
        and the column as the index levels.
    """
    dataset_new = dataset.copy()
    dataset_new.index = pd.DatetimeIndex(dataset_new.to_timestamp().index)

    if period == WHOLE_RANGE_PERIOD:
        labels = get_period_labels(dataset.index, period)
        if correlation:
            return dataset_new.set_axis(labels).groupby(level=0).corr()
        within_historical_data = dataset_new.copy()
        within_historical_data.index = pd.MultiIndex.from_arrays(
            [labels, to_datetime_index(dataset_new.index).to_period("D")]
        )
        return within_historical_data

    period_symbol = WITHIN_PERIOD_TRANSLATION[period]

    if correlation and dataset.empty:
        # Grouping no rows gives no matrices to index by (period, factor).
        return pd.DataFrame(
            index=pd.MultiIndex.from_arrays(
                [pd.PeriodIndex([], freq=period_symbol), []]
            ),
            columns=dataset.columns,
            dtype=float,
        )

    if correlation:
        within_historical_data = dataset_new.groupby(
            pd.Grouper(
                freq=(
                    f"{period_symbol}E"
                    if period_symbol in ["M", "Q", "Y"]
                    else period_symbol
                )
            )
        ).apply(lambda x: x.corr())

        # The grouped correlation matrices are indexed by (period, ticker) and the
        # outer level is relabelled from timestamps to periods.
        grouped_index = within_historical_data.index
        if not isinstance(grouped_index, pd.MultiIndex):
            raise TypeError("Expected the grouped correlations to be MultiIndexed.")

        within_historical_data.index = grouped_index.set_levels(
            [
                pd.PeriodIndex(grouped_index.levels[0], freq=period_symbol),
                grouped_index.levels[1],
            ],
        )
    else:
        within_historical_data = dataset_new.copy()
        within_historical_data.index = pd.MultiIndex.from_arrays(
            [
                to_datetime_index(dataset_new.index).to_period(period_symbol),
                to_datetime_index(dataset_new.index).to_period("D"),
            ]
        )

    return within_historical_data


def get_newey_west_lags(n_observations: int) -> int:
    """
    The Newey and West (1994) rule of thumb for the number of autocorrelation lags to
    include: $$floor(4 * (n / 100)^(2/9))$$, e.g. 4 lags for a year of 252 daily returns and 3
    for five years of monthly returns.

    For more information about the rule, see the following paper:

    - Newey, W.K., & West, K.D. (1994). "Automatic Lag Selection in Covariance Matrix
    Estimation." Review of Economic Studies, 61(4), 631-653.

    Args:
        n_observations (int): The number of observations.

    Returns:
        int: The number of lags.
    """
    return int(np.floor(4 * (n_observations / 100) ** (2 / 9)))


def get_rolling_factor_slope(
    excess_returns: pd.Series | pd.DataFrame,
    factors: pd.DataFrame,
    factor: str,
    window: int,
    minimum_observations: int,
) -> pd.Series | pd.DataFrame:
    """
    The slope on one factor of a least squares regression (with an intercept) of the excess returns
    on the factors over the last `window` periods, at every period.

    The windows count calendar periods, so a period without a return or factor value is left out
    of the regression but still takes its place in the window, as in rolling estimates that ask
    for a share of the window's months to be present. Before `window` periods have passed, the
    window holds the periods so far.

    Args:
        excess_returns (pd.Series | pd.DataFrame): The excess returns per period (one column per
            asset), with a PeriodIndex.
        factors (pd.DataFrame): The factors on the same periods, one column per factor.
        factor (str): The factor whose slope is returned.
        window (int): The number of periods of each regression.
        minimum_observations (int): The fewest periods with a return and every factor a regression
            runs on; windows with fewer are NaN.

    Returns:
        pd.Series | pd.DataFrame: The slope per period (and asset), NaN for a window with too few
        observations.
    """
    frame = (
        excess_returns.to_frame()
        if isinstance(excess_returns, pd.Series)
        else excess_returns
    )
    periods = (
        pd.period_range(frame.index.min(), frame.index.max(), freq=frame.index.freq)
        if len(frame)
        else frame.index
    )
    frame = frame.reindex(periods)
    factor_values = factors.reindex(periods).to_numpy(dtype=float)
    regressors = np.column_stack([np.ones(len(periods)), factor_values])
    position = list(factors.columns).index(factor) + 1
    minimum = max(minimum_observations, factors.shape[1] + 2)
    slopes = pd.DataFrame(index=periods, columns=frame.columns, dtype=np.float64)

    for column in frame.columns:
        values = frame[column].to_numpy(dtype=float)
        complete = ~np.isnan(values) & ~np.isnan(factor_values).any(axis=1)

        # The first windows hold fewer periods than `window`, so an asset with at least the minimum of history has a slope before a full window has passed.  # noqa: E501
        for end in range(1, len(periods) + 1):
            # A period without its own return or factor value has no slope: the
            # window that ends before it would be reported under a later period (a
            # quarter the Financial Accounts have not published yet).
            if not complete[end - 1]:
                continue

            start = max(end - window, 0)
            rows = np.flatnonzero(complete[start:end]) + start

            if len(rows) < minimum:
                continue

            coefficients = np.linalg.lstsq(regressors[rows], values[rows], rcond=None)[
                0
            ]
            slopes.iloc[end - 1, slopes.columns.get_loc(column)] = coefficients[
                position
            ]

    return (
        slopes[excess_returns.name] if isinstance(excess_returns, pd.Series) else slopes
    )
