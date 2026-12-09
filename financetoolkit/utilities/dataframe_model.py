"""Dataframe Module"""

__docformat__ = "google"

import contextlib
import functools
import inspect
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

import numpy as np
import pandas as pd

from financetoolkit.utilities import logger_model

logger = logger_model.get_logger()

FilteredClass = TypeVar("FilteredClass", bound=type)


def combine_dataframes(dataset_dictionary: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine the dataframes from different companies of the same financial statement,
    e.g. the balance sheet statement, into a single dataframe.

    Args:
        dataset_dictionary (dict[str, pd.DataFrame]): A dictionary containing the
            dataframes for each company. It should have the structure key: ticker,
            value: dataframe.

    Returns:
        pd.DataFrame: A pandas DataFrame with the combined financial statements.
    """
    combined_df = pd.concat(dict(dataset_dictionary), axis=0)

    return combined_df.sort_index(level=0, sort_remaining=False)


def equal_length(
    dataset1: pd.DataFrame, dataset2: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Equalize the length of two datasets by adding zeros to the beginning of the shorter dataset.

    Args:
        dataset1 (pd.DataFrame): The first dataset to be equalized, with periods as columns.
        dataset2 (pd.DataFrame): The second dataset to be equalized, with periods as columns.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The equalized datasets.
    """
    if int(dataset1.columns[0]) > int(dataset2.columns[0]):
        for value in range(
            int(dataset1.columns[0]) - 1, int(dataset2.columns[0]) - 1, -1
        ):
            dataset1.insert(0, value, 0.0)
        dataset1 = dataset1.sort_index()
    elif int(dataset1.columns[0]) < int(dataset2.columns[0]):
        for value in range(
            int(dataset2.columns[0]) - 1, int(dataset1.columns[0]) - 1, -1
        ):
            dataset2.insert(0, value, 0.0)
        dataset2 = dataset2.sort_index()

    return dataset1, dataset2


def filter_columns(
    result: pd.DataFrame | pd.Series | dict | object,
    show_columns: list[str] | None,
) -> pd.DataFrame | pd.Series | dict | object:
    """Filter a Finance Toolkit result to only include the specified columns.

    Works on pd.DataFrame, dicts of pd.DataFrame (multi-ticker financial
    statements), and passes through pd.Series, scalars, and any other type
    unchanged.  When *`show_columns`* is None the result is returned unmodified.

    Args:
        result: The value returned by a controller ``get_*`` method.
        show_columns: Column names to keep.  For MultiIndex columns every level
            is searched, outermost first, so a name occurring on an inner level
            (such as a factor model coefficient under a ticker) is matched too.
            Names on one level add up and names on different levels narrow each
            other: a ticker and a field give that ticker's field.
            Invalid names are logged as warnings; if none of the requested
            columns exist the original result is returned unchanged and that is
            reported explicitly.

    Returns:
        The filtered result, or *result* unchanged when filtering cannot be
        applied or *show_columns* is None.
    """
    if show_columns is None:
        return result

    if isinstance(result, pd.DataFrame):
        return _filter_dataframe_columns(result, show_columns)

    if isinstance(result, dict):
        return {
            key: (
                _filter_dataframe_columns(value, show_columns)
                if isinstance(value, pd.DataFrame)
                else value
            )
            for key, value in result.items()
        }

    return result


def _shown_columns_method(function: Callable, position: int) -> Callable:
    """
    Wrap a method so that its result keeps only the columns its `show_columns` argument names.

    Args:
        function (Callable): The method, with a show_columns parameter.
        position (int): The position of show_columns among the parameters, including self.

    Returns:
        Callable: The wrapped method.
    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        show_columns = kwargs.get(
            "show_columns", args[position] if len(args) > position else None
        )

        if isinstance(show_columns, str):
            show_columns = [show_columns]

        return filter_columns(function(*args, **kwargs), show_columns)

    return wrapper


def filter_shown_columns(cls: FilteredClass) -> FilteredClass:
    """
    Class decorator that applies the `show_columns` parameter of every method that has one,
    so that each method returns its full result and the columns are selected in one place,
    the same way for every method (see `filter_columns`).

    Args:
        cls (FilteredClass): The class.

    Returns:
        FilteredClass: The same class.
    """
    for name, member in list(vars(cls).items()):
        if not callable(member) or isinstance(
            member, staticmethod | classmethod | type
        ):
            continue

        parameters = list(inspect.signature(member).parameters)

        if "show_columns" in parameters:
            setattr(
                cls,
                name,
                _shown_columns_method(member, parameters.index("show_columns")),
            )

    return cls


def _filter_dataframe_columns(
    df: pd.DataFrame,
    show_columns: list[str],
) -> pd.DataFrame:
    """Internal helper: filter a single DataFrame to *`show_columns`*.

    Resolution order:
        1. MultiIndex *columns* — filter by any column level, outermost first (e.g.
        OHLCV type in historical data where columns are ``(metric, ticker)``, or a
        coefficient name in a factor model where columns are ``(ticker, coefficient)``).
        2. Flat *columns* — filter columns whose string representation appears in
        *`show_columns`*.
        3. MultiIndex *index* (fallback) — filter by any index level (e.g.
        financial-statement line items in multi-ticker data where the row index
        is ``(ticker, `line_item`)``, or ``(`line_item`, lag)`` with several lags).
        4. Flat *index* (fallback) — filter by the index values whose string
        representation appears in *`show_columns`* (e.g. single-ticker income
        statement where rows are individual line items).

    If none of the above yield any matches the original DataFrame is returned
    unchanged and a warning is logged.
    """
    if df.empty:
        return df

    # MultiIndex columns. Every level is searched, not only the first: a factor model is indexed by (ticker, coefficient), so asking for "Intercept" matched nothing at level 0 and the unfiltered frame came back as though the filter had been applied.  # noqa: E501
    if isinstance(df.columns, pd.MultiIndex):
        # Names on one level add up (two tickers, two fields); names on different levels narrow
        # each other, so "AAPL" with "On-Balance Volume" is AAPL's On-Balance Volume.
        mask = pd.Series(True, index=range(len(df.columns)))
        matched: list[str] = []
        available: list[str] = []

        for level in range(df.columns.nlevels):
            level_values = df.columns.get_level_values(level)
            level_available = [str(value) for value in level_values.unique()]
            available.extend(
                value for value in level_available if value not in available
            )
            # Only names not already resolved at a shallower level, so that a name occurring at two levels resolves at the outermost one.  # noqa: E501
            level_valid = [
                column
                for column in show_columns
                if column in level_available and column not in matched
            ]

            if level_valid:
                mask &= pd.Series(level_values.astype(str).isin(level_valid).tolist())
                matched.extend(level_valid)

        for column in show_columns:
            if column not in matched:
                logger.warning(
                    "Column '%s' not found. Valid columns: %s", column, available
                )

        if matched and not mask.any():
            logger.warning(
                "No column combines %s: the names exist, but on different columns. "
                "Valid columns: %s",
                matched,
                available,
            )
        if matched:
            filtered = df.loc[:, mask.to_numpy()]
            # A level reduced to one value repeats, so drop it, as for the rows below: the
            # Close of three tickers is indexed by ticker alone.
            for level in reversed(range(filtered.columns.nlevels)):
                if (
                    filtered.columns.nlevels > 1
                    and len(filtered.columns.unique(level)) == 1
                    and str(filtered.columns.get_level_values(level)[0]) in matched
                ):
                    filtered = filtered.droplevel(level, axis="columns")
            return filtered

        logger.warning(
            "None of the requested columns %s exist, so the result is returned "
            "unfiltered. Valid columns: %s",
            show_columns,
            available,
        )
        return df

    # Flat columns
    available_cols = [str(c) for c in df.columns]
    col_map = {str(c): c for c in df.columns}
    valid_cols = [c for c in show_columns if c in available_cols]

    if valid_cols:
        return df[[col_map[c] for c in valid_cols]]

    # Row-index fallback (financial statements)
    if isinstance(df.index, pd.MultiIndex):
        # Every level is searched, as for the columns: the line items are the last level of
        # (ticker, line item), but the first of (line item, lag) with a list of lags. Names
        # on one level add up, names on different levels narrow each other.
        row_mask = np.ones(len(df), dtype=bool)
        matched_idx: list[str] = []
        for level in range(df.index.nlevels):
            level_values = df.index.get_level_values(level).astype(str)
            level_valid = [
                c
                for c in show_columns
                if c in set(level_values) and c not in matched_idx
            ]
            if level_valid:
                row_mask &= level_values.isin(level_valid)
                matched_idx.extend(level_valid)
        if matched_idx:
            filtered = df[row_mask]
            # A matched level reduced to one value repeats, so drop it: Revenue of several
            # tickers is indexed by ticker.
            for level in reversed(range(filtered.index.nlevels)):
                if (
                    filtered.index.nlevels > 1
                    and len(filtered.index.unique(level)) == 1
                    and str(filtered.index.get_level_values(level)[0]) in matched_idx
                ):
                    filtered.index = filtered.index.droplevel(level)
            return filtered
    else:
        available_idx = [str(v) for v in df.index.unique()]
        idx_map = {str(v): v for v in df.index.unique()}
        valid_idx = [c for c in show_columns if c in available_idx]
        if valid_idx:
            filtered = df.loc[[idx_map[c] for c in valid_idx]]
            # One metric row means the label is known, so squeeze to period to value. Only
            # the rows are squeezed, so a single column (one ticker) keeps its label.
            if len(filtered) == 1:
                return filtered.squeeze(axis=0)
            return filtered

    all_available = available_cols + (
        available_idx
        if not isinstance(df.index, pd.MultiIndex)
        else list(
            dict.fromkeys(
                str(v)
                for level in range(df.index.nlevels)
                for v in df.index.unique(level)
            )
        )
    )
    logger.warning(
        "show_columns %s not matched in columns or index. Available: %s",
        show_columns,
        all_available,
    )
    return df


def to_dataframe(data: object) -> pd.DataFrame:
    """
    Narrows a pandas result to a DataFrame, for the operations the stubs describe as
    returning a Series or a DataFrame (an unstack, a row lookup, a column selection)
    at the places where the shape of the data guarantees a DataFrame.

    Args:
        data (object): The pandas result to narrow.

    Returns:
        pd.DataFrame: The same object, narrowed to a DataFrame.

    Raises:
        TypeError: If the result is not a DataFrame.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"Expected a DataFrame but received {type(data).__name__}; the data does "
            "not have the shape this calculation relies on."
        )

    return data


def to_series(data: object) -> pd.Series:
    """
    The Series counterpart of `to_dataframe`, for the operations the stubs describe
    as returning a Series or a DataFrame at the places where a Series is guaranteed.

    Args:
        data (object): The pandas result to narrow.

    Returns:
        pd.Series: The same object, narrowed to a Series.

    Raises:
        TypeError: If the result is not a Series.
    """
    if not isinstance(data, pd.Series):
        raise TypeError(
            f"Expected a Series but received {type(data).__name__}; the data does not "
            "have the shape this calculation relies on."
        )

    return data


def concat_frames(frames: Mapping[str, object]) -> pd.DataFrame:
    """
    Stacks a mapping of DataFrames into one DataFrame keyed by the mapping's keys.

    The model functions are annotated for scalar, Series and DataFrame inputs alike, so
    their results carry that wide union even though the controllers only ever hand them
    DataFrames. Narrowing happens here, once, instead of at every call site, and a
    result that is not a DataFrame fails with a clear message rather than inside
    pandas' concat.

    Args:
        frames (Mapping[str, object]): The results, keyed by the metric name.

    Returns:
        pd.DataFrame: The stacked DataFrame with the metric name as the outer index and
        the columns in order.

    Raises:
        TypeError: If one of the results is not a DataFrame.
    """
    dataframes: dict[str, pd.DataFrame] = {}

    for name, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(
                f"Expected a DataFrame for '{name}', got {type(frame).__name__}."
            )
        dataframes[name] = frame

    combined = pd.concat(dataframes)

    # The frames can cover different periods, such as a balance sheet item that starts a
    # year before the share prices; concat appends the periods only some frames have, so
    # the columns are put back in order to keep slicing by date possible.
    if not combined.columns.is_monotonic_increasing:
        # Columns of mixed types cannot be ordered and are left as they are.
        with contextlib.suppress(TypeError):
            combined = combined.sort_index(axis=1)

    return combined


def get_days_without_values(dataset: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """
    The days each series of a daily table did not trade: dates on which a ticker (the last
    level of the columns) has no value at all while another ticker has one. Tickers of
    different exchanges share the dates of one table, so a ticker is empty on the holidays of
    its own exchange, which are no periods of its own history. A ticker with a value in any of
    its columns traded that day, so a series undefined on a day (an indicator dividing by zero)
    is not counted.

    Args:
        dataset (pd.Series | pd.DataFrame): The values with dates as the index.

    Returns:
        pd.DataFrame: True on the days a ticker did not trade, by date (rows) and ticker
        (columns); empty for anything other than a daily table.
    """
    if not (
        isinstance(dataset, pd.DataFrame)
        and isinstance(dataset.index, pd.PeriodIndex | pd.DatetimeIndex)
        and str(dataset.index.freqstr or "").upper().startswith(("D", "B"))
        and dataset.shape[1] > 1
    ):
        return pd.DataFrame()

    has_value = dataset.notna()
    traded = has_value.T.groupby(level=-1, sort=False).any().T

    return (~traded).mul(has_value.any(axis=1), axis=0).astype(bool)


def apply_over_trading_days(
    dataset: pd.Series | pd.DataFrame,
    function: Callable[..., pd.Series | pd.DataFrame],
    *args: Any,
    **kwargs: Any,
) -> pd.Series | pd.DataFrame:
    """
    Apply a calculation along the dates of a table (a shift, a change, a rolling window) so
    that each ticker counts its own trading days: a ticker that did not trade on some dates
    (see `get_days_without_values`) is calculated on the dates it did and placed back, empty on
    the others. The day after a holiday is then compared with the ticker's last trading day
    rather than with the empty holiday, and a window of n periods holds n of its own days.

    Args:
        dataset (pd.Series | pd.DataFrame): The values with dates as the index.
        function (Callable[..., pd.Series | pd.DataFrame]): The calculation, which takes the
            values followed by `args` and `kwargs` and keeps their dates and columns (it may
            add a column level after them, such as a lag).
        *args: The further positional arguments of the function.
        **kwargs: The further keyword arguments of the function.

    Returns:
        pd.Series | pd.DataFrame: The calculation over each ticker's own trading days.
    """
    result = function(dataset, *args, **kwargs)
    days_without_values = get_days_without_values(dataset)

    if days_without_values.empty or not days_without_values.to_numpy().any():
        return result

    tickers = dataset.columns.get_level_values(-1)

    for ticker in days_without_values.columns[days_without_values.any()]:
        traded = ~days_without_values[ticker].to_numpy()
        own = function(dataset.loc[traded, tickers == ticker], *args, **kwargs).reindex(
            dataset.index
        )
        result[own.columns] = own

    return result
