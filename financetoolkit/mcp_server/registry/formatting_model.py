"""
Formatting Model: converts Finance Toolkit results to JSON for LLM consumption.

JSON is preferred over Markdown tables because keys are self-labelling,
nesting is explicit, and there is no parsing ambiguity.
"""

from __future__ import annotations

import functools
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from financetoolkit.economics.helpers import COUNTRY_CODES
from financetoolkit.economics.sources.oecd_model import CODE_TO_COUNTRY
from financetoolkit.utilities.logger_model import get_logger

logger = get_logger()


# Numbers in an answer are rounded to four decimals, keeping at least four significant
# digits for small values.
ANSWER_DECIMALS = 4
ANSWER_SIGNIFICANT_DIGITS = 4


def _timestamp_text(timestamp: pd.Timestamp) -> str:
    """
    A timestamp as text: the date alone when it is a date (midnight), with the time of day
    when it has one, such as the time a quote was taken, and with UTC added when it carries
    a time zone (it is shown on that clock).

    Args:
        timestamp (pd.Timestamp): The timestamp.

    Returns:
        str: The date, or the date and time, e.g. "2026-12-04" or "2026-12-04 21:00:01".
    """
    zone = ""
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
        zone = " UTC"

    if timestamp == timestamp.normalize():
        return timestamp.strftime("%Y-%m-%d") + zone

    return (
        timestamp.strftime(
            "%Y-%m-%d %H:%M"
            if timestamp.second == 0 and timestamp.microsecond == 0
            else "%Y-%m-%d %H:%M:%S"
        )
        + zone
    )


def _clean(val: Any) -> int | float | str | bool | None:
    """Convert a single value to a JSON-serializable Python primitive."""
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(val, pd.Period):
        return str(val)
    if isinstance(val, pd.Timestamp):
        return _timestamp_text(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, float | np.floating):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        if f == 0:
            return 0.0
        # Four decimals, but at least four significant digits, so a daily variance of
        # 0.000123 keeps its precision while larger numbers do not carry noise digits.
        decimals = max(
            ANSWER_DECIMALS,
            ANSWER_SIGNIFICANT_DIGITS - 1 - math.floor(math.log10(abs(f))),
        )
        return float(f"{round(f, decimals):.12g}")
    return val


def _clean_key(key: Any) -> str:
    """Convert a column or index label to a JSON-safe string key."""
    if isinstance(key, pd.Period):
        return str(key)
    if isinstance(key, pd.Timestamp):
        return _timestamp_text(key)
    return str(key)


def _idx_key(index: pd.Index) -> str:
    """Infer a sensible key name for a flat index."""
    if index.name:
        return str(index.name)
    if isinstance(index, pd.DatetimeIndex | pd.PeriodIndex):
        return "date"
    if _looks_like_tickers(index.unique()):
        return "ticker"
    if _are_countries(index.unique()):
        return "country"
    # Labels in words (Price, P-Value, Lower Tail Dependence) are what a row measures.
    if len(index) and all(isinstance(label, str) for label in index):
        return "metric"
    return "index"


# The label calculate_growth gives each lag of a growth over several lags.
LAG_LABEL = re.compile(r"^Lag \d+$")

# Column levels a table may have for one level to be stacked into its rows.
STACKABLE_COLUMN_LEVELS = 2


# The longest symbol counted as a ticker, with an exchange suffix (ASML.AS, BTC-USD).
MAX_SYMBOL_LENGTH = 12


@functools.cache
def country_names() -> frozenset[str]:
    """The country and region names the economic sources use."""

    return frozenset(
        {
            *COUNTRY_CODES.values(),
            *CODE_TO_COUNTRY.values(),
            "Euro Area",
            "European Union",
            "World",
        }
    )


def country_labels(result: pd.DataFrame) -> set[str]:
    """The countries a table has a column or row for."""
    return {
        label
        for axis in (result.columns, result.index)
        if not isinstance(axis, pd.DatetimeIndex | pd.PeriodIndex)
        for level in range(axis.nlevels)
        for label in axis.get_level_values(level).unique()
        if isinstance(label, str) and label in country_names()
    }


def _are_countries(values: pd.Index) -> bool:
    """Whether every label is a country or region, as in an economic indicator."""
    return len(values) > 0 and all(str(value) in country_names() for value in values)


def _describe_level(values: pd.Index) -> str:
    """The key for an unnamed column level that becomes rows: country, ticker or series."""
    if _are_countries(values):
        return "country"

    return "ticker" if _looks_like_tickers(values) else "series"


def _looks_like_tickers(values: pd.Index) -> bool:
    """
    Whether every label is a ticker symbol (short and uppercase), 'Benchmark', 'Portfolio'
    or 'Cash' (the cash position of a fractional Kelly portfolio).
    """
    return len(values) > 0 and all(
        str(value) in ("Benchmark", "Portfolio", "Cash")
        or (
            len(str(value)) <= MAX_SYMBOL_LENGTH
            and str(value) == str(value).upper()
            and any(character.isalpha() for character in str(value))
        )
        for value in values
    )


def _df_to_records(dataframe: pd.DataFrame) -> list[dict]:
    """Convert a FinanceToolkit DataFrame to a flat list of JSON-serializable dicts.

    Three cases handled by DataFrame shape:

    1. MultiIndex *columns* ``(metric, ticker)`` — historical data.
       Stack the ticker level into the row index so each record is one
       ``(date, ticker)`` observation with all metrics as keys.

    2. MultiIndex *index* ``(ticker, metric)`` — multi-ticker financials.
       Each row is already a ``(ticker, metric)`` pair; period/date columns
       become keys inside each record.

    3. Flat index + flat columns — single-ticker financials, quotes, etc.
       The index value becomes one key (name inferred from dtype/content);
       columns become the remaining keys.
    """
    # Columns of three or more levels (such as a copula's ticker pair and ticker) would
    # leave tuple keys and mostly empty records once one level is stacked, so their
    # levels are joined into one name per column and the table is treated as flat.
    if (
        isinstance(dataframe.columns, pd.MultiIndex)
        and dataframe.columns.nlevels > STACKABLE_COLUMN_LEVELS
    ):
        dataframe = dataframe.copy()
        dataframe.columns = [
            " | ".join(str(part) for part in column if str(part))
            for column in dataframe.columns
        ]

    # Numbered columns with a name, such as the maturities of a bond calculation, carry
    # that name in their keys ("Years to Maturity 5" rather than "5.0").
    if (
        not isinstance(dataframe.columns, pd.MultiIndex)
        and dataframe.columns.name
        and len(dataframe.columns)
        and all(
            isinstance(label, int | float | np.number) and not isinstance(label, bool)
            for label in dataframe.columns
        )
    ):
        dataframe = dataframe.copy()
        dataframe.columns = [
            f"{dataframe.columns.name} {float(label):g}" for label in dataframe.columns
        ]

    # ── Case 1: MultiIndex columns (metric, ticker) ───────────────────────────
    if isinstance(dataframe.columns, pd.MultiIndex):
        orig_name = _idx_key(dataframe.index)
        # Usually (metric, ticker), but a factor model is (ticker, coefficient): the level
        # with the tickers is the one that becomes rows, so the metrics stay the keys.
        first = dataframe.columns.unique(level=0)
        last = dataframe.columns.unique(level=-1)
        if _are_countries(first) != _are_countries(last):
            ticker_level = 0 if _are_countries(first) else -1
        else:
            ticker_level = (
                0
                if _looks_like_tickers(first) and not _looks_like_tickers(last)
                else -1
            )
        ticker_name = dataframe.columns.names[ticker_level] or _describe_level(
            dataframe.columns.unique(level=ticker_level)
        )

        # Rows of two levels (a statistic per year) keep a key per level, and the stacked
        # level comes last; a name taken twice gets its position, as a record has one key
        # per name.
        row_names = (
            [
                str(name) if name else _idx_key(dataframe.index.get_level_values(i))
                for i, name in enumerate(dataframe.index.names)
            ]
            if isinstance(dataframe.index, pd.MultiIndex)
            else [orig_name]
        )
        row_names = [
            name if name not in row_names[:i] else f"{name}_{i}"
            for i, name in enumerate([*row_names, str(ticker_name)])
        ]
        stacked = dataframe.stack(level=ticker_level)
        stacked.index.names = row_names
        # When both levels hold the same names (an impulse response is shock by response,
        # both tickers), the keys say which level they are: "Shock MSFT".
        kept_name = dataframe.columns.names[-1 if ticker_level == 0 else 0]
        if kept_name and set(map(str, first)) == set(map(str, last)):
            stacked.columns = [f"{kept_name} {column}" for column in stacked.columns]

        flat = stacked.reset_index()
        return [
            {_clean_key(k): _clean(v) for k, v in rec.items()}
            for rec in flat.to_dict(orient="records")
        ]

    # ── Case 2: MultiIndex index (ticker, metric) — multi-ticker financials ───
    if isinstance(dataframe.index, pd.MultiIndex):
        # A growth over several lags adds the lag ("Lag 1", "Lag 4") as the last level, after
        # the line item, which then is the metric.
        metric_level = len(dataframe.index.names) - 1
        if not dataframe.index.names[-1] and all(
            LAG_LABEL.match(str(label)) for label in dataframe.index.unique(-1)
        ):
            metric_level -= 1
        level_names: list[str] = []
        for i, name in enumerate(dataframe.index.names):
            if name:
                level_names.append(str(name))
                continue
            vals = dataframe.index.get_level_values(i)
            if i < metric_level and _looks_like_tickers(vals.unique()):
                level_names.append("ticker")
            elif i == metric_level:
                level_names.append("metric")
            elif i > metric_level:
                level_names.append("lag")
            else:
                level_names.append(f"level_{i}")

        named_last_level = bool(dataframe.index.names[-1])
        dataframe = dataframe.copy()
        dataframe.index.names = level_names
        flat = dataframe.reset_index()

        # One metric means the last column level repeats, so drop it to stay concise. A
        # level the result names itself (such as an option's expiration) is information,
        # even when it has one value, and is kept.
        last_level = level_names[-1] if level_names else None
        if last_level and not named_last_level and len(flat[last_level].unique()) == 1:
            flat = flat.drop(columns=[last_level])

        return [
            {_clean_key(k): _clean(v) for k, v in rec.items()}
            for rec in flat.to_dict(orient="records")
        ]

    # ── Case 3: Flat index, flat columns ──────────────────────────────────────
    dataframe = dataframe.copy()
    if dataframe.index.name:
        idx_name = str(dataframe.index.name)
    elif isinstance(dataframe.columns, pd.DatetimeIndex | pd.PeriodIndex):
        # Columns are time periods → rows are either tickers or metric names
        idx_name = (
            "ticker" if _looks_like_tickers(dataframe.index.unique()) else "metric"
        )
    else:
        idx_name = _idx_key(dataframe.index)
    dataframe.index.name = idx_name
    flat = dataframe.reset_index()
    return [
        {_clean_key(k): _clean(v) for k, v in rec.items()}
        for rec in flat.to_dict(orient="records")
    ]


def _no_data(
    reason: str | None,
    notes: list[str] | None = None,
    sources: list[str] | None = None,
) -> str:
    """
    Builds the response for a call without data, with the reason when one is known. The
    notes (an ignored parameter, a ticker left out) and the sources are kept, since they
    can explain the empty answer as well.

    Args:
        reason (str | None): Why there is no data, e.g. a missing API key.
        notes (list[str] | None): The notes of the answer, under "_notes".
        sources (list[str] | None): The publishers asked for the data, under "_sources".

    Returns:
        str: The JSON response.
    """
    payload: dict[str, Any] = {"error": "No data available."}

    if reason:
        payload["reason"] = reason
        # A note the reason already gives (whole, or cut to the length of a reason) is
        # said once.
        parts = reason.split(" | ")
        notes = [
            note
            for note in notes or []
            if note not in parts
            and not any(
                part.endswith("...") and note.startswith(part[:-3]) for part in parts
            )
        ]
    if notes:
        payload["_notes"] = notes
    if sources:
        payload["_sources"] = sources

    return _dumps(payload)


# The number of rows a cut answer keeps at least, before columns are cut as well.
MINIMUM_ROWS = 5
# The fewest characters a value takes in the records ("1," or "null,"), which bounds how
# many values an answer can show.
MINIMUM_VALUE_CHARACTERS = 4

# Texts (such as an earnings call transcript) are shortened to no fewer characters than
# this before columns are cut, since a column without its text answers nothing.
MINIMUM_TEXT_CHARACTERS = 500

NARROWING_HINT = (
    "Narrow it with start_date/end_date, a longer period (e.g. period='monthly'), "
    "show_columns, fewer tickers or countries, or limit= where the indicator has it."
)


def _is_time_index(index: pd.Index) -> bool:
    """Whether the rows are dates, whose most recent ones a cut answer keeps."""
    first_level = index.levels[0] if isinstance(index, pd.MultiIndex) else index

    return isinstance(first_level, pd.DatetimeIndex | pd.PeriodIndex)


def _is_dated_per_ticker(index: pd.Index) -> bool:
    """Whether the rows are a ticker (or country) and a date, as the ratings of several tickers."""
    return isinstance(index, pd.MultiIndex) and any(
        isinstance(level, pd.DatetimeIndex | pd.PeriodIndex)
        for level in index.levels[1:]
    )


# The share of the rows with values a trailing period needs a value for to count as the latest one.
MINIMUM_PERIOD_COVERAGE = 0.5


# A maturity as a curve labels it: 1M, 10Y, 2.5Y.
MATURITY_LABEL = re.compile(r"^\d+(?:\.\d+)?\s?[DWMY]$")


def is_maturity_table(data: pd.DataFrame | pd.Series) -> bool:
    """
    Whether the rows are the maturities of a curve (with a summary row or two, such as the
    variance a principal component explains) rather than periods or a list: every row is
    part of the answer, so a limit would cut the curve rather than shorten a history.

    Args:
        data (pd.DataFrame | pd.Series): The result.

    Returns:
        bool: True when most rows are labelled by a maturity.
    """
    if isinstance(data.index, pd.MultiIndex) or _is_time_index(data.index):
        return False
    maturities = sum(bool(MATURITY_LABEL.match(str(label))) for label in data.index)

    return maturities > 1 and maturities > len(data.index) / 2


def select_rows(data: pd.DataFrame | pd.Series, limit: int) -> pd.DataFrame | pd.Series:
    """
    The first (positive limit) or last (negative limit) rows, like head and tail. A table
    with its periods as columns, such as a ratio per ticker and year, is a time series read
    sideways, so its first or last periods are selected instead; the last periods leave
    out trailing ones that most rows with values have no value for yet. Rows of a ticker
    and a date are selected per ticker.

    Args:
        data (pd.DataFrame | pd.Series): The result.
        limit (int): The number of rows or periods, negative for the last ones.

    Returns:
        pd.DataFrame | pd.Series: The selection.
    """
    if isinstance(data, pd.DataFrame) and has_period_columns(data):
        if limit > 0:
            return data.iloc[:, :limit]

        # The latest periods that most rows with values have (a year most companies have not
        # reported yet is not the latest one to show). Rows without any value (banks have no
        # inventory turnover) don't count, and when no period reaches the share every period
        # is kept: walking back would otherwise end at the first period.
        rows_with_values = int(data.notna().any(axis=1).sum())
        covered = np.flatnonzero(
            data.notna().sum().to_numpy() >= MINIMUM_PERIOD_COVERAGE * rows_with_values
        )
        reported = (
            int(covered[-1]) + 1
            if len(data) > 1 and len(covered)
            else len(data.columns)
        )

        return data.iloc[:, :reported].iloc[:, limit:]

    # The last (or first) rows with data: a yearly series often ends before the window
    # does, and its empty last years are not the most recent figures anyone asks for.
    if _is_time_index(data.index):
        # Rows of a date and an item (a correlation matrix per year) are selected by
        # whole periods, so a period keeps every one of its rows.
        if isinstance(data.index, pd.MultiIndex):
            periods = data.dropna(how="all").index.get_level_values(0).unique()
            chosen = periods[:limit] if limit > 0 else periods[limit:]
            return data[data.index.get_level_values(0).isin(chosen)]

        first, last = data.first_valid_index(), data.last_valid_index()
        if first is not None and last is not None:
            data = data.loc[first:last]

    # Rows of a ticker and a date (an earnings calendar of several tickers) are selected
    # per ticker: a plain tail would return the last ticker's rows only.
    elif _is_dated_per_ticker(data.index):
        rows = data.groupby(level=0, sort=False)
        return rows.head(limit) if limit > 0 else rows.tail(-limit)

    return data.head(limit) if limit > 0 else data.tail(-limit)


def signal_rows(data: pd.DataFrame) -> pd.DataFrame:
    """
    A row per ticker and period with a signal, from a table with a column per signal and
    ticker (get_signals, get_candlestick_patterns). Those keep a period when any ticker has a
    signal, so per ticker most rows would be zeros; as rows of a ticker and a date, a limit
    selects the last signals of every ticker.

    Args:
        data (pd.DataFrame): The signals, with the signal and the ticker as column levels.

    Returns:
        pd.DataFrame: The signals of each ticker on the periods it has one, with the ticker
        and the date as row levels. A ticker without any signal is left out.
    """
    per_ticker = {}
    for ticker in dict.fromkeys(data.columns.get_level_values(1)):
        signals = data.xs(ticker, axis=1, level=1)
        signals = signals[signals.abs().gt(0).any(axis=1)]
        if not signals.empty:
            per_ticker[ticker] = signals

    if not per_ticker:
        return data.iloc[:0]

    return pd.concat(per_ticker, names=["ticker", data.index.name or "Date"])


def is_time_index_of(data: pd.DataFrame | pd.Series) -> bool:
    """Whether the rows of a result are dates."""
    return _is_time_index(data.index)


def is_yearly(index: pd.Index) -> bool:
    """Whether the rows (the first level of them) are years."""
    first_level = index.levels[0] if isinstance(index, pd.MultiIndex) else index

    return isinstance(first_level, pd.PeriodIndex) and str(
        first_level.freqstr
    ).startswith(("Y", "A"))


# The skipped periods a note names per series before it counts the rest.
# The periods an answer can be converted to, coarsest last, with their pandas frequency.
PERIOD_ORDER = {
    "daily": "D",
    "weekly": "W-FRI",
    "monthly": "M",
    "quarterly": "Q",
    "yearly": "Y",
}

# The longest median spacing in days of an observed frequency, to recognise a date index.
PERIOD_SPACING_DAYS = {"daily": 4, "weekly": 10, "monthly": 45, "quarterly": 135}


def observed_period(index: pd.Index) -> str | None:
    """The frequency of a date or period index, or None when it is neither."""
    if isinstance(index, pd.PeriodIndex):
        return next(
            (
                period
                for period, code in PERIOD_ORDER.items()
                if index.freqstr[0] == code[0]
            ),
            None,
        )

    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:  # noqa: PLR2004
        return None

    spacing = pd.Series(index.sort_values()).diff().dt.days.median()

    return next(
        (period for period, days in PERIOD_SPACING_DAYS.items() if spacing <= days),
        "yearly",
    )


def convert_to_period(
    data: pd.DataFrame | pd.Series, period: str
) -> pd.DataFrame | pd.Series | None:
    """
    Converts a time series to a coarser period, taking the last value of every period (the
    end-of-period convention), for an indicator that has no period parameter of its own.

    Args:
        data (pd.DataFrame | pd.Series): The answer, indexed by date or period.
        period (str): "weekly", "monthly", "quarterly" or "yearly" ("annual" works too).

    Returns:
        pd.DataFrame | pd.Series | None: The converted series, or None when the answer is
        not a time series or is not finer than the period.
    """
    period = "yearly" if period.lower() == "annual" else period.lower()
    observed = observed_period(data.index)
    order = list(PERIOD_ORDER)

    if (
        period not in PERIOD_ORDER
        or observed is None
        or order.index(observed) >= order.index(period)
    ):
        return None

    # A period belongs to the period its last weekday falls in: a week to Friday 2 February
    # is February's first week, though it starts in January, and a week to Sunday 1 February
    # (pandas' W-SUN weeks) closes on Friday 30 January, so it is January's last week.
    index = data.index
    if isinstance(index, pd.PeriodIndex):
        index = index.to_timestamp(how="end").normalize()
        if data.index.freqstr.startswith("W"):
            index = index - pd.to_timedelta(
                np.maximum(index.dayofweek - 4, 0), unit="D"
            )
    converted = data.groupby(index.to_period(PERIOD_ORDER[period])).last()
    converted.index.name = data.index.name

    return converted


# The calendar periods an answer can be sampled to, with their pandas frequency. A week runs
# from Monday to Sunday, so a market that trades at the weekend keeps its Sunday.
SAMPLE_PERIODS = {"weekly": "W-SUN", "monthly": "M", "quarterly": "Q", "yearly": "Y"}
SAMPLE_PERIOD_NAMES = {
    "weekly": "week",
    "monthly": "month",
    "quarterly": "quarter",
    "yearly": "year",
}


def sample_rows(
    data: pd.DataFrame | pd.Series, sample: str
) -> tuple[pd.DataFrame | pd.Series, str]:
    """
    Keeps the last row with a value in each calendar week, month, quarter or year of an
    answer finer than that (daily, intraday, weekly, monthly or quarterly), including the
    latest period that has not ended yet. The rows keep
    their own dates, so a weekly sample of a 200-day moving average is that average on the
    last trading day of every week. A table with its dates as columns is sampled by column,
    and rows of a date and an item keep every row of the chosen dates.

    Args:
        data (pd.DataFrame | pd.Series): The answer.
        sample (str): "weekly", "monthly", "quarterly" or "yearly".

    Returns:
        tuple[pd.DataFrame | pd.Series, str]: The sampled answer and a note on what was done,
        or the answer unchanged and a note on why, when it has no dates or is not finer than
        the sample.
    """
    by_columns = isinstance(data, pd.DataFrame) and has_period_columns(data)
    table = data.T if by_columns else data
    axis = "columns" if by_columns else "rows"

    if not _is_time_index(table.index):
        return data, (
            f"sample={sample!r} was not applied: the answer has no dates as its rows or columns."
        )

    dates = table.index.get_level_values(0)
    observed = observed_period(dates.unique()) or (
        observed_period(dates.unique().to_timestamp())
        if isinstance(dates, pd.PeriodIndex)
        else None
    )
    order = list(PERIOD_ORDER)
    if observed is None or order.index(observed) >= order.index(sample):
        return data, (
            f"sample={sample!r} was not applied: the answer is "
            f"{observed or 'a single date'} already, as coarse as {sample} or coarser."
        )

    # A week, month or quarter belongs to the period it ends in, as in convert_to_period.
    timestamps = (
        dates.to_timestamp(how="end").normalize()
        if isinstance(dates, pd.PeriodIndex)
        else dates.tz_localize(None)
    )
    periods = timestamps.to_period(SAMPLE_PERIODS[sample])
    # The last date with a value per period; a row without any value is not a reading.
    has_value = (
        table.notna().any(axis=1) if isinstance(table, pd.DataFrame) else table.notna()
    ).to_numpy()
    if not has_value.any():
        return data, f"sample={sample!r} was not applied: the answer has no values."
    last_dates = pd.Series(timestamps[has_value]).groupby(periods[has_value]).max()
    sampled = table[timestamps.isin(last_dates)]
    before, after = len(dates.unique()), len(last_dates)

    return (sampled.T if by_columns else sampled), (
        f"Sampled to the last {axis[:-1]} of each {SAMPLE_PERIOD_NAMES[sample]} ({after} of {before} {axis})."
    )


SKIPPED_PERIODS_SHOWN = 3


def skipped_periods_note(data: pd.DataFrame | pd.Series) -> str | None:
    """
    Names the months, quarters or years a series has no value for between its first and
    last value, such as a month a statistics office did not publish. They are empty rows in
    the answer, so the rows around them are not consecutive periods with data and a change
    over them is empty too.

    Args:
        data (pd.DataFrame | pd.Series): The result, with periods as its index.

    Returns:
        str | None: The note, or None when no series skips a period.
    """
    if not isinstance(data.index, pd.PeriodIndex) or data.index.freqstr[0] not in "MQY":
        return None

    frame = data.to_frame() if isinstance(data, pd.Series) else data
    # Series that skip the same periods (the maturities of one curve) are named together.
    gaps: dict[str, list[str]] = {}
    for column in frame.columns:
        values = frame[column]
        first, last = values.first_valid_index(), values.last_valid_index()
        if first is None:
            continue
        skipped = values.loc[first:last]
        skipped = [str(period) for period in skipped[skipped.isna()].index]
        if skipped:
            shown = ", ".join(skipped[:SKIPPED_PERIODS_SHOWN]) + (
                f" and {len(skipped) - SKIPPED_PERIODS_SHOWN} more"
                if len(skipped) > SKIPPED_PERIODS_SHOWN
                else ""
            )
            gaps.setdefault(shown, []).append(
                " ".join(map(str, column)) if isinstance(column, tuple) else str(column)
            )

    if not gaps:
        return None

    return (
        "No value for "
        + "; ".join(
            f"{', '.join(columns)} ({shown})" if frame.shape[1] > 1 else shown
            for shown, columns in list(gaps.items())[:5]
        )
        + ": the source skipped them, so they are "
        "empty rows (the rows around them are not consecutive periods) and a change over "
        "them is empty too."
    )


def has_period_columns(dataframe: pd.DataFrame) -> bool:
    """Whether the periods are the columns (and not the rows), as with ratios."""
    return not _is_time_index(dataframe.index) and _is_time_index(dataframe.columns)


# The pandas frequency of a base window date by its length: 'YYYY', 'YYYY-MM', 'YYYY-MM-DD'.
BASE_DATE_FREQUENCIES = {4: "Y", 7: "M", 10: "D"}

# The columns a rebase note names before it counts the rest.
MAXIMUM_NAMED_COLUMNS = 10


def parse_base_window(text: str) -> tuple[pd.Period, pd.Period]:
    """
    The first and last day of a base window: 'YYYY', 'YYYYQn', 'YYYY-MM' or 'YYYY-MM-DD' for
    one year, quarter, month or day, 'START:END' for a range in those forms, or 'YYYY-YYYY' for
    a range of years. A second part of four digits is a year ('1340-1347'), one of two digits a
    month ('2020-03'), so the two never mix up.

    The days are daily periods rather than timestamps, which end in 1677 and cannot hold
    the medieval years of a long history.

    Args:
        text (str): The base window.

    Returns:
        tuple[pd.Period, pd.Period]: The first and the last day of the window.
    """
    text = str(text).strip().upper()
    year_range = re.fullmatch(r"(\d{4})-(\d{4})", text)
    if year_range:
        parts = list(year_range.groups())
    elif ":" in text:
        parts = [part.strip() for part in text.split(":")]
    else:
        parts = [text, text]

    usage = (
        f"rebase_to={text!r} is not a date or a range: use 'YYYY', 'YYYYQn' (a quarter), "
        "'YYYY-MM' or 'YYYY-MM-DD', a range 'START:END' in those forms (e.g. "
        "'2020-01:2020-06' or '2023Q4:2024Q1'), or "
        "'YYYY-YYYY' for a range of years (e.g. '1340-1347')."
    )
    if len(parts) != 2 or not all(  # noqa: PLR2004
        re.fullmatch(r"\d{4}(Q[1-4]|-\d{2}(-\d{2})?)?", part) for part in parts
    ):
        raise ValueError(usage)
    try:
        start, end = (
            pd.Period(
                part, freq="Q" if "Q" in part else BASE_DATE_FREQUENCIES[len(part)]
            ).asfreq("D", how=how)
            for part, how in zip(parts, ("start", "end"), strict=True)
        )
    except ValueError as exc:  # a month 13 or a day 32
        raise type(exc)(usage) from exc
    if start.ordinal > end.ordinal:  # both daily periods
        raise ValueError(
            f"rebase_to={text!r} ends before it starts; give the earlier date first."
        )

    return start, end


def _row_days(index: pd.Index) -> tuple[pd.PeriodIndex, pd.PeriodIndex]:
    """The first and last day of every row of a date or period index, as daily periods."""
    if isinstance(index, pd.PeriodIndex):
        return index.asfreq("D", how="start"), index.asfreq("D", how="end")
    if index.tz is not None:
        index = index.tz_localize(None)
    days = index.to_period("D")

    return days, days


def _name_columns(columns: list) -> str:
    """The column labels for a note, a tuple label joined by spaces, the rest counted."""
    names = [
        " ".join(map(str, column)) if isinstance(column, tuple) else str(column)
        for column in columns
    ]
    if len(names) > MAXIMUM_NAMED_COLUMNS:
        return (
            ", ".join(names[:MAXIMUM_NAMED_COLUMNS])
            + f" and {len(names) - MAXIMUM_NAMED_COLUMNS:,} more"
        )

    return ", ".join(names)


# The fields of a price history that are changes or their spread, which have no level to index.
CHANGE_FIELDS = frozenset(
    {"Return", "Excess Return", "Volatility", "Excess Volatility"}
)


def rebase_result(
    result: Any,
    window: tuple[pd.Period, pd.Period],
    text: str,
    show_columns: list[str] | None = None,
) -> tuple[Any, list[str]]:
    """
    Indexes every column of a time series to 100 at its average over a base window: each
    value divided by the column's mean over the rows of the window, times 100. A row
    belongs to the window when its date, or any day of its period (a year, a quarter),
    lies in it, so a yearly series rebased to '2020-03' takes the year 2020.

    A table with its periods as columns (a ratio per ticker and year) is turned around, so
    each row is indexed to its own base. A column without a value in the window, or with
    an average of zero there, has no base and becomes empty, which a note says; text
    columns are kept as they are. Anything without dates or periods as its rows or
    columns (a list, several tables, a row per ticker and date) is returned unchanged
    with a note, rather than indexed along a guessed direction.

    Args:
        result (Any): The answer of the indicator.
        window (tuple[pd.Period, pd.Period]): The first and last day of the base window,
            from parse_base_window.
        text (str): The base window as given, for the notes.
        show_columns (list[str] | None): The fields the answer keeps. The whole table is
            indexed (show_columns applies afterwards), but the notes only name the columns
            that stay in the answer. Defaults to None, which names every column.

    Returns:
        tuple[Any, list[str]]: The rebased result and the notes on it.

    Raises:
        ValueError: When no row falls in the window, saying how to widen the dates.
    """
    was_series = isinstance(result, pd.Series) and not isinstance(
        result.index, pd.MultiIndex
    )
    series_name = result.name if was_series else None
    if was_series:
        result = result.to_frame()
    if not isinstance(result, pd.DataFrame) or (
        not result.empty
        and not (
            isinstance(result.index, pd.DatetimeIndex | pd.PeriodIndex)
            or (
                has_period_columns(result)
                and isinstance(result.columns, pd.DatetimeIndex | pd.PeriodIndex)
            )
        )
    ):
        return result, [
            f"rebase_to={text!r} was ignored: the answer has no single row (or column) of "
            "dates or periods per value to index to."
        ]
    if result.empty:
        return result, []

    transposed = not isinstance(result.index, pd.DatetimeIndex | pd.PeriodIndex)
    table = result.T.copy() if transposed else result.copy()
    first_days, last_days = _row_days(table.index)
    start, end = window
    in_window = (first_days <= end) & (last_days >= start)
    if not in_window.any():
        first, last = table.index.min(), table.index.max()
        if last_days.max() < start:
            hint = f"the answer ends at {last}; set end_date on or after {start} to include it."
        elif first_days.min() > end:
            hint = (
                f"the answer starts at {first}; set start_date on or before {start} to "
                "include it (where the data goes back that far)."
            )
        else:
            hint = (
                f"the answer runs from {first} to {last} without a row in between; choose a "
                "window that holds at least one of its periods."
            )
        raise ValueError(
            f"rebase_to={text!r} ({start} to {end}) matches no row of the answer: {hint}"
        )

    changes = [
        any(
            level in CHANGE_FIELDS
            for level in (label if isinstance(label, tuple) else (label,))
        )
        for label in table.columns
    ]
    numeric = [
        position
        for position in range(table.shape[1])
        if pd.api.types.is_numeric_dtype(table.iloc[:, position])
        and not pd.api.types.is_bool_dtype(table.iloc[:, position])
        and not changes[position]
    ]
    values = table.iloc[:, numeric].astype(float)
    base = values[in_window].mean()
    missing = base.isna()
    # A negative base would flip the sign of every value and a zero one has no ratio, so
    # neither is indexed.
    not_positive = base <= 0
    rebased = values / base.where(~missing & ~not_positive) * 100
    for column, position in enumerate(numeric):
        table.isetitem(position, rebased.iloc[:, column])

    periods = int(in_window.sum())
    notes = [
        f"Every {'row' if transposed else 'column'} is indexed to 100 = its average over "
        f"{start} to {end} ({periods} {'period' if periods == 1 else 'periods'}), "
        "rebase_to=" + repr(text) + "."
    ]
    labels = list(values.columns)
    # A column show_columns leaves out is not in the answer, so the notes don't name it.
    if show_columns is not None:
        kept = pd.Series(
            [shows_column(label, show_columns) for label in labels],
            index=missing.index,
        )
        missing = missing & kept
        not_positive = not_positive & kept
    if missing.any():
        notes.append(
            f"{_name_columns([labels[i] for i in range(len(labels)) if missing.iloc[i]])} "
            f"{'has' if missing.sum() == 1 else 'have'} no value in the base window of "
            f"rebase_to={text!r}, so {'it is' if missing.sum() == 1 else 'they are'} empty."
        )
    if not_positive.any():
        one = not_positive.sum() == 1
        notes.append(
            f"{_name_columns([labels[i] for i in range(len(labels)) if not_positive.iloc[i]])} "
            f"{'has' if one else 'have'} an average over the base window of "
            f"rebase_to={text!r} that is not positive, so {'it' if one else 'they'} can't be "
            f"indexed to 100 and {'is' if one else 'are'} empty."
        )
    unindexed = [
        table.columns[position]
        for position in range(table.shape[1])
        if changes[position]
        and (
            show_columns is None or shows_column(table.columns[position], show_columns)
        )
    ]
    if unindexed:
        notes.append(
            f"{_name_columns(unindexed)} {'is' if len(unindexed) == 1 else 'are'} kept as "
            "calculated: a return or its volatility has no level to index."
        )
    text_columns = [
        table.columns[position]
        for position in range(table.shape[1])
        if position not in numeric and not changes[position]
    ]
    if text_columns:
        notes.append(
            f"{_name_columns(text_columns)} {'is' if len(text_columns) == 1 else 'are'} "
            "not numeric and kept as published."
        )

    table = table.T if transposed else table
    if was_series:
        return table.iloc[:, 0].rename(series_name), notes

    return table, notes


def _fit_to_size(
    dataframe: pd.DataFrame, max_characters: int
) -> tuple[list[dict], str | None]:
    """
    Cuts a table until its records fit the size a response may have: the most recent rows
    of a time series, of every ticker of rows of a ticker and a date (the first rows
    otherwise), then long texts to their first characters, and the first columns when even
    a few rows are too wide.

    Args:
        dataframe (pd.DataFrame): The table.
        max_characters (int): The size the records may have as JSON.

    Returns:
        tuple[list[dict], str | None]: The records, and a note on what was cut, if anything.
    """
    rows, columns = dataframe.shape
    # Rows of a ticker and a date (the ratings of several tickers) keep the most recent rows
    # of every ticker: the last rows of the table would be the last ticker's only.
    from_end = _is_time_index(dataframe.index)
    per_ticker = not from_end and _is_dated_per_ticker(dataframe.index)
    tickers = dataframe.index.get_level_values(0).nunique() if per_ticker else 1
    # Periods as columns (a ratio per ticker and year) keep their most recent ones.
    latest_columns = has_period_columns(dataframe)
    # A value takes a few characters at the least, so rows and columns beyond what could
    # fit are cut before the records are built: for a table of millions of rows the
    # records alone would take more memory than the server has.
    kept_columns = min(columns, max(1, max_characters // MINIMUM_VALUE_CHARACTERS))
    kept_rows = min(
        rows,
        max(
            MINIMUM_ROWS,
            max_characters // (MINIMUM_VALUE_CHARACTERS * (kept_columns + 1)),
        ),
    )
    text_characters: int | None = None

    def cut(part: pd.DataFrame) -> pd.DataFrame:
        if per_ticker and kept_rows < rows:
            part = part.groupby(level=0, sort=False).tail(max(1, kept_rows // tickers))
        else:
            part = part.iloc[-kept_rows:] if from_end else part.iloc[:kept_rows]

        return (
            part.iloc[:, -kept_columns:]
            if latest_columns
            else part.iloc[:, :kept_columns]
        )

    records = _df_to_records(cut(dataframe))
    size = len(json.dumps(records, default=str))

    if size <= max_characters and (kept_rows, kept_columns) == (rows, columns):
        return records, None

    def longest_text(part: pd.DataFrame) -> int:
        texts = part.select_dtypes(include=["object", "string"])

        return (
            int(
                texts.map(lambda value: len(value) if isinstance(value, str) else 0)
                .max()
                .max()
            )
            if not texts.empty
            else 0
        )  # noqa: E501

    while size > max_characters and (kept_rows > MINIMUM_ROWS or kept_columns > 1):
        if kept_rows > MINIMUM_ROWS:
            # Proportionally fewer rows, with a margin, and at least halving the excess.
            kept_rows = max(
                MINIMUM_ROWS,
                min(kept_rows // 2 + 1, int(kept_rows * max_characters / size * 0.9)),
            )
        elif (
            longest := text_characters or longest_text(dataframe)
        ) > MINIMUM_TEXT_CHARACTERS:
            text_characters = max(
                MINIMUM_TEXT_CHARACTERS,
                min(longest // 2 + 1, int(longest * max_characters / size * 0.9)),
            )
        else:
            kept_columns = max(1, kept_columns // 2)

        part = cut(dataframe)

        if text_characters is not None:
            part = part.map(
                lambda value: (
                    value[:text_characters] + "..."
                    if isinstance(value, str) and len(value) > text_characters
                    else value
                )
            )

        records = _df_to_records(part)
        size = len(json.dumps(records, default=str))

    if per_ticker and kept_rows < rows:
        shown = (
            f"the last {max(1, kept_rows // tickers):,} rows of each "
            f"{_describe_level(dataframe.index.get_level_values(0).unique())} "
            f"({len(records):,} of {rows:,} rows)"
        )
    else:
        shown = (
            f"the {'last' if from_end else 'first'} {kept_rows:,} of {rows:,} rows"
            if kept_rows < rows
            else "every row"
        )

    if text_characters is not None:
        shown += f", texts shortened to their first {text_characters:,} characters"

    if kept_columns < columns:
        shown += (
            f" and the {'last' if latest_columns else 'first'} {kept_columns:,} of "
            f"{columns:,} {'periods' if latest_columns else 'columns'}"
        )

    return (
        records,
        f"The answer was too large and was cut: it shows {shown}. {NARROWING_HINT}",
    )


# The most filled dates a note names per ticker.
MAXIMUM_FILLED_DATES = 5


def _bar_grid(index: pd.PeriodIndex, traded: np.ndarray) -> tuple[int, set[int]]:
    """
    The grid of a ticker's intraday bars: their length, the most common step between the
    bars it traded, and the minutes within that length they start at. New York's hourly
    bars start at 30 minutes past the hour in UTC and those of Amsterdam, a coin or a
    currency at the full hour, so in a table of both each is empty on the other's rows.

    Args:
        index (pd.PeriodIndex): The minutes of the table's rows.
        traded (np.ndarray): Whether the ticker traded a bar starting on each row.

    Returns:
        tuple[int, set[int]]: The bar length in minutes and the minutes (counted from midnight,
        modulo that length) its bars start at, or (0, set()) with fewer than two bars.
    """
    minutes = index[traded].hour * 60 + index[traded].minute
    steps = np.diff(
        (index[traded].start_time - pd.Timestamp(0)) // pd.Timedelta(minutes=1)
    )

    if len(steps) == 0 or (steps <= 0).all():
        return 0, set()

    length = int(pd.Series(steps[steps > 0]).mode().iloc[0])

    return length, {int(minute) % length for minute in minutes}


def _bar_start_text(length: int, offsets: set[int]) -> str:
    """The start times of a grid of bars in words, as minutes past the hour (":00") for
    bars of up to an hour and as times of the day ("01:00, 05:00") for longer ones."""
    if length <= 60 and 60 % length == 0:  # noqa: PLR2004
        starts = sorted(
            {minute for offset in offsets for minute in range(offset, 60, length)}
        )
        return (
            "at " + ", ".join(f":{minute:02d}" for minute in starts) + " past the hour"
        )

    starts = sorted(
        {minute for offset in offsets for minute in range(offset, 1440, length)}
    )
    return (
        "at "
        + ", ".join(f"{minute // 60:02d}:{minute % 60:02d}" for minute in starts)
        + " UTC"
    )


def shows_column(label: Any, show_columns: list[str] | None) -> bool:
    """
    Whether a column stays in the answer with show_columns, which keeps a column when any
    level of its label is one of the names, in any casing.

    Args:
        label (Any): The column label, a tuple for (column, ticker) columns.
        show_columns (list[str] | None): The names to keep, or None for every column.

    Returns:
        bool: True when the column stays in the answer.
    """
    if show_columns is None:
        return True

    wanted = {str(name).lower() for name in show_columns}

    return any(
        str(level).lower() in wanted
        for level in (label if isinstance(label, tuple) else (label,))
    )


def is_price_table(result: Any) -> bool:
    """
    Whether a result is a table of daily prices with (column, ticker) columns, which can
    carry a ticker's last close over the days only another ticker traded.

    Args:
        result (Any): The answer of a tool call.

    Returns:
        bool: True for prices with Close, Volume and Return columns per ticker.
    """
    return (
        isinstance(result, pd.DataFrame)
        and result.columns.nlevels == 2  # noqa: PLR2004
        and {"Close", "Volume", "Return"} <= set(result.columns.get_level_values(0))
    )


def filled_day_notes(
    result: Any,
    show_columns: list[str] | None = None,
    transform: str | list[str] | None = None,
) -> list[str]:
    """
    Names the rows a ticker has no price of its own on in prices that carry its last price
    over them (fill_nan): in daily prices the days it did not trade, such as an exchange
    holiday; in intraday bars the times outside its exchange's trading hours, and the times
    its bars do not start at, as the bars of another exchange, a coin or a currency start
    at other minutes. Such a row repeats the last close with a Volume of 0 and no Return,
    which reads as a flat bar on a chart.

    Args:
        result (Any): The answer of a tool call, prices with (column, ticker) columns, before
            any transform.
        show_columns (list[str] | None): The fields the answer keeps: a ticker none of whose
            columns stays in the answer is not named. Defaults to None, which names every ticker.
        transform (str | list[str] | None): The transform the answer's values went through,
            named in the notes as it ran over the repeated closes as they are. Defaults to None.

    Returns:
        list[str]: A note per ticker with filled rows, empty for any other answer.
    """
    if not is_price_table(result):
        return []

    notes = []
    # Rows of periods shorter than a day are intraday bars, labelled by the minute each starts.
    intraday = (
        isinstance(result.index, pd.PeriodIndex)
        and len(result.index) > 0
        and (result.index[0] + 1).start_time - result.index[0].start_time
        < pd.Timedelta(days=1)
    )
    reason = (
        "outside the trading hours of its exchange"
        if intraday
        else "a holiday on its exchange"
    )
    # The steps of a transform run over the table as it is, repeated closes included, which
    # the transformed values no longer show.
    effect = (
        "those rows repeat the last close with a Volume of 0 and no Return, "
        + (
            f"and transform={transform!r} ran over them as they are"
            if transform
            else "so they do not count in returns or volatility"
        )
        + ". fill_nan=false leaves them empty."
    )

    for ticker in result["Close"].columns:
        if not any(
            shows_column(label, show_columns)
            for label in result.columns
            if label[1] == ticker
        ):
            continue
        close = result["Close"][ticker]
        filled = (
            close.notna()
            & close.eq(close.shift())
            & result["Volume"][ticker].eq(0)
            & result["Return"][ticker].isna()
        ).to_numpy()

        # A row between bars of the ticker's own grid falls outside its trading hours; a row
        # off that grid is a time no bar of it starts at, whether or not it was trading then.
        off_grid = np.zeros(len(filled), dtype=bool)
        if intraday and filled.any():
            length, offsets = _bar_grid(
                result.index, (close.notna().to_numpy() & ~filled)
            )
            if length:
                row_minutes = result.index.hour * 60 + result.index.minute
                off_grid = filled & ~np.isin(
                    np.asarray(row_minutes) % length, list(offsets)
                )

                if off_grid.any():
                    notes.append(
                        f"{ticker} has no bar starting at {off_grid.sum()} of the times in this "
                        f"table, as its bars start {_bar_start_text(length, offsets)} and those "
                        f"of another ticker or the benchmark at other minutes: {effect}"
                    )

        dates = [str(date) for date in result.index[filled & ~off_grid]]

        if dates:
            shown = ", ".join(dates[:MAXIMUM_FILLED_DATES])
            more = (
                f" and {len(dates) - MAXIMUM_FILLED_DATES} more"
                if len(dates) > MAXIMUM_FILLED_DATES
                else ""
            )
            notes.append(
                f"{ticker} did not trade on {shown}{more} ({reason}, "
                f"while another ticker or the benchmark traded): {effect}"
            )

    return notes


def _columnar(records: list[dict]) -> dict[str, list]:
    """A table as its column names once and a list of values per row, rather than records
    that repeat every column name on every row, which about halves an answer.

    Args:
        records (list[dict]): The table as records.

    Returns:
        dict[str, list]: The ``columns`` and the ``rows``, each row's values in the order of
            the columns.
    """
    columns = list(dict.fromkeys(key for record in records for key in record))

    return {
        "columns": columns,
        "rows": [[record.get(column) for column in columns] for record in records],
    }


def _dumps(payload: Any) -> str:
    """The answer as JSON without the spaces after separators."""
    return json.dumps(payload, default=str, separators=(",", ":"))


def format_result(
    dataset: dict | pd.Series | pd.DataFrame | int | float | str | None,
    notes: list[str] | None = None,
    reason: str | None = None,
    max_characters: int | None = None,
    sources: list[str] | None = None,
    outcome: list[str] | None = None,
    empty_is_answer: bool = False,
) -> str:
    """Format a Finance Toolkit result as a compact JSON string for LLM consumption.

    Args:
        dataset: The value returned by a controller ``get_*`` method.
        notes: Optional list of strings describing data transformations applied
            (e.g. currency conversion, fiscal-year relabelling). When provided
            they are included under a ``"_notes"`` key in the top-level object.
        reason: Optional explanation of why there is no data, such as a missing API
            key or an unreachable source, included under a ``"reason"`` key when the
            dataset turns out to be empty.
        max_characters: Optional size a response may have. A larger table is cut to the
            most recent rows (or the first columns) with a note on how to narrow it.
        sources: Optional sources of the answer, included under a ``"_sources"`` key: the
            Finance Toolkit for figures it calculated, else the publishers of the data, such as
            FinancialModelingPrep or the Bank for International Settlements.
        outcome: Optional list the kind of answer is appended to, for the usage statistics:
            "empty" for an answer without data, "cut" for one cut to max_characters and
            "data" for any other.
        empty_is_answer: Whether a note explains an empty table as the answer itself (no
            bubble episode in the range), so a table with columns and no rows is answered
            as such rather than as missing data. Defaults to False.

    Returns:
        A JSON string.  DataFrames become ``{"columns": [...], "rows": [[...], ...]}``
        (the ``_notes`` and ``_sources`` next to them); dicts of DataFrames become JSON
        objects keyed by the original dict keys, a table of columns and rows each;
        scalars become ``{"value": <scalar>}``; missing data becomes
        ``{"error": "No data available."}``.
    """

    def _answered(state: str, text: str) -> str:
        if outcome is not None:
            outcome.append(state)
        return text

    def _inject(payload: Any) -> Any:
        """Wrap payload in a dict with ``_notes`` and ``_sources`` when present."""
        extras = {
            key: value
            for key, value in (("_notes", notes), ("_sources", sources))
            if value
        }
        if not extras:
            return payload
        if isinstance(payload, list):
            return {"data": payload, **extras}
        # A table's columns and rows sit next to the notes and sources.
        if isinstance(payload, dict):
            payload.update(extras)
            return payload
        return payload

    if dataset is None:
        return _answered("empty", _no_data(reason, notes, sources))

    if isinstance(dataset, pd.Series):
        dataset = dataset.to_frame()

    if isinstance(dataset, pd.DataFrame):
        if empty_is_answer and dataset.empty and len(dataset.columns):
            return _answered(
                "data",
                _dumps(
                    _inject(
                        {
                            "columns": [
                                str(name)
                                for name in [*dataset.index.names, *dataset.columns]
                                if name is not None
                            ],
                            "rows": [],
                        }
                    )
                ),
            )
        if dataset.empty or not int(dataset.notna().to_numpy().sum()):
            return _answered("empty", _no_data(reason, notes, sources))
        # The size a response may have is that of the table as records, so a cut keeps
        # the same rows whatever form the answer is sent in.
        if max_characters:
            records, cut_note = _fit_to_size(dataset, max_characters)
            if cut_note:
                notes = [*(notes or []), cut_note]
            return _answered(
                "cut" if cut_note else "data", _dumps(_inject(_columnar(records)))
            )
        return _answered("data", _dumps(_inject(_columnar(_df_to_records(dataset)))))

    if isinstance(dataset, dict):
        out: dict[str, Any] = {}
        tables = [
            value for value in dataset.values() if isinstance(value, pd.DataFrame)
        ]
        state = "data"
        for key, value in dataset.items():
            if isinstance(value, pd.DataFrame):
                if not value.empty and int(value.notna().to_numpy().sum()):
                    if max_characters:
                        # The tables share the size a response may have.
                        records, cut_note = _fit_to_size(
                            value, max_characters // max(1, len(tables))
                        )
                        out[str(key)] = _columnar(records)
                        if cut_note:
                            notes = [*(notes or []), f"{key}: {cut_note}"]
                            state = "cut"
                    else:
                        out[str(key)] = _columnar(_df_to_records(value))
                else:
                    out[str(key)] = []
            else:
                out[str(key)] = _clean(value)
        # Tables only, none of them with a value: a model whose every part is empty.
        if tables and len(tables) == len(dataset) and not any(out.values()):
            state = "empty"
        return _answered(state, _dumps(_inject(out)))

    if isinstance(dataset, int | float | str):
        return _answered("data", _dumps(_inject({"value": _clean(dataset)})))

    # A plain list of values, such as the expiration dates of an option chain.
    if isinstance(dataset, list | tuple):
        if not dataset:
            return _answered("empty", _no_data(reason, notes, sources))
        values = [_clean(value) for value in dataset]
        state = "data"
        # A list has no rows to cut by date, so it keeps its first values that fit.
        if max_characters and len(json.dumps(values, default=str)) > max_characters:
            kept = len(values)
            while (
                kept > 1
                and len(json.dumps(values[:kept], default=str)) > max_characters
            ):
                kept //= 2
            notes = [
                *(notes or []),
                f"The answer was cut to its first {kept} of {len(values)} values to fit the "
                "response size; use limit to choose which values are returned.",
            ]
            values = values[:kept]
            state = "cut"
        return _answered(state, _dumps(_inject(values)))

    logger.warning("Unexpected result type: %s. Returning raw string.", type(dataset))
    return _answered("data", _dumps(_inject({"value": str(dataset)})))
