"""Models Helpers Module"""

__docformat__ = "google"


from collections.abc import Callable

import numpy as np
import pandas as pd

from financetoolkit.utilities.error_model import InvalidArgumentError
from financetoolkit.utilities.logger_model import get_logger

logger = get_logger()

# Below this spread between the discount rate and the growth rate kept forever, the terminal
# value 1 / (r - g) is so sensitive that a change of either rate by a tenth of a percentage
# point moves the value by about 5%: (1 / (r - g - 0.001)) / (1 / (r - g)) - 1 >= 5% for
# r - g <= 2%. Such values are kept but flagged.
NARROW_SPREAD = 0.02

# The industries of the company profile (FinancialModelingPrep's, and Yahoo Finance's names
# where they differ) whose business is lending, insuring or dealing in securities: their
# liabilities are their business, so the distress and accounting scores estimated on
# non-financial companies say little about them. Payment networks, exchanges, data
# providers, asset managers and insurance brokers run an operating business and stay out.
FINANCIAL_INDUSTRIES = frozenset(
    {
        "Banks",
        "Banks - Diversified",
        "Banks - Regional",
        "Insurance - Diversified",
        "Insurance - Life",
        "Insurance - Property & Casualty",
        "Insurance - Reinsurance",
        "Insurance - Specialty",
        "Financial - Capital Markets",
        "Investment - Banking & Investment Services",
        "Financial - Mortgages",
        "REIT - Mortgage",
        "Capital Markets",
        "Mortgage Finance",
    }
)


PERIOD_TRANSLATION: dict[str, str] = {
    "weekly": "W",
    "monthly": "M",
    "quarterly": "Q",
    "yearly": "Y",
}


def determine_within_historical_data(
    period: str, daily_historical_data: pd.DataFrame
) -> pd.DataFrame:
    """
    Nests the daily historical data under the week, month, quarter or year it falls in, the
    "within period" data the models estimate a beta per period from.

    Args:
        period (str): The period. Options are: "weekly", "monthly", "quarterly", "yearly".
        daily_historical_data (pd.DataFrame): The daily historical data, with a PeriodIndex.

    Raises:
        KeyError: If the period is not weekly, monthly, quarterly or yearly.

    Returns:
        pd.DataFrame: The daily data with the period and the day as the index levels.
    """
    symbol = PERIOD_TRANSLATION[period]
    dates = pd.DatetimeIndex(daily_historical_data.to_timestamp().index)

    period_data = daily_historical_data.copy()
    period_data.index = pd.MultiIndex.from_arrays(
        [dates.to_period(symbol), dates.to_period("D")]
    )

    return period_data


def rates_per_ticker(
    value: float | list | dict[str, float] | None,
    tickers: list[str],
    name: str,
    default: Callable[[], pd.Series] | None = None,
) -> dict[str, float]:
    """
    A rate per ticker from what a valuation method is given: one number for every ticker, a
    list in the order of the tickers or a dictionary by ticker.

    Where no rate is given (None, or a ticker missing from the dictionary), the rate comes
    from `default`, which returns the company's own rate per ticker; it is only called when
    needed, since it may load data.

    Args:
        value (float | list | dict[str, float] | None): The rate(s) given.
        tickers (list[str]): The tickers, in order.
        name (str): The name of the rate, for the error messages.
        default (Callable[[], pd.Series] | None, optional): Returns the rate per ticker for
            the tickers without a given rate. Defaults to None, which requires every rate
            to be given.

    Raises:
        ValueError: If a list does not have a rate for every ticker, or a rate is missing
            while there is no default.

    Returns:
        dict[str, float]: The rate per ticker (NaN where the default has no value).
    """
    given = _given_rates(value, tickers, name, default is not None)
    missing = [ticker for ticker, rate in given.items() if rate is None]
    calculated = default().reindex(tickers) if missing and default else pd.Series()

    return {
        ticker: float(calculated[ticker]) if rate is None else float(rate)
        for ticker, rate in given.items()
    }


def rates_per_period(
    value: float | list | dict[str, float] | None,
    tickers: list[str],
    periods: pd.Index,
    name: str,
    default: Callable[[], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    A rate per ticker and period, for valuations that value every period.

    A given rate (one number, a list in the order of the tickers or a dictionary by ticker)
    is the same in every period, while the `default` gives each period the company's own
    rate of that period, so that no period is valued with a rate that was only known later.

    Args:
        value (float | list | dict[str, float] | None): The rate(s) given.
        tickers (list[str]): The tickers, in order.
        periods (pd.Index): The periods.
        name (str): The name of the rate, for the error messages.
        default (Callable[[], pd.DataFrame] | None, optional): Returns the rate per ticker
            (rows) and period (columns) for the tickers without a given rate. Defaults to
            None, which requires every rate to be given.

    Raises:
        ValueError: If a list does not have a rate for every ticker, or a rate is missing
            while there is no default.

    Returns:
        pd.DataFrame: The rate per ticker (rows) and period (columns), NaN where the default
        has no value.
    """
    given = _given_rates(value, tickers, name, default is not None)
    missing = [ticker for ticker, rate in given.items() if rate is None]
    calculated = (
        default().reindex(index=tickers, columns=periods)
        if missing and default
        else pd.DataFrame(index=tickers, columns=periods, dtype=float)
    )

    return pd.DataFrame(
        [
            (
                calculated.loc[ticker].to_numpy(dtype=float)
                if rate is None
                else [float(rate)] * len(periods)
            )
            for ticker, rate in given.items()
        ],
        index=tickers,
        columns=periods,
    )


def _given_rates(
    value: float | list | dict[str, float] | None,
    tickers: list[str],
    name: str,
    has_default: bool,
) -> dict[str, float | None]:
    """The rate given per ticker, None where it is not given."""
    if isinstance(value, list):
        if len(value) != len(tickers):
            raise InvalidArgumentError(
                f"The {name} list must have a value for each of the {len(tickers)} tickers."
            )
        return dict(zip(tickers, value, strict=True))

    given = (
        {ticker: value.get(ticker) for ticker in tickers}
        if isinstance(value, dict)
        else dict.fromkeys(tickers, value)
    )
    missing = [ticker for ticker, rate in given.items() if rate is None]

    if missing and not has_default:
        raise InvalidArgumentError(
            f"No {name} given for: {', '.join(missing)}. Please pass a {name} for every ticker."
        )

    return given


def exceeds_growth_per_period(
    rates: pd.DataFrame, growth: pd.DataFrame, rate_name: str = "discount rate"
) -> pd.DataFrame:
    """
    Per ticker (rows) and period (columns), whether the discount rate exceeds the growth
    rate kept forever, as `exceeds_growth` checks for one rate.

    The periods where it doesn't are logged per ticker and left out (NaN), so the other
    periods are still valued. Periods where the rate exceeds the growth by less than
    `NARROW_SPREAD` are valued and logged, as their values are very sensitive to both rates.

    Args:
        rates (pd.DataFrame): The discount rate per ticker and period.
        growth (pd.DataFrame): The growth rate kept forever, on the same ticker and periods.
        rate_name (str, optional): The name of the discount rate, for the log. Defaults to
            "discount rate".

    Returns:
        pd.DataFrame: True where the rate exceeds the growth or either is NaN, False otherwise.
    """
    exceeds = rates.isna() | growth.isna() | (rates > growth)

    for ticker in exceeds.index[~exceeds.all(axis=1)]:
        left_out = exceeds.columns[~exceeds.loc[ticker]]
        logger.warning(
            "%s is left out in %d period(s) (%s): its %s does not exceed the growth rate it "
            "keeps forever there, so its value is infinite. Pass a higher rate or a lower "
            "growth rate.",
            ticker,
            len(left_out),
            ", ".join(str(period) for period in left_out),
            rate_name,
        )

    # The tolerance keeps a spread of exactly 2 points (0.06 - 0.04) from warning on rounding.
    narrow = (rates - growth < NARROW_SPREAD - 1e-12) & (rates > growth)

    for ticker in narrow.index[narrow.any(axis=1)]:
        flagged = narrow.columns[narrow.loc[ticker]]
        logger.warning(
            "%s's %s lies less than %.0f percentage points above the growth rate it keeps "
            "forever in %d period(s) (%s), so its value is very sensitive to both rates: a "
            "tenth of a percentage point moves it by about 5%%.",
            ticker,
            rate_name,
            NARROW_SPREAD * 100,
            len(flagged),
            ", ".join(str(period) for period in flagged),
        )

    return exceeds


def trailing_within_periods(
    within: pd.DataFrame | pd.Series, trailing: int
) -> pd.DataFrame | pd.Series:
    """
    The "within period" data (period, day) with every period holding the days of the
    `trailing` periods that end with it.

    A statistic per period, such as a beta, covers that trailing span: with four trailing
    quarters, a year of days.

    Args:
        within (pd.DataFrame | pd.Series): Data with the period and the day as index levels.
        trailing (int): The number of periods each period covers.

    Returns:
        pd.DataFrame | pd.Series: The same data, with each period's rows covering the trailing
        periods (calendar periods, so a gap in the data is not filled from earlier periods).
    """
    if within.empty:
        return within

    period_level = within.index.get_level_values(0)
    return pd.concat(
        {
            period: within[
                (period_level > period - trailing) & (period_level <= period)
            ].droplevel(0)
            for period in period_level.unique()
        }
    )


def exceeds_growth(
    ticker: str, rate: float, growth: float, rate_name: str = "discount rate"
) -> bool:
    """
    Whether a ticker's discount rate exceeds the growth rate it keeps forever, which the
    terminal value of a perpetuity needs to be finite.

    A ticker where it doesn't is logged and left out, so the other tickers are still valued.
    A rate that exceeds the growth by less than `NARROW_SPREAD` is accepted with a warning, as
    the value is then very sensitive to both rates.

    Args:
        ticker (str): The ticker, for the log.
        rate (float): The discount rate.
        growth (float): The growth rate it keeps forever.
        rate_name (str, optional): The name of the discount rate, for the log. Defaults to
            "discount rate".

    Returns:
        bool: True when the rate exceeds the growth or either is NaN (the valuation is then
        NaN by itself), False otherwise.
    """
    if pd.isna(rate) or pd.isna(growth):
        return True

    if rate > growth:
        if rate - growth < NARROW_SPREAD - 1e-12:
            logger.warning(
                "%s's %s (%.4f) lies less than %.0f percentage points above the growth rate "
                "it keeps forever (%.4f), so its value is very sensitive to both rates: a "
                "tenth of a percentage point moves it by about 5%%.",
                ticker,
                rate_name,
                rate,
                NARROW_SPREAD * 100,
                growth,
            )
        return True

    logger.warning(
        "%s is left out: its %s (%.4f) does not exceed the growth rate it keeps forever "
        "(%.4f), so its value is infinite. Pass a higher rate or a lower growth rate.",
        ticker,
        rate_name,
        rate,
        growth,
    )
    return False


def values_on_or_before(
    daily: pd.DataFrame, dates: pd.DataFrame, tolerance: int = 10
) -> pd.DataFrame:
    """
    The last value of each ticker on or before a date per ticker and period.

    It is taken from the ticker's own history, so that a day without a value (a holiday on
    its exchange) uses the value before it.

    Args:
        daily (pd.DataFrame): The daily values with a DatetimeIndex and the tickers as
            columns. Observations may be in any order.
        dates (pd.DataFrame): The dates per ticker (rows) and period (columns).
        tolerance (int, optional): The number of days a value may lie before the date; an
            older value (the ticker had stopped trading, or had not started) is NaN.
            Defaults to 10.

    Returns:
        pd.DataFrame: The values per ticker (rows) and period (columns).
    """
    values = pd.DataFrame(float("nan"), index=dates.index, columns=dates.columns)

    for ticker in dates.index:
        if ticker not in daily.columns:
            continue
        series = daily[ticker].dropna()
        if series.empty:
            continue
        if not series.index.is_monotonic_increasing:
            series = series.sort_index(kind="stable")
        ticker_dates = pd.DatetimeIndex(dates.loc[ticker])
        positions = series.index.searchsorted(ticker_dates, side="right") - 1
        found = positions >= 0
        observed = series.index[positions.clip(min=0)]
        recent = found & ((ticker_dates - observed).days <= tolerance)
        values.loc[ticker] = np.where(
            recent, series.to_numpy()[positions.clip(min=0)], np.nan
        )

    return values


def least_squares_coefficients(
    dependent: np.ndarray, regressors: np.ndarray, min_observations: int
) -> np.ndarray:
    """
    The ordinary least squares coefficients of a regression of `dependent` on the columns of
    `regressors`, over the rows where every value is finite.

    The regressors are used as given; a column of ones adds an intercept. The columns are
    scaled to unit length before solving and the coefficients scaled back afterwards.
    Regressors of very different magnitudes, such as one over the total assets of a company
    reporting in Indonesian rupiah (around 1e-15) next to ratios around 1, would otherwise
    fall below the singular value cut-off of the solver and be treated as collinear.

    Referenced against:
    - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

    Args:
        dependent (np.ndarray): The dependent variable, one value per observation.
        regressors (np.ndarray): The regressors, observations (rows) by regressors (columns).
        min_observations (int): The fewest complete observations to estimate on.

    Returns:
        np.ndarray: One coefficient per regressor, all NaN when fewer than `min_observations`
        observations are complete, a regressor is zero in all of them, or the regressors are
        collinear in them (no unique fit).
    """
    complete = np.isfinite(dependent) & np.isfinite(regressors).all(axis=1)
    coefficients = np.full(regressors.shape[1], np.nan)
    if complete.sum() < max(min_observations, regressors.shape[1]):
        return coefficients
    norms = np.linalg.norm(regressors[complete], axis=0)
    if not (norms > 0).all():
        return coefficients
    scaled_fit, _, rank, _ = np.linalg.lstsq(
        regressors[complete] / norms, dependent[complete], rcond=None
    )
    return scaled_fit / norms if rank == regressors.shape[1] else coefficients


def apply_elementwise(
    function: Callable[..., float],
    *inputs: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Applies a function of floats to every element of aligned inputs, such as a rate solved
    numerically per ticker and period.

    The first input that is a Series or DataFrame sets the index (and columns) of the result;
    the others must have its shape or be single numbers.

    Args:
        function (Callable[..., float]): The function, taking one float per input.
        *inputs (pd.Series | pd.DataFrame | float): The inputs, in the order the function
            takes them.

    Returns:
        pd.Series | pd.DataFrame | float: The function's value per element, in the shape of the
        first Series or DataFrame, or a float when every input is a number.
    """
    reference = next(
        (value for value in inputs if isinstance(value, pd.Series | pd.DataFrame)),
        None,
    )
    arrays = [
        (
            value.reindex_like(reference).to_numpy(dtype=float)
            if isinstance(value, pd.Series | pd.DataFrame)
            else np.asarray(value, dtype=float)
        )
        for value in inputs
    ]
    result = np.vectorize(function, otypes=[float])(*arrays)

    if reference is None:
        return float(result)
    if isinstance(reference, pd.DataFrame):
        return pd.DataFrame(result, index=reference.index, columns=reference.columns)
    return pd.Series(result, index=reference.index, name=reference.name)


def broadcast_scalar(
    value: float, reference: pd.Series | pd.DataFrame
) -> pd.Series | pd.DataFrame:
    """
    Repeat a single value over the labels of a Series or DataFrame.

    Args:
        value (float): The value to repeat.
        reference (pd.Series | pd.DataFrame): The object whose labels the result takes.

    Returns:
        pd.Series | pd.DataFrame: The value on every label of `reference`.
    """
    if isinstance(reference, pd.DataFrame):
        return pd.DataFrame(value, index=reference.index, columns=reference.columns)
    return pd.Series(value, index=reference.index)


def align_inputs(*values) -> list:
    """
    Give every input of a model the companies and periods of the first DataFrame among them, so
    a constant, a value per company and a value per period all combine with it.

    Arithmetic matches a Series with the columns of a DataFrame, so a value per company next to
    a company by period DataFrame would otherwise find no label in common and give only NaN.

    Args:
        *values (float | pd.Series | pd.DataFrame | None): The inputs, with the companies in the
            rows and the periods in the columns of a DataFrame.

    Returns:
        list: The inputs in the same order: DataFrames and None as they are, the others as a
        DataFrame. Without a DataFrame the constants take the labels of the first Series, and
        without any labels nothing changes.
    """
    labelled = [
        value for value in values if isinstance(value, pd.Series | pd.DataFrame)
    ]
    if not labelled:
        return list(values)
    reference = next(
        (value for value in labelled if isinstance(value, pd.DataFrame)), labelled[0]
    )

    def align(value):
        if value is not None and np.isscalar(value):
            return broadcast_scalar(value, reference)
        if isinstance(value, pd.Series) and isinstance(reference, pd.DataFrame):
            per_company = value.index.isin(reference.index).any()
            return broadcast_scalar(1.0, reference).mul(
                value, axis="index" if per_company else "columns"
            )
        return value

    return [align(value) for value in values]
