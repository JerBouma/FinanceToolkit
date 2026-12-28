"""Historical Module"""

__docformat__ = "google"

import contextlib
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from financetoolkit import fmp_model, helpers, yfinance_model
from financetoolkit.cache import frame_model, policy_model
from financetoolkit.cache.cache_controller import Cache
from financetoolkit.utilities import error_model, logger_model
from financetoolkit.utilities.logger_model import QUALIFIES_ANSWER
from financetoolkit.utilities.sources_model import without_sources
from financetoolkit.utilities.statistics_model import (
    WHOLE_RANGE_PERIOD,
    apply_rounding,
    drop_non_finite,
    get_period_labels,
    validate_period,
)

logger = logger_model.get_logger()


# Intraday bars are labelled with the minute they start, also hourly ones (09:30 in New York).
INTERVAL_STR = {
    "1min": "min",
    "5min": "min",
    "15min": "min",
    "30min": "min",
    "1hour": "min",
    "4hour": "min",
    "1d": "D",
}

# The exchanges FinancialModelingPrep quotes instruments without an exchange session on,
# whose intraday bars it times in its own clock, New York time, rather than an exchange's.
SESSIONLESS_EXCHANGES = {"CRYPTO", "FOREX", "COMMODITY"}
FINANCIAL_MODELING_PREP_TIMEZONE = "America/New_York"

# Minimum fraction of the requested span a response must itself span to be treated as "available" rather than a truncated data-plan limitation -- see _covers_requested_range's own docstring.  # noqa: E501
MIN_COVERAGE_RATIO = 0.5
# Requested spans shorter than this are never flagged as truncated -- too short to tell a genuine short window apart from a truncated one.  # noqa: E501
MIN_SPAN_TO_CHECK_DAYS = 30
# How much later than the requested start a response may begin before it is treated as truncated. FinancialModelingPrep caps a response at a fixed number of rows rather than a fixed span, so a capped response runs to the requested end (or beyond) and is missing history at the *start* only -- a few days of slack absorbs a start date that lands on a weekend or a market holiday.  # noqa: E501
MAX_START_SHORTFALL_DAYS = 30


def _first_observed_date(data: pd.DataFrame) -> pd.Timestamp | None:
    """
    The earliest date present in a historical frame, or None when it is empty.

    Args:
        data (pd.DataFrame): a historical frame, indexed by either a PeriodIndex
            or a DatetimeIndex.

    Returns:
        pd.Timestamp | None: the earliest date, normalised to a Timestamp so that
            frames carrying different index types stay comparable.
    """
    if data.empty:
        return None

    index = (
        data.index.to_timestamp()
        if isinstance(data.index, pd.PeriodIndex)
        else data.index
    )

    if not isinstance(index, pd.DatetimeIndex):
        # yfinance can return a non-empty, all-NaN frame with a RangeIndex for an unresolvable ticker.
        return None

    return index.min()


def _reaches_further_back(candidate: pd.DataFrame, incumbent: pd.DataFrame) -> bool:
    """
    Whether `candidate` starts earlier than `incumbent` and is therefore worth
    preferring over it.

    Used to decide whether a Yahoo Finance response genuinely improves on a
    truncated FinancialModelingPrep one. A ticker that simply listed recently
    yields the same short history from both providers, in which case there is
    nothing to gain by switching and the original response is kept.

    Args:
        candidate (pd.DataFrame): the replacement response being considered.
        incumbent (pd.DataFrame): the response already in hand.

    Returns:
        bool: True only when candidate holds data and starts strictly earlier
            than incumbent.
    """
    candidate_start = _first_observed_date(candidate)
    incumbent_start = _first_observed_date(incumbent)

    if candidate_start is None:
        return False

    if incumbent_start is None:
        return True

    return candidate_start < incumbent_start


def _covers_requested_range(
    data: pd.DataFrame, fetch_start: str | None, fetch_end: str | None
) -> bool:
    """
    Whether `data` actually covers the [`fetch_start`, `fetch_end`] span requested.

    Guards against a provider returning a non-empty but truncated response, which
    a plain `.empty` check cannot see, so `get_historical_data`'s FMP-then-Yahoo
    fallback never fires and the caller silently receives less history than asked
    for. FinancialModelingPrep does this in two distinct ways, and both are checked:

    1. **A drastically shorter span.** Observed with lower-tier commodities data,
       which can return three months of history when twenty years were requested.
       Caught by comparing the response's own span against `MIN_COVERAGE_RATIO` of
       the requested span.
    2. **A row cap.** The endpoint returns at most a fixed number of rows (5,000
       observed on a Premium key) rather than a fixed number of years. A capped
       response therefore runs all the way to the requested end -- often past it --
       and is missing history at the *start* only. Requesting 2005-2025 for AAPL
       returns 2006-02-16 onwards: a span ratio of 0.99, which sails past the first
       check while still silently dropping a year. Caught by comparing the observed
       first date against the requested start.

    Args:
        data (pd.DataFrame): the response to check, PeriodIndex-indexed.
        fetch_start (str | None): the requested start date ('YYYY-MM-DD'), or
            None for an open-ended request (always treated as covered -- no
            fixed span to compare against).
        fetch_end (str | None): the requested end date ('YYYY-MM-DD'), or None.

    Returns:
        bool: True if data is empty (the existing `.empty` check already handles
            that case separately), fetch_start/fetch_end is missing, the requested
            span is under MIN_SPAN_TO_CHECK_DAYS, or the response both spans
            MIN_COVERAGE_RATIO of the request and begins within
            MAX_START_SHORTFALL_DAYS of the requested start. False otherwise.

    Notes:
        A genuinely young ticker -- one that listed after `fetch_start` -- is
        indistinguishable from a capped response here, and is reported as not
        covered. That is deliberate: the caller resolves it by comparing against
        what Yahoo Finance returns and keeping whichever reaches further back, so
        a young ticker costs one extra request rather than the wrong answer.
    """
    if data.empty or fetch_start is None or fetch_end is None:
        return True

    requested_start = pd.Timestamp(fetch_start)
    requested_days = (pd.Timestamp(fetch_end) - requested_start).days

    if requested_days < MIN_SPAN_TO_CHECK_DAYS:
        return True

    observed_index = (
        data.index.to_timestamp()
        if isinstance(data.index, pd.PeriodIndex)
        else data.index
    )

    covered_days = (observed_index.max() - observed_index.min()).days

    if covered_days < MIN_COVERAGE_RATIO * requested_days:
        return False

    start_shortfall_days = (observed_index.min() - requested_start).days

    return start_shortfall_days <= MAX_START_SHORTFALL_DAYS


# The relative change of the adjusted prices on the dates a cached and a new part share
# above which the provider is taken to have adjusted its history again. Prices are
# published to a cent, so the typical difference from rounding alone is far below it,
# while a dividend or split moves every earlier adjusted price by at least about this much.
ADJUSTMENT_TOLERANCE = 1e-4
# The fewest dates both parts must share, besides the latest cached one, before their
# adjustment is compared: a median of one or two prices is too easily a single correction.
MIN_SHARED_DATES = 5


def _adjustment_changed(cached_data: pd.DataFrame, new_data: pd.DataFrame) -> bool:
    """
    Whether the adjusted prices of a newly retrieved part differ from the cached part on
    the dates they share, which happens when a dividend went ex or a split took effect
    after the cached part was retrieved: the provider then rescales its whole history.

    Adj Close and Close are each compared on their own, not as a ratio: a dividend moves
    Adj Close only, while a split rescales both alike and so moves Close as well.

    The median relative difference over at least `MIN_SHARED_DATES` dates is used, so a
    single corrected price does not count as a new adjustment and the rounding of
    individual prices averages out. The latest cached date is left out, as it may have
    been retrieved during that day's trading and so hold an intraday price.

    Args:
        cached_data (pd.DataFrame): The cached prices.
        new_data (pd.DataFrame): The newly retrieved prices.

    Returns:
        bool: True when the shared dates are on a different adjustment basis.
    """
    for column in ("Adj Close", "Close"):
        if column not in cached_data.columns or column not in new_data.columns:
            continue

        shared = cached_data.index.sort_values()[:-1].intersection(new_data.index)

        if len(shared) < MIN_SHARED_DATES:
            continue

        cached = pd.to_numeric(cached_data.loc[shared, column], errors="coerce")
        new = pd.to_numeric(new_data.loc[shared, column], errors="coerce")
        relative_change = drop_non_finite(new / cached - 1).dropna()

        if not relative_change.empty and (
            abs(relative_change.median()) > ADJUSTMENT_TOLERANCE
        ):
            return True

    return False


@fmp_model.log_server_errors_once()
def get_historical_data(
    tickers: list[str] | str,
    api_key: str | None = None,
    enforce_source: str | None = None,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
    return_column: str = "Adj Close",
    include_dividends: bool = True,
    fill_nan: bool = True,
    divide_ohlc_by: int | float | None = None,
    rounding: int | None = None,
    sleep_timer: bool = True,
    show_ticker_separation: bool = True,
    show_errors: bool = False,
    fallback_subject: str | None = None,
    log_message: str = "Obtaining historical data",
    user_subscription: str = "Free",
    cache: Cache | None = None,
):
    """
    Retrieves historical stock data for the given ticker(s) from Financial Modeling Prep or/and Yahoo Finance
    for a specified period. If start and/or end date are not provided, it defaults to 10 years from
    the current date.

    It intelligently uses both Financial Modeling Prep and Yahoo Finance to retrieve the data. If the data
    is not available from Financial Modeling Prep, it will use Yahoo Finance instead. This is because Financial
    Modeling Prep imposes limits on Free plans (e.g. no tickers from outside the American exchanges) and in some
    cases Yahoo Finance has a broader universe.

    By using a bounded pool of worker threads (see `helpers.run_in_parallel`), multiple API calls can
    be made at the same time, which speeds up the process significantly for larger ticker universes.

    Args:
        tickers (list of str): A list of one or more ticker symbols to retrieve data for.
        api_key (str, optional): The FinancialModelingPrep API key. Without one only Yahoo Finance
        is used. Defaults to None.
        enforce_source (str, optional): Restrict retrieval to 'FinancialModelingPrep' or
        'YahooFinance'. Defaults to None, which tries FinancialModelingPrep first.
        start (str, optional): A string representing the start date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None, which is ten years before the end date.
        end (str, optional): A string representing the end date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None, which is today.
        interval (str, optional): A string representing the interval to retrieve data for.
        return_column (str, optional): A string representing the column to use for return calculations.
        include_dividends (bool, optional): A boolean representing whether to include dividends in the
        historical data. Defaults to True.
        fill_nan (bool, optional): A boolean representing whether to fill NaN values with the previous
        value. Defaults to True.
        divide_ohlc_by (int, optional): An integer representing the value to divide the OHLC data by.
        This is useful if the OHLC data is presented in percentages or similar. Defaults to None.
        rounding (int, optional): The number of decimal places to round the data to. Defaults to None.
        sleep_timer (bool, optional): A boolean representing whether to introduce a sleep timer to prevent
        rate limit errors. Defaults to True.
        show_ticker_separation (bool, optional): A boolean representing whether to show which tickers
        acquired data from FinancialModelingPrep and which tickers acquired data from YahooFinance.
        show_errors (bool, optional): A boolean representing whether to show errors. Defaults to False.
        fallback_subject (str, optional): What the data is, such as "the Treasury yields", for a note that
        says it came from Yahoo Finance when FinancialModelingPrep gave none, also when errors are not
        shown. Defaults to None, which leaves that note to the errors.
        log_message (str, optional): A string representing the message to show in the log output.
        user_subscription (str, optional): The FinancialModelingPrep plan, which governs the retry
        behaviour and the available history. Defaults to "Free".
        cache (Cache, optional): An incremental cache to serve already retrieved ranges from. When
        provided, each ticker only requests the part of the period that is not cached yet, so
        widening the date range or adding a ticker does not refetch what is already stored.

    Raises:
        ValueError: If the start date is after the end date.

    Returns:
        tuple[pd.DataFrame, list[str]]: A pandas DataFrame object containing the historical stock data for the given
        ticker(s) and the tickers without data. The index of the DataFrame is the date of the data and the columns
        are a multi-index with the column (Open, High, Low, Close, Adj Close, Volume, Return, Cumulative Return)
        as the first level and the ticker symbol(s) as the second level.
    """
    # Resolved here, so the placeholder frame below and the cached ranges have both ends.
    end = end or datetime.today().strftime("%Y-%m-%d")
    start = start or (
        datetime.strptime(end, "%Y-%m-%d") - timedelta(days=10 * 365)
    ).strftime("%Y-%m-%d")

    # NaN rather than 0 so that a ticker without data is recognisable as missing instead of reading as a genuine price, volume and return of zero.  # noqa: E501
    empty_historical_data = pd.DataFrame(
        data=np.nan,
        index=pd.PeriodIndex(pd.date_range(start, end), freq=INTERVAL_STR[interval]),
        columns=[
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume",
            "Return",
            "Cumulative Return",
        ],
    )

    # Keyed on what changes the frame; the period is tracked as coverage instead.
    cache_parameters = {
        "interval": interval,
        "return_column": return_column,
        "include_dividends": include_dividends,
        "divide_ohlc_by": divide_ohlc_by,
        # The dividend limit depends on the plan, so a Free frame is not a Premium one.
        "user_subscription": user_subscription,
        # Intraday bars are stored in UTC, not in the local time of their exchange.
        **({"clock": "UTC"} if interval not in ("1d", "1wk", "1mo", "1y") else {}),
    }
    # yfinance before 1.6 returned the repaired prices of a listing quoted in pence (GBp, ZAc,
    # ILA) in pounds, rand or shekels, so Yahoo Finance frames stored before it are not used.
    # The same goes for coins stored as the other token of their name (ARB-USD).
    cache_parameters_by_source = {
        policy_model.FINANCIAL_MODELING_PREP: cache_parameters,
        policy_model.YAHOO_FINANCE: {
            **cache_parameters,
            "prices": "quote currency, own coins",
        },
    }
    cache_dataset = (
        "intraday" if interval not in ("1d", "1wk", "1mo", "1y") else "historical"
    )

    # Stored under the provider that served it, as `enforce_source` names it.
    candidate_sources = (
        policy_model.FINANCIAL_MODELING_PREP,
        policy_model.YAHOO_FINANCE,
    )
    cache_sources = [
        source
        for source in candidate_sources
        if enforce_source is None or enforce_source == source
    ]

    if cache_dataset == "intraday":
        # Yahoo Finance keeps intraday bars for a short time, so a stored copy of them would soon
        # have gaps, and it is all a key on the Free plan has.
        cache_sources = [
            source
            for source in cache_sources
            if source == policy_model.FINANCIAL_MODELING_PREP
            and not fmp_model.is_free_plan_key(api_key)
        ]

    # With a FinancialModelingPrep key its data is wanted, so a copy that Yahoo Finance
    # served earlier (e.g. before the key was set, or on a hosted MCP server, which never
    # caches FinancialModelingPrep data) only stands in where FinancialModelingPrep has
    # nothing, as Yahoo Finance itself does when retrieving.
    prefers_fmp = bool(api_key) and enforce_source in [None, "FinancialModelingPrep"]

    def yahoo_finance_reaches_further(ticker) -> bool:
        """
        Whether Yahoo Finance recently had a longer history of the ticker than
        FinancialModelingPrep returned, e.g. 20 years where a Free plan returns 5.
        """
        return (
            cache is not None
            and cache.get(
                source=policy_model.YAHOO_FINANCE,
                dataset="historical_preferred",
                entity=ticker,
                parameters=cache_parameters,
            )
            is not None
        )

    def resolve_from_cache(ticker):
        """Find the provider holding this ticker, with whatever gap is left to fetch."""
        if not prefers_fmp:
            sources = list(cache_sources)
        elif yahoo_finance_reaches_further(ticker):
            # Asking FinancialModelingPrep again would return the shorter history again.
            sources = [policy_model.YAHOO_FINANCE, policy_model.FINANCIAL_MODELING_PREP]
        else:
            sources = [policy_model.FINANCIAL_MODELING_PREP]

        for source in sources:
            plan = cache_plans.get(source)

            if plan is None:
                continue

            cached_data = plan.cached_frame(ticker)

            if (
                source == policy_model.YAHOO_FINANCE
                and prefers_fmp
                and cached_data is not None
                and (
                    frame_model.slice_frame(cached_data, start, end).empty
                    or not _covers_requested_range(
                        frame_model.slice_frame(cached_data, start, end), start, end
                    )
                )
            ):
                # Yahoo Finance's copy is remembered for a longer history than a capped
                # FinancialModelingPrep response, but it starts after the requested start
                # (EURUSD from December 2003), so FinancialModelingPrep is asked for the
                # range, which it may cover in full when it is shorter than its row cap.
                continue

            if cached_data is not None and not cached_data.empty:
                return source, cached_data, plan.get_fetch_span(ticker)

        return None, None, None

    def cached_yahoo_finance_data(ticker, fetch_start, fetch_end):
        """
        The Yahoo Finance prices cached for the whole range, when Yahoo Finance is the
        fallback for a ticker that FinancialModelingPrep has no data for, or None.
        """
        plan = cache_plans.get(policy_model.YAHOO_FINANCE) if prefers_fmp else None

        if plan is None or plan.get_fetch_span(ticker) is not None:
            return None

        cached_data = plan.cached_frame(ticker)

        if cached_data is None or cached_data.empty:
            return None

        return frame_model.slice_frame(cached_data, fetch_start, fetch_end)

    def worker(ticker):
        cached_source, cached_data, fetch_span = (
            resolve_from_cache(ticker) if cache_plans else (None, None, None)
        )
        # The provider credited with the data in the retrieval log (fetch's provider)
        # differs from the cache source for intraday data, which is never listed there.
        if cached_data is not None and fetch_span is None:
            # Fully served from the cache, so no provider fetched anything for it.
            return (
                ticker,
                helpers.enrich_historical_data(
                    historical_data=cached_data,
                    start=start,
                    end=end,
                    return_column=return_column,
                ),
                None,
                True,
            )

        fetch_start = fetch_span[0].strftime("%Y-%m-%d") if fetch_span else start
        fetch_end = fetch_span[1].strftime("%Y-%m-%d") if fetch_span else end

        incomplete: list[str] = []

        def fetch(fetch_start, fetch_end):
            """Retrieve the range from the first provider that has it."""
            cache_source = None
            provider = None

            historical_data = pd.DataFrame()
            # A non-empty but truncated FinancialModelingPrep response, held aside while Yahoo Finance is tried, so it can be restored if Yahoo is no better.  # noqa: E501
            truncated_data = pd.DataFrame()
            attempted_fmp = False

            if cache_dataset == "intraday":
                if enforce_source == "FinancialModelingPrep" and not api_key:
                    raise ValueError(
                        "The requested data requires the api_key parameter to be set, consider "
                        "obtaining a key with the following link: "
                        "https://www.jeroenbouma.com/fmp"
                    )

                # The Free plan has no intraday prices, so it is not asked for the time zone
                # of its bars either.
                on_free_plan = fmp_model.is_free_plan_key(api_key)

                if prefers_fmp and (
                    not on_free_plan or enforce_source == "FinancialModelingPrep"
                ):
                    historical_data = fmp_model.get_intraday_data(
                        ticker=ticker,
                        api_key=api_key,
                        start=fetch_start,
                        end=fetch_end,
                        interval=interval,
                        return_column=return_column,
                        sleep_timer=sleep_timer,
                        user_subscription=user_subscription,
                        exchange_timezone=(
                            None
                            if on_free_plan
                            else get_bar_timezone(
                                ticker=ticker,
                                api_key=api_key,
                                user_subscription=user_subscription,
                            )
                        ),
                    )

                if not historical_data.empty:
                    cache_source = policy_model.FINANCIAL_MODELING_PREP
                elif enforce_source != "FinancialModelingPrep":
                    # Without a source to store it under, see `cache_sources`.
                    yahoo_data = yfinance_model.get_intraday_data(
                        ticker=ticker,
                        start=fetch_start,
                        end=fetch_end,
                        interval=interval,
                        return_column=return_column,
                    )

                    # Without data from either, FinancialModelingPrep's reason is reported.
                    if not yahoo_data.empty:
                        historical_data = yahoo_data
            else:
                if api_key and enforce_source in [None, "FinancialModelingPrep"]:
                    historical_data = fmp_model.get_historical_data(
                        ticker=ticker,
                        api_key=api_key,
                        start=fetch_start,
                        end=fetch_end,
                        interval=interval,
                        return_column=return_column,
                        include_dividends=include_dividends,
                        divide_ohlc_by=divide_ohlc_by,
                        sleep_timer=sleep_timer,
                        user_subscription=user_subscription,
                    )

                    # The prices came back but the adjusted close or the dividends did not
                    # (a rate limit, for instance), so Adj Close is the unadjusted close or
                    # the dividends are 0. That is returned for now but never cached, as the
                    # cached range would not be asked for again. A plan restriction is not
                    # flagged: it answers the same every time, so asking again only spends
                    # requests.
                    if historical_data.attrs.pop("incomplete", False):
                        incomplete.append(ticker)

                    # Only worth setting aside when there is somewhere to fall back to. With the source forced to FinancialModelingPrep, a truncated response is the best answer available and discarding it would return nothing at all.  # noqa: E501
                    can_fall_back = enforce_source != "FinancialModelingPrep"

                    if (
                        not historical_data.empty
                        and can_fall_back
                        and not _covers_requested_range(
                            historical_data, fetch_start, fetch_end
                        )
                    ):
                        # Held rather than dropped: Yahoo is tried below and this is restored if it does not actually reach further back -- see _covers_requested_range for why a non-empty response can still be truncated.  # noqa: E501
                        logger.debug(
                            "FinancialModelingPrep returned only %s to %s for %s, short of the %s to %s "
                            "requested -- likely a row cap or data-plan limitation for this ticker/endpoint, "
                            "trying Yahoo Finance for a longer history.",
                            historical_data.index.min(),
                            historical_data.index.max(),
                            ticker,
                            fetch_start,
                            fetch_end,
                        )
                        truncated_data = historical_data
                        historical_data = pd.DataFrame()

                    if not historical_data.empty:
                        provider = policy_model.FINANCIAL_MODELING_PREP
                        cache_source = policy_model.FINANCIAL_MODELING_PREP

                    attempted_fmp = True

                if enforce_source != "FinancialModelingPrep" and historical_data.empty:
                    historical_data = cached_yahoo_finance_data(
                        ticker, fetch_start, fetch_end
                    )

                    if historical_data is None:
                        historical_data = yfinance_model.get_historical_data(
                            ticker=ticker,
                            start=fetch_start,
                            end=fetch_end,
                            interval=interval,
                            return_column=return_column,
                            divide_ohlc_by=divide_ohlc_by,
                            fallback=attempted_fmp,
                        )

                    if not truncated_data.empty and not _reaches_further_back(
                        historical_data, truncated_data
                    ):
                        # Yahoo is no better -- a young ticker rather than a capped response -- so keep what FinancialModelingPrep returned.  # noqa: E501
                        historical_data = truncated_data
                        provider = policy_model.FINANCIAL_MODELING_PREP
                        cache_source = policy_model.FINANCIAL_MODELING_PREP
                    elif not historical_data.empty:
                        provider = policy_model.YAHOO_FINANCE
                        cache_source = policy_model.YAHOO_FINANCE

                        if not truncated_data.empty and cache is not None:
                            # Remembered for a day (or until the plan changes), so the
                            # next run uses Yahoo Finance's copy without asking first.
                            cache.set(
                                source=policy_model.YAHOO_FINANCE,
                                dataset="historical_preferred",
                                entity=ticker,
                                data=True,
                                parameters=cache_parameters,
                            )

            return historical_data, provider, cache_source

        historical_data, provider, cache_source = fetch(fetch_start, fetch_end)
        # Nothing new is stored when the cached part is all there is, as storing it
        # under the missing range would mark that range as retrieved.
        retrieved = True
        # Whether the stored prices are replaced rather than merged, see below.
        rebased = False

        if cached_data is not None and not cached_data.empty:
            if historical_data.empty:
                # The missing part could not be retrieved, for instance because of a
                # rate limit, which leaves the cached part rather than nothing at all.
                logger.debug(
                    "Could not extend the cached data of %s to %s - %s, so the cached "
                    "data is used.",
                    ticker,
                    fetch_start,
                    fetch_end,
                )
                historical_data, cache_source = cached_data, cached_source
                cached_data = None
                retrieved = False
            elif cache_source != cached_source or _adjustment_changed(
                cached_data, historical_data
            ):
                # Another provider served the missing part, or the same provider adjusted
                # its history again (a dividend or split since the cached part was
                # retrieved rescales every earlier adjusted price). Either way the two parts
                # are on a different basis and cannot be joined, so the whole range is
                # retrieved again, from the provider that has it now.
                full_data, full_provider, full_cache_source = fetch(start, end)

                # The few days of intraday bars Yahoo Finance keeps do not take the place of a
                # longer history in the cache.
                keeps_cached_bars = (
                    cache_dataset == "intraday"
                    and full_cache_source is None
                    and len(frame_model.slice_frame(cached_data, start, end))
                    > len(full_data)
                )

                if keeps_cached_bars:
                    logger.warning(
                        "The %s prices of %s could not be updated by Financial Modeling Prep, "
                        "so they end on %s.",
                        interval,
                        ticker,
                        cached_data.index.max(),
                        extra=logger_model.QUALIFIES_ANSWER,
                    )

                if not full_data.empty and not keeps_cached_bars:
                    historical_data, provider, cache_source = (
                        full_data,
                        full_provider,
                        full_cache_source,
                    )
                    fetch_start, fetch_end = start, end
                    cached_data = None
                    rebased = True
                else:
                    historical_data, cache_source = cached_data, cached_source
                    cached_data = None
                    retrieved = False

        if (
            cache is not None
            and retrieved
            and cache_source
            and not incomplete
            and not historical_data.empty
        ):
            if rebased:
                # The stored prices outside the range retrieved again stay on the old basis (the
                # dividends up to the day they were retrieved), so merged with the new ones the day
                # where they meet would show the difference as a return. The entry is
                # replaced instead and the dropped ranges are retrieved again when asked for: rescaling
                # them by the ratio on the overlap only holds when the bases differ by a constant.
                cache.invalidate(
                    source=cache_source,
                    dataset=cache_dataset,
                    entity=ticker,
                    parameters=cache_parameters_by_source[cache_source],
                )

            # Only for a non-empty response: an empty frame may just be a rate limit.
            cache.store(
                source=cache_source,
                dataset=cache_dataset,
                entity=ticker,
                data=historical_data,
                start=fetch_start,
                end=fetch_end,
                parameters=cache_parameters_by_source[cache_source],
            )

        # Merge only when one provider served both halves; adjustments differ.
        if (
            cached_data is not None
            and not cached_data.empty
            and cached_source == cache_source
        ):
            historical_data = frame_model.merge_frames(cached_data, historical_data)

        if not historical_data.empty:
            # Return and Cumulative Return depend on the window, so recompute after merging.
            historical_data = helpers.enrich_historical_data(
                historical_data=frame_model.slice_frame(historical_data, start, end),
                start=start,
                end=end,
                return_column=return_column,
            )

        return ticker, historical_data, provider, False

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    logger.info("%s for %d ticker(s)", log_message, len(ticker_list))
    historical_data_dict: dict[str, pd.DataFrame] = {}
    historical_data_error_dict: dict[str, pd.DataFrame] = {}
    fmp_tickers: list[str] = []
    yf_tickers: list[str] = []
    no_data: list[str] = []

    # One plan per allowed provider, since either may have served an earlier run.
    cache_plans = (
        {
            source: cache.plan(
                source=source,
                dataset=cache_dataset,
                entities=ticker_list,
                start=start,
                end=end,
                parameters=cache_parameters_by_source[source],
            )
            for source in cache_sources
        }
        if cache is not None and cache.enabled
        else {}
    )

    if cache_plans and all(
        resolved[1] is not None and resolved[2] is None
        for resolved in (resolve_from_cache(ticker) for ticker in ticker_list)
    ):
        logger.info("%s from the cache for %d ticker(s)", log_message, len(ticker_list))

    # A fault every ticker meets, such as a broken yfinance cache database, is reported once for the call rather than per ticker.  # noqa: E501
    with logger_model.log_each_message_once():
        results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    for ticker, historical_data, provider, served_from_cache in results:
        if served_from_cache:
            historical_data_dict[ticker] = historical_data
            continue

        if provider == policy_model.FINANCIAL_MODELING_PREP:
            fmp_tickers.append(ticker)
        elif provider == policy_model.YAHOO_FINANCE:
            yf_tickers.append(ticker)

        if historical_data.empty:
            # The (possibly error-carrying) empty frame is kept for the error reporting, while the pipeline itself receives the placeholder frame it expects for a ticker without data.  # noqa: E501
            no_data.append(ticker)
            historical_data_error_dict[ticker] = historical_data
            historical_data_dict[ticker] = empty_historical_data
        else:
            historical_data_dict[ticker] = historical_data

    if show_errors:
        error_model.check_for_error_messages(
            dataset_dictionary=historical_data_error_dict,
            user_subscription=user_subscription,
        )

    if fmp_tickers and yf_tickers and show_ticker_separation:
        logger.info(
            "Acquired historical data from FinancialModelingPrep for: %s",
            ", ".join(fmp_tickers),
        )
        logger.info(
            "Acquired historical data from YahooFinance for: %s",
            ", ".join(yf_tickers),
        )

    # FinancialModelingPrep was asked first (a key, no source enforced) but Yahoo Finance
    # answered for every ticker. The Free plan never holds these series, so there it is expected
    # and does not qualify the answer.
    if (
        yf_tickers
        and not fmp_tickers
        and api_key
        and enforce_source is None
        and fallback_subject
        and not show_errors
    ):
        free_plan = fmp_model.is_free_plan_key(api_key)
        logger.log(
            logging.INFO if free_plan else logging.WARNING,
            "%s (%s) came from Yahoo Finance, as Financial Modeling Prep gave none, usually due to "
            "its API limits or the Free plan.",
            fallback_subject[0].upper() + fallback_subject[1:],
            ", ".join(yf_tickers),
            extra={} if free_plan else QUALIFIES_ANSWER,
        )

    if (
        yf_tickers
        and not fmp_tickers
        and api_key
        and enforce_source is None
        and show_errors
    ):
        logger.warning(
            "No historical data found for %s using FinancialModelingPrep, usually due to "
            "its API limits or the Free plan, so it was retrieved from Yahoo Finance instead.",
            ", ".join(yf_tickers),
        )

    if no_data and show_errors:
        logger.warning(
            "No data found for the following tickers: %s", ", ".join(no_data)
        )

    observed_dates = [
        historical_data_dict[ticker].index
        for ticker in ticker_list
        if ticker in historical_data_dict and ticker not in no_data
    ]
    if no_data and observed_dates:
        # A ticker without data takes the dates of the tickers that have them: its placeholder
        # covers every calendar day, which would otherwise add weekends and holidays to every
        # ticker (whose prices are then carried over them, as in the volume indices).
        dates = observed_dates[0]
        for other_dates in observed_dates[1:]:
            dates = dates.union(other_dates)
        placeholder = empty_historical_data.reindex(dates)
        for ticker in no_data:
            historical_data_dict[ticker] = placeholder

    if len(historical_data_dict) == 0:
        # Zero-filled so a DataFrame is returned even when nothing is found.
        for ticker in ticker_list:
            historical_data_dict[ticker] = empty_historical_data

    reorder_tickers = [
        ticker for ticker in ticker_list if ticker in historical_data_dict
    ]

    if historical_data_dict and len(no_data) != len(ticker_list):
        historical_data = pd.concat(historical_data_dict).unstack(level=0)
        historical_data = historical_data.reindex(reorder_tickers, level=1, axis=1)

        if "Dividends" in historical_data.columns:
            # The days without a payment are 0; a ticker whose dividends could not be
            # retrieved (all NaN) stays NaN, as its dividends are unknown rather than none.
            dividends = historical_data["Dividends"]
            historical_data["Dividends"] = dividends.fillna(
                dict.fromkeys(dividends.columns[dividends.notna().any()], 0)
            )

        if fill_nan:
            historical_data = fill_non_trading_days(historical_data, return_column)

        historical_data = apply_rounding(historical_data, rounding)

        if not isinstance(historical_data.index, pd.Period):
            historical_data = historical_data.loc[
                [isinstance(item, pd.Period) for item in historical_data.index]
            ]
            historical_data.index = pd.PeriodIndex(
                historical_data.index, freq=INTERVAL_STR[interval]
            )

        # In date order without repeated dates, as every date slice of it requires; a
        # history joined from two sources (or a cache and a fresh download) need not be.
        # After the rows that are no dates (of a ticker without data) are gone.
        historical_data = historical_data[
            ~historical_data.index.duplicated(keep="last")
        ].sort_index()

        return historical_data, no_data

    return pd.DataFrame(), no_data


def get_bar_timezone(
    ticker: str, api_key: str, user_subscription: str = "Free"
) -> str | None:
    """
    The time zone FinancialModelingPrep times the intraday bars of a ticker in. A listing
    on an exchange is timed in the time zone of its exchange, such as "Europe/Amsterdam"
    for ASML.AS, as Yahoo Finance describes the listing (cached per ticker, as it rarely
    changes; a detail of the bars rather than data of the answer, so Yahoo Finance is not
    named as a source of it). An instrument without an exchange session, which
    FinancialModelingPrep quotes on its CRYPTO, FOREX or COMMODITY exchange, is timed in
    FinancialModelingPrep's own clock, New York time, whatever time zone another source
    gives it (Yahoo Finance gives BTC-USD UTC and EURUSD=X London time).

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The FinancialModelingPrep subscription. Defaults to "Free".

    Returns:
        str | None: The IANA time zone, or None when it is not known, with a warning that
        the ticker's bars stay in the exchange's own time.
    """
    quote, _ = fmp_model.get_quote(
        tickers=ticker, api_key=api_key, user_subscription=user_subscription
    )

    exchange = (
        quote.loc["Exchange"].iloc[0]
        if not quote.empty and "Exchange" in quote.index
        else None
    )

    if isinstance(exchange, str) and exchange.upper() in SESSIONLESS_EXCHANGES:
        return FINANCIAL_MODELING_PREP_TIMEZONE

    with without_sources():
        statistics = yfinance_model.get_historical_statistics(ticker)

    timezone = (
        statistics.get("Exchange Timezone Name") if not statistics.empty else None
    )

    if isinstance(timezone, str) and timezone:
        return timezone

    logger.warning(
        "The time zone of the exchange of %s is not known, so its intraday bars are in the "
        "exchange's own time rather than in UTC like the others.",
        ticker,
        extra=QUALIFIES_ANSWER,
    )

    return None


def fill_non_trading_days(
    historical_data: pd.DataFrame, return_column: str = "Adj Close"
) -> pd.DataFrame:
    """
    Fill the dates a ticker did not trade but another did, such as a holiday on one
    exchange or the benchmark's trading days, while each ticker keeps its own trading days.

    Nothing traded on a filled date, so it gets the last price as a flat bar (Open, High,
    Low and Close at the last close) with a volume and dividend of 0, and no Return. The return of the
    next trading day stays the move since the ticker's previous trading day. Measures over
    the returns, such as volatility, Value at Risk and drawdowns, therefore count the
    ticker's own trading days only, and are the same whichever other tickers or benchmark
    the data holds; a filled 0% return would add days without a move and lower the
    volatility. The last price is carried forward rather than interpolated, since an
    interpolated price is taken from the next trading day, which is not known yet on the
    filled date.

    Args:
        historical_data (pd.DataFrame): The historical data with (column, ticker) columns.
        return_column (str): The column the returns are calculated from.

    Returns:
        pd.DataFrame: The historical data with the gaps inside each ticker's history filled.
    """
    filled_data = historical_data.ffill(limit_area="inside")

    if return_column not in historical_data.columns:
        return filled_data

    filled = historical_data[return_column].isna() & filled_data[return_column].notna()

    if not filled.to_numpy().any():
        return filled_data

    if "Close" in filled_data.columns:
        for column in ("Open", "High", "Low"):
            if column in filled_data.columns:
                filled_data[column] = (
                    filled_data[column].mask(filled, filled_data["Close"]).to_numpy()
                )

    if "Return" in filled_data.columns:
        filled_data["Return"] = historical_data["Return"].mask(filled).to_numpy()

    if "Volume" in filled_data.columns:
        filled_data["Volume"] = filled_data["Volume"].mask(filled, 0).to_numpy()

    if "Dividends" in filled_data.columns:
        # A dividend is paid once, on its own ex-date. Dividends that could not be retrieved
        # are unknown on every date, so they stay NaN rather than 0.
        known = historical_data["Dividends"].notna().any()
        filled_data["Dividends"] = (
            filled_data["Dividends"].mask(filled & known, 0).to_numpy()
        )

    return filled_data


def convert_daily_to_other_period(
    period: str,
    daily_historical_data: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
    rounding: int | None = None,
    return_column: str = "Adj Close",
):
    """
    Converts daily historical data to another period which can be:
        - Weekly
        - Monthly
        - Quarterly
        - Yearly

    Open is taken from the first day of the period, High is the highest and Low the
    lowest value within it, Close is the last day of the period and Volume and Dividends
    are summed over it. The flat bars of the dates a ticker did not trade while another
    ticker did (see `fill_non_trading_days`) are left out of the Open, High and Low, so a
    stock's week is the same with or without a cryptocurrency in the data. It also
    calculates the following:
        - Return: The return for the given period.
        - Cumulative Return: The growth of 1 invested at the start, the product of ($$1 + Return$$):
          1.0 on the first date and 1.25 after a 25% gain.

    Args:
        period (str): The period to convert to (weekly, monthly, quarterly or yearly).
        daily_historical_data (pd.DataFrame): A DataFrame containing daily historical data.
        start (str | None, optional): The start of the range the cumulative return is
            based on. Defaults to None.
        end (str | None, optional): The end of the range the cumulative return is based
            on. Defaults to None.
        rounding (int | None, optional): The number of decimals to round to, or None for
            no rounding. Defaults to None.
        return_column (str, optional): The column the period return is calculated from.
            Defaults to "Adj Close", which makes the return a total return.

    Returns:
        pd.DataFrame: The historical data aggregated to the chosen period. The index holds
        the periods and the columns are a multi-index with the column (Open, High, Low,
        Close, Adj Close, Volume, Return, Cumulative Return and, when present, Dividends)
        as the first level and the ticker symbol(s) as the second level.
    """
    validate_period(period)

    dates = get_period_labels(daily_historical_data.index, period)
    dates.name = "Date"

    # Each column has to be aggregated on its own terms. Taking the last value of the period for every column would report the final day's Open, High, Low and Volume as if they described the whole period.  # noqa: E501
    aggregations = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Volume": "sum",
        "Dividends": "sum",
    }

    # One grouping, aggregated once per kind of aggregation over all its columns at once
    # (an aggregation per column takes about three times as long), in the original order.
    columns_per_aggregation: dict[str, list] = {}

    for column in daily_historical_data.columns:
        aggregation = aggregations.get(
            column[0] if isinstance(column, tuple) else column, "last"
        )
        columns_per_aggregation.setdefault(aggregation, []).append(column)

    # The flat bars of the dates a ticker did not trade while another did (see `fill_non_trading_days`) sit at the last close and would become a period's Open, High or Low, such as a stock's week that opens on a holiday Monday at the previous Friday's close. They are left out of those three, and a period without any trading day of the ticker keeps its flat bar.  # noqa: E501
    open_high_low = [
        column
        for column in ("Open", "High", "Low")
        if column in daily_historical_data.columns.get_level_values(0)
    ]
    trading_data = daily_historical_data
    if (
        open_high_low
        and isinstance(daily_historical_data.columns, pd.MultiIndex)
        and "Close" in daily_historical_data.columns.get_level_values(0)
    ):
        non_trading_days = helpers.get_non_trading_days(daily_historical_data, "Close")
        if non_trading_days.to_numpy().any():
            trading_data = daily_historical_data.copy()
            for column in open_high_low:
                trading_data[column] = (
                    daily_historical_data[column]
                    .mask(
                        non_trading_days.reindex(
                            columns=daily_historical_data[column].columns,
                            fill_value=False,
                        )
                    )
                    .to_numpy()
                )

    grouped = trading_data.groupby(dates)
    period_historical_data = pd.concat(
        [
            grouped[columns].agg(aggregation)
            for aggregation, columns in columns_per_aggregation.items()
        ],
        axis=1,
    )[daily_historical_data.columns]
    # Built from the labels themselves, as an aggregation per column does, so the label
    # types are inferred (strings) rather than copied from the daily data.
    period_historical_data.columns = pd.Index(
        list(period_historical_data.columns)
    ).set_names(daily_historical_data.columns.names)

    if "Dividends" in period_historical_data:
        # A period without any known dividend (they could not be retrieved) stays NaN
        # rather than summing to 0.
        period_historical_data["Dividends"] = period_historical_data["Dividends"].where(
            daily_historical_data["Dividends"].notna().groupby(dates).any()
        )

    if trading_data is not daily_historical_data:
        flat_bars = daily_historical_data[open_high_low].groupby(dates).last()
        for column in open_high_low:
            period_historical_data[column] = period_historical_data[column].fillna(
                flat_bars[column]
            )

    if "Return" in period_historical_data:
        # The whole date range runs from the first price of each column, as there is no
        # period before it to start from.
        previous_close = (
            daily_historical_data[return_column].bfill().iloc[0].to_numpy()
            if period == WHOLE_RANGE_PERIOD
            else period_historical_data[return_column].shift()
        )
        period_historical_data["Return"] = drop_non_finite(
            period_historical_data[return_column] / previous_close - 1
        )

    if "Cumulative Return" in period_historical_data and period == WHOLE_RANGE_PERIOD:
        period_historical_data["Cumulative Return"] = (
            1 + period_historical_data["Return"]
        ).fillna(1)
    elif "Cumulative Return" in period_historical_data:
        if start:
            start = max(
                get_period_labels(pd.PeriodIndex([start], freq="D"), period)[0],
                period_historical_data.index[0],
            )
        if end:
            end = min(
                get_period_labels(pd.PeriodIndex([end], freq="D"), period)[0],
                period_historical_data.index[-1],
            )

        adjusted_return = period_historical_data.loc[start:end, "Return"]

        # An empty selection means the requested range falls outside the data, which is a legitimate outcome rather than a reason to abort the whole conversion.  # noqa: E501
        with contextlib.suppress(IndexError):
            adjusted_return.iloc[0] = 0

        period_historical_data["Cumulative Return"] = (
            1 + adjusted_return.fillna(0)
        ).cumprod()
        period_historical_data["Cumulative Return"] = period_historical_data[
            "Cumulative Return"
        ].fillna(1)

    period_historical_data = period_historical_data.sort_index()

    period_historical_data = apply_rounding(period_historical_data, rounding)

    # Deliberately not filled with zero. The first period has no preceding period to compare against, so its Return is unknown rather than flat, and a fabricated zero is indistinguishable from a genuinely unchanged period. It propagated into the first row of every period level performance metric, which is why an asset with a positive excess return could report a negative Ulcer Performance Index.  # noqa: E501
    return period_historical_data


def convert_prices_currency(
    prices: pd.DataFrame,
    currencies: dict[str, str],
    currency: str,
    exchange_rates: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Converts prices from the currency each ticker is listed in to one currency, each date
    at the exchange rate of that date or the last one before it, and prices in pence divided
    by 100 (see `portfolio_model.convert_prices`).

    A ticker whose exchange rate is not available has no prices in the currency, on the dates
    before the rate starts or on all of them, while the other tickers keep theirs.

    Args:
        prices (pd.DataFrame): The prices, one column per ticker, on a daily date index.
        currencies (dict[str, str]): The currency each ticker is listed in, e.g.
            {"ASML.AS": "EUR", "VOD.L": "GBp"}. A ticker without one is taken to be
            listed in `currency`.
        currency (str): The currency to convert to, e.g. "EUR".
        exchange_rates (pd.DataFrame | None, optional): The daily exchange rates, one
            column per rate of `portfolio_model.get_exchange_rate_ticker` (e.g. EURUSD=X).
            Defaults to None, for prices that need no exchange rate.

    Returns:
        pd.DataFrame: The prices in the currency.
    """
    # The Portfolio module is imported when it is first used.
    from financetoolkit.portfolio import portfolio_model  # noqa: PLC0415

    rates = {
        ticker: portfolio_model.get_exchange_rate_ticker(
            currency, currencies.get(ticker) or currency
        )
        for ticker in prices.columns
    }
    with_rate = [
        ticker
        for ticker, rate in rates.items()
        if rate is None
        or (
            exchange_rates is not None
            and rate in exchange_rates.columns
            and exchange_rates[rate].notna().any()
        )
    ]

    return portfolio_model.convert_prices(
        prices[with_rate], currencies, currency, exchange_rates
    ).reindex(columns=prices.columns)


def convert_historical_data_currency(
    daily_historical_data: pd.DataFrame,
    currencies: dict[str, str],
    currency: str,
    exchange_rates: pd.DataFrame | None = None,
    start: str | None = None,
    end: str | None = None,
    return_column: str = "Adj Close",
) -> pd.DataFrame:
    """
    Converts daily historical data from the currency each ticker is listed in to one
    currency, that of an investor, so that the returns include the moves of the exchange
    rates that investor sees.

    Open, High, Low, Close, Adj Close and Dividends are converted at the exchange rate of
    their day, or the last one before it, and prices in pence are divided by 100 (see
    `convert_prices_currency`). The flat bar of a date the ticker did not trade (see
    `fill_non_trading_days`) keeps the rate of its last trading day, so it stays at the last
    traded price; a valuation at such a date takes `convert_prices_currency` instead. The
    Volume stays the number of shares. It also
    calculates again, for the tickers that are converted:
        - Return: The return in the currency, ($$1 + Return$$) times the change in the exchange
          rate since the ticker's previous trading day, minus 1. A date without a Return
          keeps none, such as a date the ticker did not trade (see `fill_non_trading_days`),
          so the return of its next trading day holds the move of the rate over both.
        - Cumulative Return: The growth of 1 invested at the start, the product of ($$1 + Return$$).

    A ticker listed in the currency keeps its data as it is, and data in which every ticker
    is, is returned as it was given. A ticker whose exchange rate is not available has no
    prices and returns in the currency, on the dates before a rate starts or on all of them.

    Args:
        daily_historical_data (pd.DataFrame): The daily historical data with (column,
            ticker) columns.
        currencies (dict[str, str]): The currency each ticker is listed in, e.g.
            {"ASML.AS": "EUR", "VOD.L": "GBp"}. A ticker without one is taken to be
            listed in `currency`.
        currency (str): The currency to convert to, e.g. "EUR".
        exchange_rates (pd.DataFrame | None, optional): The daily exchange rates, one
            column per rate of `portfolio_model.get_exchange_rate_ticker` (e.g. EURUSD=X).
            Defaults to None, for prices that need no exchange rate.
        start (str | None, optional): The start of the range the cumulative return is
            based on. Defaults to None.
        end (str | None, optional): The end of the range the cumulative return is based
            on. Defaults to None.
        return_column (str, optional): The column the return is calculated from.
            Defaults to "Adj Close", which makes the return a total return.

    Returns:
        pd.DataFrame: The daily historical data in the currency.
    """
    columns = daily_historical_data.columns.get_level_values(0).unique()
    prices = daily_historical_data[return_column]

    # What 1 of the currency each ticker is listed in is worth in the currency, per day.
    factors = convert_prices_currency(
        pd.DataFrame(1.0, index=prices.index, columns=prices.columns),
        currencies,
        currency,
        exchange_rates,
    )
    listed = factors.columns[factors.eq(1).all()]

    if len(listed) == len(factors.columns):
        return daily_historical_data

    # A date the ticker did not trade keeps the rate of its last trading day: nothing traded,
    # so its flat bar stays flat (a period that ends on it closes at the last traded price)
    # and the move of the rate is in the return of the next trading day.
    factors = factors.where(
        prices.notna()
        & ~helpers.get_non_trading_days(daily_historical_data, return_column)
    ).ffill()

    converted = daily_historical_data.copy()

    for column in ("Open", "High", "Low", "Close", "Adj Close", "Dividends"):
        if column in columns:
            values = daily_historical_data[column]
            converted[column] = (values * factors[values.columns]).to_numpy()

    if "Return" in columns:
        returns = daily_historical_data["Return"][prices.columns]
        in_currency = (1 + returns) * factors / factors.shift() - 1
        in_currency[listed] = returns[listed]
        converted["Return"] = drop_non_finite(
            in_currency[converted["Return"].columns]
        ).to_numpy()

    if "Cumulative Return" in columns:
        returns = converted.loc[start:end, "Return"].fillna(0)

        with contextlib.suppress(IndexError):
            returns.iloc[0] = 0

        cumulative = (
            (1 + returns)
            .cumprod()
            .where(converted.loc[start:end, return_column].notna())
            .reindex(converted.index)
        )
        cumulative[listed] = daily_historical_data["Cumulative Return"][listed]
        converted["Cumulative Return"] = cumulative[
            converted["Cumulative Return"].columns
        ].to_numpy()

    return converted


def calculate_period_average(
    period: str,
    daily_data: pd.DataFrame,
    columns: list[str] | None = None,
    rounding: int | None = None,
    observed_days: pd.Index | None = None,
) -> pd.DataFrame:
    """
    Averages daily observations over each week, month, quarter or year.

    A level such as a Treasury yield or an exchange rate describes the period best by its
    average over the period rather than by its value on the last day. The average yield is
    what a holder earned over the period, and the average exchange rate is the rate IAS 21.40
    allows as an approximation of the rates on the dates of the transactions of the period.
    Only the dates present in the data are averaged, so days without an observation (weekends,
    holidays) carry no weight.

    Args:
        period (str): The period to average over (weekly, monthly, quarterly or yearly).
        daily_data (pd.DataFrame): The daily data with a (column, ticker) multi-index or plain
            columns.
        columns (list[str] | None, optional): The first level columns to average. Any other
            column is left out of the result. Defaults to None, which averages every column.
        rounding (int | None, optional): The number of decimals to round to, or None for no
            rounding. Defaults to None.
        observed_days (pd.Index | None, optional): The days the data was observed on, when it
            also holds values carried over other days, which then carry no weight in a period
            with an observation. Defaults to None, which counts every day.

    Returns:
        pd.DataFrame: The average per period, indexed by the periods and with the columns of
        daily_data that were averaged.
    """
    validate_period(period)

    if columns is not None:
        daily_data = daily_data.loc[
            :,
            [
                (column[0] if isinstance(column, tuple) else column) in columns
                for column in daily_data.columns
            ],
        ]

    dates = get_period_labels(daily_data.index, period)
    dates.name = "Date"

    period_average = daily_data.groupby(dates).mean().sort_index()

    if observed_days is not None:
        observed = daily_data.index.isin(observed_days)
        period_average = (
            daily_data[observed]
            .groupby(dates[observed])
            .mean()
            .reindex(period_average.index)
            .fillna(period_average)
        )

    return period_average if rounding is None else period_average.round(rounding)


@fmp_model.log_server_errors_once()
def get_historical_statistics(
    tickers: list[str] | str,
    api_key: str | None = None,
    show_errors: bool = False,
    log_message: str = "Obtaining historical statistics",
    user_subscription: str = "Free",
):
    """
    Retrieves statistics about each ticker's historical data. This is useful to understand why certain
    tickers might fluctuate more than others as it could be due to local regulations or the currency the instrument
    is denoted in. It returns:

        - Currency: The currency the instrument is denoted in.
        - Symbol: The symbol of the instrument.
        - Exchange Name: The name of the exchange the instrument is listed on.
        - Instrument Type: The type of instrument.
        - First Trade Date: The date the instrument was first traded.
        - Regular Market Time: The time the instrument is traded.
        - GMT Offset: The GMT offset.
        - Timezone: The timezone the instrument is traded in.
        - Exchange Timezone Name: The name of the timezone the instrument is traded in.

    It attempts to collect data from Yahoo Finance first and if that fails it will attempt to collect data from
    FinancialModelingPrep. If both fail it will return an empty DataFrame for the ticker. Generally Yahoo Finance
    should be sufficient but for delisted companies, only FinancialModelingPrep will offer data.

    Args:
        tickers (list of str): A list of one or more ticker symbols to retrieve data for.
        api_key (str, optional): The API key to use to retrieve the data from FinancialModelingPrep.
        show_errors (bool, optional): A boolean representing whether to show errors. Defaults to False.
        log_message (str, optional): A string representing the message to show in the log output.
        user_subscription (str, optional): The FinancialModelingPrep plan, used when reporting
        retrieval errors. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: A pandas DataFrame object containing the statistics for the given
        ticker(s) and the tickers without data. The index of the DataFrame holds the statistics and the
        columns are the ticker symbol(s).
    """

    def worker(ticker):
        # The "Portfolio" a Portfolio's Toolkit includes is no listed instrument: asking Yahoo Finance for it
        # costs yfinance about six requests (it tries several endpoints for the time zone) and FMP one, all failing.
        if ticker == "Portfolio":
            return ticker, pd.Series()

        historical_statistics = yfinance_model.get_historical_statistics(ticker=ticker)

        if api_key and historical_statistics.empty:
            historical_statistics = fmp_model.get_historical_statistics(
                ticker=ticker,
                api_key=api_key,
            )

        return ticker, historical_statistics

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    logger.info("%s for %d ticker(s)", log_message, len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    historical_statistics_dict: dict[str, pd.DataFrame] = {
        ticker: statistics for ticker, statistics in results if not statistics.empty
    }
    no_data: list[str] = [ticker for ticker, statistics in results if statistics.empty]

    historical_statistics_dict = (
        error_model.check_for_error_messages(
            dataset_dictionary=historical_statistics_dict,
            user_subscription=user_subscription,
        )
        if show_errors
        else historical_statistics_dict
    )

    if historical_statistics_dict:
        historical_statistics = pd.concat(historical_statistics_dict, axis=1)

        return historical_statistics, no_data

    return pd.DataFrame(), no_data
