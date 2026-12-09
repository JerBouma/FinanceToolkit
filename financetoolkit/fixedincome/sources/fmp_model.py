"""FMP Model"""

__docformat__ = "google"

from datetime import datetime, timedelta

import pandas as pd

from financetoolkit import helpers
from financetoolkit.cache import frame_model, policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.fmp_model import get_financial_data
from financetoolkit.utilities import logger_model

logger = logger_model.get_logger()

# The endpoint returns at most 90 days per request, so longer ranges paginate.
WINDOW_DAYS = 90

NAMING: dict[str, str] = {
    "month1": "1 Month",
    "month2": "2 Month",
    "month3": "3 Month",
    "month6": "6 Month",
    "year1": "1 Year",
    "year2": "2 Year",
    "year3": "3 Year",
    "year5": "5 Year",
    "year7": "7 Year",
    "year10": "10 Year",
    "year20": "20 Year",
    "year30": "30 Year",
}


def get_treasury_rates(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    sleep_timer: bool = True,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Retrieves the daily U.S. Treasury par yield curve rates as officially published by the
    U.S. Department of the Treasury, covering every maturity from 1 Month through 30 Year in
    a single dataset. This is the official, risk-free curve widely used as the discount curve
    for bond valuation and as the benchmark for credit spreads.

    Also known as: the Treasury yield curve, the risk-free curve.

    Args:
        api_key (str): the API Key obtained from https://www.jeroenbouma.com/fmp
        start_date (str, optional): The start date to filter data with. Defaults to None, which uses
            the date 10 years before the end date.
        end_date (str, optional): The end date to filter data with. Defaults to None, which uses today.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
            if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to True.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Notes:
        The underlying endpoint caps each request at 90 calendar days of data, so this function
        paginates in 90-day windows to cover the full requested range. A 10-year default lookback
        therefore issues roughly 40 requests -- be mindful of this on a Free plan's daily request
        limit and consider passing an explicit, narrower `start_date` where possible.

        When a cache is active only the part of the range that is not already stored is
        paginated over, which is what makes the 40-request default bearable on repeat runs.

        This function deliberately passes the rates through in percentage points, exactly as
        the endpoint serves them, so that what is written to the cache stays a faithful mirror
        of the upstream payload. `FixedIncome.get_treasury_rates` converts them to decimals
        before returning them to the user, matching every other rate source in this module
        (ECB, Euribor, Federal Reserve, FRED). Any other caller of this function must divide
        by 100 itself before using these as a yield or spot rate anywhere in `bond_model` or
        `yieldcurve_model`.

    Returns:
        pd.DataFrame: the Treasury par yield curve rates, in percentage points, indexed by date
        with one column per maturity.
    """
    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    end_date_value = (
        datetime.strptime(end_date, "%Y-%m-%d")
        if end_date is not None
        else datetime.today()
    )
    start_date_value = (
        datetime.strptime(start_date, "%Y-%m-%d")
        if start_date is not None
        else end_date_value - timedelta(days=10 * 365)
    )

    if start_date_value > end_date_value:
        raise ValueError(
            f"Start date ({start_date_value}) must be before end date ({end_date_value}))"
        )

    cache = get_active_cache()
    cached_rates = None

    if cache is not None:
        plan = cache.plan(
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset="treasury_rates",
            entities=["united_states"],
            start=start_date_value.strftime("%Y-%m-%d"),
            end=end_date_value.strftime("%Y-%m-%d"),
        )
        cached_rates = plan.cached_frame("united_states")
        fetch_span = plan.get_fetch_span("united_states")

        if fetch_span is None:
            return cached_rates if cached_rates is not None else pd.DataFrame()

        # Only the outstanding part is paginated, so a small extension costs a request.
        requested_start, requested_end = start_date_value, end_date_value
        # Naive like the dates parsed above, so the windows below compare them.
        start_date_value = datetime.combine(
            fetch_span[0], datetime.min.time(), tzinfo=None
        )
        end_date_value = datetime.combine(
            fetch_span[1], datetime.min.time(), tzinfo=None
        )
    else:
        requested_start, requested_end = start_date_value, end_date_value

    logger.info(
        "Obtaining Treasury rates from %s to %s",
        start_date_value.date(),
        end_date_value.date(),
    )

    windows = []
    window_end = end_date_value

    while window_end >= start_date_value:
        window_start = max(
            window_end - timedelta(days=WINDOW_DAYS - 1), start_date_value
        )
        windows.append((window_start, window_end))
        window_end = window_start - timedelta(days=1)

    def fetch_window(window_start: datetime, window_end: datetime) -> pd.DataFrame:
        url = (
            "https://financialmodelingprep.com/stable/treasury-rates?"
            f"from={window_start.strftime('%Y-%m-%d')}&to={window_end.strftime('%Y-%m-%d')}"
            f"&apikey={api_key}"
        )

        return get_financial_data(
            url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
        )

    # The windows are independent slices of the same series, so they are fetched with
    # the same bounded worker pool the ticker-based collection functions use; a
    # 10-year default lookback goes from ~40 sequential requests to a few rounds.
    treasury_rates_list = helpers.run_in_parallel(fetch_window, windows)

    def tidy_window(window_rates: pd.DataFrame) -> pd.DataFrame:
        window_rates = window_rates.set_index("date")
        window_rates.index = pd.PeriodIndex(
            pd.to_datetime(window_rates.index), freq="D"
        )
        window_rates.index.name = "Date"

        window_rates = window_rates.rename(columns=NAMING)

        return window_rates[
            [column for column in NAMING.values() if column in window_rates.columns]
        ]

    # A window that failed (a rate limit, a timeout) answers with an error frame without a
    # "date" column. Only the windows that answered are kept and cached, each with its own
    # range: caching the whole span would mark the failed window as covered and, since a
    # stored answer replaces the cached rows within its range, delete what the cache held there.  # noqa: E501
    answered = [
        (window, tidy_window(window_rates))
        for window, window_rates in zip(windows, treasury_rates_list, strict=True)
        if "date" in window_rates.columns
    ]

    if not answered:
        return pd.concat(treasury_rates_list, axis=0)

    if cache is not None:
        for (window_start, window_end), window_rates in answered:
            if not window_rates.empty:
                cache.store(
                    source=policy_model.FINANCIAL_MODELING_PREP,
                    dataset="treasury_rates",
                    entity="united_states",
                    data=window_rates,
                    start=window_start.strftime("%Y-%m-%d"),
                    end=window_end.strftime("%Y-%m-%d"),
                )

    treasury_rates = pd.concat([window_rates for _, window_rates in answered], axis=0)

    treasury_rates = treasury_rates[~treasury_rates.index.duplicated(keep="first")]
    treasury_rates = treasury_rates.sort_index()

    if cached_rates is not None and not cached_rates.empty:
        treasury_rates = frame_model.merge_frames(cached_rates, treasury_rates)
        treasury_rates = frame_model.slice_frame(
            treasury_rates,
            requested_start.strftime("%Y-%m-%d"),
            requested_end.strftime("%Y-%m-%d"),
        )

    return treasury_rates
