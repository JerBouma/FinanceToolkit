"""FINRA Short Sale Volume and Short Interest Model"""

__docformat__ = "google"

import io
import json
from fractions import Fraction

import numpy as np
import pandas as pd
import requests

from financetoolkit import currencies_model
from financetoolkit.cache import policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.helpers import determine_max_workers, run_in_parallel
from financetoolkit.utilities.logger_model import get_logger
from financetoolkit.utilities.requests_model import get_request

logger = get_logger()

# FINRA publishes one file per trading day with the short sale volume of every symbol
# reported to its facilities (the Trade Reporting Facilities and the Alternative Display
# Facility). The consolidated "CNMS" file adds up all facilities and starts in August 2018.
DAILY_FILE_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{date}.txt"
FIRST_DATE = pd.Timestamp("2018-08-01")

DATASET = "short_volume"
VOLUME_COLUMNS = {
    "ShortVolume": "Short Volume",
    "ShortExemptVolume": "Short Exempt Volume",
    "TotalVolume": "Total Volume",
}

# FINRA's Query API serves the short interest of every exchange-listed and over-the-counter
# security, reported by its members twice a month under Rule 4560, from the end of 2017. It is
# a public dataset, answered without credentials up to 5,000 records per request.
SHORT_INTEREST_URL = (
    "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
)
SHORT_INTEREST_DATASET = "short_interest"
SHORT_INTEREST_PAGE = 5000
SHORT_INTEREST_FIELDS = {
    "currentShortPositionQuantity": "Short Interest",
    "averageDailyVolumeQuantity": "Average Daily Volume",
}

# A day without a file (a holiday, or today before FINRA publishes in the evening) is
# answered with 403 by the CDN rather than 404.
NOT_PUBLISHED = (403, 404)

# Every day is a separate file of about half a megabyte, so the downloads are spread over
# a few threads, but fewer than for an API made for many calls.
MAX_DOWNLOADS = 8


def to_finra_symbol(ticker: str, separator: str = "/") -> str | None:
    """
    Converts a ticker to the symbol FINRA reports it under: share classes are written with
    a slash in the short sale volume files (BRK/B rather than BRK-B) and without a separator
    in the short interest (BRKB). FINRA only covers securities listed in the United States,
    so a ticker with an exchange suffix (ASML.AS), an index (^GSPC) or a currency pair
    (EURUSD=X) has no symbol.

    Args:
        ticker (str): The ticker as the Finance Toolkit writes it.
        separator (str, optional): What separates the share class. Defaults to "/", as in
            the short sale volume files.

    Returns:
        str | None: The FINRA symbol, or None when FINRA does not cover the ticker.
    """
    ticker = currencies_model.write_share_class(ticker)

    if any(character in ticker for character in ".^="):
        return None

    return ticker.upper().replace("-", separator)


def read_daily_file(text: str) -> pd.DataFrame:
    """
    Reads one daily short sale volume file of FINRA.

    The file is pipe delimited with the columns Date, Symbol, ShortVolume,
    ShortExemptVolume, TotalVolume and Market, and ends with a line holding the number of
    records. Volumes include fractional shares, so they are not whole numbers.

    Args:
        text (str): The content of the file.

    Returns:
        pd.DataFrame: The short volume, short exempt volume and total volume (columns) per
        symbol (index).

    Raises:
        ValueError: When a column is missing, which means FINRA changed the format.
    """
    data = pd.read_csv(
        io.StringIO(text), sep="|", dtype={"Symbol": str}, keep_default_na=False
    )

    missing = {"Symbol", *VOLUME_COLUMNS} - set(data.columns)
    if missing:
        raise ValueError(
            f"The FINRA short sale volume file has no {', '.join(sorted(missing))} column."
        )

    # The closing line only holds the record count, so it has no symbol.
    data = data[data["Symbol"] != ""]
    volumes = data[list(VOLUME_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    volumes.index = data["Symbol"]

    return volumes.rename(columns=VOLUME_COLUMNS)


def _download_day(day: pd.Timestamp, symbols: list[str]) -> pd.DataFrame | None:
    """
    Downloads the file of one trading day and keeps the rows of the requested symbols.

    Args:
        day (pd.Timestamp): The trading day.
        symbols (list[str]): The FINRA symbols to keep.

    Returns:
        pd.DataFrame | None: The volumes (columns) of the symbols found (index), empty when
        FINRA published no file for the day, or None when the file could not be retrieved.
    """
    url = DAILY_FILE_URL.format(date=day.strftime("%Y%m%d"))

    try:
        response = get_request(url, timeout=60)
    except requests.exceptions.HTTPError as error:
        if error.response is not None and error.response.status_code in NOT_PUBLISHED:
            return pd.DataFrame()

        logger.debug("Could not retrieve %s: %s", url, error)
        return None
    except requests.exceptions.RequestException as error:
        logger.debug("Could not retrieve %s: %s", url, error)
        return None

    volumes = read_daily_file(response.text)

    return volumes.loc[volumes.index.intersection(symbols)]


def _download_days(
    days: pd.DatetimeIndex, symbols: list[str]
) -> tuple[dict[str, pd.DataFrame], int]:
    """
    Downloads the files of several trading days at the same time and arranges the volumes
    per symbol.

    Args:
        days (pd.DatetimeIndex): The trading days.
        symbols (list[str]): The FINRA symbols to keep.

    Returns:
        tuple[dict[str, pd.DataFrame], int]: Per symbol, the volumes (columns) per day
        (index), and the number of days that could not be retrieved.
    """
    results = run_in_parallel(
        lambda day: (day, _download_day(day, symbols)),
        [(day,) for day in days],
        max_workers=min(MAX_DOWNLOADS, determine_max_workers()),
    )

    rows: dict[str, dict[pd.Period, pd.Series]] = {symbol: {} for symbol in symbols}
    failures = len(days) - len(results)

    for day, volumes in results:
        if volumes is None:
            failures += 1
            continue

        for symbol, row in volumes.iterrows():
            rows[str(symbol)][pd.Period(day, freq="D")] = row

    per_symbol = {}

    for symbol, symbol_rows in rows.items():
        frame = pd.DataFrame.from_dict(symbol_rows, orient="index")
        frame = frame.reindex(columns=list(VOLUME_COLUMNS.values()))
        frame.index = pd.PeriodIndex(frame.index, freq="D", name="Date")
        per_symbol[symbol] = frame.sort_index().astype(float)

    return per_symbol, failures


def _trading_days(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """
    The weekdays between two dates from the first FINRA file up to today; a holiday is
    requested as well and simply has no file.

    Args:
        start (pd.Timestamp): The start date.
        end (pd.Timestamp): The end date.

    Returns:
        pd.DatetimeIndex: The weekdays.
    """
    return pd.bdate_range(
        max(start, FIRST_DATE), min(end, pd.Timestamp.today().normalize())
    )


def collect_short_volume(
    symbols: list[str], start_date: str, end_date: str
) -> dict[str, pd.DataFrame]:
    """
    Retrieves the daily short sale volume of symbols between two dates through the cache.

    The cache holds each symbol's days, so a rerun only downloads the days that were never
    retrieved for one of the symbols (and, once a day has passed, the last week again, as a
    file can be published late). Each daily file covers every symbol, so a day missing for
    several symbols is downloaded once.

    Args:
        symbols (list[str]): The FINRA symbols.
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        dict[str, pd.DataFrame]: Per symbol, the short volume, short exempt volume and total
        volume (columns) per day (index); empty for a symbol FINRA has no data for.
    """
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    cache = get_active_cache()
    cached: dict[str, pd.DataFrame | None] = dict.fromkeys(symbols)
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None] = dict.fromkeys(
        symbols, (start, end)
    )

    if cache is not None:
        plan = cache.plan(
            source=policy_model.FINRA,
            dataset=DATASET,
            entities=symbols,
            start=start_date,
            end=end_date,
        )
        for symbol in symbols:
            cached[symbol] = plan.cached_frame(symbol)
            span = plan.get_fetch_span(symbol)
            spans[symbol] = (
                (pd.Timestamp(span[0]), pd.Timestamp(span[1])) if span else None
            )

    days = pd.DatetimeIndex([])
    for span in spans.values():
        if span is not None:
            days = days.union(_trading_days(*span))

    fetched, failures = _download_days(
        days, [s for s in symbols if spans[s] is not None]
    )

    if failures:
        # A day that could not be retrieved is not recorded as answered, so it is asked
        # again next time rather than remembered as a day without short sales.
        logger.warning(
            "Could not retrieve the FINRA short sale volume of %d of %d days, so those "
            "days are left out.",
            failures,
            len(days),
        )

    result = {}

    for symbol in symbols:
        span = spans[symbol]
        data = fetched.get(symbol, pd.DataFrame())

        if span is not None and cache is not None and not failures:
            cache.store(
                source=policy_model.FINRA,
                dataset=DATASET,
                entity=symbol,
                data=data,
                start=span[0].strftime("%Y-%m-%d"),
                end=span[1].strftime("%Y-%m-%d"),
            )

        frames = [
            frame
            for frame in (cached[symbol], data)
            if frame is not None and not frame.empty
        ]
        combined = pd.concat(frames) if frames else pd.DataFrame()

        if not combined.empty:
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            combined = combined.loc[
                (combined.index >= pd.Period(start, freq="D"))
                & (combined.index <= pd.Period(end, freq="D"))
            ]

        result[symbol] = combined

    return result


def get_short_volume_ratio_statistics(
    volumes: pd.DataFrame, window: int
) -> pd.DataFrame:
    """
    Adds the short volume ratio and its z-score to the daily volumes of one symbol.

    The short volume ratio is the short volume (which includes the short exempt volume)
    divided by the total volume reported to FINRA. Its z-score compares each day with the
    `window` days before it: (ratio − mean) / standard deviation (with $$n - 1$$ in the denominator), so a day is
    never part of its own comparison.

    Args:
        volumes (pd.DataFrame): The Short Volume and Total Volume (columns) per day (index).
        window (int): The number of earlier days the z-score compares with.

    Returns:
        pd.DataFrame: The volumes with the Short Volume Ratio and Short Volume Ratio Z-Score
        columns added.
    """
    ratio = volumes["Short Volume"] / volumes["Total Volume"].replace(0, np.nan)
    earlier = ratio.shift(1).rolling(window, min_periods=window)

    statistics = volumes.copy()
    statistics["Short Volume Ratio"] = ratio
    # A window without spread has no z-score: a day against it would be infinite, not a number.
    spread = earlier.std(ddof=1)
    statistics["Short Volume Ratio Z-Score"] = (ratio - earlier.mean()) / spread.where(
        spread > 0
    )

    return statistics


def read_short_interest(records: list[dict]) -> dict[str, pd.DataFrame]:
    """
    Reads the short interest records of FINRA's Query API.

    Each record holds one symbol on one settlement date with, among others, the
    symbolCode, settlementDate, currentShortPositionQuantity (the shares sold short and not
    yet bought back at the settlement date) and averageDailyVolumeQuantity (the average
    daily volume over the reporting cycle, without trades that are not reported to the
    tape).

    Args:
        records (list[dict]): The records as the API returns them in JSON.

    Returns:
        dict[str, pd.DataFrame]: Per symbol the Short Interest and Average Daily Volume
        (columns) per settlement date (index).

    Raises:
        ValueError: When a field is missing, which means FINRA changed the format.
    """
    if not records:
        return {}

    data = pd.DataFrame.from_records(records)
    missing = {"symbolCode", "settlementDate", *SHORT_INTEREST_FIELDS} - set(
        data.columns
    )
    if missing:
        raise ValueError(
            f"The FINRA short interest has no {', '.join(sorted(missing))} field."
        )

    data["settlementDate"] = pd.PeriodIndex(data["settlementDate"], freq="D")
    values = data[list(SHORT_INTEREST_FIELDS)].apply(pd.to_numeric, errors="coerce")
    values.index = pd.MultiIndex.from_frame(data[["symbolCode", "settlementDate"]])
    values = values.rename(columns=SHORT_INTEREST_FIELDS).astype(float)
    values = values[~values.index.duplicated(keep="last")]

    per_symbol = {}
    for symbol, rows in values.groupby(level=0):
        frame = rows.droplevel(0).sort_index()
        frame.index.name = "Date"
        per_symbol[str(symbol)] = frame

    return per_symbol


def _download_short_interest(
    symbols: list[str], start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, pd.DataFrame] | None:
    """
    Requests the short interest of symbols between two settlement dates from FINRA's Query
    API, page by page.

    Args:
        symbols (list[str]): The FINRA symbols.
        start (pd.Timestamp): The first settlement date.
        end (pd.Timestamp): The last settlement date.

    Returns:
        dict[str, pd.DataFrame] | None: Per symbol found the Short Interest and Average Daily
        Volume per settlement date, or None when FINRA could not be reached.
    """
    records: list[dict] = []
    offset = 0

    while True:
        payload = {
            "limit": SHORT_INTEREST_PAGE,
            "offset": offset,
            "fields": ["symbolCode", "settlementDate", *SHORT_INTEREST_FIELDS],
            "domainFilters": [{"fieldName": "symbolCode", "values": symbols}],
            "dateRangeFilters": [
                {
                    "fieldName": "settlementDate",
                    "startDate": start.strftime("%Y-%m-%d"),
                    "endDate": end.strftime("%Y-%m-%d"),
                }
            ],
        }
        try:
            response = get_request(
                SHORT_INTEREST_URL,
                timeout=60,
                extra_headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                data=json.dumps(payload),
            )
        except requests.exceptions.RequestException as error:
            logger.warning("Could not retrieve the FINRA short interest: %s", error)
            return None

        # An empty selection is answered with an empty body rather than an empty list.
        page = response.json() if response.text.strip() else []
        records.extend(page)
        offset += SHORT_INTEREST_PAGE
        total = int(response.headers.get("record-total", len(records)))

        if len(page) < SHORT_INTEREST_PAGE or offset >= total:
            break

    return read_short_interest(records)


def collect_short_interest(
    symbols: list[str], start_date: str, end_date: str
) -> dict[str, pd.DataFrame]:
    """
    Retrieves the short interest of symbols between two dates through the cache.

    The cache holds each symbol's settlement dates, so a rerun only requests the range that
    was never retrieved for one of the symbols (and, once a day has passed, the last month
    again, as FINRA publishes a settlement date about a week and a half later and revises
    the cycle before it). All symbols are requested at once.

    Args:
        symbols (list[str]): The FINRA symbols (share classes without a separator, such as
            BRKB).
        start_date (str): The start date (YYYY-MM-DD).
        end_date (str): The end date (YYYY-MM-DD).

    Returns:
        dict[str, pd.DataFrame]: Per symbol, the Short Interest and Average Daily Volume
        (columns) per settlement date (index); empty for a symbol FINRA has no data for.
    """
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    cache = get_active_cache()
    cached: dict[str, pd.DataFrame | None] = dict.fromkeys(symbols)
    spans: dict[str, tuple[pd.Timestamp, pd.Timestamp] | None] = dict.fromkeys(
        symbols, (start, end)
    )

    if cache is not None:
        plan = cache.plan(
            source=policy_model.FINRA,
            dataset=SHORT_INTEREST_DATASET,
            entities=symbols,
            start=start_date,
            end=end_date,
        )
        for symbol in symbols:
            cached[symbol] = plan.cached_frame(symbol)
            span = plan.get_fetch_span(symbol)
            spans[symbol] = (
                (pd.Timestamp(span[0]), pd.Timestamp(span[1])) if span else None
            )

    requested = {symbol: span for symbol, span in spans.items() if span is not None}
    fetched: dict[str, pd.DataFrame] | None = {}

    if requested:
        fetched = _download_short_interest(
            list(requested),
            min(span[0] for span in requested.values()),
            max(span[1] for span in requested.values()),
        )

    result = {}

    for symbol in symbols:
        span = spans[symbol]
        data = (fetched or {}).get(symbol, pd.DataFrame())

        # A request that failed is not recorded as answered, so it is asked again next time.
        if span is not None and cache is not None and fetched is not None:
            cache.store(
                source=policy_model.FINRA,
                dataset=SHORT_INTEREST_DATASET,
                entity=symbol,
                data=data,
                start=span[0].strftime("%Y-%m-%d"),
                end=span[1].strftime("%Y-%m-%d"),
            )

        frames = [
            frame
            for frame in (cached[symbol], data)
            if frame is not None and not frame.empty
        ]
        combined = pd.concat(frames) if frames else pd.DataFrame()

        if not combined.empty:
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            combined = combined.loc[
                (combined.index >= pd.Period(start, freq="D"))
                & (combined.index <= pd.Period(end, freq="D"))
            ]

        result[symbol] = combined

    return result


def get_days_to_cover(
    short_interest: pd.Series | float, average_daily_volume: pd.Series | float
) -> pd.Series | float:
    """
    Calculate the days to cover: how many days of average trading volume the open short
    positions amount to, the time short sellers would need to buy back their shares if
    they made up all of the volume. A high value means a crowded short that can be slow
    and costly to unwind, which makes a short squeeze more likely.

    The formula is as follows:

    - Days to Cover = Short Interest / Average Daily Volume

    The short interest is the number of shares sold short and not yet bought back at a
    settlement date, the average daily volume that of the reporting cycle up to it (FINRA
    averages the volume of the business days since the previous settlement date). Also
    known as the short interest ratio.

    For more information, see the following papers:

    - Hong, H., Li, W., Ni, S. X., Scheinkman, J. A., and Yan, P. (2015). "Days to Cover and
      Stock Returns." NBER Working Paper 21166.
    - Dechow, P. M., Hutton, A. P., Meulbroek, L., and Sloan, R. G. (2001). "Short-Sellers,
      Fundamental Analysis, and Stock Returns." Journal of Financial Economics, 61(1), 77-106.

    Args:
        short_interest (pd.Series | float): The shares sold short.
        average_daily_volume (pd.Series | float): The average daily volume in shares.

    Returns:
        pd.Series | float: The days to cover, NaN where the volume is zero or missing.

    As an example:

    ```python
    from financetoolkit import finra_model

    finra_model.get_days_to_cover(143_471_087, 51_185_713)
    ```

    Which returns:

    ```
    2.8029518119636236
    ```
    """
    if isinstance(average_daily_volume, pd.Series):
        return short_interest / average_daily_volume.replace(0, np.nan)

    return short_interest / average_daily_volume if average_daily_volume else np.nan


def is_stock_split(ratio: float) -> bool:
    """
    Whether the ratio of new to old shares in a list of stock splits is one of a split or a
    stock dividend. The sources list spin-offs among the splits, with the ratio the price is
    adjusted by (1.281 for GE on 2023-01-04), while the number of shares stays the same.

    Splits are simple fractions, such as 4, 3/2, 1/25 or 21/20 for a stock dividend of 5%.

    Args:
        ratio (float): The new shares per old share.

    Returns:
        bool: True for a fraction whose smallest part is at most 100.
    """
    ratio = max(ratio, 1 / ratio)
    simple = float(Fraction(ratio).limit_denominator(100))

    return ratio != 1 and abs(simple / ratio - 1) < 1e-5  # noqa: PLR2004


def get_historical_float(
    float_shares: float,
    dates: pd.PeriodIndex,
    average_shares: pd.Series | None = None,
    split_ratios: pd.Series | None = None,
) -> pd.Series:
    """
    Calculate the float of a company on earlier dates from its float today, in the shares of
    each date, as the source of the float gives no history.

    The formula is as follows:

    - Float = Float Today * (Shares Outstanding / Shares Outstanding Today) / Split Ratio

    The shares outstanding are the split-adjusted weighted average shares of the financial statements. An
    average over a period stands for the middle of it, with a straight line in between, and the latest one
    for every date after it. The split ratio is the product of the splits after the date, 4 for a date before a
    4-for-1 split. The part of the shares that is not available for trading, such as those of insiders, is
    taken to be the same as today.

    Args:
        float_shares (float): The shares available for public trading today.
        dates (pd.PeriodIndex): The dates to give the float of.
        average_shares (pd.Series | None): The weighted average shares, adjusted for every split up to
            today, by the middle date of their period. Defaults to None, a constant number of shares.
        split_ratios (pd.Series | None): The new shares per old share by split date. Defaults
            to None, no splits.

    Returns:
        pd.Series: The shares available for public trading on each date, in the shares of that date.
    """
    days = dates.to_timestamp()
    historical_float = pd.Series(float(float_shares), index=dates)

    if average_shares is not None:
        average_shares = average_shares[average_shares > 0].sort_index()
        if not average_shares.empty:
            shares = np.interp(
                days.to_julian_date(),
                average_shares.index.to_julian_date(),
                average_shares,
            )
            historical_float *= shares / average_shares.iloc[-1]

    if split_ratios is not None:
        for split_date, ratio in split_ratios.items():
            before = days < pd.Period(split_date, freq="D").to_timestamp()
            historical_float[before] /= ratio

    return historical_float


def get_short_interest_to_float(
    short_interest: pd.Series | float, float_shares: pd.Series | float
) -> pd.Series | float:
    """
    Calculate the short interest as a share of the float: the part of the shares available
    for public trading that is sold short, the usual way to compare short interest across
    companies of different size. Above about 0.2 a stock counts as heavily shorted.

    The formula is as follows:

    - Short Interest to Float = Short Interest / Float Shares

    For more information, see the following paper:

    - Asquith, P., Pathak, P. A., and Ritter, J. R. (2005). "Short Interest, Institutional
      Ownership, and Stock Returns." Journal of Financial Economics, 78(2), 243-276.

    Args:
        short_interest (pd.Series | float): The shares sold short.
        float_shares (pd.Series | float): The shares available for public trading.

    Returns:
        pd.Series | float: The short interest as a share of the float (decimal), NaN where
        the float is zero or missing. It can exceed 1 when shares are lent more than once.

    As an example:

    ```python
    from financetoolkit import finra_model

    finra_model.get_short_interest_to_float(41_054_446, 402_000_000)
    ```

    Which returns:

    ```
    0.10212548756218906
    ```
    """
    if isinstance(float_shares, pd.Series):
        return short_interest / float_shares.replace(0, np.nan)

    return short_interest / float_shares if float_shares else np.nan
