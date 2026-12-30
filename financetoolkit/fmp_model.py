"""FMP Module"""

__docformat__ = "google"


import functools
import hashlib
import random
import re
import time
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
from http.client import RemoteDisconnected
from io import StringIO
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urlparse

import numpy as np
import pandas as pd
import requests
from urllib3.exceptions import MaxRetryError

from financetoolkit import currencies_model, helpers, yfinance_model
from financetoolkit.cache import memory_model, policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.cache.request_model import redact_credentials
from financetoolkit.utilities import error_model, logger_model, plan_model
from financetoolkit.utilities.dataframe_model import to_dataframe
from financetoolkit.utilities.requests_model import get_request

logger = logger_model.get_logger()


RETRY_LIMIT = 12

# Identifiers that look like numbers but are not: inferring their type would drop the
# leading zeros of e.g. CIK 0000320193, CUSIP 037833100 and ZIP code 02139.
IDENTIFIER_DTYPES = {
    column: str for column in ("cik", "cusip", "isin", "zip", "phone", "figi")
}

# A server error (502 Bad Gateway, 503 Service Unavailable, 504 Gateway Timeout) or a
# timeout is usually over within seconds, so it is retried a few times only.
TRANSIENT_RETRY_LIMIT = 3
TRANSIENT_STATUS_CODES = (429, 500, 502, 503, 504)

# Base delay for the exponential backoff on rate limits and refused connections. The
# delay doubles per attempt and carries random jitter: with 10 worker threads hitting
# the limit at the same time, a fixed sleep would wake them all together and re-collide
# on the very next attempt.
RETRY_BASE_DELAY_SECONDS = 2.5
RETRY_MAX_DELAY_SECONDS = 60.0

# A server error or an answer that is not JSON usually hits every request of a call (each
# ticker, each page), so within a call (see log_server_errors_once) it is logged once per
# kind rather than once per request. Outside such a call every one is logged.
_server_errors_logged: ContextVar[set[int | str] | None] = ContextVar(
    "financetoolkit_fmp_server_errors_logged", default=None
)


@contextmanager
def log_server_errors_once() -> Generator[None]:
    """
    Logs each kind of server error once while the block runs, including in the worker
    threads it starts, for a call that sends many requests (one per ticker or page). A block
    inside another shares the outer one's record, so an MCP tool call that collects several
    datasets still logs each kind once, and every new call logs it again.

    Yields:
        None: Nothing; the server errors are logged once per kind until the block ends.
    """
    if _server_errors_logged.get() is not None:
        yield
        return

    token = _server_errors_logged.set(set())
    try:
        yield
    finally:
        _server_errors_logged.reset(token)


def _log_server_error(kind: int | str, message: str, *args) -> None:
    """
    Logs a server error, once per kind (a status code, or "not json") within
    `log_server_errors_once`.

    Args:
        kind (int | str): What failed, which decides whether it was logged in this call.
        message (str): The message, with %s placeholders.
        *args: The values of the placeholders.
    """
    logged = _server_errors_logged.get()
    if logged is not None:
        if kind in logged:
            return
        logged.add(kind)
    logger.error(message, *args)


# The error frames of get_financial_data for a request the plan or the key leaves without its
# data, a reason the user can act on, with how it reads in the warning.
UNANSWERED_REQUESTS = {
    "LIMIT REACH": "the API limit of the plan was reached",
    "BANDWIDTH LIMIT REACH": "the bandwidth limit of the plan was reached",
}


# What a refused API key means for an answer, said once per call rather than per request.
REFUSED_API_KEY_MESSAGE = (
    "FinancialModelingPrep refused the API key, so the data only FinancialModelingPrep holds "
    "is missing from the answer."
)


def report_refused_api_key() -> None:
    """
    Reports that FinancialModelingPrep refused the API key, once within
    `log_server_errors_once`: a fact about the key rather than about any one request, so it names
    no endpoint or symbol. Where to get a key follows for users of the package
    (`logger_model.FOR_PACKAGE_USERS`), which the MCP server leaves out of its answers.
    """
    logged = _server_errors_logged.get()

    if logged is not None:
        if "INVALID API KEY" in logged:
            return
        logged.add("INVALID API KEY")

    logger.error(REFUSED_API_KEY_MESSAGE)
    logger.error(
        "Obtain an API key for free or get 15% off the Premium plans by using the following "
        "affiliate link, which also supports the project: https://www.jeroenbouma.com/fmp",
        extra=logger_model.FOR_PACKAGE_USERS,
    )


def _unanswered(url: str, error: str) -> pd.DataFrame:
    """
    The error frame of a request that FinancialModelingPrep left without its data (see
    `UNANSWERED_REQUESTS`), with a warning naming the endpoint and symbol, once per error,
    endpoint and symbol within `log_server_errors_once`; a refused key is reported once as a fact
    about the key (`report_refused_api_key`), and a probe (`error_model.probe_requests`) not at all.
    It is logged here, where every request passes, so that a dataset built from several
    requests (the dividends next to the prices) never reads the error as an answer without
    saying so.

    Args:
        url (str): The request URL, of which only the endpoint and symbol are named.
        error (str): The error, a key of UNANSWERED_REQUESTS or "INVALID API KEY".

    Returns:
        pd.DataFrame: An empty frame with the error as its single column.
    """
    if error_model.is_probing():
        return pd.DataFrame(columns=[error])

    if error == "INVALID API KEY":
        # A refused key is a fact about the key rather than about this request: every request
        # with it is refused, so it is reported once, without an endpoint or symbol.
        report_refused_api_key()
        error_model.report_request_failure()
        return pd.DataFrame(columns=[error])

    parts = urlparse(url)
    endpoint = re.sub(r"^/(?:stable|api/v\d+)/", "", parts.path)
    symbol = parse_qs(parts.query).get("symbol", [""])[0]
    logged = _server_errors_logged.get()
    key = (error, endpoint, symbol)

    if logged is None or key not in logged:
        if logged is not None:
            logged.add(key)
        logger.warning(
            "No data is available for Financial Modeling Prep's %s request%s: %s, so what "
            "it holds is missing from the answer.",
            endpoint,
            f" of {symbol}" if symbol else "",
            UNANSWERED_REQUESTS[error],
        )

    error_model.report_request_failure()
    return pd.DataFrame(columns=[error])


def determine_retry_delay(attempt: int) -> float:
    """
    Determines how long to wait before retry `attempt` (starting at 0), doubling the
    base delay per attempt up to a cap, with up to 50% random jitter added so that
    concurrent workers spread out instead of retrying in lockstep.

    Args:
        attempt (int): The zero-based retry attempt number.

    Returns:
        float: The number of seconds to sleep before the retry.
    """
    delay = min(RETRY_BASE_DELAY_SECONDS * 2**attempt, RETRY_MAX_DELAY_SECONDS)

    return delay * (1 + random.uniform(0, 0.5))  # noqa: S311


# The continuous front-month futures of Yahoo Finance (BZ=F) and the commodity symbols
# FinancialModelingPrep carries them under (BZUSD), in the same unit: USD, or US cents (USX)
# for the grains, softs and livestock, as Yahoo Finance quotes them. Quotes and intraday bars
# exist only at FinancialModelingPrep, so these are requested under its symbol. The daily
# history keeps Yahoo Finance's own series of the ticker, which rolls to the next contract
# on other days than FinancialModelingPrep does, so the two differ around a roll (Brent on
# 31 March 2026: 118.35 against 103.97) and agree in between. Futures without a symbol here,
# such as Dutch TTF gas (TTF=F), have no quote or intraday bars.
FUTURES_SYMBOLS: dict[str, str] = {
    "ALI=F": "ALIUSD",
    "BZ=F": "BZUSD",
    "CC=F": "CCUSD",
    "CL=F": "CLUSD",
    "CT=F": "CTUSX",
    "DC=F": "DCUSD",
    "ES=F": "ESUSD",
    "GC=F": "GCUSD",
    "GF=F": "GFUSX",
    "HE=F": "HEUSX",
    "HG=F": "HGUSD",
    "HO=F": "HOUSD",
    "KC=F": "KCUSX",
    "KE=F": "KEUSX",
    "LBR=F": "LBUSD",
    "LE=F": "LEUSX",
    "MGC=F": "MGCUSD",
    "NG=F": "NGUSD",
    "NQ=F": "NQUSD",
    "OJ=F": "OJUSX",
    "PA=F": "PAUSD",
    "PL=F": "PLUSD",
    "RB=F": "RBUSD",
    "RTY=F": "RTYUSD",
    "SB=F": "SBUSX",
    "SI=F": "SIUSD",
    "SIL=F": "SILUSD",
    "YM=F": "YMUSD",
    "ZB=F": "ZBUSD",
    "ZC=F": "ZCUSX",
    "ZF=F": "ZFUSD",
    "ZL=F": "ZLUSX",
    "ZM=F": "ZMUSD",
    "ZN=F": "ZNUSD",
    "ZO=F": "ZOUSX",
    "ZQ=F": "ZQUSD",
    "ZR=F": "ZRUSD",
    "ZS=F": "ZSUSX",
    "ZT=F": "ZTUSD",
}


# The symbol or symbols parameter runs up to the next parameter (an "&" followed by a name
# and "="), not up to the next "&": a symbol such as M&M.NS contains one, and cut off there
# it would be requested as M, a different company, and its data returned under M&M.NS.
SYMBOL_PARAMETER = re.compile(r"([?&]symbols?=)(.*?)(?=&\w+=|$)")


def to_financial_modeling_prep_symbols(url: str) -> str:
    """
    Writes the symbols of a request as FinancialModelingPrep writes them, so a Yahoo
    Finance currency or crypto symbol (EURUSD=X, BTC-USD) returns data as well, and
    percent-encodes each of them, so a symbol with a character that has a meaning in a
    URL (M&M.NS, ^N225, a "#" or "+") reaches the server as the symbol itself. A symbol
    that is already encoded (%5EGSPC) is decoded first, so it is not encoded twice.

    Args:
        url (str): The request URL, with its symbols written as they are or encoded.

    Returns:
        str: The URL with its symbol or symbols parameter rewritten and encoded.
    """
    return SYMBOL_PARAMETER.sub(
        lambda match: match.group(1)
        + ",".join(
            quote(
                currencies_model.to_financial_modeling_prep_symbol(unquote(symbol)),
                safe="",
            )
            for symbol in match.group(2).split(",")
        ),
        url,
    )


def _request_failed(reason: str) -> pd.DataFrame:
    """
    The error frame of a request that failed, with the reason (such as "HTTP 500") in its
    attrs, so the collectors that report the tickers without data name it.

    Args:
        reason (str): Why the request failed.

    Returns:
        pd.DataFrame: An empty frame with the single column REQUEST FAILED.
    """
    frame = pd.DataFrame(columns=["REQUEST FAILED"])
    frame.attrs["reason"] = reason
    return frame


# The answers of the stable endpoints kept in memory by a server that serves many callers
# (the hosted MCP server); None for the package, which keeps them in its cache.
RECENT_RESPONSES: memory_model.RecentResponses | None = None


# The tickers a key's plan does not cover (the Free plan covers a limited set, of which FinancialModelingPrep
# publishes no list), by a hash of the key, the ticker and the endpoints it was refused for, with when and why.
# The endpoints that follow the plan's list of tickers refuse such a ticker together, so once one of them is
# refused no other is asked; any other endpoint answers for itself. Only the fact that a plan refuses a ticker is
# kept, in memory of the process, so nothing of the data and of no key.
REFUSED_TICKERS: dict[str, tuple[float, str]] = {}
REFUSED_TICKER_SECONDS = 6 * 60 * 60
REFUSED_TICKERS_MAXIMUM = 4096


def refused_ticker_key(url: str) -> str | None:
    """
    The key of the ticker and API key of a request in the memory of refused tickers.

    Args:
        url (str): The request URL.

    Returns:
        str | None: The hash of the key and the ticker, or None for a request without
            either, such as a batch of tickers.
    """
    query = parse_qs(urlparse(url).query)
    ticker = query.get("symbol", [""])[0]
    api_key = query.get("apikey", [""])[0]

    if not ticker or not api_key:
        return None

    # The endpoints that follow the plan's list of tickers refuse a ticker together; any other
    # endpoint answers for itself (the Free plan answers the profile of more tickers).
    scope = "list" if plan_model.follows_free_plan_list(url) else urlparse(url).path

    return hashlib.sha256(f"{api_key}|{ticker.upper()}|{scope}".encode()).hexdigest()


def refused_reason(refused_key: str | None) -> str | None:
    """
    Args:
        refused_key (str | None): The key from refused_ticker_key.

    Returns:
        str | None: Why the plan of the key refused the ticker within REFUSED_TICKER_SECONDS,
            or None when it did not.
    """
    refused = REFUSED_TICKERS.get(refused_key) if refused_key else None

    if refused is None or time.monotonic() - refused[0] >= REFUSED_TICKER_SECONDS:
        return None

    return refused[1]


def keep_refused_ticker(refused_key: str | None, reason: str) -> None:
    """
    Args:
        refused_key (str | None): The key from refused_ticker_key of a ticker the plan refused.
        reason (str): The refusal, as the column of the answer names it.
    """
    if refused_key is None:
        return

    if len(REFUSED_TICKERS) >= REFUSED_TICKERS_MAXIMUM:
        REFUSED_TICKERS.pop(next(iter(REFUSED_TICKERS)), None)

    REFUSED_TICKERS[refused_key] = (time.monotonic(), reason)


def outside_plan(recent_key: str | None, column: str) -> pd.DataFrame:
    """
    The answer for a request the plan of the API key does not cover, which the key's plan will
    refuse again: it is reported as a failed request and, where recent responses are kept, kept
    for the key like an answer, so a session does not spend requests on it again.

    Args:
        recent_key (str | None): The key of the request in the recent responses, if kept.
        column (str): The marker column of the empty frame, e.g. "PREMIUM QUERY PARAMETER".

    Returns:
        pd.DataFrame: The empty frame with the marker column.
    """
    error_model.report_request_failure()
    refused = pd.DataFrame(columns=[column])

    if recent_key is not None and RECENT_RESPONSES is not None:
        RECENT_RESPONSES.keep(recent_key, refused)

    return refused


def keep_recent_responses(ttl_seconds: int = 900, maximum: int = 512) -> None:
    """
    Keeps the answers of the statements, daily prices, dividends, splits and profile in memory
    for a while, per API key, so calculations of one session that ask for the same data of the
    same company do not request it from FinancialModelingPrep again. The key is part of what
    identifies an answer, so one subscriber's data is never given to another.

    Args:
        ttl_seconds (int): How long an answer is kept. Defaults to 900.
        maximum (int): The most answers kept. Defaults to 512.
    """
    global RECENT_RESPONSES  # noqa: PLW0603

    RECENT_RESPONSES = memory_model.RecentResponses(ttl_seconds, maximum)


def get_financial_data(
    url: str,
    sleep_timer: bool = True,
    raw: bool = False,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Collects the financial data from the FinancialModelingPrep API. This is a
    separate function to properly segregate the different types of errors that can occur.

    Args:
        url (str): The url to retrieve the data from.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
            if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to True.
        raw (bool): Whether to return the raw JSON data. Defaults to False.
        user_subscription (str): The subscription type of the user. Defaults to "Free". Used to determine retry logic
            on rate limits.

    Returns:
        pd.DataFrame or dict: A DataFrame containing the financial data, or a dictionary if raw=True.
            Returns an empty DataFrame with specific column names indicating errors like 'LIMIT REACH',
            'INVALID API KEY', etc., in case of API issues.
    """
    url = to_financial_modeling_prep_symbols(url)
    error_retry_counter = 0
    limit_retry_counter = 0

    recent_key = None
    refused_key = refused_ticker_key(url)

    # An endpoint the Free plan does not include is refused whatever the ticker, so it is not requested.
    if is_known_free_key(url) and (
        required_plan := plan_model.plan_for_restricted_endpoint(url)
    ):
        restricted = outside_plan(None, "EXCLUSIVE ENDPOINT")
        restricted.attrs["plan"] = required_plan

        return restricted

    if is_known_free_key(url) and (
        longer_history_plan := plan_model.plan_for_longer_history(url)
    ):
        too_far_back = outside_plan(None, "SPECIAL ENDPOINT")
        too_far_back.attrs["plan"] = longer_history_plan
        too_far_back.attrs["history"] = True

        return too_far_back

    # A ticker the plan does not cover is not requested: the Free plan covers a fixed list, and any
    # plan's refusal of a ticker is kept for the key and the endpoints it applies to.
    requested_ticker = parse_qs(urlparse(url).query).get("symbol", [""])[0]

    remembered = refused_reason(refused_key)
    if remembered or (
        is_known_free_key(url)
        and requested_ticker
        and (
            (
                plan_model.follows_free_plan_list(url)
                and not plan_model.is_covered_by_free_plan(requested_ticker)
            )
            or (
                urlparse(url).path == "/stable/profile"
                and plan_model.is_listed_outside_us(requested_ticker)
            )
        )
    ):
        error_model.report_request_failure()

        return pd.DataFrame(columns=[remembered or "PREMIUM QUERY PARAMETER"])

    if RECENT_RESPONSES is not None and memory_model.is_stable_endpoint(url):
        recent_key = RECENT_RESPONSES.key(url, raw)
        recent = RECENT_RESPONSES.recall(recent_key)

        if recent is not None:
            # A request the plan does not cover is as much a failure the second time.
            if isinstance(recent, pd.DataFrame) and recent.empty:
                error_model.report_request_failure()

            return recent

    while True:
        try:
            response = get_request(url, timeout=60)
            response.raise_for_status()

            # FinancialModelingPrep also answers an invalid key, a rate limit or a plan
            # restriction with status 200 and {"Error Message": ...}, which is classified
            # below like the same message sent with an error status, so it is retried or
            # reported rather than read as data, and never cached.
            if (
                response.text.lstrip().startswith("{")
                and "Error Message" in response.text
            ):
                raise requests.exceptions.HTTPError(response=response)

            answer = (
                response.json()
                if raw
                else pd.read_json(StringIO(response.text), dtype=IDENTIFIER_DTYPES)
            )

            if recent_key is not None and len(answer) > 0:
                RECENT_RESPONSES.keep(recent_key, answer)

            return answer

        except (requests.exceptions.HTTPError, ValueError) as e:
            error_message = (
                e.response.text
                if isinstance(e, requests.exceptions.HTTPError)
                and e.response is not None
                else ""
            )

            if "Premium Query Parameter" in error_message:
                if "value set for 'symbol'" in error_message:
                    keep_refused_ticker(refused_key, "PREMIUM QUERY PARAMETER")

                return outside_plan(recent_key, "PREMIUM QUERY PARAMETER")
            if (
                "Exclusive Endpoint" in error_message
                or "Restricted Endpoint" in error_message
            ):
                return outside_plan(recent_key, "EXCLUSIVE ENDPOINT")
            if "Special Endpoint" in error_message:
                return outside_plan(recent_key, "SPECIAL ENDPOINT")
            if "Premium Endpoint" in error_message:
                return outside_plan(recent_key, "SPECIAL ENDPOINT")
            if "Bandwidth Limit Reach" in error_message:
                return _unanswered(url, "BANDWIDTH LIMIT REACH")
            if "Limit Reach" in error_message:
                if (
                    sleep_timer
                    and limit_retry_counter < RETRY_LIMIT
                    and user_subscription != "Free"
                ):
                    time.sleep(determine_retry_delay(limit_retry_counter))
                    limit_retry_counter += 1
                    continue

                return _unanswered(url, "LIMIT REACH")
            if "US stocks only" in error_message:
                keep_refused_ticker(refused_key, "US STOCKS ONLY")
                error_model.report_request_failure()
                return pd.DataFrame(columns=["US STOCKS ONLY"])

            if "Invalid API KEY." in error_message:
                return _unanswered(url, "INVALID API KEY")

            status_code = (
                e.response.status_code
                if isinstance(e, requests.exceptions.HTTPError)
                and e.response is not None
                else None
            )

            # A symbol or page the source does not know is no data for this request, which
            # check_for_error_messages reports per ticker, rather than an unrecognised error.
            if (
                status_code == requests.codes.not_found
                or "not found" in error_message.lower()
            ):
                error_model.report_request_failure()
                return pd.DataFrame(columns=["NO DATA"])

            if (
                status_code in TRANSIENT_STATUS_CODES
                and error_retry_counter < TRANSIENT_RETRY_LIMIT
            ):
                time.sleep(determine_retry_delay(error_retry_counter))
                error_retry_counter += 1
                continue

            if status_code == requests.codes.too_many_requests:
                # A 429 without FMP's own "Limit Reach" message is still a rate limit, which
                # the callers report as one.
                return _unanswered(url, "LIMIT REACH")

            if status_code in TRANSIENT_STATUS_CODES:
                _log_server_error(
                    status_code,
                    "Financial Modeling Prep answered HTTP %s after %s attempts, so no "
                    "data could be collected. The service is likely down for a moment; "
                    "please try again later.",
                    status_code,
                    error_retry_counter + 1,
                )
                error_model.report_request_failure()
                return _request_failed(f"HTTP {status_code}")

            if not isinstance(e, requests.exceptions.HTTPError):
                # The body could not be read as JSON: an error page (HTML) or a cut-off answer.
                _log_server_error(
                    "not json",
                    "Financial Modeling Prep answered with something other than JSON (%s), "
                    "so no data could be collected.",
                    e,
                )
                error_model.report_request_failure()
                return _request_failed("an answer other than JSON")

            # Anything that is not one of the messages above is not retryable, without this the loop would fall through and hammer the endpoint indefinitely.  # noqa: E501
            # An HTTP error without a body reads as its URL, which carries the API key.
            logger.error(
                "The request to Financial Modeling Prep failed with an unrecognised error: %s",
                redact_credentials(str(error_message or e)),
            )

            error_model.report_request_failure()
            return _request_failed(
                f"HTTP {status_code}" if status_code else "an unrecognised error"
            )

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ):
            # A read timeout or a response cut off halfway is retried a few times, and
            # then reported for this request only, so it does not abort the other
            # tickers fetched alongside it.
            if error_retry_counter >= TRANSIENT_RETRY_LIMIT:
                _log_server_error(
                    "timeout",
                    "Financial Modeling Prep did not answer in full after %s attempts (a "
                    "timeout or a cut-off answer), so no data could be collected. Please try "
                    "again later.",
                    error_retry_counter + 1,
                )
                error_model.report_request_failure()
                return _request_failed("a timeout or a cut-off answer")

            time.sleep(determine_retry_delay(error_retry_counter))
            error_retry_counter += 1

        except requests.exceptions.SSLError:
            # A certificate error fails the same way on every attempt (get_request does not
            # retry unverified when the URL carries a key), so it is reported at once.
            error_model.report_request_failure()
            return pd.DataFrame(columns=["NO ERRORS"])

        except (
            MaxRetryError,
            requests.exceptions.ConnectionError,
        ):
            # A refused connection or a failed DNS lookup is retried a few times, then
            # reported, so being offline does not block for minutes per request.
            if error_retry_counter >= TRANSIENT_RETRY_LIMIT:
                error_model.report_request_failure()
                return pd.DataFrame(columns=["NO ERRORS"])

            time.sleep(determine_retry_delay(error_retry_counter))
            error_retry_counter += 1


# The error frames of get_financial_data that a later request may not get: a rate limit
# or a failed connection, as opposed to a plan restriction, which answers the same each time.
TEMPORARY_FAILURES = (
    "LIMIT REACH",
    "BANDWIDTH LIMIT REACH",
    "REQUEST FAILED",
    "NO ERRORS",
)


def _failed_temporarily(response) -> bool:
    """
    Whether a response of `get_financial_data` is an error frame for a temporary failure.

    Args:
        response: The response, a DataFrame for an error and JSON data otherwise.

    Returns:
        bool: True for a rate limit or a failed request, False for data or a plan restriction.
    """
    return isinstance(response, pd.DataFrame) and any(
        column in TEMPORARY_FAILURES for column in response.columns
    )


PLAN_RESTRICTION_MESSAGES = (
    "PREMIUM QUERY PARAMETER",
    "EXCLUSIVE ENDPOINT",
    "NO DATA",
    "BANDWIDTH LIMIT REACH",
    "INVALID API KEY",
    "LIMIT REACH",
)


# The plan of each API key whose plan was determined in this process, by a hash of the key. What the plan
# does not include is only left unrequested for a key known to be on the Free plan; where the plan is not
# known (a call that is not told it), the request is made.
KEY_PLANS: dict[str, str] = {}


def remember_key_plan(api_key: str, plan: str, invalid_key: bool) -> None:
    """
    Keeps the plan of an API key for the requests of this process.

    Args:
        api_key (str): The API key.
        plan (str): The plan the probe of the key found, "Free" or a paid one.
        invalid_key (bool): Whether the key was refused, which says nothing about its plan.
    """
    if api_key and not invalid_key:
        KEY_PLANS[hashlib.sha256(api_key.encode()).hexdigest()] = plan


def is_known_free_key(url: str) -> bool:
    """
    Whether the API key of a request is known to be on the Free plan.

    Args:
        url (str): The request URL.

    Returns:
        bool: True when the plan of the key was determined and is the Free plan.
    """
    return is_free_plan_key(parse_qs(urlparse(url).query).get("apikey", [""])[0])


def is_free_plan_key(api_key: str | None) -> bool:
    """
    Whether an API key is known to be on the Free plan.

    Args:
        api_key (str | None): The FinancialModelingPrep API key.

    Returns:
        bool: True when the plan of the key was determined and is the Free plan.
    """
    return bool(api_key) and (
        KEY_PLANS.get(hashlib.sha256(api_key.encode()).hexdigest()) == "Free"
    )


def determine_subscription_plan(api_key: str) -> tuple[str, bool]:
    """
    Probe the API key to establish which FinancialModelingPrep plan it belongs to.

    The plan governs the sleep timer and several other decisions, so it is needed
    before any real request is made. Because the answer only changes when a
    subscription changes, it is cached briefly rather than probed on every single
    Toolkit or Discovery construction. The key itself is never stored: the cache
    entry is identified by a digest of it, so two processes using the same key share
    the answer while the key stays out of the database.

    Args:
        api_key (str): The FinancialModelingPrep API key to probe.

    Returns:
        tuple[str, bool]: The plan ("Premium" or "Free"), and whether the key was
            rejected as invalid.
    """
    cache = get_active_cache()
    entity = hashlib.sha256(api_key.encode()).hexdigest()[:16] if api_key else "no_key"

    if cache is not None:
        cached_plan = cache.get(
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset="subscription_plan",
            entity=entity,
        )

        if cached_plan is not None:
            remember_key_plan(api_key, cached_plan["plan"], cached_plan["invalid_key"])

            return cached_plan["plan"], cached_plan["invalid_key"]

    # A probe rather than a data request: AAPL is no ticker of the user's, so a refusal is
    # reported by the caller as a fact about the key, not as data missing from an answer.
    with error_model.probe_requests():
        determine_plan = get_financial_data(
            url=f"https://financialmodelingprep.com/stable/income-statement?symbol=AAPL&apikey={api_key}&limit=10",
            sleep_timer=False,
            user_subscription="Free",
        )

    plan = "Premium"
    invalid_key = False
    determined = True

    for option in PLAN_RESTRICTION_MESSAGES:
        if option in determine_plan:
            invalid_key = option == "INVALID API KEY"
            plan = "Free"
            break
    else:
        if determine_plan.empty:
            # A failed request (a timeout, a server error, no connection) says nothing
            # about the plan. Only statements coming back show the key is a paid one, so
            # until then the key is treated as a Free one: a Free key treated as a paid
            # one would request more than it may and wait out rate limits for minutes.
            plan = "Free"
            determined = False
            logger.warning(
                "The Financial Modeling Prep plan could not be determined (%s), so the "
                "limits of the Free plan apply to this session.",
                ", ".join(map(str, determine_plan.columns)) or "no response",
            )

    # A rate limited, failed or unanswered probe says nothing about the plan, so it is not stored.
    if (
        determined
        and "LIMIT REACH" not in determine_plan
        and "NO DATA" not in determine_plan
    ):
        remember_key_plan(api_key, plan, invalid_key)

    if (
        cache is not None
        and determined
        and "LIMIT REACH" not in determine_plan
        and "NO DATA" not in determine_plan
    ):
        cache.set(
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset="subscription_plan",
            entity=entity,
            data={"plan": plan, "invalid_key": invalid_key},
        )

    return plan, invalid_key


# The Free plan returns the latest five periods of a statement; a start date further back than that
# (with a margin for the history a calculation fetches ahead of it) leaves the answer starting later.
FREE_PERIOD_LIMIT = 5
FREE_PERIOD_MARGIN = 3


# What the answer says besides the limit itself: the plan that lifts it (the annual statements of the
# Premium plan go back up to 30 years) and that statements gathered elsewhere differ in their basis.
COLLECTED_ELSEWHERE = (
    "Figures collected elsewhere, such as from annual reports, are not on the same basis as "
    "these statements."
)
PREMIUM_HISTORY = (
    " The Premium plan returns up to 30 years of annual statements in the same call."
)

# The years of annual statements a paid plan holds, by the plan that stops there (Starter and
# Premium, according to the plans of FinancialModelingPrep).
PLAN_HISTORY_PERIODS = {5: "Starter", 30: "Premium"}


def report_paid_plan_history(periods: int, start_date: str | None) -> None:
    """
    Reports that FinancialModelingPrep returned as many annual periods of a statement as a paid plan
    holds, while the start date asks for more, once within `log_server_errors_once`. A company with
    a shorter history returns as many by itself, so the message says what the plan holds rather than
    that it cut the answer short.

    Args:
        periods (int): The number of annual periods returned, a key of PLAN_HISTORY_PERIODS.
        start_date (str | None): The start date that asked for more.
    """
    logged = _server_errors_logged.get()

    if logged is not None:
        if "PLAN HISTORY" in logged:
            return
        logged.add("PLAN HISTORY")

    logger.warning(
        "Financial Modeling Prep returned %s annual periods of a financial statement, as far back as "
        "the %s plan goes, so the answer may start later than the start date asks for. %s%s Consider "
        "upgrading your plan to a higher plan. You can get 15%% off by using the following "
        "affiliate link which also supports the project: https://www.jeroenbouma.com/fmp",
        periods,
        PLAN_HISTORY_PERIODS[periods],
        COLLECTED_ELSEWHERE,
        PREMIUM_HISTORY if PLAN_HISTORY_PERIODS[periods] == "Starter" else "",
        extra=logger_model.QUALIFIES_ANSWER,
    )


def report_yahoo_history(
    periods: int, period: str, first_period: str, start_date: str
) -> None:
    """
    Reports that the statements of Yahoo Finance, which stands in where FinancialModelingPrep
    returns none, start later than the start date, once within `log_server_errors_once`. Yahoo
    Finance holds only the latest four annual or five quarterly statements.

    Args:
        periods (int): The number of periods returned.
        period (str): The period of the statements, "quarter" or "annual".
        first_period (str): The first period returned.
    """
    logged = _server_errors_logged.get()

    if logged is not None:
        if "YAHOO HISTORY" in logged:
            return
        logged.add("YAHOO HISTORY")

    logger.warning(
        "Yahoo Finance returns only the latest %s %s periods of a financial statement, so the answer "
        "starts in %s, whatever the start date asks for. %s",
        periods,
        "quarterly" if period == "quarter" else "annual",
        first_period,
        COLLECTED_ELSEWHERE,
        extra=logger_model.QUALIFIES_ANSWER,
    )


def report_free_plan_history(period: str, start_date: str | None) -> None:
    """
    Reports that the Free plan of FinancialModelingPrep returns fewer periods of a statement than
    the start date asks for, once within `log_server_errors_once`: FinancialModelingPrep itself says
    nothing about it. Where to get a higher plan follows for users of the package, which the MCP server
    replaces with how to use the key of a higher plan.

    Args:
        period (str): The frequency of the statement, "annual" or "quarter".
        start_date (str | None): The start date that asked for more.
    """
    logged = _server_errors_logged.get()

    if logged is not None:
        if "FREE PLAN HISTORY" in logged:
            return
        logged.add("FREE PLAN HISTORY")

    logger.warning(
        "The Free plan of Financial Modeling Prep returns the latest %s %s periods of a financial "
        "statement, so the answer starts later than the start date asks for. %s%s Consider upgrading "
        "your plan to a higher plan. You can get 15%% off by using the following affiliate link "
        "which also supports the project: https://www.jeroenbouma.com/fmp",
        FREE_PERIOD_LIMIT,
        "quarterly" if period == "quarter" else "annual",
        COLLECTED_ELSEWHERE,
        "" if period == "quarter" else PREMIUM_HISTORY,
        extra=logger_model.QUALIFIES_ANSWER,
    )


def get_financial_statement(
    ticker: str,
    statement: str = "",
    api_key: str = "",
    quarter: bool = False,
    start_date: str | None = None,
    sleep_timer: bool = True,
    user_subscription: str = "Free",
    fiscal_year_adjustments: dict | None = None,
) -> pd.DataFrame:
    """
    Retrieves financial statements (balance, income, or cash flow statements) for a single company ticker.

    Args:
        ticker (str): The company ticker.
        statement (str): The type of financial statement to retrieve. Can be "balance", "income", or "cash-flow".
        api_key (str): API key for the financial data provider.
        quarter (bool): Whether to retrieve quarterly data. Defaults to False (annual data).
        start_date (str | None): The start date to filter data with. Defaults to None.
        fiscal_year_adjustments (dict | None): A registry that collects every reporting period whose
            calendar label differs from its fiscal label, keyed by ticker. Defaults to None.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
            if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to True.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        pd.DataFrame: A DataFrame containing the financial statement data for the specified ticker.
                      The index represents the financial statement items, and the columns represent the dates/periods.
                      Returns an empty DataFrame if data retrieval fails or no data is found for the given parameters.
    """
    if statement == "balance":
        location = "balance-sheet-statement"
    elif statement == "income":
        location = "income-statement"
    elif statement == "cashflow":
        location = "cash-flow-statement"
    else:
        raise ValueError(
            "Please choose either 'balance', 'income', or "
            "'cashflow' for the statement parameter."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    period = "quarter" if quarter else "annual"

    periods_wanted = 5  # Default limit

    if start_date:
        if quarter:
            # Convert dates to period objects
            start_period = pd.Period(pd.to_datetime(start_date), freq="Q")
            end_period = pd.Period(pd.to_datetime(datetime.today()), freq="Q")

            # Calculate number of quarters between dates
            periods_wanted = (
                (end_period.year - start_period.year) * 4
                + (end_period.quarter - start_period.quarter)
                + 1
            )
        else:
            # Calculate number of years between dates
            start_year = pd.to_datetime(start_date).year
            end_year = pd.to_datetime(datetime.today()).year
            periods_wanted = end_year - start_year + 1

    # Ensure we don't exceed the API's limit; a Free plan gets the latest five periods.
    periods_to_fetch = (
        min(periods_wanted, 9999) if user_subscription != "Free" else FREE_PERIOD_LIMIT
    )

    url = (
        f"https://financialmodelingprep.com/stable/{location}"
        f"?symbol={ticker}&period={period}&apikey={api_key}&"
        f"limit={periods_to_fetch}"
    )

    financial_statement = get_financial_data(
        url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
    )

    # FinancialModelingPrep does not say that it returns fewer periods than the plan holds, so the
    # answer starts later than the start date without a word, unless it is said here (only where it
    # returned something). The current year has no annual statement yet and a calculation fetches
    # history before its start date, which a margin of a few years (or quarters) covers.
    if (
        not financial_statement.empty
        and user_subscription == "Free"
        and periods_wanted - FREE_PERIOD_LIMIT
        >= FREE_PERIOD_MARGIN * (4 if quarter else 1)
    ):
        report_free_plan_history(period, start_date)

    # A paid plan holds a fixed span of annual statements too (5 years on Starter, 30 on Premium),
    # and FinancialModelingPrep returns that many without saying that there are more.
    if (
        not financial_statement.empty
        and user_subscription != "Free"
        and not quarter
        and len(financial_statement) in PLAN_HISTORY_PERIODS
        and periods_wanted - len(financial_statement) >= FREE_PERIOD_MARGIN
    ):
        report_paid_plan_history(len(financial_statement), start_date)

    if not financial_statement.empty:
        financial_statement = financial_statement.drop("symbol", axis=1)

        period_end_dates = pd.to_datetime(financial_statement["date"])

        # The label below is a calendar period, so the actual last day of each fiscal period is
        # kept as a statistic (Period End Date): daily ratios apply a period's figures from that
        # day on and currency translation takes its closing and average rates from the fiscal
        # period it ends.
        financial_statement["periodEndDate"] = period_end_dates.dt.strftime("%Y-%m-%d")

        # A fiscal period is labelled with the calendar period holding most of it, at both frequencies, so yearly and quarterly output stay consistent, and identically to the Yahoo Finance path. The quarters FinancialModelingPrep reports as the fourth of their fiscal year end it, which puts quarters of different lengths (Kroger's 16, 12, 12 and 12 weeks) in order within their year.  # noqa: E501
        financial_statement["date"] = (
            helpers.convert_period_end_dates_to_calendar_periods(
                period_end_dates=period_end_dates,
                quarter=quarter,
                ticker=ticker,
                fiscal_year_adjustments=fiscal_year_adjustments,
                fiscal_year_ends=(
                    period_end_dates[financial_statement["period"] == "Q4"]
                    if quarter and "period" in financial_statement
                    else None
                ),
            )
        )

        # Two different fiscal periods can map onto one calendar period after a change of
        # fiscal year end, when the transition period is shorter than a quarter. Only the first
        # (most recent) is kept, which is reported since the other period's figures are then
        # missing from the output.
        fiscal_periods = period_end_dates.groupby(
            financial_statement["date"].to_numpy()
        ).unique()
        for calendar_period, end_dates in fiscal_periods.items():
            if len(end_dates) > 1:
                logger.warning(
                    "%s reports the fiscal periods ending %s in one calendar period (%s). Only "
                    "the period ending %s is kept.",
                    ticker,
                    ", ".join(str(pd.Timestamp(date).date()) for date in end_dates),
                    calendar_period,
                    pd.Timestamp(end_dates[0]).date(),
                )

        financial_statement = financial_statement.set_index("date").T

        if financial_statement.columns.duplicated().any():
            # Duplicate statements for one period are usually the same period reported twice,
            # so one copy can be dropped; a different fiscal period is reported above.
            financial_statement = financial_statement.loc[
                :, ~financial_statement.columns.duplicated()
            ]

    return financial_statement


# A Free plan receives only the latest dividend payments.
FREE_DIVIDEND_LIMIT = 5

# FMP rounds its dividend-adjusted prices to two decimals, which for a currency pair (1.1165
# becomes 1.12), a cryptocurrency or a share below a few dollars changes every daily return.
ADJUSTED_PRICE_ROUNDING = 0.005


def _unrounded_adjusted_close(
    close: pd.Series,
    adjusted_close: pd.Series,
    dividends: pd.Series | None,
    rounding: float = ADJUSTED_PRICE_ROUNDING,
) -> pd.Series:
    """
    The dividend-adjusted close without FMP's rounding to two decimals.

    With the dividends, the close is adjusted the way FMP and Yahoo Finance adjust it: every
    ex-dividend date multiplies the closes before it by one minus the dividend divided by
    the close of the day before, so the return of an ex-dividend day is Close / (Previous
    Close - Dividend) - 1. The prices only reach a year past the end date, so the result is
    then scaled to FMP's adjusted close, which holds the dividends up to today, with one factor
    fitted by least squares over every day: the level of a day agrees with FMP's to within its
    rounding whatever the end date, and the returns stay as they are. A factor fitted over
    every day rather than taken from the last day keeps the rounding of a single price out of
    the level. Without the dividends (not retrieved, or only some of them, such as the latest
    payments of a Free plan), FMP's adjusted close is kept, unless it
    only differs from the close by its rounding (no dividends in the range: currencies,
    cryptocurrencies, indices and shares that pay none), in which case it is the close.

    The formula is as follows, with the product over the E ex-dividend dates after the day, $$Dividend_e$$ the dividend,
    $$Previous Close_e$$ the close of the day before ex-dividend date e and the sums over every day:

    - Rebuilt = Close * prod(e=1..E, 1 - Dividend_e / Previous Close_e)
    - Factor = sum(FMP Adj Close * Rebuilt) / sum(Rebuilt^2)
    - Adj Close = Rebuilt * Factor

    Args:
        close (pd.Series): The split-adjusted close, unrounded.
        adjusted_close (pd.Series): FMP's dividend-adjusted close.
        dividends (pd.Series | None): Every split-adjusted dividend in the range on its
            ex-dividend date, or None when they were not all retrieved.
        rounding (float): The largest difference the rounding can make, in the units of
            the prices. Defaults to ADJUSTED_PRICE_ROUNDING.

    Returns:
        pd.Series: The adjusted close, empty where FMP's is.
    """
    if dividends is not None:
        rebuilt = helpers.dividend_adjusted_close(close, dividends).where(
            adjusted_close.notna()
        )

        # The prices end a year after the end date, so the dividends paid since are not in
        # the rebuilt close, while FMP's adjusted close holds every dividend up to today. The
        # two differ by one factor (plus FMP's rounding to cents), fitted by least squares over
        # every day, so the level is FMP's whatever the end date and the returns are unchanged.
        known = rebuilt.notna() & (rebuilt > 0)

        # Within FMP's rounding of the rebuilt close (no later dividends, or a currency pair
        # whose rounding is far larger than any factor) there is no factor to fit.
        if (
            not known.any()
            or ((adjusted_close - rebuilt)[known].abs() <= rounding * (1 + 1e-9)).all()
        ):
            return rebuilt

        factor = (adjusted_close[known] * rebuilt[known]).sum() / (
            rebuilt[known] ** 2
        ).sum()

        # Later dividends only lower the adjusted close, so a factor above one beyond the
        # rounding (FMP's adjusted close missing, replaced by the close) is no such factor.
        if 0 < factor <= 1 + rounding / rebuilt[known].min():
            return rebuilt * min(factor, 1.0)

        return rebuilt

    known = adjusted_close.notna() & close.notna()

    if ((adjusted_close - close)[known].abs() <= rounding * (1 + 1e-9)).all():
        return close.where(adjusted_close.notna())

    return adjusted_close


def _complete_older_dividends(
    ticker: str, dividends: pd.Series
) -> tuple[pd.Series, bool]:
    """
    Adds the dividends paid before the latest payments a Free plan receives, from Yahoo
    Finance, which reports them split-adjusted as FinancialModelingPrep's adjDividend is.
    Without them every earlier payment would count as no dividend at all in the dividend
    yield, total returns and dividend income.

    Args:
        ticker (str): The ticker the dividends belong to.
        dividends (pd.Series): The payments FinancialModelingPrep returned, indexed by a
            daily PeriodIndex.

    Returns:
        tuple[pd.Series, bool]: The earlier Yahoo Finance payments followed by the given
        ones and True, or the given ones and False (with a warning) when Yahoo Finance has
        none, so the caller knows the earlier payments are missing.
    """
    first_payment = dividends.index.min()

    # The older payments are an optional addition, so any failure counts as no history.
    older = yfinance_model.get_dividends(ticker)

    if not older.empty:
        older = older[older.index < first_payment]

    if older.empty:
        logger.warning(
            "No dividend data is available for %s before %s: the Free plan returns only the "
            "latest %s payments, so earlier dividends count as none.",
            ticker,
            first_payment,
            FREE_DIVIDEND_LIMIT,
        )
        return dividends, False

    return pd.concat([older, dividends]).sort_index(), True


def get_historical_data(
    ticker: str,
    api_key: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
    return_column: str = "Adj Close",
    include_dividends: bool = True,
    divide_ohlc_by: int | float | None = None,
    sleep_timer: bool = True,
    user_subscription: str = "Free",
):
    """
    Retrieves historical stock data for the given ticker from Financial Modeling Prep for a specified period.
    If start and/or end date are not provided, it defaults to 10 years from the current date.

    Note that when using a Free API key from FinancialModelingPrep it will be limited to 5 years.

    Args:
        ticker (str): The ticker symbol to retrieve data for.
        api_key (str): API key for the financial data provider.
        start (str, optional): A string representing the start date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None.
        end (str, optional): A string representing the end date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None.
        interval (str, optional): A string representing the interval to retrieve data for (e.g., '1d', '1wk').
            Defaults to '1d'. Note: FMP only supports daily data for this endpoint, 'yearly' and 'quarterly'
            will be converted to '1d'.
        return_column (str, optional): A string representing the column to use for return calculations.
            Defaults to 'Adj Close'.
        include_dividends (bool, optional): A boolean representing whether to include dividends in the
            historical data. Defaults to True.
        divide_ohlc_by (int | float | None, optional): A value to divide the OHLC data by.
            This is useful if the OHLC data is presented in percentages or similar. Defaults to None.
        sleep_timer (bool, optional): Whether to set a sleep timer when the rate limit is reached. Note that this
            only works if you have a Premium subscription (Starter or higher) from FinancialModelingPrep.
            Defaults to True.
        user_subscription (str): The subscription type of the user. Defaults to "Free". Used to determine retry logic
            on rate limits.

    Raises:
        ValueError: If the start date is after the end date.

    Returns:
        pd.DataFrame: A pandas DataFrame object containing the historical stock data for the given ticker.
                      The index of the DataFrame is the date of the data and the columns include OHLC, Volume,
                      Dividends (if requested), Return, and Cumulative Return.
                      Returns an empty DataFrame if data retrieval fails or no data is found for the given parameters.
                      When the adjusted close or the dividends could not be retrieved because of a rate limit
                      or a failed request, the frame's attrs hold "incomplete": True. Dividends that could not
                      be retrieved are NaN, unknown rather than none; a share that pays none has 0.
    """
    # Additional data is collected to ensure return calculations are correct
    end_date_value = (
        datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1 * 365)
        if end is not None
        else datetime.today()
    )

    if start is not None:
        # Additional data is collected to ensure return calculations are correct
        start_date_value = datetime.strptime(start, "%Y-%m-%d") - timedelta(
            days=1 * 365
        )

        if start_date_value > end_date_value:
            raise ValueError(
                f"Start date ({start_date_value}) must be before end date ({end_date_value}))"
            )
    else:
        start_date_value = datetime.now() - timedelta(days=10 * 365)

        if start_date_value > end_date_value:
            start_date_value = end_date_value - timedelta(days=10 * 365)

    end_date_string = end_date_value.strftime("%Y-%m-%d")
    start_date_string = start_date_value.strftime("%Y-%m-%d")

    if interval in ["yearly", "quarterly"]:
        interval = "1d"

    historical_data_url = (
        f"https://financialmodelingprep.com/stable/historical-price-eod/full"
        f"?symbol={ticker}&apikey={api_key}&from={start_date_string}&to={end_date_string}"
    )

    # The stable EOD endpoint no longer returns an adjusted close, so the dividend adjusted variant is queried separately to obtain it.  # noqa: E501
    adjusted_data_url = (
        f"https://financialmodelingprep.com/stable/historical-price-eod/dividend-adjusted"
        f"?symbol={ticker}&apikey={api_key}&from={start_date_string}&to={end_date_string}"
    )

    dividend_url = (
        f"https://financialmodelingprep.com/stable/dividends"
        f"?symbol={ticker}&apikey={api_key}&limit={'99999' if user_subscription != 'Free' else FREE_DIVIDEND_LIMIT}"
    )

    try:
        historical_data = get_financial_data(
            url=historical_data_url,
            sleep_timer=sleep_timer,
            raw=True,
            user_subscription=user_subscription,
        )

        historical_data = pd.DataFrame(historical_data).set_index("date")
    except (HTTPError, KeyError, ValueError, URLError, RemoteDisconnected):
        # An error frame is passed on as is. Anything else, such as an error message
        # as JSON or records without dates, is no data: building a frame from it again
        # would raise inside this handler.
        return (
            historical_data
            if isinstance(historical_data, pd.DataFrame)
            else pd.DataFrame()
        )

    historical_data = historical_data.sort_index()

    # Compared on the calendar day of each bar: the bars are timestamps such as
    # "2024-01-02 09:30:00", which a slice up to the date "2024-01-02" leaves out, so the
    # bars of the end date would not count and a window of a single day would be empty.
    bar_dates = pd.to_datetime(historical_data.index).normalize()

    if (
        not historical_data.empty
        and not (
            (bar_dates >= pd.Timestamp(start_date_string))
            & (bar_dates <= pd.Timestamp(end_date_string))
        ).any()
    ):
        # A range without a trading day of the ticker (see yfinance_model.get_historical_data),
        # reported by historical_model.get_historical_data when it is the range asked for.
        logger.debug(
            "No prices of %s from %s to %s.", ticker, start_date_string, end_date_string
        )
        return pd.DataFrame()

    historical_data.index = pd.to_datetime(historical_data.index)
    historical_data.index = pd.DatetimeIndex(historical_data.index).to_period(freq="D")

    historical_data = historical_data.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "adjClose": "Adj Close",
            "volume": "Volume",
        }
    )

    # Set when the adjusted close or the dividends could not be retrieved for a reason that
    # passes (see _failed_temporarily), so the caller can return the prices without caching.
    incomplete = False
    adjusted_data = None
    adjusted_failed = False

    # An index, currency pair, coin or commodity pays no dividends: its adjusted close is its
    # close, and neither is requested.
    pays_dividends = not currencies_model.is_index_or_pair(ticker)

    if pays_dividends:
        try:
            adjusted_data = get_financial_data(
                url=adjusted_data_url,
                sleep_timer=sleep_timer,
                raw=True,
                user_subscription=user_subscription,
            )

            adjusted_data = pd.DataFrame(adjusted_data).set_index("date")
            adjusted_data.index = pd.to_datetime(adjusted_data.index).to_period(
                freq="D"
            )
            adjusted_data = adjusted_data[~adjusted_data.index.duplicated(keep="first")]

            historical_data["Adj Close"] = adjusted_data["adjClose"]
        except (HTTPError, KeyError, ValueError, URLError, RemoteDisconnected) as error:
            incomplete = not isinstance(
                error, (KeyError, ValueError)
            ) or _failed_temporarily(adjusted_data)
            adjusted_failed = True
            historical_data["Adj Close"] = historical_data["Close"]
    else:
        historical_data["Adj Close"] = historical_data["Close"]

    historical_data = historical_data[
        ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    ]

    # Without every dividend in the range, a dividend-adjusted close rebuilt from the close would leave out the missing payments (all of them when the request failed), so FMP's adjusted close is kept instead.  # noqa: E501
    dividends_complete = True

    if include_dividends and not pays_dividends:
        historical_data["Dividends"] = 0
    elif include_dividends:
        dividends = None

        try:
            dividends = get_financial_data(
                url=dividend_url,
                sleep_timer=sleep_timer,
                raw=True,
                user_subscription=user_subscription,
            )

            try:
                dividends_df = pd.DataFrame(dividends).set_index("date")

                if not dividends_df.empty:
                    dividends_df.index = pd.to_datetime(dividends_df.index)
                    dividends_df.index = pd.DatetimeIndex(dividends_df.index).to_period(
                        freq="D"
                    )
                    # An ordinary and a special dividend with the same ex-dividend date (such as Airbus in 2024 and 2025) are two records that are both paid, so they are added up; only a record that is served twice is one payment. Keeping one record per date would leave out the other dividend and its order in the response would decide which.  # noqa: E501
                    dividends_df = dividends_df[
                        ~dividends_df.reset_index().duplicated().to_numpy()
                    ]

                    # The prices are split-adjusted, so the dividends are too: "dividend"
                    # is the amount as paid, which before a 4-for-1 split is four times
                    # the dividend per share of today.
                    paid = (
                        dividends_df[
                            (
                                "adjDividend"
                                if "adjDividend" in dividends_df
                                else "dividend"
                            )
                        ]
                        .groupby(level=0)
                        .sum()
                    )

                    if (
                        user_subscription == "Free"
                        and len(paid) >= FREE_DIVIDEND_LIMIT
                        and paid.index.min() > historical_data.index.min()
                    ):
                        paid, dividends_complete = _complete_older_dividends(
                            ticker, paid
                        )

                    # The history of the dividends covers the whole listing, so only its payments in
                    # the range are matched to the days. A day without a payment is 0 when the
                    # history is complete; otherwise it is unknown and stays NaN.
                    dividends_on_days = paid.reindex(historical_data.index)
                    if dividends_complete:
                        dividends_on_days = dividends_on_days.fillna(0)
                    historical_data["Dividends"] = dividends_on_days
                else:
                    historical_data["Dividends"] = 0
            except KeyError:
                # No records at all is a share without dividends, an error frame (a rate
                # limit, a failed request) dividends that are unknown, NaN rather than 0, so
                # a share that pays does not read as one that does not. FMP's adjusted close
                # holds whatever dividends there are either way.
                incomplete = incomplete or _failed_temporarily(dividends)
                dividends_complete = False
                historical_data["Dividends"] = (
                    np.nan if isinstance(dividends, pd.DataFrame) else 0
                )
        except (HTTPError, URLError, RemoteDisconnected):
            incomplete = True
            dividends_complete = False
            historical_data["Dividends"] = np.nan

    if divide_ohlc_by:
        # NaN divided by divide_ohlc_by is fine, so those warnings are ignored. In case
        # tickers are presented in percentages or similar; the dividends are divided as
        # well, so a dividend yield (dividend / close) is unaffected.
        with np.errstate(divide="ignore", invalid="ignore"):
            historical_data = historical_data.div(divide_ohlc_by)

    historical_data = historical_data.loc[
        ~historical_data.index.duplicated(keep="first")
    ]

    # Without FMP's adjusted close the close is adjusted with the dividends, so only without
    # them as well do the returns leave the dividends out.
    if adjusted_failed and not (include_dividends and dividends_complete):
        logger.warning(
            "No adjusted close data found for %s, so its returns use the unadjusted close "
            "and do not include dividends.",
            ticker,
        )

    if "Adj Close" in historical_data:
        historical_data["Adj Close"] = _unrounded_adjusted_close(
            historical_data["Close"],
            historical_data["Adj Close"],
            (
                historical_data.get("Dividends")
                if include_dividends and dividends_complete
                else None
            ),
            # The prices may have been divided, e.g. from percentages.
            rounding=ADJUSTED_PRICE_ROUNDING / (divide_ohlc_by or 1),
        )

    historical_data = helpers.enrich_historical_data(
        historical_data=historical_data,
        start=start,
        end=end,
        return_column=return_column,
    )

    if incomplete:
        historical_data.attrs["incomplete"] = True

    return historical_data


def get_intraday_data(
    ticker: str,
    api_key: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1hour",
    return_column: str = "Close",
    sleep_timer: bool = True,
    user_subscription: str = "Free",
    exchange_timezone: str | None = None,
):
    """
    Retrieves intraday stock data for the given ticker from Financial Modeling Prep for a specified period.
    If start and/or end date are not provided, it defaults to 5 days from the current date.

    Note that when using a Free API key from FinancialModelingPrep it will be limited to 5 days.

    Financial Modeling Prep times each bar of a listing in the local time of its exchange (09:30 for the open in New
    York, 09:00 in Amsterdam), and the bars of an instrument without an exchange session, such as a cryptocurrency,
    a currency pair or a commodity, in New York time. With that time zone the bars are put on one clock, UTC, so the
    bars of different tickers line up by the moment they traded, and the start and end date are UTC days. Each bar is
    labelled with the minute it starts, also for hourly bars, which start at 09:30 in New York.

    Args:
        ticker (str): The ticker symbol to retrieve data for.
        api_key (str): API key for the financial data provider.
        start (str, optional): A string representing the start date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None (5 days ago).
        end (str, optional): A string representing the end date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None (today).
        interval (str, optional): A string representing the interval to retrieve data for (e.g., '1min', '1hour').
            Defaults to '1hour'. Valid intervals are '1min', '5min', '15min', '30min', '1hour', '4hour'.
        return_column (str, optional): A string representing the column to use for return calculations.
            Defaults to 'Close'.
        sleep_timer (bool, optional): Whether to set a sleep timer when the rate limit is reached. Note that
            this only works if you have a Premium subscription (Starter or higher) from FinancialModelingPrep.
                Defaults to True.
        user_subscription (str): The subscription type of the user. Defaults to "Free". Used to determine retry logic
            on rate limits.
        exchange_timezone (str | None, optional): The IANA time zone the bars are timed in, such as
            "America/New_York" (see historical_model.get_bar_timezone). Defaults to None, which leaves the bars in the
            exchange's local time.

    Raises:
        ValueError: If the start date is after the end date or if the interval is invalid.

    Returns:
        pd.DataFrame: A pandas DataFrame object containing the intraday stock data for the given ticker.
                      The index of the DataFrame is the minute each bar starts (as a Period object), in UTC when
                      the exchange's time zone is given, and the columns include OHLC, Volume, Log Return, and
                      Cumulative Return.
                      Returns an empty DataFrame if data retrieval fails or no data is found for the given parameters.
    """
    # Additional data is collected to ensure return calculations are correct
    end_date_value = (
        datetime.strptime(end, "%Y-%m-%d") if end is not None else datetime.today()
    )

    if start is not None:
        # Additional data is collected to ensure return calculations are correct
        start_date_value = datetime.strptime(start, "%Y-%m-%d")

        if start_date_value > end_date_value:
            raise ValueError(
                f"Start date ({start_date_value}) must be before end date ({end_date_value}))"
            )
    else:
        start_date_value = datetime.now() - timedelta(days=5)

        if start_date_value > end_date_value:
            start_date_value = end_date_value - timedelta(days=5)

    end_date_string = end_date_value.strftime("%Y-%m-%d")
    start_date_string = start_date_value.strftime("%Y-%m-%d")

    historical_data_url = (
        f"https://financialmodelingprep.com/stable/historical-chart/{interval}"
        f"?symbol={FUTURES_SYMBOLS.get(ticker.upper(), ticker)}"
        f"&from={(start_date_value - timedelta(days=1)).strftime('%Y-%m-%d')}"
        f"&to={(end_date_value + timedelta(days=1)).strftime('%Y-%m-%d')}&apikey={api_key}"
    )

    try:
        historical_data = get_financial_data(
            url=historical_data_url,
            sleep_timer=sleep_timer,
            raw=True,
            user_subscription=user_subscription,
        )

        historical_data = pd.DataFrame(historical_data).set_index("date")
    except (HTTPError, KeyError, ValueError, URLError, RemoteDisconnected):
        # An error frame is passed on as is. Anything else, such as an error message
        # as JSON or records without dates, is no data: building a frame from it again
        # would raise inside this handler.
        return (
            historical_data
            if isinstance(historical_data, pd.DataFrame)
            else pd.DataFrame()
        )

    historical_data = historical_data.sort_index()

    if interval not in ["1min", "5min", "15min", "30min", "1hour", "4hour"]:
        raise ValueError(
            f"Interval {interval} is not valid. It should be either 1min, 5min, 15min, 30min, 1hour or 4hour."
        )

    bar_times = pd.DatetimeIndex(pd.to_datetime(historical_data.index))

    if exchange_timezone:
        # A local time the clock skips or repeats when daylight saving time starts or ends
        # has no single instant, so such a bar (outside trading hours but for a coin) is left out.
        bar_times = bar_times.tz_localize(
            exchange_timezone, ambiguous="NaT", nonexistent="NaT"
        )
        historical_data = historical_data[bar_times.notna()]
        bar_times = bar_times[bar_times.notna()].tz_convert("UTC").tz_localize(None)

    # The days are asked a day wider on each side, as a UTC day starts and ends on another
    # day in the exchange's own time, and the bars are kept on the calendar day of their UTC
    # time: a slice up to the date "2024-01-02" would leave out the bars of that day itself.
    in_range = (bar_times.normalize() >= pd.Timestamp(start_date_string)) & (
        bar_times.normalize() <= pd.Timestamp(end_date_string)
    )

    if not in_range.any():
        if not historical_data.empty:
            logger.warning(
                "The given start and end date result in no data found for %s", ticker
            )
        return pd.DataFrame()

    historical_data = historical_data[in_range]
    bar_times = bar_times[in_range]

    # Each bar at the minute it starts: an hour would move New York's 09:30 bar to 09:00.
    historical_data.index = bar_times.to_period(freq="min")

    historical_data = historical_data.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )

    historical_data = historical_data[["Open", "High", "Low", "Close", "Volume"]]

    historical_data = historical_data.loc[
        ~historical_data.index.duplicated(keep="first")
    ]

    historical_data = helpers.enrich_historical_data(
        historical_data=historical_data,
        start=start,
        end=end,
        return_column=return_column,
    )

    return historical_data


def get_historical_statistics(ticker: str, api_key: str) -> pd.Series:
    """
    Retrieve statistics about each ticker's historical data. This is especially useful to understand why certain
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

    Please note that it follows the same format as the statistics retrieved from Yahoo Finance however not
    all information is available from FinancialModelingPrep and therefore some values will be NaN.

    Args:
        ticker (str): the ticker to retrieve statistics for.
        api_key (str): the API key to use to retrieve the data.

    Returns:
        pd.Series: A Sries containing the statistics for the given ticker.
    """
    profile, _ = get_profile(tickers=ticker, api_key=api_key)

    profile_df = pd.Series(
        [np.nan] * 9,
        index=[
            "Currency",
            "Symbol",
            "Exchange Name",
            "Instrument Type",
            "First Trade Date",
            "Regular Market Time",
            "GMT Offset",
            "Timezone",
            "Exchange Timezone Name",
        ],
        dtype=object,
    )

    if not profile.empty:
        profile = profile.loc[:, ticker]

        profile_df.loc["Currency"] = profile.loc["Currency"]
        profile_df.loc["Symbol"] = profile.loc["Symbol"]
        profile_df.loc["Exchange Name"] = profile.loc["Exchange"]
        # The IPO date is the first trading day the statistics name as the first trade date.
        profile_df.loc["First Trade Date"] = profile.loc["IPO Date"]

    return profile_df


@log_server_errors_once()
def get_revenue_segmentation(
    tickers: str | list[str],
    method: str = "",
    api_key: str = "",
    quarter: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    sleep_timer: bool = False,
    user_subscription: str = "Free",
    fiscal_year_adjustments: dict | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves revenue segmentation data (geographic or product) for one or multiple companies,
    and returns a DataFrame containing the data.

    The periods are labelled as the financial statements are, with the calendar period most of
    the fiscal period falls in, so a breakdown sits under the same year or quarter as the
    statement it splits up.

    Args:
        tickers (list[str] | str): A single ticker or a list of company tickers.
        method (str): The segmentation to retrieve, either "geographic" or "product".
        api_key (str): API key for the financial data provider.
        quarter (bool): Whether to retrieve quarterly data. Defaults to False (annual data).
        start_date (str): The start date to filter data with.
        end_date (str): The end date to filter data with: a fiscal period ending after it is left out.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
        if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to False.
        user_subscription (str): The subscription type of the user. Defaults to "Free".
        fiscal_year_adjustments (dict | None, optional): The registry of relabelled fiscal periods per ticker,
            filled as for the statements (see `helpers.convert_period_end_dates_to_calendar_periods`).
            Defaults to None.

    Returns:
        tuple[pd.DataFrame, list[str]]: A DataFrame containing the financial statement data and the list of
                      tickers without data. If only one ticker is provided, the
                      returned DataFrame will have a single column containing the data for that ticker. If multiple
                      tickers are provided, the returned DataFrame will have multiple columns, one for each ticker,
                      with the ticker symbol as the column name.
    """

    def worker(ticker):
        url = (
            f"https://financialmodelingprep.com/stable/{location}"
            f"?symbol={ticker}&period={period}&structure=flat&apikey={api_key}"
        )
        revenue_segmentation_json = get_financial_data(
            url=url,
            sleep_timer=sleep_timer,
            raw=True,
            user_subscription=user_subscription,
        )

        revenue_segmentation = pd.DataFrame()

        if not isinstance(revenue_segmentation_json, pd.DataFrame):
            try:
                for period_data in revenue_segmentation_json:
                    period_data_dict = {period_data["date"]: period_data["data"]}
                    revenue_segmentation = pd.concat(
                        [revenue_segmentation, pd.DataFrame(period_data_dict)], axis=1
                    )

                # Most recent period first, as the statements are, so that of two periods in
                # one calendar period the most recent is the one kept below.
                period_end_dates = pd.to_datetime(
                    pd.Series(revenue_segmentation.columns)
                )
                order = period_end_dates.sort_values(ascending=False).index
                revenue_segmentation = revenue_segmentation.iloc[:, order]
                period_end_dates = period_end_dates[order]

                # A fiscal period that ends after the end date was not over then (Apple's
                # fiscal 2025 ends in September 2025), as for the statements.
                if end_date:
                    known = (period_end_dates <= pd.Timestamp(end_date)).to_numpy()
                    revenue_segmentation = revenue_segmentation.loc[:, known]
                    period_end_dates = period_end_dates[known]

                # Labelled as the statements are: the calendar period holding most of the fiscal
                # period, with a period ending in the first days of a month counted in the month
                # before. That also gives a breakdown dated a day or two from its statement
                # (Johnson & Johnson's 2 January 2021 against 3 January 2021) the same label.
                labels = helpers.convert_period_end_dates_to_calendar_periods(
                    period_end_dates=period_end_dates,
                    quarter=quarter,
                    ticker=ticker,
                    fiscal_year_adjustments=fiscal_year_adjustments,
                )
                revenue_segmentation.columns = labels

                if revenue_segmentation.columns.duplicated().any():
                    # Two fiscal periods in one calendar period (after a change of fiscal year
                    # end): the most recent is kept, as for the statements.
                    for label in labels[labels.duplicated()].unique():
                        end_dates = period_end_dates[(labels == label)]
                        logger.warning(
                            "%s reports the %s segmentation of the fiscal periods ending %s in "
                            "one calendar period (%s). Only the period ending %s is kept.",
                            ticker,
                            method,
                            ", ".join(str(date.date()) for date in end_dates),
                            label,
                            end_dates.iloc[0].date(),
                        )
                    revenue_segmentation = revenue_segmentation.loc[
                        :, ~revenue_segmentation.columns.duplicated()
                    ]

                revenue_segmentation = revenue_segmentation.rename(index=naming)

                # A segment can be written in another case in some periods ("Services" and
                # "services"); those are one segment, under the first name it is given as
                # (so "iPhone" keeps its name). A period without the segment stays NaN.
                keys = [str(index).casefold() for index in revenue_segmentation.index]
                names: dict[str, str] = {}
                for key, index in zip(keys, revenue_segmentation.index, strict=True):
                    names.setdefault(key, str(index))
                revenue_segmentation = revenue_segmentation.groupby(keys).sum(
                    min_count=1
                )
                revenue_segmentation.index = [
                    names[key] for key in revenue_segmentation.index
                ]

                return ticker, revenue_segmentation, True
            except (KeyError, ValueError):
                return ticker, revenue_segmentation, False

        # An error frame rather than JSON; kept so the error reporting can inspect it.
        return ticker, revenue_segmentation_json, False

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if method == "geographic":
        location = "revenue-geographic-segmentation"
        naming = {
            "U S": "United States",
            "U": "United States",
            "C N": "China",
            "N O": "North America",
            "Non Us": "Non-US",
            "Americas Segment": "Americas",
            "Europe Segment": "Europe",
            "Greater China Segment": "Greater China",
            "Japan Segment": "Japan",
            "Rest of Asia Pacific Segment": "Rest of Asia Pacific",
            "Asia-Pacific": "Asia Pacific",
            "J P": "Japan",
            "North America Segment": "North America",
            "TAIWAN, PROVINCE OF CHINA": "Taiwan",
            "Segment, Geographical, Rest of the World, Excluding United States and United Kingdom": "Rest Of The World",
            "D E": "Germany",
        }
    elif method == "product":
        location = "revenue-product-segmentation"
        naming = {}
    else:
        raise ValueError(
            "Please choose either 'geographic' or 'product' for the method parameter."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    period = "quarter" if quarter else "annual"

    logger.info(
        "Obtaining %s segmentation data for %d ticker(s)", method, len(ticker_list)
    )
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    revenue_segmentation_dict: dict = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    revenue_segmentation_dict = error_model.check_for_error_messages(
        dataset_dictionary=revenue_segmentation_dict,
        required_subscription="Professional or Enterprise",
        user_subscription=user_subscription,
    )

    if revenue_segmentation_dict:
        revenue_segmentation_total = pd.concat(revenue_segmentation_dict, axis=0)

        try:
            revenue_segmentation_total = revenue_segmentation_total.astype(np.float64)
        except ValueError as error:
            logger.error(
                "Not able to convert DataFrame to float64 due to %s. This could result in"
                "issues when values are zero and is predominantly relevant for "
                "ratio calculations.",
                error,
            )

        revenue_segmentation_total = revenue_segmentation_total.sort_index(
            axis=1
        ).truncate(before=start_date, after=end_date, axis=1)

        if quarter:
            revenue_segmentation_total.columns = pd.PeriodIndex(
                revenue_segmentation_total.columns, freq="Q"
            )
        else:
            revenue_segmentation_total.columns = pd.PeriodIndex(
                revenue_segmentation_total.columns, freq="Y"
            )

        # Rows summing to zero have no data in this window, so drop them.
        revenue_segmentation_total = revenue_segmentation_total[
            revenue_segmentation_total.sum(axis=1) != 0
        ]

        return (
            revenue_segmentation_total,
            no_data,
        )

    return pd.DataFrame(), no_data


@log_server_errors_once()
def get_analyst_estimates(
    tickers: str | list[str],
    api_key: str = "",
    quarter: bool = False,
    start_date: str | None = None,
    rounding: int | None = 4,
    sleep_timer: bool = False,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves analyst estimates for one or multiple companies, and returns a DataFrame containing the data.

    This data contains the following estimates:
        - Estimated Revenue Low
        - Estimated Revenue High
        - Estimated Revenue Average
        - Estimated EBITDA Low
        - Estimated EBITDA High
        - Estimated EBITDA Average
        - Estimated EBIT Low
        - Estimated EBIT High
        - Estimated EBIT Average
        - Estimated Net Income Low
        - Estimated Net Income High
        - Estimated Net Income Average
        - Estimated SGA Expense Low
        - Estimated SGA Expense High
        - Estimated SGA Expense Average
        - Estimated EPS Low
        - Estimated EPS High
        - Estimated EPS Average
        - Number of Analysts Revenue
        - Number of Analysts EPS

    Args:
        tickers (list[str] | str): A single ticker or a list of company tickers.
        api_key (str): API key for the financial data provider.
        quarter (bool): Whether to retrieve quarterly data. Defaults to False (annual data).
        start_date (str): The start date to filter data with.
        rounding (int | None): The number of decimals to round the results to, or None for no
            rounding. Defaults to 4.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
        if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to False.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: A DataFrame containing the analyst estimates for all provided
            tickers and the list of tickers without data.
    """

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/analyst-estimates"
            f"?symbol={ticker}&period={period}&apikey={api_key}"
        )
        analyst_estimates = get_financial_data(
            url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
        )

        try:
            analyst_estimates = analyst_estimates.drop("symbol", axis=1)

            # An estimate carries the fiscal period end date of the statement it estimates
            # (Western Digital's fiscal 2022 ends 2022-07-01 in both) and is labelled like the
            # financial statements (the calendar period holding most of the fiscal period), so
            # it sits in the same column as the reported figure it estimates: NVIDIA's fiscal
            # year ending January 2026 is 2025 in both.
            analyst_estimates["date"] = (
                helpers.convert_period_end_dates_to_calendar_periods(
                    period_end_dates=analyst_estimates["date"], quarter=quarter
                )
            )

            analyst_estimates = analyst_estimates.set_index("date").T

            if analyst_estimates.columns.duplicated().any():
                # Duplicate statements for one period are equal, so one copy can be dropped.
                analyst_estimates = analyst_estimates.loc[
                    :, ~analyst_estimates.columns.duplicated()
                ]

            return ticker, analyst_estimates.rename(index=naming), True
        except KeyError:
            return ticker, analyst_estimates, False

    naming: dict = {
        "revenueLow": "Estimated Revenue Low",
        "revenueHigh": "Estimated Revenue High",
        "revenueAvg": "Estimated Revenue Average",
        "ebitdaLow": "Estimated EBITDA Low",
        "ebitdaHigh": "Estimated EBITDA High",
        "ebitdaAvg": "Estimated EBITDA Average",
        "ebitLow": "Estimated EBIT Low",
        "ebitHigh": "Estimated EBIT High",
        "ebitAvg": "Estimated EBIT Average",
        "netIncomeLow": "Estimated Net Income Low",
        "netIncomeHigh": "Estimated Net Income High",
        "netIncomeAvg": "Estimated Net Income Average",
        "sgaExpenseLow": "Estimated SGA Expense Low",
        "sgaExpenseHigh": "Estimated SGA Expense High",
        "sgaExpenseAvg": "Estimated SGA Expense Average",
        "epsLow": "Estimated EPS Low",
        "epsHigh": "Estimated EPS High",
        "epsAvg": "Estimated EPS Average",
        # Kept apart: far-out years often have a revenue consensus of dozens of analysts and an
        # EPS consensus of a handful (NVDA 2031: 35 against 10), which an average would hide.
        "numAnalystsRevenue": "Number of Analysts Revenue",
        "numAnalystsEps": "Number of Analysts EPS",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    period = "quarter" if quarter else "annual"

    logger.info("Obtaining analyst estimates for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    analyst_estimates_dict: dict = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    analyst_estimates_dict = error_model.check_for_error_messages(
        dataset_dictionary=analyst_estimates_dict, user_subscription=user_subscription
    )

    if analyst_estimates_dict and len(no_data) != len(ticker_list):
        analyst_estimates_total = pd.concat(analyst_estimates_dict, axis=0)

        try:
            # The analyst counts stay float64 (not int) so an unreported count stays NaN, not 0.
            analyst_estimates_total = analyst_estimates_total.astype(np.float64)
        except ValueError as error:
            logger.error(
                "Not able to convert DataFrame to float64 due to %s. This could result in"
                "issues when values are zero and is predominantly relevant for "
                "ratio calculations.",
                error,
            )

        analyst_estimates_total.columns = pd.PeriodIndex(
            analyst_estimates_total.columns, freq="Q" if quarter else "Y"
        )

        analyst_estimates_total = analyst_estimates_total.sort_index(axis=1).truncate(
            before=start_date, axis=1
        )

        if rounding is not None:
            analyst_estimates_total = analyst_estimates_total.round(rounding)

        if quarter:
            analyst_estimates_total.columns = pd.PeriodIndex(
                analyst_estimates_total.columns, freq="Q"
            )
        else:
            analyst_estimates_total.columns = pd.PeriodIndex(
                analyst_estimates_total.columns, freq="Y"
            )

        return (
            analyst_estimates_total,
            no_data,
        )

    return pd.DataFrame(), no_data


@log_server_errors_once()
def get_profile(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Gives information about the profile of a company which includes i.a. beta, company description, industry and sector.

    Args:
        tickers (list[str] | str): the company ticker or tickers (for example: "AAPL")
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the profile data and the tickers without data.
    """

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/profile?symbol={ticker}&apikey={api_key}"
        profile_data = get_financial_data(url=url, user_subscription=user_subscription)

        if profile_data.empty:
            return ticker, profile_data, False

        return ticker, profile_data.T, True

    naming: dict = {
        "symbol": "Symbol",
        "price": "Price",
        "beta": "Beta",
        "marketCap": "Market Capitalization",
        "volume": "Volume",
        "averageVolume": "Average Volume",
        "lastDividend": "Last Dividend",
        "range": "Range",
        "change": "Change",
        "changePercentage": "Change %",
        "companyName": "Company Name",
        "currency": "Currency",
        "cik": "CIK",
        "isin": "ISIN",
        "cusip": "CUSIP",
        "exchange": "Exchange",
        "exchangeFullName": "Exchange Full Name",
        "industry": "Industry",
        "website": "Website",
        "description": "Description",
        "ceo": "CEO",
        "sector": "Sector",
        "country": "Country",
        "fullTimeEmployees": "Full Time Employees",
        "phone": "Phone",
        "address": "Address",
        "city": "City",
        "state": "State",
        "zip": "ZIP Code",
        "dcfDiff": "DCF Difference",
        "dcf": "DCF",
        "ipoDate": "IPO Date",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    logger.info("Obtaining company profiles for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    profile_dict: dict[str, pd.DataFrame] = {
        ticker: data for ticker, data, _ in results
    }
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    profile_dict = error_model.check_for_error_messages(
        dataset_dictionary=profile_dict,
        user_subscription=user_subscription,
    )

    if profile_dict:
        try:
            profile_dataframe = to_dataframe(
                pd.concat(profile_dict)[0].unstack(level=0)
            )
            profile_dataframe = profile_dataframe.rename(index=naming)

            # The source quotes the daily change in percent; returned as a decimal like every
            # other change in the package (0.0125 is +1.25%), rounded to remove the float
            # residue of the division as in get_quote.
            if "Change %" in profile_dataframe.index:
                profile_dataframe.loc["Change %"] = (
                    pd.to_numeric(profile_dataframe.loc["Change %"], errors="coerce")
                    / 100
                ).round(10)
            # isEtf and isFund stay: they tell a stock from a fund for the look-through
            # bounds of the Portfolio module, and the Toolkit leaves them out of get_profile.
            profile_dataframe = profile_dataframe.drop(
                [
                    "image",
                    "defaultImage",
                    "isActivelyTrading",
                    "isAdr",
                ],
                axis=0,
            )
        except (ValueError, KeyError):
            return pd.DataFrame(), no_data

        return profile_dataframe, no_data

    return pd.DataFrame(), no_data


@log_server_errors_once()
def get_quote(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Gives information about the quote of a company which includes i.a. high/low close prices,
    price-to-earning ratio and shares outstanding.

    Args:
        tickers (list[str] | str): the company ticker or tickers (for example: "AMD")
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the quote data and the tickers without data.
    """

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/quote"
            f"?symbol={FUTURES_SYMBOLS.get(ticker.upper(), ticker)}&apikey={api_key}"
        )
        quote_data = get_financial_data(url=url, user_subscription=user_subscription)

        if quote_data.empty:
            return ticker, quote_data, False

        return ticker, quote_data.T, True

    naming: dict = {
        "symbol": "Symbol",
        "name": "Name",
        "price": "Price",
        "change": "Change",
        "changePercentage": "Change %",
        "dayLow": "Day Low",
        "dayHigh": "Day High",
        "yearHigh": "Year High",
        "yearLow": "Year Low",
        "marketCap": "Market Capitalization",
        "priceAvg50": "Price Average 50 Days",
        "priceAvg200": "Price Average 200 Days",
        "exchange": "Exchange",
        "volume": "Volume",
        "avgVolume": "Average Volume",
        "open": "Open",
        "previousClose": "Previous Close",
        "eps": "EPS",
        "pe": "PE",
        "earningsAnnouncement": "Earnings Announcement",
        "sharesOutstanding": "Shares Outstanding",
        "timestamp": "Timestamp",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    logger.info("Obtaining company quotes for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    quote_dict: dict[str, pd.DataFrame] = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    quote_dict = error_model.check_for_error_messages(
        dataset_dictionary=quote_dict,
        user_subscription=user_subscription,
    )

    # A ticker the source does not know comes back empty, and is left out rather than
    # failing the quotes of the others.
    quote_dict = {
        ticker: data
        for ticker, data in quote_dict.items()
        if not data.empty and 0 in data.columns
    }

    # Empty when every ticker returned an error, such as a rate limit.
    quote_dataframe = pd.DataFrame()

    if quote_dict:
        quote_dataframe = to_dataframe(pd.concat(quote_dict)[0].unstack(level=0))
        quote_dataframe = quote_dataframe.rename(index=naming)

        # The source quotes the daily change in percent; returned as a decimal like every
        # other change in the package (0.0125 is +1.25%). Rounded to 10 decimals, beyond
        # the precision the source quotes, which removes the float residue of the division
        # (-0.75391 / 100 gives -0.007539100000000001).
        if "Change %" in quote_dataframe.index:
            quote_dataframe.loc["Change %"] = (
                pd.to_numeric(quote_dataframe.loc["Change %"], errors="coerce") / 100
            ).round(10)

    return quote_dataframe, no_data


@log_server_errors_once()
def get_rating(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Gives information about the rating of a company which includes i.a. the company rating and
    recommendation as well as ratings based on a variety of ratios.

    Args:
        tickers (list[str] | str): the company ticker or tickers (for example: "MSFT")
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the rating data and the tickers without data.
    """

    def worker(ticker):
        url = (
            f"https://financialmodelingprep.com/stable/ratings-historical?symbol={ticker}&"
            f"apikey={api_key}&limit={'99999' if user_subscription != 'Free' else '1'}"
        )
        ratings = get_financial_data(url=url, user_subscription=user_subscription)

        try:
            ratings = ratings.drop("symbol", axis=1).sort_values(
                by="date", ascending=True
            )

            ratings = ratings.set_index("date")

            ratings = ratings.rename(
                columns={
                    "rating": "Rating",
                    "overallScore": "Rating Score",
                    "discountedCashFlowScore": "DCF Score",
                    "returnOnEquityScore": "ROE Score",
                    "returnOnAssetsScore": "ROA Score",
                    "debtToEquityScore": "DE Score",
                    "priceToEarningsScore": "PE Score",
                    "priceToBookScore": "PB Score",
                }
            )

            return ticker, ratings, True
        except (KeyError, ValueError):
            return ticker, ratings, False

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    logger.info("Obtaining company ratings for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    ratings_dict: dict[str, pd.DataFrame] = {
        ticker: data for ticker, data, _ in results
    }
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    ratings_dict = error_model.check_for_error_messages(
        dataset_dictionary=ratings_dict, user_subscription=user_subscription
    )

    if ratings_dict:
        # A date is kept when a single score is missing, which still has its rating.
        # The ticker level is kept for a single ticker too: the cache splits the result
        # per ticker on it, and without it the ratings were cached as missing.
        ratings_dataframe = pd.concat(ratings_dict, axis=0).dropna(how="all")

        return ratings_dataframe, no_data

    return pd.DataFrame(), no_data


@log_server_errors_once()
def get_earnings_calendar(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    actual_dates: bool = True,
    sleep_timer: bool = False,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Obtains Earnings Calendar which shows the expected earnings and EPS for a company.

    Args:
        tickers (list[str] | str): the company ticker or tickers (for example: "MSFT")
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        start_date (str): The start date to filter data with.
        end_date (str): The end date to filter data with.
        actual_dates (bool): Whether to return the actual reporting dates (True) or the fiscal quarters they
        are converted to (False). Defaults to True.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
        if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to False.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the earnings calendar data and the tickers without data.
    """

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/earnings"
            f"?symbol={ticker}&apikey={api_key}&limit={'99999' if user_subscription != 'Free' else FREE_DIVIDEND_LIMIT}"
        )
        earnings_calendar = get_financial_data(
            url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
        )

        try:
            earnings_calendar["date"] = (
                pd.to_datetime(earnings_calendar["date"])
                if actual_dates
                else pd.to_datetime(earnings_calendar["date"]).dt.to_period("Q")
            )

            earnings_calendar = earnings_calendar.set_index("date").sort_index()

            if earnings_calendar.columns.duplicated().any():
                # Duplicate statements for one period are equal, so one copy can be dropped.
                earnings_calendar = earnings_calendar.loc[
                    :, ~earnings_calendar.columns.duplicated()
                ]

            earnings_calendar = earnings_calendar.rename(columns=naming)

            # A window that reaches today keeps the scheduled dates after it.
            earnings_calendar = earnings_calendar.sort_index(axis=0).truncate(
                before=start_date, after=helpers.calendar_end_date(end_date), axis=0
            )

            return ticker, earnings_calendar[naming.values()], True
        except KeyError:
            return ticker, earnings_calendar, False

    naming: dict = {
        "epsActual": "EPS",
        "epsEstimated": "Estimated EPS",
        "revenueActual": "Revenue",
        "revenueEstimated": "Estimated Revenue",
        "lastUpdated": "Last Updated",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    logger.info("Obtaining earnings calendars for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    earnings_calendar_dict: dict = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    earnings_calendar_dict = error_model.check_for_error_messages(
        dataset_dictionary=earnings_calendar_dict, user_subscription=user_subscription
    )

    if earnings_calendar_dict:
        earnings_calendar_total = pd.concat(earnings_calendar_dict, axis=0)

        return (
            earnings_calendar_total,
            no_data,
        )

    return pd.DataFrame(), no_data


@log_server_errors_once()
def get_dividend_calendar(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    sleep_timer: bool = False,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Obtains Dividend Calendar which shows the dividends and related dates.

    Args:
        tickers (list[str] | str): the company ticker or tickers (for example: "MSFT")
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        start_date (str): The start date to filter data with.
        end_date (str): The end date to filter data with.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
        if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to False.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the earnings calendar data and the tickers without data.
    """

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/dividends"
            f"?symbol={ticker}&apikey={api_key}&limit={'99999' if user_subscription != 'Free' else FREE_DIVIDEND_LIMIT}"
        )
        dividend_calendar = get_financial_data(
            url=url,
            sleep_timer=sleep_timer,
            raw=True,
            user_subscription=user_subscription,
        )

        try:
            dividend_calendar = pd.DataFrame(dividend_calendar)

            if "date" not in dividend_calendar.columns:
                # Nothing to store: without a date column there is no calendar and no
                # error frame worth reporting either.
                return ticker, None, False

            dividend_calendar = dividend_calendar.set_index("date")

            dividend_calendar.index = pd.to_datetime(dividend_calendar.index)
            dividend_calendar.index = pd.DatetimeIndex(
                dividend_calendar.index
            ).to_period(freq="D")

            dividend_calendar = dividend_calendar.sort_index()

            dividend_calendar = dividend_calendar.rename(columns=naming)
            # The yield is published in percent and returned as a decimal, like every rate.
            if "Yield" in dividend_calendar:
                dividend_calendar["Yield"] = (
                    pd.to_numeric(dividend_calendar["Yield"], errors="coerce") / 100
                )

            # A window that reaches today keeps the scheduled dates after it.
            dividend_calendar = dividend_calendar.sort_index(axis=0).truncate(
                before=start_date, after=helpers.calendar_end_date(end_date), axis=0
            )

            return ticker, dividend_calendar[naming.values()], True
        except KeyError:
            return ticker, dividend_calendar, False

    naming: dict = {
        "adjDividend": "Adj Dividend",
        "dividend": "Dividend",
        "yield": "Yield",
        "recordDate": "Record Date",
        "paymentDate": "Payment Date",
        "declarationDate": "Declaration Date",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    logger.info("Obtaining dividend calendars for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    dividend_calendar_dict: dict = {
        ticker: data for ticker, data, _ in results if data is not None
    }
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    dividend_calendar_dict = error_model.check_for_error_messages(
        dataset_dictionary=dividend_calendar_dict,
        user_subscription=user_subscription,
    )

    if dividend_calendar_dict:
        dividend_calendar_total = pd.concat(dividend_calendar_dict, axis=0)

        return (
            dividend_calendar_total,
            no_data,
        )

    return pd.DataFrame(), no_data


@log_server_errors_once()
def get_esg_scores(
    tickers: list[str] | str,
    api_key: str,
    quarter: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
    sleep_timer: bool = False,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Obtains the ESG Scores for a selection of companies.

    Args:
        tickers (list[str] | str): the company ticker or tickers (for example: "MSFT")
        quarter (bool): whether to retrieve quarterly data. Defaults to False.
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        start_date (str): The start date to filter data with.
        end_date (str): The end date to filter data with.
        sleep_timer (bool): Whether to set a sleep timer when the rate limit is reached. Note that this only works
        if you have a Premium subscription (Starter or higher) from FinancialModelingPrep. Defaults to False.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the earnings calendar data and the tickers without data.
    """

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/esg-disclosures?"
            f"symbol={ticker}&apikey={api_key}"
        )
        esg_scores = get_financial_data(
            url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
        )

        try:
            if "date" not in esg_scores.columns:
                return ticker, esg_scores, False

            # One day is deducted: a period reported as 2023-07-01 is really 2023Q2.
            esg_scores["date"] = pd.to_datetime(esg_scores["date"]) - pd.offsets.Day(1)

            esg_scores = esg_scores.sort_values("date", kind="stable").set_index("date")
            esg_scores.index = pd.DatetimeIndex(esg_scores.index).to_period(
                freq="Q" if quarter else "Y"
            )

            esg_scores = esg_scores.rename(columns=naming)

            esg_scores = esg_scores.sort_index(axis=0, kind="stable").truncate(
                before=start_date, after=end_date, axis=0
            )

            # A year (or quarter) with several disclosures takes the latest of them.
            esg_scores = esg_scores[~esg_scores.index.duplicated(keep="last")]

            return ticker, esg_scores[naming.values()], True
        except KeyError:
            return ticker, esg_scores, False

    naming: dict = {
        "environmentalScore": "Environmental Score",
        "socialScore": "Social Score",
        "governanceScore": "Governance Score",
        "ESGScore": "ESG Score",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    logger.info("Obtaining ESG scores for %d ticker(s)", len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    esg_scores_dict: dict = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    esg_scores_dict = error_model.check_for_error_messages(
        dataset_dictionary=esg_scores_dict, user_subscription=user_subscription
    )

    if esg_scores_dict:
        esg_scores_total = pd.concat(esg_scores_dict, axis=0).unstack(level=0)

        return (
            esg_scores_total,
            no_data,
        )

    return pd.DataFrame(), no_data


ESG_RATING_COLUMNS: dict = {
    "ESGRiskRating": "ESG Risk Rating",
    "industryRank": "Industry Rank",
    "industry": "Industry",
}


def collect_esg_ratings(
    ticker: str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[str, pd.DataFrame | pd.Series, bool]:
    """
    Retrieves and shapes one ticker's ESG risk ratings per fiscal year, filtered by fiscal
    year, keeping the latest rating of a year rated more than once.

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to select the fiscal years with.
        end_date (str | None): The end date to select the fiscal years with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[str, pd.DataFrame | pd.Series, bool]: The ticker, the ratings indexed by fiscal year (or the error
            response, so it is reported) and whether there is data.
    """
    url = f"https://financialmodelingprep.com/stable/esg-ratings?symbol={ticker}&apikey={api_key}"
    ratings = get_financial_data(url=url, user_subscription=user_subscription)

    if "fiscalYear" not in ratings.columns or "ESGRiskRating" not in ratings.columns:
        return ticker, ratings, False

    ratings.index = pd.PeriodIndex(
        pd.to_numeric(ratings["fiscalYear"], errors="coerce").astype(int).astype(str),
        freq="Y",
        name="Fiscal Year",
    )
    ratings = ratings.sort_index(kind="stable").rename(columns=ESG_RATING_COLUMNS)
    # A fiscal year rated more than once keeps the latest rating.
    ratings = ratings[~ratings.index.duplicated(keep="last")]
    ratings = ratings.loc[
        (pd.Period(start_date, freq="Y") if start_date else ratings.index.min()) : (
            pd.Period(end_date, freq="Y") if end_date else ratings.index.max()
        )
    ]

    return (
        ticker,
        ratings[
            [name for name in ESG_RATING_COLUMNS.values() if name in ratings.columns]
        ],
        not ratings.empty,
    )


def get_esg_ratings(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the ESG risk rating of each ticker per fiscal year: the letter rating, the
    industry it is rated in and its rank within that industry.

    Args:
        tickers (list[str] | str): The tickers to retrieve the ratings for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to select the fiscal years with.
        end_date (str | None): The end date to select the fiscal years with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The ratings per fiscal year (rows) with the measure
            and the ticker as column levels, and the tickers for which no data could be found.
    """
    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    ratings, no_data = _collect_per_ticker_frames(
        functools.partial(
            collect_esg_ratings,
            api_key=api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=user_subscription,
        ),
        ticker_list,
        "ESG ratings",
        user_subscription,
    )

    if ratings.empty:
        return ratings, no_data

    # A column per measure and ticker, with the fiscal years as rows, as the ESG scores.
    return ratings.unstack(level=0), no_data


def get_market_risk_premium(api_key: str) -> pd.DataFrame:
    """
    Obtains the equity market risk premium by country -- the country default spread plus the
    equity risk premium, following the approach popularized by Aswath Damodaran -- which is
    widely used to calibrate country-specific costs of equity and discount rates in a
    multi-country setting.

    Also known as: country risk premium, Damodaran equity risk premium.

    Args:
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp

    Returns:
        pd.DataFrame: the market risk premium by country, indexed by country and including
        the continent, Country Risk Premium and Total Equity Risk Premium (both as decimals,
        0.0446 for 4.46%). Empty, with the reason logged, when Financial Modeling Prep does
        not answer with the premiums (a rate limit, a plan restriction, unreachable).
    """
    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    url = (
        f"https://financialmodelingprep.com/stable/market-risk-premium?apikey={api_key}"
    )

    market_risk_premium = get_financial_data(url=url)

    if error_model.is_error_response(market_risk_premium):
        # The error frame (a rate limit, an unreachable FMP) is no premium to return.
        error = str(market_risk_premium.columns[0])
        logger.error(
            "The market risk premium could not be retrieved from Financial Modeling Prep: "
            "%s.",
            {
                "NO ERRORS": "it could not be reached",
                "REQUEST FAILED": "the request failed",
                "LIMIT REACH": "the rate limit was reached",
            }.get(error, error.lower()),
        )
        return pd.DataFrame()

    if "country" not in market_risk_premium.columns:
        logger.error(
            "Financial Modeling Prep answered the market risk premium without countries, "
            "so no premium is returned."
        )
        return pd.DataFrame()

    market_risk_premium = market_risk_premium.rename(
        columns={
            "country": "Country",
            "continent": "Continent",
            "countryRiskPremium": "Country Risk Premium",
            "totalEquityRiskPremium": "Total Equity Risk Premium",
        }
    )

    market_risk_premium = market_risk_premium.set_index("Country").sort_index()

    # FMP quotes the premiums in percent (4.46 for 4.46%) while the toolkit returns decimals.
    premium_columns = ["Country Risk Premium", "Total Equity Risk Premium"]
    market_risk_premium[premium_columns] = market_risk_premium[premium_columns] / 100

    return market_risk_premium


def get_sp500_market_value(api_key: str, user_subscription: str = "Free") -> pd.Series:
    """
    Obtains the total market value of the S&P 500 companies: the market capitalization of
    every current constituent (FinancialModelingPrep's S&P 500 constituent list and its
    market capitalization batch), summed per company. A company with more than one share
    class in the index (Alphabet, Fox, News Corp) is counted once, as FinancialModelingPrep
    reports the market capitalization of the whole company for each of its share classes.

    Campbell, Hilscher and Szilagyi (2008) measure a company's size relative to this total
    (RSIZE), which is why the Models module retrieves it.

    Args:
        api_key (str): the API Key obtained from https://www.jeroenbouma.com/fmp
        user_subscription (str, optional): The subscription type of the user. Defaults to "Free".

    Returns:
        pd.Series: The total market value (in dollars) indexed by the date of the market
        capitalizations, or an empty Series when the constituents or their market
        capitalizations are not available.
    """
    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    constituents = _get_records(
        f"https://financialmodelingprep.com/stable/sp500-constituent?apikey={api_key}",
        user_subscription,
    )

    if not {"symbol", "cik"}.issubset(constituents.columns):
        return pd.Series(dtype=float)

    symbols = constituents["symbol"].dropna().astype(str).tolist()
    market_caps = []
    # Batches of 100 keep the URL short; the endpoint has no date range, it returns the
    # latest market capitalization.
    for start in range(0, len(symbols), 100):
        batch = ",".join(symbols[start : start + 100])
        market_caps.append(
            _get_records(
                "https://financialmodelingprep.com/stable/market-capitalization-batch"
                f"?symbols={batch}&apikey={api_key}",
                user_subscription,
            )
        )

    market_caps = pd.concat(market_caps) if market_caps else pd.DataFrame()

    if not {"symbol", "date", "marketCap"}.issubset(market_caps.columns):
        return pd.Series(dtype=float)

    companies = market_caps.merge(constituents[["symbol", "cik"]], on="symbol")
    companies["marketCap"] = pd.to_numeric(companies["marketCap"], errors="coerce")
    # Every share class of a company carries the company's market capitalization.
    total = companies.groupby("cik")["marketCap"].max().sum(min_count=1)
    date = pd.to_datetime(companies["date"]).max()

    return pd.Series({date: total}, dtype=float)


@log_server_errors_once()
def add_net_positions(cot_report: pd.DataFrame) -> pd.DataFrame:
    """
    Add the net position of every trader group to a Commitment of Traders report, and give its
    shares of open interest as decimals.

    The net position is the long minus the short position of a group, the figure positioning
    is read from. The CFTC publishes the shares of open interest as percentages (55.9); they
    become decimals (0.559), as every ratio in the Finance Toolkit.

    The formula is as follows, with the names spaced where the columns have a hyphen (Non-Commercial Net) and
    OI Non Commercial Net and OI Commercial Net the columns % OI Non-Commercial Net and % OI Commercial Net:

    - Non Commercial Net = Non Commercial Long - Non Commercial Short
    - Commercial Net = Commercial Long - Commercial Short
    - Non Reportable Net = Non Reportable Long - Non Reportable Short
    - OI Non Commercial Net = Non Commercial Net / Open Interest
    - OI Commercial Net = Commercial Net / Open Interest

    The spread positions of the non-commercial traders (long and short in the same market) cancel
    out, so they are not part of the net. Every long contract has a short side, so the three net
    positions add up to zero.

    Args:
        cot_report (pd.DataFrame): The report, with the columns of get_commitment_of_traders.

    Returns:
        pd.DataFrame: The report with the net positions after the Non-Reportable Short column, the
        shares of open interest as decimals and the net shares after them.
    """
    report = cot_report.copy()
    shares = [column for column in report.columns if str(column).startswith("% OI ")]
    report[shares] = report[shares].apply(pd.to_numeric, errors="coerce") / 100

    nets = {
        f"{group} Net": pd.to_numeric(report[f"{group} Long"], errors="coerce")
        - pd.to_numeric(report[f"{group} Short"], errors="coerce")
        for group in ("Non-Commercial", "Commercial", "Non-Reportable")
        if f"{group} Long" in report and f"{group} Short" in report
    }
    position = (
        report.columns.get_loc("Non-Reportable Short") + 1
        if "Non-Reportable Short" in report
        else len(report.columns)
    )
    for offset, (name, net) in enumerate(nets.items()):
        report.insert(position + offset, name, net)

    if "Open Interest" in report:
        # A market without open interest has no share of it, rather than an infinite one.
        open_interest = pd.to_numeric(report["Open Interest"], errors="coerce")
        open_interest = open_interest.where(open_interest > 0)
        for group in ("Non-Commercial", "Commercial"):
            if f"{group} Net" in report:
                report[f"% OI {group} Net"] = report[f"{group} Net"] / open_interest

    return report


def get_commitment_of_traders(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Obtains the CFTC Commitment of Traders (COT) report for a selection of tickers. Published
    weekly by the U.S. Commodity Futures Trading Commission, it breaks down open interest in
    futures markets by trader type -- Non-Commercial (large speculators), Commercial (hedgers)
    and Non-Reportable (small traders) -- and is widely used to gauge positioning and sentiment
    in commodity, currency, interest rate and stock index futures markets.

    Note that this data is only available for CFTC-tracked futures markets. Tickers without a
    corresponding futures contract (e.g. most individual equities) return no data for that ticker.

    Also known as: COT report, CFTC positioning data, speculator/hedger positioning.

    Args:
        tickers (list[str] | str): the ticker or tickers (for example: "NG" for Natural Gas futures)
        api_key (string): the API Key obtained from
            https://www.jeroenbouma.com/fmp
        start_date (str): The start date to filter data with.
        end_date (str): The end date to filter data with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: the Commitment of Traders report data and the tickers without data.
    """

    # Without a date range the endpoint answers with a few reports from early 2024 only.
    date_range = "".join(
        f"&{name}={str(date)[:10]}"
        for name, date in (("from", start_date), ("to", end_date))
        if date
    )

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/commitment-of-traders-report?"
            f"symbol={ticker}{date_range}&apikey={api_key}"
        )
        cot_report = get_financial_data(
            url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
        )

        try:
            if "date" not in cot_report.columns:
                return ticker, cot_report, False

            cot_report["date"] = pd.to_datetime(cot_report["date"])
            cot_report = cot_report.set_index("date").sort_index()

            cot_report = cot_report.rename(columns=naming)

            cot_report = cot_report.truncate(before=start_date, after=end_date, axis=0)

            cot_report = cot_report[~cot_report.index.duplicated()]

            columns = [
                column for column in naming.values() if column in cot_report.columns
            ]

            return ticker, add_net_positions(cot_report[columns]), True
        except KeyError:
            return ticker, cot_report, False

    naming: dict = {
        "name": "Name",
        "sector": "Sector",
        "openInterestAll": "Open Interest",
        "noncommPositionsLongAll": "Non-Commercial Long",
        "noncommPositionsShortAll": "Non-Commercial Short",
        "noncommPositionsSpreadAll": "Non-Commercial Spread",
        "commPositionsLongAll": "Commercial Long",
        "commPositionsShortAll": "Commercial Short",
        "totReptPositionsLongAll": "Total Reportable Long",
        "totReptPositionsShortAll": "Total Reportable Short",
        "nonreptPositionsLongAll": "Non-Reportable Long",
        "nonreptPositionsShortAll": "Non-Reportable Short",
        "changeInOpenInterestAll": "Change in Open Interest",
        "changeInNoncommLongAll": "Change in Non-Commercial Long",
        "changeInNoncommShortAll": "Change in Non-Commercial Short",
        "changeInCommLongAll": "Change in Commercial Long",
        "changeInCommShortAll": "Change in Commercial Short",
        "pctOfOiNoncommLongAll": "% OI Non-Commercial Long",
        "pctOfOiNoncommShortAll": "% OI Non-Commercial Short",
        "pctOfOiCommLongAll": "% OI Commercial Long",
        "pctOfOiCommShortAll": "% OI Commercial Short",
    }

    if isinstance(tickers, str):
        ticker_list = [tickers]
    elif isinstance(tickers, list):
        ticker_list = tickers
    else:
        raise error_model.InvalidArgumentError(
            "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
            f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
        )

    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )

    sleep_timer = user_subscription != "Free"

    logger.info(
        "Obtaining Commitment of Traders data for %d ticker(s)", len(ticker_list)
    )
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    cot_dict: dict = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them
    cot_dict = error_model.check_for_error_messages(
        dataset_dictionary=cot_dict, user_subscription=user_subscription
    )

    if cot_dict:
        cot_total = pd.concat(cot_dict, axis=0).unstack(level=0)

        return (
            cot_total,
            no_data,
        )

    return pd.DataFrame(), no_data


def _to_ticker_list(tickers: list[str] | str) -> list[str]:
    """
    Normalises the tickers argument of the per-ticker functions below into a list.

    Args:
        tickers (list[str] | str): A single ticker or a list of tickers.

    Returns:
        list[str]: The tickers as a list.

    Raises:
        ValueError: If tickers is neither a string nor a list.
    """
    if isinstance(tickers, str):
        return [tickers]
    if isinstance(tickers, list):
        return tickers

    raise error_model.InvalidArgumentError(
        "tickers must be a str or a list of str, such as 'AAPL' or ['AAPL', 'MSFT'], "
        f"not {type(tickers).__name__}. Please pass the tickers in one of these forms."
    )


def _require_fmp_api_key(api_key: str) -> None:
    """
    Raises the standard error when no FinancialModelingPrep API key is available.

    Args:
        api_key (str): The FinancialModelingPrep API key.

    Raises:
        ValueError: If the API key is empty.
    """
    if not api_key:
        raise ValueError(
            "Please enter an API key from FinancialModelingPrep. "
            "For more information, look here: https://www.jeroenbouma.com/fmp"
        )


def _record_limit(user_subscription: str) -> str:
    """
    The record limit to request, following the same rule as the other endpoints: the
    Free plan is capped at five records, any paid plan gets the full history.

    Args:
        user_subscription (str): The subscription type of the user.

    Returns:
        str: The limit to pass to the endpoint.
    """
    return "99999" if user_subscription != "Free" else "5"


@log_server_errors_once()
def _collect_per_ticker_frames(
    worker,
    ticker_list: list[str],
    description: str,
    user_subscription: str,
    unstack: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Runs a per-ticker worker in parallel and combines the results, exactly as the
    other per-ticker functions in this module do: tickers without data are reported
    separately and FinancialModelingPrep error messages are surfaced.

    Args:
        worker (Callable): A function taking a ticker and returning (ticker, data, has_data).
        ticker_list (list[str]): The tickers to collect.
        description (str): What is collected, used in the log message.
        user_subscription (str): The subscription type of the user.
        unstack (bool): When True, each ticker's data is a Series or single column that
            becomes one column per ticker. When False, the tickers become the first
            index level. Defaults to False.

    Returns:
        tuple[pd.DataFrame, list[str]]: The combined data and the tickers without data.
    """
    logger.info("Obtaining %s for %d ticker(s)", description, len(ticker_list))
    results = helpers.run_in_parallel(worker, [(ticker,) for ticker in ticker_list])

    data_dict: dict = {ticker: data for ticker, data, _ in results}
    no_data: list[str] = [ticker for ticker, _, has_data in results if not has_data]

    # Checks if any errors are in the dataset and if this is the case, reports them. A
    # failed response stays in so its error is reported, and the check reads columns,
    # so a single-ticker Series is looked at as a one-column frame.
    checked = error_model.check_for_error_messages(
        dataset_dictionary={
            ticker: data if isinstance(data, pd.DataFrame) else data.to_frame()
            for ticker, data in data_dict.items()
        },
        user_subscription=user_subscription,
    )
    data_dict = {
        ticker: data
        for ticker, data in data_dict.items()
        if ticker in checked and ticker not in no_data
    }

    if not data_dict:
        return pd.DataFrame(), no_data

    if unstack:
        return pd.concat(data_dict, axis=1), no_data

    return pd.concat(data_dict, axis=0), no_data


def get_executives(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the key executives of each ticker: their title, pay, gender and year of birth,
    the best paid first.

    Args:
        tickers (list[str] | str): The tickers to retrieve the executives for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The executives indexed by ticker and name, and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "title": "Title",
        "pay": "Pay",
        "currencyPay": "Currency",
        "gender": "Gender",
        "yearBorn": "Year Born",
        "titleSince": "Title Since",
        "active": "Active",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/key-executives?symbol={ticker}&apikey={api_key}"
        executives = get_financial_data(url=url, user_subscription=user_subscription)

        if "name" not in executives.columns:
            return ticker, executives, False

        executives = executives.set_index("name").rename(columns=naming)
        executives.index.name = "Name"

        # Pay is only disclosed for the named executive officers of the proxy statement,
        # so the best paid come first and the executives without disclosed pay follow.
        if "Pay" in executives.columns:
            executives["Pay"] = pd.to_numeric(executives["Pay"], errors="coerce")
            executives = executives.sort_values(
                "Pay", ascending=False, na_position="last", kind="stable"
            )

        return (
            ticker,
            executives[[column for column in naming.values() if column in executives]],
            True,
        )

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "executives", user_subscription
    )


def get_executive_compensation(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the compensation of each ticker's executives per year as reported in the
    proxy statements: salary, bonus, stock and option awards and the total.

    Args:
        tickers (list[str] | str): The tickers to retrieve the compensation for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): Only keep years from the year of this date onwards.
        end_date (str | None): Only keep years up to the year of this date.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The compensation indexed by ticker, year and
            executive, and the tickers for which no data could be found.
    """
    naming: dict = {
        "filingDate": "Filing Date",
        "acceptedDate": "Accepted Date",
        "salary": "Salary",
        "bonus": "Bonus",
        "stockAward": "Stock Award",
        "optionAward": "Option Award",
        "incentivePlanCompensation": "Incentive Plan Compensation",
        "allOtherCompensation": "All Other Compensation",
        "total": "Total",
        "link": "Link",
    }

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/governance-executive-compensation"
            f"?symbol={ticker}&apikey={api_key}"
        )
        compensation = get_financial_data(url=url, user_subscription=user_subscription)

        if "nameAndPosition" not in compensation.columns:
            return ticker, compensation, False

        # Reported per fiscal year rather than per date, so the years are compared directly.
        if start_date:
            compensation = compensation[compensation["year"] >= int(start_date[:4])]
        if end_date:
            compensation = compensation[compensation["year"] <= int(end_date[:4])]

        compensation = compensation.rename(
            columns={"year": "Year", "nameAndPosition": "Name and Position"}
        )
        compensation = compensation.set_index(
            ["Year", "Name and Position"]
        ).sort_index()
        compensation = compensation.rename(columns=naming)

        return ticker, compensation[list(naming.values())], not compensation.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "executive compensation", user_subscription
    )


def get_company_notes(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the notes (debt securities) each ticker has listed, e.g. "1.625% Notes due 2026".

    Args:
        tickers (list[str] | str): The tickers to retrieve the notes for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The notes indexed by ticker and title, and the
            tickers for which no data could be found.
    """

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/company-notes?symbol={ticker}&apikey={api_key}"
        notes = get_financial_data(url=url, user_subscription=user_subscription)

        if "title" not in notes.columns:
            return ticker, notes, False

        notes = notes.rename(
            columns={"title": "Title", "exchange": "Exchange", "cik": "CIK"}
        )

        return ticker, notes.set_index("Title")[["Exchange", "CIK"]], True

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "company notes", user_subscription
    )


def get_employee_count(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    sleep_timer: bool = False,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the number of employees each ticker reported in its annual filings over
    time. The latest count is simply the most recent row, so this covers both the
    employee count and the historical employee count endpoints.

    Args:
        tickers (list[str] | str): The tickers to retrieve the employee count for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the reporting periods with.
        end_date (str | None): The end date to filter the reporting periods with.
        sleep_timer (bool): Whether to wait and retry when the rate limit is reached.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The employee count per reporting year (rows) and
            ticker (columns), and the tickers for which no data could be found.
    """

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/historical-employee-count"
            f"?symbol={ticker}&limit={_record_limit(user_subscription)}&apikey={api_key}"
        )
        employees = get_financial_data(
            url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
        )

        if "employeeCount" not in employees.columns:
            return ticker, employees, False

        # An amended filing reports the same period again; the latest filing is kept.
        employees = employees.sort_values("filingDate").drop_duplicates(
            "periodOfReport", keep="last"
        )
        employees["periodOfReport"] = pd.to_datetime(employees["periodOfReport"])
        employee_count = employees.set_index("periodOfReport")[
            "employeeCount"
        ].sort_index()
        employee_count = employee_count.truncate(before=start_date, after=end_date)
        # A 52/53-week fiscal year ending in the first week of January (2 January 2021)
        # belongs to the year before, as its statements do.
        employee_count.index = (
            pd.DatetimeIndex(employee_count.index) - pd.Timedelta(days=7)
        ).to_period(freq="Y")
        employee_count = employee_count[~employee_count.index.duplicated(keep="last")]
        employee_count.index.name = "Period"

        return ticker, employee_count, not employee_count.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "employee counts", user_subscription, unstack=True
    )


def get_shares_float(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves each ticker's free float: the share of outstanding shares that is available
    for public trading, as a decimal.

    Args:
        tickers (list[str] | str): The tickers to retrieve the share float for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The share float figures (rows) per ticker (columns),
            and the tickers for which no data could be found.
    """
    naming: dict = {
        "date": "Date",
        "freeFloat": "Free Float",
        "floatShares": "Float Shares",
        "outstandingShares": "Outstanding Shares",
        "source": "Source",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/shares-float?symbol={ticker}&apikey={api_key}"
        shares_float = get_financial_data(url=url, user_subscription=user_subscription)

        if "freeFloat" not in shares_float.columns:
            return ticker, shares_float, False

        # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
        shares_float["freeFloat"] = shares_float["freeFloat"] / 100

        return (
            ticker,
            shares_float.iloc[0].rename(index=naming)[list(naming.values())],
            True,
        )

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "share floats", user_subscription, unstack=True
    )


# Legal suffixes the mergers and acquisitions search does not match on: it finds
# "Microsoft" but nothing for "Microsoft Corporation".
COMPANY_NAME_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "ltd",
    "limited",
    "plc",
    "llc",
    "lp",
    "nv",
    "sa",
    "ag",
    "se",
    "asa",
    "ab",
    "oyj",
    "spa",
    "bv",
    "holding",
    "holdings",
    "group",
}


def _search_name(company_name: str) -> str:
    """
    Shortens a company name to the part the mergers and acquisitions search matches on,
    by dropping trailing legal suffixes, e.g. "Microsoft Corporation" becomes "Microsoft".

    Args:
        company_name (str): The company name as listed in the profile.

    Returns:
        str: The name without its trailing legal suffixes.
    """
    words = company_name.replace(",", " ").split()

    while (
        len(words) > 1 and words[-1].lower().replace(".", "") in COMPANY_NAME_SUFFIXES
    ):
        words.pop()

    return " ".join(words)


def get_mergers_acquisitions(
    tickers: list[str] | str,
    company_names: dict[str, str],
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the mergers and acquisitions each ticker took part in, as acquirer or target.

    The endpoint searches by company name rather than ticker, and a name search also
    returns companies with a similar name ("Apple" matches "Apple Hospitality REIT"), so
    only the deals in which the ticker itself is the acquirer or the target are kept.

    Args:
        tickers (list[str] | str): The tickers to retrieve the deals for.
        company_names (dict[str, str]): The company name per ticker, as listed in the profile; its
            legal suffix is dropped before searching.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the transactions with.
        end_date (str | None): The end date to filter the transactions with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The deals indexed by ticker and transaction date,
            and the tickers for which no data could be found.
    """
    naming: dict = {
        "symbol": "Acquirer Symbol",
        "companyName": "Acquirer Name",
        "targetedSymbol": "Target Symbol",
        "targetedCompanyName": "Target Name",
        "acceptedDate": "Accepted Date",
        "link": "Link",
    }

    def worker(ticker):
        name = company_names.get(ticker)

        if not name:
            return ticker, pd.DataFrame(), False

        url = (
            "https://financialmodelingprep.com/stable/mergers-acquisitions-search"
            f"?name={requests.utils.quote(_search_name(name))}&apikey={api_key}"
        )
        deals = get_financial_data(url=url, user_subscription=user_subscription)

        if "transactionDate" not in deals.columns:
            return ticker, deals, False

        symbol = currencies_model.write_share_class(ticker)
        deals = deals[
            (deals["symbol"] == symbol) | (deals["targetedSymbol"] == symbol)
        ].copy()
        deals["Role"] = (
            deals["symbol"].eq(symbol).map({True: "Acquirer", False: "Target"})
        )
        deals["transactionDate"] = pd.to_datetime(deals["transactionDate"])
        deals = (
            deals.set_index("transactionDate")
            .sort_index()
            .truncate(before=start_date, after=end_date)
        )
        deals.index.name = "Transaction Date"
        deals = deals.rename(columns=naming)

        return ticker, deals[["Role", *naming.values()]], not deals.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "mergers and acquisitions", user_subscription
    )


def get_stock_splits(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the stock splits of each ticker, e.g. a 4-for-1 split as numerator 4 and
    denominator 1.

    Args:
        tickers (list[str] | str): The tickers to retrieve the splits for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the splits with.
        end_date (str | None): The end date to filter the splits with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The splits indexed by ticker and date, and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "numerator": "Numerator",
        "denominator": "Denominator",
        "splitType": "Split Type",
    }

    def worker(ticker):
        url = (
            "https://financialmodelingprep.com/stable/splits"
            f"?symbol={ticker}&limit={_record_limit(user_subscription)}&apikey={api_key}"
        )
        splits = get_financial_data(url=url, user_subscription=user_subscription)

        if "date" not in splits.columns:
            return ticker, splits, False

        splits["date"] = pd.to_datetime(splits["date"])
        splits = (
            splits.set_index("date")
            .sort_index()
            .truncate(before=start_date, after=end_date)
        )
        splits.index.name = "Date"
        splits = splits.rename(columns=naming)

        return (
            ticker,
            splits[[column for column in naming.values() if column in splits]],
            not splits.empty,
        )

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker,
        ticker_list,
        "stock splits",
        user_subscription,
    )


def get_insider_trade_statistics(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves quarterly statistics on the insider transactions of each ticker: the number
    and size of acquisitions and disposals, and the number of purchases and sales.

    Args:
        tickers (list[str] | str): The tickers to retrieve the statistics for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the quarters with.
        end_date (str | None): The end date to filter the quarters with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The statistics indexed by ticker and quarter, and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "acquiredTransactions": "Acquired Transactions",
        "disposedTransactions": "Disposed Transactions",
        "acquiredDisposedRatio": "Acquired/Disposed Ratio",
        "totalAcquired": "Total Acquired",
        "totalDisposed": "Total Disposed",
        "averageAcquired": "Average Acquired",
        "averageDisposed": "Average Disposed",
        "totalPurchases": "Total Purchases",
        "totalSales": "Total Sales",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/insider-trading/statistics?symbol={ticker}&apikey={api_key}"
        statistics = get_financial_data(url=url, user_subscription=user_subscription)

        if "quarter" not in statistics.columns:
            return ticker, statistics, False

        statistics.index = pd.PeriodIndex(
            [
                pd.Period(year=year, quarter=quarter, freq="Q")
                for year, quarter in zip(statistics["year"], statistics["quarter"])
            ],
            name="Period",
        )
        statistics = statistics.sort_index().rename(columns=naming)
        statistics = statistics.loc[
            (
                pd.Period(start_date, freq="Q")
                if start_date
                else statistics.index.min()
            ) : (pd.Period(end_date, freq="Q") if end_date else statistics.index.max())
        ]

        return ticker, statistics[list(naming.values())], not statistics.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "insider trade statistics", user_subscription
    )


# Institutional investment managers file Form 13F within 45 days of each quarter end, so the
# totals of a quarter are only complete once that deadline has passed.
FORM_13F_FILING_DAYS = 45


@log_server_errors_once()
def get_institutional_ownership(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves quarterly institutional ownership of each ticker from the Form 13F filings:
    the number of holders, the shares and value they hold, their share of the shares
    outstanding, the positions opened, increased, reduced and closed, and the share
    held by the ten largest holders.

    Only quarters whose 13F filing deadline (45 days after the quarter end) has passed
    are retrieved, as the totals of a later quarter are still filling up.

    Args:
        tickers (list[str] | str): The tickers to retrieve the ownership for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to select the quarters with. Defaults to
            None, which starts ten years before the end date.
        end_date (str | None): The end date to select the quarters with. Defaults to None,
            which ends at the last quarter with a passed filing deadline.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The ownership indexed by ticker and quarter, and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "investorsHolding": "Holders",
        "investorsHoldingChange": "Holders Change",
        "numberOf13Fshares": "Shares Held",
        "numberOf13FsharesChange": "Shares Held Change",
        "totalInvested": "Value Held",
        "ownershipPercent": "Ownership",
        "ownershipPercentChange": "Ownership Change",
        "newPositions": "New Positions",
        "increasedPositions": "Increased Positions",
        "reducedPositions": "Reduced Positions",
        "closedPositions": "Closed Positions",
        "putCallRatio": "Put/Call Ratio",
    }

    # The quarter before the one FORM_13F_FILING_DAYS ago is the last one whose deadline has
    # passed (on 15 November, the third quarter).
    deadline_date = datetime.today() - timedelta(days=FORM_13F_FILING_DAYS)
    deadline_quarter = (deadline_date.month - 1) // 3 + 1
    last_complete = pd.Period(
        year=deadline_date.year - (deadline_quarter == 1),
        quarter=deadline_quarter - 1 or 4,
        freq="Q",
    )
    last_quarter = (
        min(pd.Period(end_date, freq="Q"), last_complete) if end_date else last_complete
    )
    quarters = (
        pd.period_range(pd.Period(start_date, freq="Q"), last_quarter, freq="Q")
        if start_date
        else pd.period_range(end=last_quarter, periods=40, freq="Q")
    )

    def quarter_worker(ticker, quarter):
        query = f"symbol={ticker}&year={quarter.year}&quarter={quarter.quarter}&apikey={api_key}"
        summary = get_financial_data(
            url=f"https://financialmodelingprep.com/stable/institutional-ownership/symbol-positions-summary?{query}",
            user_subscription=user_subscription,
        )

        if "investorsHolding" not in summary.columns:
            return quarter, summary

        holders = get_financial_data(
            url=f"https://financialmodelingprep.com/stable/institutional-ownership/extract-analytics/holder?{query}&page=0&limit=20",  # noqa: E501
            user_subscription=user_subscription,
        )

        summary = summary.rename(columns=naming)[list(naming.values())].iloc[[0]]
        # The holders come largest first; option positions (calls and puts) are left out so
        # the ten largest are holders of the shares themselves.
        summary["Top 10 Ownership"] = (
            holders.loc[holders["putCallShare"] == "Share", "ownership"].head(10).sum()
            if {"ownership", "putCallShare"}.issubset(holders.columns)
            else float("nan")
        )
        summary.index = pd.PeriodIndex([quarter], name="Period")

        return quarter, summary

    def worker(ticker):
        results = helpers.run_in_parallel(
            quarter_worker, [(ticker, quarter) for quarter in quarters]
        )
        frames = [frame for _, frame in sorted(results, key=lambda result: result[0])]
        ownership = [frame for frame in frames if "Holders" in frame.columns]

        if not ownership:
            # An error response (e.g. a plan without access) stays in so it is reported.
            errors = [frame for frame in frames if not frame.empty]
            return ticker, (errors[0] if errors else pd.DataFrame()), False

        ownership_data = pd.concat(ownership).sort_index()

        # FinancialModelingPrep reports the percentages in percent.
        percentages = ["Ownership", "Ownership Change", "Top 10 Ownership"]
        ownership_data[percentages] = ownership_data[percentages] / 100

        return ticker, ownership_data, True

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "institutional ownership", user_subscription
    )


# The chambers of the United States Congress whose members' trades are published, and their
# endpoints. Members report a trade within 45 days under the STOCK Act of 2012.
CONGRESS_CHAMBERS = {"senate": "Senate", "house": "House"}
CONGRESSIONAL_TRADE_COLUMNS = [
    "Symbol",
    "Transaction Date",
    "Disclosure Date",
    "Chamber",
    "Name",
    "District",
    "Owner",
    "Asset Description",
    "Asset Type",
    "Type",
    "Amount",
    "Amount Low",
    "Amount High",
    "Comment",
    "Link",
]


def parse_amount_range(amount: object) -> tuple[float, float]:
    """
    Reads the amount of a congressional trade, which the STOCK Act disclosures give as a
    range such as "$1,001 - $15,000" or "Over $50,000,000", as its lower and upper bound.

    Args:
        amount (object): The amount as disclosed.

    Returns:
        tuple[float, float]: The lower and upper bound in US dollars, NaN where the
            disclosure has none (the upper bound of "Over $50,000,000").
    """
    numbers = [
        float(number.replace(",", ""))
        for number in re.findall(r"\d[\d,]*(?:\.\d+)?", str(amount))
    ]

    if not numbers:
        return np.nan, np.nan
    if len(numbers) == 1:
        # "Over $50,000,000" and "$50,000,000 +" have no upper bound; a single amount is exact.
        open_ended = "over" in str(amount).lower() or "+" in str(amount)
        return numbers[0], np.nan if open_ended else numbers[0]

    return numbers[0], numbers[1]


def format_congressional_trades(trades: pd.DataFrame, chamber: str) -> pd.DataFrame:
    """
    Names the columns of a response of the Senate or House trades endpoints, joins the
    member's name and adds the bounds of the disclosed amount.

    Args:
        trades (pd.DataFrame): The response of the senate-trades, house-trades,
            senate-latest or house-latest endpoint.
        chamber (str): The chamber the trades are of, "Senate" or "House".

    Returns:
        pd.DataFrame: The trades with readable columns, indexed as the response.
    """
    trades = trades.copy()
    trades["Chamber"] = chamber
    # The office is the member's name again, and the disclosure link comes as the comment.
    trades = trades.drop(columns="office", errors="ignore")
    if "link" not in trades.columns:
        trades = trades.rename(columns={"comment": "link"})
    trades["Name"] = (
        trades.reindex(columns=["firstName", "lastName"])
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .str.strip()
    )

    bounds = [parse_amount_range(amount) for amount in trades.get("amount", [])]
    trades["Amount Low"] = [low for low, _ in bounds] if bounds else np.nan
    trades["Amount High"] = [high for _, high in bounds] if bounds else np.nan

    for column in ("transactionDate", "disclosureDate"):
        if column in trades.columns:
            trades[column] = pd.to_datetime(trades[column], errors="coerce")

    trades = trades.rename(
        columns={
            "symbol": "Symbol",
            "transactionDate": "Transaction Date",
            "disclosureDate": "Disclosure Date",
            "district": "District",
            "owner": "Owner",
            "assetDescription": "Asset Description",
            "assetType": "Asset Type",
            "type": "Type",
            "amount": "Amount",
            "comment": "Comment",
            "link": "Link",
        }
    )

    return trades[
        [column for column in CONGRESSIONAL_TRADE_COLUMNS if column in trades.columns]
    ]


def check_congress_chamber(chamber: str) -> list[str]:
    """
    Checks the chamber of the congressional trades and returns the chambers to retrieve.

    Args:
        chamber (str): "senate", "house" or "both".

    Returns:
        list[str]: The chambers, "senate" and/or "house".

    Raises:
        InvalidArgumentError: When the chamber is not one of the options.
    """
    error_model.check_option("chamber", chamber, [*CONGRESS_CHAMBERS, "both"])

    return list(CONGRESS_CHAMBERS) if chamber == "both" else [chamber]


def collect_congressional_trades(
    ticker: str,
    api_key: str,
    chambers: list[str],
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[str, pd.DataFrame | pd.Series, bool]:
    """
    Retrieves and shapes the Senate and House trades disclosed in one ticker, filtered by
    transaction date.

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        chambers (list[str]): The chambers to retrieve, "senate" and/or "house".
        start_date (str | None): The start date to filter the transaction dates with.
        end_date (str | None): The end date to filter the transaction dates with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[str, pd.DataFrame | pd.Series, bool]: The ticker, the trades indexed by transaction date (or the error
            response, so it is reported) and whether there is data.
    """
    frames, errors = [], []
    for name in chambers:
        url = f"https://financialmodelingprep.com/stable/{name}-trades?symbol={ticker}&apikey={api_key}"
        trades = get_financial_data(url=url, user_subscription=user_subscription)

        if "transactionDate" in trades.columns:
            frames.append(format_congressional_trades(trades, CONGRESS_CHAMBERS[name]))
        elif not trades.empty:
            errors.append(trades)

    if not frames:
        # An error response (e.g. a plan without access) stays in so it is reported.
        return ticker, (errors[0] if errors else pd.DataFrame()), False

    trades = (
        pd.concat(frames, ignore_index=True)
        .drop(columns="Symbol", errors="ignore")
        .set_index("Transaction Date")
        .sort_index(kind="stable")
    )
    # The endpoints take no date range, so it is applied here.
    trades = trades.loc[
        pd.Timestamp(start_date or trades.index.min()) : pd.Timestamp(
            end_date or trades.index.max()
        )
    ]

    return ticker, trades, not trades.empty


def get_congressional_trades(
    tickers: list[str] | str,
    api_key: str,
    chamber: str = "both",
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the trades members of the United States Senate and House of Representatives
    disclosed in each ticker, under the STOCK Act: who traded, the date of the trade and of
    its disclosure, the type of trade and the amount range.

    Args:
        tickers (list[str] | str): The tickers to retrieve the trades for.
        api_key (str): The FinancialModelingPrep API key.
        chamber (str): "senate", "house" or "both". Defaults to "both".
        start_date (str | None): The start date to filter the transaction dates with.
        end_date (str | None): The end date to filter the transaction dates with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The trades indexed by ticker and transaction date,
            and the tickers for which no data could be found.
    """
    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        functools.partial(
            collect_congressional_trades,
            api_key=api_key,
            chambers=check_congress_chamber(chamber),
            start_date=start_date,
            end_date=end_date,
            user_subscription=user_subscription,
        ),
        ticker_list,
        "congressional trades",
        user_subscription,
    )


BENEFICIAL_OWNERSHIP_COLUMNS: dict = {
    "nameOfReportingPerson": "Reporting Person",
    "typeOfReportingPerson": "Type of Reporting Person",
    "citizenshipOrPlaceOfOrganization": "Citizenship or Place of Organization",
    "amountBeneficiallyOwned": "Amount Beneficially Owned",
    "percentOfClass": "Percent of Class",
    "soleVotingPower": "Sole Voting Power",
    "sharedVotingPower": "Shared Voting Power",
    "soleDispositivePower": "Sole Dispositive Power",
    "sharedDispositivePower": "Shared Dispositive Power",
    "acceptedDate": "Accepted Date",
    "cusip": "CUSIP",
    "url": "URL",
}


def collect_beneficial_ownership(
    ticker: str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[str, pd.DataFrame | pd.Series, bool]:
    """
    Retrieves and shapes the Schedule 13D and 13G filings of one ticker, filtered by filing
    date, with the percentage of the class as a decimal.

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the filing dates with.
        end_date (str | None): The end date to filter the filing dates with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[str, pd.DataFrame | pd.Series, bool]: The ticker, the filings indexed by filing date (or the error
            response, so it is reported) and whether there is data.
    """
    url = (
        "https://financialmodelingprep.com/stable/acquisition-of-beneficial-ownership"
        f"?symbol={ticker}&apikey={api_key}"
    )
    filings = _get_records(url=url, user_subscription=user_subscription)

    if "filingDate" not in filings.columns:
        return ticker, filings, False

    filings["Filing Date"] = pd.to_datetime(filings["filingDate"], errors="coerce")
    amounts = [
        column
        for column in (
            "amountBeneficiallyOwned",
            "percentOfClass",
            "soleVotingPower",
            "sharedVotingPower",
            "soleDispositivePower",
            "sharedDispositivePower",
        )
        if column in filings.columns
    ]
    filings[amounts] = filings[amounts].apply(pd.to_numeric, errors="coerce")
    # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
    if "percentOfClass" in filings.columns:
        filings["percentOfClass"] = filings["percentOfClass"] / 100
    filings = (
        filings.rename(columns=BENEFICIAL_OWNERSHIP_COLUMNS)
        .set_index("Filing Date")
        .sort_index(kind="stable")
    )
    # The endpoint takes no date range, so it is applied here.
    filings = filings.loc[
        pd.Timestamp(start_date or filings.index.min()) : pd.Timestamp(
            end_date or filings.index.max()
        )
    ]

    return (
        ticker,
        filings[
            [
                name
                for name in BENEFICIAL_OWNERSHIP_COLUMNS.values()
                if name in filings.columns
            ]
        ],
        not filings.empty,
    )


def get_beneficial_ownership(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the Schedule 13D and 13G filings of each ticker: the investors that own more
    than 5% of a class of its shares, with the shares they own, their voting and dispositive
    power and their percentage of the class (as a decimal).

    Args:
        tickers (list[str] | str): The tickers to retrieve the filings for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the filing dates with.
        end_date (str | None): The end date to filter the filing dates with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The filings indexed by ticker and filing date, and
            the tickers for which no data could be found.
    """
    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        functools.partial(
            collect_beneficial_ownership,
            api_key=api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=user_subscription,
        ),
        ticker_list,
        "beneficial ownership filings",
        user_subscription,
    )


MUTUAL_FUND_HOLDER_COLUMNS: dict = {
    "shares": "Shares",
    "change": "Change",
    "weightPercent": "Weight",
    "dateReported": "Date Reported",
    "cik": "CIK",
}


def collect_mutual_fund_holders(
    ticker: str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[str, pd.DataFrame | pd.Series, bool]:
    """
    Retrieves and shapes the mutual funds that hold one ticker, the most shares first, with
    the weight in the fund as a decimal.

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[str, pd.DataFrame | pd.Series, bool]: The ticker, the holders indexed by fund (or the error
            response, so it is reported) and whether there is data.
    """
    url = f"https://financialmodelingprep.com/stable/funds/disclosure-holders-latest?symbol={ticker}&apikey={api_key}"
    holders = _get_records(url=url, user_subscription=user_subscription)

    if "holder" not in holders.columns:
        return ticker, holders, False

    holders["shares"] = pd.to_numeric(holders.get("shares"), errors="coerce")
    # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
    if "weightPercent" in holders.columns:
        holders["weightPercent"] = (
            pd.to_numeric(holders["weightPercent"], errors="coerce") / 100
        )
    holders = (
        holders.sort_values("shares", ascending=False, kind="stable")
        .set_index("holder")
        .rename(columns=MUTUAL_FUND_HOLDER_COLUMNS)
    )
    holders.index.name = "Holder"

    return (
        ticker,
        holders[
            [
                name
                for name in MUTUAL_FUND_HOLDER_COLUMNS.values()
                if name in holders.columns
            ]
        ],
        not holders.empty,
    )


def get_mutual_fund_holders(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the mutual funds that hold each ticker, from their latest Form N-PORT
    disclosures: the shares each fund holds, the change since its previous disclosure and
    the weight of the ticker in the fund (as a decimal), the largest holders first.

    Args:
        tickers (list[str] | str): The tickers to retrieve the holders for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The holders indexed by ticker and fund, and the
            tickers for which no data could be found.
    """
    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        functools.partial(
            collect_mutual_fund_holders,
            api_key=api_key,
            user_subscription=user_subscription,
        ),
        ticker_list,
        "mutual fund holders",
        user_subscription,
    )


def get_stock_grades(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the analyst grades each ticker received: per date and grading company the
    previous and the new grade, and whether it was upgraded, downgraded or maintained.

    Args:
        tickers (list[str] | str): The tickers to retrieve the grades for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the grades with.
        end_date (str | None): The end date to filter the grades with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The grades indexed by ticker, date and grading
            company, and the tickers for which no data could be found.
    """
    naming: dict = {
        "previousGrade": "Previous Grade",
        "newGrade": "New Grade",
        "action": "Action",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/grades?symbol={ticker}&apikey={api_key}"
        grades = get_financial_data(url=url, user_subscription=user_subscription)

        if "gradingCompany" not in grades.columns:
            return ticker, grades, False

        grades["date"] = pd.to_datetime(grades["date"])
        grades = grades.rename(
            columns={"date": "Date", "gradingCompany": "Grading Company", **naming}
        )
        grades = grades.set_index(["Date", "Grading Company"]).sort_index()
        grades = grades.loc[
            pd.Timestamp(
                start_date or grades.index.get_level_values(0).min()
            ) : pd.Timestamp(end_date or grades.index.get_level_values(0).max())
        ]
        grades["Action"] = grades["Action"].str.capitalize()

        return ticker, grades[list(naming.values())], not grades.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "stock grades", user_subscription
    )


def get_price_targets(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the current analyst price targets of each ticker: the consensus, median,
    highest and lowest target, the date of the most recent target, and the number and
    average of the targets published over the last month, quarter, year and all time.

    The consensus endpoints carry no date, so the most recent target comes from the
    newest article reporting a target (the first row of the price target news).

    Args:
        tickers (list[str] | str): The tickers to retrieve the price targets for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The price targets with a column per ticker, and the
            tickers for which no data could be found.
    """
    consensus_naming: dict = {
        "targetConsensus": "Target Consensus",
        "targetMedian": "Target Median",
        "targetHigh": "Target High",
        "targetLow": "Target Low",
    }
    summary_naming: dict = {
        "lastMonthCount": "Last Month Count",
        "lastMonthAvgPriceTarget": "Last Month Average",
        "lastQuarterCount": "Last Quarter Count",
        "lastQuarterAvgPriceTarget": "Last Quarter Average",
        "lastYearCount": "Last Year Count",
        "lastYearAvgPriceTarget": "Last Year Average",
        "allTimeCount": "All Time Count",
        "allTimeAvgPriceTarget": "All Time Average",
    }

    def worker(ticker):
        consensus = get_financial_data(
            url=f"https://financialmodelingprep.com/stable/price-target-consensus?symbol={ticker}&apikey={api_key}",  # noqa: E501
            user_subscription=user_subscription,
        )

        if "targetConsensus" not in consensus.columns:
            return ticker, consensus, False

        summary = get_financial_data(
            url=f"https://financialmodelingprep.com/stable/price-target-summary?symbol={ticker}&apikey={api_key}",  # noqa: E501
            user_subscription=user_subscription,
        )

        targets = (
            consensus.iloc[0].reindex(list(consensus_naming)).rename(consensus_naming)
        )

        # The summary is a separate endpoint that can be empty while the consensus is not.
        if "lastMonthCount" in summary.columns:
            targets = pd.concat(
                [
                    targets,
                    summary.iloc[0]
                    .reindex(list(summary_naming))
                    .rename(summary_naming),
                ]
            )

        targets = pd.to_numeric(targets, errors="coerce").rename(ticker)

        # A window without targets has no average; the endpoint reports it as 0.
        for window in ["Last Month", "Last Quarter", "Last Year", "All Time"]:
            if targets.get(f"{window} Count") == 0:
                targets[f"{window} Average"] = np.nan

        # The newest target, to tell how current the consensus is: the windows above only
        # say that no target was published in the last month, not when the last one was.
        today = datetime.now()
        newest = get_financial_data(
            url=f"https://financialmodelingprep.com/stable/price-target-news?symbol={ticker}"
            f"&from={(today - timedelta(days=10 * 365)).strftime('%Y-%m-%d')}"
            f"&to={today.strftime('%Y-%m-%d')}&page=0&limit=1&apikey={api_key}",
            user_subscription=user_subscription,
        )
        latest_date = (
            pd.to_datetime(newest["publishedDate"])
            .dt.tz_localize(None)
            .max()
            .strftime("%Y-%m-%d")
            if "publishedDate" in newest.columns and not newest.empty
            else np.nan
        )
        targets = targets.astype(object)
        targets["Latest Target Date"] = latest_date

        return ticker, targets, True

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "price targets", user_subscription, unstack=True
    )


def add_price_target_metrics(
    targets: pd.DataFrame, prices: pd.Series, today: pd.Timestamp | None = None
) -> pd.DataFrame:
    """
    Adds the measures analysts' price targets are read with: the share price, the upside
    to the consensus target, the dispersion of the targets, the revision momentum and the
    days since the most recent target.

    - Upside: the consensus target divided by the share price, minus one.
    - Dispersion: the range of the targets (highest minus lowest) relative to the
      consensus, a measure of how much analysts disagree (Diether, Malloy and Scherbina,
      2002, use the same idea for earnings forecasts).
    - Revision Momentum: the average target of the last quarter relative to that of the
      last year, minus one. Positive when the recent targets are higher, i.e. analysts
      have been raising them.
    - Days Since Latest Target: the calendar days from the most recent target to today,
      large when the consensus is made of old targets.

    Args:
        targets (pd.DataFrame): The price targets with a column per ticker, as returned by
            get_price_targets.
        prices (pd.Series): The share price per ticker.
        today (pd.Timestamp | None): The date the days since the latest target are counted
            to. Defaults to None, which is today.

    Returns:
        pd.DataFrame: The price targets with the Price, Upside, Dispersion and Revision
            Momentum rows added after the targets, followed by the Latest Target Date and
            the Days Since Latest Target.
    """
    latest_date = (
        targets.loc["Latest Target Date"]
        if "Latest Target Date" in targets.index
        else None
    )
    targets = targets.drop(index="Latest Target Date", errors="ignore").apply(
        pd.to_numeric, errors="coerce"
    )
    prices = pd.to_numeric(prices.reindex(targets.columns), errors="coerce")
    consensus = targets.loc["Target Consensus"].where(
        targets.loc["Target Consensus"] > 0
    )

    measures = pd.DataFrame(
        {
            "Price": prices,
            "Upside": consensus / prices.where(prices > 0) - 1,
            "Dispersion": (targets.loc["Target High"] - targets.loc["Target Low"])
            / consensus,
        }
    ).T

    if {"Last Quarter Average", "Last Year Average"} <= set(targets.index):
        year_average = targets.loc["Last Year Average"]
        measures.loc["Revision Momentum"] = (
            targets.loc["Last Quarter Average"] / year_average.where(year_average > 0)
            - 1
        )

    target_rows = ["Target Consensus", "Target Median", "Target High", "Target Low"]
    parts = [targets.loc[target_rows], measures]

    if latest_date is not None:
        today = pd.Timestamp.today() if today is None else pd.Timestamp(today)
        days_since = (today.normalize() - pd.to_datetime(latest_date)).dt.days
        parts.append(
            pd.DataFrame(
                {
                    "Latest Target Date": latest_date,
                    "Days Since Latest Target": days_since.astype(float),
                }
            ).T
        )

    return pd.concat(parts + [targets.drop(index=target_rows)])


# The first word of an analyst company stands for the company in news titles ("Stifel" for
# Stifel Nicolaus) when it has at least this many letters; shorter ones ("Loop", "Bank") are
# too common.
SHORTEST_COMPANY_WORD = 5


def correct_analyst_companies(targets: pd.DataFrame) -> pd.DataFrame:
    """
    Credits each price target to the analyst company its news article names. The price
    target news occasionally names another company than the article: a target reported as
    "PT Raised to $320 at JPMorgan" can be listed under Macquarie, which then shows as a
    jump in that company's targets. When the title does not name the listed company but
    names exactly one other company that covers the stock, the target is credited to that
    company, or dropped when the same article already lists that company (one article
    listed twice, e.g. "Morgan Stanley Renames NVIDIA to Top Pick" under both Morgan
    Stanley and Wells Fargo). Titles that name no company (general news) keep the listed
    company.

    Args:
        targets (pd.DataFrame): The price target news of one ticker with the analystCompany
            and newsTitle columns.

    Returns:
        pd.DataFrame: The price target news with the analystCompany corrected.
    """
    if not {"analystCompany", "newsTitle"} <= set(targets.columns):
        return targets

    def names(company: str) -> list[str]:
        # "J.P. Morgan" appears as "JP Morgan" and "JPMorgan", "Stifel Nicolaus" as
        # "Stifel"; a short or common first word ("Morgan", "Robert") would match others.
        spaced = re.sub(r"[^a-z0-9 ]", "", company.lower()).strip()
        first = spaced.split(" ")[0]
        variants = {spaced, spaced.replace(" ", "")}
        if len(first) >= SHORTEST_COMPANY_WORD and first not in {
            "morgan",
            "robert",
            "industrial",
        }:
            variants.add(first)
        return [variant for variant in variants if variant]

    companies = {
        company: names(company)
        for company in targets["analystCompany"].dropna().unique()
    }

    def named_in(title: str, company: str) -> bool:
        return any(
            re.search(rf"\b{re.escape(variant)}\b", title)
            for variant in companies[company]
        )

    def credited_company(row: pd.Series) -> str:
        company = row["analystCompany"]
        if not isinstance(company, str) or not isinstance(row["newsTitle"], str):
            return company
        title = re.sub(r"[^a-z0-9 ]", "", row["newsTitle"].lower())
        if named_in(title, company):
            return company
        others = [
            other for other in companies if other != company and named_in(title, other)
        ]
        return others[0] if len(others) == 1 else company

    credited = targets.apply(credited_company, axis=1)
    corrected = credited != targets["analystCompany"]
    targets = targets.assign(analystCompany=credited)

    # The news can list one article twice, under the named company with its target and
    # under another with a different one; the corrected copy is then dropped.
    duplicate = targets.duplicated(
        ["publishedDate", "newsTitle", "analystCompany"], keep=False
    )

    return targets[~(corrected & duplicate)]


def get_price_target_history(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
    maximum_pages: int = 50,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves every published analyst price target of each ticker: per date and analyst
    company the split-adjusted target, the share price when it was published and the
    company's previous target, so that revisions can be told apart from new coverage.

    The endpoint returns the most recent hundred targets per page and ignores the date
    range, so pages are requested until they reach a year before the start date: the
    previous target of a company is looked up over the year before each target, the
    horizon of a price target. Targets the news lists under another company than the
    article names are credited to the named company (see `correct_analyst_companies`).

    Args:
        tickers (list[str] | str): The tickers to retrieve the price targets for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the price targets with.
        end_date (str | None): The end date to filter the price targets with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".
        maximum_pages (int): The most pages requested per ticker. Defaults to 50.

    Returns:
        tuple[pd.DataFrame, list[str]]: The price targets indexed by ticker, date and
            analyst company, and the tickers for which no data could be found.
    """
    page_size = 100
    start = pd.Timestamp(start_date) if start_date else None
    end = pd.Timestamp(end_date) if end_date else None
    lookback = start - pd.Timedelta(days=365) if start is not None else None
    date_range = (
        f"&from={lookback.strftime('%Y-%m-%d')}" if lookback is not None else ""
    ) + (f"&to={end_date}" if end_date else "")

    def worker(ticker):
        pages = []

        for page in range(maximum_pages):
            targets = get_financial_data(
                url=f"https://financialmodelingprep.com/stable/price-target-news?symbol={ticker}"
                f"{date_range}&page={page}&limit={page_size}&apikey={api_key}",
                user_subscription=user_subscription,
            )

            if "adjPriceTarget" not in targets.columns:
                if page == 0:
                    return ticker, targets, False
                break

            pages.append(targets)
            oldest = pd.to_datetime(targets["publishedDate"]).min().tz_localize(None)

            if len(targets) < page_size or (lookback is not None and oldest < lookback):
                break

        targets = correct_analyst_companies(pd.concat(pages, ignore_index=True))
        # The publication time is in UTC; the day is what the targets are compared on.
        targets["Date"] = (
            pd.to_datetime(targets["publishedDate"]).dt.tz_localize(None).dt.normalize()
        )
        # A target reported by several news publishers is one target.
        targets = targets.drop_duplicates(["Date", "analystCompany", "adjPriceTarget"])
        targets = targets.rename(
            columns={
                "analystCompany": "Analyst Company",
                "adjPriceTarget": "Price Target",
                "priceWhenPosted": "Price When Posted",
            }
        )
        targets["Implied Upside"] = (
            targets["Price Target"]
            / targets["Price When Posted"].where(targets["Price When Posted"] > 0)
            - 1
        )
        # The company's previous target, when it published one in the year before: a price
        # target looks a year ahead, so an older one no longer stands.
        targets = targets.sort_values("Date", kind="stable")
        companies = targets.groupby("Analyst Company", sort=False)
        previous_date = companies["Date"].shift(1)
        recent = (targets["Date"] - previous_date) <= pd.Timedelta(days=365)
        targets["Previous Target"] = companies["Price Target"].shift(1).where(recent)
        targets["Previous Date"] = previous_date.where(recent).dt.strftime("%Y-%m-%d")
        targets["Target Change"] = (
            targets["Price Target"]
            / targets["Previous Target"].where(targets["Previous Target"] > 0)
            - 1
        )
        targets = targets.set_index(["Date", "Analyst Company"]).sort_index()
        targets = targets.loc[
            start
            or targets.index.get_level_values(0).min() : end
            or targets.index.get_level_values(0).max()
        ]  # noqa: E501

        columns = [
            "Price Target",
            "Price When Posted",
            "Implied Upside",
            "Previous Target",
            "Previous Date",
            "Target Change",
        ]

        return ticker, targets[columns], not targets.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "price target history", user_subscription
    )


# The scale is the conventional one (I/B/E/S, Zacks): 1 is a strong buy, 5 a strong sell.
RECOMMENDATION_SCALE = {
    "Strong Buy": 1,
    "Buy": 2,
    "Hold": 3,
    "Sell": 4,
    "Strong Sell": 5,
}


def add_recommendation_measures(counts: pd.DataFrame) -> pd.DataFrame:
    """
    Adds the number of analysts, the share of them recommending a buy and the mean
    recommendation to the counts of strong buy, buy, hold, sell and strong sell
    recommendations.

    The formula is as follows:

    - Analysts = Strong Buy + Buy + Hold + Sell + Strong Sell
    - Buy Share = (Strong Buy + Buy) / Analysts
    - Mean Recommendation = (1 * Strong Buy + 2 * Buy + 3 * Hold + 4 * Sell + 5 * Strong Sell) / Analysts

    Args:
        counts (pd.DataFrame): The number of analysts per recommendation, a column each.

    Returns:
        pd.DataFrame: The counts with the Analysts, Buy Share and Mean Recommendation, NaN
            for a row without analysts.
    """
    counts = counts[list(RECOMMENDATION_SCALE)].apply(pd.to_numeric, errors="coerce")
    analysts = counts.sum(axis=1, min_count=1)
    rated = analysts.where(analysts > 0)

    counts["Analysts"] = analysts
    counts["Buy Share"] = (counts["Strong Buy"] + counts["Buy"]) / rated
    counts["Mean Recommendation"] = (
        counts[list(RECOMMENDATION_SCALE)] * pd.Series(RECOMMENDATION_SCALE)
    ).sum(axis=1, min_count=1) / rated

    return counts


def get_analyst_recommendations(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the number of analysts recommending each ticker as a strong buy, buy,
    hold, sell or strong sell, per month, together with the number of analysts, the
    share recommending a buy and the mean recommendation on a 1 (strong buy) to 5
    (strong sell) scale.

    Args:
        tickers (list[str] | str): The tickers to retrieve the recommendations for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date to filter the recommendations with.
        end_date (str | None): The end date to filter the recommendations with.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The recommendations indexed by ticker and date, and
            the tickers for which no data could be found.
    """
    naming: dict = {
        "analystRatingsStrongBuy": "Strong Buy",
        "analystRatingsBuy": "Buy",
        "analystRatingsHold": "Hold",
        "analystRatingsSell": "Sell",
        "analystRatingsStrongSell": "Strong Sell",
    }
    date_range = (f"&from={start_date}" if start_date else "") + (
        f"&to={end_date}" if end_date else ""
    )

    def worker(ticker):
        url = (
            f"https://financialmodelingprep.com/stable/grades-historical?symbol={ticker}"
            f"{date_range}&limit=1000&apikey={api_key}"
        )
        recommendations = get_financial_data(
            url=url, user_subscription=user_subscription
        )

        if "analystRatingsBuy" not in recommendations.columns:
            return ticker, recommendations, False

        recommendations["Date"] = pd.to_datetime(recommendations["date"])
        recommendations = recommendations.set_index("Date").sort_index()
        # The endpoint ignores the date range, so it is applied here.
        recommendations = recommendations.loc[
            pd.Timestamp(start_date or recommendations.index.min()) : pd.Timestamp(
                end_date or recommendations.index.max()
            )
        ]

        counts = add_recommendation_measures(
            recommendations[list(naming)].rename(columns=naming)
        )

        return ticker, counts, not counts.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "analyst recommendations", user_subscription
    )


ANALYST_CONSENSUS_COLUMNS: dict = {
    "strongBuy": "Strong Buy",
    "buy": "Buy",
    "hold": "Hold",
    "sell": "Sell",
    "strongSell": "Strong Sell",
}


def collect_analyst_consensus(
    ticker: str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[str, pd.DataFrame | pd.Series, bool]:
    """
    Retrieves one ticker's analyst consensus and adds the number of analysts, the buy share
    and the mean recommendation to the counts.

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[str, pd.DataFrame | pd.Series, bool]: The ticker, the counts, measures and
            consensus as a Series (or the error response, so it is reported) and whether
            there is data.
    """
    url = f"https://financialmodelingprep.com/stable/grades-consensus?symbol={ticker}&apikey={api_key}"
    consensus = get_financial_data(url=url, user_subscription=user_subscription)

    if not set(ANALYST_CONSENSUS_COLUMNS).issubset(consensus.columns):
        return ticker, consensus, False

    measures = add_recommendation_measures(
        consensus[list(ANALYST_CONSENSUS_COLUMNS)]
        .rename(columns=ANALYST_CONSENSUS_COLUMNS)
        .iloc[[0]]
    ).iloc[0]
    measures["Consensus"] = (
        consensus["consensus"].iloc[0] if "consensus" in consensus else None
    )

    return ticker, measures, True


def get_analyst_consensus(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the current number of analysts recommending each ticker as a strong buy,
    buy, hold, sell or strong sell and Financial Modeling Prep's consensus of them,
    together with the number of analysts, the share recommending a buy and the mean
    recommendation on a 1 (strong buy) to 5 (strong sell) scale.

    Args:
        tickers (list[str] | str): The tickers to retrieve the consensus for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The counts, measures and consensus (rows) per ticker
            (columns), and the tickers for which no data could be found.
    """
    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        functools.partial(
            collect_analyst_consensus,
            api_key=api_key,
            user_subscription=user_subscription,
        ),
        ticker_list,
        "analyst consensus",
        user_subscription,
        unstack=True,
    )


def _get_records(url: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Retrieves an endpoint like `get_financial_data`, but builds the frame from the raw
    records so that identifiers stay text. Parsing the response with pandas reads a
    CUSIP such as "46090E103" as the number 4.609e+107, losing it.

    Args:
        url (str): The url to retrieve the data from.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        pd.DataFrame: The records, or the error frame get_financial_data returns.
    """
    records = get_financial_data(url=url, raw=True, user_subscription=user_subscription)

    if isinstance(records, list):
        return pd.DataFrame(records)

    return records if isinstance(records, pd.DataFrame) else pd.DataFrame()


def get_etf_holdings(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the holdings of each ticker that is an ETF or fund, with their weight as a
    decimal. Tickers that are not an ETF or fund return no data.

    Args:
        tickers (list[str] | str): The tickers to retrieve the holdings for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The holdings indexed by ticker and asset, and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "name": "Name",
        "isin": "ISIN",
        "securityCusip": "CUSIP",
        "sharesNumber": "Shares",
        "weightPercentage": "Weight",
        "marketValue": "Market Value",
        "updatedAt": "Updated At",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/etf/holdings?symbol={ticker}&apikey={api_key}"
        holdings = _get_records(url=url, user_subscription=user_subscription)

        if "asset" not in holdings.columns:
            return ticker, holdings, False

        # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
        holdings["weightPercentage"] = holdings["weightPercentage"] / 100
        holdings = holdings.set_index("asset").rename(columns=naming)
        holdings.index.name = "Asset"

        return ticker, holdings[list(naming.values())], True

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "ETF holdings", user_subscription
    )


def get_etf_information(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the profile of each ticker that is an ETF or fund: issuer, asset class,
    expense ratio, assets under management and more. Tickers that are not an ETF or fund
    return no data.

    Args:
        tickers (list[str] | str): The tickers to retrieve the information for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The information (rows) per ticker (columns), and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "name": "Name",
        "description": "Description",
        "isin": "ISIN",
        "securityCusip": "CUSIP",
        "assetClass": "Asset Class",
        "domicile": "Domicile",
        "etfCompany": "ETF Company",
        "website": "Website",
        "inceptionDate": "Inception Date",
        "expenseRatio": "Expense Ratio",
        "assetsUnderManagement": "Assets Under Management",
        "avgVolume": "Average Volume",
        "nav": "NAV",
        "navCurrency": "NAV Currency",
        "holdingsCount": "Holdings Count",
        "isActivelyTrading": "Actively Trading",
        "updatedAt": "Updated At",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/etf/info?symbol={ticker}&apikey={api_key}"
        information = _get_records(url=url, user_subscription=user_subscription)

        if "assetClass" not in information.columns:
            return ticker, information, False

        # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
        information["expenseRatio"] = information["expenseRatio"] / 100
        information = information.iloc[0].rename(index=naming)

        return (
            ticker,
            information[
                [field for field in naming.values() if field in information.index]
            ],
            True,
        )

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "ETF information", user_subscription, unstack=True
    )


def get_ratios_ttm(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the trailing twelve month valuation ratios of each ticker as Financial Modeling
    Prep calculates them: the price-to-earnings, price-to-book, price-to-sales and
    price-to-free-cash-flow ratios, the dividend yield and the net profit margin. They value
    the holdings of a fund without retrieving every holding's financial statements.

    Args:
        tickers (list[str] | str): The tickers to retrieve the ratios for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The ratios (rows) per ticker (columns), and the
            tickers for which no data could be found.
    """
    naming: dict = {
        "priceToEarningsRatioTTM": "Price-to-Earnings",
        "priceToBookRatioTTM": "Price-to-Book",
        "priceToSalesRatioTTM": "Price-to-Sales",
        "priceToFreeCashFlowRatioTTM": "Price-to-Free-Cash-Flow",
        "dividendYieldTTM": "Dividend Yield",
        "netProfitMarginTTM": "Net Profit Margin",
    }

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/ratios-ttm?symbol={ticker}&apikey={api_key}"
        ratios = _get_records(url=url, user_subscription=user_subscription)

        if "priceToEarningsRatioTTM" not in ratios.columns:
            return ticker, ratios, False

        ratios = ratios.iloc[0].rename(index=naming)

        return (
            ticker,
            pd.to_numeric(
                ratios[[name for name in naming.values() if name in ratios.index]],
                errors="coerce",
            ),
            True,
        )

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker,
        ticker_list,
        "trailing twelve month ratios",
        user_subscription,
        unstack=True,
    )


def get_etf_country_weightings(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves how each ETF or fund is allocated across countries, as decimals. Tickers that
    are not an ETF or fund return no data.

    Args:
        tickers (list[str] | str): The tickers to retrieve the country weightings for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The weight per country (rows) and ticker (columns),
            and the tickers for which no data could be found.
    """

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/etf/country-weightings?symbol={ticker}&apikey={api_key}"
        weightings = get_financial_data(url=url, user_subscription=user_subscription)

        if "country" not in weightings.columns:
            return ticker, weightings, False

        # Published as text such as "97.31%" rather than as a number.
        weights = (
            pd.to_numeric(
                weightings["weightPercentage"].astype(str).str.rstrip("%"),
                errors="coerce",
            )
            / 100
        ).round(6)
        weights.index = pd.Index(weightings["country"], name="Country")

        return ticker, weights, True

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "ETF country weightings", user_subscription, unstack=True
    )


def get_etf_sector_weightings(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves how each ETF or fund is allocated across sectors, as decimals. Tickers that
    are not an ETF or fund return no data.

    Args:
        tickers (list[str] | str): The tickers to retrieve the sector weightings for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The weight per sector (rows) and ticker (columns), and
            the tickers for which no data could be found.
    """

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/etf/sector-weightings?symbol={ticker}&apikey={api_key}"
        weightings = get_financial_data(url=url, user_subscription=user_subscription)

        if "sector" not in weightings.columns:
            return ticker, weightings, False

        # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
        # Rounded like the other ratios, as the division leaves binary artefacts.
        weights = (
            pd.to_numeric(weightings["weightPercentage"], errors="coerce") / 100
        ).round(6)
        weights.index = pd.Index(weightings["sector"], name="Sector")

        return ticker, weights, True

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "ETF sector weightings", user_subscription, unstack=True
    )


ETF_ASSET_EXPOSURE_COLUMNS: dict = {
    "sharesNumber": "Shares",
    "weightPercentage": "Weight",
    "marketValue": "Market Value",
}


def collect_etf_asset_exposure(
    ticker: str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[str, pd.DataFrame | pd.Series, bool]:
    """
    Retrieves and shapes the ETFs and funds that hold one ticker, the largest market value
    first, with the weight in the fund as a decimal.

    Args:
        ticker (str): The ticker.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[str, pd.DataFrame | pd.Series, bool]: The ticker, the holders indexed by fund (or the error
            response, so it is reported) and whether there is data.
    """
    url = f"https://financialmodelingprep.com/stable/etf/asset-exposure?symbol={ticker}&apikey={api_key}"
    exposure = _get_records(url=url, user_subscription=user_subscription)

    if "symbol" not in exposure.columns or "weightPercentage" not in exposure.columns:
        return ticker, exposure, False

    exposure[list(ETF_ASSET_EXPOSURE_COLUMNS)] = exposure.reindex(
        columns=list(ETF_ASSET_EXPOSURE_COLUMNS)
    ).apply(pd.to_numeric, errors="coerce")
    # Published as a percentage; every other ratio in the Finance Toolkit is a decimal.
    exposure["weightPercentage"] = exposure["weightPercentage"] / 100
    exposure = (
        exposure.sort_values("sharesNumber", ascending=False, kind="stable")
        .set_index("symbol")
        .rename(columns=ETF_ASSET_EXPOSURE_COLUMNS)
    )
    exposure.index.name = "Fund"

    return (
        ticker,
        exposure[list(ETF_ASSET_EXPOSURE_COLUMNS.values())],
        not exposure.empty,
    )


def get_etf_asset_exposure(
    tickers: list[str] | str,
    api_key: str,
    user_subscription: str = "Free",
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the ETFs and funds that hold each ticker: the shares and market value each
    holds and the weight of the ticker in it (as a decimal), the most shares first.
    It is the reverse of `get_etf_holdings`.

    Args:
        tickers (list[str] | str): The tickers to retrieve the holders for.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        tuple[pd.DataFrame, list[str]]: The holders indexed by ticker and fund, and the
            tickers for which no data could be found.
    """
    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        functools.partial(
            collect_etf_asset_exposure,
            api_key=api_key,
            user_subscription=user_subscription,
        ),
        ticker_list,
        "ETF asset exposure",
        user_subscription,
    )


def parse_fiscal_period(fiscal_period: str) -> tuple[int, int]:
    """
    Reads a fiscal period such as "2025Q4", "2025-Q4" or "Q4 2025" as a year and quarter.

    Args:
        fiscal_period (str): The fiscal period.

    Returns:
        tuple[int, int]: The fiscal year and the quarter (1 to 4).

    Raises:
        ValueError: When the period holds no four-digit year and quarter.
    """
    text = str(fiscal_period).upper()
    year = re.search(r"(?<!\d)(\d{4})(?!\d)", text)
    quarter = re.search(r"Q([1-4])(?!\d)", text)

    if year is None or quarter is None:
        raise ValueError(
            f"Please write the fiscal period as a year and quarter, e.g. '2025Q4', not '{fiscal_period}'."
        )

    return int(year.group(1)), int(quarter.group(1))


def get_earnings_call_transcripts(
    tickers: list[str] | str,
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    latest: bool = True,
    user_subscription: str = "Free",
    fiscal_period: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Retrieves the earnings call transcripts of each ticker.

    The endpoint returns one transcript per call, so collecting a history means one call
    per quarter. To keep that affordable, the quarters that have a transcript are listed
    first (one call per ticker) and only the transcripts that are needed are retrieved:
    the most recent one by default, the one of a given fiscal period, or every one between
    the start and end date. Each transcript is cached on its own, because a published
    transcript does not change, so a quarter is only ever retrieved once no matter how
    often a history is requested.

    Args:
        tickers (list[str] | str): The tickers to retrieve the transcripts for.
        api_key (str): The FinancialModelingPrep API key.
        start_date (str | None): The start date of the calls to retrieve when latest is False.
        end_date (str | None): The end date of the calls to retrieve when latest is False.
        latest (bool): Whether to only retrieve the most recent transcript. Defaults to True.
        user_subscription (str): The subscription type of the user. Defaults to "Free".
        fiscal_period (str | None): The fiscal period of the one call to retrieve, such as
            "2025Q4", instead of the latest or a date range. Defaults to None.

    Returns:
        tuple[pd.DataFrame, list[str]]: The transcripts indexed by ticker and fiscal
            period, and the tickers for which no data could be found.
    """
    cache = get_active_cache()
    requested_period = (
        parse_fiscal_period(fiscal_period) if fiscal_period is not None else None
    )

    def transcript(ticker: str, fiscal_year: int, quarter: int) -> pd.DataFrame:
        entity = f"{ticker}|{fiscal_year}Q{quarter}"

        if cache is not None:
            stored = cache.get(
                source=policy_model.FINANCIAL_MODELING_PREP,
                dataset="earnings_call_transcripts",
                entity=entity,
            )
            if stored is not None:
                return stored

        url = (
            "https://financialmodelingprep.com/stable/earning-call-transcript"
            f"?symbol={ticker}&year={fiscal_year}&quarter={quarter}&apikey={api_key}"
        )
        result = get_financial_data(url=url, user_subscription=user_subscription)

        if "content" in result.columns and cache is not None:
            cache.set(
                source=policy_model.FINANCIAL_MODELING_PREP,
                dataset="earnings_call_transcripts",
                entity=entity,
                data=result,
            )

        return result

    def worker(ticker):
        url = f"https://financialmodelingprep.com/stable/earning-call-transcript-dates?symbol={ticker}&apikey={api_key}"
        calls = get_financial_data(url=url, user_subscription=user_subscription)

        if "fiscalYear" not in calls.columns:
            return ticker, calls, False

        calls["date"] = pd.to_datetime(calls["date"])
        calls = calls.sort_values("date")

        if requested_period is not None:
            matching = (calls["fiscalYear"].astype(int) == requested_period[0]) & (
                calls["quarter"].astype(int) == requested_period[1]
            )

            if not matching.any():
                # The periods that do have a transcript, newest first, so the caller can
                # pick one rather than guess again.
                available = ", ".join(
                    f"{int(year)}Q{int(quarter)}"
                    for year, quarter in zip(
                        calls["fiscalYear"].iloc[::-1][:12],
                        calls["quarter"].iloc[::-1][:12],
                    )
                )
                logger.warning(
                    "No earnings call transcript data is available for %s in %sQ%s. "
                    "The most recent fiscal periods with a transcript are: %s.",
                    ticker,
                    requested_period[0],
                    requested_period[1],
                    available or "none",
                )

            calls = calls[matching]
        elif latest:
            calls = calls.tail(1)
        else:
            calls = (
                calls.set_index("date")
                .truncate(before=start_date, after=end_date)
                .reset_index()
            )

        rows = {}
        for fiscal_year, quarter, call_date in zip(
            calls["fiscalYear"], calls["quarter"], calls["date"]
        ):
            result = transcript(ticker, int(fiscal_year), int(quarter))
            if "content" in result.columns and not result.empty:
                rows[f"{int(fiscal_year)}Q{int(quarter)}"] = {
                    "Date": call_date,
                    "Transcript": result["content"].iloc[0],
                }

        transcripts = pd.DataFrame.from_dict(rows, orient="index")
        transcripts.index.name = "Fiscal Period"

        return ticker, transcripts, not transcripts.empty

    ticker_list = _to_ticker_list(tickers)
    _require_fmp_api_key(api_key)

    return _collect_per_ticker_frames(
        worker, ticker_list, "earnings call transcripts", user_subscription
    )


def get_upcoming_earnings_date(
    ticker: str, api_key: str, user_subscription: str = "Free"
) -> str:
    """
    Retrieves the date of a company's next earnings announcement.

    Args:
        ticker (str): The company.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        str: The date (YYYY-MM-DD) of the first announcement from today on, or "" when none
        is scheduled.
    """
    _require_fmp_api_key(api_key)
    today = pd.Timestamp.today().normalize()
    url = (
        f"https://financialmodelingprep.com/stable/earnings?symbol={ticker}&limit=10"
        f"&from={today:%Y-%m-%d}&to={today + pd.Timedelta(days=400):%Y-%m-%d}&apikey={api_key}"
    )
    records = _get_records(url=url, user_subscription=user_subscription)

    if "date" not in records.columns:
        return ""

    dates = pd.to_datetime(records["date"], errors="coerce")
    upcoming = dates[dates >= today]

    return upcoming.min().strftime("%Y-%m-%d") if not upcoming.empty else ""


def get_stock_peers(
    ticker: str, api_key: str, user_subscription: str = "Free"
) -> list[str]:
    """
    Retrieves the peers Financial Modeling Prep lists for a company: companies in the same
    sector, listed on the same exchange and of a similar market capitalization.

    Args:
        ticker (str): The company.
        api_key (str): The FinancialModelingPrep API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".

    Returns:
        list[str]: The peers' tickers, empty when none are listed.
    """
    _require_fmp_api_key(api_key)
    url = f"https://financialmodelingprep.com/stable/stock-peers?symbol={ticker}&apikey={api_key}"
    records = _get_records(url=url, user_subscription=user_subscription)

    if "symbol" not in records.columns:
        return []

    company = currencies_model.write_share_class(ticker)

    return [str(symbol) for symbol in records["symbol"] if str(symbol) != company]
