"""Validation Module"""

__docformat__ = "google"

import os
import re
from collections import Counter
from datetime import datetime

from financetoolkit import currencies_model, yfinance_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.error_model import InvalidArgumentError

logger = logger_model.get_logger()

# The risk free rates a Toolkit can use: the US Treasury yields, by their Yahoo Finance
# names, and the spot rates of the euro area AAA government curve of the ECB, by maturity.
TREASURY_RISK_FREE_RATES = {
    "13w": "13 Week",
    "5y": "5 Year",
    "10y": "10 Year",
    "30y": "30 Year",
}
EURO_RISK_FREE_RATES = {
    "eur_3m": "3M",
    "eur_6m": "6M",
    "eur_1y": "1Y",
    "eur_2y": "2Y",
    "eur_3y": "3Y",
    "eur_5y": "5Y",
    "eur_7y": "7Y",
    "eur_10y": "10Y",
    "eur_15y": "15Y",
    "eur_20y": "20Y",
    "eur_30y": "30Y",
}
RISK_FREE_RATE_OPTIONS = [*TREASURY_RISK_FREE_RATES, *EURO_RISK_FREE_RATES]
ENFORCE_SOURCE_OPTIONS = [None, "FinancialModelingPrep", "YahooFinance"]
INTRADAY_PERIOD_OPTIONS = ["1min", "5min", "15min", "30min", "1hour"]

# The api_key every documentation example uses, so receiving it verbatim means the example was copied without a key.
PLACEHOLDER_API_KEY = "FINANCIAL_MODELING_PREP_KEY"


def resolve_api_key(api_key: str | None) -> str | None:
    """
    Replaces the documentation placeholder API key with an empty key, reporting that
    the placeholder was used and where to obtain an actual key. The placeholder would
    otherwise reach FinancialModelingPrep and come back as a generic "invalid API key"
    without telling the user that the example value was never replaced. With an empty
    key every class behaves as it does when no key is given at all (e.g. the Toolkit
    falls back to Yahoo Finance).

    Args:
        api_key (str | None): The FinancialModelingPrep API key as passed by the user.

    Returns:
        str | None: The API key unchanged, or an empty string when the placeholder was passed.
    """
    if isinstance(api_key, str) and api_key.strip() == PLACEHOLDER_API_KEY:
        logger.error(
            "The api_key is set to the placeholder value '%s' from the documentation examples "
            "instead of an actual API key, so it is ignored. Obtain your API key for free and get "
            "15%% off the Premium plans by using the following affiliate link.\nThis also supports "
            "the project: https://www.jeroenbouma.com/fmp",
            PLACEHOLDER_API_KEY,
        )
        return ""

    return api_key


# The FRED keys the documentation examples use; receiving one verbatim means it was never replaced.
PLACEHOLDER_FRED_API_KEYS = {"FRED_API_KEY", "FRED_KEY", "your_fred_api_key"}


def resolve_fred_api_key(fred_api_key: str | None) -> str:
    """
    Replaces a documentation placeholder FRED API key with the `FRED_API_KEY` environment
    variable (empty when it is not set). FRED would otherwise answer the placeholder with
    a generic 400 error.

    Args:
        fred_api_key (str | None): The FRED API key as passed by the user.

    Returns:
        str: The FRED API key, or the environment variable when a placeholder was passed.
    """
    if (
        isinstance(fred_api_key, str)
        and fred_api_key.strip() in PLACEHOLDER_FRED_API_KEYS
    ):
        logger.info(
            "The fred_api_key '%s' is a placeholder from the documentation examples, so the "
            "FRED_API_KEY environment variable is used instead.",
            fred_api_key.strip(),
        )
        return os.environ.get("FRED_API_KEY", "")

    return fred_api_key or ""


def validate_toolkit_parameters(
    tickers: list | str | None,
    start_date: str | None,
    end_date: str | None,
    risk_free_rate: str,
    enforce_source: str | None,
    api_key: str,
    intraday_period: str | None,
    benchmark_ticker: str | None,
    currency: str | None = None,
) -> list[str]:
    """
    Validates the user-facing Toolkit parameters and normalizes the tickers, split out
    of `Toolkit.__init__` so that the input checking is testable in isolation from the
    (data-collecting) initialisation itself. Everything here either raises a clear
    error on invalid input or is a pure normalisation; no state is touched.

    The ticker normalisation strips and upper-cases plain tickers (leaving the special
    "Portfolio" entry as is), converts ISIN codes to tickers, removes duplicates
    while preserving the original order (deduplicating through a set would make the
    column order of every output depend on the hash seed) and removes the benchmark
    ticker from the list, warning about both removals.

    Args:
        tickers (list | str | None): The ticker(s) the Toolkit is initialised with.
        start_date (str | None): The start date, formatted as YYYY-MM-DD.
        end_date (str | None): The end date, formatted as YYYY-MM-DD.
        risk_free_rate (str): The risk free rate duration (13w, 5y, 10y or 30y).
        enforce_source (str | None): The enforced data source, if any.
        api_key (str): The FinancialModelingPrep API key, only used to check that an
        enforced FinancialModelingPrep source actually has one.
        intraday_period (str | None): The intraday period, if any.
        benchmark_ticker (str | None): The benchmark ticker, if any.
        currency (str | None, optional): The currency of the investor, if any. Defaults
            to None.

    Returns:
        list[str]: The normalized ticker list.

    Raises:
        ValueError: If any of the parameters is invalid, including an empty ticker, a date
            that does not exist and a start date after today without an end date.
        TypeError: If tickers is neither a string nor a list of strings.
    """
    if start_date and not is_valid_date(start_date):
        raise InvalidArgumentError(
            "Please input a valid start date (%Y-%m-%d) like '2010-01-01'"
        )
    if end_date and not is_valid_date(end_date):
        raise InvalidArgumentError(
            "Please input a valid end date (%Y-%m-%d) like '2020-01-01'"
        )
    if start_date and end_date and start_date > end_date:
        raise InvalidArgumentError(
            f"Please ensure the start date {start_date} is before the end date {end_date}"
        )
    # Without an end date the data runs up to today, so a later start holds nothing.
    if start_date and not end_date and start_date > datetime.now().strftime("%Y-%m-%d"):
        raise InvalidArgumentError(
            f"The start date {start_date} is after today. Please input an earlier start date."
        )

    if risk_free_rate not in RISK_FREE_RATE_OPTIONS:
        raise InvalidArgumentError(
            "Please select a valid risk free rate: "
            f"{', '.join(RISK_FREE_RATE_OPTIONS)}."
        )

    if enforce_source not in ENFORCE_SOURCE_OPTIONS:
        raise InvalidArgumentError(
            "Please select either FinancialModelingPrep or YahooFinance as the "
            "enforced source."
        )
    if enforce_source == "FinancialModelingPrep" and not api_key:
        raise ValueError(
            "Please input an API key from FinancialModelingPrep if you wish to use "
            "historical data from FinancialModelingPrep."
        )

    if currency and (
        not isinstance(currency, str)
        or currencies_model.get_major_currency(currency.strip()).upper()
        not in currencies_model.CURRENCY_CODES
    ):
        raise InvalidArgumentError(
            "Please input a valid currency code like 'EUR' or 'USD'"
        )

    if intraday_period and intraday_period not in INTRADAY_PERIOD_OPTIONS:
        raise InvalidArgumentError(
            "Please select a valid intraday period (1min, 5min, 15min, 30min or 1hour)"
        )

    if isinstance(tickers, str):
        # No ticker holds a comma, so "AAPL, MSFT" names two of them.
        tickers = [ticker for ticker in tickers.split(",") if ticker.strip()]
    elif tickers is None:
        raise InvalidArgumentError("Please input a ticker or a list of tickers.")
    elif not isinstance(tickers, list) or not all(
        isinstance(ticker, str) for ticker in tickers
    ):
        raise TypeError("Tickers must be a string or a list of strings.")

    tickers = [
        ticker.strip() if ticker.strip() == "Portfolio" else ticker.strip().upper()
        for ticker in tickers
    ]

    if not tickers or not all(tickers):
        raise InvalidArgumentError("Please input a ticker or a list of tickers.")

    # Check whether the ticker is in ISIN format and if so convert it to a ticker
    ticker_list = [yfinance_model.convert_isin_to_ticker(ticker) for ticker in tickers]

    # Take out duplicate tickers if applicable; deduplicating through a set would make the ticker order, and therefore the column order of every single output, depend on the hash seed and change between runs.  # noqa: E501
    if benchmark_ticker:
        *ticker_list, benchmark_ticker = currencies_model.unify_share_classes(
            [*ticker_list, benchmark_ticker]
        )
    else:
        ticker_list = currencies_model.unify_share_classes(ticker_list)

    deduplicated_tickers = list(dict.fromkeys(ticker_list))

    if len(deduplicated_tickers) != len(ticker_list):
        duplicate_tickers = [
            ticker for ticker, count in Counter(ticker_list).items() if count > 1
        ]
        logger.warning(
            "Found duplicate tickers, duplicate entries of the following tickers are removed: %s",
            ", ".join(duplicate_tickers),
        )
        ticker_list = deduplicated_tickers

    # Dropping a benchmark that is the only ticker would leave nothing to analyse.
    if ticker_list == [benchmark_ticker]:
        raise InvalidArgumentError(
            f"{benchmark_ticker} is both the only ticker and the benchmark. Please set "
            "benchmark_ticker to another ticker, or to None when no benchmark is needed."
        )

    if benchmark_ticker in ticker_list:
        logger.warning(benchmark_left_out(benchmark_ticker))
        ticker_list.remove(benchmark_ticker)

    return ticker_list


def benchmark_left_out(benchmark_ticker: str) -> str:
    """
    Why a ticker that is also the benchmark is missing among the tickers, and how to keep
    it: the Toolkit holds the benchmark apart, under "Benchmark", so it is no ticker and no
    asset of a portfolio of the tickers.

    Args:
        benchmark_ticker (str): The benchmark ticker.

    Returns:
        str: The message.
    """
    return (
        f"{benchmark_ticker} is the benchmark, so it is left out as a ticker, also as an "
        "asset of a portfolio of the tickers; set benchmark_ticker to another ticker, or to "
        "None, to include it."
    )


def is_valid_date(value: str) -> bool:
    """
    Checks that a date is written as YYYY-MM-DD and exists, so that 2026-02-30 is refused
    up front rather than failing deep inside a retrieval.

    Args:
        value (str): The date to check.

    Returns:
        bool: Whether the date is valid.
    """
    if not isinstance(value, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
        return False

    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False

    return True
