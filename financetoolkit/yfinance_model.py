"""YFinance Module"""

__docformat__ = "google"

import logging
import re
import sqlite3
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from urllib.parse import quote

import numpy as np
import pandas as pd
import peewee
import yfinance as yf
import yfinance.exceptions
from yfinance.data import YfData

from financetoolkit import helpers
from financetoolkit.cache import frame_model, policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.currencies_model import to_yahoo_finance_symbol
from financetoolkit.utilities import error_model, logger_model
from financetoolkit.utilities.error_model import check_option
from financetoolkit.utilities.sources_model import record_source

logger = logger_model.get_logger()

# How far the balance sheet's share count may lie from the traded shares to stand in for
# the weighted average: wide enough for a year of buybacks or issuance, far narrower than
# the difference of a depositary receipt or a second share class.
SHARE_COUNT_TOLERANCE = 0.25

# The raw name of the row holding each fiscal period's last day, mapped to Period End Date by statistics_yf.csv as FinancialModelingPrep's periodEndDate is by statistics.csv.  # noqa: E501
PERIOD_END_DATE_ITEM = "periodEndDate"
# The operating income as the company reports it, which stands in for Yahoo Finance's own
# OperatingIncome (see get_financial_statement).
AS_REPORTED_OPERATING_INCOME = "TotalOperatingIncomeAsReported"

# Line items Yahoo Finance leaves out of a statement when the company has none (no preferred stock, no minority
# interest, no preferred dividends or issuance, no acquisitions), as FinancialModelingPrep gives them as 0. Left
# empty they make every figure that adds or subtracts them empty, such as the enterprise value and the book value
# per share. Each statement maps to the items, each with the lines that show the company does have it under
# another name, and to the line that shows the period is reported at all.
ABSENT_WHEN_NONE_ITEMS = {
    "balance": (
        {
            "PreferredStock": (
                "PreferredStockEquity",
                "PreferredSecuritiesOutsideStockEquity",
                "PreferredSharesNumber",
            ),
            "MinorityInterest": (),
            "PrepaidAssets": (),
            "CurrentDeferredRevenue": (),
            "NonCurrentDeferredRevenue": (),
            "CurrentAccruedExpenses": (),
            "NonCurrentDeferredTaxesLiabilities": (),
            "Goodwill": ("GoodwillAndOtherIntangibleAssets",),
            "OtherIntangibleAssets": ("GoodwillAndOtherIntangibleAssets",),
        },
        "TotalAssets",
    ),
    "income": ({"ResearchAndDevelopment": ()}, "TotalRevenue"),
    "cashflow": (
        {
            "PreferredStockDividendPaid": (
                "PreferredStockPayments",
                "PreferredStockIssuance",
                "NetPreferredStockIssuance",
            ),
            "NetPreferredStockIssuance": (
                "PreferredStockIssuance",
                "PreferredStockPayments",
                "PreferredStockDividendPaid",
            ),
            "NetBusinessPurchaseAndSale": ("PurchaseOfBusiness", "SaleOfBusiness"),
            "CommonStockIssuance": ("IssuanceOfCapitalStock",),
            "NetShortTermDebtIssuance": (
                "ShortTermDebtIssuance",
                "ShortTermDebtPayments",
            ),
        },
        "OperatingCashFlow",
    ),
}


# The fiscal quarter of each period (Q1 to Q4, FY for a year), mapped to Period by statistics_yf.csv as FinancialModelingPrep's period is by statistics.csv.  # noqa: E501
FISCAL_PERIOD_ITEM = "period"

# The reporting currency and fiscal year end of a company change almost never, so they are resolved once per ticker per process rather than on every statement request.  # noqa: E501
COMPANY_INFORMATION_CACHE: dict[str, dict[str, str]] = {}

# Where yfinance reads the financial statements, with the currency of every figure, which it drops.
STATEMENT_ITEMS_URL = (
    "https://query2.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/timeseries/"
)


# yfinance keeps its caches of time zones, cookies and ISINs in SQLite databases shared by every thread. A thread that writes to one while another checkpoints it gets "database is locked" (an OperationalError of peewee, or of sqlite3 underneath), which says nothing about the ticker, so a download is tried once more before it counts as failed.  # noqa: E501
CACHE_DATABASE_ERRORS = (peewee.OperationalError, sqlite3.OperationalError)


# Whether yfinance's own log is muted for the current call. A context variable rather than the logger's level, so concurrent calls cannot leave the logger muted for good (one restoring the level another muted), and the worker threads of helpers.run_in_parallel, which copy the context, are muted with their caller.  # noqa: E501
YFINANCE_QUIET: ContextVar[bool] = ContextVar("yfinance_quiet", default=False)

logging.getLogger("yfinance").addFilter(lambda _record: not YFINANCE_QUIET.get())


@contextmanager
def quiet_yfinance() -> Generator[None]:
    """
    Silences yfinance's own log while a caller retrieves data it reports on itself: yfinance
    logs every ticker without prices ("possibly delisted") and every answer of Yahoo Finance
    with an error, which the caller reports in one line or counts as a failed request.

    Yields:
        None: The block runs with the yfinance log muted for this call.
    """
    token = YFINANCE_QUIET.set(True)
    try:
        yield
    finally:
        YFINANCE_QUIET.reset(token)


def is_cache_database_locked(error: Exception) -> bool:
    """
    Whether an error of yfinance's cache database is a lock held by another thread, which a
    second attempt can get past, rather than a lasting fault such as a missing table, a
    read-only file or a disk error.

    Args:
        error (Exception): The OperationalError raised by the cache database.

    Returns:
        bool: Whether the database was locked or busy.
    """
    text = str(error).lower()
    return "locked" in text or "busy" in text


def report_cache_database_error(error: Exception) -> None:
    """
    Report a cache database error of yfinance that is not a passing lock, since a missing table,
    a read-only file or a disk error fails every download until it is fixed and says nothing
    about the ticker. The message is the same for every ticker, so a caller running inside
    `logger_model.log_each_message_once` writes it once.

    Args:
        error (Exception): The OperationalError raised by the cache database.
    """
    if not is_cache_database_locked(error):
        logger.warning(
            "yfinance's cache database could not be used (%s), so the data from Yahoo Finance "
            "could not be retrieved.",
            error,
        )


def fill_total_revenue(income_statement: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Fill the total revenue Yahoo Finance leaves out with gross profit plus cost of revenue,
    which is how gross profit is defined.

    Companies without a gross profit, such as banks and insurers, keep an empty total
    revenue: Yahoo Finance's OperatingRevenue is far from their total revenue.

    Args:
        income_statement (pd.DataFrame): Yahoo Finance's income statement, with line items
            as the index and period end dates as the columns.
        ticker (str): The ticker of the statement, named when the revenue stays empty.

    Returns:
        pd.DataFrame: The income statement with TotalRevenue filled where it can be.
    """
    revenue = (
        income_statement.loc["TotalRevenue"]
        if "TotalRevenue" in income_statement.index
        else pd.Series(np.nan, index=income_statement.columns)
    )

    if revenue.notna().all():
        return income_statement

    if {"GrossProfit", "CostOfRevenue"}.issubset(income_statement.index):
        revenue = revenue.combine_first(
            income_statement.loc["GrossProfit"] + income_statement.loc["CostOfRevenue"]
        )

    if revenue.isna().all():
        logger.warning(
            "Yahoo Finance returns no total revenue for %s, so its Revenue is empty.",
            ticker,
        )
        return income_statement

    income_statement = income_statement.copy()
    income_statement.loc["TotalRevenue"] = revenue

    return income_statement


def fill_absent_items(
    financial_statement: pd.DataFrame, statement: str
) -> pd.DataFrame:
    """
    Fill the line items Yahoo Finance only reports for companies that have them with 0 for the
    periods the statement is reported in.

    A company without preferred stock or minority interest has no such row at all, where
    FinancialModelingPrep reports 0. An item is only filled when it is empty in every period
    of the statement and none of the lines that show the company has it under another name
    holds a value, so a company that reports it, in some periods or as another line, keeps
    the gaps.

    Args:
        financial_statement (pd.DataFrame): Yahoo Finance's statement, with line items as the
            index and period end dates as the columns.
        statement (str): The type of statement: "balance", "income" or "cashflow".

    Returns:
        pd.DataFrame: The statement with the absent items filled with 0 where they are reported.
    """
    items, anchor = ABSENT_WHEN_NONE_ITEMS.get(statement, ({}, ""))

    if (
        not items
        or anchor not in financial_statement.index
        or not financial_statement.index.is_unique
    ):
        return financial_statement

    reported = financial_statement.loc[anchor].notna()
    filled = financial_statement.copy()

    for item, siblings in items.items():
        names = [
            name for name in (item, *siblings) if name in financial_statement.index
        ]

        if names and financial_statement.loc[names].notna().to_numpy().any():
            continue

        filled.loc[item] = np.where(reported, 0.0, np.nan)

    return filled


def fill_share_counts(
    income_statement: pd.DataFrame, ticker_info, period: str, ticker: str
) -> pd.DataFrame:
    """
    Fill the weighted average share counts Yahoo Finance leaves out with the shares
    outstanding at the end of each period, from the balance sheet.

    Market capitalisation and every per share figure need a share count. The period end
    count differs from the weighted average by the shares issued or bought back during the
    period and leaves out dilution, which the warning says.

    The balance sheet counts the company's own shares, which are not the units the price
    of a depositary receipt (TSM is five ordinary shares) or of a second share class (the
    BRK-B count is in class A shares) refers to. The count is only used when it is close to
    the number of traded shares Yahoo Finance gives for the ticker.

    Args:
        income_statement (pd.DataFrame): Yahoo Finance's income statement, with line items
            as the index and period end dates as the columns.
        ticker_info (yf.Ticker): The yfinance ticker the statement was read from.
        period (str): The frequency of the statement, "yearly" or "quarterly".
        ticker (str): The ticker of the statement.

    Returns:
        pd.DataFrame: The income statement with the share counts filled where possible.
    """
    missing = [
        item
        for item in ["BasicAverageShares", "DilutedAverageShares"]
        if item not in income_statement.index or income_statement.loc[item].isna().any()
    ]

    if not missing:
        return income_statement

    try:
        balance_sheet = ticker_info.get_balance_sheet(freq=period)
        information = ticker_info.info
    except (
        OSError,
        IndexError,
        AttributeError,
        KeyError,
        TypeError,
        yf.exceptions.YFRateLimitError,
        *CACHE_DATABASE_ERRORS,
    ):
        error_model.report_request_failure()
        return income_statement

    if "OrdinarySharesNumber" not in balance_sheet.index:
        return income_statement

    shares = balance_sheet.loc["OrdinarySharesNumber"].reindex(income_statement.columns)

    if shares.isna().all():
        return income_statement

    traded_shares = information.get("impliedSharesOutstanding") or information.get(
        "sharesOutstanding"
    )
    latest_shares = shares.dropna().sort_index().iloc[-1]

    if (
        not traded_shares
        or abs(latest_shares / traded_shares - 1) > SHARE_COUNT_TOLERANCE
    ):
        logger.warning(
            "Yahoo Finance returns no weighted average share count for %s and its balance "
            "sheet count does not match the traded shares, so market capitalisation and per "
            "share figures are empty.",
            ticker,
        )
        return income_statement

    income_statement = income_statement.copy()

    for item in missing:
        income_statement.loc[item] = (
            income_statement.loc[item].combine_first(shares)
            if item in income_statement.index
            else shares
        )

    logger.warning(
        "Yahoo Finance returns no weighted average share count for %s, so the shares "
        "outstanding at the end of each period are used, which leaves out dilution.",
        ticker,
    )

    return income_statement


def get_financial_statement(
    ticker: str,
    statement: str,
    quarter: bool = False,
    fallback: bool = False,
    fiscal_year_adjustments: dict | None = None,
):
    """
    Retrieves a specific financial statement (balance sheet, income statement, or cash flow statement)
    for a given stock ticker using the yfinance library.

    Args:
        ticker (str): The stock ticker symbol (e.g., "AAPL" for Apple).
        statement (str): The type of financial statement to retrieve.
                         Must be one of 'balance', 'income', or 'cashflow'.
        quarter (bool, optional): If True, retrieves quarterly data.
                                  If False, retrieves yearly data. Defaults to False.
        fallback (bool, optional): Whether this call follows an unsuccessful attempt at
                                   FinancialModelingPrep, which changes the error reported.
                                   Defaults to False.
        fiscal_year_adjustments (dict | None, optional): A registry that collects every reporting
                                   period whose calendar label differs from its fiscal label,
                                   keyed by ticker. Defaults to None.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the requested financial statement.
                      The columns are periods (yearly or quarterly), and the rows are financial items.
                      The OperatingIncome of the income statement is the operating income as
                      reported (TotalOperatingIncomeAsReported) wherever Yahoo Finance has it,
                      and Yahoo Finance's own OperatingIncome, which leaves out items it
                      considers unusual, elsewhere.
                      Returns an empty DataFrame if the data cannot be retrieved or if the
                      ticker is invalid.
    """
    period = "quarterly" if quarter else "yearly"

    if statement not in ["balance", "income", "cashflow"]:
        raise ValueError(
            "Please choose either 'balance', 'income', or "
            "cashflow' for the statement parameter."
        )

    # Create a ticker object from yfinance. A ticker of the shape of an ISIN that is not one is rejected
    # here, before any request, as an invalid ticker.
    try:
        ticker_info = yf.Ticker(to_yahoo_finance_symbol(ticker))
    except ValueError:
        error_model.report_request_failure()
        return pd.DataFrame()

    # Get the requested financial statement
    try:
        if statement == "balance":
            # Get balance sheet
            financial_statement = ticker_info.get_balance_sheet(freq=period)
        elif statement == "income":
            # Get income statement
            financial_statement = ticker_info.get_income_stmt(freq=period)
        elif statement == "cashflow":
            # Get cash flow statement
            financial_statement = ticker_info.get_cash_flow(freq=period)
        else:
            raise ValueError(
                "Please choose either 'balance', 'income', or "
                "cashflow' for the statement parameter."
            )
    except (OSError, IndexError, AttributeError):
        # OSError covers the network errors of both urllib and curl_cffi, which yfinance
        # uses in recent versions, such as a timeout or a refused connection.
        error_model.report_request_failure()
        return pd.DataFrame()
    except CACHE_DATABASE_ERRORS as error:
        report_cache_database_error(error)
        error_model.report_request_failure()
        return pd.DataFrame()
    except yf.exceptions.YFRateLimitError:
        error_model.report_request_failure()
        error_code = (
            "YFINANCE RATE LIMIT REACHED FALLBACK"
            if fallback
            else "YFINANCE RATE LIMIT REACHED"
        )
        return pd.DataFrame(columns=[error_code])

    if not isinstance(financial_statement, pd.DataFrame):
        # yfinance only hands back a dict when asked with as_dict=True, which never
        # happens here; treating anything else as "no data" keeps the fallback path.
        return pd.DataFrame()

    if (
        statement == "income"
        and AS_REPORTED_OPERATING_INCOME in financial_statement.index
    ):
        # Yahoo Finance's OperatingIncome leaves out items it considers unusual (restructuring,
        # impairments), so it differs from the operating income the company reports and the one
        # FinancialModelingPrep gives (Coca-Cola's 2024: 14.0bn against 10.0bn). The reported
        # figure is the Operating Income wherever Yahoo Finance has it.
        reported = financial_statement.loc[AS_REPORTED_OPERATING_INCOME]
        financial_statement.loc["OperatingIncome"] = (
            reported.combine_first(financial_statement.loc["OperatingIncome"])
            if "OperatingIncome" in financial_statement.index
            else reported
        )

    if statement == "income" and not financial_statement.empty:
        financial_statement = fill_total_revenue(financial_statement, ticker)
        financial_statement = fill_share_counts(
            financial_statement, ticker_info, period, ticker
        )

    if not financial_statement.empty:
        financial_statement = fill_absent_items(financial_statement, statement)
        record_source(policy_model.YAHOO_FINANCE)

    if financial_statement.empty:
        error_code = (
            "YFINANCE RATE LIMIT OR NO DATA FOUND FALLBACK"
            if fallback
            else "YFINANCE RATE LIMIT OR NO DATA FOUND"
        )
        return pd.DataFrame(columns=[error_code])

    period_end_dates = pd.DatetimeIndex(financial_statement.columns)

    # yfinance returns dates as columns and items as rows; convert to periods. A fiscal period is labelled with the calendar period holding most of it, at both frequencies and identically to the FinancialModelingPrep path.  # noqa: E501
    financial_statement.columns = helpers.convert_period_end_dates_to_calendar_periods(
        period_end_dates=period_end_dates,
        quarter=quarter,
        ticker=ticker,
        fiscal_year_adjustments=fiscal_year_adjustments,
        # The last fiscal year end puts quarters of different lengths in order within their year.
        fiscal_year_ends=(
            [get_company_information(ticker)["lastFiscalYearEnd"] or None]
            if quarter
            else None
        ),
    )

    # The label above is a calendar period, so the date Yahoo Finance reports, the actual last day of each fiscal period, is kept as a row (picked up as the Period End Date statistic by get_statistics_statement): daily ratios apply a period's figures from that day on and currency translation takes its closing and average rates from the fiscal period it ends. Added before the duplicates are dropped so the date stays with the period that is kept.  # noqa: E501
    financial_statement.loc[PERIOD_END_DATE_ITEM] = period_end_dates.strftime(
        "%Y-%m-%d"
    )

    if financial_statement.columns.duplicated().any():
        financial_statement = financial_statement.loc[
            :, ~financial_statement.columns.duplicated()
        ]

    # Left as NaN, not filled with 0, matching the Toolkit-wide convention for unreported line items.
    if financial_statement.isna().to_numpy().any():
        financial_statement = financial_statement.infer_objects()

    return financial_statement


def get_statistics_statement(
    ticker: str,
    periods: pd.Index,
    financial_statement: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Builds the statistics statement for a Yahoo Finance sourced ticker, mirroring the
    statistics that FinancialModelingPrep returns alongside its financial statements.

    Three statistics Yahoo Finance publishes are needed by the Toolkit:

        - The currency the financial statements are reported in, per period (see
          `get_reported_currencies`). It is what the currency conversion compares against
          the currency the instrument trades in; without it a Yahoo sourced ticker's
          statements would stay in a different currency from its own price history. The
          ``financialCurrency`` of the quote summary stands in when the statements carry
          none: it is one value for the company, and a wrong one for some (Petrobras and
          Vale report in USD, the quote summary says BRL).
        - The last day of each fiscal period (``periodEndDate``, the Period End Date), the
          column date Yahoo Finance reports before `get_financial_statement` relabels it to a
          calendar period. Apple's fiscal year labelled 2023 ends on 30 September 2023,
          which is the day from which daily ratios apply its figures and over which
          currency translation takes its closing and average rates. It is read from the
          ``periodEndDate`` row `get_financial_statement` adds to the statement; when the
          statement does not hold it (such as a statement cached without it), the row is
          left out and the Toolkit falls back to the latest date the period can end on.
          Yahoo Finance reports the end of the month a period stands for, so a 52/53-week
          period ending a few days into the next month (Home Depot's quarter ending 3 August
          2025) carries the month end before it (31 July 2025).
        - The fiscal quarter of each quarterly period (``period``, Q1 to Q4, and FY for a
          year), as FinancialModelingPrep reports it. It is derived from the last fiscal year
          end on the quote summary (``lastFiscalYearEnd``): the quarter ending in the month
          the fiscal year ends is Q4. Left out when Yahoo Finance does not report a fiscal
          year end. Yahoo Finance reports no filing dates, so `point_in_time` leaves its tickers
          out.

    Args:
        ticker (str): the ticker to retrieve the statistics for.
        periods (pd.Index): the reporting periods to report the statistics against,
            normally the columns of the financial statement of the same ticker.
        financial_statement (pd.DataFrame | None, optional): the financial statement as
            returned by get_financial_statement, whose ``periodEndDate`` row holds the
            fiscal period end dates. Defaults to None, which leaves the Period End Date out.

    Returns:
        pd.DataFrame: A DataFrame with the Yahoo Finance statistics names as index and
        the given periods as columns. Empty when Yahoo Finance reports none of these
        statistics for the ticker.
    """
    if len(periods) == 0:
        return pd.DataFrame()

    statistics = {}

    information = get_company_information(ticker)
    reported_currency = information["financialCurrency"]

    per_frequency = get_reported_currencies(ticker)
    if per_frequency is None and reported_currency:
        logger.warning(
            "The currency of the figures of %s could not be retrieved from Yahoo Finance, so "
            "they are taken to be in %s, the currency it gives for the company, which is not "
            "always the one of its statements.",
            ticker,
            reported_currency,
            extra=logger_model.QUALIFIES_ANSWER,
        )
    # The two can differ around a change of currency: a year in the old one, its quarters restated.
    annual, quarterly = (
        (per_frequency or {}).get(frequency, {})
        for frequency in ("annual", "quarterly")
    )
    currencies = (
        quarterly or annual
        if isinstance(periods, pd.PeriodIndex) and periods.freqstr.startswith("Q")
        else annual or quarterly
    )

    if currencies:
        known = pd.Series(currencies).sort_index()
        known.index = pd.to_datetime(known.index)
        statistics["financialCurrency"] = pd.Series(
            known.iloc[-1], index=periods, dtype=object
        )

        if (
            financial_statement is not None
            and PERIOD_END_DATE_ITEM in financial_statement.index
        ):
            # A period without a currency of its own keeps that of the period before it.
            end_dates = pd.to_datetime(
                financial_statement.loc[PERIOD_END_DATE_ITEM].reindex(periods)
            )
            positions = known.index.searchsorted(end_dates, side="right") - 1
            statistics["financialCurrency"] = pd.Series(
                known.to_numpy()[positions.clip(min=0)], index=periods, dtype=object
            )
    elif reported_currency:
        statistics["financialCurrency"] = pd.Series(
            [reported_currency] * len(periods), index=periods, dtype=object
        )

    if (
        financial_statement is not None
        and PERIOD_END_DATE_ITEM in financial_statement.index
    ):
        statistics[PERIOD_END_DATE_ITEM] = (
            financial_statement.loc[PERIOD_END_DATE_ITEM]
            .reindex(periods)
            .astype(object)
        )

        if information["lastFiscalYearEnd"] and isinstance(periods, pd.PeriodIndex):
            if periods.freqstr.startswith("Q"):
                # Counted back from the end of the fiscal year, as the labels count them, so Home Depot's quarter ending 3 August 2025 (fiscal year ending 1 February) is Q2 and Kroger's 16-week quarter ending 24 May 2025 Q1.  # noqa: E501
                end_dates = pd.to_datetime(statistics[PERIOD_END_DATE_ITEM])
                _, remaining = helpers.count_quarters_to_fiscal_year_end(
                    end_dates, [information["lastFiscalYearEnd"]]
                )
                fiscal_quarters = [
                    None if pd.isna(end_date) else f"Q{4 - quarters}"
                    for end_date, quarters in zip(end_dates, remaining, strict=True)
                ]
            else:
                fiscal_quarters = ["FY"] * len(periods)

            statistics[FISCAL_PERIOD_ITEM] = pd.Series(
                fiscal_quarters, index=periods, dtype=object
            )

    if not statistics:
        return pd.DataFrame()

    return pd.DataFrame(statistics).T.reindex(columns=periods)


def get_reported_currencies(ticker: str) -> dict[str, dict[str, str]] | None:
    """
    Retrieves the currency of the financial statements of a company from Yahoo Finance per
    fiscal period, as given with the figures themselves. A company that changed the currency it
    reports in has both: YPF's 2022 is in ARS and its 2023 in USD.

    Cached as long as the financial statements, so a new period comes with its currency.

    Args:
        ticker (str): the ticker to retrieve the currencies for.

    Returns:
        dict[str, dict[str, str]] | None: The ISO currency code per fiscal period end
        (YYYY-MM-DD) of the "annual" and the "quarterly" statements, empty when Yahoo Finance
        reports none, and None when it does not answer.
    """
    cache = get_active_cache()

    if cache is not None:
        cached_currencies = cache.get(
            source=policy_model.YAHOO_FINANCE,
            dataset="reported_currencies",
            entity=ticker,
        )

        if cached_currencies is not None:
            return cached_currencies

    try:
        symbol = to_yahoo_finance_symbol(ticker)
        answer = YfData().get_raw_json(
            STATEMENT_ITEMS_URL + quote(symbol),
            params={
                "symbol": symbol,
                "type": "annualTotalAssets,quarterlyTotalAssets",
                "period1": int(datetime(2016, 12, 31, tzinfo=UTC).timestamp()),
                "period2": int(datetime.now(UTC).timestamp()),
            },
        )
        currencies = {
            item.removesuffix("TotalAssets"): {
                figure["asOfDate"]: figure["currencyCode"]
                for figure in series[item]
                if figure and figure.get("currencyCode")
            }
            for series in answer["timeseries"]["result"] or []
            for item in series["meta"]["type"]
            if series.get(item)
        }
    except (
        OSError,
        IndexError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
    ):
        error_model.report_request_failure()
        return None
    except CACHE_DATABASE_ERRORS as error:
        report_cache_database_error(error)
        error_model.report_request_failure()
        return None

    if cache is not None and currencies:
        cache.set(
            source=policy_model.YAHOO_FINANCE,
            dataset="reported_currencies",
            entity=ticker,
            data=currencies,
        )

    return currencies


def get_company_information(ticker: str) -> dict[str, str]:
    """
    Retrieves the company information from Yahoo Finance that the statistics statement
    needs, with one request to the quote summary:

        - ``financialCurrency``: the currency a company reports its financial statements
          in. This is not necessarily the currency the instrument trades in: Shell reports
          in USD while its London listing trades in GBp, and comparing a statement to a
          price without accounting for that compares two different currencies.
        - ``lastFiscalYearEnd``: the last day of the latest fiscal year (YYYY-MM-DD), which
          says which quarter closes the fiscal year.

    Both only change when the company changes its reporting currency or fiscal year, so
    they are cached per ticker both in memory and in the incremental cache.

    Args:
        ticker (str): the ticker to retrieve the information for.

    Returns:
        dict[str, str]: The ISO currency code the statements are reported in and the last
        fiscal year end, each an empty string when Yahoo Finance does not report it.
    """
    if ticker in COMPANY_INFORMATION_CACHE:
        record_source(policy_model.YAHOO_FINANCE)
        return COMPANY_INFORMATION_CACHE[ticker]

    cache = get_active_cache()

    if cache is not None:
        cached_information = cache.get(
            source=policy_model.YAHOO_FINANCE,
            dataset="company_information",
            entity=ticker,
        )

        if cached_information is not None:
            COMPANY_INFORMATION_CACHE[ticker] = cached_information
            return cached_information

    try:
        information = yf.Ticker(to_yahoo_finance_symbol(ticker)).get_info() or {}
    except (
        OSError,
        IndexError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
    ):
        error_model.report_request_failure()
        return {"financialCurrency": "", "lastFiscalYearEnd": ""}
    except CACHE_DATABASE_ERRORS as error:
        report_cache_database_error(error)
        error_model.report_request_failure()
        return {"financialCurrency": "", "lastFiscalYearEnd": ""}

    record_source(policy_model.YAHOO_FINANCE)
    fiscal_year_end = information.get("lastFiscalYearEnd")

    company_information = {
        # financialCurrency is the statement currency. currency is the trading currency and is only a fallback, since for most listings the two are in fact the same.  # noqa: E501
        "financialCurrency": str(
            information.get("financialCurrency") or information.get("currency") or ""
        ),
        # Reported as a Unix timestamp at midnight UTC of the fiscal year end.
        "lastFiscalYearEnd": (
            pd.Timestamp(fiscal_year_end, unit="s").strftime("%Y-%m-%d")
            if isinstance(fiscal_year_end, int | float)
            else ""
        ),
    }

    COMPANY_INFORMATION_CACHE[ticker] = company_information

    if cache is not None and any(company_information.values()):
        cache.set(
            source=policy_model.YAHOO_FINANCE,
            dataset="company_information",
            entity=ticker,
            data=company_information,
        )

    return company_information


def get_historical_data(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
    return_column: str = "Adj Close",
    divide_ohlc_by: int | float | None = None,
    fallback: bool = False,
):
    """
    Retrieves historical stock data for the given ticker(s) from Yahoo! Finance API for a specified period.
    If start and/or end date are not provided, it defaults to 10 years from the current date.

    Args:
        ticker (str): The ticker symbol to retrieve data for.
        start (str, optional): A string representing the start date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None.
        end (str, optional): A string representing the end date of the period to retrieve data for
            in 'YYYY-MM-DD' format. Defaults to None.
        interval (str, optional): A string representing the interval to retrieve data for.
        return_column (str, optional): A string representing the column to use for return calculations.
        divide_ohlc_by (int or float, optional): A number to divide the OHLC data by. Defaults to None.
        fallback (bool, optional): Whether this call follows an unsuccessful attempt at
            FinancialModelingPrep, which changes the error reported. Defaults to False.

    Raises:
        ValueError: If the start date is after the end date.

    Returns:
        pd.DataFrame: A pandas DataFrame object containing the historical stock data for the given ticker(s).
        The index of the DataFrame is the date of the data and the columns are a multi-index
        with the ticker symbol(s) as the first level and the OHLC data as the second level.
    """
    if end is not None:
        # Additional data is collected to ensure return calculations are correct
        end_date = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1 * 365)
    else:
        end_date = datetime.today()
        end = end_date.strftime("%Y-%m-%d")

    if start is not None:
        # Additional data is collected to ensure return calculations are correct
        start_date = datetime.strptime(start, "%Y-%m-%d") - timedelta(days=1 * 365)

        if start_date > end_date:
            raise ValueError(
                f"Start date ({start_date}) must be before end date ({end_date}))"
            )
    else:
        start_date = datetime.now() - timedelta(days=10 * 365)
        start = start_date.strftime("%Y-%m-%d")

        if start_date > end_date:
            start_date = end_date - timedelta(days=10 * 365)

    if interval in ["yearly", "quarterly"]:
        interval = "1d"

    # The widened window is what is actually requested, matching the FinancialModelingPrep path. Fetching only the requested window would leave the first return in range NaN because it has no preceding close to compare against.  # noqa: E501
    start_date_string = start_date.strftime("%Y-%m-%d")
    end_date_string = end_date.strftime("%Y-%m-%d")

    try:

        # auto_adjust=False matches FMP (True made Close disagree by the dividend history, 1.8% median, AAPL 2022-2023); repair is disabled for synthetic instruments since yfinance's split-repair misfires on them (^IRX 100x, CL=F 10,000x after oil went negative).  # noqa: E501
        yahoo_symbol = to_yahoo_finance_symbol(ticker)
        repair_splits = not (yahoo_symbol.startswith("^") or "=" in yahoo_symbol)

        history_parameters = {
            "start": start_date_string,
            "end": end_date_string,
            "interval": interval,
            "actions": True,
            "auto_adjust": False,
        }

        for attempt in range(2):
            try:
                try:
                    historical_data = yf.Ticker(yahoo_symbol).history(
                        **history_parameters, repair=repair_splits
                    )
                except ImportError:
                    # The repair needs yfinance's optional "repair" extra (scikit-learn), which a plain install lacks: older yfinance versions fail on the import (ModuleNotFoundError) and newer ones check for it up front (a plain ImportError); the prices are then taken unrepaired rather than lost.  # noqa: E501
                    logger.info(
                        "yfinance's price repair needs its 'repair' extra (pip install 'yfinance[repair]'), "
                        "so the prices of %s are not repaired.",
                        ticker,
                    )
                    historical_data = yf.Ticker(yahoo_symbol).history(
                        **history_parameters, repair=False
                    )

                    if "Dividends" in historical_data:
                        # Yahoo Finance's unrepaired adjusted close of a share quoted in pence holds a hundredth of each dividend (IMB.L on 2024-02-15: 0.52p for a dividend of 51.82p), which the repair corrects. It is rebuilt from the close and the dividends, both in pence, so the return holds the dividends with or without the extra.  # noqa: E501
                        historical_data["Adj Close"] = helpers.dividend_adjusted_close(
                            historical_data["Close"], historical_data["Dividends"]
                        )
                break
            except CACHE_DATABASE_ERRORS as error:
                # A cache database locked by another thread's download is retried once; a second lock, or any other database error (which a retry would hit again), counts as a failed download.  # noqa: E501
                if attempt == 1 or not is_cache_database_locked(error):
                    raise

        if (
            interval == "1d"
            and yahoo_symbol.upper().endswith("=F")
            and len(historical_data) <= 1
            and (end_date - start_date).days > 1
        ):
            # Yahoo Finance answers the daily (and weekly, monthly) history of some continuous futures, such as Dutch TTF gas (TTF=F), with the latest bar only, while it keeps their hourly bars for the last 730 days. The days are rebuilt from those bars, in the exchange's time zone, so the close is the last trade of the day rather than the settlement price.  # noqa: E501
            hourly_data = yf.Ticker(yahoo_symbol).history(
                start=max(start_date, datetime.now() - timedelta(days=729)).strftime(
                    "%Y-%m-%d"
                ),
                end=end_date_string,
                interval="1h",
                auto_adjust=False,
                repair=False,
            )

            if len(hourly_data) > len(historical_data):
                logger.warning(
                    "Yahoo Finance has no daily history of %s, so its days are built from the "
                    "hourly bars of the last 730 days: the close is the last trade of each day "
                    "rather than the settlement price.",
                    ticker,
                )
                historical_data = (
                    hourly_data.groupby(hourly_data.index.date)
                    .agg(
                        {
                            "Open": "first",
                            "High": "max",
                            "Low": "min",
                            "Close": "last",
                            "Volume": "sum",
                        }
                    )
                    .dropna(subset=["Close"])
                )
                historical_data.index = pd.DatetimeIndex(historical_data.index)

        # Columns can occasionally be duplicated, so they are checked and dropped.
        historical_data = historical_data.loc[:, ~historical_data.columns.duplicated()]

        if "Adj Close" not in historical_data and historical_data.columns.nlevels == 1:
            historical_data.loc[:, "Adj Close"] = historical_data.loc[
                :, "Close"
            ].to_numpy()

    except (OSError, IndexError):
        error_model.report_request_failure()
        return pd.DataFrame()
    except CACHE_DATABASE_ERRORS as error:
        report_cache_database_error(error)
        error_model.report_request_failure()
        return pd.DataFrame()
    except yf.exceptions.YFRateLimitError:
        error_model.report_request_failure()
        error_code = "YFINANCE RATE LIMIT REACHED" + (" FALLBACK" if fallback else "")
        return pd.DataFrame(columns=[error_code])
    except yf.exceptions.YFException:
        # Such as a delisted ticker or one without prices in the range.
        return pd.DataFrame()

    if historical_data.empty:
        # No prices in the range, such as before the listing.
        return pd.DataFrame()

    if historical_data.loc[start:end].empty:
        # Prices around the range but none in it: the range holds no trading day of the
        # ticker, such as a holiday and a weekend the cache fills in (31 December 2021 to
        # 2 January 2022 on Xetra), or lies before its listing. It says nothing about the
        # ticker, so it is no warning; a ticker without prices in the range it was asked for
        # is reported by historical_model.get_historical_data.
        logger.debug("No prices of %s from %s to %s.", ticker, start, end)
        return pd.DataFrame()

    record_source(policy_model.YAHOO_FINANCE)

    historical_data.index = pd.to_datetime(historical_data.index)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        historical_data.index = historical_data.index.to_period(freq="D")

    if divide_ohlc_by:
        # NaN divided by divide_ohlc_by is fine, so those warnings are ignored.
        # In case tickers are presented in percentages or similar
        with np.errstate(divide="ignore", invalid="ignore"):
            historical_data = historical_data.div(divide_ohlc_by)

    historical_data = historical_data.loc[
        ~historical_data.index.duplicated(keep="first")
    ]

    if "Stock Splits" in historical_data and "Capital Gains" in historical_data:
        historical_data = historical_data.drop(
            columns=["Stock Splits", "Capital Gains"]
        )
    elif "Stock Splits" in historical_data:
        historical_data = historical_data.drop(columns=["Stock Splits"])
    elif "Capital Gains" in historical_data:
        historical_data = historical_data.drop(columns=["Capital Gains"])

    if "Dividends" not in historical_data:
        # If there are no dividends, create a column with 0.0 values
        historical_data["Dividends"] = 0.0

    historical_data = historical_data[
        ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    ]

    historical_data = helpers.enrich_historical_data(
        historical_data=historical_data,
        start=start,
        end=end,
        return_column=return_column,
    )

    return historical_data


# How Yahoo Finance names each intraday interval and the days of history it keeps of it.
INTRADAY_INTERVALS = {
    "1min": ("1m", 7),
    "5min": ("5m", 59),
    "15min": ("15m", 59),
    "30min": ("30m", 59),
    "1hour": ("1h", 729),
}


def get_intraday_data(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1hour",
    return_column: str = "Close",
) -> pd.DataFrame:
    """
    Retrieves the intraday prices of a ticker from Yahoo Finance, in the form of
    `fmp_model.get_intraday_data`: each bar at the minute it starts, in UTC. Yahoo Finance
    keeps one-minute bars for a week, bars of 5 to 30 minutes for about 60 days and hourly
    bars for about two years; of a longer range the days it keeps are returned, with a warning.

    Args:
        ticker (str): The ticker.
        start (str, optional): The first UTC day (YYYY-MM-DD). Defaults to None, five days ago.
        end (str, optional): The last UTC day (YYYY-MM-DD). Defaults to None, today.
        interval (str, optional): "1min", "5min", "15min", "30min" or "1hour". Defaults to "1hour".
        return_column (str, optional): The column the return is calculated on. Defaults to "Close".

    Returns:
        pd.DataFrame: The Open, High, Low, Close, Volume, Return and Cumulative Return per
        bar, empty when Yahoo Finance has none.
    """
    if interval not in INTRADAY_INTERVALS:
        return pd.DataFrame()

    yahoo_interval, days_kept = INTRADAY_INTERVALS[interval]
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    last_day = pd.Timestamp(end) if end else today
    first_day = pd.Timestamp(start) if start else last_day - pd.Timedelta(days=5)
    first_kept = today - pd.Timedelta(days=days_kept)

    if first_day < first_kept:
        logger.warning(
            "Yahoo Finance keeps the %s prices of the last %s days, so they start on %s.",
            interval,
            days_kept,
            first_kept.date(),
            extra=logger_model.QUALIFIES_ANSWER,
        )
        first_day = first_kept

    if first_day > last_day:
        return pd.DataFrame()

    try:
        # A UTC day can start on the day before in the exchange's own time.
        bars = yf.Ticker(to_yahoo_finance_symbol(ticker)).history(
            start=max(first_day - pd.Timedelta(days=1), first_kept).strftime(
                "%Y-%m-%d"
            ),
            end=(last_day + pd.Timedelta(days=2)).strftime("%Y-%m-%d"),
            interval=yahoo_interval,
            auto_adjust=False,
            actions=False,
        )
    except Exception as error:  # noqa: BLE001 - Yahoo Finance fails in many ways
        report_failed_request(error)
        logger.info(
            "Yahoo Finance intraday prices of %s could not be retrieved: %s",
            ticker,
            error,
        )
        return pd.DataFrame()

    if not isinstance(bars, pd.DataFrame) or bars.empty:
        return pd.DataFrame()

    bar_times = pd.DatetimeIndex(bars.index).tz_convert("UTC").tz_localize(None)
    in_range = (bar_times.normalize() >= first_day) & (
        bar_times.normalize() <= last_day
    )
    bars = bars.loc[in_range, ["Open", "High", "Low", "Close", "Volume"]]
    bars.index = bar_times[in_range].to_period(freq="min")
    bars.index.name = "date"
    bars = bars[~bars.index.duplicated(keep="first")].dropna(subset=["Close"])

    if bars.empty:
        return pd.DataFrame()

    record_source(policy_model.YAHOO_FINANCE)

    return helpers.enrich_historical_data(
        historical_data=bars, start=start, end=end, return_column=return_column
    )


def get_historical_statistics(ticker: str) -> pd.Series:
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

    These describe the instrument itself (its currency, exchange and listing date)
    rather than its price, so they change very rarely and are cached per ticker.

    Args:
        ticker (str): the ticker to retrieve statistics for.

    Returns:
        pd.Series: A Series containing the statistics for the given ticker.
    """
    cache = get_active_cache()

    if cache is not None:
        cached_statistics = cache.get(
            source=policy_model.YAHOO_FINANCE,
            dataset="historical_statistics",
            entity=to_yahoo_finance_symbol(ticker),
        )

        if cached_statistics is not None:
            return cached_statistics

    try:
        # The metadata of the chart, which yfinance requests with the last five days of hourly bars (and, for a ticker it has not seen before, a first request for its exchange time zone). Without price repair the currency is the one Yahoo Finance quotes the prices in (GBp for a London listing), as in the historical data. yfinance logs a symbol it does not know, which is counted as a failed request below instead.  # noqa: E501
        with quiet_yfinance():
            statistics = dict(
                yf.Ticker(to_yahoo_finance_symbol(ticker)).get_history_metadata(
                    repair=False
                )
            )

        # The dates are the exchange's calendar dates: a timestamp read in the machine's own
        # timezone would move a day for users east or west of it.
        exchange_offset = timedelta(seconds=statistics.get("gmtoffset") or 0)

        # Counted from the epoch rather than with datetime.fromtimestamp, which raises an
        # OSError on Windows for the negative timestamps of stocks first traded before 1970
        # (such as KO, IBM and XOM).
        epoch = datetime(1970, 1, 1, tzinfo=UTC)

        # yfinance before 1.6 gives whole seconds since the epoch; from 1.6 it gives a datetime that
        # is already in the exchange's time zone.
        for timestamp_data in ["firstTradeDate", "regularMarketTime"]:
            value = statistics.get(timestamp_data)
            if isinstance(value, datetime):
                statistics[timestamp_data] = value.strftime("%Y-%m-%d")
            elif value:
                statistics[timestamp_data] = (
                    epoch + timedelta(seconds=value) + exchange_offset
                ).strftime("%Y-%m-%d")
    except (
        OSError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
    ):
        # Yahoo Finance knows no chart of a symbol such as the "Portfolio" a Portfolio's Toolkit includes, which yfinance answers with metadata lacking the exchange time zone (a KeyError). A timeout, a rate limit or an unexpected answer is reported the same way, so one ticker does not fail the rest.  # noqa: E501
        error_model.report_request_failure()
        return pd.Series()
    except CACHE_DATABASE_ERRORS as error:
        report_cache_database_error(error)
        error_model.report_request_failure()
        return pd.Series()

    columns = {
        "currency": "Currency",
        "symbol": "Symbol",
        "exchangeName": "Exchange Name",
        "instrumentType": "Instrument Type",
        "firstTradeDate": "First Trade Date",
        "regularMarketTime": "Regular Market Time",
        "gmtoffset": "GMT Offset",
        "timezone": "Timezone",
        "exchangeTimezoneName": "Exchange Timezone Name",
    }

    statistics = pd.Series(
        {name: statistics[key] for key, name in columns.items() if key in statistics},
        dtype=object,
    )

    if statistics.empty:
        error_model.report_request_failure()
        return statistics

    record_source(policy_model.YAHOO_FINANCE)

    if cache is not None:
        cache.set(
            source=policy_model.YAHOO_FINANCE,
            dataset="historical_statistics",
            entity=to_yahoo_finance_symbol(ticker),
            data=statistics,
        )

    return statistics


def convert_isin_to_ticker(isin_code: str) -> str:
    """
    Converts an ISIN code to a ticker symbol with the search of Yahoo Finance, which ranks
    the primary listing first.

    Args:
        isin_code (str): The ISIN code to convert.

    Returns:
        str: The corresponding ticker symbol if found, otherwise the original ISIN code (or
        the input itself when it is not an ISIN).
    """
    if not re.match("^([A-Z]{2})([A-Z0-9]{9})([0-9])$", isin_code):
        return isin_code

    try:
        # Only the best match is needed, so no news, lists or other parts of the search are requested.  # noqa: E501
        quotes = yf.Search(
            isin_code,
            max_results=1,
            news_count=0,
            lists_count=0,
            include_cb=False,
            recommended=0,
        ).quotes
        symbol = quotes[0]["symbol"] if quotes else None
    except (OSError, yf.exceptions.YFException) as error:
        error_model.report_request_failure()
        logger.warning(
            "Request failed for ISIN %s: %s. Returning ISIN.", isin_code, error
        )
        return isin_code
    except CACHE_DATABASE_ERRORS as error:
        report_cache_database_error(error)
        error_model.report_request_failure()
        logger.warning(
            "Request failed for ISIN %s: %s. Returning ISIN.", isin_code, error
        )
        return isin_code
    except (KeyError, ValueError, IndexError, TypeError):
        logger.warning(
            "Could not parse response for ISIN %s. Returning ISIN.", isin_code
        )
        return isin_code

    if not symbol:
        logger.warning(
            "Could not find a ticker for ISIN %s. Returning ISIN.", isin_code
        )
        return isin_code

    record_source(policy_model.YAHOO_FINANCE)
    logger.info("Converted ISIN %s to ticker %s", isin_code, symbol)

    return symbol


def report_failed_request(error: Exception) -> None:
    """
    Reports an error of yfinance as a failed request when it is one (no connection, a timeout,
    a rate limit or a broken cache database), rather than Yahoo Finance having no such data.

    Args:
        error (Exception): The error yfinance raised.
    """
    if isinstance(error, CACHE_DATABASE_ERRORS):
        report_cache_database_error(error)
        error_model.report_request_failure()
    elif isinstance(error, OSError | yf.exceptions.YFRateLimitError):
        error_model.report_request_failure()


def get_option_expiry_dates(ticker: str) -> list[str]:
    """
    Retrieves the dates on which the listed options of a ticker expire.

    Args:
        ticker (str): The ticker symbol to retrieve the option expiry dates for.

    Returns:
        list[str]: The option expiry dates in 'YYYY-MM-DD' format, empty when Yahoo Finance
        lists no options for the ticker or cannot be reached.
    """
    try:
        expiry_dates = list(yf.Ticker(to_yahoo_finance_symbol(ticker)).options)
    except Exception as error:  # noqa: BLE001 - Yahoo Finance fails in many ways
        report_failed_request(error)
        logger.info("Yahoo Finance has no options of %s (%s).", ticker, error)
        return []

    if expiry_dates:
        record_source(policy_model.YAHOO_FINANCE)

    return expiry_dates


def get_option_chain(
    ticker: str, expiration_date: str, put_option: bool = False
) -> tuple[pd.DataFrame, float]:
    """
    Retrieves the option chain (calls or puts) of a ticker for one expiration date, as
    Yahoo Finance reports it, with the price of the underlying quoted with the chain.

    Args:
        ticker (str): The ticker symbol to retrieve the option chain for.
        expiration_date (str): The expiration date of the options (format: 'YYYY-MM-DD').
        put_option (bool, optional): If True, the puts; otherwise, the calls. Defaults to False.

    Returns:
        tuple[pd.DataFrame, float]: The option chain with Yahoo Finance's column names and the
        price of the underlying (NaN when Yahoo Finance does not report it). The chain is
        empty, with a warning, when it cannot be retrieved.
    """
    try:
        option_chain = yf.Ticker(to_yahoo_finance_symbol(ticker)).option_chain(
            expiration_date
        )
        options = option_chain.puts if put_option else option_chain.calls
        # The price of the underlying quoted with the chain, so metrics that combine
        # the two use prices of the same moment rather than the last historical close.
        underlying_price = (option_chain.underlying or {}).get(
            "regularMarketPrice", np.nan
        )
    except Exception as error:  # noqa: BLE001 - Yahoo Finance fails in many ways
        report_failed_request(error)
        # A warning, so the answer says which ticker is left out and why.
        logger.warning(
            "No options data is available for %s expiring on %s, so it is left out (%s).",
            ticker,
            expiration_date,
            error,
        )
        return pd.DataFrame(), np.nan

    record_source(policy_model.YAHOO_FINANCE)

    return options, underlying_price


# The lists of movers Yahoo Finance keeps, and what they leave out.
MARKET_MOVERS = {
    "gainers": ("day_gainers", " and a price of at least $5 that rose more than 3%"),
    "losers": ("day_losers", " and a price of at least $5 that fell more than 2.5%"),
    "most_active": ("most_actives", " and more than 5 million shares traded"),
}
MAXIMUM_MARKET_MOVERS = 100


def get_market_movers(ranking: str) -> pd.DataFrame:
    """
    Retrieve the stocks that rose or fell the most or were traded the most on the current or last trading day.

    Yahoo Finance lists US stocks with a market capitalization of at least $2 billion, which a warning says.

    Args:
        ranking (str): The list, one of "gainers", "losers" or "most_active".

    Returns:
        pd.DataFrame: The price, name, change (also as a decimal of the previous close) and exchange per symbol,
        the largest move or volume first. It is empty when Yahoo Finance cannot be reached.
    """
    query, selection = MARKET_MOVERS[ranking]

    try:
        with quiet_yfinance():
            quotes = yf.screen(query, count=MAXIMUM_MARKET_MOVERS)["quotes"]
    except (
        OSError,
        # An answer without a result, which yfinance reads as if it had one.
        LookupError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
        *CACHE_DATABASE_ERRORS,
    ) as error:
        report_failed_request(error)
        logger.error("Could not reach Yahoo Finance for the market movers (%s).", error)
        return pd.DataFrame()

    if not quotes:
        return pd.DataFrame()

    record_source(policy_model.YAHOO_FINANCE)
    logger.warning(
        "The list comes from Yahoo Finance, which includes US stocks with a market capitalization "
        "of at least $2 billion%s.",
        selection,
        extra=logger_model.QUALIFIES_ANSWER,
    )

    # Quotes can leave out a field, such as the long name.
    quotes = pd.DataFrame(quotes).reindex(
        columns=[
            "symbol",
            "regularMarketPrice",
            "longName",
            "shortName",
            "regularMarketChange",
            "regularMarketChangePercent",
            "fullExchangeName",
        ]
    )

    return pd.DataFrame(
        {
            "Price": quotes["regularMarketPrice"],
            "Name": quotes["longName"].fillna(quotes["shortName"]),
            "Change": quotes["regularMarketChange"],
            "Change %": quotes["regularMarketChangePercent"] / 100,
            "Exchange": quotes["fullExchangeName"],
        }
    ).set_index(quotes["symbol"].rename("Symbol"))


def get_price_history(ticker: str) -> pd.DataFrame | None:
    """
    Retrieves every daily price of a ticker with its dividends and stock splits from Yahoo Finance.

    Args:
        ticker (str): The ticker.

    Returns:
        pd.DataFrame | None: The prices by day, adjusted for splits but not for dividends, empty for a
        ticker Yahoo Finance does not know and None when it could not be reached.
    """
    try:
        with quiet_yfinance():
            prices = yf.Ticker(to_yahoo_finance_symbol(ticker)).history(
                period="max", interval="1d", auto_adjust=False, actions=True
            )
    except Exception as error:  # noqa: BLE001 - Yahoo Finance fails in many ways
        report_failed_request(error)
        logger.info(
            "Yahoo Finance prices of %s could not be retrieved: %s", ticker, error
        )
        return None

    if prices is None or prices.empty:
        # An empty dictionary is a ticker Yahoo Finance does not know.
        return pd.DataFrame() if get_info_of_ticker(ticker) == {} else None

    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()

    return prices.sort_index()


def get_events(ticker: str, events: str) -> pd.Series | None:
    """
    Retrieves every dividend or stock split Yahoo Finance reports for a ticker.

    Args:
        ticker (str): The ticker.
        events (str): "dividends" (per share, split-adjusted as FinancialModelingPrep's
            adjDividend is) or "splits" (new shares per old share).

    Returns:
        pd.Series | None: The events by their date, empty when there are none and None when
        Yahoo Finance could not be reached.
    """
    # The events come with the prices. yfinance's own dividends and splits are empty both when there are none and when the request failed, while a listed ticker always has prices.  # noqa: E501
    prices = get_price_history(ticker)

    if prices is None or prices.empty:
        return None if prices is None else pd.Series(dtype=float)

    column = {"dividends": "Dividends", "splits": "Stock Splits"}[events]
    values = prices.get(column, pd.Series(dtype=float))
    values = values[values > 0].astype(float).rename(None)

    if values.empty:
        return pd.Series(dtype=float)

    record_source(policy_model.YAHOO_FINANCE)
    values.index = pd.DatetimeIndex(values.index).to_period("D")

    return values


def get_dividends(ticker: str) -> pd.Series:
    """
    Retrieves every dividend Yahoo Finance reports for a ticker, split-adjusted as
    FinancialModelingPrep's adjDividend is.

    Args:
        ticker (str): The ticker symbol to retrieve the dividends for.

    Returns:
        pd.Series: The dividend per share indexed by a daily PeriodIndex of the payment
        dates, empty when Yahoo Finance has none or cannot be reached.
    """
    dividends = get_events(ticker, "dividends")

    return pd.Series(dtype=float) if dividends is None else dividends


def get_dividend_calendar(ticker: str) -> pd.DataFrame | None:
    """
    Retrieves the dividends of a ticker from Yahoo Finance in the form of
    `fmp_model.get_dividend_calendar`. Yahoo Finance gives the split-adjusted amount on the
    ex-dividend date only, so the other columns are empty.

    Args:
        ticker (str): The ticker.

    Returns:
        pd.DataFrame | None: The dividends by their ex-dividend date, empty when there are
        none and None when Yahoo Finance could not be reached.
    """
    dividends = get_events(ticker, "dividends")

    if dividends is None or dividends.empty:
        return None if dividends is None else pd.DataFrame()

    return pd.DataFrame(
        {
            "Adj Dividend": dividends,
            "Dividend": np.nan,
            "Yield": np.nan,
            "Record Date": None,
            "Payment Date": None,
            "Declaration Date": None,
        }
    ).rename_axis("date")


def get_stock_splits(ticker: str) -> pd.DataFrame | None:
    """
    Retrieves the stock splits of a ticker from Yahoo Finance in the form of
    `fmp_model.get_stock_splits`, a 4-for-1 split as numerator 4 and denominator 1.

    Args:
        ticker (str): The ticker.

    Returns:
        pd.DataFrame | None: The splits by their date, empty when there are none and None
        when Yahoo Finance could not be reached.
    """
    ratios = get_events(ticker, "splits")

    if ratios is None or ratios.empty:
        return None if ratios is None else pd.DataFrame()

    # The larger side over the smaller, so a 1-for-2500 reverse split keeps its size.
    fractions = [
        Fraction(max(ratio, 1 / ratio)).limit_denominator(1000) for ratio in ratios
    ]

    return pd.DataFrame(
        {
            "Numerator": [
                fraction.numerator if ratio >= 1 else fraction.denominator
                for fraction, ratio in zip(fractions, ratios, strict=True)
            ],
            "Denominator": [
                fraction.denominator if ratio >= 1 else fraction.numerator
                for fraction, ratio in zip(fractions, ratios, strict=True)
            ],
            "Split Type": "stock-split",
        },
        index=ratios.index.to_timestamp().rename("Date"),
    )


# CME futures month codes, one letter per calendar month.
_MONTH_CODES: dict[int, str] = {
    1: "F",
    2: "G",
    3: "H",
    4: "J",
    5: "K",
    6: "M",
    7: "N",
    8: "Q",
    9: "U",
    10: "V",
    11: "X",
    12: "Z",
}

# (root, exchange suffix) in Yahoo's dated futures notation, e.g. CLZ26.NYM.
COMMODITY_TICKERS: dict[str, tuple[str, str]] = {
    "Crude Oil": ("CL", "NYM"),
    "Natural Gas": ("NG", "NYM"),
    "Gold": ("GC", "CMX"),
    "Silver": ("SI", "CMX"),
    "Copper": ("HG", "CMX"),
    "Corn": ("ZC", "CBT"),
    "Wheat": ("ZW", "CBT"),
    "Soybeans": ("ZS", "CBT"),
}


def get_commodity_forward_curve(
    commodity: str,
    start_date: str,
    end_date: str,
    contracts: int = 12,
) -> pd.DataFrame:
    """
    Retrieve the futures curve of a commodity from Yahoo Finance: the daily closing price of each dated futures
    contract over the coming calendar months.

    These are the contracts of the coming calendar months, such as Crude Oil's December 2026 and January 2027
    contracts, rather than a single continuous or spot price.

    This is what a Schwartz-Smith (2000) two-factor commodity price model needs to
    back out the convenience-yield term structure under the risk-neutral (Q)
    measure -- the curve's shape (contango or backwardation) at each point in time
    is exactly what a single spot price series cannot reveal.

    Not every commodity has a listed contract for every calendar month (grains in
    particular only trade specific delivery months), so months with no listed (or an
    expired) contract are skipped and later months are tried instead, until the requested
    number of contracts is found.

    Args:
        commodity (str): The commodity to retrieve the curve for. Options are: "Crude Oil" (WTI crude oil), "Natural
            Gas" (Henry Hub natural gas), "Gold" (gold), "Silver" (silver), "Copper" (copper), "Corn" (corn), "Wheat"
            (wheat), "Soybeans" (soybeans).
        start_date (str): Start date in YYYY-MM-DD format.
        end_date (str): End date in YYYY-MM-DD format.
        contracts (int, optional): The number of contracts to return, the nearest
            listed ones from the current month on. Defaults to 12.

    Raises:
        InvalidArgumentError: If the commodity is not one of the supported names.

    Returns:
        pd.DataFrame: A DataFrame indexed by date, with one column per contract
            labeled by its delivery month (e.g. "2026-12"), containing that
            contract's daily closing price over its trading life. Columns are NaN
            outside the date range the contract actually traded in.
    """
    check_option("commodity", commodity, tuple(COMMODITY_TICKERS))

    root, exchange = COMMODITY_TICKERS[commodity]
    today = datetime.today()
    cache = get_active_cache()

    curve: dict[str, pd.Series] = {}
    tried, reached = 0, True
    # The months are scanned until `contracts` contracts are found, since the nearest ones
    # may have expired and some commodities only list a few delivery months a year.
    for months_ahead in range(contracts * 3 + 3):
        if len(curve) >= contracts:
            break
        month_index = today.month - 1 + months_ahead
        year = today.year + month_index // 12
        month = month_index % 12 + 1

        ticker = f"{root}{_MONTH_CODES[month]}{year % 100:02d}.{exchange}"

        # Each contract is cached separately, so a rebuild refetches only stale months.
        cached_contract = None
        fetch_start, fetch_end = start_date, end_date

        if cache is not None:
            plan = cache.plan(
                source=policy_model.YAHOO_FINANCE,
                dataset="futures",
                entities=[ticker],
                start=start_date,
                end=end_date,
            )
            cached_contract = plan.cached.get(ticker)
            fetch_span = plan.get_fetch_span(ticker)

            if fetch_span is None:
                if cached_contract is not None and not cached_contract.empty:
                    curve[f"{year}-{month:02d}"] = cached_contract["Close"]

                continue

            fetch_start = fetch_span[0].strftime("%Y-%m-%d")
            fetch_end = fetch_span[1].strftime("%Y-%m-%d")

        # Yahoo Finance's end date is exclusive, so the day after includes the end date.
        # yfinance logs every month without a listed contract as "possibly delisted",
        # which is expected while scanning, so its logger is quiet for the request.
        tried += 1
        try:
            for attempt in range(2):
                try:
                    with quiet_yfinance():
                        contract_data = yf.Ticker(ticker).history(
                            start=fetch_start,
                            end=(
                                pd.Timestamp(fetch_end) + pd.Timedelta(days=1)
                            ).strftime("%Y-%m-%d"),
                        )
                    break
                except CACHE_DATABASE_ERRORS as error:
                    # A database locked by the thread of another commodity is retried once.
                    if attempt == 1 or not is_cache_database_locked(error):
                        raise
        except (
            OSError,
            yf.exceptions.YFRateLimitError,
            *CACHE_DATABASE_ERRORS,
        ) as error:
            # curl's connection errors are OSErrors; the other months would fail alike, as they would after a rate limit or with a broken cache database.  # noqa: E501
            report_failed_request(error)
            logger.error(
                "Could not reach Yahoo Finance for the %s futures (%s).",
                commodity,
                error,
            )
            reached = False
            break

        if not contract_data.empty:
            record_source(policy_model.YAHOO_FINANCE)
            contract_data.index = pd.to_datetime(contract_data.index).tz_localize(None)
            contract_data = frame_model.slice_frame(
                contract_data, fetch_start, fetch_end
            )

            if cache is not None:
                cache.store(
                    source=policy_model.YAHOO_FINANCE,
                    dataset="futures",
                    entity=ticker,
                    data=contract_data,
                    start=fetch_start,
                    end=fetch_end,
                )

        if cached_contract is not None and not cached_contract.empty:
            contract_data = frame_model.merge_frames(cached_contract, contract_data)
            contract_data = frame_model.slice_frame(contract_data, start_date, end_date)

        if contract_data.empty:
            continue

        curve[f"{year}-{month:02d}"] = contract_data["Close"]

    if not curve:
        if tried and reached:
            logger.warning(
                "Yahoo Finance returned no data for any of the %s %s futures contracts "
                "tried, so no futures curve is returned.",
                tried,
                commodity,
            )
        return pd.DataFrame()

    forward_curve = pd.DataFrame(curve)
    expiration_dates = pd.to_datetime(forward_curve.index)

    # Cached contracts are already tz-naive, and tz_localize(None) rejects those.
    if expiration_dates.tz is not None:
        expiration_dates = expiration_dates.tz_localize(None)

    forward_curve.index = expiration_dates.to_period(freq="D")
    forward_curve.index.name = "Date"
    forward_curve = forward_curve.sort_index()

    return forward_curve


# The rows of a quote and of a profile as the Toolkit names them, with the Yahoo Finance fields they come from
# (the first one that holds a value), so the answer has the same rows whichever source gave it.
QUOTE_FIELDS = (
    ("Symbol", ("symbol",)),
    ("Name", ("longName", "shortName")),
    ("Price", ("currentPrice", "regularMarketPrice")),
    ("Change", ("regularMarketChange",)),
    ("Change %", ("regularMarketChangePercent",)),
    ("Day Low", ("dayLow", "regularMarketDayLow")),
    ("Day High", ("dayHigh", "regularMarketDayHigh")),
    ("Year High", ("fiftyTwoWeekHigh",)),
    ("Year Low", ("fiftyTwoWeekLow",)),
    ("Market Capitalization", ("marketCap",)),
    ("Price Average 50 Days", ("fiftyDayAverage",)),
    ("Price Average 200 Days", ("twoHundredDayAverage",)),
    ("Exchange", ("exchange",)),
    ("Volume", ("regularMarketVolume", "volume")),
    ("Average Volume", ("averageVolume",)),
    ("Open", ("open", "regularMarketOpen")),
    ("Previous Close", ("regularMarketPreviousClose", "previousClose")),
    ("EPS", ("trailingEps",)),
    ("PE", ("trailingPE",)),
    ("Shares Outstanding", ("sharesOutstanding",)),
    ("Timestamp", ("regularMarketTime",)),
)
PROFILE_FIELDS = (
    ("Symbol", ("symbol",)),
    ("Price", ("currentPrice", "regularMarketPrice")),
    ("Beta", ("beta",)),
    ("Market Capitalization", ("marketCap",)),
    ("Volume", ("regularMarketVolume", "volume")),
    ("Average Volume", ("averageVolume",)),
    ("Last Dividend", ("lastDividendValue",)),
    ("Change", ("regularMarketChange",)),
    ("Change %", ("regularMarketChangePercent",)),
    ("Company Name", ("longName", "shortName")),
    ("Currency", ("currency",)),
    ("Exchange", ("exchange",)),
    ("Exchange Full Name", ("fullExchangeName",)),
    ("Industry", ("industry",)),
    ("Website", ("website",)),
    ("Description", ("longBusinessSummary",)),
    ("Sector", ("sector",)),
    ("Country", ("country",)),
    ("Full Time Employees", ("fullTimeEmployees",)),
    ("Phone", ("phone",)),
    ("Address", ("address1",)),
    ("City", ("city",)),
    ("State", ("state",)),
    ("ZIP Code", ("zip",)),
    ("isEtf", ("isEtf",)),
    ("isFund", ("isFund",)),
)


HTTP_NOT_FOUND = 404

# What an analyst did with the grade, as Financial Modeling Prep names it.
GRADE_ACTIONS = {
    "main": "Maintain",
    "reit": "Reiterate",
    "up": "Upgrade",
    "down": "Downgrade",
    "init": "Initiate",
}

# The analysts' recommendations, under their names in the Finance Toolkit.
RECOMMENDATION_COLUMNS = {
    "strongBuy": "Strong Buy",
    "buy": "Buy",
    "hold": "Hold",
    "sell": "Sell",
    "strongSell": "Strong Sell",
}

PRICE_TARGET_FIELDS = {
    "Target Consensus": "targetMeanPrice",
    "Target Median": "targetMedianPrice",
    "Target High": "targetHighPrice",
    "Target Low": "targetLowPrice",
}


def get_analyst_table(ticker: str, table: str) -> pd.DataFrame | None:
    """
    Retrieves a table with the views of analysts on a company from Yahoo Finance.

    Args:
        ticker (str): The ticker.
        table (str): "upgrades_downgrades" (every grade and price target by the time it was published, for
            companies listed in the United States) or "recommendations" (the number of analysts per
            recommendation in the latest four months).

    Returns:
        pd.DataFrame | None: The table, empty when there is none and None when Yahoo Finance could not be
        reached.
    """
    try:
        with quiet_yfinance():
            views = getattr(yf.Ticker(to_yahoo_finance_symbol(ticker)), table)
    except yf.exceptions.YFDataException:
        # Yahoo Finance answered that there are none.
        return pd.DataFrame()
    except (
        OSError,
        IndexError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
        *CACHE_DATABASE_ERRORS,
    ) as error:
        report_failed_request(error)
        return None

    if views is None or views.empty:
        # yfinance gives an empty table for a request that failed as well.
        return None if get_info_of_ticker(ticker) is None else pd.DataFrame()

    record_source(policy_model.YAHOO_FINANCE)

    return views


def select_dates(
    data: pd.DataFrame, start_date: str | None, end_date: str | None
) -> pd.DataFrame:
    """The rows whose Date, the first index level, lies between two dates, both included."""
    dates = data.index.get_level_values(0)

    if start_date:
        data = data[dates >= pd.Timestamp(start_date)]
        dates = data.index.get_level_values(0)
    if end_date:
        data = data[dates <= pd.Timestamp(end_date)]

    return data


def get_stock_grades(
    ticker: str, start_date: str | None = None, end_date: str | None = None
) -> pd.DataFrame | None:
    """
    Retrieves the grades analysts gave a company from Yahoo Finance in the form of
    `fmp_model.get_stock_grades`.

    Args:
        ticker (str): The ticker.
        start_date (str | None): The first date. Defaults to None, all of them.
        end_date (str | None): The last date. Defaults to None, all of them.

    Returns:
        pd.DataFrame | None: The Previous Grade, New Grade and Action by date and grading company, empty
        when there are none and None when Yahoo Finance could not be reached.
    """
    grades = get_analyst_table(ticker, "upgrades_downgrades")

    if grades is None or grades.empty:
        return grades

    grades = pd.DataFrame(
        {
            "Previous Grade": grades["FromGrade"].replace("", np.nan).to_numpy(),
            "New Grade": grades["ToGrade"].replace("", np.nan).to_numpy(),
            "Action": grades["Action"].replace(GRADE_ACTIONS).to_numpy(),
        },
        index=pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(grades.index).normalize(), grades["Firm"]],
            names=["Date", "Grading Company"],
        ),
    ).sort_index()

    return select_dates(grades, start_date, end_date)


def adjust_targets_for_splits(targets: pd.DataFrame, splits: pd.Series) -> pd.Series:
    """
    Adjusts published price targets for stock splits. Yahoo Finance gives most targets as they were
    published, some already adjusted, and a target of just after a split can still be of before it.

    Each target is divided by the splits since. Another run of the latest splits is used when that gives a
    target more than 60% from the price, the other one is at least twice as near, and it agrees with the
    nearest target of the same company within a year that is not in doubt. The price alone does not tell: a
    target can be far from it for its own sake.

    Args:
        targets (pd.DataFrame): The Date, Analyst Company, Price Target and Price When Posted, which is
            split-adjusted.
        splits (pd.Series): The new shares per old share by the date of the split.

    Returns:
        pd.Series: The adjusted targets.
    """
    published, dates = targets["Price Target"], targets["Date"]
    adjusted = published / [splits[splits.index > date].prod() for date in dates]
    distance = np.log(adjusted / targets["Price When Posted"]).abs()
    certain = distance <= np.log(1.6)

    if splits.empty:
        return adjusted

    result = adjusted.copy()

    for row in targets.index[distance > np.log(1.6)]:
        # Up to three months after a split a target can still be of before it.
        recent = splits[splits.index > dates[row] - pd.Timedelta(days=90)]
        others = published[row] / np.array([1, *recent[::-1].cumprod()])
        distances = np.abs(np.log(others / targets.loc[row, "Price When Posted"]))
        nearest = others[distances.argmin()]

        if distances.min() >= distance[row] / 2:
            continue

        same_company = targets["Analyst Company"] == targets.loc[row, "Analyst Company"]
        apart = (dates[certain & same_company] - dates[row]).abs()

        if apart.empty or apart.min() > pd.Timedelta(days=365):
            continue

        neighbour = adjusted[apart.idxmin()]
        if abs(np.log(nearest / neighbour)) < abs(np.log(adjusted[row] / neighbour)):
            result[row] = nearest

    return result


def get_published_targets(ticker: str) -> pd.DataFrame | None:
    """
    Retrieves every price target analysts published for a company from Yahoo Finance, adjusted for the
    stock splits since.

    Args:
        ticker (str): The ticker.

    Returns:
        pd.DataFrame | None: The Date, Analyst Company, Price Target and Price When Posted (the closing
        price of the trading day before) of each target, the oldest first, empty when there are none and
        None when Yahoo Finance could not be reached.
    """
    views = get_analyst_table(ticker, "upgrades_downgrades")

    if views is None or views.empty:
        return views

    # By the time of publication, so two targets of one company on a day keep their order.
    views = views.sort_index(kind="stable")
    targets = pd.DataFrame(
        {
            "Date": pd.DatetimeIndex(views.index).normalize().as_unit("ns"),
            "Analyst Company": views["Firm"].to_numpy(),
            "Price Target": pd.to_numeric(
                views["currentPriceTarget"], errors="coerce"
            ).to_numpy(),
        }
    )
    targets = targets[targets["Price Target"] > 0].drop_duplicates()

    if targets.empty:
        return pd.DataFrame()

    prices = get_price_history(ticker)

    if prices is None or prices.empty:
        return None

    closes = prices["Close"].dropna().rename("Price When Posted").rename_axis("Date")
    closes = closes.reset_index()
    closes["Date"] = closes["Date"].dt.as_unit("ns")
    targets = pd.merge_asof(targets, closes, on="Date", allow_exact_matches=False)
    splits = prices["Stock Splits"][prices["Stock Splits"] > 0]
    targets["Price Target"] = adjust_targets_for_splits(targets, splits)

    return targets


def get_price_target_history(
    ticker: str, start_date: str | None = None, end_date: str | None = None
) -> pd.DataFrame | None:
    """
    Retrieves the published price targets of a company from Yahoo Finance in the form of
    `fmp_model.get_price_target_history`.

    Args:
        ticker (str): The ticker.
        start_date (str | None): The first date. Defaults to None, all of them.
        end_date (str | None): The last date. Defaults to None, all of them.

    Returns:
        pd.DataFrame | None: The targets by date and analyst company, empty when there are none and None
        when Yahoo Finance could not be reached.
    """
    targets = get_published_targets(ticker)

    if targets is None or targets.empty:
        return targets

    targets["Implied Upside"] = (
        targets["Price Target"] / targets["Price When Posted"] - 1
    )
    targets = (
        helpers.add_target_changes(targets)
        .set_index(["Date", "Analyst Company"])
        .sort_index(kind="stable")
    )

    return select_dates(
        targets[
            [
                "Price Target",
                "Price When Posted",
                "Implied Upside",
                "Previous Target",
                "Previous Date",
                "Target Change",
            ]
        ],
        start_date,
        end_date,
    )


def get_price_targets(ticker: str) -> pd.Series | None:
    """
    Retrieves the current price targets of a company from Yahoo Finance in the form of
    `fmp_model.get_price_targets`.

    Args:
        ticker (str): The ticker.

    Returns:
        pd.Series | None: The consensus, median, highest and lowest target and, for a company whose
        published targets Yahoo Finance has, the number and the average of those of the last month,
        quarter, year and all time. Empty when there are no targets and None when Yahoo Finance could not
        be reached.
    """
    information = get_info_of_ticker(ticker)

    if information is None:
        return None

    if information.get("targetMeanPrice") is None:
        return pd.Series(dtype=object)

    record_source(policy_model.YAHOO_FINANCE)
    result: dict[str, object] = {
        row: information.get(field) for row, field in PRICE_TARGET_FIELDS.items()
    }
    targets = get_published_targets(ticker)

    if targets is None:
        logger.warning(
            "Yahoo Finance could not be reached for the published price targets of %s, so only the "
            "current ones are given.",
            ticker,
            extra=logger_model.QUALIFIES_ANSWER,
        )
    elif not targets.empty:
        today = pd.Timestamp.today().normalize()

        for window, start in (
            ("Last Month", today - pd.DateOffset(months=1)),
            ("Last Quarter", today - pd.DateOffset(months=3)),
            ("Last Year", today - pd.DateOffset(years=1)),
            ("All Time", targets["Date"].min()),
        ):
            published = targets.loc[targets["Date"] >= start, "Price Target"]
            result[f"{window} Count"] = len(published)
            result[f"{window} Average"] = published.mean()

        result["Latest Target Date"] = targets["Date"].max().strftime("%Y-%m-%d")

    return pd.Series(result, dtype=object)


def get_analyst_recommendations(
    ticker: str, start_date: str | None = None, end_date: str | None = None
) -> pd.DataFrame | None:
    """
    Retrieves the number of analysts per recommendation from Yahoo Finance in the form of
    `fmp_model.get_analyst_recommendations`, for the latest four months, which is all it has.

    Args:
        ticker (str): The ticker.
        start_date (str | None): The first date. Defaults to None, all of them.
        end_date (str | None): The last date. Defaults to None, all of them.

    Returns:
        pd.DataFrame | None: The counts and measures by the first day of the month, empty when there are
        none and None when Yahoo Finance could not be reached.
    """
    counts = get_analyst_table(ticker, "recommendations")

    if counts is None or counts.empty:
        return counts

    # The months are given as 0m (this month), -1m and so on.
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    dates = [
        this_month + pd.DateOffset(months=int(str(period).removesuffix("m")))
        for period in counts["period"]
    ]
    counts = helpers.add_recommendation_measures(
        counts.rename(columns=RECOMMENDATION_COLUMNS).set_axis(
            pd.DatetimeIndex(dates, name="Date")
        )
    )

    return select_dates(
        counts[counts["Analysts"] > 0].sort_index(), start_date, end_date
    )


def get_analyst_consensus(ticker: str) -> pd.Series | None:
    """
    Retrieves the current number of analysts per recommendation from Yahoo Finance in the form of
    `fmp_model.get_analyst_consensus`.

    Args:
        ticker (str): The ticker.

    Returns:
        pd.Series | None: The counts, the measures and the consensus, empty when there are none and None
        when Yahoo Finance could not be reached.
    """
    recommendations = get_analyst_recommendations(ticker)

    if recommendations is None or recommendations.empty:
        return None if recommendations is None else pd.Series(dtype=object)

    consensus = recommendations.iloc[-1].astype(object)
    # The mean recommendation in words: 1 is a strong buy and 5 a strong sell.
    consensus["Consensus"] = list(RECOMMENDATION_COLUMNS.values())[
        round(consensus["Mean Recommendation"]) - 1
    ]

    return consensus.rename(None)


# The information of a fund, under the names Financial Modeling Prep's has in the Finance Toolkit.
FUND_INFORMATION_FIELDS = (
    ("Name", ("longName", "shortName")),
    ("Description", ("longBusinessSummary",)),
    ("Category", ("category",)),
    ("ETF Company", ("fundFamily",)),
    ("Inception Date", ("fundInceptionDate",)),
    ("First Trade", ("firstTradeDateMilliseconds",)),
    ("Expense Ratio", ("netExpenseRatio",)),
    ("Assets Under Management", ("totalAssets",)),
    ("Average Volume", ("averageVolume",)),
    ("NAV", ("navPrice",)),
    ("NAV Currency", ("currency",)),
    ("isEtf", ("isEtf",)),
    ("isFund", ("isFund",)),
)

# The sectors of a fund, under the names of the sectors in a company profile.
FUND_SECTOR_NAMES = {
    "realestate": "Real Estate",
    "consumer_cyclical": "Consumer Cyclical",
    "basic_materials": "Basic Materials",
    "consumer_defensive": "Consumer Defensive",
    "technology": "Technology",
    "communication_services": "Communication Services",
    "financial_services": "Financial Services",
    "utilities": "Utilities",
    "industrials": "Industrials",
    "energy": "Energy",
    "healthcare": "Healthcare",
}


def get_fund_information(ticker: str) -> pd.Series | None:
    """
    Retrieves the information of an ETF or fund from Yahoo Finance: its name, category, provider,
    inception date, expense ratio, assets and net asset value.

    Args:
        ticker (str): The ticker of the fund.

    Returns:
        pd.Series | None: The information, with the expense ratio as a decimal, empty for a ticker that is
        not a fund and None when Yahoo Finance could not be reached.
    """
    table, without_data = get_company_rows([ticker], FUND_INFORMATION_FIELDS)

    if table.empty:
        return pd.Series(dtype=object) if without_data else None

    information = table[ticker]

    if not information["isEtf"] and not information["isFund"]:
        return pd.Series(dtype=object)

    # In seconds and in milliseconds since 1970. A fund cannot trade before its inception, so an inception date after its first trade is wrong at the source, as of VOO and VTI.  # noqa: E501
    if information["Inception Date"] * 1000 > information["First Trade"]:
        information["Inception Date"] = np.nan

    information = information.drop(["isEtf", "isFund", "First Trade"])
    # Given in percent.
    information["Expense Ratio"] = round(float(information["Expense Ratio"]) / 100, 8)
    if pd.notna(information["Inception Date"]):
        information["Inception Date"] = pd.Timestamp(
            information["Inception Date"], unit="s"
        ).strftime("%Y-%m-%d")

    # The currency is that of the listing. The net asset value and the assets are in the currency of the fund, which is not given: a fund in US dollars is often listed in euros or pence as well.  # noqa: E501
    if information["NAV Currency"] != "USD":
        information[["Assets Under Management", "NAV", "NAV Currency"]] = np.nan

    return information


def get_fund_portfolio(ticker: str) -> tuple[pd.Series, pd.DataFrame] | None:
    """
    Retrieves what an ETF or fund holds from Yahoo Finance: its weight per sector and its ten largest
    holdings. It does not publish the other holdings, nor the weights per country.

    Args:
        ticker (str): The ticker of the fund.

    Returns:
        tuple[pd.Series, pd.DataFrame] | None: The weight per sector, as a share of the whole fund, and the
        Name and Weight of the largest holdings by symbol, as decimals. Both are empty for a ticker that is
        not a fund, the first for a fund without stocks. None when Yahoo Finance could not be reached.
    """
    nothing = pd.Series(dtype=float), pd.DataFrame()

    try:
        with quiet_yfinance():
            fund = yf.Ticker(to_yahoo_finance_symbol(ticker)).funds_data
            sectors, holdings = fund.sector_weightings or {}, fund.top_holdings
            asset_classes = fund.asset_classes or {}
    except yf.exceptions.YFDataException:
        # Not a fund.
        return nothing
    except (
        OSError,
        IndexError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
        *CACHE_DATABASE_ERRORS,
    ) as error:
        # A symbol Yahoo Finance does not know.
        response = getattr(error, "response", None)
        if getattr(response, "status_code", None) == HTTP_NOT_FOUND:
            return nothing
        report_failed_request(error)
        return None

    record_source(policy_model.YAHOO_FINANCE)
    # The sectors are weights within the stocks of the fund, so of a fund with bonds they are part of it.
    in_stocks = asset_classes.get("stockPosition")
    weights = pd.Series(sectors, dtype=float).rename(index=FUND_SECTOR_NAMES)
    weights = (weights * (1 if in_stocks is None else in_stocks)).round(6)
    weights = weights if weights.sum() > 0 else pd.Series(dtype=float)
    weights.index.name = "Sector"
    holdings = (
        pd.DataFrame()
        if holdings is None or holdings.empty
        else holdings.rename(columns={"Holding Percent": "Weight"}).rename_axis("Asset")
    )

    return weights, holdings


def get_fund_sectors(ticker: str) -> pd.Series | None:
    """The weight per sector of a fund, see `get_fund_portfolio`."""
    portfolio = get_fund_portfolio(ticker)

    return None if portfolio is None else portfolio[0]


def get_fund_holdings(ticker: str) -> pd.DataFrame | None:
    """The ten largest holdings of a fund, see `get_fund_portfolio`."""
    portfolio = get_fund_portfolio(ticker)

    return None if portfolio is None else portfolio[1]


def get_info_of_ticker(ticker: str) -> dict | None:
    """
    Retrieves everything Yahoo Finance publishes about a ticker in one request: its latest price,
    trading statistics and company description.

    Args:
        ticker (str): The ticker to retrieve the information of.

    Returns:
        dict | None: The fields of the ticker, empty when Yahoo Finance does not know it and None when
        it could not be reached.
    """
    try:
        with quiet_yfinance():
            information = yf.Ticker(to_yahoo_finance_symbol(ticker)).get_info() or {}
    except (
        OSError,
        IndexError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        yf.exceptions.YFException,
        *CACHE_DATABASE_ERRORS,
    ) as error:
        report_failed_request(error)
        return None

    # A symbol Yahoo Finance does not know still answers with a few fields, such as the trailing PEG ratio.
    if not any(
        information.get(field) is not None
        for field in ("regularMarketPrice", "currentPrice", "longName")
    ):
        return {}

    return information


def get_company_rows(
    tickers: list[str], fields: tuple[tuple[str, tuple[str, ...]], ...]
) -> tuple[pd.DataFrame, list[str]]:
    """
    A table of company rows with the tickers as columns, from Yahoo Finance.

    Args:
        tickers (list[str]): The tickers to retrieve.
        fields (tuple): The rows, each the Toolkit's name of the row and the Yahoo Finance fields it comes
            from, the first one that holds a value.

    Returns:
        tuple[pd.DataFrame, list[str]]: The table, with a row empty for a ticker that does not have it,
        and the tickers Yahoo Finance does not know. A ticker it could not be reached for is in neither.
        The daily change is a decimal (0.0125 is +1.25%).
    """
    results = helpers.run_in_parallel(
        get_info_of_ticker, [(ticker,) for ticker in tickers]
    )
    columns: dict[str, pd.Series] = {}
    without_data: list[str] = []

    for ticker, found in zip(tickers, results, strict=True):
        if found is None:
            continue

        if not found:
            without_data.append(ticker)
            continue

        # The marks the Portfolio tells a stock from a fund by, as the other source gives them.
        information = {
            **found,
            "isEtf": found.get("quoteType") == "ETF",
            "isFund": found.get("quoteType") == "MUTUALFUND",
        }
        values = {
            row: next(
                (information[key] for key in keys if information.get(key) is not None),
                np.nan,
            )
            for row, keys in fields
        }
        # Yahoo Finance quotes the change in percent, as the other source does.
        if pd.notna(values.get("Change %", np.nan)):
            values["Change %"] = round(float(values["Change %"]) / 100, 10)

        columns[ticker] = pd.Series(values, dtype=object)

    if not columns:
        return pd.DataFrame(), without_data

    record_source(policy_model.YAHOO_FINANCE)

    return pd.DataFrame(columns).loc[[row for row, _ in fields]], without_data
