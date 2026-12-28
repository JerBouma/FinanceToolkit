"""Discovery Module"""

__docformat__ = "google"

import numbers
import os
from collections.abc import Callable

import numpy as np
import pandas as pd

from financetoolkit import fmp_model
from financetoolkit.cache import cache_controller
from financetoolkit.discovery import discovery_model
from financetoolkit.fmp_model import check_congress_chamber
from financetoolkit.models.valuation import damodaran_model
from financetoolkit.utilities import error_model, logger_model, validation_model
from financetoolkit.utilities.dataframe_model import filter_shown_columns
from financetoolkit.utilities.error_model import (
    InvalidArgumentError,
    check_option,
    handle_errors,
)
from financetoolkit.utilities.sources_model import track_sources, without_sources
from financetoolkit.utilities.transform_model import transform_result

# ruff: noqa: E501

# Displays messages, warnings and errors when the Finance Toolkit hits issues.
logger_model.setup_logger()
logger = logger_model.get_logger()


def _validate_arguments(
    start_date: str | None = None,
    end_date: str | None = None,
    date: str | None = None,
    **counts: int | None,
) -> None:
    """
    Checks the dates and counts a Discovery method is called with before any request is
    made. The endpoints ignore a date or count they cannot read and return their default
    selection instead, which would look like a valid answer to the question asked.

    Args:
        start_date (str | None): The start date, written as YYYY-MM-DD.
        end_date (str | None): The end date, written as YYYY-MM-DD.
        date (str | None): A single date, written as YYYY-MM-DD.
        **counts (int | None): Counts such as limit or pages, which must be whole numbers
            of at least one (page, which starts at zero, at least zero).

    Raises:
        InvalidArgumentError: When a date cannot be read, the start is after the end, or a
            count is out of range.
        TypeError: When a count is not a whole number.
    """
    for name, value in (
        ("start_date", start_date),
        ("end_date", end_date),
        ("date", date),
    ):
        if value is not None and not validation_model.is_valid_date(value):
            raise InvalidArgumentError(
                f"The {name} must be a date written as YYYY-MM-DD, such as '2026-09-01', not '{value}'."
            )

    if start_date and end_date and start_date > end_date:
        raise InvalidArgumentError(
            f"The start_date {start_date} must be on or before the end_date {end_date}."
        )

    for name, value in counts.items():
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise InvalidArgumentError(
                f"The {name} must be a whole number, not {value!r}. Please pass a whole "
                f"number as {name}."
            )
        if value < (0 if name == "page" else 1):
            raise InvalidArgumentError(
                f"The {name} must be {'zero or more' if name == 'page' else 'one or more'}, not {value}."
            )


def _check_symbols(symbols: str | list[str] | None) -> None:
    """
    Checks that a news search names at least one symbol; None searches the defaults.

    Args:
        symbols (str | list[str] | None): The symbols, a comma-separated string or a list.

    Raises:
        InvalidArgumentError: When the symbols are empty, such as "" or [].
    """
    if symbols is not None and not [
        symbol
        for symbol in (symbols.split(",") if isinstance(symbols, str) else symbols)
        if str(symbol).strip()
    ]:
        raise InvalidArgumentError(
            f"Please pass at least one symbol, such as 'AAPL' or ['AAPL', 'MSFT'], or None, "
            f"not {symbols!r}."
        )


# The exchanges the sector and industry endpoints average the companies of.
SECTOR_EXCHANGES = ("NASDAQ", "NYSE", "AMEX")


def _snapshot_date(
    date: str | None, name: str, value: str | None, exchange: str
) -> str | None:
    """
    Checks the arguments of a sector or industry method, which gives either a snapshot of
    every sector (industry) on a date or the history of one, and the exchange.

    Args:
        date (str | None): The date of the snapshot.
        name (str): "sector" or "industry".
        value (str | None): The sector or industry of the history.
        exchange (str): The exchange whose companies are averaged.

    Returns:
        str | None: The date of the snapshot: the latest business day when neither a date
        nor a sector (industry) is given, and None for a history.

    Raises:
        InvalidArgumentError: When both a date and a sector (industry) are given, or the
            exchange or sector is not one of the options.
    """
    check_option("exchange", exchange, SECTOR_EXCHANGES)
    if name == "sector" and value:
        check_option("sector", value, discovery_model.FMP_SECTORS)
    if date and value:
        raise InvalidArgumentError(
            f"Please pass either a date (a snapshot of every {name}) or a {name} (its "
            "history), not both."
        )
    if not date and not value:
        return (
            f"{pd.offsets.BDay().rollback(pd.Timestamp.today().normalize()):%Y-%m-%d}"
        )
    return date


# The business days a default snapshot steps back when the latest has none: FinancialModelingPrep publishes a day's snapshot after the close, and none for a market holiday, so the latest business day can be empty.  # noqa: E501
SNAPSHOT_LOOKBACK_DAYS = 5


def _collect_snapshot(
    collect: Callable[[str | None], pd.DataFrame],
    date: str | None,
    name: str,
    value: str | None,
    exchange: str,
) -> pd.DataFrame:
    """
    Collects a sector or industry snapshot (or the history of one), stepping back from the
    latest business day when no date is given and that day has no snapshot yet.

    Args:
        collect (Callable[[str | None], pd.DataFrame]): Retrieves the data for a date, or the
            history when the date is None.
        date (str | None): The date of the snapshot, kept as given.
        name (str): "sector" or "industry".
        value (str | None): The sector or industry of the history.
        exchange (str): The exchange whose companies are averaged.

    Returns:
        pd.DataFrame: The snapshot or history, empty (with a warning) when the default date
        and the business days before it have no snapshot.

    Raises:
        InvalidArgumentError: When both a date and a sector (industry) are given, or the
            exchange or sector is not one of the options.
    """
    snapshot_date = _snapshot_date(date, name, value, exchange)

    # Only this call's failed requests count: on the MCP server, a concurrent request that
    # failed must not stop this call from stepping back.
    with error_model.count_request_failures() as failed_requests:
        data = collect(snapshot_date)

        if date or value or snapshot_date is None:
            return data

        latest = snapshot_date
        for _ in range(SNAPSHOT_LOOKBACK_DAYS):
            # A failed request (logged where it failed) is not a day without a snapshot.
            if not data.empty or failed_requests():
                return data
            snapshot_date = str(np.busday_offset(snapshot_date, -1, roll="backward"))
            data = collect(snapshot_date)

    if data.empty and not failed_requests():
        logger.warning(
            "Financial Modeling Prep has no %s snapshot of %s for the business days from "
            "%s to %s, such as on market holidays. Please pass another date.",
            name,
            exchange,
            snapshot_date,
            latest,
        )

    return data


# Used as the Toolkit's default API key when set as an environment variable.
API_KEY: str | None = os.environ.get("FINANCIAL_MODELING_PREP_API_KEY")


@filter_shown_columns
@track_sources
class Discovery:
    """
    The Discovery module contains a collection of functions that are meant to get
    find companies and other financial instruments. Given that the Toolkit itself expects
    a ticker symbol, these functions are meant to help find the ticker symbol for a given
    company or financial instrument.
    """

    def __init__(
        self,
        api_key: str | None = API_KEY,
        use_cached_data: bool | str | cache_controller.Cache | None = None,
    ):
        """
        Initializes the Discovery Controller Class.

        Args:
            api_key (str): An API key from FinancialModelingPrep. Obtain one here: https://www.jeroenbouma.com/fmp
            use_cached_data (bool | str | None): Whether to serve the discovery endpoints from the cache
                when a stored response is still fresh. None or True uses the shared cache database in
                the user configuration directory, False retrieves everything every time and a string is
                the path to a dedicated cache folder or database file. Defaults to None, which caches
                unless the FINANCE_TOOLKIT_CACHE_ENABLED environment variable is set to 0.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        stock_list = discovery.get_stock_list()

        # The total list equals over 60,000 rows
        stock_list.iloc[48000:48010]
        ```

        Which returns:

        | Symbol    | Name                                                           |
        |:----------|:---------------------------------------------------------------|
        | GREI      | Goldman Sachs Future Real Estate and Infrastructure Equity ETF |
        | GREK      | Global X - MSCI Greece ETF                                     |
        | GREN      | Greensmart Corp                                                |
        | GREN.CN   | Madison Metals Inc.                                            |
        | GRES      | IQ Global Resources ETF                                        |
        | GRETEX.NS | Gretex Industries Ltd.                                         |
        | GREV.PA   | Musée Grévin S.A.                                              |
        | GREY.CN   | Grey Matters Health Inc.                                       |
        | GREZF     | GREE, Inc.                                                     |
        | GRF       | Eagle Capital Growth Fund, Inc.                                |
        """
        # A copied documentation example passes the placeholder key, treated as no key at all.
        api_key = validation_model.resolve_api_key(api_key)

        if not api_key:
            raise ValueError(
                "Please enter an API key from FinancialModelingPrep. "
                "For more information, look here: https://www.jeroenbouma.com/fmp"
            )

        self._api_key = api_key

        self._cache = cache_controller.resolve_cache(use_cached_data)

        if self._cache.enabled:
            cache_controller.set_active_cache(self._cache)

        # Determines the plan, which drives the sleep timer and other components.
        # The plan check is no data of an answer, so it names no source.
        with without_sources():
            self._fmp_plan, _ = fmp_model.determine_subscription_plan(api_key=api_key)

    @handle_errors
    def search_instruments(
        self,
        query: str | None = None,
        search_method: str = "name",
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Search for companies and other financial instruments by name or symbol, returning every symbol that matches
        the query.

        The instrument search looks up the symbols Financial Modeling Prep covers by name, ticker symbol, CIK, CUSIP
        or ISIN, and lists every instrument that matches, so the right symbol can be found before loading it into the
        Toolkit.

        An ISIN or CUSIP search returns every listing of the security, most traded first, so the primary listing leads
        (e.g. AAPL before AAPL.MX). The market capitalization of each listing is in the listing's own currency.

        A row is one listing, so a company or security with several exchanges or share classes appears on several rows,
        and the Exchange Code or the symbol suffix says which listing a row is. Only an ISIN or CUSIP search is ranked,
        by traded volume with the most traded first, while a name or symbol search lists its matches in the provider's
        order, which does not say which match is the company you mean.

        Also known as: ticker search, symbol lookup, instrument search.

        Args:
            query (str | None, optional): A query to search for, e.g. 'META'. Defaults to None, but a query is required.
            search_method (str, optional): The field to search against. Options are: "symbol" (the ticker
                symbol), "name" (the name), "cik" (the SEC CIK number), "cusip" (the CUSIP), "isin" (the ISIN).
                Defaults to "name".
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the symbols that match the query.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        discovery.search_instruments(query='META')
        ```

        Which returns:

        | Symbol   | Name             | Currency   | Exchange              | Exchange Code   |
        |:---------|:-----------------|:-----------|:----------------------|:----------------|
        | MVCO     | Metavesco, Inc.  | USD        | Other OTC             | OTC             |
        | MTCR     | Metacrine, Inc.  | USD        | NASDAQ Capital Market | NASDAQ          |
        | MEVRUSD  | Metaverse VR USD | USD        | CCC                   | CRYPTO          |
        | MCAPUSD  | Meta Capital USD | USD        | CCC                   | CRYPTO          |

        """
        check_option(
            "search_method", search_method, ("symbol", "name", "cik", "cusip", "isin")
        )
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgumentError(
                "Please pass a query to search for, e.g. search_instruments(query='META'), "
                f"not {query!r}."
            )

        symbol_list = discovery_model.get_instruments(
            api_key=self._api_key,
            query=query,
            search_method=search_method,
            user_subscription=self._fmp_plan,
        )

        if symbol_list.empty and len(symbol_list.columns) == 0:
            logger.error(
                f"No results found for the given query ({query}). Please try a different query."
            )

        return symbol_list

    def get_stock_screener(
        self,
        market_cap_higher: int | None = None,
        market_cap_lower: int | None = None,
        price_higher: float | None = None,
        price_lower: float | None = None,
        beta_higher: float | None = None,
        beta_lower: float | None = None,
        volume_higher: int | None = None,
        volume_lower: int | None = None,
        dividend_higher: float | None = None,
        dividend_lower: float | None = None,
        sector: str | None = None,
        industry: str | None = None,
        country: str | None = None,
        exchange: str | None = None,
        is_etf: bool | None = None,
        limit: int = 1000,
        primary_only: bool = False,
        show_columns: str | list[str] | None = None,
    ):
        """
        Screen stocks based on a set of criteria.

        A stock screener narrows the whole market down to the companies that meet a set of criteria, as a starting
        point for further analysis. Financial Modeling Prep screens the companies it covers on:

        - Market capitalization (a lower and an upper bound)
        - Price (a lower and an upper bound)
        - Beta (a lower and an upper bound)
        - Volume (a lower and an upper bound)
        - Dividend (a lower and an upper bound)
        - Classification (sector, industry, country, exchange and whether it is an ETF)

        The companies that pass can then be filtered further with the Finance Toolkit, by calculating the ratios that
        matter for the analysis. The largest companies come first, and market capitalizations are compared in US
        dollars, so listings in different currencies are screened and ranked on equal terms.

        A company on the list met the criteria when the screen was run. The list changes with prices and with the
        exchange rates that convert market caps to US dollars, so the same screen on another day can give different
        companies. A company that passes is a candidate for analysis, not a recommendation, and a company missing from a
        list that was cut at its limit has not been ruled out.

        Also known as: stock screener, equity screener.

        Data source:
        - FinancialModelingPrep, Stock Screener (company-screener):
          https://site.financialmodelingprep.com/developer/docs/stable/search-company-screener
        - FinancialModelingPrep, Available Exchanges (available-exchanges):
          https://site.financialmodelingprep.com/developer/docs/stable/available-exchanges
        - FinancialModelingPrep, Stock Batch Quote (batch-quote):
          https://site.financialmodelingprep.com/developer/docs/stable/batch-quote
        - FinancialModelingPrep, Company Profile Data (profile), for the currency of the lines in London:
          https://site.financialmodelingprep.com/developer/docs/stable/profile-symbol

        Args:
            market_cap_higher (int | None): The minimum market capitalization of the stock in US dollars
                (not in millions), e.g. 1_000_000_000 for $1 billion. Defaults to None, which applies no filter.
            market_cap_lower (int | None): The maximum market capitalization of the stock in US dollars.
                The screener returns the largest companies first, so this bound is only sent to it
                when the currency of the listings is known: with an exchange (other than London, whose
                lines trade in several currencies), or with a country and primary_only. Otherwise it is applied to the companies returned. Defaults to None,
                which applies no filter.
            price_higher (float | None): The minimum price of the stock, in the unit each listing is quoted in
                (its "Price Currency"): pence for most listings in London. Defaults to None, which applies no filter.
            price_lower (float | None): The maximum price of the stock, in the unit each listing is quoted in.
                Defaults to None, which applies no filter.
            beta_higher (float | None): The minimum beta of the stock. Defaults to None, which applies no filter.
            beta_lower (float | None): The maximum beta of the stock. Defaults to None, which applies no filter.
            volume_higher (int | None): The minimum volume of the stock, in shares traded. Defaults to None, which
                applies no filter.
            volume_lower (int | None): The maximum volume of the stock. Defaults to None, which applies no filter.
            dividend_higher (float | None): The minimum dividend of the stock, as an amount per share
                over the last annual period rather than as a yield, in the unit each listing is quoted in
                (pence for most listings in London). Defaults to None, which applies no filter.
            dividend_lower (float | None): The maximum dividend of the stock. Defaults to None, which applies no filter.
            sector (str | None): The sector to restrict the screen to. Options are: "Basic Materials", "Communication
                Services", "Consumer Cyclical", "Consumer Defensive", "Energy", "Financial Services", "Healthcare",
                "Industrials", "Real Estate", "Technology", "Utilities". Defaults to None, which applies no filter.
            industry (str | None): The industry to restrict the screen to, e.g. "Biotechnology". Defaults to None, which
                applies no filter.
            country (str | None): The country to restrict the screen to, as a two-letter code ("US")
                or a name ("United States"). Defaults to None, which applies no filter.
            exchange (str | None): The exchange code to restrict the screen to, e.g. "NASDAQ". Defaults to None, which
                applies no filter.
            is_etf (bool | None): True to screen ETFs only. Defaults to None, which screens stocks only (no ETFs
                or funds), as does False.
            limit (int): The maximum number of companies to return. Defaults to 1000.
            primary_only (bool): Whether to keep only the home listing of each company (on an
                exchange in its own country, the most traded one among several) rather than
                every listing (e.g. ING in Amsterdam, New York, Toronto and Frankfurt).
                Defaults to False.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the symbols that match the query. An empty
                dataframe is returned when nothing matches.

        Notes:
            - The result is capped at the limit, the largest companies first, 1000 by default. When more companies
              match, the log warns that the list was truncated; narrow the criteria or raise the limit to see the
              remainder.
            - Market caps are in each listing's own currency in "Market Cap" and in US dollars in "Market Cap (USD)",
              which the market cap bounds and the ranking use. "Currency" is the currency of the market cap and
              "Price Currency" the unit of the price and the dividend, which differ for a listing quoted in a
              minor unit: a London share in pence (GBp) has its market cap in pounds (GBP). A line in London can
              trade in another currency than the pound (Toyota's TYT.L in yen), so its currency is that of its
              profile.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        discovery.get_stock_screener(
            market_cap_higher=1000000,
            market_cap_lower=200000000000,
            price_higher=100,
            price_lower=200,
            beta_higher=1,
            beta_lower=1.5,
            volume_higher=100000,
            volume_lower=2000000,
            dividend_higher=1,
            dividend_lower=2,
            is_etf=False
        )[["Name", "Market Cap", "Beta", "Price", "Dividend", "Price Currency"]]
        ```

        Which returns:

        | Symbol   | Name                                |   Market Cap |   Beta |   Price |   Dividend | Price Currency   |
        |:---------|:------------------------------------|-------------:|-------:|--------:|-----------:|:-----------------|
        | WPM.TO   | Wheaton Precious Metals Corp.       |  8.99385e+10 | 1.226  |  198.02 |     1.0896 | CAD              |
        | A        | Agilent Technologies, Inc.          |  5.19646e+10 | 1.211  |  184.37 |     1.02   | USD              |
        | ODFL     | Old Dominion Freight Line, Inc.     |  3.74828e+10 | 1.131  |  181.92 |     1.16   | USD              |
        | TPR      | Tapestry, Inc.                      |  2.52112e+10 | 1.408  |  128.29 |     1.725  | USD              |
        | PHM      | PulteGroup, Inc.                    |  2.35926e+10 | 1.155  |  128.16 |     1.04   | USD              |
        | TOL      | Toll Brothers, Inc.                 |  1.34129e+10 | 1.28   |  145.56 |     1.03   | USD              |
        | RRX      | Regal Rexnord Corporation           |  1.09592e+10 | 1.07   |  164.56 |     1.4    | USD              |
        | ALSN     | Allison Transmission Holdings, Inc. |  1.08524e+10 | 1.006  |  132.13 |     1.16   | USD              |
        | SSD      | Simpson Manufacturing Co., Inc.     |  8.04911e+09 | 1.339  |  198.54 |     1.18   | USD              |
        | VCTR     | Victory Capital Holdings, Inc.      |  7.72549e+09 | 1.085  |  125    |     1.98   | USD              |
        | AWI      | Armstrong World Industries, Inc.    |  7.71752e+09 | 1.095  |  184.48 |     1.39   | USD              |
        | TKR      | The Timken Company                  |  7.53122e+09 | 1.182  |  109.72 |     1.43   | USD              |
        | AGCO     | AGCO Corporation                    |  7.37636e+09 | 1.093  |  106.98 |     1.19   | USD              |
        | JCOM     | Ziff Davis, Inc.                    |  6.75066e+09 | 1.0328 |  142.84 |     1.76   | USD              |
        | EXP      | Eagle Materials Inc.                |  5.70644e+09 | 1.288  |  187.72 |     1      | USD              |
        | CAKE     | The Cheesecake Factory Incorporated |  5.41081e+09 | 1.122  |  108.53 |     1.2    | USD              |
        | ENS      | EnerSys                             |  4.88214e+09 | 1.248  |  137.19 |     1.075  | USD              |
        | SIG      | Signet Jewelers Limited             |  3.79736e+09 | 1.068  |  102.3  |     1.37   | USD              |
        | ALG      | Alamo Group Inc.                    |  1.84274e+09 | 1.066  |  151.48 |     1.36   | USD              |

        """
        _validate_arguments(limit=limit)
        for name, higher, lower in (
            ("market_cap", market_cap_higher, market_cap_lower),
            ("price", price_higher, price_lower),
            ("beta", beta_higher, beta_lower),
            ("volume", volume_higher, volume_lower),
            ("dividend", dividend_higher, dividend_lower),
        ):
            # The higher bound is the minimum and the lower bound the maximum, so a minimum
            # above the maximum matches nothing.
            if higher is not None and lower is not None and higher > lower:
                raise InvalidArgumentError(
                    f"{name}_higher ({higher}) is the minimum and {name}_lower ({lower}) the "
                    f"maximum, so {name}_higher has to be at most {name}_lower."
                )
        if sector is not None:
            check_option("sector", sector, discovery_model.FMP_SECTORS)

        stock_screener = discovery_model.get_stock_screener(
            api_key=self._api_key,
            market_cap_higher=market_cap_higher,
            market_cap_lower=market_cap_lower,
            price_higher=price_higher,
            price_lower=price_lower,
            beta_higher=beta_higher,
            beta_lower=beta_lower,
            volume_higher=volume_higher,
            volume_lower=volume_lower,
            dividend_higher=dividend_higher,
            dividend_lower=dividend_lower,
            sector=sector,
            industry=industry,
            country=country,
            exchange=exchange,
            is_etf=is_etf,
            limit=limit,
            user_subscription=self._fmp_plan,
            primary_only=primary_only,
        )

        return stock_screener

    def get_stock_list(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the complete list of stock symbols that can be used in the Finance Toolkit, with their name, price and
        exchange.

        The stock list holds every stock symbol Financial Modeling Prep covers, over 60,000 of them, each with the
        company name, the latest price and the exchange it trades on. Any of these symbols can be loaded into the
        Finance Toolkit. Stocks outside the United States carry the suffix of their exchange, such as ASML.AS for
        Euronext Amsterdam, so the list is also the place to find the symbol of a company on a given exchange.

        Each row is a listing, identified by its symbol and name, so a price or a market value has to come from a quote
        or a profile. A company appears once for every exchange it lists on, so the list holds several symbols for one
        company, and the exchange suffix tells which listing a symbol is.

        Data source:
        - FinancialModelingPrep, Company Symbols List (stock-list):
          https://site.financialmodelingprep.com/developer/docs/stable/company-symbols-list

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the symbols in the toolkit.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        stock_list = discovery.get_stock_list()

        # The total list equals over 60,000 rows
        stock_list.iloc[38000:38010]
        ```

        Which returns:

        | Symbol        | Name                                             |
        |:--------------|:-------------------------------------------------|
        | DRNYX         | BNY Mellon New York Tax Exempt Bond Fund, Inc.   |
        | DRNZ          | REX Drone ETF                                    |
        | DRO.AX        | DroneShield Limited                              |
        | DROCX         | Diamond Hill Research Opportunities Fund Class C |
        | DROME.AT      | Dromeas S.A.                                     |
        | DRON.DE       | Defiance Drone UCITS ETF USD                     |
        | DRON.L        | Defiance Drone UCITS ETF USD                     |
        | DRONACHRYA.BO | Droneacharya Aerial Innovation                   |
        | DRONE.NS      | Drone Destination Ltd.                           |
        | DROOF         | Deliveroo plc                                    |
        """

        stock_list = discovery_model.get_stock_list(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return stock_list

    def get_stock_shares_float(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the shares float of every company: the number of shares available for trading next to the shares
        outstanding.

        The shares float is the number of a company's shares that are available for trading.

        Financial Modeling Prep publishes the shares float for every company it covers, next to the number of shares
        outstanding and the date of the figures. The free float is the share of the outstanding shares that is available
        for trading, as a decimal (0.85 is 85%).

        A free float of one means every outstanding share can trade, and a lower value means part of the company is
        held by holders who do not trade it, such as a controlling owner, so the traded part is a smaller share of the
        company. The float and the outstanding shares are dated by the figures' date, so compare a float with the
        outstanding shares of the same date rather than with a later count.

        Data source:
        - FinancialModelingPrep, All Shares Float (shares-float-all):
          https://site.financialmodelingprep.com/developer/docs/stable/all-shares-float

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the shares float for each company.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        shares_float = discovery.get_stock_shares_float()

        shares_float.iloc[50000:50010]
        ```

        Which returns:

        | Symbol   | Date                |   Free Float |   Float Shares |   Outstanding Shares |
        |:---------|:--------------------|-------------:|---------------:|---------------------:|
        | IDWR.L   | 2026-11-16 17:32:35 |              |                |          9.11957e+07 |
        | IDX      | 2026-11-16 23:32:25 |              |                |          3.45107e+06 |
        | IDX.AX   | 2026-11-16 17:06:10 |     0.909021 |    3.39173e+08 |          3.73119e+08 |
        | IDXAF    | 2026-11-16 09:56:30 |     0.68609  |    5.30409e+07 |          7.73089e+07 |
        | IDXG     | 2026-11-17 01:05:50 |     0.783684 |    4.62527e+06 |          5.90196e+06 |
        | IDXQX    | 2026-11-16 03:17:15 |              |                |          4.23143e+07 |
        | IDXX     | 2026-11-16 08:17:45 |     0.99621  |    7.84877e+07 |          7.87863e+07 |
        | IDY      | 2020-10-23 18:08:55 |              |                |          1.09281e+06 |
        | IDYA     | 2026-11-16 14:12:30 |     0.93357  |    9.02712e+07 |          9.66946e+07 |
        | IDYLF    | 2026-11-16 23:55:30 |     0.477036 |    4.92996e+06 |          1.03346e+07 |

        """

        stock_shares_float = discovery_model.get_stock_shares_float(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return stock_shares_float

    @transform_result
    def get_sectors_performance(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        exchange: str = "NASDAQ",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the historical performance of every sector, one column per sector.

        The sectors performance is the history of every sector side by side, one column per sector: the average daily
        price change of the companies of each sector listed on one exchange (NASDAQ by default), as a decimal (0.0125
        is +1.25%). Where the sector performance gives either one date's snapshot of every sector or the history of a
        single sector, this lines up the histories of all sectors, which shows which parts of the market lead and which
        lag over time.

        Each value is the average change of a sector's companies on that day, so a line above the others means that
        sector rose more on that day, not that it led over the period. Compounding the daily values gives an approximate
        performance over a longer span, since each value is an average of the companies' moves and not an index return,
        and one day is noisy, so read the path of the lines rather than a single point.

        Without a date range, the result covers the last year up to today.

        Data source:
        - FinancialModelingPrep, Historical Market Sector Performance (historical-sector-performance):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-sector-performance

        Args:
            start_date (str | None): The start date to filter data with, e.g. "2024-01-01".
                Defaults to None, which uses the date a year ago.
            end_date (str | None): The end date to filter data with, e.g. "2024-12-31".
                Defaults to None, which uses today.
            exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
                "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the sectors performance for each sector.

        Notes:
            - One API call is made per sector.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        sectors_performance = discovery.get_sectors_performance()

        sectors_performance.tail()
        ```

        Which returns:

        | Date                |   Basic Materials |   Communication Services |   Consumer Cyclical |   Consumer Defensive |       Energy |   Financial Services |   Healthcare |   Industrials |   Real Estate |   Technology |   Utilities |
        |:--------------------|------------------:|-------------------------:|--------------------:|---------------------:|-------------:|---------------------:|-------------:|--------------:|--------------:|-------------:|------------:|
        | 2026-11-10 00:00:00 |        0.00766678 |             -0.000579755 |          0.0152907  |          0.00177333  |  0.00536171  |           0.00510942 |  -0.00311315 |    0.0195985  |   0.00693261  |  -0.00235296 |  0.00107415 |
        | 2026-11-11 00:00:00 |        0.0049664  |             -0.00769347  |         -0.00641159 |          0.00740712  |  0.00138152  |           0.00914104 |   0.0131706  |   -0.0133056  |   0.00195094  |   0.00311834 |  0.00674619 |
        | 2026-11-12 00:00:00 |       -0.0139384  |              0.00574992  |          0.0069575  |         -0.00495906  | -0.000496598 |          -0.00764824 |  -0.0117068  |    0.00451085 |   0.00695833  |   0.015018   |  0.0227593  |
        | 2026-11-13 00:00:00 |       -0.00124148 |             -0.00137442  |         -0.0150488  |          0.010745    |  0.00453935  |           0.00192342 |  -0.0031631  |   -0.0066374  |  -0.0182614   |  -0.0111599  | -0.0128275  |
        | 2026-11-16 00:00:00 |       -0.0105583  |             -0.0261657   |         -0.0172101  |         -0.000317526 | -0.0207931   |          -0.004043   |  -0.0177063  |   -0.0092908  |   0.000393979 |  -0.0123701  | -0.00394424 |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)
        check_option("exchange", exchange, SECTOR_EXCHANGES)

        sectors_performance = discovery_model.get_sectors_performance(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
            exchange=exchange,
        )

        return sectors_performance

    def get_biggest_gainers(
        self,
        index: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the stocks whose price rose the most today.

        The biggest gainers are the stocks whose price rose the most during today's session, as Financial Modeling
        Prep ranks them. Each comes with its symbol, name and price and the change in price, in currency and as a
        percentage.

        The largest moves mostly follow news about the company itself, such as earnings, a takeover bid, a trial
        result or a change in guidance, and are most often found among small, thinly traded stocks, where a few
        orders move the price far. A gain on low volume says less than one on heavy trading, so the list is a
        starting point to look for the reason behind the move rather than a signal.

        Data source:
        - FinancialModelingPrep, Biggest Stock Gainers (biggest-gainers):
          https://site.financialmodelingprep.com/developer/docs/stable/biggest-gainers
        - FinancialModelingPrep, Stock Batch Quote (batch-quote), with an index:
          https://site.financialmodelingprep.com/developer/docs/stable/batch-quote
        - FinancialModelingPrep, S&P 500, Nasdaq and Dow Jones Index (sp500-constituent, nasdaq-constituent,
          dowjones-constituent), with an index:
          https://site.financialmodelingprep.com/developer/docs/stable/sp-500

        Args:
            index (str | None): The index whose members are ranked instead of the whole market. Options are:
                "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100), "Dow Jones" (the Dow Jones Industrial
                Average). Defaults to None, which gives the market-wide list.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the biggest gainers for the day.

        Notes:
            - The change percentage ("Change %") is a decimal (0.0125 is +1.25%).
            - With an index, the members are ranked from their own quotes (Stock Batch Quote),
              sorted on the change percentage, the largest rise first.
              Members without a quote are left out with a warning that names them.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        biggest_gainers = discovery.get_biggest_gainers()

        biggest_gainers.head(10)
        ```

        Which returns:

        | Symbol   |   Price | Name                           |   Change |   Change % | Exchange   |
        |:---------|--------:|:-------------------------------|---------:|-----------:|:-----------|
        | AIOK     | 12.02   | AI OKTO Corp.                  |   7.77   |   1.82824  | NASDAQ     |
        | CLRO     |  3.25   | ClearOne, Inc.                 |   1.33   |   0.692708 | NASDAQ     |
        | LYCA     | 30      | Lycia Therapeutics Inc.        |  12      |   0.666667 | NASDAQ     |
        | BOLT     |  6.27   | Bolt Biotherapeutics, Inc.     |   2.08   |   0.49642  | NASDAQ     |
        | MYND     |  0.24   | Mynd.ai, Inc.                  |   0.0772 |   0.474201 | AMEX       |
        | ESLA     |  0.985  | Estrella Immunopharma, Inc.    |   0.2582 |   0.355256 | NASDAQ     |
        | GPUS     |  0.1689 | Hyperscale Data, Inc.          |   0.0429 |   0.340476 | AMEX       |
        | JYD      |  1.83   | Jayud Global Logistics Limited |   0.45   |   0.326087 | NASDAQ     |
        | HTCO     |  1.53   | High-Trend International Group |   0.36   |   0.307692 | NASDAQ     |
        | IMC      |  8.99   | IMC Rare Earths Ltd            |   1.99   |   0.284286 | AMEX       |
        """
        biggest_gainers = discovery_model.get_biggest_gainers(
            api_key=self._api_key, user_subscription=self._fmp_plan, index=index
        )

        return biggest_gainers

    def get_biggest_losers(
        self,
        index: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the stocks whose price fell the most today.

        The biggest losers are the stocks whose price fell the most during today's session, as Financial Modeling
        Prep ranks them. Each comes with its symbol, name and price and the change in price, in currency and as a
        percentage.

        The largest falls mostly follow news about the company itself, such as disappointing earnings, a profit
        warning, a failed trial or an investigation, and are most often found among small, thinly traded stocks. The
        list is a starting point to look for the reason behind the fall: a fall on news that changes the company's
        prospects can last, while one driven by a market-wide sell-off or thin trading may reverse.

        Data source:
        - FinancialModelingPrep, Biggest Stock Losers (biggest-losers):
          https://site.financialmodelingprep.com/developer/docs/stable/biggest-losers
        - FinancialModelingPrep, Stock Batch Quote (batch-quote), with an index:
          https://site.financialmodelingprep.com/developer/docs/stable/batch-quote
        - FinancialModelingPrep, S&P 500, Nasdaq and Dow Jones Index (sp500-constituent, nasdaq-constituent,
          dowjones-constituent), with an index:
          https://site.financialmodelingprep.com/developer/docs/stable/sp-500

        Args:
            index (str | None): The index whose members are ranked instead of the whole market. Options are:
                "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100), "Dow Jones" (the Dow Jones Industrial
                Average). Defaults to None, which gives the market-wide list.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the biggest losers for the day.

        Notes:
            - The change percentage ("Change %") is a decimal (0.0125 is +1.25%).
            - With an index, the members are ranked from their own quotes (Stock Batch Quote),
              sorted on the change percentage, the largest fall first.
              Members without a quote are left out with a warning that names them.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        biggest_losers = discovery.get_biggest_losers()

        biggest_losers.head(10)
        ```

        Which returns:

        | Symbol   |   Price | Name                                         |   Change |   Change % | Exchange   |
        |:---------|--------:|:---------------------------------------------|---------:|-----------:|:-----------|
        | AARD     |  1.39   | Aardvark Therapeutics, Inc. Common Stock     |  -2.56   |  -0.648101 | NASDAQ     |
        | SHFS     |  0.1324 | SHF Holdings, Inc.                           |  -0.2105 |  -0.613882 | NASDAQ     |
        | KCAI     | 15      | KraneShares China Alpha Index ETF            | -17.055  |  -0.532054 | AMEX       |
        | DAVI     |  6      | Davion Healthcare Plc                        |  -5.65   |  -0.484978 | NASDAQ     |
        | POM      |  1.17   | Pomdoctor Limited                            |  -0.86   |  -0.423645 | NASDAQ     |
        | NCPL     |  1.33   | Netcapital Inc.                              |  -0.9    |  -0.403587 | NASDAQ     |
        | ADVGX    |  9.02   | North Square Select Small Cap Fund - Class I |  -5.97   |  -0.398265 | NASDAQ     |
        | NANO     |  6.13   | Forge Nano Holdings Inc. Common Stock        |  -3.97   |  -0.393069 | NASDAQ     |
        | MGNX     |  2.25   | MacroGenics, Inc.                            |  -1.38   |  -0.380165 | NASDAQ     |
        | LNAI     |  0.2946 | Lunai Bioworks Inc.                          |  -0.1754 |  -0.373192 | NASDAQ     |
        """

        biggest_losers = discovery_model.get_biggest_losers(
            api_key=self._api_key, user_subscription=self._fmp_plan, index=index
        )

        return biggest_losers

    def get_most_active_stocks(
        self,
        index: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the stocks traded the most today.

        The most active stocks are the stocks traded the most during today's session, as Financial Modeling Prep
        ranks them. Each comes with its symbol, name and price and the change in price, in currency and as a
        percentage.

        Heavy trading shows where the market's attention is: large companies trade the most shares on an ordinary
        day, while an unknown name on the list points to news or a large price move. Volume confirms a price move,
        so a stock that moves far on heavy trading tells more than one that moves on few shares.

        Data source:
        - FinancialModelingPrep, Top Traded Stocks (most-actives):
          https://site.financialmodelingprep.com/developer/docs/stable/most-active
        - FinancialModelingPrep, Stock Batch Quote (batch-quote), with an index:
          https://site.financialmodelingprep.com/developer/docs/stable/batch-quote
        - FinancialModelingPrep, S&P 500, Nasdaq and Dow Jones Index (sp500-constituent, nasdaq-constituent,
          dowjones-constituent), with an index:
          https://site.financialmodelingprep.com/developer/docs/stable/sp-500

        Args:
            index (str | None): The index whose members are ranked instead of the whole market. Options are:
                "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100), "Dow Jones" (the Dow Jones Industrial
                Average). Defaults to None, which gives the market-wide list.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the most active stocks for the day.

        Notes:
            - The change percentage ("Change %") is a decimal (0.0125 is +1.25%).
            - With an index, the members are ranked from their own quotes (Stock Batch Quote),
              sorted on the number of shares traded today, the most first.
              Members without a quote are left out with a warning that names them.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        most_active_stocks = discovery.get_most_active_stocks()

        most_active_stocks.head(10)
        ```

        Which returns:

        | Symbol   |    Price | Name                                     |   Change |   Change % | Exchange   |
        |:---------|---------:|:-----------------------------------------|---------:|-----------:|:-----------|
        | GPUS     |   0.1689 | Hyperscale Data, Inc.                    |   0.0429 |  0.340476  | AMEX       |
        | XXII     |   0.1977 | 22nd Century Group, Inc.                 |  -0.018  | -0.0834492 | NASDAQ     |
        | SHFS     |   0.1324 | SHF Holdings, Inc.                       |  -0.2105 | -0.613882  | NASDAQ     |
        | NVD      |   4.19   | GraniteShares 2x Short NVDA Daily ETF    |   0.04   |  0.0096386 | NASDAQ     |
        | LUCD     |   0.411  | Lucid Diagnostics Inc.                   |   0.0833 |  0.254196  | NASDAQ     |
        | SPCX     | 147.49   | Space Exploration Technologies Corp.     |   2.74   |  0.0189292 | NASDAQ     |
        | T        |  20.93   | AT&T Inc.                                |  -1.81   | -0.0795954 | NYSE       |
        | SOXL     |  83.56   | Direxion Daily Semiconductor Bull 3X ETF |   1.45   |  0.0176592 | AMEX       |
        | NU       |  15.16   | Nu Holdings Ltd.                         |   0.43   |  0.0291921 | NYSE       |
        | NOK      |   8.14   | Nokia Oyj                                |   0.26   |  0.0329949 | NYSE       |
        """

        most_active_stocks = discovery_model.get_most_active_stocks(
            api_key=self._api_key, user_subscription=self._fmp_plan, index=index
        )

        return most_active_stocks

    def get_delisted_stocks(
        self,
        page: int = 0,
        limit: int = 100,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get a page of the delisted stocks, including their IPO date and delisting date.

        Delisted stocks are companies whose shares no longer trade on an exchange. Financial Modeling Prep lists
        them with the date they went public and the date they were delisted, which helps to keep the companies that
        disappeared in an analysis of the past.

        Leaving them out gives survivorship bias: a backtest on today's listed companies only includes the ones that
        survived, and so overstates the returns a strategy would have earned. A delisting can follow a takeover, a
        move to another exchange or a bankruptcy, and the list does not say which.

        Data source:
        - FinancialModelingPrep, Delisted Companies (delisted-companies):
          https://site.financialmodelingprep.com/developer/docs/stable/delisted-companies

        Args:
            page (int): The page of results to retrieve, starting at 0. Defaults to 0.
            limit (int): The number of results per page, capped at 100 by the API. Defaults to 100.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with one page of delisted stocks.

        Notes:
            - The endpoint hands out at most 100 rows per call, so this is one page of the list rather than the whole
              of it. Walk the pages upwards until an empty frame comes back to collect everything.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        delisted_stocks = discovery.get_delisted_stocks()

        delisted_stocks.head(10)
        ```

        Which returns:

        | Symbol    | Name                                                     | Exchange   | IPO Date   | Delisted Date   |
        |:----------|:---------------------------------------------------------|:-----------|:-----------|:----------------|
        | 472230.KQ | SK Securities No.11 SPAC                                 | KOE        | 2024-03-04 | 2026-10-12      |
        | 473050.KQ | Yuanta SPAC 15                                           | KOE        | 2024-02-29 | 2026-10-12      |
        | 7183.T    | Anshin Guarantor Service Co., Ltd.                       | JPX        | 2015-11-20 | 2026-10-09      |
        | 7490.T    | Nissin Shoji Co.,Ltd.                                    | JPX        | 2001-01-19 | 2026-10-09      |
        | 9691.T    | Ryomo Systems Co.,Ltd.                                   | JPX        | 2000-01-06 | 2026-10-09      |
        | ACVA      | ACV Auctions Inc.                                        | NYSE       | 2021-03-24 | 2026-10-16      |
        | ADDS      | Hedgeye Index Adds ETF                                   | AMEX       | 2026-05-28 | 2026-10-20      |
        | AELV      | Harbor AlphaEdge Large Cap Value ETF                     | AMEX       | 2026-08-31 | 2026-10-15      |
        | ALARF.PA  | Adeunis Société anonyme                                  | PAR        | 2017-10-16 | 2026-10-15      |
        | ALBG      | Themes ETF Trust - Leverage Shares 2X Long ALB Daily ETF | NASDAQ     | 2026-01-13 | 2026-10-20      |
        """
        _validate_arguments(limit=limit, page=page)

        delisted_stocks = discovery_model.get_delisted_stocks(
            api_key=self._api_key,
            page=page,
            limit=limit,
            user_subscription=self._fmp_plan,
        )

        return delisted_stocks

    def get_crypto_list(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the complete list of cryptocurrency symbols that can be used in the Finance Toolkit.

        The cryptocurrency list holds every cryptocurrency symbol Financial Modeling Prep covers, over 4,000 of them.
        Any of these symbols can be loaded into the Finance Toolkit. Each symbol is the coin quoted in a currency,
        such as BTCUSD for Bitcoin in US dollars.

        A token is quoted against a currency in each row, and Exchange holds the provider's code, such as CCC in the
        example, rather than a market. A blank supply means the provider gives no figure, which is not the same as a
        zero, and the ICO Date is the date the provider records for the token's sale, not the date it started trading.

        Data source:
        - FinancialModelingPrep, Cryptocurrency List (cryptocurrency-list):
          https://site.financialmodelingprep.com/developer/docs/stable/cryptocurrency-list

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the symbols in the toolkit.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        crypto_list = discovery.get_crypto_list()

        crypto_list.head(10)
        ```

        Which returns:

        | Symbol       | Name                                 | Exchange   | ICO Date   |   Circulating Supply |   Total Supply |
        |:-------------|:-------------------------------------|:-----------|:-----------|---------------------:|---------------:|
        | .ALPHAUSD    | .Alpha USD                           | CCC        | 2022-03-16 |          0           |                |
        | 00USD        | 00 Token USD                         | CCC        | 2022-10-11 |          2.32688e+08 |    1e+09       |
        | 0NEUSD       | Stone USD                            | CCC        | 2022-04-26 |          9.77209e+14 |    9.77213e+14 |
        | 0X0USD       | 0x0.ai USD                           | CCC        | 2023-01-31 |          8.68563e+08 |    8.9125e+08  |
        | 0X1USD       | 0x1.tools: AI Multi-tool Plaform USD | CCC        | 2023-01-04 |          0           |                |
        | 0XAUSD       | 0xApe USD                            | CCC        | 2022-11-26 |          0           |                |
        | 0XBTCUSD     | 0xBitcoin USD                        | CCC        | 2018-06-04 |          9.70675e+06 |    2.09989e+07 |
        | 0XENCRYPTUSD | Encryption AI USD                    | CCC        | 2023-04-27 |          8.68563e+08 |                |
        | 0XGASUSD     | 0xGasless USD                        | CCC        | 2023-06-07 |          9.52864e+06 |                |
        | 0XMRUSD      | 0xMonero USD                         | CCC        | 2022-09-01 |          1.86525e+06 |    1.86525e+06 |
        """
        crypto_list = discovery_model.get_crypto_list(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return crypto_list

    def get_forex_list(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the complete list of currency pair symbols that can be used in the Finance Toolkit.

        The forex list holds every currency pair Financial Modeling Prep covers, over 1,000 of them. Any of these
        symbols can be loaded into the Finance Toolkit. Each symbol is the base currency followed by the quote
        currency, so EURUSD is the price of one euro in US dollars and a rise means the euro strengthened.

        The From Currency is priced in the To Currency in every row, so the direction of a rate comes from those two
        columns and not from the order of the names. The list shows which pairs the provider covers, not their rate or
        whether a pair trades at a given moment.

        Data source:
        - FinancialModelingPrep, Forex List (forex-list):
          https://site.financialmodelingprep.com/developer/docs/stable/forex-list

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the forex symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        forex_list = discovery.get_forex_list()

        forex_list.head(10)
        ```

        Which returns:

        | Symbol   | From Currency   | To Currency   | From Name                   | To Name                |
        |:---------|:----------------|:--------------|:----------------------------|:-----------------------|
        | AEDAUD   | AED             | AUD           | United Arab Emirates Dirham | Australian Dollar      |
        | AEDBHD   | AED             | BHD           | United Arab Emirates Dirham | Bahraini Dinar         |
        | AEDCAD   | AED             | CAD           | United Arab Emirates Dirham | Canadian Dollar        |
        | AEDCHF   | AED             | CHF           | United Arab Emirates Dirham | Swiss Franc            |
        | AEDDKK   | AED             | DKK           | United Arab Emirates Dirham | Danish Krone           |
        | AEDEUR   | AED             | EUR           | United Arab Emirates Dirham | Euro                   |
        | AEDGBP   | AED             | GBP           | United Arab Emirates Dirham | British Pound Sterling |
        | AEDILS   | AED             | ILS           | United Arab Emirates Dirham | Israeli New Shekel     |
        | AEDINR   | AED             | INR           | United Arab Emirates Dirham | Indian Rupee           |
        | AEDJOD   | AED             | JOD           | United Arab Emirates Dirham | Jordanian Dinar        |
        """
        forex_list = discovery_model.get_forex_list(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return forex_list

    def get_commodity_list(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the complete list of commodity symbols that can be used in the Finance Toolkit.

        The commodity list holds every commodity symbol Financial Modeling Prep covers. Any of these symbols can be
        loaded into the Finance Toolkit, such as GCUSD for gold in US dollars. Commodities pay no dividends or
        interest, so their price change is the whole return of holding them, and they are compared with inflation and
        with stocks and bonds as a diversifier.

        A row is one commodity symbol, and its Trade Month is the contract month the provider records for it, so the row
        is a quoted contract and not the commodity's whole price history. A Currency of USX, as for cotton and feeder
        cattle in the example, is US cents, so a price in it is a hundredth of the dollar amount.

        Data source:
        - FinancialModelingPrep, Commodities List (commodities-list):
          https://site.financialmodelingprep.com/developer/docs/stable/commodities-list

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the commodities available.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        commodity_list = discovery.get_commodity_list()

        commodity_list.head(10)
        ```

        Which returns:

        | Symbol   | Name                   |   Exchange | Trade Month   | Currency   |
        |:---------|:-----------------------|-----------:|:--------------|:-----------|
        | ALIUSD   | Aluminum Futures       |            | Jan           | USD        |
        | BZUSD    | Brent Crude Oil        |            | Dec           | USD        |
        | CCUSD    | Cocoa                  |            | Dec           | USD        |
        | CLUSD    | Crude Oil              |            | Dec           | USD        |
        | CTUSX    | Cotton                 |            | Dec           | USX        |
        | DCUSD    | Class III Milk Futures |            | Nov           | USD        |
        | DXUSD    | US Dollar              |            | Sep           | USD        |
        | ESUSD    | E-Mini S&P 500         |            | Dec           | USD        |
        | GCUSD    | Gold Futures           |            | Dec           | USD        |
        | GFUSX    | Feeder Cattle Futures  |            | Jan           | USX        |
        """
        commodity_list = discovery_model.get_commodity_list(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return commodity_list

    def get_etf_list(self, show_columns: str | list[str] | None = None) -> pd.DataFrame:
        """
        Get the complete list of ETF symbols that can be used in the Finance Toolkit.

        The ETF list holds every exchange traded fund symbol Financial Modeling Prep covers. Any of these symbols can
        be loaded into the Finance Toolkit, and the ETF module gives the holdings, sector and country weights and
        other details of each fund.

        The list gives each ETF its symbol and name only, so the list shows that a fund exists and what it is called,
        not its holdings, size or category, which the ETF tools give. The suffix on a symbol, such as .TW or .DE, names
        the listing, and the same fund can appear under several symbols.

        Data source:
        - FinancialModelingPrep, ETF Symbol Search (etf-list):
          https://site.financialmodelingprep.com/developer/docs/stable/etfs-list

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the etf symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        etf_list = discovery.get_etf_list()

        etf_list.head(10)
        ```

        Which returns:

        | Symbol    | Name                                               |
        |:----------|:---------------------------------------------------|
        | 0050.TW   | Yuanta/P-shares Taiwan Top 50 ETF                  |
        | 00981A.TW | UPAMC Taiwan Stock Growth Active ETF Units         |
        | 00XL.DE   | WisdomTree Copper - EUR Daily Hedged               |
        | 00XP.DE   | WisdomTree Natural Gas - EUR Daily Hedged          |
        | 00XR.DE   | WisdomTree Silver - EUR Daily Hedged               |
        | 00XS.DE   | WisdomTree Wheat - EUR Daily Hedged                |
        | 00XT.DE   | WisdomTree Brent Crude Oil - EUR Daily Hedged      |
        | 020Y.L    | iShares € Govt Bond 20yr Target Duration UCITS ETF |
        | 069500.KS | Samsung KODEX 200 ETF                              |
        | 069660.KS | Kiwoom KIWOOM 200 ETF                              |
        """

        etf_list = discovery_model.get_etf_list(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return etf_list

    def get_index_list(
        self, show_columns: str | list[str] | None = None
    ) -> pd.DataFrame:
        """
        Get the complete list of index symbols that can be used in the Finance Toolkit.

        The index list holds every stock market index symbol Financial Modeling Prep covers. Any of these symbols can
        be loaded into the Finance Toolkit, mostly with a caret in front, such as ^GSPC for the S&P 500. An index
        is a measure rather than something to buy, so it is used as a benchmark; most indices track the prices alone,
        without the dividends, which a total return index or a fund that tracks the index includes.

        An index row shows the Currency it is quoted in, which can differ from the currency of the companies in it, so a
        USD index is not a list of US companies. The list shows that an index exists and not its members, and members
        are available only for the S&P 500, NASDAQ 100 and Dow Jones.

        Data source:
        - FinancialModelingPrep, Stock Market Indexes List (index-list):
          https://site.financialmodelingprep.com/developer/docs/stable/indexes-list

        Args:
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with all the index symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        index_list = discovery.get_index_list()

        index_list.head(10)
        ```

        Which returns:

        | Symbol          | Name                                          | Exchange   | Currency   |
        |:----------------|:----------------------------------------------|:-----------|:-----------|
        | 000001.SS       | SSE Composite Index                           | SHH        | CNY        |
        | 399967.SZ       | CSI National Defense                          | SHZ        | CNY        |
        | 512.HK          | CES China HK Mainland Index                   | HKSE       | HKD        |
        | DE000SLA30S3.SG | Solactive Equal Weight Canada Oil & Gas Index | STU        | EUR        |
        | DX-Y.NYB        | US Dollar Index                               | ICEF       | USD        |
        | FTSEMIB.MI      | FTSE MIB Index                                | MIL        | EUR        |
        | IDX30.JK        | IDX30                                         | JKT        | IDR        |
        | IMOEX.ME        | MOEX Russia Index                             | MCX        | RUB        |
        | ITLMS.MI        | FTSE Italia All-Share Index                   | MIL        | EUR        |
        | KOSPI200.KS     | KOSPI 200 Index                               | KSC        | KRW        |
        """
        index_list = discovery_model.get_index_list(
            api_key=self._api_key, user_subscription=self._fmp_plan
        )

        return index_list

    def get_index_constituents(
        self,
        index: str = "S&P 500",
        date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the members of the S&P 500, the NASDAQ 100 or the Dow Jones Industrial Average, today or on a past date.

        The constituents of an index are the companies it holds.

        Financial Modeling Prep publishes the constituents for the S&P 500, the NASDAQ 100 and the Dow Jones Industrial
        Average, each member with its sector, sub-sector, headquarters, the date it was added, its CIK and its founding
        year. Loaded into a Toolkit, the symbols make up the whole index, for example to measure market breadth from every
        constituent or to rank them by relative strength.

        Today's members alone bias any history computed from them: the companies removed from the index since, often
        after falling behind, are left out (survivorship bias), the more so the further back it goes. The members on a
        past date avoid this. They are today's members with every later change undone, from the newest back, using the
        dated index constituent changes: a company added since is taken out and a company removed since
        is put back, with the date it left the index, so a backtest can hold each company only while it was a member.

        Also known as: index members, index components, point-in-time index constituents.

        Data source:
        - FinancialModelingPrep, S&P 500 Index (sp500-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/sp-500
        - FinancialModelingPrep, Nasdaq Index (nasdaq-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/nasdaq
        - FinancialModelingPrep, Dow Jones Index (dowjones-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/dow-jones
        - FinancialModelingPrep, Historical S&P 500 (historical-sp500-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-sp-500
        - FinancialModelingPrep, Historical Nasdaq (historical-nasdaq-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-nasdaq
        - FinancialModelingPrep, Historical Dow Jones (historical-dowjones-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-dow-jones

        Args:
            index (str, optional): The index. Options are: "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100),
                "Dow Jones" (the Dow Jones Industrial Average). Defaults to "S&P 500".
            date (str | None, optional): The date (YYYY-MM-DD) to list the members of. A
                change takes effect on its own date, so the members on a change's date include
                it. Defaults to None, today's members.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The constituents, indexed by symbol. On a past date, the companies
                no longer in the index have the name they were removed under and no sector or
                other details, and every member has the date it last joined up to the date
                ('Date Added') and the date it left after it ('Date Removed', empty while it is
                still a member).

        Notes:
            - The reconstruction is as accurate as the change log of Financial Modeling Prep,
              which covers only these three indices. It starts in 1957 for the S&P 500, 1985
              for the NASDAQ 100 and 1994 for the Dow Jones; an earlier date raises an error.
            - Removed companies carry the ticker recorded at their removal, which can differ
              from the ticker they traded under before (Lehman Brothers is LEHMQ, its ticker
              after the bankruptcy) or have been reused by another company since.
            - Small gaps in the log (a removal recorded without its addition, or the other way
              round) add up the further back the date is: the S&P 500 counts 503 to 505
              members from 2015 onwards, 500 in 2008 and 494 in 2000.
            - Market breadth from every constituent is `toolkit.technicals.get_market_breadth` on a Toolkit of the
              symbols. The date a company left the index is in 'Date Removed'.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        constituents = discovery.get_index_constituents("S&P 500", date="2008-09-01")

        constituents.loc[
            ["AAPL", "FNMA", "LEHMQ", "MER", "WB"], ["Name", "Date Added", "Date Removed"]
        ]
        ```

        Which returns:

        | Symbol   | Name                    | Date Added   | Date Removed   |
        |:---------|:------------------------|:-------------|:---------------|
        | AAPL     | Apple Inc.              | 1982-11-18   |                |
        | FNMA     | Fannie Mae (FNMA)       | 1988-08-11   | 2008-09-10     |
        | LEHMQ    | Lehman Brothers Holding | 1998-01-09   | 2008-09-16     |
        | MER      | Merrill Lynch & Co      | 1982-04-08   | 2008-12-31     |
        | WB       | Wachovia Corp.          | 1993-09-30   | 2008-12-31     |
        """
        _validate_arguments(date=date)

        return discovery_model.get_index_constituents(
            api_key=self._api_key,
            index=index,
            date=date,
            user_subscription=self._fmp_plan,
        )

    def get_index_constituent_changes(
        self,
        index: str = "S&P 500",
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the dated additions to and removals from the S&P 500, the NASDAQ 100 or the Dow Jones Industrial Average.

        The members of an index change over time: a company is added, removed, or replaced by another, for reasons
        such as an acquisition or a change in market capitalization. Financial Modeling Prep records these dated
        changes for the S&P 500, the NASDAQ 100 and the Dow Jones Industrial Average, each with the company added, the
        company removed, the kind of change (an addition, a removal or a replacement of one by the other) and its
        reason.

        The changes show the turnover of an index and the companies that left it, which today's members leave out
        (survivorship bias). They are also what the index constituents undo to reconstruct the members on a past
        date.

        Also known as: index additions and deletions, index rebalancing history.

        Data source:
        - FinancialModelingPrep, Historical S&P 500 (historical-sp500-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-sp-500
        - FinancialModelingPrep, Historical Nasdaq (historical-nasdaq-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-nasdaq
        - FinancialModelingPrep, Historical Dow Jones (historical-dowjones-constituent):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-dow-jones

        Args:
            index (str, optional): The index. Options are: "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100),
                "Dow Jones" (the Dow Jones Industrial Average). Defaults to "S&P 500".
            start_date (str | None, optional): The first date (YYYY-MM-DD) to include.
                Defaults to None, the first change recorded.
            end_date (str | None, optional): The last date (YYYY-MM-DD) to include. Defaults
                to None, the latest change.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The changes in date order, indexed by date, with the added and
                removed ticker and company, the kind of change and its reason. An addition
                has no removed company and a removal no added one.

        Notes:
            - The log of Financial Modeling Prep covers only these three indices. It starts
              in 1957 for the S&P 500, 1985 for the NASDAQ 100 and 1994 for the Dow Jones; the
              earliest entries record when the members of that time first joined.
            - Tickers are those recorded at the time of the change, which can differ from the
              ticker a company trades under today or have been reused since.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        changes = discovery.get_index_constituent_changes(
            "Dow Jones", start_date="2020-01-01", end_date="2026-10-31"
        )

        changes[["Added Ticker", "Removed Ticker", "Change Type"]]
        ```

        Which returns:

        | Date       | Added Ticker   | Removed Ticker   | Change Type   |
        |:-----------|:---------------|:-----------------|:--------------|
        | 2020-08-31 |                | PFE              | Removal       |
        | 2020-08-31 | AMGN           |                  | Addition      |
        | 2020-08-31 |                | XOM              | Removal       |
        | 2020-08-31 | HON            |                  | Addition      |
        | 2020-08-31 |                | RTX              | Removal       |
        | 2020-08-31 | CRM            |                  | Addition      |
        | 2024-02-26 | AMZN           | WBA              | Replacement   |
        | 2024-11-08 | SHW            | DOW              | Replacement   |
        | 2024-11-08 | NVDA           | INTC             | Replacement   |
        | 2026-06-29 | GOOGL          | VZ               | Replacement   |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)

        return discovery_model.get_index_constituent_changes(
            api_key=self._api_key,
            index=index,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

    def get_stock_news(
        self,
        pages: int = 1,
        limit: int = 100,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest stock market news articles.

        Stock market news is the stream of articles financial publishers write about listed companies and the market.
        Financial Modeling Prep collects the latest articles, each with the ticker it concerns (when there is one),
        the publisher, the title, a short snippet and the link to the article.

        Symbol is the ticker the provider tags to an article, which can be one of several companies the title compares,
        as the BKNG row in the example is for a story about Advance Auto Parts and Booking Holdings. The rows are newest
        first by Published Date, so they show what was published recently and not what the market did.

        Also known as: stock news feed.

        Data source:
        - FinancialModelingPrep, Stock News (news/stock-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/stock-news

        Args:
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest stock market news articles.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        stock_news = discovery.get_stock_news(limit=5)

        stock_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher       | Title                                                                                                        |
        |:--------------------|:---------|:----------------|:-------------------------------------------------------------------------------------------------------------|
        | 2026-10-24 14:21:24 | MSFT     | Seeking Alpha   | Microsoft Q1: A $744 Billion AI Reckoning Is Coming                                                          |
        | 2026-10-24 14:19:01 | BKNG     | The Motley Fool | Advance Auto Parts vs. Booking Holdings: Which Consumer Stock Is a Better Buy in 2026?                       |
        | 2026-10-24 14:15:00 | MGHL     | The Motley Fool | Energy Transfer vs. Kinder Morgan: Which Natural Gas Pipeline Stock Is the Better Buy for the AI Power Boom? |
        | 2026-10-24 14:10:02 | AAP      | The Motley Fool | Advance Auto Parts vs. Dick's Sporting Goods: Are Consumers Focusing on Car Repair or Exercise More in 2026? |
        | 2026-10-24 14:02:45 | LOT      | MarketBeat      | Lotus Technology Targets EBIT Profitability Before 2030 as Deliveries, Margins Improve                       |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, pages=pages
        )

        stock_news = discovery_model.get_stock_news(
            api_key=self._api_key,
            limit=limit,
            pages=pages,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return stock_news

    def get_general_news(
        self,
        pages: int = 1,
        limit: int = 100,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest general news articles, spanning macroeconomic and broad market coverage rather than a specific
        ticker.

        General news is the stream of articles about the economy and the market as a whole rather than about a single
        company, as Financial Modeling Prep collects it.

        Read the headlines as what was published about the economy and the market, newest first by Published Date,
        with their publisher and link. A count of headlines on one topic shows how much was written, not how much it
        matters, and the list does not say whether any story moved prices.

        Also known as: general market news.

        Data source:
        - FinancialModelingPrep, General News (news/general-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/general-news

        Args:
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest general news articles.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        general_news = discovery.get_general_news(limit=5)

        general_news[["Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Publisher                     | Title                                                                                 |
        |:--------------------|:------------------------------|:--------------------------------------------------------------------------------------|
        | 2026-10-24 10:51:32 | Seeking Alpha                 | Setbacks Mounting On The AI Data Center Front                                         |
        | 2026-10-24 10:28:42 | Investors Business Daily      | Stock Market Action Plan: A Preelection Week Primer                                   |
        | 2026-10-24 09:00:00 | Seeking Alpha                 | Buying Main Street's Pain Won't Work This Time                                        |
        | 2026-10-24 08:03:04 | Bloomberg Markets and Finance | Making Advanced MicroChips Takes a Global Ecosystem                                   |
        | 2026-10-24 08:00:00 | Market Watch                  | AI fever ignites a boom in thematic ETFs as fund managers hunt for their next big hit |
        """
        _validate_arguments(limit=limit, pages=pages)

        general_news = discovery_model.get_general_news(
            api_key=self._api_key,
            limit=limit,
            pages=pages,
            user_subscription=self._fmp_plan,
        )

        return general_news

    def get_press_releases(
        self,
        pages: int = 1,
        limit: int = 100,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest official company press releases, such as earnings announcements, mergers, and other corporate
        communications.

        A press release is an official statement a company issues itself, for example to announce its earnings, a
        merger or another corporate event. Unlike news articles, they come straight from the company. Financial
        Modeling Prep collects the latest releases across all companies.

        A release is a statement a company issued itself, with Symbol the company, so it shows that the company
        announced something and not that the announcement is true or moved the price. The list is newest first across
        all companies, and one release can appear more than once, as a retransmission does in the search example.

        Also known as: corporate announcements, company press releases.

        Data source:
        - FinancialModelingPrep, Press Releases (news/press-releases-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/press-releases

        Args:
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest company press releases.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        press_releases = discovery.get_press_releases(limit=5)

        press_releases[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher     | Title                                                                                                                                                                                        |
        |:--------------------|:---------|:--------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
        | 2026-10-24 12:42:00 | FTK      | Newsfile Corp | FTK FINAL DEADLINE: ROSEN, GLOBAL INVESTOR COUNSEL, Encourages Flotek Industries, Inc. Investors to Secure Counsel Before Important October 26 Deadline in Securities Class Action - FTK     |
        | 2026-10-24 12:23:00 | HIMS     | Newsfile Corp | HIMS DEADLINE NOTICE: ROSEN, LEADING TRIAL ATTORNEYS, Encourages Hims & Hers Health, Inc. Investors to Secure Counsel Before Important November 2 Deadline in Securities Class Action - HIMS |
        | 2026-10-24 12:01:00 | PZZA     | Business Wire | PZZA Deadline: Rosen Law Firm Urges Papa John's International, Inc. (NASDAQ: PZZA) Stockholders to Contact the Firm for Information About Their Rights                                       |
        | 2026-10-24 11:20:00 | ASTS     | PRNewsWire    | ASTS Deadline in 20 Days: AST SpaceMobile, Inc Class Action Lawsuit: Investors Face November 13, 2026, Deadline - Kessler Topaz Meltzer & Check, LLP                                         |
        | 2026-10-24 11:18:00 | PFE      | Business Wire | Pfizer's 25-Valent Pediatric Pneumococcal Conjugate Vaccine Candidate Shows Robust Phase 2 Data at IDWeek 2026                                                                               |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, pages=pages
        )

        press_releases = discovery_model.get_press_releases(
            api_key=self._api_key,
            limit=limit,
            pages=pages,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return press_releases

    def get_crypto_news(
        self,
        pages: int = 1,
        limit: int = 100,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest cryptocurrency news articles.

        Cryptocurrency news is the stream of articles about digital assets and the markets they trade in, as Financial
        Modeling Prep collects it.

        Articles are about digital assets, newest first by Published Date, and Symbol is the coin the provider tags to
        an article. Coverage can lead a price or follow it, and the list does not say which, so a burst of articles on
        one coin shows attention and not the direction of its price.

        Also known as: crypto news feed, digital asset news.

        Data source:
        - FinancialModelingPrep, Crypto News (news/crypto-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/crypto-news

        Args:
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest cryptocurrency news articles.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        crypto_news = discovery.get_crypto_news(limit=5)

        crypto_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher    | Title                                                                                                                     |
        |:--------------------|:---------|:-------------|:--------------------------------------------------------------------------------------------------------------------------|
        | 2026-10-24 14:30:07 | BTCUSD   | Bitcoin      | Bitcoin Price Sinks to $79,146 as Liquidations Rock Weekend Trading                                                       |
        | 2026-10-24 14:24:15 | AVAXUSD  | CryptoTicker | Avalanche (AVAX) 10.3 Percent Weaker in Seven Days, Grayscale Opens In-Kind Subscriptions From $235,800: What Matters Now |
        | 2026-10-24 14:22:33 | GAINSUSD | Tokenpost    | MemeCore Rises 25.65% to Lead Gains Among Top 90 Cryptocurrencies                                                         |
        | 2026-10-24 14:21:36 | XRPUSD   | Tokenpost    | Mason Versluis Puts $5.89 XRP Expectation in Bull-Run Post                                                                |
        | 2026-10-24 14:19:04 | WOOUSD   | Tokenpost    | WOO Network Token (WOO) Rose 12.63% in Five Minutes to $0.01195                                                           |
        """
        _validate_arguments(limit=limit, pages=pages)

        crypto_news = discovery_model.get_crypto_news(
            api_key=self._api_key,
            limit=limit,
            pages=pages,
            user_subscription=self._fmp_plan,
        )

        return crypto_news

    def get_forex_news(
        self,
        pages: int = 1,
        limit: int = 100,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the latest forex news articles.

        Forex news is the stream of articles about currencies and the foreign exchange market, as Financial Modeling
        Prep collects it.

        Articles are about currencies and the foreign exchange market, newest first, and a pair in Symbol is the
        provider's tag rather than a measure of how far the story moved the rate. Read a headline with the rate of the
        pair it names, since the list does not show whether the rate moved before or after the article.

        Also known as: forex news feed, currency market news.

        Data source:
        - FinancialModelingPrep, Forex News (news/forex-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/forex-news

        Args:
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest forex news articles.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        forex_news = discovery.get_forex_news(limit=5)

        forex_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher    | Title                                                                   |
        |:--------------------|:---------|:-------------|:------------------------------------------------------------------------|
        | 2026-10-24 13:05:25 | XAUUSD   | Forexcom     | Gold Does Something it Hasn't Done in a Year, is Larger Risk-Off Afoot? |
        | 2026-10-24 03:02:41 | EURUSD   | Action Forex | EUR/USD Weekly Outlook                                                  |
        | 2026-10-24 02:55:26 | GBPUSD   | Action Forex | GBP/USD Weekly Outlook                                                  |
        | 2026-10-24 02:51:02 | USDCHF   | Action Forex | USD/CHF Weekly Outlook                                                  |
        | 2026-10-24 02:46:58 | AUDUSD   | Action Forex | AUD/USD Weekly Report                                                   |
        """
        _validate_arguments(limit=limit, pages=pages)

        forex_news = discovery_model.get_forex_news(
            api_key=self._api_key,
            limit=limit,
            pages=pages,
            user_subscription=self._fmp_plan,
        )

        return forex_news

    def search_stock_news(
        self,
        symbols: str | list[str] | None = None,
        pages: int = 1,
        limit: int = 100,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Search stock market news articles by one or more ticker symbols.

        The stock news search finds the articles financial publishers wrote about specific companies, as Financial
        Modeling Prep collects them, where the latest stock news covers the market as a whole. Each article comes with
        the ticker it concerns, the publisher, the title, a short snippet and the link to the article, and the search
        can be narrowed to a date range.

        The rows are articles the provider tags to the symbols given, newest first, so the Symbol column confirms the
        tag but not that the list covers all of a company's coverage. An article that compares two companies can carry
        one of their tickers, and a ticker with few rows can reflect how articles are tagged rather than a quiet
        company.

        Also known as: stock news search.

        Args:
            symbols (str | list[str] | None, optional): One or more ticker symbols, e.g. "AAPL" or
                ["AAPL", "MSFT"]. Defaults to None, which returns the latest articles of every
                symbol, as the Toolkit's stock news does.
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with stock news articles matching the given symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        stock_news = discovery.search_stock_news(symbols="AAPL", limit=5)

        stock_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher        | Title                                                                                                              |
        |:--------------------|:---------|:-----------------|:-------------------------------------------------------------------------------------------------------------------|
        | 2026-10-24 13:17:00 | AAPL     | The Motley Fool  | Apple Joins Nvidia in the $5 Trillion Club. Here's Which Stock I Think Can Get to $10 Trillion First.              |
        | 2026-10-24 11:50:52 | AAPL     | 24/7 Wall Street | PC Sales Just Crashed 21% as AI Eats the World's Memory Chips                                                      |
        | 2026-10-24 07:15:37 | AAPL     | 24/7 Wall Street | Apple Just Passed Nvidia as the World's Most Valuable Company on iPhone Duo Day                                    |
        | 2026-10-24 03:45:00 | AAPL     | The Motley Fool  | Apple Is One of the Most Profitable Businesses in the World. Here's Why the Stock Is Worth $295 a Share Right Now. |
        | 2026-10-23 17:30:02 | AAPL     | The Motley Fool  | Will Apple Take Over Your (Smart) Home?                                                                            |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, pages=pages
        )

        _check_symbols(symbols)
        if symbols is None:
            return self.get_stock_news(
                pages=pages, limit=limit, start_date=start_date, end_date=end_date
            )

        stock_news = discovery_model.search_stock_news(
            api_key=self._api_key,
            symbols=symbols,
            limit=limit,
            pages=pages,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return stock_news

    def search_press_releases(
        self,
        symbols: str | list[str] | None = None,
        pages: int = 1,
        limit: int = 100,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Search company press releases by one or more ticker symbols.

        A press release is an official statement a company issues itself, for example to announce its earnings, a
        merger or another corporate event. The press release search finds the releases of specific companies, as
        Financial Modeling Prep collects them, and can be narrowed to a date range.

        Releases are tagged to the symbols given, newest first, and a tag can be wrong: the AAPL row in the example is a
        release by another company, QIMC, so read the Title and the link as well. A short list means fewer releases were
        found in the date range and page, not that the company issued few.

        Also known as: press release search.

        Args:
            symbols (str | list[str] | None, optional): One or more ticker symbols, e.g. "AAPL" or
                ["AAPL", "MSFT"]. Defaults to None, which returns the latest press releases of
                every company, as the Toolkit's press releases do.
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with press releases matching the given symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        press_releases = discovery.search_press_releases(symbols="AAPL", limit=5)

        press_releases[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher     | Title                                                                                                                                                                   |
        |:--------------------|:---------|:--------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
        | 2026-10-07 07:30:00 | AAPL     | Newsfile Corp | RETRANSMISSION: QIMC Announces Thermogenic Wet-Gas Signature in 86% of Soil-Gas Samples at New Salem-Apple River, Nova Scotia, Next to Its 30% Clean Hydrogen Discovery |
        | 2026-10-06 09:00:00 | AAPL     | Newsfile Corp | QIMC Announces Thermogenic Wet-Gas Signature in 86% of Soil-Gas Samples at New Salem-Apple River, Nova Scotia, Next to Its 30% Clean Hydrogen Discovery                 |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, pages=pages
        )

        _check_symbols(symbols)
        if symbols is None:
            return self.get_press_releases(
                pages=pages, limit=limit, start_date=start_date, end_date=end_date
            )

        press_releases = discovery_model.search_press_releases(
            api_key=self._api_key,
            symbols=symbols,
            limit=limit,
            pages=pages,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return press_releases

    def search_crypto_news(
        self,
        symbols: str | list[str] | None = None,
        pages: int = 1,
        limit: int = 100,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Search cryptocurrency news articles by one or more coin/token symbols.

        The crypto news search finds the articles about specific coins and tokens, as Financial Modeling Prep collects
        them, where the latest crypto news covers the digital asset market as a whole. It can be narrowed to a date
        range.

        The rows are articles tagged to the coins given, and BTCUSD and ETHUSD are searched when none is given. An Ether
        headline can carry the BTCUSD tag, as one row of the example does, so the tag says which coin the search matched
        and the title says what the article is about.

        Also known as: crypto news search.

        Args:
            symbols (str | list[str] | None, optional): One or more crypto symbols, e.g. "BTCUSD" or
                ["BTCUSD", "ETHUSD"]. Defaults to None, which uses Bitcoin and Ether (BTCUSD and
                ETHUSD), the two largest cryptocurrencies by market value.
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with crypto news articles matching the given symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        crypto_news = discovery.search_crypto_news(symbols="BTCUSD", limit=5)

        crypto_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher    | Title                                                                               |
        |:--------------------|:---------|:-------------|:------------------------------------------------------------------------------------|
        | 2026-10-24 14:30:07 | BTCUSD   | Bitcoin      | Bitcoin Price Sinks to $79,146 as Liquidations Rock Weekend Trading                 |
        | 2026-10-24 14:14:02 | BTCUSD   | CryptoTicker | Ether Below $2,300: Twice as Weak as Bitcoin                                        |
        | 2026-10-24 14:05:00 | BTCUSD   | Cointribune  | Bitcoin Sinks to $79,750 As Crypto Liquidations Surge                               |
        | 2026-10-24 14:02:02 | BTCUSD   | Tokenpost    | Tether Gets 15 Commitments for Bitcoin (BTC) Mining Toolkit Integrations            |
        | 2026-10-24 13:44:36 | BTCUSD   | The Block    | Crypto longs lose $404 million in four hours as bitcoin briefly slips below $80,000 |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, pages=pages
        )

        _check_symbols(symbols)
        crypto_news = discovery_model.search_crypto_news(
            api_key=self._api_key,
            symbols=symbols if symbols is not None else ["BTCUSD", "ETHUSD"],
            limit=limit,
            pages=pages,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return crypto_news

    def search_forex_news(
        self,
        symbols: str | list[str] | None = None,
        pages: int = 1,
        limit: int = 100,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Search forex news articles by one or more currency pair symbols.

        The forex news search finds the articles about specific currency pairs, as Financial Modeling Prep collects
        them, where the latest forex news covers the foreign exchange market as a whole. It can be narrowed to a date
        range.

        Only articles tagged to the pairs given appear, and the seven major pairs (EURUSD, USDJPY, GBPUSD, USDCHF,
        AUDUSD, USDCAD and NZDUSD) are searched when none is given, newest first. A pair with no rows has no tagged
        article in the date range, which does not show that the pair was quiet.

        Also known as: forex news search.

        Args:
            symbols (str | list[str] | None, optional): One or more forex pairs, e.g. "EURUSD" or
                ["EURUSD", "GBPUSD"]. Defaults to None, which uses the seven major pairs: EURUSD,
                USDJPY, GBPUSD, USDCHF, AUDUSD, USDCAD and NZDUSD.
            pages (int, optional): The number of pages to collect, each page is a
                separate API call, e.g. pages=5 makes 5 calls. Defaults to 1.
            limit (int, optional): The number of articles to return per page. Defaults to 100.
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with forex news articles matching the given symbols.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        forex_news = discovery.search_forex_news(symbols="EURUSD", limit=5)

        forex_news[["Symbol", "Publisher", "Title"]]
        ```

        Which returns:

        | Published Date      | Symbol   | Publisher    | Title                                                                                       |
        |:--------------------|:---------|:-------------|:--------------------------------------------------------------------------------------------|
        | 2026-10-24 03:02:41 | EURUSD   | Action Forex | EUR/USD Weekly Outlook                                                                      |
        | 2026-10-23 14:34:11 | EURUSD   | FX Street    | EUR/USD Weekly Forecast: Next bounce could be a trap                                        |
        | 2026-10-23 14:01:37 | EURUSD   | FX Street    | EUR/USD Price Forecast: 200-week SMA offers last line of defense against deeper losses      |
        | 2026-10-23 12:51:14 | EURUSD   | FXEmpire     | U.S. Dollar Rebounds As Oil Prices Gain 3%: Analysis For EUR/USD, GBP/USD, USD/CAD, USD/JPY |
        | 2026-10-23 09:46:41 | EURUSD   | FX Street    | Euro: Fiscal risks cap upside against US Dollar – BBH                                       |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, pages=pages
        )

        _check_symbols(symbols)
        forex_news = discovery_model.search_forex_news(
            api_key=self._api_key,
            symbols=(
                symbols
                if symbols is not None
                else [
                    "EURUSD",
                    "USDJPY",
                    "GBPUSD",
                    "USDCHF",
                    "AUDUSD",
                    "USDCAD",
                    "NZDUSD",
                ]
            ),
            limit=limit,
            pages=pages,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return forex_news

    def get_ipo_calendar(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the calendar of upcoming and recent initial public offerings (IPOs), including expected pricing, exchange,
        and share count.

        An initial public offering (IPO) is the first sale of a company's shares to the public, after which they trade
        on an exchange. The IPO calendar of Financial Modeling Prep lists the offerings that are coming up and those
        that recently took place, with the expected pricing, the exchange and the number of shares. It differs from
        the "IPO Date" on a company's profile, which only shows a single past date.

        An offering is listed in date order by its Date, and Status shows its stage (Priced in the example), with
        Shares, Price Range, Deal Size and Market Cap blank until the provider has them. The Price Range is the range an
        offering was set at, not the price it later traded at, and Date (ISO) can fall a day after Date for the same
        offering, so compare rows on the same column.

        Also known as: IPO pipeline, upcoming listings.

        Data source:
        - FinancialModelingPrep, IPOs Calendar (ipos-calendar):
          https://site.financialmodelingprep.com/developer/docs/stable/ipos-calendar

        Args:
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with upcoming and recent IPOs.

        Notes:
            - A date range longer than 90 days is retrieved in parts of 90 days, one request each.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        ipo_calendar = discovery.get_ipo_calendar(start_date="2024-01-01", end_date="2024-06-01")

        ipo_calendar.head()
        ```

        Which returns:

        | Symbol    | Date                | Date (ISO)               | Company                  | Exchange   | Status   |        Shares | Price Range   |   Deal Size |    Market Cap |
        |:----------|:--------------------|:-------------------------|:-------------------------|:-----------|:---------|--------------:|:--------------|------------:|--------------:|
        | ARTMS.IS  | 2024-03-03 00:00:00 | 2024-03-04T00:00:00.000Z | ARTEMIS HALI             | IST        | Priced   |               | 57.00 - 57.00 |             |   1.20534e+09 |
        | 472230.KQ | 2024-03-03 00:00:00 | 2024-03-04T00:00:00.000Z | SK Securities No.11 SPAC | KOE        | Priced   |   3.89671e+06 | 2000 - 2130   |     8.3e+09 |   8.7255e+09  |
        | 0JUZ.L    | 2024-03-03 00:00:00 | 2024-03-04T00:00:00.000Z | Edgio, Inc.              | LSE        | Priced   |               | 10.07 - 10.07 |             |   9.22057e+08 |
        | PLAN.NS   | 2024-03-04 00:00:00 | 2024-03-05T00:00:00.000Z | Platinum Industries Ltd  | NSE        | Priced   |   1.05843e+07 | 171 - 226.75  |     2.4e+09 |               |
        | 473370.KQ | 2024-03-04 00:00:00 | 2024-03-05T00:00:00.000Z | BNK SPAC 2               | KOE        | Priced   |   4.12776e+06 | 2000 - 2035   |     8.4e+09 |   8.44105e+09 |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)

        ipo_calendar = discovery_model.get_ipo_calendar(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return ipo_calendar

    def get_ipo_disclosures(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the regulatory filings companies make ahead of an initial public offering (IPO).

        Before an initial public offering (IPO), a company files disclosures with the SEC that register the offering.
        Financial Modeling Prep lists these filings with the filing date, the date they became effective and the
        company's CIK number, and links to the official SEC documents.

        A row is one SEC filing ahead of an offering, listed in symbol order, so read its Filing, Accepted and
        Effectiveness dates for timing. The Form column names the SEC form, and the example rows are all CERT filings,
        so a row is a filing and not necessarily the registration itself, and an effectiveness date does not mean shares
        were sold.

        Also known as: pre-IPO SEC filings, IPO disclosures.

        Data source:
        - FinancialModelingPrep, IPOs Disclosure (ipos-disclosure):
          https://site.financialmodelingprep.com/developer/docs/stable/ipos-disclosure

        Args:
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with IPO disclosure filings.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        ipo_disclosures = discovery.get_ipo_disclosures(start_date="2024-01-01", end_date="2024-06-01")

        ipo_disclosures.head()
        ```

        Which returns:

        | Symbol   | Filing Date   | Accepted Date   | Effectiveness Date   |        CIK | Form   | URL                                                                                    |
        |:---------|:--------------|:----------------|:---------------------|-----------:|:-------|:---------------------------------------------------------------------------------------|
        | AAIT     | 2024-05-23    | 2024-05-23      | 2024-05-23           | 0001100663 | CERT   | https://www.sec.gov/Archives/edgar/data/1100663/000141783524000090/8A_Cert_IBMS.pdf    |
        | AAIT     | 2024-03-21    | 2024-03-20      | 2024-03-21           | 0001100663 | CERT   | https://www.sec.gov/Archives/edgar/data/1100663/000135445724000177/IBAT_8-ACert.pdf    |
        | AAIT     | 2024-03-14    | 2024-03-14      | 2024-03-14           | 0001100663 | CERT   | https://www.sec.gov/Archives/edgar/data/1100663/000141783524000057/8A_Cert_iShares.pdf |
        | AAIT     | 2024-05-23    | 2024-05-23      | 2024-05-23           | 0001100663 | CERT   | https://www.sec.gov/Archives/edgar/data/1100663/000141783524000091/8A_Cert_IBHK.pdf    |
        | AAIT     | 2024-05-22    | 2024-05-22      | 2024-05-22           | 0001100663 | CERT   | https://www.sec.gov/Archives/edgar/data/1100663/000114336224000162/IBDZIBIK052224.pdf  |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)

        ipo_disclosures = discovery_model.get_ipo_disclosures(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return ipo_disclosures

    def get_ipo_prospectuses(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the prospectuses of initial public offerings (IPOs): the price of the offering and the proceeds it raises.

        A prospectus is the document a company files with the SEC for its initial public offering (IPO), setting out
        the terms of the offering. Financial Modeling Prep takes from these filings the public offering price, the
        discounts and commissions, and the proceeds before expenses, with links to the official SEC prospectus
        documents.

        A row is the prospectus of one symbol, listed in symbol order, and the ACON and ACONW rows of the example share
        the same price, CIK and totals, so the terms belong to the offering and repeat across its symbols. IPO Date can
        be earlier than the Filing Date (ACON is dated 2022 in a 2024 filing), so it does not date this offering, and
        the proceeds are the terms set in the filing rather than a later trading result.

        Also known as: IPO prospectus, S-1 and 424B4 filings.

        Data source:
        - FinancialModelingPrep, IPOs Prospectus (ipos-prospectus):
          https://site.financialmodelingprep.com/developer/docs/stable/ipos-prospectus

        Args:
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with IPO prospectus filings.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        ipo_prospectuses = discovery.get_ipo_prospectuses(start_date="2024-01-01", end_date="2024-06-01")

        ipo_prospectuses.head()
        ```

        Which returns:

        | Symbol   | Accepted Date   | Filing Date   | IPO Date   |        CIK |   Public Price Per Share |   Public Price Total |   Discounts and Commissions Per Share |   Discounts and Commissions Total |   Proceeds Before Expenses Per Share |   Proceeds Before Expenses Total | Form   | URL                                                                                   |
        |:---------|:----------------|:--------------|:-----------|-----------:|-------------------------:|---------------------:|--------------------------------------:|----------------------------------:|-------------------------------------:|---------------------------------:|:-------|:--------------------------------------------------------------------------------------|
        | ACON     | 2024-02-27      | 2024-02-27    | 2022-04-21 | 0001635077 |                     0.58 |           3.0015e+06 |                                  0.04 |                            210105 |                                 0.54 |                          2791.39 | 424B4  | https://www.sec.gov/Archives/edgar/data/1635077/000168316824001189/aclarion_424b4.htm |
        | ACONW    | 2024-02-27      | 2024-02-27    | 2024-02-25 | 0001635077 |                     0.58 |           3.0015e+06 |                                  0.04 |                            210105 |                                 0.54 |                          2791.39 | 424B4  | https://www.sec.gov/Archives/edgar/data/1635077/000168316824001189/aclarion_424b4.htm |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)

        ipo_prospectuses = discovery_model.get_ipo_prospectuses(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return ipo_prospectuses

    def get_stock_splits_calendar(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the calendar of upcoming and recent stock splits across all companies, including the split date and ratio.

        A stock split divides each share into several, or in a reverse split combines several into one, which changes
        the number of shares but not the value of the company. The splits calendar of Financial Modeling Prep lists
        the upcoming and recent splits of all companies with their date and ratio, in the same way as the earnings and
        dividend calendars.

        A split is one row on its Date, in date order, with the ratio as Numerator over Denominator, read as the
        Toolkit's stock splits are: 3 over 2 gives 1.5 times the shares, and a numerator below the denominator is a
        reverse split. Split Type says stock-split for every row of the example, including the 1 over 8 row, so the
        ratio gives the direction, and a future date is an expected split that can still change.

        Also known as: split calendar, upcoming stock splits.

        Data source:
        - FinancialModelingPrep, Stock Splits Calendar (splits-calendar):
          https://site.financialmodelingprep.com/developer/docs/stable/splits-calendar

        Args:
            start_date (str | None, optional): The start date to filter data with.
                Defaults to None, which sets no start date.
            end_date (str | None, optional): The end date to filter data with. Defaults to None, which sets no end date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with upcoming and recent stock splits.

        Notes:
            - A date range longer than 90 days is retrieved in parts of 90 days, one request each.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        splits_calendar = discovery.get_stock_splits_calendar(start_date="2024-01-01", end_date="2024-06-01")

        splits_calendar.head()
        ```

        Which returns:

        | Symbol    | Date                |   Numerator |   Denominator | Split Type   |
        |:----------|:--------------------|------------:|--------------:|:-------------|
        | 005810.KS | 2024-03-04 00:00:00 |           3 |             2 | stock-split  |
        | 1160.HK   | 2024-03-04 00:00:00 |          73 |            56 | stock-split  |
        | 1ET.F     | 2024-03-04 00:00:00 |           1 |             3 | stock-split  |
        | DOHOME.BK | 2024-03-04 00:00:00 |          23 |            22 | stock-split  |
        | IFBD      | 2024-03-04 00:00:00 |           1 |             8 | stock-split  |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)

        splits_calendar = discovery_model.get_stock_splits_calendar(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

        return splits_calendar

    @transform_result
    def get_sector_performance(
        self,
        date: str | None = None,
        sector: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        exchange: str = "NASDAQ",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the average daily price change of the companies in each sector of an exchange, as a decimal (0.0125 means
        +1.25%).

        Sector performance is the average daily price change of the companies in a sector listed on one exchange, which
        shows which parts of the market lead and which lag, as a decimal (0.0125 means +1.25%).

        It comes as a snapshot of every sector on one date or as the history of one sector over time, not both at
        once. Without a date or a sector, it is the snapshot of the latest business day that has one, looking back up
        to five business days (a market holiday has none).

        A positive value means the sector's companies rose on average that day and a negative one that they fell. The
        snapshot is listed by sector name, so sort it by Average Change to rank the sectors for that day, and compare
        that ranking with the sectors' history, since one session is noisy.

        Also known as: sector returns.

        Data source:
        - FinancialModelingPrep, Market Sector Performance Snapshot (sector-performance-snapshot):
          https://site.financialmodelingprep.com/developer/docs/stable/sector-performance-snapshot
        - FinancialModelingPrep, Historical Market Sector Performance (historical-sector-performance):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-sector-performance

        Args:
            date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01". Defaults to None,
                which uses the latest business day with a snapshot unless a sector is given.
            sector (str, optional): The sector to retrieve the history for. Options are: "Basic Materials",
                "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy", "Financial Services",
                "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities". Defaults to None.
            start_date (str, optional): The start of the history of one sector. Defaults to None,
                which uses the date a year ago.
            end_date (str, optional): The end of the history of one sector. Defaults to None, which
                uses today.
            exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
                "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with sector performance, indexed by Sector
                (snapshot) or Date (historical).

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        sector_snapshot = discovery.get_sector_performance(date="2024-02-01")

        sector_snapshot.head()

        sector_history = discovery.get_sector_performance(sector="Energy")

        sector_history.tail()
        ```

        Which returns:

        | Date                | Sector   | Exchange   |   Average Change |
        |:--------------------|:---------|:-----------|-----------------:|
        | 2026-10-19 00:00:00 | Energy   | NASDAQ     |      -0.00464467 |
        | 2026-10-20 00:00:00 | Energy   | NASDAQ     |      -0.00762765 |
        | 2026-10-21 00:00:00 | Energy   | NASDAQ     |      -0.00226659 |
        | 2026-10-22 00:00:00 | Energy   | NASDAQ     |      -0.019561   |
        | 2026-10-23 00:00:00 | Energy   | NASDAQ     |       0.0308545  |
        """
        _validate_arguments(date=date, start_date=start_date, end_date=end_date)
        sector_performance = _collect_snapshot(
            lambda snapshot_date: discovery_model.get_sector_performance(
                api_key=self._api_key,
                date=snapshot_date,
                sector=sector,
                start_date=start_date,
                end_date=end_date,
                user_subscription=self._fmp_plan,
                exchange=exchange,
            ),
            date,
            "sector",
            sector,
            exchange,
        )

        return sector_performance

    @transform_result
    def get_industry_performance(
        self,
        date: str | None = None,
        industry: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        exchange: str = "NASDAQ",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the average daily price change of the companies in each industry of an exchange, as a decimal (0.0125
        means +1.25%).

        Industry performance is the average daily price change of the companies in an industry. It shows which parts of
        the market lead and which lag, in finer detail than sector performance. Financial Modeling Prep calculates it per
        exchange, as a decimal (0.0125 means +1.25%).

        It comes as a snapshot of every industry on one date or as the history of one industry over time, not both at
        once. Without a date or an industry, it is the snapshot of the latest business day that has one, looking back
        up to five business days (a market holiday has none).

        A positive value means the industry's companies rose on average that day and a negative one that they fell. The
        snapshot comes in alphabetical order of industry, so sorting it by Average Change is what ranks the industries,
        and that ranking of one day's moves is best checked against the same industries' history.

        Also known as: industry returns.

        Data source:
        - FinancialModelingPrep, Industry Performance Snapshot (industry-performance-snapshot):
          https://site.financialmodelingprep.com/developer/docs/stable/industry-performance-snapshot
        - FinancialModelingPrep, Historical Industry Performance (historical-industry-performance):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-industry-performance

        Args:
            date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01". Defaults to None,
                which uses the latest business day with a snapshot unless an industry is given.
            industry (str, optional): The industry to retrieve the history for, e.g. "Biotechnology". Defaults to None.
            start_date (str, optional): The start of the history of one industry. Defaults to None,
                which uses the date a year ago.
            end_date (str, optional): The end of the history of one industry. Defaults to None, which
                uses today.
            exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
                "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with industry performance, indexed by Industry
                (snapshot) or Date (historical).

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        industry_snapshot = discovery.get_industry_performance(date="2024-02-01")

        industry_snapshot.head()

        industry_history = discovery.get_industry_performance(industry="Biotechnology")

        industry_history.tail()
        ```

        Which returns:

        | Date                | Industry      | Exchange   |   Average Change |
        |:--------------------|:--------------|:-----------|-----------------:|
        | 2026-10-19 00:00:00 | Biotechnology | NASDAQ     |       0.00476346 |
        | 2026-10-20 00:00:00 | Biotechnology | NASDAQ     |       0.0238001  |
        | 2026-10-21 00:00:00 | Biotechnology | NASDAQ     |       0.00810473 |
        | 2026-10-22 00:00:00 | Biotechnology | NASDAQ     |       0.00288922 |
        | 2026-10-23 00:00:00 | Biotechnology | NASDAQ     |      -0.00890932 |
        """
        _validate_arguments(date=date, start_date=start_date, end_date=end_date)
        industry_performance = _collect_snapshot(
            lambda snapshot_date: discovery_model.get_industry_performance(
                api_key=self._api_key,
                date=snapshot_date,
                industry=industry,
                start_date=start_date,
                end_date=end_date,
                user_subscription=self._fmp_plan,
                exchange=exchange,
            ),
            date,
            "industry",
            industry,
            exchange,
        )

        return industry_performance

    @transform_result
    def get_sector_pe(
        self,
        date: str | None = None,
        sector: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        exchange: str = "NASDAQ",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the price-to-earnings (P/E) ratio of the companies in each sector of an exchange, how richly each sector
        is valued.

        The price-to-earnings (P/E) ratio of a sector sets the share prices of its companies against their earnings,
        and so shows how richly the market values that sector. Financial Modeling Prep calculates it per exchange.

        Sectors differ in growth, risk and payout, so a technology sector trades on a higher P/E than utilities or
        energy in most years; a sector's P/E says most against its own history, where a P/E far above its usual
        level means the market expects higher earnings growth or accepts a lower return. Earnings fall in a
        recession before prices do, so a cyclical sector can show its highest P/E near the bottom of its earnings,
        and sectors whose companies lose money get a P/E that is very high or not meaningful.

        It comes as a snapshot of every sector on one date or as the history of one sector over time, not both at
        once. Without a date or a sector, it is the snapshot of the latest business day that has one, looking back up
        to five business days (a market holiday has none).

        Also known as: sector P/E, sector price-to-earnings ratio.

        Data source:
        - FinancialModelingPrep, Sector PE Snapshot (sector-pe-snapshot):
          https://site.financialmodelingprep.com/developer/docs/stable/sector-pe-snapshot
        - FinancialModelingPrep, Historical Sector PE (historical-sector-pe):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-sector-pe

        Args:
            date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01". Defaults to None,
                which uses the latest business day with a snapshot unless a sector is given.
            sector (str, optional): The sector to retrieve the history for. Options are: "Basic Materials",
                "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy", "Financial Services",
                "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities". Defaults to None.
            start_date (str, optional): The start of the history of one sector. Defaults to None,
                which uses the date a year ago.
            end_date (str, optional): The end of the history of one sector. Defaults to None, which
                uses today.
            exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
                "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with sector P/E ratios, indexed by Sector
                (snapshot) or Date (historical).

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        sector_pe = discovery.get_sector_pe(date="2024-02-01")

        sector_pe.head()

        sector_pe_history = discovery.get_sector_pe(sector="Energy")

        sector_pe_history.tail()
        ```

        Which returns:

        | Date                | Sector   | Exchange   |   PE Ratio |
        |:--------------------|:---------|:-----------|-----------:|
        | 2026-10-19 00:00:00 | Energy   | NASDAQ     |    14.6685 |
        | 2026-10-20 00:00:00 | Energy   | NASDAQ     |    14.5791 |
        | 2026-10-21 00:00:00 | Energy   | NASDAQ     |    14.6875 |
        | 2026-10-22 00:00:00 | Energy   | NASDAQ     |    14.2938 |
        | 2026-10-23 00:00:00 | Energy   | NASDAQ     |    14.8163 |
        """
        _validate_arguments(date=date, start_date=start_date, end_date=end_date)
        sector_pe = _collect_snapshot(
            lambda snapshot_date: discovery_model.get_sector_pe(
                api_key=self._api_key,
                date=snapshot_date,
                sector=sector,
                start_date=start_date,
                end_date=end_date,
                user_subscription=self._fmp_plan,
                exchange=exchange,
            ),
            date,
            "sector",
            sector,
            exchange,
        )

        return sector_pe

    @transform_result
    def get_industry_pe(
        self,
        date: str | None = None,
        industry: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        exchange: str = "NASDAQ",
        transform: str | list[str] | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the price-to-earnings (P/E) ratio of the companies in each industry of an exchange, how richly each
        industry is valued.

        The price-to-earnings (P/E) ratio of an industry sets the share prices of its companies against their
        earnings, and so shows how richly the market values that industry. Financial Modeling Prep calculates it per
        exchange.

        An industry's P/E is the benchmark for the P/E of the companies in it: a company on a P/E below its
        industry's is cheaper than its peers, unless it grows more slowly or carries more risk. The P/E says most
        against the industry's own history, as industries differ in growth and risk, and an industry whose companies
        lose money or whose earnings are near a cyclical low gets a P/E that is very high or not meaningful.

        It comes as a snapshot of every industry on one date or as the history of one industry over time, not both at
        once. Without a date or an industry, it is the snapshot of the latest business day that has one, looking back
        up to five business days (a market holiday has none).

        Also known as: industry P/E, industry price-to-earnings ratio.

        Data source:
        - FinancialModelingPrep, Industry PE Snapshot (industry-pe-snapshot):
          https://site.financialmodelingprep.com/developer/docs/stable/industry-pe-snapshot
        - FinancialModelingPrep, Historical Industry PE (historical-industry-pe):
          https://site.financialmodelingprep.com/developer/docs/stable/historical-industry-pe

        Args:
            date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01". Defaults to None,
                which uses the latest business day with a snapshot unless an industry is given.
            industry (str, optional): The industry to retrieve the history for, e.g. "Biotechnology". Defaults to None.
            start_date (str, optional): The start of the history of one industry. Defaults to None,
                which uses the date a year ago.
            end_date (str, optional): The end of the history of one industry. Defaults to None, which
                uses today.
            exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
                "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".
            transform (str | list[str] | None, optional): Time series steps applied to the result in order,
                such as "sma:12" (moving average), "ema:12", "std:12", "zscore:60", "percentile:120",
                "yoy", "pct_change:3,annualize:3", "log", "diff", "cumsum" or "hp_trend" and
                "hp_cycle" (Hodrick-Prescott), along the dates of each series. A window needs that many
                periods of the result, so its first periods are empty. Defaults to None.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with industry P/E ratios, indexed by Industry
                (snapshot) or Date (historical).

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        industry_pe = discovery.get_industry_pe(date="2024-02-01")

        industry_pe.head()

        industry_pe_history = discovery.get_industry_pe(industry="Biotechnology")

        industry_pe_history.tail()
        ```

        Which returns:

        | Date                | Industry      | Exchange   |   PE Ratio |
        |:--------------------|:--------------|:-----------|-----------:|
        | 2026-10-19 00:00:00 | Biotechnology | NASDAQ     |    14.4179 |
        | 2026-10-20 00:00:00 | Biotechnology | NASDAQ     |    14.6683 |
        | 2026-10-21 00:00:00 | Biotechnology | NASDAQ     |    14.7217 |
        | 2026-10-22 00:00:00 | Biotechnology | NASDAQ     |    15.0816 |
        | 2026-10-23 00:00:00 | Biotechnology | NASDAQ     |    15.0327 |
        """
        _validate_arguments(date=date, start_date=start_date, end_date=end_date)
        industry_pe = _collect_snapshot(
            lambda snapshot_date: discovery_model.get_industry_pe(
                api_key=self._api_key,
                date=snapshot_date,
                industry=industry,
                start_date=start_date,
                end_date=end_date,
                user_subscription=self._fmp_plan,
                exchange=exchange,
            ),
            date,
            "industry",
            industry,
            exchange,
        )

        return industry_pe

    def get_industry_statistics(
        self,
        dataset: str = "cost_of_capital",
        region: str = "United States",
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get Aswath Damodaran's industry averages: betas, the cost of capital, margins and valuation multiples for each
        of his roughly 95 industries and the market as a whole, per region.

        Damodaran's industry averages are the averages of betas, the cost of capital, margins and valuation multiples
        that Aswath Damodaran publishes for each of his roughly 95 industries and for the market as a whole, per region.
        They are the inputs of a bottom-up valuation: a company's beta is better estimated from the unlevered beta of
        its industry, relevered at its own debt-to-equity ratio, than from a regression on its own noisy returns, and
        its multiples and margins read best next to those of its industry.

        The averages come in eight datasets: betas, total betas, cost of capital, margins, price to earnings, price to
        book, price to sales and enterprise value multiples.

        A company's own figure is read against its industry's and the same region's: a beta above the industry's means
        more sensitivity to the market than its peers, and a multiple above the industry's average means the market
        pays more for each unit of its earnings or sales. The averages are fixed at the start of the year, so compare
        a company's figures with the industry's figures of the same year.

        Also known as: Damodaran industry data, industry averages.

        Args:
            dataset (str, optional): The dataset. Options are: "betas" (levered and unlevered betas),
                "total_betas" (betas that include the firm-specific risk), "cost_of_capital" (cost of equity, debt
                and capital), "margins" (operating and net margins), "price_to_earnings" (price-to-earnings
                ratios), "price_to_book" (price-to-book ratios), "price_to_sales" (price-to-sales ratios),
                "enterprise_value_multiples" (enterprise value multiples). Defaults to "cost_of_capital".
            region (str, optional): The region. Options are: "United States" (United States), "Europe"
                (Europe), "Japan" (Japan), "Australia, New Zealand and Canada" (Australia, New Zealand and
                Canada), "Emerging Markets" (emerging markets), "China" (China), "India" (India), "Global" (the
                world). Defaults to "United States".
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: One row per industry, indexed by Industry, followed by the
                "Total Market" and "Total Market (without financials)" rows, with the
                Number of Firms and the dataset's figures as columns.

        Raises:
            ValueError: When the dataset or region is not available.

        Notes:
            - The yearly beta history at the end of Damodaran's beta files is left out:
              its label differs per region, so it cannot be named reliably.
            - The averages are simple averages across the firms of an industry for
              betas, and aggregates (sums of the numerators over sums of the
              denominators) for margins and multiples, as Damodaran computes them.
            - The source is Damodaran's data page, https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datacurrent.html,
              which also lists the companies in each industry.
        - The Betas dataset holds the average levered Beta (2-year and 5-year weekly regressions), D/E Ratio, Effective
          Tax rate, Unlevered beta, Cash/Firm value, the Unlevered beta corrected for cash, HiLo Risk and the standard
          deviations of equity and operating income.
        - Total betas gives the market betas next to the Total Unlevered and Levered Beta, the beta divided by the
          correlation with the market.
        - Cost of capital holds Beta, Cost of Equity, E/(D+E), Cost of Debt, Tax Rate, After-tax Cost of Debt, D/(D+E)
          and Cost of Capital, from the treasury rate and implied equity risk premium of the start of the year.
        - Margins holds gross, net, operating (unadjusted, lease adjusted, lease and R&D adjusted, before and after tax)
          and EBITDA margins, and expense ratios.
        - Price to earnings holds the Current, Trailing and Forward PE, aggregate multiples, the expected growth of the
          next five years and the PEG Ratio; price to book holds PBV, ROE, EV/ Invested Capital and ROIC; price to sales
          holds Price/Sales, Net Margin, EV/Sales and the pre-tax operating margin.
        - Enterprise value multiples holds EV/EBITDAR&D, EV/EBITDA, EV/EBIT and EV/EBIT (1-t), for firms with a positive
          EBITDA and for all firms.
        - The column names are Damodaran's own. The Unlevered beta is the beta of the business without its debt, the
          Unlevered beta corrected for cash also takes out the cash, which has a beta of about zero, and Cash/Firm value
          is the share of the cash in the value of the firm. HiLo Risk measures risk from the spread between the highest
          and the lowest share price over the year, a check on the betas that needs no market index. The averages are
          aggregate or simple averages over the companies of an industry, so an industry with few companies or a few
          very large ones gives a noisy average.
        - The regions are the United States, Europe, Japan, Australia, New Zealand and Canada, Emerging Markets, China,
          India and Global. Rates, margins and returns are decimals (0.08 is 8%), betas and multiples plain numbers.

        References:
            - Damodaran, A. (2012). Investment Valuation: Tools and Techniques for
              Determining the Value of Any Asset (3rd ed.). Wiley.
            - Damodaran, A. (2002). Estimating Risk Parameters. NYU Stern Working Paper.
            - Damodaran computes its industry averages from the financial statements and prices of all listed companies
              (about 6,000 in the United States and 48,000 globally) at the start of each year, and publishes them every
              January. The figures are therefore a snapshot at the start of the current year and do not change during it.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        cost_of_capital = discovery.get_industry_statistics(
            dataset="cost_of_capital", region="Europe"
        )

        cost_of_capital.loc[
            ["Semiconductor", "Software (System & Application)", "Utility (General)", "Total Market"],
            ["Beta", "Cost of Equity", "After-tax Cost of Debt", "D/(D+E)", "Cost of Capital"],
        ].round(4)
        ```

        Which returns:

        | Industry                        |   Beta |   Cost of Equity |   After-tax Cost of Debt |   D/(D+E) |   Cost of Capital |
        |:--------------------------------|-------:|-----------------:|-------------------------:|----------:|------------------:|
        | Semiconductor                   | 1.3221 |           0.1092 |                   0.0427 |    0.1635 |            0.0983 |
        | Software (System & Application) | 0.9573 |           0.0899 |                   0.0427 |    0.0632 |            0.087  |
        | Utility (General)               | 0.6367 |           0.0731 |                   0.0386 |    0.4786 |            0.0565 |
        | Total Market                    | 0.9101 |           0.0875 |                   0.0411 |    0.4031 |            0.0688 |
        """
        return damodaran_model.get_industry_statistics(dataset=dataset, region=region)

    def get_mergers_acquisitions_latest(
        self,
        limit: int = 100,
        page: int = 0,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the most recent mergers and acquisitions deal announcements, including the acquirer and target companies
        and a link to the underlying SEC filing.

        A merger or an acquisition is a deal in which one company takes over another, or two companies combine.
        Financial Modeling Prep lists the most recently announced deals with the acquirer, the target and a link to the
        underlying SEC filing.

        A row is a filing about a deal, indexed by the acquirer's Symbol and listed in symbol order rather than by date,
        so sort by Transaction Date for timing. One deal can appear on several rows, one for each listed security of the
        acquirer (the IPXG rows of the example), and the first row of the example names the same company as acquirer and
        target, so check the names before counting deals.

        Also known as: M&A announcements, deal announcements.

        Data source:
        - FinancialModelingPrep, Latest Mergers & Acquisitions (mergers-acquisitions-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/latest-mergers-acquisitions

        Args:
            limit (int, optional): The number of results to return. Defaults to 100.
            page (int, optional): The page number to retrieve. Defaults to 0.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest mergers and acquisitions.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        mergers_acquisitions = discovery.get_mergers_acquisitions_latest(limit=5)

        mergers_acquisitions[["Company Name", "Targeted Company Name", "Transaction Date"]]
        ```

        Which returns:

        | Symbol   | Company Name                            | Targeted Company Name      | Transaction Date   |
        |:---------|:----------------------------------------|:---------------------------|:-------------------|
        | ADT      | Star Equity Holdings, Inc.              | Star Equity Holdings, Inc. | 2026-10-19         |
        | IPXG     | Inflection Point Acquisition Corp. VII* | Intuitive Machines, Inc.   | 2026-10-08         |
        | IPXG     | Inflection Point Acquisition Corp. VII* | Intuitive Machines, Inc.   | 2026-10-08         |
        | IPXGU    | Inflection Point Acquisition Corp. VII  | Intuitive Machines, Inc.   | 2026-10-08         |
        | IPXGW    | Inflection Point Acquisition Corp. VII  | Intuitive Machines, Inc.   | 2026-10-08         |
        """
        _validate_arguments(limit=limit, page=page)

        mergers_acquisitions = discovery_model.get_mergers_acquisitions_latest(
            api_key=self._api_key,
            limit=limit,
            page=page,
            user_subscription=self._fmp_plan,
        )

        return mergers_acquisitions

    def get_earnings_calendar(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        min_market_cap: float | None = None,
        country: str | None = None,
        exchange: str | None = None,
        primary_only: bool = False,
        sort_by: str = "date",
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the earnings releases of all companies in a date range, reported and expected.

        The earnings calendar of Financial Modeling Prep holds the earnings releases of all companies in a date range: the
        reported and estimated earnings per share (EPS) and revenue, with the company name, the exchange of the listing
        and the company's market capitalisation in US dollars. Companies release their earnings every quarter, and
        analysts estimate the EPS and revenue beforehand. Upcoming releases only have the estimates, so the calendar also
        shows which companies report in the coming days.

        A week holds thousands of releases, most of them of small companies, and every listing of a company appears
        (Cisco in New York, Frankfurt and Hong Kong). The largest reporters stand out once only the primary listing of
        each company (its most traded one) is kept and the releases are sorted by market cap, or once a minimum market
        cap is set.

        A release whose reported EPS is above the estimate beat the analysts' expectation, one below it missed, and one
        equal to it was in line, while an upcoming release has only the estimate, so the reported figure stays empty
        until the company reports. Compare EPS only within one listing, since the currency can differ between rows, and
        read the revenue the same way.

        Also known as: earnings release dates, earnings dates.

        Data source:
        - FinancialModelingPrep, Earnings Calendar (earnings-calendar):
          https://site.financialmodelingprep.com/developer/docs/stable/earnings-calendar
        - FinancialModelingPrep, Stock Batch Quote (batch-quote):
          https://site.financialmodelingprep.com/developer/docs/stable/batch-quote

        Args:
            start_date (str, optional): The start date to filter data with. Defaults to None,
                which uses today, or seven days before the end date when only that is given.
            end_date (str, optional): The end date to filter data with. Defaults to None,
                which uses seven days after the start date.
            min_market_cap (float, optional): The minimum market cap in US dollars, such as
                10e9 for ten billion. Releases without a market cap are left out. Defaults to
                None.
            country (str, optional): The country of the company, as a two-letter code ("DE")
                or a name ("Germany"). It is looked up with the company screener, which returns
                at most 10,000 listings, largest first, so for the United States without a
                min_market_cap the smallest companies can be missing. Defaults to None.
            exchange (str, optional): The exchange code of the listing, such as "NASDAQ" or
                "XETRA". Defaults to None.
            primary_only (bool, optional): Whether to keep only the primary listing (the most
                traded one) of each company. Defaults to False.
            sort_by (str, optional): The order of the releases. Options are: "date" (by date and symbol),
                "market_cap" (the largest companies first). Defaults to "date".
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the earnings releases.

        Notes:
            - The listings of a company can show a release on different days (Berkshire Hathaway's in Frankfurt two
              days after New York), so the primary listing is chosen from the releases of the week before and after
              the range as well.
            - Every listing of a company has the market cap of its primary listing, since the one reported for a
              depositary receipt or a secondary listing is often far off.
            - The country filter uses the country of the company, so it also keeps a company's listings abroad.
            - The source returns at most 4,000 releases per request, so a range that holds more is retrieved in parts,
              one request each; a long range takes many.
            - The EPS and revenue figures are in the currency the source reports them in for each listing, which is the
              reporting currency for some listings and the trading currency for others (Richemont's estimated revenue is
              in euros in Zurich and in US dollars for its depositary receipt), so they are not converted or used for
              ranking.
            - `Toolkit.get_earnings_calendar` is the counterpart for the tickers of a Toolkit instance, over their full
              history.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        earnings_calendar = discovery.get_earnings_calendar(
            start_date="2026-11-09", end_date="2026-11-13", primary_only=True, sort_by="market_cap"
        )

        earnings_calendar[["Date", "Name", "Exchange Code", "Market Cap (USD)", "Estimated EPS"]].head()
        ```

        Which returns:

        | Symbol   | Date                | Name                                 | Exchange Code   |   Market Cap (USD) |   Estimated EPS |
        |:---------|:--------------------|:-------------------------------------|:----------------|-------------------:|----------------:|
        | CSCO     | 2026-11-12 00:00:00 | Cisco Systems, Inc.                  | NASDAQ          |        3.72123e+11 |            1.33 |
        | AMAT     | 2026-11-12 00:00:00 | Applied Materials, Inc.              | NASDAQ          |        2.77958e+11 |            4.06 |
        | 8306.T   | 2026-11-13 00:00:00 | Mitsubishi UFJ Financial Group, Inc. | JPX             |        2.33997e+11 |           67.1  |
        | SIE.DE   | 2026-11-12 00:00:00 | Siemens AG                           | XETRA           |        2.28231e+11 |            2.82 |
        | ALV.DE   | 2026-11-12 00:00:00 | Allianz SE                           | XETRA           |        1.95238e+11 |            8.89 |
        """
        _validate_arguments(start_date=start_date, end_date=end_date)

        earnings_calendar = discovery_model.get_earnings_calendar(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            min_market_cap=min_market_cap,
            country=country,
            exchange=exchange,
            primary_only=primary_only,
            sort_by=sort_by,
            user_subscription=self._fmp_plan,
        )

        return earnings_calendar

    def get_sec_filings_8k(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 100,
        page: int = 0,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the most recent 8-K filings with the SEC, the announcements of material company events.

        An 8-K is the report a company files with the SEC to announce a material event between its periodic reports,
        such as results, an acquisition, a change of management or a new financing. That makes the stream of 8-K
        filings an early signal of company news. Financial Modeling Prep lists the most recent filings across all
        companies.

        A filing reports a material event, and the list follows the provider's order, which is not by date, so sort by
        Accepted Date for timing. A filing can repeat under several symbols, as MOBXW and CLAYU do in the example, so a
        company's related securities can share one filing. Has Financials is a flag from the provider and not a reading
        of the filing, so open the Final Link before relying on any figures in it.

        Also known as: 8-K filings, current reports.

        Data source:
        - FinancialModelingPrep, Latest 8-K SEC Filings (sec-filings-8k):
          https://site.financialmodelingprep.com/developer/docs/stable/8k-latest

        Args:
            start_date (str, optional): The start date to filter data with. Defaults to None,
                which uses the date 30 days ago.
            end_date (str, optional): The end date to filter data with. Defaults to None, which
                uses today.
            limit (int, optional): The number of results to return. Defaults to 100.
            page (int, optional): The page number to retrieve. Defaults to 0.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest 8-K filings.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        filings = discovery.get_sec_filings_8k(start_date="2026-10-01", end_date="2026-10-02", limit=5)

        filings[["Accepted Date", "Has Financials", "Final Link"]]
        ```

        Which returns:

        | Symbol   | Accepted Date       | Has Financials   | Final Link                                                                           |
        |:---------|:--------------------|:-----------------|:-------------------------------------------------------------------------------------|
        | EQBK     | 2026-10-02 21:50:55 | True             | https://www.sec.gov/Archives/edgar/data/1227500/000119312526412873/d16704dex991.htm  |
        | VST      | 2026-10-02 20:12:47 | False            | https://www.sec.gov/Archives/edgar/data/1692819/000114036126038468/ef20083016_8k.htm |
        | CODX     | 2026-10-02 19:38:44 | False            | https://www.sec.gov/Archives/edgar/data/1692415/000149315226045652/form8-k.htm       |
        | MOBXW    | 2026-10-02 19:20:24 | False            | https://www.sec.gov/Archives/edgar/data/1855467/000149315226045639/form8-k.htm       |
        | CLAYU    | 2026-10-02 19:20:24 | False            | https://www.sec.gov/Archives/edgar/data/1855467/000149315226045639/form8-k.htm       |
        """
        _validate_arguments(
            start_date=start_date, end_date=end_date, limit=limit, page=page
        )

        filings = discovery_model.get_sec_filings_8k(
            api_key=self._api_key,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            page=page,
            user_subscription=self._fmp_plan,
        )

        return filings

    def get_insider_trading_latest(
        self,
        date: str | None = None,
        limit: int = 100,
        page: int = 0,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the most recent trades by company insiders, as reported in their Form 4 filings.

        Company insiders (officers, directors and shareholders owning more than 10%) report their trades in the
        company's shares to the SEC on Form 4. Financial Modeling Prep lists the most recent of these trades across
        all companies: who traded, the type of transaction, the number of shares and the price. Purchases by
        insiders have been followed by higher returns (Lakonishok and Lee, 2001), so clusters of buying in particular
        can be worth a closer look.

        A row is one reported transaction by one insider, so a run of sales by one person is several rows and a cluster
        is a count of rows, not of people, as the NTRA rows of one seller show in the example. Transaction Type codes
        the trade (P-Purchase, S-Sale), the list is not re-sorted here, and it does not say why the insider traded, so a
        row is a filing and not a verdict on the price.

        Also known as: insider trades, insider transactions, Form 4 filings.

        For more information, see the following paper:

        - Lakonishok, J. and Lee, I. (2001). "Are Insider Trades Informative?" The Review of Financial Studies, 14(1),
          79-111.

        Data source:
        - FinancialModelingPrep, Latest Insider Trading (insider-trading/latest):
          https://site.financialmodelingprep.com/developer/docs/stable/latest-insider-trade

        Args:
            date (str, optional): Only return the trades filed on this date. Defaults to None,
                which returns the most recent trades.
            limit (int, optional): The number of results to return. Defaults to 100.
            page (int, optional): The page number to retrieve. Defaults to 0.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: A dataframe with the latest insider trades.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        insider_trading = discovery.get_insider_trading_latest(limit=5)

        insider_trading[["Reporting Name", "Transaction Type", "Securities Transacted", "Price"]]
        ```

        Which returns:

        | Symbol   | Reporting Name   | Transaction Type   |   Securities Transacted |    Price |
        |:---------|:-----------------|:-------------------|------------------------:|---------:|
        | BPRE     | Ruddy Jordan B.  | P-Purchase         |                    2040 |  12.2484 |
        | NTRA     | Sheena Jonathan  | S-Sale             |                     200 | 406.5    |
        | NTRA     | Sheena Jonathan  | S-Sale             |                     962 | 408.258  |
        | NTRA     | Sheena Jonathan  | S-Sale             |                     627 | 409.893  |
        | NTRA     | Sheena Jonathan  | S-Sale             |                     605 | 411.317  |
        """
        _validate_arguments(date=date, limit=limit, page=page)

        insider_trading = discovery_model.get_insider_trading_latest(
            api_key=self._api_key,
            date=date,
            limit=limit,
            page=page,
            user_subscription=self._fmp_plan,
        )

        return insider_trading

    def get_congressional_trades_latest(
        self,
        chamber: str = "both",
        limit: int = 100,
        page: int = 0,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the most recent trades members of the United States Congress disclosed, across every company.

        Congressional trades are the trades that members of the Senate and the House of Representatives, their spouses
        and dependent children disclose under the STOCK Act of 2012: every trade over $1,000, within 45 days. Financial
        Modeling Prep collects the latest disclosures of either chamber: who traded which security, when, which way and
        for how much. The amount is disclosed as a range, such as $1,001 - $15,000. The trades of specific companies
        over a date range come from the Toolkit's congressional trades.

        A row is a disclosed trade by a member, a spouse or a dependent (Owner says which), and Amount is a range, so
        read Amount Low and Amount High and do not add the ranges up into a total traded. The Transaction Date comes
        before the Disclosure Date, often by weeks, and the list is sorted by disclosure, so an older trade can sit
        above a newer one; a blank Symbol, as in one row of the example, means no ticker was given for the asset.

        Also known as: recent congressional trading disclosures.

        Data source:
        - FinancialModelingPrep, Latest Senate Financial Disclosures (senate-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/senate-latest
        - FinancialModelingPrep, Latest House Financial Disclosures (house-latest):
          https://site.financialmodelingprep.com/developer/docs/stable/house-latest

        Args:
            chamber (str, optional): The chamber whose members' trades to get. Options are: "senate" (the Senate),
                "house" (the House of Representatives), "both" (the trades of both). Defaults to "both".
            limit (int, optional): The number of trades to return per chamber. Defaults to 100.
            page (int, optional): The page number to retrieve. Defaults to 0.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The latest trades indexed by symbol, the latest disclosures first, with the Transaction
            Date, Disclosure Date, Chamber, the member's Name and District, the Owner, Asset Description and Asset
            Type, the Type of trade, the Amount as disclosed with its lower (Amount Low) and upper (Amount High)
            bound in US dollars, and the Link to the disclosure.

        Notes:
            - Amount Low and Amount High give the disclosed range as numbers.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        trades = discovery.get_congressional_trades_latest(limit=5)

        trades[["Transaction Date", "Chamber", "Name", "Type", "Amount"]]
        ```

        Which returns:

        | Symbol   | Transaction Date    | Chamber   | Name                 | Type           | Amount              |
        |:---------|:--------------------|:----------|:---------------------|:---------------|:--------------------|
        | HD       | 2026-11-24 00:00:00 | House     | David Taylor         | Sale           | $1,001 - $15,000    |
        | LRCX     | 2026-11-24 00:00:00 | House     | David Taylor         | Purchase       | $1,001 - $15,000    |
        | PG       | 2026-11-24 00:00:00 | House     | David Taylor         | Sale           | $1,001 - $15,000    |
        | FWONK    | 2026-11-09 00:00:00 | Senate    | John W. Hickenlooper | Sale (Partial) | $100,001 - $250,000 |
        | SIRI     | 2026-11-04 00:00:00 | Senate    | John W. Hickenlooper | Sale (Partial) | $50,001 - $100,000  |
        | SIRI     | 2026-10-29 00:00:00 | Senate    | John W. Hickenlooper | Sale (Full)    | $100,001 - $250,000 |
        |          | 2026-11-04 00:00:00 | House     | Suzan K. DelBene     | Purchase       | $15,001 - $50,000   |
        | NVDA     | 2026-11-07 00:00:00 | Senate    | Rand Paul            | Purchase       | $1,001 - $15,000    |
        | NVDA     | 2026-11-05 00:00:00 | Senate    | Rand Paul            | Purchase       | $1,001 - $15,000    |
        | ABT      | 2026-09-08 00:00:00 | House     | Harriet Hageman      | Purchase       | $1,001 - $15,000    |
        """
        check_congress_chamber(chamber)
        _validate_arguments(limit=limit, page=page)

        return discovery_model.get_congressional_trades_latest(
            api_key=self._api_key,
            chamber=chamber,
            limit=limit,
            page=page,
            user_subscription=self._fmp_plan,
        )

    def get_exchange_market_hours(
        self,
        exchange: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the regular trading hours of the stock exchanges of the world and whether each is open right now.

        The market hours of a stock exchange are the set hours, in its own time zone, during which it trades. Financial
        Modeling Prep lists the regular opening and closing hours of the exchanges of the world and whether each is open
        right now. The hours are local times with their offset to UTC (such as 09:30 AM -05:00 for New York in winter),
        so the sessions of exchanges in different time zones can be compared, for example to see when Europe and the
        United States trade at the same time. The exchange holidays give the holidays and shortened days of an
        exchange.

        A row is an exchange's regular session with its local hours and UTC offset, and Is Market Open is a reading of
        the moment the list was fetched (cached for a minute), not a schedule. The hours leave out pre-market and after-
        hours trading, so a False does not mean nothing can trade, and the offset written in each hour is the one in
        force when it was fetched, so convert with it rather than with a fixed number of hours.

        Also known as: trading hours, market hours, exchange sessions.

        Data source:
        - FinancialModelingPrep, Global Exchange Market Hours (exchange-market-hours):
          https://site.financialmodelingprep.com/developer/docs/stable/exchange-market-hours
        - FinancialModelingPrep, All Exchange Market Hours (all-exchange-market-hours):
          https://site.financialmodelingprep.com/developer/docs/stable/all-exchange-market-hours

        Args:
            exchange (str | None, optional): The exchange, such as "NASDAQ", "NYSE", "LSE" or "XETRA". Defaults to
                None, which returns every exchange.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Name, Opening Hour and Closing Hour (local, with the UTC offset), Timezone and whether
            the market Is Market Open now, indexed by exchange.

        Notes:
            The hours are the regular session; pre-market and after-hours trading are not included. Whether a
            market is open is kept for a minute in the cache.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        discovery.get_exchange_market_hours()[["Name", "Opening Hour", "Closing Hour", "Is Market Open"]].head()
        ```

        Which returns:

        | Exchange   | Name                           | Opening Hour    | Closing Hour    | Is Market Open   |
        |:-----------|:-------------------------------|:----------------|:----------------|:-----------------|
        | AMEX       | New York Stock Exchange Arca   | 09:30 AM -05:00 | 04:00 PM -05:00 | False            |
        | AMS        | Euronext Amsterdam             | 09:00 AM +01:00 | 05:30 PM +01:00 | False            |
        | AQS        | Aquis Stock Exchange           | 08:00 AM +00:00 | 04:30 PM +00:00 | False            |
        | ASE        | American Stock Exchange        | 09:30 AM -05:00 | 04:00 PM -05:00 | False            |
        | ASX        | Australian Securities Exchange | 10:00 AM +11:00 | 04:00 PM +11:00 | True             |
        """
        if exchange is not None and (
            not isinstance(exchange, str) or not exchange.strip()
        ):
            raise InvalidArgumentError(
                f"Please pass an exchange such as 'NASDAQ' or 'LSE', or None for every exchange, not {exchange!r}."
            )

        return discovery_model.get_exchange_market_hours(
            api_key=self._api_key,
            exchange=exchange.strip().upper() if exchange else None,
            user_subscription=self._fmp_plan,
        )

    def get_exchange_holidays(
        self,
        exchange: str = "NYSE",
        start_date: str | None = None,
        end_date: str | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the holidays of a stock exchange: the days it is closed and the days it opens late or closes early.

        Exchanges close on some days and shorten others. A closed day has no trading at all, while a shortened day
        (such as the day after Thanksgiving on the New York exchanges, which close at 13:00) has an adjusted opening
        or closing time. Financial Modeling Prep lists both for each exchange. Knowing them matters for anything that
        counts trading days, such as settlement dates, option expiries and the number of days in a return series.

        A row marks a day the exchange is closed or shortened, so a row with Is Closed set to False is a trading day
        with an Adjusted Close Time and not a holiday. The list is the exchange's calendar and not a record of trading,
        so count trading days as the weekdays not marked closed, and treat a date that is missing as unconfirmed, since
        the list holds only the dates the provider returns.

        Also known as: market holidays, trading holidays, exchange calendar.

        Data source:
        - FinancialModelingPrep, Holidays By Exchange (holidays-by-exchange):
          https://site.financialmodelingprep.com/developer/docs/stable/holidays-by-exchange

        Args:
            exchange (str, optional): The exchange, such as "NYSE", "NASDAQ", "LSE" or "XETRA". Defaults to "NYSE".
            start_date (str | None, optional): The first date, written as YYYY-MM-DD. Defaults to None, which is
                today.
            end_date (str | None, optional): The last date, written as YYYY-MM-DD. Defaults to None, which is a year
                after the start date.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The holidays indexed by date, with the Exchange, the Name of the holiday, whether the
            exchange Is Closed, and the Adjusted Open Time and Adjusted Close Time (local) of a shortened day.

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        holidays = discovery.get_exchange_holidays(exchange="NYSE", start_date="2026-01-01", end_date="2026-12-31")

        holidays[["Name", "Is Closed", "Adjusted Close Time"]]
        ```

        Which returns:

        | Date                | Name                                 | Is Closed   | Adjusted Close Time   |
        |:--------------------|:-------------------------------------|:------------|:----------------------|
        | 2026-01-19 00:00:00 | Martin Luther King, Jr. Day          | True        |                       |
        | 2026-02-16 00:00:00 | Washington's Birthday                | True        |                       |
        | 2026-04-03 00:00:00 | Good Friday                          | True        |                       |
        | 2026-05-25 00:00:00 | Memorial Day                         | True        |                       |
        | 2026-06-19 00:00:00 | Juneteenth                           | True        |                       |
        | 2026-07-03 00:00:00 | Independence Day                     | True        |                       |
        | 2026-09-07 00:00:00 | Labor Day                            | True        |                       |
        | 2026-11-26 00:00:00 | Thanksgiving Day                     | True        |                       |
        | 2026-11-27 00:00:00 | Day after Thanksgiving (early close) | False       | 13:00                 |
        | 2026-12-24 00:00:00 | Christmas Eve (early close)          | False       | 13:00                 |
        | 2026-12-25 00:00:00 | Christmas                            | True        |                       |
        """
        if not isinstance(exchange, str) or not exchange.strip():
            raise InvalidArgumentError(
                f"Please pass an exchange such as 'NYSE' or 'LSE', not {exchange!r}."
            )
        _validate_arguments(start_date=start_date, end_date=end_date)

        return discovery_model.get_exchange_holidays(
            api_key=self._api_key,
            exchange=exchange.strip().upper(),
            start_date=start_date,
            end_date=end_date,
            user_subscription=self._fmp_plan,
        )

    def get_esg_benchmark(
        self,
        year: int | None = None,
        show_columns: str | list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Get the average Environmental, Social, Governance and ESG scores of each sector, the benchmark to compare a
        company's ESG scores with.

        ESG scores rate a company on environmental, social and governance matters, and they differ widely between
        sectors: the environmental and social risks of an oil producer are not those of a software company.
        Financial Modeling Prep therefore publishes the average Environmental, Social, Governance and ESG scores of
        each sector.

        A company's scores (the Toolkit's ESG scores) read best against the average of its own sector, as its ESG
        rating's industry rank does.

        Also known as: ESG sector averages, ESG industry benchmark.

        Data source:
        - FinancialModelingPrep, ESG Benchmark Comparison (esg-benchmark):
          https://site.financialmodelingprep.com/developer/docs/stable/esg-benchmark

        Args:
            year (int | None, optional): The fiscal year, such as 2024. Defaults to None, which returns every year.
            show_columns (str | list[str] | None): The columns to keep, a name or a list of names, matched
                on every column level, or the rows when no column has those names (such as the line
                items of a financial statement). Names that do not exist are logged, and when none
                exist the result is returned in full. Defaults to None, which keeps every column.

        Returns:
            pd.DataFrame: The Period of the averages and the average Environmental Score, Social Score, Governance
            Score and ESG Score (0 to 100), indexed by fiscal year and sector.

        Notes:
            The sectors are Financial Modeling Prep's ESG sectors, which are finer than the sectors of the company
            profiles (such as "LUXURY GOODS").

        As an example:

        ```python
        from financetoolkit import Discovery

        discovery = Discovery(api_key="FINANCIAL_MODELING_PREP_KEY")

        discovery.get_esg_benchmark(year=2024)[["Period", "ESG Score"]].head()
        ```

        Which returns:

        |      |                      | Period   |   ESG Score |
        |:-----|:---------------------|:---------|------------:|
        | 2024 | ADVERTISING AGENCIES | Q1       |       66.31 |
        | 2024 | ADVERTISING AGENCIES | Q3       |       67.02 |
        | 2024 | ADVERTISING AGENCIES | FY       |       63.89 |
        | 2024 | ADVERTISING AGENCIES | Q2       |       65.86 |
        | 2024 | AEROSPACE & DEFENSE  | Q3       |       65.74 |
        """
        if year is not None and (
            isinstance(year, bool) or not isinstance(year, numbers.Integral)
        ):
            raise InvalidArgumentError(
                f"The year must be a whole number such as 2024, or None for every year, not {year!r}."
            )

        return discovery_model.get_esg_benchmark(
            api_key=self._api_key, year=year, user_subscription=self._fmp_plan
        )
