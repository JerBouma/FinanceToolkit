"""Discovery Model"""

__docformat__ = "google"

import re
from urllib.parse import parse_qs, quote, urlparse

import numpy as np
import pandas as pd

from financetoolkit import currencies_model, helpers
from financetoolkit.cache import policy_model
from financetoolkit.cache.cache_controller import get_active_cache
from financetoolkit.cache.request_model import redact_credentials
from financetoolkit.economics.helpers import COUNTRY_CODES
from financetoolkit.fmp_model import (
    CONGRESS_CHAMBERS,
    check_congress_chamber,
    format_congressional_trades,
    get_financial_data,
    to_financial_modeling_prep_symbols,
)
from financetoolkit.utilities import error_model, logger_model
from financetoolkit.utilities.statistics_model import normalize_country_name

logger = logger_model.get_logger()

# The sectors the Financial Modeling Prep sector endpoints classify companies into.
FMP_SECTORS = [
    "Basic Materials",
    "Communication Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Energy",
    "Financial Services",
    "Healthcare",
    "Industrials",
    "Real Estate",
    "Technology",
    "Utilities",
]

# The most companies the shares float endpoint returns per page, and the most pages
# requested (about 90,000 companies take 18).
SHARES_FLOAT_PAGE_SIZE = 5000
SHARES_FLOAT_MAX_PAGES = 50


def get_cached_financial_data(
    url: str,
    user_subscription: str = "Free",
    sleep_timer: bool = True,
    dataset: str = "discovery",
) -> pd.DataFrame:
    """
    Retrieve a discovery endpoint, serving it from the cache when it is still fresh.

    The discovery endpoints return listings, screeners, calendars and news rather
    than data for a specific company, so there is no ticker to split them by and no
    date range to extend: the whole response is the unit. The request URL, with its
    credentials stripped, is what identifies it.

    Args:
        url (str): The full request URL, including the API key.
        user_subscription (str): The subscription type of the user. Defaults to "Free".
        sleep_timer (bool): Whether to wait and retry when the rate limit is reached.
        dataset (str): The dataset the response is cached under, whose cache policy sets
            how long it stays fresh. Defaults to "discovery".

    Returns:
        pd.DataFrame: The endpoint's response, either freshly retrieved or cached, and an
        empty DataFrame (with the reason logged) when the request failed.
    """
    cache = get_active_cache()
    # Identified by the URL as it is requested, with its symbols encoded, so a symbol such as
    # M&M.NS is never served an answer stored under the unencoded URL, which asks for M.
    entity = redact_credentials(to_financial_modeling_prep_symbols(url))

    if cache is not None:
        cached_response = cache.get(
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset=dataset,
            entity=entity,
        )

        if cached_response is not None:
            return cached_response

    failures_before = error_model.get_request_failures()
    response = get_financial_data(
        url=url, sleep_timer=sleep_timer, user_subscription=user_subscription
    )

    # An empty frame is a genuine result unless the request failed (a rate limit or a
    # plan restriction), in which case it is asked again next time.
    if (
        cache is not None
        and isinstance(response, pd.DataFrame)
        and (
            not response.empty
            or (
                error_model.get_request_failures() == failures_before
                and not error_model.is_error_response(response)
            )
        )
    ):
        cache.set(
            source=policy_model.FINANCIAL_MODELING_PREP,
            dataset=dataset,
            entity=entity,
            data=response,
        )

    if error_model.is_error_response(response):
        # The error frame names why there is no answer; it is logged here and an empty
        # frame returned, so the error's name never reaches a result as a column. A failed
        # request (a server error, an answer other than JSON, a timeout) and a refused key were
        # logged where they failed, so they are not logged twice.
        reason = str(response.columns[0])
        if reason not in ("REQUEST FAILED", "INVALID API KEY"):
            # No data for a query is an answer, not a failure.
            log = logger.warning if reason == "NO DATA" else logger.error
            message = ERROR_RESPONSE_MESSAGES.get(
                reason, "Could not reach Financial Modeling Prep for %s."
            )
            if required_plan := response.attrs.get("plan"):
                needed = (
                    "a paid plan"
                    if required_plan == "paid"
                    else f"the {required_plan} plan or higher"
                )
                subject = (
                    "%s reaches back further than the Free plan of Financial Modeling Prep includes"
                    if response.attrs.get("history")
                    else "%s is not included in the Free plan of Financial Modeling Prep"
                )
                message = f"{subject}; {needed} includes it. {_UPGRADE}"
            log(message, _describe_request(url))
        return pd.DataFrame()

    return response


def _describe_request(url: str) -> str:
    """
    Names a request for a log message by its endpoint and, where it asks for some, its
    symbols, such as "historical-price-eod/light (^MOVE)" rather than the last part of the
    path ("light"), which does not say what was asked for.

    Args:
        url (str): The request URL.

    Returns:
        str: The endpoint path after /stable/, with the symbols asked for in brackets.
    """
    parsed = urlparse(url)
    endpoint = parsed.path.split("/stable/", 1)[-1].strip("/")
    parameters = parse_qs(parsed.query)
    symbols = parameters.get("symbol") or parameters.get("symbols")

    return f"{endpoint} ({symbols[0]})" if symbols else endpoint


# Why a discovery endpoint has no answer, per error frame of get_financial_data; any
# other (a failed connection) is reported as the source being unreachable.
_UPGRADE = (
    "Consider upgrading your plan; you can get 15%% off with "
    "https://www.jeroenbouma.com/fmp, which also supports the project."
)
ERROR_RESPONSE_MESSAGES = {
    "LIMIT REACH": "The rate limit of Financial Modeling Prep was reached for %s. "
    "Please try again later. " + _UPGRADE,
    "BANDWIDTH LIMIT REACH": "The bandwidth limit of Financial Modeling Prep was reached "
    "for %s. " + _UPGRADE,
    "PREMIUM QUERY PARAMETER": "%s uses a query parameter that is not available in your "
    "plan of Financial Modeling Prep. " + _UPGRADE,
    "EXCLUSIVE ENDPOINT": "%s is an endpoint of Financial Modeling Prep that is not "
    "available in your plan. " + _UPGRADE,
    "SPECIAL ENDPOINT": "%s is an endpoint of Financial Modeling Prep that is not "
    "available in your plan. " + _UPGRADE,
    "NOT AVAILABLE": "%s is an endpoint of Financial Modeling Prep that is not available "
    "in your plan. " + _UPGRADE,
    "US STOCKS ONLY": "%s covers US stocks only in your plan of Financial Modeling Prep. "
    + _UPGRADE,
    "NO DATA": "Financial Modeling Prep has no data for %s with these arguments.",
}


# The parameter each search of Financial Modeling Prep takes the query as.
SEARCH_PARAMETERS = {
    "name": "query",
    "symbol": "query",
    "cik": "cik",
    "cusip": "cusip",
    "isin": "isin",
}


def get_instruments(
    api_key: str,
    query: str,
    search_method: str = "name",
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get a list of instruments based on a query.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        query (str): The query to search for.
        search_method (str, optional): What the query is. Options are: "name" (the name), "symbol" (the
            ticker symbol), "cik" (the SEC CIK number), "cusip" (the CUSIP), "isin" (the ISIN). Defaults to "name".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of instruments.
    """
    error_model.check_option("search_method", search_method, tuple(SEARCH_PARAMETERS))

    # The identifier searches take the identifier as their own parameter: given `query`,
    # FinancialModelingPrep ignores it and answers with Apple for every ISIN or CUSIP.
    url = (
        f"https://financialmodelingprep.com/stable/search-{search_method}"
        f"?{SEARCH_PARAMETERS[search_method]}={quote(str(query), safe='')}&apikey={api_key}"
    )

    instruments_query = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    error_model.check_for_error_messages(
        {"SEARCH_INSTRUMENTS": instruments_query}, user_subscription=user_subscription
    )

    if not instruments_query.empty:
        instruments_query = instruments_query.rename(
            columns={
                "symbol": "Symbol",
                "name": "Name",
                "companyName": "Name",
                "currency": "Currency",
                "exchangeFullName": "Exchange",
                "exchange": "Exchange Code",
                "cusip": "CUSIP",
                "cik": "CIK",
                "isin": "ISIN",
                "marketCap": "Market Cap",
            }
        )

        instruments_query = instruments_query.set_index("Symbol")

        if search_method in ("isin", "cusip"):
            instruments_query = _rank_listings_by_volume(
                instruments_query, api_key, user_subscription
            )

    return instruments_query


def _rank_listings_by_volume(
    listings: pd.DataFrame, api_key: str, user_subscription: str
) -> pd.DataFrame:
    """
    Puts the primary listing of an ISIN or CUSIP first. The search ranks the listings by
    their market capitalisation in their own currency, so a listing in Mexican pesos came
    before the one in US dollars; trading volume counts shares on every exchange alike,
    and the primary listing trades by far the most.

    Args:
        listings (pd.DataFrame): The listings, indexed by symbol.
        api_key (str): The API key from Financial Modeling Prep.
        user_subscription (str): The user subscription level.

    Returns:
        pd.DataFrame: The listings with their exchange and volume, most traded first.
    """
    quotes = get_cached_financial_data(
        url=(
            "https://financialmodelingprep.com/stable/batch-quote"
            f"?symbols={','.join(listings.index)}&apikey={api_key}"
        ),
        user_subscription=user_subscription,
    )

    if quotes.empty or not {"symbol", "volume"}.issubset(quotes.columns):
        return listings

    quotes = quotes.drop_duplicates("symbol").set_index("symbol")

    if "exchange" in quotes.columns and "Exchange Code" not in listings.columns:
        listings["Exchange Code"] = quotes["exchange"].reindex(listings.index)

    listings["Volume"] = quotes["volume"].reindex(listings.index)

    return listings.sort_values("Volume", ascending=False, na_position="last")


# The abbreviations in the names of preferred shares and hybrid securities, such as "Aegon
# N.V. PRP CP SEC 6.375", case-sensitive so that a company such as Preferred Bank is not.
HYBRID_SECURITY_PATTERN = re.compile(
    r"\b(?:PRP|PERP|PFD|PRF|CAP SECS?|CP SECS?|FLTG RT|DEP SHS?|SUB NTS?)\b"  # codespell:ignore shs
    r"|\s\d+\.\d+%?$|\d+\.\d+%"
)

# The company screener returns at most this many results.
MAXIMUM_SCREENER_LIMIT = 10000

# The share of the US dollar lower market cap bound sent to the screener, low enough that
# a listing in a currency worth up to four dollars (the Kuwaiti dinar, the strongest, is worth
# about 3.3; the Bahraini and Omani rials about 2.6) is not left out before converting.
MARKET_CAP_BOUND_MARGIN = 0.25

# The factor the upper market cap bound in a known currency is widened by, for the exchange
# rate moving between the quote it is converted with and the screener's market caps.
LOCAL_MARKET_CAP_BOUND_MARGIN = 0.5

# The currency of the exchanges of each country Financial Modeling Prep lists (UK, not GB).
# A helper column of the screener: whether a listing trades in the company's own country.
HOME_LISTING = "_home_listing"
# A helper column: the exchange rate from a listing's currency to the US dollar.
DOLLAR_RATE = "_dollar_rate"

# The exchanges whose lines trade in several currencies: London has lines in pence, dollars,
# euros and yen (Toyota's TYT.L), and FinancialModelingPrep gives the market cap and price of
# each line in its own currency, so the currency of the exchange's country does not apply.
LINE_CURRENCY_EXCHANGES = ("LSE",)
# The most lines on those exchanges whose currency is looked up in their profile, a request
# each. The largest market caps in their own currency go first, where a line in yen or won
# stands out, and the lines beyond them are taken to be in the currency of the exchange.
MAXIMUM_LINE_CURRENCY_LOOKUPS = 200

COUNTRY_CURRENCIES = {
    # The Americas.
    "US": "USD",
    "CA": "CAD",
    "MX": "MXN",
    "BR": "BRL",
    "AR": "ARS",
    "CL": "CLP",
    "CO": "COP",
    "PE": "PEN",
    "UY": "UYU",
    "VE": "VES",
    "CR": "CRC",
    "PA": "USD",
    "JM": "JMD",
    "TT": "TTD",
    "BM": "BMD",
    # Europe, with the euro area (Croatia since 2023, Bulgaria since 2026).
    "UK": "GBP",
    "GB": "GBP",
    "IE": "EUR",
    "NL": "EUR",
    "BE": "EUR",
    "LU": "EUR",
    "FR": "EUR",
    "DE": "EUR",
    "AT": "EUR",
    "IT": "EUR",
    "ES": "EUR",
    "PT": "EUR",
    "FI": "EUR",
    "GR": "EUR",
    "EE": "EUR",
    "LV": "EUR",
    "LT": "EUR",
    "SK": "EUR",
    "SI": "EUR",
    "HR": "EUR",
    "CY": "EUR",
    "MT": "EUR",
    "BG": "EUR",
    "CH": "CHF",
    "LI": "CHF",
    "SE": "SEK",
    "NO": "NOK",
    "DK": "DKK",
    "IS": "ISK",
    "PL": "PLN",
    "CZ": "CZK",
    "HU": "HUF",
    "RO": "RON",
    "RS": "RSD",
    "UA": "UAH",
    "TR": "TRY",
    "RU": "RUB",
    "KZ": "KZT",
    # The Middle East and Africa.
    "IL": "ILS",
    "SA": "SAR",
    "AE": "AED",
    "QA": "QAR",
    "KW": "KWD",
    "BH": "BHD",
    "OM": "OMR",
    "JO": "JOD",
    "EG": "EGP",
    "MA": "MAD",
    "TN": "TND",
    "NG": "NGN",
    "KE": "KES",
    "GH": "GHS",
    "ZA": "ZAR",
    "BW": "BWP",
    "NA": "NAD",
    "MU": "MUR",
    # Asia and the Pacific.
    "IN": "INR",
    "PK": "PKR",
    "LK": "LKR",
    "BD": "BDT",
    "CN": "CNY",
    "HK": "HKD",
    "TW": "TWD",
    "JP": "JPY",
    "KR": "KRW",
    "SG": "SGD",
    "MY": "MYR",
    "TH": "THB",
    "ID": "IDR",
    "PH": "PHP",
    "VN": "VND",
    "AU": "AUD",
    "NZ": "NZD",
}

# Exchanges that trade in another currency than their country's: the London International
# Order Book (IOB) lists depositary receipts in US dollars.
EXCHANGE_CURRENCIES = {"IOB": "USD"}


def _to_country_code(country: str | None) -> str | None:
    """
    The two-letter code the screener takes for a country written as a code or a name, such
    as "Netherlands", "netherlands" or "UK".

    Args:
        country (str | None): The country.

    Returns:
        str | None: The code, or the country as given when it is not known.
    """
    if country is None or len(country.strip()) == 2:  # noqa: PLR2004
        # The ISO code of the United Kingdom is GB, which is what the screener uses.
        code = country.strip().upper() if country else country
        return "GB" if code == "UK" else code

    name = normalize_country_name(country, COUNTRY_CODES.values())
    # The first code of a country wins: GB rather than UK for the United Kingdom.
    codes: dict[str, str] = {}
    for code, value in COUNTRY_CODES.items():
        codes.setdefault(value, code)

    return codes.get(str(name), country)


def get_stock_screener(
    api_key: str,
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
    user_subscription: str = "Free",
    primary_only: bool = False,
    truncation_advice: str = "Narrow the criteria or raise the limit to see the remainder.",
) -> pd.DataFrame:
    """
    Get a list of instruments based on the screening criteria provided.

    It defaults to all stocks.

    The market capitalisations of the listings are in their own currency, so they are
    converted to US dollars, which the market cap bounds and the ranking use: a listing
    in Canadian dollars does not rank above the same company's listing in euros.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        market_cap_higher (int, optional): The market cap higher than. Defaults to None.
        market_cap_lower (int, optional): The market cap lower than, in US dollars. It is sent to
            the screener when the currency of the listings is known (an exchange, or a country
            with primary_only) and otherwise applied to the largest companies the screener
            returns. Defaults to None.
        price_higher (float, optional): The price higher than, in the unit each listing is quoted
            in (pence for most listings in London). Defaults to None.
        price_lower (float, optional): The price lower than, in the unit each listing is quoted
            in. Defaults to None.
        beta_higher (float, optional): The beta higher than. Defaults to None.
        beta_lower (float, optional): The beta lower than. Defaults to None.
        volume_higher (int, optional): The volume higher than. Defaults to None.
        volume_lower (int, optional): The volume lower than. Defaults to None.
        dividend_higher (float, optional): The minimum last annual dividend per share, an amount
            in the unit the listing is quoted in (pence for most listings in London) rather than a
            yield. Defaults to None.
        dividend_lower (float, optional): The maximum last annual dividend per share, an amount
            in the unit the listing is quoted in rather than a yield. Defaults to None.
        sector (str, optional): The sector to restrict the screen to, e.g. "Energy".
        industry (str, optional): The industry to restrict the screen to, e.g. "Biotechnology".
        country (str, optional): The country to restrict the screen to, as a two-letter code
            ("NL") or a name ("Netherlands"). Defaults to None.
        exchange (str, optional): The exchange code to restrict the screen to, e.g. "NASDAQ".
        is_etf (bool, optional): True for ETFs only. Defaults to None, which screens stocks
            only (no ETFs or funds), as does False.
        limit (int, optional): The maximum number of results returned, the largest market caps
            first. Defaults to 1000, which is also the API's own default. When more listings
            match, a warning is logged.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        primary_only (bool, optional): Whether to keep only the home listing (on an exchange in
            the company's country, the most traded one among several) of each
            company, rather than every listing (e.g. ING in Amsterdam, New York, Toronto and
            Frankfurt). Defaults to False.
        truncation_advice (str, optional): What the warning logged when the screener returns
            its maximum number of results advises, so that a function screening on behalf of
            its caller can point to its own parameters instead of the limit. Defaults to
            "Narrow the criteria or raise the limit to see the remainder."

    Returns:
        pd.DataFrame: DataFrame of instruments matching the query, with the currency of each
            listing's market cap ("Currency"), the unit of its price and dividend ("Price
            Currency") and its market cap in US dollars, largest first. An empty DataFrame is returned when
            nothing matches.

    Notes:
        - Every bound is compared against None rather than truthiness, so a bound of exactly zero
          (a perfectly valid beta, dividend or volume floor) is sent to the API instead of dropped.
    """
    url = f"https://financialmodelingprep.com/stable/company-screener?apikey={api_key}"
    upper_bound = (
        _local_upper_market_cap_bound(
            market_cap_lower,
            exchange,
            country,
            primary_only,
            api_key,
            user_subscription,
        )
        if market_cap_lower is not None
        else None
    )
    # On an exchange with lines in several currencies, the screener ranks a line in yen
    # above every line in pounds, so more lines are asked for to rank them in dollars.
    widened = (
        market_cap_higher is not None
        or market_cap_lower is not None
        or primary_only
        or str(exchange).upper() in LINE_CURRENCY_EXCHANGES
    )
    # One listing per company needs room for the companies listed many times over (ASML
    # has six listings), whose foreign listings can also rank above the home one.
    requested_limit = (
        min(limit * (10 if primary_only else 4), MAXIMUM_SCREENER_LIMIT)
        if widened
        else limit
    )

    # The endpoint compares market caps in each listing's own currency, while the bounds
    # are in US dollars: the lower bound is widened for currencies worth more than a dollar
    # and the upper bound is applied after converting, so no listing is wrongly left out.
    # The upper bound is also sent when the currency of the listings is known (see
    # _local_upper_market_cap_bound), since the endpoint otherwise returns the largest
    # companies first and a small-cap screen would only see those. More results are asked
    # for, since the converted bounds then narrow them down.
    query_parameters = {
        "marketCapMoreThan": (
            int(market_cap_higher * MARKET_CAP_BOUND_MARGIN)
            if market_cap_higher is not None
            else None
        ),
        "marketCapLowerThan": upper_bound,
        "priceMoreThan": price_higher,
        "priceLowerThan": price_lower,
        "betaMoreThan": beta_higher,
        "betaLowerThan": beta_lower,
        "volumeMoreThan": volume_higher,
        "volumeLowerThan": volume_lower,
        "dividendMoreThan": dividend_higher,
        "dividendLowerThan": dividend_lower,
        "sector": sector,
        "industry": industry,
        "country": _to_country_code(country),
        "exchange": exchange,
        # Stocks unless ETFs are asked for: the endpoint otherwise mixes in ETFs and mutual
        # funds, which have no market capitalisation of their own.
        "isEtf": str(bool(is_etf)).lower(),
        "isFund": "false",
        "limit": requested_limit,
    }

    for parameter, value in query_parameters.items():
        if value is not None:
            url += f"&{parameter}={quote(str(value), safe='')}"

    stock_screener = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if stock_screener.empty:
        return stock_screener

    stock_screener = stock_screener.rename(
        columns={
            "symbol": "Symbol",
            "companyName": "Name",
            "marketCap": "Market Cap",
            "sector": "Sector",
            "industry": "Industry",
            "beta": "Beta",
            "price": "Price",
            "lastAnnualDividend": "Dividend",
            "volume": "Volume",
            "avgVolume": "Average Volume",
            "exchange": "Exchange",
            "exchangeShortName": "Exchange Code",
            "country": "Country",
            "currency": "Currency",
            "stockExchange": "Exchange",
        }
    )

    # These are internal flags of the endpoint rather than screening results, they are dropped defensively so that a new or removed flag does not raise.  # noqa: E501
    stock_screener = stock_screener.drop(
        columns=["isEtf", "isFund", "isActivelyTrading"], errors="ignore"
    )
    stock_screener = stock_screener.set_index("Symbol")
    truncated = len(stock_screener) >= requested_limit

    # A preferred share or hybrid security has no market capitalisation of its own, while
    # the screener reports one in the tens of billions for such a listing.
    if {"Name", "Market Cap"}.issubset(stock_screener.columns):
        hybrids = (
            stock_screener["Name"].astype(str).str.contains(HYBRID_SECURITY_PATTERN)
        )
        stock_screener.loc[hybrids, "Market Cap"] = np.nan

    stock_screener = _add_market_cap_in_dollars(
        stock_screener, api_key, user_subscription
    )
    dollar_market_cap = (
        "Market Cap (USD)"
        if "Market Cap (USD)" in stock_screener.columns
        else "Market Cap"
    )

    if market_cap_higher is not None:
        stock_screener = stock_screener[
            stock_screener[dollar_market_cap] >= market_cap_higher
        ]
    if market_cap_lower is not None:
        stock_screener = stock_screener[
            stock_screener[dollar_market_cap] <= market_cap_lower
        ]

    stock_screener = stock_screener.sort_values(
        dollar_market_cap, ascending=False, na_position="last"
    )

    if primary_only and "Name" in stock_screener.columns:
        # The primary listing of a company is the one in its own country, and among those
        # (or without one) the most traded; volume alone favours depositary receipts that
        # trade in fractions of a share, such as CEDEARs.
        order = [
            column
            for column in (HOME_LISTING, "Volume")
            if column in stock_screener.columns
        ]
        most_traded = (
            stock_screener.sort_values(order, ascending=False, kind="stable")
            if order
            else stock_screener
        )
        primary_listings = most_traded[~most_traded["Name"].duplicated()].index
        stock_screener = stock_screener[stock_screener.index.isin(primary_listings)]

    if len(stock_screener) > limit:
        logger.warning(
            "More than %s listings match the criteria, so only the largest %s are returned. "
            "Raise the limit or narrow the criteria to see the others.",
            limit,
            limit,
        )

    stock_screener = stock_screener.drop(
        columns=[HOME_LISTING, DOLLAR_RATE], errors="ignore"
    ).head(limit)

    if truncated:
        logger.warning(
            "The screener returned the maximum of %s results, so the list is truncated. %s",
            requested_limit,
            truncation_advice,
        )
        if market_cap_lower is not None and upper_bound is None:
            logger.warning(
                "The upper market cap bound is applied after retrieving the largest "
                "companies, so smaller companies below it can be missing. Restrict the "
                "screen to an exchange, or to a country with primary_only=True, to send the "
                "bound to the screener itself."
            )

    return stock_screener


def _local_upper_market_cap_bound(
    market_cap_lower: float,
    exchange: str | None,
    country: str | None,
    primary_only: bool,
    api_key: str,
    user_subscription: str,
) -> int | None:
    """
    The upper market cap bound in the currency of the listings, when that currency is known:
    the currency of the exchange, or of the country for its home listings (`primary_only`).
    Listings elsewhere can trade in any currency, and a bound in the wrong one would leave
    out companies that fit it, so no bound is returned then. The bound is widened by
    `LOCAL_MARKET_CAP_BOUND_MARGIN`, and the exact one is applied after converting.

    Args:
        market_cap_lower (float): The upper market cap bound in US dollars.
        exchange (str | None): The exchange the screen is restricted to.
        country (str | None): The country the screen is restricted to.
        primary_only (bool): Whether only the home listing of each company is kept.
        api_key (str): The API key from Financial Modeling Prep.
        user_subscription (str): The user subscription level.

    Returns:
        int | None: The bound in the listings' currency, or None when it is not known.
    """
    currency = None

    if exchange is not None and exchange.upper() in LINE_CURRENCY_EXCHANGES:
        # A bound in pounds would leave out a line in yen of a smaller company.
        return None
    if exchange is not None:
        exchanges = get_cached_financial_data(
            url=f"https://financialmodelingprep.com/stable/available-exchanges?apikey={api_key}",
            user_subscription=user_subscription,
        )
        if not exchanges.empty and {"exchange", "countryCode"}.issubset(
            exchanges.columns
        ):
            country_codes = exchanges.loc[
                exchanges["exchange"].astype(str).str.upper() == exchange.upper(),
                "countryCode",
            ]
            if not country_codes.empty:
                currency = COUNTRY_CURRENCIES.get(str(country_codes.iloc[0]).upper())
    elif primary_only and country is not None:
        currency = COUNTRY_CURRENCIES.get(str(_to_country_code(country)).upper())

    if currency is None:
        return None

    rate = 1.0
    if currency != "USD":
        quote = get_cached_financial_data(
            url=(
                "https://financialmodelingprep.com/stable/batch-quote?symbols="
                f"{currency}USD&apikey={api_key}"
            ),
            user_subscription=user_subscription,
        )
        if quote.empty or not {"symbol", "price"}.issubset(quote.columns):
            return None
        prices = quote.loc[quote["symbol"] == f"{currency}USD", "price"]
        if prices.empty:
            return None
        rate = float(prices.iloc[0])
        if not np.isfinite(rate) or rate <= 0:
            return None

    return int(market_cap_lower / rate / LOCAL_MARKET_CAP_BOUND_MARGIN)


def _add_market_cap_in_dollars(
    listings: pd.DataFrame, api_key: str, user_subscription: str
) -> pd.DataFrame:
    """
    Adds each listing's currency and its market cap in US dollars. The currency follows
    from the country of the listing's exchange, apart from a line on an exchange with lines
    in several currencies (`LINE_CURRENCY_EXCHANGES`), whose currency is that of its profile:
    Toyota's line in London is in yen. "Currency" is the currency of the market cap and
    "Price Currency" the unit of the price and the dividend, pence (GBp) for a London line
    whose market cap is in pounds. The exchange rates are the latest quotes. Without them,
    the listings are returned as they are, with a warning. The rate of every listing is kept
    in the helper column `DOLLAR_RATE`.

    Args:
        listings (pd.DataFrame): The listings, with an "Exchange Code" and "Market Cap".
        api_key (str): The API key from Financial Modeling Prep.
        user_subscription (str): The user subscription level.

    Returns:
        pd.DataFrame: The listings with a "Currency", "Price Currency" and "Market Cap (USD)"
            column.
    """
    if not {"Exchange Code", "Market Cap"}.issubset(listings.columns):
        return listings

    exchanges = get_cached_financial_data(
        url=f"https://financialmodelingprep.com/stable/available-exchanges?apikey={api_key}",
        user_subscription=user_subscription,
    )

    if exchanges.empty or not {"exchange", "countryCode"}.issubset(exchanges.columns):
        logger.warning(
            "The currencies of the exchanges could not be retrieved, so market caps are "
            "in each listing's own currency."
        )
        return listings

    exchange_currencies = {
        exchange: COUNTRY_CURRENCIES.get(country_code)
        for exchange, country_code in zip(
            exchanges["exchange"], exchanges["countryCode"], strict=False
        )
    }
    listings["Currency"] = (
        listings["Exchange Code"]
        .map(EXCHANGE_CURRENCIES)
        .fillna(listings["Exchange Code"].map(exchange_currencies))
    )
    listings["Price Currency"] = (
        listings["Exchange Code"].map(MINOR_UNIT_EXCHANGES).fillna(listings["Currency"])
    )
    line_currencies = _get_line_currencies(listings, api_key, user_subscription)
    listings.loc[line_currencies.index, "Price Currency"] = line_currencies
    listings.loc[line_currencies.index, "Currency"] = line_currencies.map(
        currencies_model.get_major_currency
    )
    # Whether a listing trades in the company's own country, which marks its home listing.
    exchange_countries = dict(
        zip(exchanges["exchange"], exchanges["countryCode"], strict=False)
    )
    if "Country" in listings.columns:
        # Both sides write the United Kingdom as GB: the exchanges list it as UK.
        listings[HOME_LISTING] = listings["Exchange Code"].map(
            exchange_countries
        ).replace({"UK": "GB"}) == listings["Country"].astype(str).str.upper().replace(
            {"UK": "GB"}
        )

    foreign_currencies = sorted(
        {currency for currency in listings["Currency"].dropna() if currency != "USD"}
    )
    rates = {"USD": 1.0}

    if foreign_currencies:
        quotes = get_cached_financial_data(
            url=(
                "https://financialmodelingprep.com/stable/batch-quote?symbols="
                f"{','.join(f'{currency}USD' for currency in foreign_currencies)}"
                f"&apikey={api_key}"
            ),
            user_subscription=user_subscription,
        )

        if not quotes.empty and {"symbol", "price"}.issubset(quotes.columns):
            rates.update(
                {
                    symbol.removesuffix("USD"): price
                    for symbol, price in zip(
                        quotes["symbol"], quotes["price"], strict=False
                    )
                }
            )

    listings[DOLLAR_RATE] = listings["Currency"].map(rates)
    listings["Market Cap (USD)"] = listings["Market Cap"] * listings[DOLLAR_RATE]

    # A market cap belongs to the company, not to one of its listings: a depositary receipt
    # abroad (such as a CEDEAR in Buenos Aires) can report one many times too large, so every
    # listing of a company takes the one of its home listing.
    if HOME_LISTING in listings.columns and "Name" in listings.columns:
        home_caps = (
            listings[listings[HOME_LISTING] & listings["Market Cap (USD)"].notna()]
            .groupby("Name")["Market Cap (USD)"]
            .first()
        )
        listings["Market Cap (USD)"] = (
            listings["Name"].map(home_caps).fillna(listings["Market Cap (USD)"])
        )

    unconverted = listings["Market Cap"].notna() & listings["Market Cap (USD)"].isna()

    if missing := sorted(set(listings.loc[unconverted, "Exchange Code"].dropna())):
        logger.warning(
            "The market caps of the listings on %s could not be converted to US dollars.",
            ", ".join(missing),
        )

    return listings


def _get_profile_currency(
    symbol: str, api_key: str, user_subscription: str
) -> tuple[str, str | None]:
    """
    The currency of a listing as its profile gives it, such as GBp, USD or JPY.

    Args:
        symbol (str): The symbol of the listing, e.g. "TYT.L".
        api_key (str): The API key from Financial Modeling Prep.
        user_subscription (str): The user subscription level.

    Returns:
        tuple[str, str | None]: The symbol and its currency, None when the profile has none.
    """
    profile = get_cached_financial_data(
        url=f"https://financialmodelingprep.com/stable/profile?symbol={symbol}&apikey={api_key}",
        user_subscription=user_subscription,
    )

    if profile.empty or "currency" not in profile.columns:
        return symbol, None

    currency = profile["currency"].iloc[0]

    return symbol, currency if isinstance(currency, str) and currency else None


def _get_line_currencies(
    listings: pd.DataFrame, api_key: str, user_subscription: str
) -> pd.Series:
    """
    The currency of each line on an exchange with lines in several currencies
    (`LINE_CURRENCY_EXCHANGES`), from its profile, for the `MAXIMUM_LINE_CURRENCY_LOOKUPS`
    largest market caps in their own currency; a warning names how many are left as the
    currency of the exchange.

    Args:
        listings (pd.DataFrame): The listings, with an "Exchange Code" and "Market Cap".
        api_key (str): The API key from Financial Modeling Prep.
        user_subscription (str): The user subscription level.

    Returns:
        pd.Series: The currency per symbol as quoted, e.g. GBp for pence, for the lines
            whose profile has one.
    """
    lines = (
        listings[
            listings["Exchange Code"]
            .astype(str)
            .str.upper()
            .isin(LINE_CURRENCY_EXCHANGES)
        ]
        .sort_values("Market Cap", ascending=False, na_position="last")
        .index
    )
    lines = list(dict.fromkeys(lines))

    if len(lines) > MAXIMUM_LINE_CURRENCY_LOOKUPS:
        logger.warning(
            "The currencies of %s listings on %s beyond the largest %s are not looked up, so "
            "their market caps are taken to be in the currency of the exchange. Narrow the "
            "criteria to look them up.",
            len(lines) - MAXIMUM_LINE_CURRENCY_LOOKUPS,
            ", ".join(LINE_CURRENCY_EXCHANGES),
            MAXIMUM_LINE_CURRENCY_LOOKUPS,
        )

    currencies = helpers.run_in_parallel(
        _get_profile_currency,
        [
            (symbol, api_key, user_subscription)
            for symbol in lines[:MAXIMUM_LINE_CURRENCY_LOOKUPS]
        ],
    )

    return pd.Series(
        {symbol: currency for symbol, currency in currencies if currency},
        dtype=object,
    )


def get_stock_list(api_key: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Get a list of stocks.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of stocks.
    """
    url = f"https://financialmodelingprep.com/stable/stock-list?apikey={api_key}"

    stock_list = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if stock_list.empty:
        return stock_list

    stock_list = stock_list.rename(
        columns={
            "symbol": "Symbol",
            "companyName": "Name",
        }
    )

    stock_list = stock_list.set_index("Symbol").sort_index()

    return stock_list


def get_stock_shares_float(
    api_key: str, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the shares float for all stocks.

    A free float, float or number of outstanding shares the source reports as zero is missing and returned as NaN.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of shares float.
    """
    # The endpoint returns at most SHARES_FLOAT_PAGE_SIZE companies per page. A page can
    # come back shorter without being the last, so pages are requested until an empty one
    # (or an error). A page that starts like the previous one means the page parameter was
    # not applied, and SHARES_FLOAT_MAX_PAGES bounds the number of requests either way.
    page_frames: list[pd.DataFrame] = []

    for page in range(SHARES_FLOAT_MAX_PAGES):
        page_data = get_cached_financial_data(
            url="https://financialmodelingprep.com/stable/shares-float-all"
            f"?page={page}&limit={SHARES_FLOAT_PAGE_SIZE}&apikey={api_key}",
            user_subscription=user_subscription,
        )

        if page_data.empty or "symbol" not in page_data.columns:
            break

        if page_frames and (
            page_data["symbol"].iloc[0] == page_frames[-1]["symbol"].iloc[0]
        ):
            break

        page_frames.append(page_data)

    if not page_frames:
        return pd.DataFrame()

    stock_shares_float = pd.concat(page_frames, ignore_index=True).drop_duplicates(
        "symbol"
    )

    stock_shares_float = stock_shares_float.rename(
        columns={
            "symbol": "Symbol",
            "date": "Date",
            "freeFloat": "Free Float",
            "floatShares": "Float Shares",
            "outstandingShares": "Outstanding Shares",
        }
    )

    # A listed company always has shares in issue and trading, so a free float or a number of
    # shares of zero is a missing figure (the source writes 0 for one it does not have).
    for column in ("Free Float", "Float Shares", "Outstanding Shares"):
        if column in stock_shares_float.columns:
            stock_shares_float[column] = pd.to_numeric(
                stock_shares_float[column], errors="coerce"
            ).replace(0, np.nan)

    # The free float is published in percent and returned as a decimal (0.85 is 85%), the
    # same as the per-company shares float.
    if "Free Float" in stock_shares_float.columns:
        stock_shares_float["Free Float"] = (
            pd.to_numeric(stock_shares_float["Free Float"], errors="coerce") / 100
        )

    stock_shares_float = stock_shares_float.set_index("Symbol").sort_index()

    return stock_shares_float


def get_sectors_performance(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
    exchange: str = "NASDAQ",
) -> pd.DataFrame:
    """
    Get the historical performance of every sector, one column per sector.

    The wide layout is assembled from the per-sector historical endpoint, which is queried once
    for each of the sectors Financial Modeling Prep classifies companies into.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with, e.g. "2024-01-01".
            Defaults to None, which uses the date a year ago.
        end_date (str, optional): The end date to filter data with, e.g. "2024-12-31".
            Defaults to None, which uses today.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
            "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".

    Returns:
        pd.DataFrame: DataFrame of sector performance indexed by date, with one column per sector
            holding the average change of that sector on that date, as a decimal (0.0125 is
            +1.25%).
    """
    sector_changes = {}

    for sector in FMP_SECTORS:
        # A year up to today unless a range is given (see _history_range).
        url = (
            "https://financialmodelingprep.com/stable/historical-sector-performance"
            f"?sector={quote(str(sector), safe='')}{_history_range(start_date, end_date)}"
            f"&exchange={quote(str(exchange), safe='')}"
            f"&apikey={api_key}"
        )

        failures_before = error_model.get_request_failures()
        sector_performance = get_cached_financial_data(
            url=url, user_subscription=user_subscription
        )

        # A failed request (logged by get_cached_financial_data) would fail alike for
        # the other sectors, each after its own retries.
        if (
            sector_performance.empty
            and error_model.get_request_failures() != failures_before
        ):
            return pd.DataFrame()

        if sector_performance.empty:
            continue

        sector_performance = sector_performance.rename(
            columns={"date": "Date", "averageChange": sector}
        )
        sector_changes[sector] = sector_performance.set_index("Date")[sector]

    if not sector_changes:
        return pd.DataFrame()

    # The changes are published in percent and returned as decimals, like every return.
    sectors_performance = (
        pd.concat(sector_changes, axis=1).apply(pd.to_numeric, errors="coerce") / 100
    )

    # Dated like the history of one sector (get_sector_performance).
    sectors_performance.index = pd.to_datetime(sectors_performance.index)
    sectors_performance.index.name = "Date"

    sectors_performance = sectors_performance.sort_index()

    return sectors_performance


def get_biggest_gainers(
    api_key: str, user_subscription: str = "Free", index: str | None = None
) -> pd.DataFrame:
    """
    Get the biggest gainers of the market or, with an index, among its members.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        index (str | None, optional): The index whose members are ranked, one of
            INDEX_CONSTITUENTS. Defaults to None, the market-wide list.

    Returns:
        pd.DataFrame: DataFrame of biggest gainers.
    """
    if index is not None:
        return get_index_movers(
            api_key=api_key,
            index=index,
            ranking="gainers",
            user_subscription=user_subscription,
        )

    url = f"https://financialmodelingprep.com/stable/biggest-gainers?apikey={api_key}"

    biggest_gainers = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if biggest_gainers.empty:
        return biggest_gainers

    biggest_gainers = biggest_gainers.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            "change": "Change",
            "price": "Price",
            "changesPercentage": "Change %",
            "exchange": "Exchange",
        }
    )

    # The change is published in percent and returned as a decimal (0.0125 is +1.25%).
    if "Change %" in biggest_gainers.columns:
        biggest_gainers["Change %"] = (
            pd.to_numeric(biggest_gainers["Change %"], errors="coerce") / 100
        )

    # The largest rise first, so the head of the list is what its name promises.
    biggest_gainers = biggest_gainers.set_index("Symbol").sort_values(
        "Change %", ascending=False, kind="stable"
    )

    return biggest_gainers


def get_biggest_losers(
    api_key: str, user_subscription: str = "Free", index: str | None = None
) -> pd.DataFrame:
    """
    Get the biggest losers of the market or, with an index, among its members.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        index (str | None, optional): The index whose members are ranked, one of
            INDEX_CONSTITUENTS. Defaults to None, the market-wide list.

    Returns:
        pd.DataFrame: DataFrame of biggest losers.
    """
    if index is not None:
        return get_index_movers(
            api_key=api_key,
            index=index,
            ranking="losers",
            user_subscription=user_subscription,
        )

    url = f"https://financialmodelingprep.com/stable/biggest-losers?apikey={api_key}"

    biggest_losers = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if biggest_losers.empty:
        return biggest_losers

    biggest_losers = biggest_losers.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            "change": "Change",
            "price": "Price",
            "changesPercentage": "Change %",
            "exchange": "Exchange",
        }
    )

    # The change is published in percent and returned as a decimal (0.0125 is +1.25%).
    if "Change %" in biggest_losers.columns:
        biggest_losers["Change %"] = (
            pd.to_numeric(biggest_losers["Change %"], errors="coerce") / 100
        )

    # The largest fall first, so the head of the list is what its name promises.
    biggest_losers = biggest_losers.set_index("Symbol").sort_values(
        "Change %", ascending=True, kind="stable"
    )

    return biggest_losers


def get_most_active_stocks(
    api_key: str, user_subscription: str = "Free", index: str | None = None
) -> pd.DataFrame:
    """
    Get the most active stocks of the market or, with an index, among its members.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        index (str | None, optional): The index whose members are ranked, one of
            INDEX_CONSTITUENTS. Defaults to None, the market-wide list.

    Returns:
        pd.DataFrame: DataFrame of most active stocks.
    """
    if index is not None:
        return get_index_movers(
            api_key=api_key,
            index=index,
            ranking="most_active",
            user_subscription=user_subscription,
        )

    url = f"https://financialmodelingprep.com/stable/most-actives?apikey={api_key}"

    most_active = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if most_active.empty:
        return most_active

    most_active = most_active.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            "change": "Change",
            "price": "Price",
            "changesPercentage": "Change %",
            "exchange": "Exchange",
        }
    )

    # The change is published in percent and returned as a decimal (0.0125 is +1.25%).
    if "Change %" in most_active.columns:
        most_active["Change %"] = (
            pd.to_numeric(most_active["Change %"], errors="coerce") / 100
        )

    # Kept in the source's order, the most traded first, as there is no volume to sort on.
    most_active = most_active.set_index("Symbol")

    return most_active


# How the members of an index are ranked: the column sorted on and whether the lowest come
# first. Most active follows the market-wide list of Financial Modeling Prep, which ranks by
# the number of shares traded.
INDEX_MOVER_RANKINGS = {
    "gainers": ("Change %", False),
    "losers": ("Change %", True),
    "most_active": ("Volume", False),
}

# The columns of the market-wide gainers, losers and most active lists, in their order.
MOVER_COLUMNS = ["Price", "Name", "Change", "Change %", "Exchange"]


def get_index_movers(
    api_key: str,
    index: str = "S&P 500",
    ranking: str = "gainers",
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get today's biggest gainers, biggest losers or most active stocks among the members of an
    index, ranked from the members' own quotes rather than the market-wide lists, which are
    mostly small companies outside any index.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        index (str, optional): The index. Options are: "S&P 500" (the S&P 500), "NASDAQ 100" (the
            NASDAQ 100), "Dow Jones" (the Dow Jones Industrial Average). Defaults to "S&P 500".
        ranking (str, optional): The ranking. Options are: "gainers" (the largest rise first),
            "losers" (the largest fall first), "most_active" (the most shares traded first).
            Defaults to "gainers".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The members indexed by symbol with their price, name, change, change as a
        decimal and exchange, in the order of the ranking. Members without a quote are left out
        with a warning.
    """
    error_model.check_option("ranking", ranking, tuple(INDEX_MOVER_RANKINGS))

    constituents = get_index_constituents(
        api_key=api_key, index=index, user_subscription=user_subscription
    )

    if constituents.empty:
        return pd.DataFrame()

    symbols = list(constituents.index)
    quotes = pd.concat(
        [
            get_cached_financial_data(
                url=(
                    "https://financialmodelingprep.com/stable/batch-quote?symbols="
                    f"{','.join(symbols[i : i + QUOTE_BATCH_SIZE])}&apikey={api_key}"
                ),
                user_subscription=user_subscription,
            )
            for i in range(0, len(symbols), QUOTE_BATCH_SIZE)
        ]
    )

    if quotes.empty or "symbol" not in quotes.columns:
        logger.warning(
            "No quote data is available for the members of the %s, so they cannot be ranked.",
            index,
        )
        return pd.DataFrame()

    quotes = (
        quotes.drop_duplicates("symbol")
        .rename(
            columns={
                "symbol": "Symbol",
                "name": "Name",
                "change": "Change",
                "price": "Price",
                "changePercentage": "Change %",
                "exchange": "Exchange",
                "volume": "Volume",
            }
        )
        .set_index("Symbol")
        .reindex(columns=[*MOVER_COLUMNS, "Volume"])
    )

    column, ascending = INDEX_MOVER_RANKINGS[ranking]
    quotes[column] = pd.to_numeric(quotes[column], errors="coerce")
    # Only members of the index, each ranked on a value of its own today.
    movers = quotes[quotes.index.isin(symbols) & quotes[column].notna()]

    if missing := sorted(set(symbols) - set(movers.index)):
        logger.warning(
            "No quote data is available for %d members of the %s (%s), so they are left out of the ranking.",
            len(missing),
            index,
            ", ".join(missing),
        )

    # The change is published in percent and returned as a decimal (0.0125 is +1.25%), rounded
    # beyond the quoted precision to remove the float residue of the division.
    movers = movers.assign(
        **{
            "Change %": (
                pd.to_numeric(movers["Change %"], errors="coerce") / 100
            ).round(10)
        }
    )

    return movers.sort_values(column, ascending=ascending, kind="stable")[MOVER_COLUMNS]


def get_crypto_list(api_key: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Get a list of cryptocurrencies.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of cryptocurrencies.
    """
    url = (
        f"https://financialmodelingprep.com/stable/cryptocurrency-list?apikey={api_key}"
    )

    crypto_list = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if crypto_list.empty:
        return crypto_list

    crypto_list = crypto_list.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            # The endpoint's "exchange" field holds an exchange code such as CCC, not a currency, so labelling the column Currency mislabelled the data.  # noqa: E501
            "exchange": "Exchange",
            "icoDate": "ICO Date",
            "circulatingSupply": "Circulating Supply",
            "totalSupply": "Total Supply",
        }
    )

    crypto_list = crypto_list.set_index("Symbol").sort_index()

    return crypto_list


def get_delisted_stocks(
    api_key: str, page: int = 0, limit: int = 100, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get a list of delisted companies.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        page (int, optional): The page of results to retrieve, starting at 0. Defaults to 0.
        limit (int, optional): The number of results per page, capped at 100 by the API.
            Defaults to 100.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of delisted companies, one page at a time. The endpoint returns
            at most 100 rows per call, so a full list requires walking the pages upwards until an
            empty frame comes back.
    """
    url = (
        "https://financialmodelingprep.com/stable/delisted-companies"
        f"?page={page}&limit={limit}&apikey={api_key}"
    )

    delisted_companies = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if delisted_companies.empty:
        return delisted_companies

    delisted_companies = delisted_companies.rename(
        columns={
            "symbol": "Symbol",
            "companyName": "Name",
            "exchange": "Exchange",
            "ipoDate": "IPO Date",
            "delistedDate": "Delisted Date",
        }
    )

    delisted_companies = delisted_companies.set_index("Symbol").sort_index()

    return delisted_companies


def get_forex_list(api_key: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Get a list of forex pairs.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of forex pairs.
    """
    # The "symbol/available-forex-currency-pairs" path was retired and answers with an empty list, which then raised a KeyError on the missing columns further down.  # noqa: E501
    url = f"https://financialmodelingprep.com/stable/forex-list?apikey={api_key}"

    forex_list = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if forex_list.empty:
        return forex_list

    forex_list = forex_list.rename(
        columns={
            "symbol": "Symbol",
            "fromCurrency": "From Currency",
            "toCurrency": "To Currency",
            "fromName": "From Name",
            "toName": "To Name",
        }
    )

    forex_list = forex_list.set_index("Symbol").sort_index()

    return forex_list


def get_commodity_list(api_key: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Get a list of commodities.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of commodities.
    """
    # The "symbol/available-commodities" path was retired and answers with an empty list, which then raised a KeyError on the missing columns further down.  # noqa: E501
    url = f"https://financialmodelingprep.com/stable/commodities-list?apikey={api_key}"

    commodity_list = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if commodity_list.empty:
        return commodity_list

    commodity_list = commodity_list.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            "currency": "Currency",
            "exchange": "Exchange",
            "tradeMonth": "Trade Month",
        }
    )

    commodity_list = commodity_list.set_index("Symbol").sort_index()

    return commodity_list


def get_etf_list(api_key: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Get a list of ETFs.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of ETFs.
    """
    # The "etf/list" path was retired and answers with an empty list, which then raised a KeyError on the missing columns further down.  # noqa: E501
    url = f"https://financialmodelingprep.com/stable/etf-list?apikey={api_key}"

    etf_list = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if etf_list.empty:
        return etf_list

    etf_list = etf_list.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
        }
    )

    etf_list = etf_list.set_index("Symbol").sort_index()

    return etf_list


# The indices whose constituents Financial Modeling Prep publishes, with their endpoint.
INDEX_CONSTITUENTS = {
    "S&P 500": "sp500-constituent",
    "NASDAQ 100": "nasdaq-constituent",
    "Dow Jones": "dowjones-constituent",
}


def get_index_constituents(
    api_key: str,
    index: str = "S&P 500",
    date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the constituents of an index, today's or those on a past date.

    Past figures computed from today's members leave out the companies removed from the index since (survivorship
    bias); the members on a date are today's members with every later change undone.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        index (str, optional): The index. Options are: "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100),
            "Dow Jones" (the Dow Jones Industrial Average). Defaults to "S&P 500".
        date (str | None, optional): The date (YYYY-MM-DD) to list the members of. Defaults to
            None, today's members.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The constituents, indexed by symbol, with their name, sector, sub-sector,
        headquarters, the date they were added, CIK and founding year. On a past date, also
        the date each member left the index (empty while it is still a member).
    """
    error_model.check_option("index", index, tuple(INDEX_CONSTITUENTS))

    url = (
        f"https://financialmodelingprep.com/stable/{INDEX_CONSTITUENTS[index]}"
        f"?apikey={api_key}"
    )
    constituents = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if constituents.empty:
        return constituents

    constituents = constituents.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            "sector": "Sector",
            "subSector": "Sub-Sector",
            "headQuarter": "Headquarters",
            "dateFirstAdded": "Date Added",
            "cik": "CIK",
            "founded": "Founded",
        }
    )
    constituents = constituents.set_index("Symbol").sort_index()

    if date is None:
        return constituents

    changes = get_index_constituent_changes(
        api_key=api_key, index=index, user_subscription=user_subscription
    )

    return reconstruct_index_constituents(constituents, changes, date)


def reconstruct_index_constituents(
    constituents: pd.DataFrame, changes: pd.DataFrame, date: str
) -> pd.DataFrame:
    """
    Reconstruct the members of an index on a past date from today's members and its changes since.

    Reconstruct the members of an index on a date by undoing, from the newest back, every change after it: a company
    added since is taken out and a company removed since is put back. A change takes effect on its own date, so the
    members on a change's date include it.

    Args:
        constituents (pd.DataFrame): Today's constituents, indexed by symbol.
        changes (pd.DataFrame): The dated changes from get_index_constituent_changes.
        date (str): The date (YYYY-MM-DD) to list the members of.

    Returns:
        pd.DataFrame: The members on the date, indexed by symbol, with today's details for the
        companies still in the index, the name at removal for the others, the date each was
        last added up to the date and the date it left the index after it.

    Raises:
        ValueError: When the date is before the first change the source records, so the
            members cannot be reconstructed.
    """
    if changes.empty:
        raise ValueError("No changes to the index are available to reconstruct it.")

    first_change = changes.index.min()
    if date < first_change:
        raise ValueError(
            f"The changes to this index are recorded from {first_change} onwards, so its "
            f"members on {date} cannot be reconstructed."
        )

    members = set(constituents.index)
    names: dict[str, str] = {}
    removal_dates: dict[str, str] = {}

    later_changes = changes.loc[changes.index > date].sort_index(
        ascending=False, kind="stable"
    )
    for change_date, added, removed, removed_name in zip(
        later_changes.index,
        later_changes["Added Ticker"],
        later_changes["Removed Ticker"],
        later_changes["Removed Security"],
        strict=True,
    ):
        if isinstance(added, str):
            members.discard(added)
        if isinstance(removed, str):
            members.add(removed)
            names[removed] = removed_name
            # Walking back in time, the last date written is the first removal after the date.
            removal_dates[removed] = change_date

    reconstructed = constituents.reindex(sorted(members))
    reconstructed["Name"] = reconstructed["Name"].fillna(pd.Series(names, dtype=object))

    # The date each member was last added up to the date, from the changes where they record
    # it (a company that left and returned has more than one), otherwise today's list.
    earlier_additions = changes.loc[changes.index <= date, "Added Ticker"].dropna()
    last_added = (
        pd.Series(earlier_additions.index, index=earlier_additions.to_numpy())
        .groupby(level=0)
        .max()
    )
    reconstructed["Date Added"] = last_added.reindex(reconstructed.index).fillna(
        reconstructed["Date Added"]
    )
    reconstructed["Date Removed"] = pd.Series(removal_dates, dtype=object).reindex(
        reconstructed.index
    )

    return reconstructed


def get_index_constituent_changes(
    api_key: str,
    index: str = "S&P 500",
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the dated changes to the members of an index: the companies added and removed, the
    kind of change and its reason.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        index (str, optional): The index. Options are: "S&P 500" (the S&P 500), "NASDAQ 100" (the NASDAQ 100),
            "Dow Jones" (the Dow Jones Industrial Average). Defaults to "S&P 500".
        start_date (str | None, optional): The first date (YYYY-MM-DD) to include. Defaults to
            None, the first change recorded.
        end_date (str | None, optional): The last date (YYYY-MM-DD) to include. Defaults to
            None, the latest change.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The changes in date order, indexed by date, with the added and removed
        ticker and company, the kind of change and its reason.
    """
    error_model.check_option("index", index, tuple(INDEX_CONSTITUENTS))

    # The endpoint answers with the full history whatever the range; from and to are passed
    # all the same, as other endpoints fall back to old data without them.
    url = (
        f"https://financialmodelingprep.com/stable/historical-{INDEX_CONSTITUENTS[index]}"
        f"?from={start_date or '1900-01-01'}&to={end_date or pd.Timestamp.today().strftime('%Y-%m-%d')}"
        f"&apikey={api_key}"
    )
    changes = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if changes.empty:
        return changes

    columns = {
        "addedTicker": "Added Ticker",
        "addedSecurity": "Added Security",
        "removedTicker": "Removed Ticker",
        "removedSecurity": "Removed Security",
        "changeType": "Change Type",
        "reason": "Reason",
    }
    changes = (
        changes.rename(columns={"date": "Date", **columns})
        .reindex(columns=["Date", *columns.values()])
        .set_index("Date")
    )
    # Some names carry stray spaces, and an empty ticker means there is no added or removed side.
    changes = (
        changes.replace(r"^\s+|\s+$", "", regex=True)
        .replace("", np.nan)
        .sort_index(kind="stable")
    )
    # Dates written as YYYY-MM-DD, like the dates members were added in the list of today's.
    changes.index = pd.to_datetime(changes.index).strftime("%Y-%m-%d")
    changes["Change Type"] = changes["Change Type"].str.capitalize()

    if start_date:
        changes = changes.loc[changes.index >= start_date]
    if end_date:
        changes = changes.loc[changes.index <= end_date]

    return changes


def get_index_list(api_key: str, user_subscription: str = "Free") -> pd.DataFrame:
    """
    Get a list of indexes.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of indexes.
    """
    # The "symbol/available-indexes" path was retired and answers with an empty list, which then raised a KeyError on the missing columns further down.  # noqa: E501
    url = f"https://financialmodelingprep.com/stable/index-list?apikey={api_key}"

    index_list = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if index_list.empty:
        return index_list

    index_list = index_list.rename(
        columns={
            "symbol": "Symbol",
            "name": "Name",
            "currency": "Currency",
            "exchange": "Exchange",
        }
    )

    index_list = index_list.set_index("Symbol").sort_index()

    return index_list


def _format_news(news_data: pd.DataFrame) -> pd.DataFrame:
    """
    Shared column renaming and indexing logic for all news-related endpoints.

    Args:
        news_data (pd.DataFrame): the raw news DataFrame as returned by the API.

    Returns:
        pd.DataFrame: DataFrame of news articles, indexed by Published Date (most recent first).
    """
    if news_data.empty:
        return news_data

    news_data = news_data.rename(
        columns={
            "symbol": "Symbol",
            "publishedDate": "Published Date",
            "publisher": "Publisher",
            "title": "Title",
            "image": "Image",
            "site": "Site",
            "text": "Text",
            "url": "URL",
        }
    )

    news_data["Published Date"] = pd.to_datetime(news_data["Published Date"])
    news_data = news_data.set_index("Published Date").sort_index(ascending=False)

    return news_data


def _normalize_symbols(symbols: str | list[str]) -> str:
    """
    Normalizes a single symbol, comma-separated string, or list of symbols into
    the comma-separated string format the FMP API expects.

    Args:
        symbols (str | list[str]): a single symbol, comma-separated string of
            symbols, or a list of symbols.

    Returns:
        str: a comma-separated string of symbols.
    """
    if isinstance(symbols, list):
        return ",".join(symbols)

    return symbols


def _get_news_pages(
    base_url: str, pages: int, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Fetches and concatenates one or more pages of a paginated news endpoint. Each
    page is a separate API call, e.g. pages=5 makes 5 calls (page 0 through 4).

    Args:
        base_url (str): the endpoint url without the "page" query parameter.
        pages (int): the number of pages to collect.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: the concatenated, unformatted news DataFrame across all pages, up to
            the first page whose request failed (logged where it failed): the next pages
            would fail alike, each after its own retries.
    """
    page_frames = []

    with error_model.count_request_failures() as failed_requests:
        for page in range(pages):
            page_data = get_cached_financial_data(
                url=f"{base_url}&page={page}", user_subscription=user_subscription
            )
            if failed_requests():
                break
            if not page_data.empty:
                page_frames.append(page_data)

    if not page_frames:
        return pd.DataFrame()

    return pd.concat(page_frames, ignore_index=True)


def get_stock_news(
    api_key: str,
    limit: int = 100,
    pages: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the latest stock market news articles.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest stock market news articles.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/stock-latest"
        f"?limit={limit}&apikey={api_key}"
    )
    if start_date:
        base_url += f"&from={start_date}"
    if end_date:
        base_url += f"&to={end_date}"

    stock_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(stock_news)


def get_general_news(
    api_key: str, limit: int = 100, pages: int = 1, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the latest general news articles.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest general news articles.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/general-latest"
        f"?limit={limit}&apikey={api_key}"
    )

    general_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(general_news)


def get_press_releases(
    api_key: str,
    limit: int = 100,
    pages: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the latest company press releases.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest company press releases.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/press-releases-latest"
        f"?limit={limit}&apikey={api_key}"
    )
    if start_date:
        base_url += f"&from={start_date}"
    if end_date:
        base_url += f"&to={end_date}"

    press_releases = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(press_releases)


def get_crypto_news(
    api_key: str, limit: int = 100, pages: int = 1, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the latest cryptocurrency news articles.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest cryptocurrency news articles.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/crypto-latest"
        f"?limit={limit}&apikey={api_key}"
    )

    crypto_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(crypto_news)


def get_forex_news(
    api_key: str, limit: int = 100, pages: int = 1, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the latest forex news articles.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest forex news articles.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/forex-latest"
        f"?limit={limit}&apikey={api_key}"
    )

    forex_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(forex_news)


def search_stock_news(
    api_key: str,
    symbols: str | list[str],
    limit: int = 100,
    pages: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Search stock market news articles by ticker symbol.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        symbols (str | list[str]): One or more ticker symbols, e.g. "AAPL" or
            ["AAPL", "MSFT"].
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of stock news articles matching the given symbols.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/stock"
        f"?symbols={_normalize_symbols(symbols)}&limit={limit}&apikey={api_key}"
    )
    if start_date:
        base_url += f"&from={start_date}"
    if end_date:
        base_url += f"&to={end_date}"

    stock_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(stock_news)


def search_press_releases(
    api_key: str,
    symbols: str | list[str],
    limit: int = 100,
    pages: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Search company press releases by ticker symbol.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        symbols (str | list[str]): One or more ticker symbols, e.g. "AAPL" or
            ["AAPL", "MSFT"].
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of press releases matching the given symbols.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/press-releases"
        f"?symbols={_normalize_symbols(symbols)}&limit={limit}&apikey={api_key}"
    )
    if start_date:
        base_url += f"&from={start_date}"
    if end_date:
        base_url += f"&to={end_date}"

    press_releases = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(press_releases)


def search_crypto_news(
    api_key: str,
    symbols: str | list[str],
    limit: int = 100,
    pages: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Search cryptocurrency news articles by symbol.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        symbols (str | list[str]): One or more crypto symbols, e.g. "BTCUSD" or
            ["BTCUSD", "ETHUSD"].
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of crypto news articles matching the given symbols.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/crypto"
        f"?symbols={_normalize_symbols(symbols)}&limit={limit}&apikey={api_key}"
    )

    if start_date:
        base_url += f"&from={start_date}"
    if end_date:
        base_url += f"&to={end_date}"

    crypto_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(crypto_news)


def search_forex_news(
    api_key: str,
    symbols: str | list[str],
    limit: int = 100,
    pages: int = 1,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Search forex news articles by currency pair symbol.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        symbols (str | list[str]): One or more forex pairs, e.g. "EURUSD" or
            ["EURUSD", "GBPUSD"].
        limit (int, optional): The number of articles to return per page. Defaults to 100.
        pages (int, optional): The number of pages to collect, each page is a separate
            API call, e.g. pages=5 makes 5 calls. Defaults to 1.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of forex news articles matching the given symbols.
    """
    base_url = (
        "https://financialmodelingprep.com/stable/news/forex"
        f"?symbols={_normalize_symbols(symbols)}&limit={limit}&apikey={api_key}"
    )

    if start_date:
        base_url += f"&from={start_date}"
    if end_date:
        base_url += f"&to={end_date}"

    forex_news = _get_news_pages(
        base_url=base_url, pages=pages, user_subscription=user_subscription
    )

    return _format_news(forex_news)


# The longest range the IPO and stock split calendars answer in one request: a longer range
# is asked for in parts of this many days.
CALENDAR_RANGE_DAYS = 90


def _get_calendar(
    url: str,
    start_date: str | None,
    end_date: str | None,
    user_subscription: str,
) -> pd.DataFrame:
    """
    Retrieve a calendar over a date range, in parts of at most `CALENDAR_RANGE_DAYS` days
    when both dates are given, as the endpoint answers a longer range with its first months
    only.

    Args:
        url (str): The request URL, including the API key, without the dates.
        start_date (str | None): The start date.
        end_date (str | None): The end date.
        user_subscription (str): The user subscription level.

    Returns:
        pd.DataFrame: The calendar entries of every part, empty when there are none.
    """
    if not (start_date and end_date):
        url += f"&from={start_date}" if start_date else ""
        url += f"&to={end_date}" if end_date else ""
        return get_cached_financial_data(url=url, user_subscription=user_subscription)

    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    parts = []
    while start <= end:
        part_end = min(start + pd.Timedelta(days=CALENDAR_RANGE_DAYS - 1), end)
        parts.append(
            get_cached_financial_data(
                url=f"{url}&from={start:%Y-%m-%d}&to={part_end:%Y-%m-%d}",
                user_subscription=user_subscription,
            )
        )
        start = part_end + pd.Timedelta(days=1)

    parts = [part for part in parts if not part.empty]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def get_ipo_calendar(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the calendar of upcoming and recent initial public offerings (IPOs).

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with. A range longer than
            90 days is retrieved in parts of 90 days.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of upcoming and recent IPOs.
    """
    ipo_calendar = _get_calendar(
        f"https://financialmodelingprep.com/stable/ipos-calendar?apikey={api_key}",
        start_date,
        end_date,
        user_subscription,
    )

    if ipo_calendar.empty:
        return ipo_calendar

    ipo_calendar = ipo_calendar.rename(
        columns={
            "symbol": "Symbol",
            "date": "Date",
            "daa": "Date (ISO)",
            "company": "Company",
            "exchange": "Exchange",
            "actions": "Status",
            "shares": "Shares",
            "priceRange": "Price Range",
            "marketCap": "Market Cap",
            "dealSize": "Deal Size",
        }
    )

    # In date order, as a calendar is read.
    ipo_calendar = ipo_calendar.sort_values("Date", kind="stable").set_index("Symbol")

    return ipo_calendar


def get_ipo_disclosures(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get IPO disclosure filings (regulatory filings ahead of an IPO).

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of IPO disclosure filings.
    """
    url = f"https://financialmodelingprep.com/stable/ipos-disclosure?apikey={api_key}"

    if start_date:
        url += f"&from={start_date}"
    if end_date:
        url += f"&to={end_date}"

    ipo_disclosures = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if ipo_disclosures.empty:
        return ipo_disclosures

    ipo_disclosures = ipo_disclosures.rename(
        columns={
            "symbol": "Symbol",
            "filingDate": "Filing Date",
            "acceptedDate": "Accepted Date",
            "effectivenessDate": "Effectiveness Date",
            "cik": "CIK",
            "form": "Form",
            "url": "URL",
        }
    )

    ipo_disclosures = ipo_disclosures.set_index("Symbol").sort_index()

    return ipo_disclosures


def get_ipo_prospectuses(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get IPO prospectus filings, including public offering pricing details.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of IPO prospectus filings.
    """
    url = f"https://financialmodelingprep.com/stable/ipos-prospectus?apikey={api_key}"

    if start_date:
        url += f"&from={start_date}"
    if end_date:
        url += f"&to={end_date}"

    ipo_prospectuses = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if ipo_prospectuses.empty:
        return ipo_prospectuses

    ipo_prospectuses = ipo_prospectuses.rename(
        columns={
            "symbol": "Symbol",
            "acceptedDate": "Accepted Date",
            "filingDate": "Filing Date",
            "ipoDate": "IPO Date",
            "cik": "CIK",
            "pricePublicPerShare": "Public Price Per Share",
            "pricePublicTotal": "Public Price Total",
            "discountsAndCommissionsPerShare": "Discounts and Commissions Per Share",
            "discountsAndCommissionsTotal": "Discounts and Commissions Total",
            "proceedsBeforeExpensesPerShare": "Proceeds Before Expenses Per Share",
            "proceedsBeforeExpensesTotal": "Proceeds Before Expenses Total",
            "form": "Form",
            "url": "URL",
        }
    )

    ipo_prospectuses = ipo_prospectuses.set_index("Symbol").sort_index()

    return ipo_prospectuses


def get_stock_splits_calendar(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the calendar of upcoming and recent stock splits across all companies.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with. A range longer than
            90 days is retrieved in parts of 90 days.
        end_date (str, optional): The end date to filter data with.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of upcoming and recent stock splits.
    """
    splits_calendar = _get_calendar(
        f"https://financialmodelingprep.com/stable/splits-calendar?apikey={api_key}",
        start_date,
        end_date,
        user_subscription,
    )

    if splits_calendar.empty:
        return splits_calendar

    splits_calendar = splits_calendar.rename(
        columns={
            "symbol": "Symbol",
            "date": "Date",
            "numerator": "Numerator",
            "denominator": "Denominator",
            "splitType": "Split Type",
        }
    )

    # In date order, as a calendar is read.
    splits_calendar = splits_calendar.sort_values("Date", kind="stable").set_index(
        "Symbol"
    )

    return splits_calendar


def _history_range(start_date: str | None, end_date: str | None) -> str:
    """
    The from and to parameters of a sector or industry history: without them the
    endpoints answer with February 2024 only, so a year up to today is the default.

    Args:
        start_date (str | None): The start date, a year ago when None.
        end_date (str | None): The end date, today when None.

    Returns:
        str: The query string part, e.g. "&from=2025-10-11&to=2026-10-11".
    """
    today = pd.Timestamp.today().normalize()
    start = pd.Timestamp(start_date) if start_date else today - pd.DateOffset(years=1)
    end = pd.Timestamp(end_date) if end_date else today

    return f"&from={start:%Y-%m-%d}&to={end:%Y-%m-%d}"


def get_sector_performance(
    api_key: str,
    date: str | None = None,
    sector: str | None = None,
    user_subscription: str = "Free",
    start_date: str | None = None,
    end_date: str | None = None,
    exchange: str = "NASDAQ",
) -> pd.DataFrame:
    """
    Get the average daily price change of the companies in each sector of an exchange.

    Provide exactly one of a date (a snapshot across all sectors on that date) or a sector (the historical time series
    for one sector).

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01".
        sector (str, optional): The sector to retrieve the history for, e.g. "Energy".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        start_date (str, optional): The start of the history of one sector. Defaults to None,
            which uses the date a year ago.
        end_date (str, optional): The end of the history of one sector. Defaults to None, which uses
            today.
        exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
            "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".

    Returns:
        pd.DataFrame: DataFrame of sector performance, indexed by Sector (snapshot)
            or Date (historical).
    """
    if bool(date) == bool(sector):
        raise error_model.InvalidArgumentError(
            "Please pass either a date (a snapshot of every sector) or a sector (its history)."
        )

    if date:
        url = (
            "https://financialmodelingprep.com/stable/sector-performance-snapshot"
            f"?date={date}&exchange={quote(str(exchange), safe='')}&apikey={api_key}"
        )
    else:
        url = (
            "https://financialmodelingprep.com/stable/historical-sector-performance"
            f"?sector={quote(str(sector), safe='')}{_history_range(start_date, end_date)}"
            f"&exchange={quote(str(exchange), safe='')}"
            f"&apikey={api_key}"
        )

    sector_performance = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if sector_performance.empty:
        return sector_performance

    sector_performance = sector_performance.rename(
        columns={
            "date": "Date",
            "sector": "Sector",
            "exchange": "Exchange",
            "averageChange": "Average Change",
        }
    )
    # The change is published in percent and returned as a decimal, like every return.
    sector_performance["Average Change"] = (
        pd.to_numeric(sector_performance["Average Change"], errors="coerce") / 100
    )

    if date:
        sector_performance = sector_performance.set_index("Sector").sort_index()
    else:
        sector_performance["Date"] = pd.to_datetime(sector_performance["Date"])
        sector_performance = sector_performance.set_index("Date").sort_index()

    return sector_performance


def get_industry_performance(
    api_key: str,
    date: str | None = None,
    industry: str | None = None,
    user_subscription: str = "Free",
    start_date: str | None = None,
    end_date: str | None = None,
    exchange: str = "NASDAQ",
) -> pd.DataFrame:
    """
    Get the average daily price change of the companies in each industry of an exchange.

    Provide exactly one of a date (a snapshot across all industries on that date) or an industry (the historical time
    series for one industry).

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01".
        industry (str, optional): The industry to retrieve the history for, e.g. "Biotechnology".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        start_date (str, optional): The start of the history of one industry. Defaults to None,
            which uses the date a year ago.
        end_date (str, optional): The end of the history of one industry. Defaults to None, which uses
            today.
        exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
            "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".

    Returns:
        pd.DataFrame: DataFrame of industry performance, indexed by Industry (snapshot)
            or Date (historical).
    """
    if bool(date) == bool(industry):
        raise error_model.InvalidArgumentError(
            "Please pass either a date (a snapshot of every industry) or a industry (its history)."
        )

    if date:
        url = (
            "https://financialmodelingprep.com/stable/industry-performance-snapshot"
            f"?date={date}&exchange={quote(str(exchange), safe='')}&apikey={api_key}"
        )
    else:
        url = (
            "https://financialmodelingprep.com/stable/historical-industry-performance"
            f"?industry={quote(str(industry), safe='')}{_history_range(start_date, end_date)}"
            f"&exchange={quote(str(exchange), safe='')}"
            f"&apikey={api_key}"
        )

    industry_performance = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if industry_performance.empty:
        return industry_performance

    industry_performance = industry_performance.rename(
        columns={
            "date": "Date",
            "industry": "Industry",
            "exchange": "Exchange",
            "averageChange": "Average Change",
        }
    )
    # The change is published in percent and returned as a decimal, like every return.
    industry_performance["Average Change"] = (
        pd.to_numeric(industry_performance["Average Change"], errors="coerce") / 100
    )

    if date:
        industry_performance = industry_performance.set_index("Industry").sort_index()
    else:
        industry_performance["Date"] = pd.to_datetime(industry_performance["Date"])
        industry_performance = industry_performance.set_index("Date").sort_index()

    return industry_performance


def get_sector_pe(
    api_key: str,
    date: str | None = None,
    sector: str | None = None,
    user_subscription: str = "Free",
    start_date: str | None = None,
    end_date: str | None = None,
    exchange: str = "NASDAQ",
) -> pd.DataFrame:
    """
    Get the price-to-earnings (P/E) ratio of the companies in each sector of an exchange.

    Provide exactly one of a date (a snapshot across all sectors on that date) or a sector (the historical time series
    for one sector).

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01".
        sector (str, optional): The sector to retrieve the history for, e.g. "Energy".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        start_date (str, optional): The start of the history of one sector. Defaults to None,
            which uses the date a year ago.
        end_date (str, optional): The end of the history of one sector. Defaults to None, which uses
            today.
        exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
            "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".

    Returns:
        pd.DataFrame: DataFrame of sector P/E ratios, indexed by Sector (snapshot)
            or Date (historical).
    """
    if bool(date) == bool(sector):
        raise error_model.InvalidArgumentError(
            "Please pass either a date (a snapshot of every sector) or a sector (its history)."
        )

    if date:
        url = (
            "https://financialmodelingprep.com/stable/sector-pe-snapshot"
            f"?date={date}&exchange={quote(str(exchange), safe='')}&apikey={api_key}"
        )
    else:
        url = (
            "https://financialmodelingprep.com/stable/historical-sector-pe"
            f"?sector={quote(str(sector), safe='')}{_history_range(start_date, end_date)}"
            f"&exchange={quote(str(exchange), safe='')}"
            f"&apikey={api_key}"
        )

    sector_pe = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if sector_pe.empty:
        return sector_pe

    sector_pe = sector_pe.rename(
        columns={
            "date": "Date",
            "sector": "Sector",
            "exchange": "Exchange",
            "pe": "PE Ratio",
        }
    )

    if date:
        sector_pe = sector_pe.set_index("Sector").sort_index()
    else:
        sector_pe["Date"] = pd.to_datetime(sector_pe["Date"])
        sector_pe = sector_pe.set_index("Date").sort_index()

    return sector_pe


def get_industry_pe(
    api_key: str,
    date: str | None = None,
    industry: str | None = None,
    user_subscription: str = "Free",
    start_date: str | None = None,
    end_date: str | None = None,
    exchange: str = "NASDAQ",
) -> pd.DataFrame:
    """
    Get the price-to-earnings (P/E) ratio of the companies in each industry of an exchange.

    Provide exactly one of a date (a snapshot across all industries on that date) or an industry (the historical time
    series for one industry).

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        date (str, optional): The date to retrieve a snapshot for, e.g. "2024-02-01".
        industry (str, optional): The industry to retrieve the history for, e.g. "Biotechnology".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".
        start_date (str, optional): The start of the history of one industry. Defaults to None,
            which uses the date a year ago.
        end_date (str, optional): The end of the history of one industry. Defaults to None, which uses
            today.
        exchange (str, optional): The exchange whose companies are averaged. Options are: "NASDAQ" (Nasdaq),
            "NYSE" (New York Stock Exchange), "AMEX" (NYSE American). Defaults to "NASDAQ".

    Returns:
        pd.DataFrame: DataFrame of industry P/E ratios, indexed by Industry (snapshot)
            or Date (historical).
    """
    if bool(date) == bool(industry):
        raise error_model.InvalidArgumentError(
            "Please pass either a date (a snapshot of every industry) or a industry (its history)."
        )

    if date:
        url = (
            "https://financialmodelingprep.com/stable/industry-pe-snapshot"
            f"?date={date}&exchange={quote(str(exchange), safe='')}&apikey={api_key}"
        )
    else:
        url = (
            "https://financialmodelingprep.com/stable/historical-industry-pe"
            f"?industry={quote(str(industry), safe='')}{_history_range(start_date, end_date)}"
            f"&exchange={quote(str(exchange), safe='')}"
            f"&apikey={api_key}"
        )

    industry_pe = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    if industry_pe.empty:
        return industry_pe

    industry_pe = industry_pe.rename(
        columns={
            "date": "Date",
            "industry": "Industry",
            "exchange": "Exchange",
            "pe": "PE Ratio",
        }
    )

    if date:
        industry_pe = industry_pe.set_index("Industry").sort_index()
    else:
        industry_pe["Date"] = pd.to_datetime(industry_pe["Date"])
        industry_pe = industry_pe.set_index("Date").sort_index()

    return industry_pe


def get_mergers_acquisitions_latest(
    api_key: str, limit: int = 100, page: int = 0, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the most recent mergers and acquisitions deal announcements.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        limit (int, optional): The number of results to return. Defaults to 100.
        page (int, optional): The page number to retrieve. Defaults to 0.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest mergers and acquisitions.
    """
    url = (
        "https://financialmodelingprep.com/stable/mergers-acquisitions-latest"
        f"?page={page}&limit={limit}&apikey={api_key}"
    )

    mergers_acquisitions = get_cached_financial_data(
        url=url, user_subscription=user_subscription
    )

    return _format_mergers_acquisitions(mergers_acquisitions)


def _format_mergers_acquisitions(mergers_acquisitions: pd.DataFrame) -> pd.DataFrame:
    """
    Shared column renaming and indexing logic for the mergers and acquisitions endpoints.

    Args:
        mergers_acquisitions (pd.DataFrame): the raw M&A DataFrame as returned by the API.

    Returns:
        pd.DataFrame: DataFrame of M&A deals, indexed by Symbol.
    """
    if mergers_acquisitions.empty:
        return mergers_acquisitions

    mergers_acquisitions = mergers_acquisitions.rename(
        columns={
            "symbol": "Symbol",
            "companyName": "Company Name",
            "cik": "CIK",
            "targetedCompanyName": "Targeted Company Name",
            "targetedCik": "Targeted CIK",
            "targetedSymbol": "Targeted Symbol",
            "transactionDate": "Transaction Date",
            "acceptedDate": "Accepted Date",
            "link": "URL",
        }
    )

    mergers_acquisitions = mergers_acquisitions.set_index("Symbol").sort_index()

    return mergers_acquisitions


# The earnings calendar returns at most this many releases per request, keeping the latest
# dates, so a range that reaches it is asked for again in two halves.
EARNINGS_CALENDAR_LIMIT = 4000

# The number of symbols asked for in one batch quote request.
QUOTE_BATCH_SIZE = 1000

# The days before and after the range whose releases also decide each company's primary
# listing, as a company's listings abroad can show a release a few days after its home one.
PRIMARY_LISTING_MARGIN = pd.Timedelta(days=7)

# The exchanges that quote prices in a minor unit (London in pence, Johannesburg in cents,
# Tel Aviv in agorot) while their market caps are in the major one. The batch quote has no
# currency, so the unit follows from the exchange, as the company profile reports it.
MINOR_UNIT_EXCHANGES = {"LSE": "GBp", "JNB": "ZAc", "TLV": "ILA"}

# The words that set a depositary receipt's name apart from its company's, such as
# "Tata Steel Limited Sponsored GDR".
DEPOSITARY_WORDS = re.compile(r"\b(?:sponsored|unsponsored|adr|gdr|ads)\b")

# Legal forms written out in some listings' names and abbreviated in others, such as
# "Vodafone Group Public Limited Company" and "Vodafone Group Plc".
LEGAL_FORMS = {
    r"\bpublic limited company\b": "plc",
    r"\baktiengesellschaft\b": "ag",
    r"\bkommanditgesellschaft auf aktien\b": "kgaa",
    r"\bcorporation\b": "corp",
    r"\bincorporated\b": "inc",
    r"\blimited\b": "ltd",
    r"\bcompany\b": "co",
}


def get_earnings_calendar(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    min_market_cap: float | None = None,
    country: str | None = None,
    exchange: str | None = None,
    primary_only: bool = False,
    sort_by: str = "date",
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the earnings releases of all companies in a date range, reported and expected.

    Get the earnings releases of all companies in a date range, with the reported and estimated earnings per share and
    revenue, the company name, the exchange of each listing and the company's market capitalisation in US dollars.

    The calendar holds every listing of a company (Cisco in New York, Frankfurt and Hong
    Kong). A company's primary listing is its most traded one (price times volume in US
    dollars, with prices in pence, South African cents or agorot taken in pounds, rand or
    shekels), and every listing of a company is given the market cap of that listing:
    the market cap of a depositary receipt or a secondary listing is often far off. The
    listings of one company are those with the same name, so share classes with names of
    their own (such as "Alphabet Inc." and "Alphabet Inc. Class C") count as separate
    companies, each with its own primary listing. The listings of a company can show a
    release on different days, so the primary listing is chosen from the releases of the
    week before and the week after the range as well.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with. Defaults to None, which
            uses today, or seven days before the end date when only that is given.
        end_date (str, optional): The end date to filter data with. Defaults to None, which
            uses seven days after the start date.
        min_market_cap (float, optional): The minimum market cap in US dollars. Releases
            without a market cap are left out. Defaults to None.
        country (str, optional): The country of the company, as a two-letter code ("DE") or
            a name ("Germany"), looked up with the company screener, which returns at most
            10,000 listings, largest first. Defaults to None.
        exchange (str, optional): The exchange code of the listing, such as "NASDAQ" or
            "XETRA". Defaults to None.
        primary_only (bool, optional): Whether to keep only the primary listing of each
            company. Defaults to False.
        sort_by (str, optional): The order of the releases. Options are: "date" (by date and symbol),
            "market_cap" (the largest companies first). Defaults to "date".
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the earnings releases, indexed by symbol.
    """
    error_model.check_option("sort_by", sort_by, ("date", "market_cap"))

    # The endpoint answers without a range with the past weeks, so a range is always sent.
    week = pd.Timedelta(days=7)
    if start_date is None:
        start_date = (
            f"{pd.Timestamp(end_date) - week:%Y-%m-%d}"
            if end_date
            else f"{pd.Timestamp.today():%Y-%m-%d}"
        )
    if end_date is None:
        end_date = f"{pd.Timestamp(start_date) + week:%Y-%m-%d}"

    # The listings of one company are not dated alike: Berkshire Hathaway reported on a
    # Saturday in New York and its Frankfurt and Vienna listings show the release on the
    # Monday after. The primary listing is chosen from the releases of the weeks around the
    # range too, so a listing abroad in the range is not taken for the primary one when the
    # home listing reported just before it; only the releases in the range are returned.
    window_start, window_end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    day = pd.Timedelta(days=1)

    # A range that returns the maximum number of releases is cut at its earliest dates, so
    # it is asked for in two halves until each fits.
    releases = []
    ranges = [
        (window_start - PRIMARY_LISTING_MARGIN, window_start - day),
        (window_start, window_end),
        (window_end + day, window_end + PRIMARY_LISTING_MARGIN),
    ]
    while ranges:
        start, end = ranges.pop()
        failures_before = error_model.get_request_failures()
        response = get_cached_financial_data(
            url=(
                "https://financialmodelingprep.com/stable/earnings-calendar"
                f"?from={start:%Y-%m-%d}&to={end:%Y-%m-%d}&apikey={api_key}"
            ),
            user_subscription=user_subscription,
        )
        # A failed request (logged by get_cached_financial_data) leaves the calendar
        # incomplete, and the other ranges would fail alike after their own retries.
        if response.empty and error_model.get_request_failures() != failures_before:
            return pd.DataFrame()
        if len(response) >= EARNINGS_CALENDAR_LIMIT and start < end:
            middle = (start + (end - start) / 2).normalize()
            ranges += [(start, middle), (middle + pd.Timedelta(days=1), end)]
            continue
        if len(response) >= EARNINGS_CALENDAR_LIMIT:
            logger.warning(
                "The earnings calendar holds more than %s releases on %s, so some are missing.",
                EARNINGS_CALENDAR_LIMIT,
                f"{start:%Y-%m-%d}",
            )
        releases.append(response)

    releases = [response for response in releases if not response.empty]

    if not releases:
        return pd.DataFrame()

    earnings_calendar = pd.concat(releases).drop_duplicates(["symbol", "date"])

    earnings_calendar = earnings_calendar.rename(
        columns={
            "symbol": "Symbol",
            "date": "Date",
            "epsActual": "EPS",
            "epsEstimated": "Estimated EPS",
            "revenueActual": "Revenue",
            "revenueEstimated": "Estimated Revenue",
            "lastUpdated": "Last Updated",
        }
    ).set_index("Symbol")
    earnings_calendar["Date"] = pd.to_datetime(earnings_calendar["Date"])

    if not earnings_calendar["Date"].between(window_start, window_end).any():
        return pd.DataFrame()

    symbols = list(dict.fromkeys(earnings_calendar.index))
    quotes = pd.concat(
        [
            get_cached_financial_data(
                url=(
                    "https://financialmodelingprep.com/stable/batch-quote?symbols="
                    f"{','.join(symbols[i : i + QUOTE_BATCH_SIZE])}&apikey={api_key}"
                ),
                user_subscription=user_subscription,
            )
            for i in range(0, len(symbols), QUOTE_BATCH_SIZE)
        ]
    )

    if quotes.empty or not {"symbol", "name", "exchange", "marketCap"}.issubset(
        quotes.columns
    ):
        logger.warning(
            "The quotes of the listings could not be retrieved, so the releases have no "
            "name, exchange or market cap."
        )
        listings = pd.DataFrame(
            index=pd.Index(symbols),
            columns=["Name", "Exchange Code", "Market Cap", "Volume", "Price"],
        )
    else:
        quotes = quotes.drop_duplicates("symbol").set_index("symbol")
        listings = pd.DataFrame(
            {
                "Name": quotes["name"],
                "Exchange Code": quotes["exchange"],
                "Market Cap": quotes["marketCap"],
                "Volume": quotes.get("volume"),
                "Price": quotes.get("price"),
            }
        ).reindex(symbols)

    listings = _add_market_cap_in_dollars(listings, api_key, user_subscription)
    if "Market Cap (USD)" not in listings.columns:
        listings["Market Cap (USD)"] = np.nan
    # The exchange rate of each listing's currency, also for a listing without a market cap
    # of its own (whose traded value still decides the primary listing), and not the ratio
    # of the converted market cap to its own, which is the home listing's for every listing.
    rates = (
        listings[DOLLAR_RATE]
        if DOLLAR_RATE in listings.columns
        else pd.Series(np.nan, index=listings.index)
    )

    # The listings of one company share its name, apart from accents, punctuation and the
    # depositary receipt words; the most traded of them is its primary listing.
    company = (
        listings["Name"]
        .astype("string")
        .str.normalize("NFKD")
        .str.encode("ascii", "ignore")
        .str.decode("ascii")
        .str.casefold()
        .str.replace(DEPOSITARY_WORDS, "", regex=True)
        .replace(LEGAL_FORMS, regex=True)
        .str.replace(r"[^a-z0-9]", "", regex=True)
        .fillna(pd.Series(listings.index, index=listings.index))
    )
    # The price of a listing quoted in a minor unit is converted to the major unit its
    # market cap, and so its exchange rate, is in: a price in pence is 100 times too large.
    minor_units = (
        listings.get(
            "Price Currency", listings["Exchange Code"].map(MINOR_UNIT_EXCHANGES)
        )
        .map(lambda unit: currencies_model.MINOR_CURRENCY_UNITS.get(unit, ("", 1))[1])
        .fillna(1)
    )
    traded_value = (
        listings["Price"] / minor_units * listings["Volume"] * rates
    ).astype(float)
    primary_listings = (
        traded_value.fillna(-1).groupby(company).idxmax()
        if not company.empty
        else pd.Series(dtype=object)
    )
    listings["Primary"] = listings.index.isin(primary_listings.to_numpy())
    listings["Market Cap (USD)"] = company.map(
        listings["Market Cap (USD)"]
        .reindex(primary_listings.to_numpy())
        .set_axis(primary_listings.index)
    )

    earnings_calendar = earnings_calendar.join(
        listings[["Name", "Exchange Code", "Market Cap (USD)", "Primary"]]
    )

    earnings_calendar = earnings_calendar[
        earnings_calendar["Date"].between(window_start, window_end)
    ]

    if min_market_cap is not None:
        earnings_calendar = earnings_calendar[
            earnings_calendar["Market Cap (USD)"] >= min_market_cap
        ]
    if country is not None:
        # The screener knows each listing's company country, also for a listing abroad (a
        # German company's depositary receipt in New York is German).
        companies = get_stock_screener(
            api_key=api_key,
            market_cap_higher=(
                int(min_market_cap * MARKET_CAP_BOUND_MARGIN)
                if min_market_cap is not None
                else None
            ),
            country=country,
            limit=MAXIMUM_SCREENER_LIMIT,
            user_subscription=user_subscription,
            truncation_advice=(
                "The releases of the companies beyond them are left out of the earnings "
                "calendar: set a (higher) min_market_cap to look up fewer companies."
            ),
        )
        earnings_calendar = earnings_calendar[
            earnings_calendar.index.isin(companies.index)
        ]
    if exchange is not None:
        earnings_calendar = earnings_calendar[
            earnings_calendar["Exchange Code"].astype(str).str.upper()
            == exchange.upper()
        ]
    if primary_only:
        earnings_calendar = earnings_calendar[earnings_calendar["Primary"]]

    earnings_calendar = earnings_calendar.reset_index()
    earnings_calendar = (
        earnings_calendar.sort_values(
            ["Market Cap (USD)", "Date", "Symbol"],
            ascending=[False, True, True],
            na_position="last",
        )
        if sort_by == "market_cap"
        else earnings_calendar.sort_values(["Date", "Symbol"])
    )

    columns = [
        "Symbol",
        "Date",
        "Name",
        "Exchange Code",
        "Market Cap (USD)",
        "EPS",
        "Estimated EPS",
        "Revenue",
        "Estimated Revenue",
        "Last Updated",
    ]
    return earnings_calendar[
        [column for column in columns if column in earnings_calendar.columns]
    ].set_index("Symbol")


def get_sec_filings_8k(
    api_key: str,
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 100,
    page: int = 0,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the most recent 8-K filings with the SEC: the reports companies file to announce
    a material event, such as an acquisition, a change of management or results.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        start_date (str, optional): The start date to filter data with. Defaults to None, which
            uses the date 30 days ago.
        end_date (str, optional): The end date to filter data with. Defaults to None, which uses
            today.
        limit (int, optional): The number of results to return. Defaults to 100.
        page (int, optional): The page number to retrieve. Defaults to 0.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the 8-K filings, indexed by symbol.
    """
    url = (
        "https://financialmodelingprep.com/stable/sec-filings-8k"
        f"?page={page}&limit={limit}&apikey={api_key}"
    )

    # Without a range the endpoint answers with filings from March 2024, so the most
    # recent filings are the last 30 days unless a range is given.
    today = pd.Timestamp.today().normalize()
    start_date = start_date or f"{today - pd.Timedelta(days=30):%Y-%m-%d}"
    end_date = end_date or f"{today:%Y-%m-%d}"
    url += f"&from={start_date}&to={end_date}"

    filings = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if filings.empty:
        return filings

    filings = filings.rename(
        columns={
            "symbol": "Symbol",
            "cik": "CIK",
            "filingDate": "Filing Date",
            "acceptedDate": "Accepted Date",
            "formType": "Form Type",
            "hasFinancials": "Has Financials",
            "link": "Link",
            "finalLink": "Final Link",
        }
    )

    return filings.set_index("Symbol")


# The most pages of the latest insider trades read to find the filings of one date.
INSIDER_TRADING_MAXIMUM_PAGES = 20


def get_insider_trading_latest(
    api_key: str,
    date: str | None = None,
    limit: int = 100,
    page: int = 0,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the most recent trades by company insiders (officers, directors and large
    shareholders) as reported in their Form 4 filings.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        date (str, optional): Only return the trades filed on this date.
        limit (int, optional): The number of results to return. Defaults to 100.
        page (int, optional): The page number to retrieve. Defaults to 0.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: DataFrame of the latest insider trades, indexed by symbol.
    """

    def fetch(number: int) -> pd.DataFrame:
        return get_cached_financial_data(
            url=(
                "https://financialmodelingprep.com/stable/insider-trading/latest"
                f"?page={number}&limit={limit}&apikey={api_key}"
            ),
            user_subscription=user_subscription,
        )

    if not date:
        insider_trading = fetch(page)
    else:
        # The endpoint ignores a date, so the latest filings are paged through until
        # that date has passed and only its filings are kept.
        pages = []
        for number in range(page, page + INSIDER_TRADING_MAXIMUM_PAGES):
            batch = fetch(number)
            if batch.empty or "filingDate" not in batch:
                break
            filed = batch["filingDate"].astype(str).str[:10]
            pages.append(batch[filed == date])
            if (filed < date).any():
                break
        insider_trading = (
            pd.concat(pages, ignore_index=True).head(limit) if pages else pd.DataFrame()
        )

    if insider_trading.empty:
        return insider_trading

    insider_trading = insider_trading.rename(
        columns={
            "symbol": "Symbol",
            "filingDate": "Filing Date",
            "transactionDate": "Transaction Date",
            "reportingName": "Reporting Name",
            "typeOfOwner": "Type of Owner",
            "transactionType": "Transaction Type",
            "acquisitionOrDisposition": "Acquisition or Disposition",
            "directOrIndirect": "Direct or Indirect",
            "securitiesTransacted": "Securities Transacted",
            "price": "Price",
            "securitiesOwned": "Securities Owned",
            "securityName": "Security Name",
            "formType": "Form Type",
            "reportingCik": "Reporting CIK",
            "companyCik": "Company CIK",
            "url": "URL",
        }
    )

    return insider_trading.set_index("Symbol")


def get_congressional_trades_latest(
    api_key: str,
    chamber: str = "both",
    limit: int = 100,
    page: int = 0,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the most recent trades members of the United States Senate and House of
    Representatives disclosed under the STOCK Act.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        chamber (str, optional): "senate", "house" or "both". Defaults to "both".
        limit (int, optional): The number of trades to return per chamber. Defaults to 100.
        page (int, optional): The page number to retrieve. Defaults to 0.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The latest trades, indexed by symbol, the latest disclosures first.
    """
    frames = []

    for name in check_congress_chamber(chamber):
        trades = get_cached_financial_data(
            url=(
                f"https://financialmodelingprep.com/stable/{name}-latest"
                f"?page={page}&limit={limit}&apikey={api_key}"
            ),
            user_subscription=user_subscription,
        )

        if "transactionDate" in trades.columns:
            frames.append(format_congressional_trades(trades, CONGRESS_CHAMBERS[name]))

    if not frames:
        return pd.DataFrame()

    trades = pd.concat(frames, ignore_index=True).sort_values(
        ["Disclosure Date", "Transaction Date"], ascending=False, kind="stable"
    )

    return trades.set_index("Symbol")


def get_exchange_market_hours(
    api_key: str, exchange: str | None = None, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the regular trading hours of stock exchanges and whether each is open now.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        exchange (str | None, optional): The exchange, such as "NASDAQ". Defaults to None,
            which returns every exchange.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The name, opening and closing hour (with their UTC offset), time zone
        and whether the market is open, indexed by exchange.
    """
    url = (
        "https://financialmodelingprep.com/stable/exchange-market-hours"
        f"?exchange={quote(exchange)}&apikey={api_key}"
        if exchange
        else f"https://financialmodelingprep.com/stable/all-exchange-market-hours?apikey={api_key}"
    )

    # Whether a market is open changes with the clock, so it is cached for a minute only.
    hours = get_cached_financial_data(
        url=url, user_subscription=user_subscription, dataset="market_hours"
    )

    if "exchange" not in hours.columns:
        return pd.DataFrame()

    hours = hours.rename(
        columns={
            "exchange": "Exchange",
            "name": "Name",
            "openingHour": "Opening Hour",
            "closingHour": "Closing Hour",
            "timezone": "Timezone",
            "isMarketOpen": "Is Market Open",
        }
    )
    columns = ["Name", "Opening Hour", "Closing Hour", "Timezone", "Is Market Open"]

    return hours.set_index("Exchange").sort_index()[
        [column for column in columns if column in hours.columns]
    ]


# The holidays of the coming year when no range is given.
HOLIDAY_RANGE_DAYS = 365


def get_exchange_holidays(
    api_key: str,
    exchange: str = "NYSE",
    start_date: str | None = None,
    end_date: str | None = None,
    user_subscription: str = "Free",
) -> pd.DataFrame:
    """
    Get the holidays of a stock exchange: the days it is closed and the days it closes
    (or opens) at another time than usual.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        exchange (str, optional): The exchange, such as "NYSE". Defaults to "NYSE".
        start_date (str | None, optional): The first date. Defaults to None, which is today.
        end_date (str | None, optional): The last date. Defaults to None, which is a year
            after the start date.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The holidays indexed by date, with their name, whether the exchange is
        closed and the adjusted opening and closing time of a shortened day.
    """
    start = pd.Timestamp(start_date) if start_date else pd.Timestamp.today().normalize()
    end = (
        pd.Timestamp(end_date)
        if end_date
        else start + pd.Timedelta(days=HOLIDAY_RANGE_DAYS)
    )
    url = (
        "https://financialmodelingprep.com/stable/holidays-by-exchange"
        f"?exchange={quote(exchange)}&from={start:%Y-%m-%d}&to={end:%Y-%m-%d}&apikey={api_key}"
    )

    holidays = get_cached_financial_data(url=url, user_subscription=user_subscription)

    if "date" not in holidays.columns:
        return pd.DataFrame()

    holidays["date"] = pd.to_datetime(holidays["date"], errors="coerce")
    # A shortened day has an adjusted time and no closure; read as a closure only when
    # the exchange says so.
    if "isClosed" in holidays.columns:
        holidays["isClosed"] = holidays["isClosed"].astype("boolean").fillna(False)
    holidays = holidays.rename(
        columns={
            "date": "Date",
            "exchange": "Exchange",
            "name": "Name",
            "isClosed": "Is Closed",
            "adjOpenTime": "Adjusted Open Time",
            "adjCloseTime": "Adjusted Close Time",
        }
    )
    # The endpoint can answer with more than the range, so it is applied here.
    holidays = holidays.set_index("Date").sort_index().loc[start:end]
    columns = [
        "Exchange",
        "Name",
        "Is Closed",
        "Adjusted Open Time",
        "Adjusted Close Time",
    ]

    return holidays[[column for column in columns if column in holidays.columns]]


def get_esg_benchmark(
    api_key: str, year: int | None = None, user_subscription: str = "Free"
) -> pd.DataFrame:
    """
    Get the average Environmental, Social, Governance and ESG scores per sector, the
    benchmark a company's ESG scores are compared with.

    Args:
        api_key (str): the API key from Financial Modeling Prep.
        year (int | None, optional): The fiscal year. Defaults to None, which returns every
            year.
        user_subscription (str, optional): The user subscription level. Defaults to "Free".

    Returns:
        pd.DataFrame: The average scores indexed by fiscal year and sector.
    """
    url = "https://financialmodelingprep.com/stable/esg-benchmark?" + (
        f"year={year}&" if year is not None else ""
    )

    # The averages change once a year at most.
    benchmark = get_cached_financial_data(
        url=f"{url}apikey={api_key}",
        user_subscription=user_subscription,
        dataset="esg_benchmark",
    )

    if "sector" not in benchmark.columns or "fiscalYear" not in benchmark.columns:
        return pd.DataFrame()

    benchmark = benchmark.rename(
        columns={
            "fiscalYear": "Fiscal Year",
            "sector": "Sector",
            "period": "Period",
            "environmentalScore": "Environmental Score",
            "socialScore": "Social Score",
            "governanceScore": "Governance Score",
            "ESGScore": "ESG Score",
        }
    )
    columns = [
        "Period",
        "Environmental Score",
        "Social Score",
        "Governance Score",
        "ESG Score",
    ]
    benchmark = benchmark.set_index(["Fiscal Year", "Sector"]).sort_index()

    return benchmark[[column for column in columns if column in benchmark.columns]]
