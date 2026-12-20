"""Plan Module"""

__docformat__ = "google"

from urllib.parse import urlparse

# The tickers the Free plan of FinancialModelingPrep covers, as its documentation lists them under the
# limitations of the symbol parameter. Every endpoint refuses any other ticker on that plan, so a request
# for one is never made. Starter covers the US exchanges and Premium adds the UK and Canada.
FREE_PLAN_TICKERS = frozenset(
    [
        "AAPL",
        "TSLA",
        "AMZN",
        "MSFT",
        "NVDA",
        "GOOGL",
        "META",
        "NFLX",
        "JPM",
        "V",
        "BAC",
        "PYPL",
        "DIS",
        "T",
        "PFE",
        "COST",
        "INTC",
        "KO",
        "TGT",
        "NKE",
        "SPY",
        "BA",
        "BABA",
        "XOM",
        "WMT",
        "GE",
        "CSCO",
        "VZ",
        "JNJ",
        "CVX",
        "PLTR",
        "SQ",
        "SHOP",
        "SBUX",
        "SOFI",
        "HOOD",
        "RBLX",
        "SNAP",
        "AMD",
        "UBER",
        "FDX",
        "ABBV",
        "ETSY",
        "MRNA",
        "LMT",
        "GM",
        "F",
        "LCID",
        "CCL",
        "DAL",
        "UAL",
        "AAL",
        "TSM",
        "SONY",
        "ET",
        "MRO",
        "COIN",
        "RIVN",
        "RIOT",
        "CPRX",
        "VWO",
        "SPYG",
        "NOK",
        "ROKU",
        "VIAC",
        "ATVI",
        "BIDU",
        "DOCU",
        "ZM",
        "PINS",
        "TLRY",
        "WBA",
        "MGM",
        "NIO",
        "C",
        "GS",
        "WFC",
        "ADBE",
        "PEP",
        "UNH",
        "CARR",
        "HCA",
        "TWTR",
        "BILI",
        "SIRI",
        "FUBO",
        "RKT",
    ]
)

# The endpoints that hold to that list on the Free plan: the statements, the daily prices, the dividends, the
# quote and the ratios. Others cover more tickers (the profile of IBM or ORCL is answered on the Free plan),
# so a request to those is made and its refusal is kept per endpoint.
FREE_PLAN_LIST_ENDPOINTS = (
    "/stable/income-statement",
    "/stable/balance-sheet-statement",
    "/stable/cash-flow-statement",
    "/stable/historical-price-eod/",
    "/stable/dividends",
    "/stable/quote",
    "/stable/key-metrics",
    "/stable/ratios",
)

# The endpoints the Free plan does not include, each with the plan that does (FinancialModelingPrep's pricing
# table, with the refusals of a Free key confirmed for the first sixteen). A request to one is never made on a
# key known to be on the Free plan. "paid" is an endpoint the Free key was refused but the table does not list.
FREE_PLAN_RESTRICTED_ENDPOINTS = {
    "/stable/batch-quote": "Premium",
    "/stable/earning-call-transcript-dates": "Ultimate",
    "/stable/economic-calendar": "Starter",
    "/stable/esg-ratings": "Ultimate",
    "/stable/etf/holdings": "Ultimate",
    "/stable/etf/info": "Starter",
    "/stable/etf/sector-weightings": "Starter",
    "/stable/financial-statement-symbol-list": "Starter",
    "/stable/insider-trading/statistics": "Starter",
    "/stable/institutional-ownership/symbol-positions-summary": "Ultimate",
    "/stable/ipos-calendar": "Starter",
    "/stable/news/press-releases": "Premium",
    "/stable/news/stock": "Starter",
    "/stable/price-target-news": "paid",
    "/stable/sp500-constituent": "Premium",
    "/stable/stock-list": "Starter",
    "/stable/esg-benchmark": "Ultimate",
    "/stable/esg-search": "Ultimate",
    "/stable/etf/asset-exposure": "Ultimate",
    "/stable/etf/country-weightings": "Starter",
    "/stable/funds/disclosure-holders-latest": "Ultimate",
    "/stable/institutional-ownership/extract-analytics/holder": "Ultimate",
    "/stable/earning-call-transcript": "Ultimate",
    "/stable/transcripts-dates-by-symbol": "Ultimate",
    "/stable/search-transcripts": "Ultimate",
    "/stable/ipos-disclosure": "Starter",
    "/stable/ipos-prospectus": "Starter",
    "/stable/news/stock-latest": "Starter",
    "/stable/news/press-releases-latest": "Premium",
    "/stable/news/general-latest": "Starter",
    "/stable/news/crypto": "Starter",
    "/stable/news/crypto-latest": "Starter",
    "/stable/news/forex": "Starter",
    "/stable/news/forex-latest": "Starter",
    "/stable/search-stock-news": "Starter",
    "/stable/search-crypto-news": "Starter",
    "/stable/search-forex-news": "Starter",
    "/stable/search-press-releases": "Premium",
    "/stable/search-mergers-acquisitions": "Premium",
    "/stable/delisted-companies": "Premium",
    "/stable/company-symbols-list": "Starter",
    "/stable/search-company-screener": "Starter",
    "/stable/company-screener": "Starter",
    "/stable/senate-trading": "Starter",
    "/stable/house-trading": "Starter",
    "/stable/sp-500": "Premium",
    "/stable/nasdaq": "Premium",
    "/stable/dow-jones": "Premium",
    "/stable/historical-sp-500": "Premium",
    "/stable/historical-nasdaq": "Premium",
    "/stable/historical-dow-jones": "Premium",
    "/stable/cot-report": "Premium",
    "/stable/commitment-of-traders-report": "Premium",
    "/stable/acquisition-of-beneficial-ownership": "Starter",
    "/stable/intraday-1-min": "Premium",
    "/stable/intraday-5-min": "Starter",
    "/stable/intraday-15-min": "Starter",
    "/stable/intraday-30-min": "Starter",
    "/stable/intraday-1-hour": "Starter",
    "/stable/intraday-4-hour": "Starter",
}

# The tickers named in a message about a ticker the Free plan does not cover.
FREE_PLAN_EXAMPLES = "AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA and META"


def plan_for_restricted_endpoint(url: str) -> str | None:
    """
    The plan that includes an endpoint the Free plan does not.

    Args:
        url (str): The request URL.

    Returns:
        str | None: The cheapest plan with the endpoint, or None for an endpoint the Free plan includes.
    """
    return FREE_PLAN_RESTRICTED_ENDPOINTS.get(urlparse(url).path)


def is_listed_outside_us(ticker: str) -> bool:
    """
    Whether a ticker is written with the suffix of an exchange outside the US (ASML.AS, BP.L, SHOP.TO).

    The company profile of the Free plan covers US exchanges only. FinancialModelingPrep writes a US
    share class with a dash (BRK-B), so a dot in a symbol is an exchange suffix.

    Args:
        ticker (str): The ticker.

    Returns:
        bool: True when the ticker carries an exchange suffix.
    """
    return "." in ticker.strip("^")


def follows_free_plan_list(url: str) -> bool:
    """
    Whether the endpoint of a request covers only the tickers of the Free plan list.

    Args:
        url (str): The request URL.

    Returns:
        bool: True for the statements, daily prices, dividends, quote and ratios.
    """
    return any(endpoint in url for endpoint in FREE_PLAN_LIST_ENDPOINTS)


def is_covered_by_free_plan(ticker: str) -> bool:
    """
    Whether the Free plan of FinancialModelingPrep covers a ticker.

    Args:
        ticker (str): The ticker symbol.

    Returns:
        bool: True when the ticker is one of FREE_PLAN_TICKERS.
    """
    return ticker.upper() in FREE_PLAN_TICKERS
