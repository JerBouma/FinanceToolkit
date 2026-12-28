"""Plan Module"""

__docformat__ = "google"

from datetime import datetime, timedelta
from urllib.parse import parse_qs, urlparse

from financetoolkit import currencies_model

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
FREE_PLAN_LIST_ENDPOINTS = frozenset(
    {
        "/stable/aftermarket-quote",
        "/stable/aftermarket-trade",
        "/stable/analyst-estimates",
        "/stable/balance-sheet-statement",
        "/stable/balance-sheet-statement-as-reported",
        "/stable/balance-sheet-statement-growth",
        "/stable/cash-flow-statement",
        "/stable/cash-flow-statement-as-reported",
        "/stable/cash-flow-statement-growth",
        "/stable/custom-discounted-cash-flow",
        "/stable/custom-levered-discounted-cash-flow",
        "/stable/discounted-cash-flow",
        "/stable/dividends",
        "/stable/earnings",
        "/stable/employee-count",
        "/stable/enterprise-values",
        "/stable/financial-growth",
        "/stable/financial-reports-json",
        "/stable/financial-reports-xlsx",
        "/stable/financial-scores",
        "/stable/financial-statement-full-as-reported",
        "/stable/governance-executive-compensation",
        "/stable/grades",
        "/stable/grades-consensus",
        "/stable/grades-historical",
        "/stable/historical-employee-count",
        "/stable/historical-market-capitalization",
        "/stable/income-statement",
        "/stable/income-statement-as-reported",
        "/stable/income-statement-growth",
        "/stable/key-executives",
        "/stable/key-metrics",
        "/stable/key-metrics-ttm",
        "/stable/levered-discounted-cash-flow",
        "/stable/market-capitalization",
        "/stable/owner-earnings",
        "/stable/price-target-consensus",
        "/stable/price-target-summary",
        "/stable/quote",
        "/stable/quote-short",
        "/stable/ratings-historical",
        "/stable/ratings-snapshot",
        "/stable/ratios",
        "/stable/ratios-ttm",
        "/stable/revenue-geographic-segmentation",
        "/stable/revenue-product-segmentation",
        "/stable/shares-float",
        "/stable/splits",
        "/stable/stock-price-change",
    }
)
FREE_PLAN_LIST_PREFIXES = ("/stable/historical-price-eod/",)

# The endpoints among them that also answer an index, currency pair, coin or commodity on the Free plan
# (^GSPC, EURUSD, BTCUSD, GCUSD). Not every one is included (^TNX, GBPJPY and CLUSD are refused) and no list of
# them is published, so they are requested and a refusal is kept per endpoint.
FREE_PLAN_MARKET_ENDPOINTS = frozenset(
    {
        "/stable/historical-price-eod/full",
        "/stable/quote",
        "/stable/stock-price-change",
    }
)

# The Treasury yields behind the risk-free rate, which the Free plan refuses. Every session needs them, so they
# are not requested on it.
FREE_PLAN_REFUSED_INDICES = frozenset({"^IRX", "^FVX", "^TNX", "^TYX"})

# The endpoints the Free plan does not include, each with the cheapest plan that does, as FinancialModelingPrep's
# pricing table lists them (sixteen of them were also refused for a Free key). A request to one is never made on
# a key known to be on the Free plan. "paid" is an endpoint a Free key was refused that the table does not list.
FREE_PLAN_RESTRICTED_ENDPOINTS = {
    "/stable/acquisition-of-beneficial-ownership": "Starter",
    "/stable/actively-trading-list": "Starter",
    "/stable/all-industry-classification": "Starter",
    "/stable/available-countries": "Starter",
    "/stable/available-exchanges": "Starter",
    "/stable/available-industries": "Starter",
    "/stable/available-sectors": "Starter",
    "/stable/balance-sheet-statement-bulk": "Ultimate",
    "/stable/balance-sheet-statement-growth-bulk": "Ultimate",
    "/stable/balance-sheet-statement-ttm": "Ultimate",
    "/stable/batch-aftermarket-quote": "Premium",
    "/stable/batch-aftermarket-trade": "Premium",
    "/stable/batch-commodity-quotes": "Ultimate",
    "/stable/batch-crypto-quotes": "Ultimate",
    "/stable/batch-forex-quotes": "Ultimate",
    "/stable/batch-index-quotes": "Ultimate",
    "/stable/batch-quote": "Premium",
    "/stable/cash-flow-statement-bulk": "Ultimate",
    "/stable/cash-flow-statement-growth-bulk": "Ultimate",
    "/stable/cash-flow-statement-ttm": "Ultimate",
    "/stable/cik-list": "Starter",
    "/stable/commitment-of-traders-list": "Premium",
    "/stable/commitment-of-traders-report": "Premium",
    "/stable/company-screener": "Starter",
    "/stable/company-symbols-list": "Starter",
    "/stable/cot-report": "Premium",
    "/stable/dow-jones": "Premium",
    "/stable/dowjones-constituent": "Premium",
    "/stable/earning-call-transcript": "Ultimate",
    "/stable/earning-call-transcript-dates": "Ultimate",
    "/stable/earnings-surprises-bulk": "Ultimate",
    "/stable/earnings-transcript-list": "Ultimate",
    "/stable/economic-calendar": "Starter",
    "/stable/eod-bulk": "Ultimate",
    "/stable/esg-benchmark": "Ultimate",
    "/stable/esg-disclosures": "Ultimate",
    "/stable/esg-ratings": "Ultimate",
    "/stable/esg-search": "Ultimate",
    "/stable/etf-holder-bulk": "Ultimate",
    "/stable/etf-list": "Starter",
    "/stable/etf/asset-exposure": "Ultimate",
    "/stable/etf/country-weightings": "Starter",
    "/stable/etf/holdings": "Ultimate",
    "/stable/etf/info": "Starter",
    "/stable/etf/sector-weightings": "Starter",
    "/stable/etfs-list": "Starter",
    "/stable/executive-compensation-benchmark": "Premium",
    "/stable/financial-statement-symbol-list": "Starter",
    "/stable/funds/disclosure": "Ultimate",
    "/stable/funds/disclosure-holders-latest": "Ultimate",
    "/stable/governance-executive-compensation-benchmark": "Premium",
    "/stable/historical-chart/15min": "Starter",
    "/stable/historical-chart/1hour": "Starter",
    "/stable/historical-chart/1min": "Premium",
    "/stable/historical-chart/30min": "Starter",
    "/stable/historical-chart/4hour": "Starter",
    "/stable/historical-chart/5min": "Starter",
    "/stable/historical-dow-jones": "Premium",
    "/stable/historical-dowjones-constituent": "Premium",
    "/stable/historical-nasdaq": "Premium",
    "/stable/historical-nasdaq-constituent": "Premium",
    "/stable/historical-sp-500": "Premium",
    "/stable/house-trading": "Starter",
    "/stable/income-statement-bulk": "Ultimate",
    "/stable/income-statement-growth-bulk": "Ultimate",
    "/stable/income-statement-ttm": "Ultimate",
    "/stable/industry-classification-search": "Starter",
    "/stable/insider-trading/search": "Starter",
    "/stable/insider-trading/statistics": "Starter",
    "/stable/institutional-ownership/dates": "Ultimate",
    "/stable/institutional-ownership/extract": "Ultimate",
    "/stable/institutional-ownership/extract-analytics/holder": "Ultimate",
    "/stable/institutional-ownership/holder-industry-breakdown": "Ultimate",
    "/stable/institutional-ownership/holder-performance-summary": "Ultimate",
    "/stable/institutional-ownership/symbol-positions-summary": "Ultimate",
    "/stable/intraday-1-hour": "Starter",
    "/stable/intraday-1-min": "Premium",
    "/stable/intraday-15-min": "Starter",
    "/stable/intraday-30-min": "Starter",
    "/stable/intraday-4-hour": "Starter",
    "/stable/intraday-5-min": "Starter",
    "/stable/ipos-calendar": "Starter",
    "/stable/ipos-disclosure": "Starter",
    "/stable/ipos-prospectus": "Starter",
    "/stable/key-metrics-ttm-bulk": "Ultimate",
    "/stable/latest-financial-statements": "Ultimate",
    "/stable/nasdaq": "Premium",
    "/stable/news/crypto": "Starter",
    "/stable/news/crypto-latest": "Starter",
    "/stable/news/forex": "Starter",
    "/stable/news/forex-latest": "Starter",
    "/stable/news/general-latest": "Starter",
    "/stable/news/press-releases": "Premium",
    "/stable/news/press-releases-latest": "Premium",
    "/stable/news/stock": "Starter",
    "/stable/news/stock-latest": "Starter",
    "/stable/price-target-news": "paid",
    "/stable/price-target-summary-bulk": "Ultimate",
    "/stable/ratios-ttm-bulk": "Ultimate",
    "/stable/search-company-screener": "Starter",
    "/stable/search-crypto-news": "Starter",
    "/stable/search-forex-news": "Starter",
    "/stable/search-mergers-acquisitions": "Premium",
    "/stable/search-press-releases": "Premium",
    "/stable/search-stock-news": "Starter",
    "/stable/search-transcripts": "Ultimate",
    "/stable/senate-net-worth": "Premium",
    "/stable/senate-net-worth-aggregated": "Premium",
    "/stable/senate-positions": "Premium",
    "/stable/senate-profile": "Premium",
    "/stable/senate-trading": "Starter",
    "/stable/sp-500": "Premium",
    "/stable/sp500-constituent": "Premium",
    "/stable/stock-list": "Starter",
    "/stable/symbol-change": "Starter",
    "/stable/technical-indicators/adx": "Starter",
    "/stable/technical-indicators/dema": "Starter",
    "/stable/technical-indicators/ema": "Starter",
    "/stable/technical-indicators/rsi": "Starter",
    "/stable/technical-indicators/sma": "Starter",
    "/stable/technical-indicators/standarddeviation": "Starter",
    "/stable/transcripts-dates-by-symbol": "Ultimate",
}

# The tickers named in a message about a ticker the Free plan does not cover.
FREE_PLAN_EXAMPLES = "AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA and META"


# How far back the Free plan reaches with the from parameter of an endpoint (a month, or a year), and the
# plan that reaches further (the documentation's limitations of the from parameter).
FREE_PLAN_HISTORY_DAYS = {
    "/stable/dividends-calendar": (31, "Starter"),
    "/stable/earnings-calendar": (31, "Starter"),
    "/stable/splits-calendar": (31, "Starter"),
    "/stable/historical-market-capitalization": (31, "Starter"),
    "/stable/sec-filings-8k": (31, "Starter"),
    "/stable/sec-filings-financials": (31, "Starter"),
    "/stable/sec-filings-search/form-type": (31, "Starter"),
    "/stable/sec-filings-search/cik": (365, "Starter"),
    "/stable/sec-filings-search/symbol": (365, "Starter"),
}


def plan_for_longer_history(url: str, today: datetime | None = None) -> str | None:
    """
    The plan that includes the history a request asks for, when the Free plan does not reach that far.

    Args:
        url (str): The request URL.
        today (datetime, optional): The current date. Defaults to None, which is now.

    Returns:
        str | None: The cheapest plan with that history, or None when the Free plan covers it.
    """
    limit = FREE_PLAN_HISTORY_DAYS.get(urlparse(url).path)
    start = parse_qs(urlparse(url).query).get("from", [""])[0]

    if limit is None or not start:
        return None

    try:
        first_day = datetime.strptime(start[:10], "%Y-%m-%d")
    except ValueError:
        return None

    days, plan = limit

    return (
        plan if first_day < (today or datetime.now()) - timedelta(days=days) else None
    )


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
        bool: True for the statements, prices, quotes, ratios, estimates and other endpoints limited to that
            list, except for the price and quote of an index, currency pair, coin or commodity.
    """
    path = urlparse(url).path
    symbol = parse_qs(urlparse(url).query).get("symbol", [""])[0]

    if (
        path in FREE_PLAN_MARKET_ENDPOINTS
        and symbol.upper() not in FREE_PLAN_REFUSED_INDICES
        and currencies_model.is_index_or_pair(symbol)
    ):
        return False

    return path in FREE_PLAN_LIST_ENDPOINTS or path.startswith(FREE_PLAN_LIST_PREFIXES)


def is_covered_by_free_plan(ticker: str) -> bool:
    """
    Whether the Free plan of FinancialModelingPrep covers a ticker.

    Args:
        ticker (str): The ticker symbol.

    Returns:
        bool: True when the ticker is one of FREE_PLAN_TICKERS.
    """
    return ticker.upper() in FREE_PLAN_TICKERS
