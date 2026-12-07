"""Discovery Model Tests"""

import pandas as pd
import pytest

from financetoolkit.discovery import discovery_model
from financetoolkit.utilities.error_model import InvalidArgumentError


@pytest.fixture(name="responses")
def fixture_responses(monkeypatch):
    """Answer the search and quote endpoints offline, recording every URL."""
    requested: list[str] = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        requested.append(url)

        if "/search-isin" in url:
            # Ranked by market capitalisation in each listing's own currency.
            return pd.DataFrame(
                {
                    "symbol": ["AAPL.MX", "APC.DE", "AAPL"],
                    "name": "Apple Inc.",
                    "isin": "US0378331005",
                    "marketCap": [91e12, 4.4e12, 4.9e12],
                }
            )
        if "/batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["AAPL.MX", "APC.DE", "AAPL"],
                    "exchange": ["MEX", "XETRA", "NASDAQ"],
                    "volume": [8298, 46309, 37881199],
                }
            )

        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    return requested


def test_an_isin_is_searched_as_an_isin_and_its_primary_listing_comes_first(responses):
    listings = discovery_model.get_instruments(
        api_key="KEY", query="US0378331005", search_method="isin"
    )

    # Asked with `query`, the endpoint answers with Apple whatever the ISIN.
    assert "search-isin?isin=US0378331005&" in responses[0]
    assert list(listings.index) == ["AAPL", "APC.DE", "AAPL.MX"]
    assert listings.loc["AAPL", "Exchange Code"] == "NASDAQ"


def test_an_unknown_search_method_is_refused(responses):
    with pytest.raises(InvalidArgumentError, match="search_method must be one of"):
        discovery_model.get_instruments(
            api_key="KEY", query="X", search_method="ticker"
        )

    assert responses == []


@pytest.fixture(name="screener")
def fixture_screener(monkeypatch):
    """Answer the screener, exchange and exchange rate endpoints offline."""

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/company-screener" in url:
            return pd.DataFrame(
                {
                    "symbol": ["INGS.TO", "INGA.AS", "ING", "AEH", "SMALL.T"],
                    "companyName": [
                        "ING Groep N.V.",
                        "ING Groep N.V.",
                        "ING Groep N.V.",
                        "Aegon N.V. PRP CP SEC 6.375",
                        "Small Japanese Co.",
                    ],
                    "marketCap": [117e9, 84.6e9, 95.3e9, 52e9, 1.5e12],
                    "exchangeShortName": ["TSX", "AMS", "NYSE", "NYSE", "JPX"],
                    "volume": [10_000, 500_000, 100_000, 1_000, 5_000],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {
                    "exchange": ["TSX", "AMS", "NYSE", "JPX"],
                    "countryCode": ["CA", "NL", "US", "JP"],
                }
            )
        if "/batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["CADUSD", "EURUSD", "JPYUSD"],
                    "price": [0.70, 1.12, 0.0065],
                }
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)


def test_the_screener_ranks_and_bounds_market_caps_in_dollars(screener):  # noqa: ARG001
    listings = discovery_model.get_stock_screener(api_key="KEY", market_cap_higher=50e9)

    # 117 billion Canadian dollars is less than 95 billion US dollars, 1.5 trillion yen is
    # below the bound and the perpetual has no market cap of its own.
    assert list(listings.index) == ["ING", "INGA.AS", "INGS.TO"]
    assert listings.loc["INGS.TO", "Currency"] == "CAD"
    assert listings.loc["INGS.TO", "Market Cap (USD)"] == pytest.approx(81.9e9)


def test_the_screener_can_keep_one_listing_per_company(screener):  # noqa: ARG001
    listings = discovery_model.get_stock_screener(api_key="KEY", primary_only=True)

    assert "INGA.AS" in listings.index
    assert not {"ING", "INGS.TO"} & set(listings.index)


def test_a_company_keeps_the_market_cap_and_listing_of_its_home_exchange(monkeypatch):
    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/company-screener" in url:
            # A CEDEAR in Buenos Aires trades in fractions of a share: more volume, and a
            # market cap far too large.
            return pd.DataFrame(
                {
                    "symbol": ["AMD.BA", "AMD"],
                    "companyName": ["Advanced Micro Devices, Inc."] * 2,
                    "marketCap": [1.0e15, 400e9],
                    "exchangeShortName": ["BUE", "NASDAQ"],
                    "country": ["US", "US"],
                    "volume": [9_000_000, 40_000],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {"exchange": ["BUE", "NASDAQ"], "countryCode": ["AR", "US"]}
            )
        if "/batch-quote" in url:
            return pd.DataFrame({"symbol": ["ARSUSD"], "price": [0.001]})
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    every_listing = discovery_model.get_stock_screener(api_key="KEY")
    primary = discovery_model.get_stock_screener(api_key="KEY", primary_only=True)

    assert (every_listing["Market Cap (USD)"] == 400e9).all()
    assert list(primary.index) == ["AMD"]
    assert "_home_listing" not in primary.columns


def test_the_screener_takes_country_names_and_screens_stocks_only(monkeypatch):
    urls = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        urls.append(url)
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    discovery_model.get_stock_screener(api_key="KEY", country="Netherlands")
    discovery_model.get_stock_screener(api_key="KEY", country="UK", is_etf=True)

    assert (
        "country=NL" in urls[0]
        and "isEtf=false" in urls[0]
        and "isFund=false" in urls[0]
    )
    assert "country=GB" in urls[1] and "isEtf=true" in urls[1]


def test_insider_trades_of_a_date_are_filtered_locally(monkeypatch):
    pages = {
        0: [("2026-10-23", "A"), ("2026-10-22", "B")],
        1: [("2026-10-21", "C"), ("2026-10-20", "D")],
    }
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        page = int(url.split("page=")[1].split("&")[0])
        rows = pages.get(page, [])
        return pd.DataFrame(
            {"symbol": [row[1] for row in rows], "filingDate": [row[0] for row in rows]}
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    trades = discovery_model.get_insider_trading_latest(
        api_key="KEY", date="2026-10-21"
    )

    # The endpoint ignores a date, so pages are read until it has passed.
    assert list(trades.index) == ["C"]
    assert len(requested) == 2  # noqa: PLR2004


def test_sector_changes_are_decimals(monkeypatch):
    def fake(url, user_subscription="Free"):  # noqa: ARG001
        assert "exchange=NYSE" in url
        return pd.DataFrame(
            {
                "date": ["2026-10-23"],
                "sector": ["Energy"],
                "exchange": ["NYSE"],
                "averageChange": [1.25],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    snapshot = discovery_model.get_sector_performance(
        api_key="KEY", date="2026-10-23", exchange="NYSE"
    )

    assert snapshot.loc["Energy", "Average Change"] == pytest.approx(0.0125)


@pytest.mark.parametrize(
    ("function", "ascending"),
    [
        (discovery_model.get_biggest_gainers, False),
        (discovery_model.get_biggest_losers, True),
        (discovery_model.get_most_active_stocks, None),
    ],
)
def test_movers_changes_are_decimals(monkeypatch, function, ascending):
    def fake(url, user_subscription="Free"):  # noqa: ARG001
        return pd.DataFrame(
            {
                "symbol": ["A", "B"],
                "name": ["A Inc.", "B Inc."],
                "price": [10.0, 20.0],
                "change": [1.0, -2.0],
                "changesPercentage": [11.1111, -9.0909],
                "exchange": ["NASDAQ", "NYSE"],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    movers = function(api_key="KEY")

    assert movers.loc["A", "Change %"] == pytest.approx(0.111111)
    assert movers.loc["B", "Change %"] == pytest.approx(-0.090909)

    if ascending is not None:
        assert movers["Change %"].is_monotonic_increasing == ascending


def test_free_float_of_all_stocks_is_a_decimal(monkeypatch):
    def fake(url, user_subscription="Free"):  # noqa: ARG001
        return pd.DataFrame(
            {
                "symbol": ["INDI"],
                "date": ["2026-10-07 22:37:55"],
                "freeFloat": [98.543],
                "floatShares": [2.0821e08],
                "outstandingShares": [2.11289e08],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    shares_float = discovery_model.get_stock_shares_float(api_key="KEY")

    assert shares_float.loc["INDI", "Free Float"] == pytest.approx(0.98543)


def test_index_constituents(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        return pd.DataFrame(
            {
                "symbol": ["MSFT", "AAPL"],
                "name": ["Microsoft", "Apple"],
                "sector": ["Technology"] * 2,
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    constituents = discovery_model.get_index_constituents(
        api_key="KEY", index="Dow Jones"
    )

    assert "dowjones-constituent" in requested[0]
    assert list(constituents.index) == ["AAPL", "MSFT"]
    with pytest.raises(InvalidArgumentError, match="index must be one of"):
        discovery_model.get_index_constituents(api_key="KEY", index="DAX")


def test_the_screener_sends_fractional_bounds(monkeypatch):
    urls = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        urls.append(url)
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)
    discovery_model.get_stock_screener(
        api_key="KEY", beta_higher=0.8, beta_lower=1.5, dividend_higher=0.25
    )

    assert "betaMoreThan=0.8" in urls[0]
    assert "betaLowerThan=1.5" in urls[0]
    assert "dividendMoreThan=0.25" in urls[0]


def test_free_float_of_all_stocks_collects_every_page(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        page = int(url.split("page=")[1].split("&")[0])
        # Two full pages, a short one and then an empty one.
        size = {0: 5000, 1: 5000, 2: 1}.get(page, 0)
        if size == 0:
            return pd.DataFrame()
        return pd.DataFrame(
            {
                "symbol": [f"T{page}_{number}" for number in range(size)],
                "freeFloat": 50.0,
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    shares_float = discovery_model.get_stock_shares_float(api_key="KEY")

    assert len(requested) == 4
    assert all("/stable/shares-float-all" in url for url in requested)
    assert len(shares_float) == 2 * 5000 + 1


def test_free_float_of_all_stocks_stops_when_the_page_is_ignored(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        # The same page whatever page is asked for.
        return pd.DataFrame({"symbol": ["AAA", "BBB"], "freeFloat": 50.0})

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    shares_float = discovery_model.get_stock_shares_float(api_key="KEY")

    assert len(requested) == 2
    assert list(shares_float.index) == ["AAA", "BBB"]


def test_free_float_of_all_stocks_requests_at_most_the_page_cap(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        return pd.DataFrame({"symbol": [f"T{len(requested)}"], "freeFloat": 50.0})

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    discovery_model.get_stock_shares_float(api_key="KEY")

    assert len(requested) == discovery_model.SHARES_FLOAT_MAX_PAGES


def test_names_with_ampersands_are_sent_whole(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    discovery_model.get_instruments(api_key="KEY", query="AT&T")
    discovery_model.get_sector_performance(api_key="KEY", sector="Aerospace & Defense")

    assert "query=AT%26T&apikey=KEY" in requested[0]
    assert "sector=Aerospace%20%26%20Defense&" in requested[1]


def test_the_upper_market_cap_bound_is_sent_in_the_currency_of_the_listings(
    monkeypatch,
):
    urls = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        urls.append(url)
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {"exchange": ["JPX", "NYSE"], "countryCode": ["JP", "US"]}
            )
        if "/batch-quote" in url:
            return pd.DataFrame(
                {"symbol": ["CADUSD", "JPYUSD"], "price": [0.70, 0.005]}
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    def screener_url():
        return next(url for url in reversed(urls) if "/company-screener" in url)

    # One exchange: its currency, widened by the margin (1 billion dollars is 200 billion yen).
    discovery_model.get_stock_screener(
        api_key="KEY", market_cap_lower=1e9, exchange="JPX"
    )
    assert "marketCapLowerThan=400000000000" in screener_url()

    discovery_model.get_stock_screener(
        api_key="KEY", market_cap_lower=1e9, exchange="NYSE"
    )
    assert "marketCapLowerThan=2000000000" in screener_url()

    # The home listings of a country trade in its currency.
    discovery_model.get_stock_screener(
        api_key="KEY", market_cap_lower=1e9, country="Canada", primary_only=True
    )
    assert "marketCapLowerThan=2857142857" in screener_url()

    # Listings anywhere can trade in any currency, so the bound is applied afterwards only.
    discovery_model.get_stock_screener(
        api_key="KEY", market_cap_lower=1e9, country="Canada"
    )
    assert "marketCapLowerThan" not in screener_url()


def test_a_listing_in_the_united_kingdom_is_its_home_listing(monkeypatch):
    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/company-screener" in url:
            return pd.DataFrame(
                {
                    "symbol": ["SHEL", "SHEL.L"],
                    "companyName": ["Shell plc"] * 2,
                    "marketCap": [210e9, 155e9],
                    "exchangeShortName": ["NYSE", "LSE"],
                    "country": ["GB", "GB"],
                    "volume": [4_000_000, 1_000_000],
                }
            )
        if "/available-exchanges" in url:
            # The exchanges write the United Kingdom as UK.
            return pd.DataFrame(
                {"exchange": ["NYSE", "LSE"], "countryCode": ["US", "UK"]}
            )
        if "/batch-quote" in url:
            return pd.DataFrame({"symbol": ["GBPUSD"], "price": [1.26]})
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    every_listing = discovery_model.get_stock_screener(api_key="KEY")
    primary = discovery_model.get_stock_screener(api_key="KEY", primary_only=True)

    assert list(primary.index) == ["SHEL.L"]
    assert every_listing["Market Cap (USD)"].tolist() == pytest.approx([195.3e9] * 2)


def index_with_history(monkeypatch):
    """Today's two members (AAPL, NEW) and a log in which NEW replaced OLD and GONE left."""
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        if "historical-" in url:
            return pd.DataFrame(
                {
                    "date": pd.to_datetime(["2010-01-04", "2020-06-01", "2022-03-01"]),
                    "addedTicker": ["AAPL", "NEW", ""],
                    "addedSecurity": ["Apple", "New Co", ""],
                    "removedTicker": ["", "OLD", "GONE"],
                    "removedSecurity": ["", "Old Co", "Gone Co"],
                    "changeType": ["addition", "replacement", "removal"],
                    "reason": ["", "Acquired.", "Market capitalization change."],
                }
            )
        return pd.DataFrame(
            {
                "symbol": ["NEW", "AAPL"],
                "name": ["New Co", "Apple"],
                "sector": ["Technology"] * 2,
                "dateFirstAdded": ["2020-06-01", "1982-11-30"],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)
    return requested


def test_index_constituent_changes_are_dated_and_complete(monkeypatch):
    requested = index_with_history(monkeypatch)

    changes = discovery_model.get_index_constituent_changes(
        api_key="KEY", index="Dow Jones", start_date="2015-01-01"
    )

    # The endpoint is always asked for a range, as several fall back to old data without one.
    assert "historical-dowjones-constituent" in requested[0]
    assert "from=2015-01-01" in requested[0] and "&to=" in requested[0]
    assert list(changes.index) == ["2020-06-01", "2022-03-01"]
    assert changes.loc["2022-03-01", "Change Type"] == "Removal"
    assert pd.isna(changes.loc["2022-03-01", "Added Ticker"])


def test_the_members_on_a_past_date_undo_every_later_change(monkeypatch):
    index_with_history(monkeypatch)

    before = discovery_model.get_index_constituents(
        api_key="KEY", index="S&P 500", date="2015-01-01"
    )
    # A change takes effect on its own date.
    on_change = discovery_model.get_index_constituents(
        api_key="KEY", index="S&P 500", date="2020-06-01"
    )

    assert list(before.index) == ["AAPL", "GONE", "OLD"]
    assert before.loc["OLD", "Name"] == "Old Co"
    assert before.loc["OLD", "Date Removed"] == "2020-06-01"
    assert before.loc["GONE", "Date Removed"] == "2022-03-01"
    assert pd.isna(before.loc["AAPL", "Date Removed"])
    assert before.loc["AAPL", "Date Added"] == "2010-01-04"
    assert list(on_change.index) == ["AAPL", "GONE", "NEW"]
    assert on_change.loc["NEW", "Sector"] == "Technology"


def test_the_members_before_the_log_starts_are_not_guessed(monkeypatch):
    index_with_history(monkeypatch)

    with pytest.raises(ValueError, match="recorded from 2010-01-04"):
        discovery_model.get_index_constituents(
            api_key="KEY", index="S&P 500", date="2000-01-01"
        )


def test_get_sectors_performance_returns_decimals_by_day(monkeypatch):
    requested: list[str] = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        requested.append(url)
        if "sector=Technology" in url:
            return pd.DataFrame(
                {
                    "date": ["2024-01-03", "2024-01-02"],
                    "sector": "Technology",
                    "averageChange": [-1.5, 2.0],
                }
            )
        if "sector=Energy" in url:
            return pd.DataFrame(
                {"date": ["2024-01-02"], "sector": "Energy", "averageChange": [0.25]}
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    result = discovery_model.get_sectors_performance(
        "key", start_date="2024-01-01", end_date="2024-01-31"
    )

    # One request per sector, each over the requested range (some endpoints answer
    # with old data without one), and the changes are percentages turned into decimals.
    assert len(requested) == len(discovery_model.FMP_SECTORS)
    assert all("&from=2024-01-01&to=2024-01-31" in url for url in requested)
    assert list(result.columns) == ["Energy", "Technology"]
    # Dated like the history of one sector, so the two can be joined.
    assert isinstance(result.index, pd.DatetimeIndex) and result.index.name == "Date"
    assert list(result.index) == list(pd.to_datetime(["2024-01-02", "2024-01-03"]))
    assert result.loc["2024-01-02", "Technology"] == pytest.approx(0.02)
    assert result.loc["2024-01-03", "Technology"] == pytest.approx(-0.015)
    assert result.loc["2024-01-02", "Energy"] == pytest.approx(0.0025)
    assert pd.isna(result.loc["2024-01-03", "Energy"])


def test_get_sectors_performance_without_any_data_is_empty(monkeypatch):
    monkeypatch.setattr(
        discovery_model,
        "get_cached_financial_data",
        lambda url, user_subscription="Free": pd.DataFrame(),  # noqa: ARG005
    )

    assert discovery_model.get_sectors_performance("key").empty


@pytest.mark.parametrize(
    ("function", "endpoint", "row"),
    [
        (
            "get_crypto_list",
            "cryptocurrency-list",
            {"symbol": "BTCUSD", "name": "Bitcoin", "exchange": "CCC"},
        ),
        (
            "get_index_list",
            "index-list",
            {
                "symbol": "^GSPC",
                "name": "S&P 500",
                "currency": "USD",
                "exchange": "SNP",
            },
        ),
    ],
)
def test_instrument_lists_are_indexed_by_symbol(monkeypatch, function, endpoint, row):
    requested: list[str] = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        return pd.DataFrame([row, {**row, "symbol": "AAA", "name": "First"}])

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    result = getattr(discovery_model, function)("key")

    assert f"/stable/{endpoint}?" in requested[0]
    assert result.index.name == "Symbol"
    assert list(result.index) == sorted(["AAA", row["symbol"]])
    assert result.loc[row["symbol"], "Name"] == row["name"]
    assert result.loc[row["symbol"], "Exchange"] == row["exchange"]


def _calendar_responses(monkeypatch, releases_per_range=None):
    """Answer the earnings calendar, quote, exchange and screener endpoints offline."""
    requested: list[str] = []
    releases = pd.DataFrame(
        {
            "symbol": ["CSCO", "CIS.DE", "SIE.DE", "SIEGY", "TINY"],
            "date": [
                "2026-11-12",
                "2026-11-12",
                "2026-11-12",
                "2026-11-12",
                "2026-11-11",
            ],
            "epsEstimated": [1.32, 1.19, 2.86, 1.43, 0.1],
            "revenueEstimated": [18.1e9, 16.2e9, 23.2e9, 26.1e9, 1e6],
        }
    )

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        requested.append(url)

        if "/earnings-calendar" in url:
            if releases_per_range is not None:
                return releases_per_range(url)
            return releases
        if "/batch-quote" in url and "EURUSD" in url:
            return pd.DataFrame({"symbol": ["EURUSD"], "price": [1.1]})
        if "/batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["CSCO", "CIS.DE", "SIE.DE", "SIEGY", "TINY"],
                    "name": [
                        "Cisco Systems, Inc.",
                        "Cisco Systems, Inc.",
                        "Siemens Aktiengesellschaft",
                        "Siemens AG Sponsored ADR",
                        "Tiny Corp.",
                    ],
                    "exchange": ["NASDAQ", "XETRA", "XETRA", "OTC", "NASDAQ"],
                    # The depositary receipt reports a market cap far off the company's.
                    "marketCap": [370e9, 340e9, 200e9, 900e9, 50e6],
                    "price": [93.0, 80.0, 250.0, 125.0, 2.0],
                    "volume": [20e6, 1e4, 1e6, 1e5, 1e5],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {
                    "exchange": ["NASDAQ", "XETRA", "OTC"],
                    "countryCode": ["US", "DE", "US"],
                }
            )
        if "/company-screener" in url:
            return pd.DataFrame(
                {
                    "symbol": ["SIE.DE", "SIEGY"],
                    "companyName": "Siemens AG",
                    "marketCap": [200e9, 220e9],
                    "exchangeShortName": ["XETRA", "OTC"],
                    "country": "DE",
                }
            )

        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    return requested


def test_the_earnings_calendar_ranks_companies_by_their_primary_listing(monkeypatch):
    _calendar_responses(monkeypatch)

    calendar = discovery_model.get_earnings_calendar(
        "KEY", "2026-11-09", "2026-11-13", primary_only=True, sort_by="market_cap"
    )

    # One row per company, its most traded listing, largest first.
    assert list(calendar.index) == ["CSCO", "SIE.DE", "TINY"]
    # The depositary receipt's market cap is not the company's.
    assert calendar.loc["SIE.DE", "Market Cap (USD)"] == pytest.approx(220e9)


def test_every_listing_has_the_market_cap_of_the_primary_listing(monkeypatch):
    _calendar_responses(monkeypatch)

    calendar = discovery_model.get_earnings_calendar("KEY", "2026-11-09", "2026-11-13")

    assert list(calendar.index) == ["TINY", "CIS.DE", "CSCO", "SIE.DE", "SIEGY"]
    assert calendar.loc["CIS.DE", "Market Cap (USD)"] == pytest.approx(370e9)
    assert calendar.loc["SIEGY", "Market Cap (USD)"] == pytest.approx(220e9)


def test_the_earnings_calendar_filters_by_size_country_and_exchange(monkeypatch):
    _calendar_responses(monkeypatch)

    def symbols(**filters):
        return set(
            discovery_model.get_earnings_calendar(
                "KEY", "2026-11-09", "2026-11-13", **filters
            ).index
        )

    assert symbols(min_market_cap=1e9) == {"CSCO", "CIS.DE", "SIE.DE", "SIEGY"}
    # The country of the company, so a German company's listing abroad is kept.
    assert symbols(country="Germany") == {"SIE.DE", "SIEGY"}
    assert symbols(exchange="xetra") == {"CIS.DE", "SIE.DE"}


def test_the_earnings_calendar_splits_a_range_that_reaches_the_limit(monkeypatch):
    def releases(url):
        start = url.split("from=")[1][:10]
        end = url.split("to=")[1][:10]
        days = pd.date_range(start, end)
        if len(days) == 5:
            # The whole week reaches the limit and keeps only its latest releases.
            return pd.DataFrame(
                {
                    "symbol": [
                        f"X{i}" for i in range(discovery_model.EARNINGS_CALENDAR_LIMIT)
                    ],
                    "date": end,
                }
            )
        return pd.DataFrame(
            {
                "symbol": [f"S{day:%d}" for day in days],
                "date": [f"{day:%Y-%m-%d}" for day in days],
            }
        )

    requested = _calendar_responses(monkeypatch, releases)

    calendar = discovery_model.get_earnings_calendar("KEY", "2026-11-09", "2026-11-13")

    # The week in two halves, plus the week before and the week after it that decide
    # the primary listings.
    ranges = [url for url in requested if "/earnings-calendar" in url]
    assert len(ranges) == 5
    assert sorted(calendar.index) == ["S09", "S10", "S11", "S12", "S13"]


def test_the_earnings_calendar_always_asks_for_a_range(monkeypatch):
    requested = _calendar_responses(monkeypatch)

    discovery_model.get_earnings_calendar("KEY", end_date="2026-11-13")

    assert any("from=2026-11-06&to=2026-11-13" in url for url in requested)


def test_a_listing_abroad_dated_after_the_home_release_is_not_primary(monkeypatch):
    # Berkshire Hathaway reported on Saturday 7 November in New York; its Frankfurt listing
    # shows the release on Monday 9 November, the first day of the range.
    def releases(url):
        start = pd.Timestamp(url.split("from=")[1][:10])
        end = pd.Timestamp(url.split("to=")[1][:10])
        calendar = pd.DataFrame(
            {
                "symbol": ["BRK-B", "BRYN.DE", "CSCO"],
                "date": ["2026-11-07", "2026-11-09", "2026-11-12"],
            }
        )
        return calendar[pd.to_datetime(calendar["date"]).between(start, end)]

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/earnings-calendar" in url:
            return releases(url)
        if "/batch-quote" in url and "EURUSD" in url:
            return pd.DataFrame({"symbol": ["EURUSD"], "price": [1.1]})
        if "/batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["BRK-B", "BRYN.DE", "CSCO"],
                    "name": [
                        "Berkshire Hathaway Inc.",
                        "Berkshire Hathaway Inc.",
                        "Cisco Systems, Inc.",
                    ],
                    "exchange": ["NYSE", "XETRA", "NASDAQ"],
                    "marketCap": [1.2e12, 1.0e12, 370e9],
                    "price": [480.0, 410.0, 93.0],
                    "volume": [4e6, 2e3, 20e6],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {
                    "exchange": ["NYSE", "XETRA", "NASDAQ"],
                    "countryCode": ["US", "DE", "US"],
                }
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    primary = discovery_model.get_earnings_calendar(
        "KEY", "2026-11-09", "2026-11-16", primary_only=True, sort_by="market_cap"
    )
    every_listing = discovery_model.get_earnings_calendar(
        "KEY", "2026-11-09", "2026-11-16"
    )

    # Berkshire reported before the range, so only Cisco reports in it.
    assert list(primary.index) == ["CSCO"]
    # The listing abroad keeps its release in the range, with the company's market cap.
    assert list(every_listing.index) == ["BRYN.DE", "CSCO"]
    assert every_listing.loc["BRYN.DE", "Market Cap (USD)"] == pytest.approx(1.2e12)


def test_the_earnings_calendar_takes_prices_in_pence_in_pounds(monkeypatch):
    # London quotes in pence while its market caps are in pounds: BHP's price of 2,993
    # pence is 29.93 pounds, so Sydney, not London, is its most traded listing.
    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/earnings-calendar" in url:
            return pd.DataFrame(
                {"symbol": ["BHP.L", "BHP.AX"], "date": ["2026-11-12", "2026-11-12"]}
            )
        if "/batch-quote" in url and "GBPUSD" in url:
            return pd.DataFrame({"symbol": ["AUDUSD", "GBPUSD"], "price": [0.65, 1.3]})
        if "/batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["BHP.L", "BHP.AX"],
                    "name": ["BHP Group Limited", "BHP Group Limited"],
                    "exchange": ["LSE", "ASX"],
                    "marketCap": [152e9, 293e9],
                    "price": [2993.0, 57.62],
                    "volume": [3.06e6, 10.57e6],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {"exchange": ["LSE", "ASX"], "countryCode": ["UK", "AU"]}
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    calendar = discovery_model.get_earnings_calendar(
        "KEY", "2026-11-09", "2026-11-13", primary_only=True
    )

    assert list(calendar.index) == ["BHP.AX"]
    assert calendar.loc["BHP.AX", "Market Cap (USD)"] == pytest.approx(293e9 * 0.65)


def test_the_international_order_book_trades_in_dollars(monkeypatch):
    # IOB is a London exchange, but its depositary receipts trade in US dollars.
    def fake(url, user_subscription):  # noqa: ARG001
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {"exchange": ["IOB", "LSE"], "countryCode": ["UK", "UK"]}
            )
        if "/batch-quote" in url:
            return pd.DataFrame({"symbol": ["GBPUSD"], "price": [1.3]})
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)
    listings = pd.DataFrame(
        {"Exchange Code": ["IOB", "LSE"], "Market Cap": [300e9, 10e9]},
        index=["SMSN.IL", "VOD.L"],
    )

    listings = discovery_model._add_market_cap_in_dollars(listings, "KEY", "Premium")

    assert listings["Currency"].tolist() == ["USD", "GBP"]
    assert listings["Market Cap (USD)"].tolist() == pytest.approx([300e9, 13e9])


def test_a_london_line_takes_the_currency_of_its_profile(monkeypatch):
    # London has lines in yen and dollars besides pence, each with the market cap and price
    # in its own currency, as the profile of the line says.
    urls = []
    profiles = {"TYT.L": "JPY", "CPG.L": "USD", "AZN.L": "GBp"}

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        urls.append(url)
        if "/company-screener" in url:
            return pd.DataFrame(
                {
                    "symbol": ["TYT.L", "AZN.L", "CPG.L"],
                    "companyName": ["Toyota", "AstraZeneca", "Compass"],
                    "marketCap": [40917.7e9, 225.9e9, 62.9e9],
                    "price": [3471.0, 14568.0, 36.93],
                    "lastAnnualDividend": [90.0, 239.0, 0.6],
                    "exchangeShortName": ["LSE"] * 3,
                    "country": ["JP", "GB", "GB"],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame({"exchange": ["LSE"], "countryCode": ["UK"]})
        if "/batch-quote" in url:
            return pd.DataFrame(
                {"symbol": ["GBPUSD", "JPYUSD"], "price": [1.3, 0.00622]}
            )
        if "/profile" in url:
            symbol = url.split("symbol=")[1].split("&")[0]
            return pd.DataFrame({"currency": [profiles[symbol]]})
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    listings = discovery_model.get_stock_screener(
        api_key="KEY", exchange="LSE", market_cap_lower=1e12, limit=10
    )

    # Toyota's 40.9 trillion is in yen, not pounds, and Compass's 62.9 billion in dollars.
    assert list(listings.index) == ["AZN.L", "TYT.L", "CPG.L"]
    assert listings["Currency"].tolist() == ["GBP", "JPY", "USD"]
    assert listings["Price Currency"].tolist() == ["GBp", "JPY", "USD"]
    assert listings["Market Cap (USD)"].tolist() == pytest.approx(
        [225.9e9 * 1.3, 40917.7e9 * 0.00622, 62.9e9]
    )
    # A bound in pounds would leave out a smaller company's line in yen, and the screen asks
    # for more lines to rank them in dollars.
    screener_url = next(url for url in urls if "/company-screener" in url)
    assert "marketCapLowerThan" not in screener_url
    assert "limit=40" in screener_url


def test_the_earnings_calendar_ranks_a_listing_without_a_market_cap_by_its_rate(
    monkeypatch,
):
    # The Sydney listing has no market cap of its own, but trades far more than London: its
    # traded value takes the Australian dollar's rate, not a ratio of market caps.
    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/earnings-calendar" in url:
            return pd.DataFrame(
                {"symbol": ["BHP.L", "BHP.AX"], "date": ["2026-11-12", "2026-11-12"]}
            )
        if "/batch-quote" in url and "GBPUSD" in url:
            return pd.DataFrame({"symbol": ["AUDUSD", "GBPUSD"], "price": [0.65, 1.3]})
        if "/batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["BHP.L", "BHP.AX"],
                    "name": ["BHP Group Limited", "BHP Group Limited"],
                    "exchange": ["LSE", "ASX"],
                    "marketCap": [152e9, float("nan")],
                    "price": [2993.0, 57.62],
                    "volume": [3.06e6, 10.57e6],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {"exchange": ["LSE", "ASX"], "countryCode": ["UK", "AU"]}
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    calendar = discovery_model.get_earnings_calendar(
        "KEY", "2026-11-09", "2026-11-13", primary_only=True
    )

    # 57.62 * 10.57 million * 0.65 is about 396 million dollars against London's 119 million.
    assert list(calendar.index) == ["BHP.AX"]


def test_the_screener_warns_when_more_listings_match_than_the_limit(
    monkeypatch, caplog
):
    rows = pd.DataFrame(
        {
            "symbol": [f"S{i}" for i in range(30)],
            "companyName": [f"Company {i}" for i in range(30)],
            "marketCap": [1e10 - i for i in range(30)],
            "exchangeShortName": "NASDAQ",
            "country": "US",
            "volume": 1.0,
            "avgVolume": 2.0,
            "price": 1.0,
        }
    )

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "/company-screener" in url:
            return rows.copy()
        if "/available-exchanges" in url:
            return pd.DataFrame({"exchange": ["NASDAQ"], "countryCode": ["US"]})
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    listings = discovery_model.get_stock_screener(
        api_key="KEY", market_cap_higher=1e9, limit=10
    )

    assert len(listings) == 10  # noqa: PLR2004
    assert "More than 10 listings match the criteria" in caplog.text
    assert "Average Volume" in listings.columns and "avgVolume" not in listings.columns
    assert "_dollar_rate" not in listings.columns


def test_the_screener_keeps_listings_in_currencies_worth_more_than_two_dollars(
    monkeypatch,
):
    urls = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        urls.append(url)
        if "/company-screener" in url:
            # 400 million Kuwaiti dinars is 1.3 billion dollars; 300 billion forint 0.84.
            return pd.DataFrame(
                {
                    "symbol": ["NBK.KW", "OTP.BD"],
                    "companyName": ["National Bank of Kuwait", "OTP Bank"],
                    "marketCap": [400e6, 300e9],
                    "exchangeShortName": ["KUW", "BUD"],
                    "country": ["KW", "HU"],
                }
            )
        if "/available-exchanges" in url:
            return pd.DataFrame(
                {"exchange": ["KUW", "BUD"], "countryCode": ["KW", "HU"]}
            )
        if "/batch-quote" in url:
            return pd.DataFrame(
                {"symbol": ["HUFUSD", "KWDUSD"], "price": [0.0028, 3.25]}
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    listings = discovery_model.get_stock_screener(api_key="KEY", market_cap_higher=1e9)

    # The bound sent leaves room for a dinar worth 3.25 dollars (400 million is below 500).
    assert "marketCapMoreThan=250000000" in next(
        url for url in urls if "/company-screener" in url
    )
    assert list(listings.index) == ["NBK.KW"]
    assert listings.loc["NBK.KW", "Market Cap (USD)"] == pytest.approx(1.3e9)
    assert discovery_model.COUNTRY_CURRENCIES["HU"] == "HUF"


def test_a_shares_float_of_zero_is_missing(monkeypatch):
    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        if "page=0" in url:
            return pd.DataFrame(
                {
                    "symbol": ["IMFP", "IMG"],
                    "freeFloat": [0, 81.3132],
                    "floatShares": [0, 7.30965e6],
                    "outstandingShares": [2.11197e6, 8.9895e6],
                }
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    shares_float = discovery_model.get_stock_shares_float("KEY")

    assert pd.isna(shares_float.loc["IMFP", "Free Float"])
    assert pd.isna(shares_float.loc["IMFP", "Float Shares"])
    assert shares_float.loc["IMFP", "Outstanding Shares"] == pytest.approx(2.11197e6)
    assert shares_float.loc["IMG", "Free Float"] == pytest.approx(0.813132)


def test_a_long_ipo_or_split_calendar_is_asked_for_in_parts(monkeypatch):
    urls = []

    def fake(url, user_subscription="Free", sleep_timer=True):  # noqa: ARG001
        urls.append(url)
        start = url.split("&from=")[1][:10]
        return pd.DataFrame({"symbol": [f"S{start}"], "date": [start]})

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    calendar = discovery_model.get_ipo_calendar("KEY", "2024-01-01", "2024-06-01")
    splits = discovery_model.get_stock_splits_calendar(
        "KEY", "2024-01-01", "2024-03-30"
    )

    assert [url.split("&from=")[1] for url in urls] == [
        "2024-01-01&to=2024-03-30",
        "2024-03-31&to=2024-06-01",
        "2024-01-01&to=2024-03-30",
    ]
    assert list(calendar.index) == ["S2024-01-01", "S2024-03-31"]
    assert len(splits) == 1


def test_a_truncated_country_screen_points_to_the_calendars_own_parameters(
    monkeypatch, caplog
):
    _calendar_responses(monkeypatch)
    # The screener returns its maximum of two listings for the country.
    monkeypatch.setattr(discovery_model, "MAXIMUM_SCREENER_LIMIT", 2)

    with caplog.at_level("WARNING", logger="financetoolkit"):
        discovery_model.get_earnings_calendar(
            "KEY", "2026-11-09", "2026-11-13", country="Germany"
        )

    assert "set a (higher) min_market_cap" in caplog.text
    assert "raise the limit" not in caplog.text


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        ("NO ERRORS", "Could not reach Financial Modeling Prep for sector-pe-snapshot"),
        ("LIMIT REACH", "rate limit of Financial Modeling Prep was reached"),
        ("EXCLUSIVE ENDPOINT", "not available in your plan"),
    ],
)
def test_an_error_frame_is_an_empty_answer_with_its_reason(
    monkeypatch, caplog, frame, message
):
    monkeypatch.setattr(
        discovery_model,
        "get_financial_data",
        lambda **_: pd.DataFrame(columns=[frame]),
    )

    with caplog.at_level("ERROR"):
        answer = discovery_model.get_cached_financial_data(
            "https://financialmodelingprep.com/stable/sector-pe-snapshot?date=2025-01-02&apikey=K"
        )

    # The error's name is never passed on as a column (and so as an option to choose from).
    assert answer.empty and list(answer.columns) == []
    assert message in caplog.text


def test_a_failing_sector_stops_the_other_sectors(monkeypatch):
    requested = []

    def unreachable(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        discovery_model.error_model.report_request_failure()
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", unreachable)

    assert discovery_model.get_sectors_performance(api_key="KEY").empty
    assert len(requested) == 1


def test_a_failing_earnings_calendar_range_stops_the_others(monkeypatch):
    requested = []

    def unreachable(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        discovery_model.error_model.report_request_failure()
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", unreachable)

    assert discovery_model.get_earnings_calendar(api_key="KEY").empty
    assert len(requested) == 1


def test_news_paging_stops_at_the_first_failed_page(monkeypatch):
    requested = []

    def first_page_only(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        if "page=0" in url:
            return pd.DataFrame({"title": ["One"]})
        discovery_model.error_model.report_request_failure()
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", first_page_only)

    news = discovery_model._get_news_pages(
        "https://financialmodelingprep.com/stable/news/stock-latest?limit=10&apikey=K",
        5,
    )

    # The pages after a failed one would fail alike, each after its own retries.
    assert len(requested) == 2  # noqa: PLR2004
    assert news["title"].tolist() == ["One"]


def test_a_failed_request_is_not_logged_twice(monkeypatch, caplog):
    monkeypatch.setattr(
        discovery_model,
        "get_financial_data",
        lambda **_: pd.DataFrame(columns=["REQUEST FAILED"]),
    )

    with caplog.at_level("WARNING"):
        answer = discovery_model.get_cached_financial_data(
            "https://financialmodelingprep.com/stable/sector-pe-snapshot?date=2025-01-02&apikey=K"
        )

    # fmp_model logged the server error or the unreadable answer where it failed.
    assert answer.empty
    assert caplog.text == ""


def test_an_error_names_the_endpoint_and_symbol_it_asked_for(monkeypatch, caplog):
    monkeypatch.setattr(
        discovery_model,
        "get_financial_data",
        lambda **_: pd.DataFrame(columns=["NO ERRORS"]),
    )

    with caplog.at_level("ERROR"):
        discovery_model.get_cached_financial_data(
            "https://financialmodelingprep.com/stable/historical-price-eod/light"
            "?symbol=%5EMOVE&from=2026-01-01&to=2026-02-01&apikey=K"
        )

    assert (
        "Could not reach Financial Modeling Prep for historical-price-eod/light (^MOVE)"
        in caplog.text
    )


def test_the_latest_congressional_trades_of_both_chambers_are_newest_first(
    monkeypatch,
):
    answers = {
        "senate-latest": {
            "symbol": ["FWONK"],
            "disclosureDate": ["2026-11-29"],
            "transactionDate": ["2026-11-09"],
            "firstName": ["John"],
            "lastName": ["W. Hickenlooper"],
            "amount": ["$1,001 - $15,000"],
        },
        "house-latest": {
            "symbol": ["NVDA"],
            "disclosureDate": ["2026-11-30"],
            "transactionDate": ["2026-11-01"],
            "firstName": ["Jane"],
            "lastName": ["Doe"],
            "amount": ["$15,001 - $50,000"],
        },
    }

    def fake(url, user_subscription="Free", dataset="discovery"):  # noqa: ARG001
        return pd.DataFrame(answers[url.split("/stable/")[1].split("?")[0]])

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    trades = discovery_model.get_congressional_trades_latest(api_key="KEY")

    assert list(trades.index) == ["NVDA", "FWONK"]
    assert trades["Chamber"].tolist() == ["House", "Senate"]
    assert trades.loc["NVDA", "Amount High"] == 50000  # noqa: PLR2004


def test_market_hours_of_one_or_every_exchange(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free", dataset="discovery"):  # noqa: ARG001
        requested.append((url.split("/stable/")[1].split("&apikey")[0], dataset))
        return pd.DataFrame(
            {
                "exchange": ["NASDAQ"],
                "name": ["NASDAQ"],
                "openingHour": ["09:30 AM -05:00"],
                "closingHour": ["04:00 PM -05:00"],
                "timezone": ["America/New_York"],
                "isMarketOpen": [False],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    hours = discovery_model.get_exchange_market_hours(api_key="KEY", exchange="NASDAQ")
    discovery_model.get_exchange_market_hours(api_key="KEY")

    assert not hours.loc["NASDAQ", "Is Market Open"]
    assert hours.loc["NASDAQ", "Opening Hour"] == "09:30 AM -05:00"
    # Whether a market is open is cached under its own, short-lived policy.
    assert requested == [
        ("exchange-market-hours?exchange=NASDAQ", "market_hours"),
        ("all-exchange-market-hours?apikey=KEY", "market_hours"),
    ]


def test_exchange_holidays_are_asked_for_a_range_and_tell_early_closes_apart(
    monkeypatch,
):
    requested = []

    def fake(url, user_subscription="Free", dataset="discovery"):  # noqa: ARG001
        requested.append(url)
        return pd.DataFrame(
            {
                "exchange": ["NYSE", "NYSE", "NYSE"],
                "date": ["2026-11-26", "2026-11-27", "2027-01-01"],
                "name": [
                    "Thanksgiving",
                    "Day after Thanksgiving (early close)",
                    "New Year",
                ],
                "isClosed": [True, None, True],
                "adjOpenTime": [None, None, None],
                "adjCloseTime": [None, "13:00", None],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    holidays = discovery_model.get_exchange_holidays(
        api_key="KEY", exchange="NYSE", start_date="2026-01-01", end_date="2026-12-31"
    )

    assert "from=2026-01-01&to=2026-12-31" in requested[0]
    # The day outside the range is left out.
    assert holidays.index.tolist() == [
        pd.Timestamp("2026-11-26"),
        pd.Timestamp("2026-11-27"),
    ]
    assert holidays["Is Closed"].tolist() == [True, False]
    assert holidays.loc["2026-11-27", "Adjusted Close Time"] == "13:00"


def test_the_esg_benchmark_is_indexed_by_year_and_sector(monkeypatch):
    requested = []

    def fake(url, user_subscription="Free", dataset="discovery"):  # noqa: ARG001
        requested.append(url)
        return pd.DataFrame(
            {
                "fiscalYear": [2023, 2023],
                "period": ["Q3", "Q3"],
                "sector": ["LUXURY GOODS", "BANKS"],
                "environmentalScore": [62.81, 55.0],
                "socialScore": [64.88, 60.0],
                "governanceScore": [66.23, 70.0],
                "ESGScore": [64.64, 61.67],
            }
        )

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    benchmark = discovery_model.get_esg_benchmark(api_key="KEY", year=2023)

    assert "esg-benchmark?year=2023&" in requested[0]
    assert benchmark.loc[(2023, "LUXURY GOODS"), "ESG Score"] == pytest.approx(64.64)
    assert list(benchmark.index.get_level_values(1)) == ["BANKS", "LUXURY GOODS"]


def _index_quotes(monkeypatch, index_endpoint="sp500-constituent"):
    """Canned members of an index and their batch quotes, of which MISS has none."""
    requested = []

    def fake(url, user_subscription="Free"):  # noqa: ARG001
        requested.append(url)
        if index_endpoint in url:
            return pd.DataFrame(
                {
                    "symbol": ["AAA", "BBB", "CCC", "DDD", "MISS"],
                    "name": ["A", "B", "C", "D", "Missing"],
                    "sector": ["Technology"] * 5,
                }
            )
        if "batch-quote" in url:
            return pd.DataFrame(
                {
                    "symbol": ["AAA", "BBB", "CCC", "DDD", "XYZ"],
                    "name": ["A Inc.", "B Inc.", "C Inc.", "D Inc.", "Not a member"],
                    "price": [10.0, 20.0, 30.0, 40.0, 1.0],
                    "change": [0.5, -1.0, 0.3, 2.0, 0.5],
                    "changePercentage": [5.0, -4.7619, 1.0101, 5.2632, 100.0],
                    "volume": [1_000, 5_000, 3_000, 2_000, 9_000_000],
                    "exchange": ["NASDAQ", "NYSE", "NYSE", "NASDAQ", "AMEX"],
                }
            )
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    return requested


@pytest.mark.parametrize(
    ("function", "order"),
    [
        (discovery_model.get_biggest_gainers, ["DDD", "AAA", "CCC", "BBB"]),
        (discovery_model.get_biggest_losers, ["BBB", "CCC", "AAA", "DDD"]),
        (discovery_model.get_most_active_stocks, ["BBB", "CCC", "DDD", "AAA"]),
    ],
)
def test_movers_within_an_index_rank_its_members_own_quotes(
    monkeypatch, caplog, function, order
):
    requested = _index_quotes(monkeypatch)

    movers = function(api_key="KEY", index="S&P 500")

    assert list(movers.index) == order
    # The same columns as the market-wide lists, with the change as a decimal.
    assert list(movers.columns) == ["Price", "Name", "Change", "Change %", "Exchange"]
    assert movers.loc["DDD", "Change %"] == pytest.approx(0.052632)
    assert movers.loc["BBB", "Change %"] == pytest.approx(-0.047619)
    # The members are quoted in one batch, and the market-wide lists are not asked for.
    quote_urls = [url for url in requested if "batch-quote" in url]
    assert len(quote_urls) == 1
    assert "AAA,BBB,CCC,DDD,MISS" in quote_urls[0]
    assert not any("biggest-" in url or "most-actives" in url for url in requested)
    # A member without a quote is left out with a note that names it.
    assert "MISS" not in movers.index
    assert (
        "No quote data is available for 1 members of the S&P 500 (MISS)" in caplog.text
    )


def test_movers_within_an_index_ask_for_quotes_in_batches(monkeypatch):
    requested = _index_quotes(monkeypatch, index_endpoint="nasdaq-constituent")
    monkeypatch.setattr(discovery_model, "QUOTE_BATCH_SIZE", 2)

    discovery_model.get_biggest_gainers(api_key="KEY", index="NASDAQ 100")

    assert [url.split("symbols=")[1].split("&")[0] for url in requested[1:]] == [
        "AAA,BBB",
        "CCC,DDD",
        "MISS",
    ]


def test_movers_within_an_unknown_index_are_refused_with_the_valid_names(monkeypatch):
    requested = _index_quotes(monkeypatch)

    with pytest.raises(InvalidArgumentError, match="S&P 500.*NASDAQ 100.*Dow Jones"):
        discovery_model.get_biggest_losers(api_key="KEY", index="DAX")

    assert requested == []


def test_movers_within_an_index_without_quotes_are_empty_with_a_note(
    monkeypatch, caplog
):
    def fake(url, user_subscription="Free"):  # noqa: ARG001
        if "dowjones-constituent" in url:
            return pd.DataFrame({"symbol": ["AAA"], "name": ["A"]})
        return pd.DataFrame()

    monkeypatch.setattr(discovery_model, "get_cached_financial_data", fake)

    movers = discovery_model.get_most_active_stocks(api_key="KEY", index="Dow Jones")

    assert movers.empty
    assert "No quote data is available for the members of the Dow Jones" in caplog.text
