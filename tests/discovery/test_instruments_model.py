"""Instruments Model Tests"""

# ruff: noqa: E501

import bz2
import os
import threading
from types import SimpleNamespace

import pandas as pd
import pytest
import requests

from financetoolkit.cache.cache_controller import Cache
from financetoolkit.discovery.instruments import instruments_model
from financetoolkit.discovery.sources import finance_database_model
from financetoolkit.utilities.error_model import InvalidArgumentError

STOCKS = """symbol,name,summary,currency,sector,industry_group,industry,exchange,mic,market,country,market_cap,isin,shareclass_figi,cik,lei,website,delisted
ASML,ASML Holding N.V.,Makes lithography machines for chips.,USD,Information Technology,Semiconductors,Chips,NMS,XNAS,NASDAQ Global Select,Netherlands,Mega Cap,NL0010273215,BBG001SCG0R3,0000937966,,http://www.asml.com,False
ASML.AS,ASML Holding N.V.,Makes lithography machines for chips.,EUR,Information Technology,Semiconductors,Chips,AMS,XAMS,Euronext Amsterdam,Netherlands,Mega Cap,NL0010273215,BBG001S7Q066,0000937966,,http://www.asml.com,False
ASME.DE,ASML Holding N.V.,Makes lithography machines for chips.,EUR,Information Technology,Semiconductors,Chips,GER,XETR,XETRA,Netherlands,Mega Cap,,BBG001S7Q066,0000937966,,,False
ASMX,ASML Holding N.V.,,EUR,Information Technology,Semiconductors,Chips,GER,XETR,XETRA,Netherlands,Mega Cap,NL0010273215,,,,,True
BESI.AS,BE Semiconductor Industries N.V.,Packages chips.,EUR,Information Technology,Semiconductors,Chips,AMS,XAMS,Euronext Amsterdam,Netherlands,Large Cap,NL0012866412,,,,,False
NVDA,NVIDIA Corporation,Designs chips.,USD,Information Technology,Semiconductors,Chips,NMS,XNAS,NASDAQ Global Select,United States,Mega Cap,US67066G1040,,0001045810,,https://www.nvidia.com,False
TINY.PA,Tiny Chips SA,,EUR,Information Technology,Semiconductors,Chips,PAR,XPAR,Euronext Paris,France,,,,,,tiny.fr,False
ASML.TO,ASML CDR (CAD Hedged),,CAD,Information Technology,Semiconductors,Chips,TOR,XTSE,Toronto Stock Exchange,Netherlands,Mega Cap,CA0449281090,,,,https://asml.com/,False
RCPT.SA,NVIDIA DRN,,BRL,Information Technology,Semiconductors,Chips,SAO,BVMF,B3,United States,,,,,,,False
OIL.CO,Ørsted Oil,,DKK,Energy,Energy,"Oil, Gas & Fuels",CPH,XCSE,Nasdaq Copenhagen,,Nano Cap,DK0060094928,,,,,False
BIG-B,Big Holding Inc.,,USD,Financials,Banks,Banks,NYQ,XNYS,New York Stock Exchange,United States,Mega Cap,,,,,,False
BIGB,Big Bancorp,,USD,Financials,Banks,Banks,NYQ,XNYS,New York Stock Exchange,United States,Nano Cap,,,,,,False
MING.OL,SpareBank 1 SMN,,NOK,Financials,Banks,Regional Banks,OSL,XOSL,Oslo Bors,Norway,Mid Cap,,,,7V6Z,https://www.sparebank1.no/nb/smn,False
SRBNK.OL,SpareBank 1 SR-Bank,,NOK,Financials,Banks,Regional Banks,OSL,XOSL,Oslo Bors,Norway,Mid Cap,,,,5493,https://www.sparebank1.no/nb/sr-bank/,False
OR.PA,L'Oréal S.A.,Sells cosmetics.,EUR,Consumer Staples,Household,Cosmetics,PAR,XPAR,Euronext Paris,France,Mega Cap,FR0000120321,,,,,False
"""
FILES = {
    "equities": STOCKS,
    "etfs": """symbol,name,currency,summary,category_group,category,family,exchange,mic,isin,delisted
SEMI.AS,Chips ETF,EUR,Follows makers of chips.,Equities,Technology,iShares,AMS,XAMS,IE000I8KRLL9,False
""",
    "indices": """symbol,name,currency,summary,category_group,category,exchange,mic
^AEX,AEX-INDEX,EUR,,Equities,Large Cap,AMS,XAMS
""",
    "currencies": """symbol,name,base_currency,quote_currency,summary,exchange
EURUSD=X,EUR/USD,EUR,USD,,CCY
""",
    "cryptos": """symbol,name,cryptocurrency,currency,summary,exchange,website
BTC-USD,Bitcoin USD,BTC,USD,,CCC,https://bitcoin.org
""",
}
LISTINGS = """symbol,primary_listing,listings
ASML,False,3
ASML.AS,True,3
ASME.DE,False,3
BESI.AS,True,1
NVDA,True,1
TINY.PA,True,1
OR.PA,True,1
"""


@pytest.fixture(name="source")
def fixture_source(monkeypatch):
    """Answer the Finance Database offline, with what was asked for in `requested`."""
    source = SimpleNamespace(files=dict(FILES), requested=[], reachable=True)

    def fake(url, extra_headers=None):
        file = url.rsplit("/", 1)[1].removesuffix(".bz2")
        source.requested.append((file, extra_headers))
        if not source.reachable or file not in source.files:
            raise requests.HTTPError(response=SimpleNamespace(status_code=404))
        content = source.files[file].encode()
        etag = str(len(content))
        if extra_headers and extra_headers["If-None-Match"] == etag:
            return SimpleNamespace(status_code=304, content=b"", headers={})
        return SimpleNamespace(
            status_code=200, content=bz2.compress(content), headers={"ETag": etag}
        )

    monkeypatch.setattr(finance_database_model, "get_request", fake)
    monkeypatch.setattr(finance_database_model, "_FAILURES", {})
    monkeypatch.setattr(finance_database_model, "_KEPT_READY", threading.Event())

    return source


@pytest.fixture(name="cache")
def fixture_cache(source, tmp_path):  # noqa: ARG001
    return Cache(str(tmp_path / "cache.db"))


def _search(query, cache, asset_classes=None, **arguments):
    return list(
        instruments_model.search_instruments(
            query,
            asset_classes or [*finance_database_model.ASSET_CLASSES, "commodities"],
            cache=cache,
            **arguments,
        ).index
    )


def _make_a_day_old(cache, file):
    location = finance_database_model.get_database(file, cache)
    os.utime(location, (0, 0))


def test_a_file_is_downloaded_once_and_again_only_when_it_changed(source, cache):
    for _ in range(3):
        finance_database_model.run_query("etfs", "SELECT * FROM instruments", [], cache)
    assert [file for file, _ in source.requested].count("etfs") == 1

    _make_a_day_old(cache, "etfs")
    finance_database_model.get_database("etfs", cache)
    finance_database_model.get_database("etfs", cache)
    assert source.requested[-1] == ("etfs", {"If-None-Match": str(len(FILES["etfs"]))})
    assert [file for file, _ in source.requested].count("etfs") == 2

    source.files["etfs"] = FILES["etfs"].replace("Chips ETF", "Semiconductor ETF")
    _make_a_day_old(cache, "etfs")
    assert _search("semiconductor etf", cache, ["etfs"]) == ["SEMI.AS"]


def test_a_refresh_makes_every_file_ready_and_checks_it_after_half_a_day(source, cache):
    source.files |= {"equities_listings": LISTINGS, "etfs_listings": LISTINGS}
    assert finance_database_model.refresh_databases(cache)
    files = {*FILES, "equities_listings", "etfs_listings"}
    assert {file for file, _ in source.requested} == files

    source.requested.clear()
    _search("ASML", cache)
    finance_database_model.refresh_databases(cache)
    assert source.requested == []

    # After 13 hours a request still uses the copy, and the refresh asks for a newer one.
    earlier = finance_database_model.time.time() - 13 * 3600
    for file in files:
        os.utime(finance_database_model.get_database(file, cache), (earlier, earlier))
    _search("ASML", cache)
    assert source.requested == []
    finance_database_model.refresh_databases(cache)
    assert {file for file, _ in source.requested} == files


def test_a_refresh_says_when_a_file_is_missing(source, cache):
    del source.files["cryptos"]

    assert not finance_database_model.refresh_databases(cache)
    assert _search("EURUSD=X", cache, ["currencies"]) == ["EURUSD=X"]


def test_requests_do_not_wait_for_a_refresh(source, cache):  # noqa: ARG001
    finance_database_model.get_database("indices", cache)
    _make_a_day_old(cache, "indices")

    # Held by the thread that refreshes; waiting for it here would never end.
    with finance_database_model._LOCKS["indices"]:
        assert _search("AEX", cache, ["indices"]) == ["^AEX"]


def test_requests_never_download_while_the_databases_are_kept_ready(
    source, cache, monkeypatch
):
    finance_database_model.refresh_databases(cache)
    for file in FILES:
        os.utime(finance_database_model._get_location(file, cache), (0, 0))
    source.requested.clear()
    started = []
    monkeypatch.setattr(
        finance_database_model.threading,
        "Thread",
        lambda **arguments: SimpleNamespace(start=lambda: started.append(arguments)),
    )
    finance_database_model.keep_databases_ready(cache)

    # The background thread has not come to them yet, and the listings are not there at all.
    assert "ASML" in _search("ASML", cache)
    assert source.requested == []
    assert started[0]["daemon"]

    finance_database_model.refresh_databases(started[0]["args"][0])
    assert {file for file, _ in source.requested} == set(FILES)


def test_a_failed_refresh_is_tried_again_after_an_hour(source, cache, caplog):
    location = finance_database_model.get_database("indices", cache)
    now = finance_database_model.time.time()
    os.utime(location, (now - 23 * 3600, now - 23 * 3600))
    source.reachable = False
    finance_database_model.refresh_databases(cache)
    assert "could not be updated" in caplog.text

    # Not at once, and an hour later it is.
    source.reachable = True
    source.requested.clear()
    finance_database_model.refresh_databases(cache)
    assert "indices" not in {file for file, _ in source.requested}
    checked = location.stat().st_mtime - 3600
    os.utime(location, (checked, checked))
    finance_database_model.refresh_databases(cache)
    assert "indices" in {file for file, _ in source.requested}


def test_a_blank_line_in_a_file_holds_no_instrument(source, cache):
    source.files["etfs"] = "\n" + source.files["etfs"] + "\n"

    assert _search("chips etf", cache, ["etfs"]) == ["SEMI.AS"]


def test_a_row_that_does_not_fit_its_header_refuses_the_file(source, cache):
    # A file cut short mid-row: refused as a whole with the usual retrieval
    # error, so a refresh reports the file missing instead of crashing on it
    # and leaving the asset classes after it unrefreshed.
    source.files["etfs"] = source.files["etfs"].rsplit(",", 2)[0] + "\n"

    with pytest.raises(ValueError, match="could not be retrieved"):
        finance_database_model.get_database("etfs", cache)
    assert not finance_database_model.refresh_databases(cache)
    assert _search("AEX", cache, ["indices"]) == ["^AEX"]


def test_a_failed_download_is_not_repeated_by_every_request(source, cache):
    source.reachable = False
    for _ in range(3):
        with pytest.raises(ValueError, match="could not be retrieved"):
            finance_database_model.get_database("indices", cache)
    assert len(source.requested) == 1

    source.reachable = True
    location = finance_database_model._get_location("indices", cache)
    finance_database_model._FAILURES[location] = (0, "")
    assert _search("AEX", cache, ["indices"]) == ["^AEX"]


def test_a_copy_another_process_made_is_used_when_the_download_fails(
    source, cache, monkeypatch
):
    location = finance_database_model._get_location("indices", cache)

    def fail(url, extra_headers=None):  # noqa: ARG001
        content = bz2.compress(source.files["indices"].encode())
        finance_database_model._build_database(content, "1", location)
        raise requests.ConnectionError

    monkeypatch.setattr(finance_database_model, "get_request", fail)
    assert _search("AEX", cache, ["indices"]) == ["^AEX"]


def test_a_database_of_another_release_is_built_again(source, cache, monkeypatch):
    finance_database_model.get_database("indices", cache)
    monkeypatch.setattr(finance_database_model, "_FORMAT", 99)
    finance_database_model.get_database("indices", cache)

    assert source.requested == [("indices", None)] * 2


def test_an_unfinished_database_of_a_stopped_process_is_removed(
    source, cache
):  # noqa: ARG001
    folder = finance_database_model._get_location("indices", cache).parent
    folder.mkdir(parents=True, exist_ok=True)
    stopped, busy = (folder / f"finance_database_indices.db.{n}.tmp" for n in "ab")
    stopped.touch()
    busy.touch()
    os.utime(stopped, (0, 0))
    finance_database_model.get_database("indices", cache)

    assert not stopped.exists()
    assert busy.exists()


def test_an_unreachable_source_leaves_the_earlier_copy_in_use(source, cache, caplog):
    finance_database_model.get_database("indices", cache)
    _make_a_day_old(cache, "indices")
    source.reachable = False

    assert _search("^AEX", cache, ["indices"]) == ["^AEX"]
    assert "could not be updated" in caplog.text
    with pytest.raises(ValueError, match="currencies .* could not be retrieved"):
        finance_database_model.get_database("currencies", cache)


@pytest.mark.parametrize(
    "content", ["", "<html>Not found</html>", "symbol,name\n^AEX,AEX,too,many\n"]
)
def test_a_damaged_file_does_not_replace_the_earlier_copy(source, cache, content):
    finance_database_model.get_database("indices", cache)
    source.files["indices"] = content
    _make_a_day_old(cache, "indices")

    assert _search("AEX", cache, ["indices"]) == ["^AEX"]


def test_unreachable_listings_are_asked_for_sooner_than_missing_ones(
    source, cache, monkeypatch
):
    now = finance_database_model.time.time()
    _search("ASML", cache, ["stocks"])
    location = finance_database_model._get_location("equities_listings", cache)
    assert finance_database_model._FAILURES[location][0] > now + 80_000

    finance_database_model._FAILURES.clear()
    monkeypatch.setattr(
        finance_database_model,
        "get_request",
        lambda *_, **__: (_ for _ in ()).throw(requests.ConnectionError()),
    )
    _search("ASML", cache, ["stocks"])
    assert finance_database_model._FAILURES[location][0] < now + 1_000


def test_missing_listings_are_not_asked_for_with_every_query(source, cache):
    for _ in range(3):
        _search("ASML", cache, ["stocks"])

    assert [file for file, _ in source.requested].count("equities_listings") == 1


@pytest.mark.parametrize(
    ("query", "first"),
    [
        ("ASML", "ASML"),
        ("asml.as", "ASML.AS"),
        ("loreal", "OR.PA"),
        ("L'Oréal", "OR.PA"),
        ("industries semiconductor", "BESI.AS"),
        ("US67066G1040", "NVDA"),
        ("1045810", "NVDA"),
        ("orsted", "OIL.CO"),
        ("ØRSTED", "OIL.CO"),
        ("AEX", "^AEX"),
        ("eur/usd", "EURUSD=X"),
        ("bitcoin", "BTC-USD"),
        ("gold", "GC=F"),
        ("HG", "HG=F"),
        ("BIG-B", "BIG-B"),
        ("BIG.B", "BIG-B"),
        ("big/b", "BIG-B"),
    ],
)
def test_the_best_match_of_a_search_comes_first(cache, query, first):
    assert _search(query, cache)[0] == first


@pytest.mark.parametrize("query", ["%", "_", "'; DROP TABLE instruments; --", "★"])
def test_a_search_takes_its_query_literally(cache, query):
    assert _search(query, cache) == []
    assert _search("NVDA", cache) == ["NVDA"]


def test_delisted_instruments_are_left_out_unless_asked_for(cache):
    assert "ASMX" not in _search("asml", cache)
    assert "ASMX" in _search("asml", cache, include_delisted=True)

    stocks = instruments_model.get_instruments("stocks", cache=cache)
    assert "ASMX" not in stocks.index
    everything = instruments_model.get_instruments(
        "stocks", include_delisted=True, cache=cache
    )
    assert everything.index[everything["Delisted"]].tolist() == ["ASMX"]


def test_the_primary_listing_leads_when_the_database_has_them(source, cache, caplog):
    assert _search("asml holding", cache)[0] == "ASML"
    instruments_model.get_instruments("stocks", primary_only=True, cache=cache)
    assert "every listing is included" in caplog.text

    source.files["equities_listings"] = LISTINGS
    finance_database_model._FAILURES.clear()

    assert _search("asml holding", cache)[0] == "ASML.AS"
    primary = instruments_model.get_instruments(
        "stocks", {"country": "Netherlands"}, primary_only=True, cache=cache
    )
    assert list(primary.index) == ["ASML.AS", "BESI.AS"]
    # The largest companies stay first, whatever their primary listing.
    chips = instruments_model.get_instruments("stocks", cache=cache)
    assert list(chips.index).index("ASML") < list(chips.index).index("BESI.AS")

    profile = instruments_model.get_instrument_profile(["ASML"], cache)["ASML"]
    assert not profile["Primary Listing"]
    assert profile["Listings"] == 3


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("country", "nl", ["Netherlands"]),
        ("country", "USA", ["United States"]),
        ("sector", "Technology", ["Information Technology"]),
        ("sector", "consumer defensive", ["Consumer Staples"]),
        ("market_cap", "mega", ["Mega Cap"]),
        ("exchange", "ams", ["AMS"]),
        ("exchange", "XAMS", ["AMS"]),
        ("exchange", "Euronext Amsterdam", ["AMS"]),
        ("exchange", "NASDAQ", ["NMS"]),
        ("industry", "Oil, Gas & Fuels", ["Oil, Gas & Fuels"]),
        # A list written as text is split on every comma, also those within a name.
        ("industry", ["Oil", "Gas & Fuels", "Chips"], ["Oil, Gas & Fuels", "Chips"]),
    ],
)
def test_a_filter_takes_the_names_in_use(cache, column, value, expected):
    assert (
        instruments_model.resolve_category("stocks", column, value, cache) == expected
    )


def test_an_exchange_has_its_name_for_every_asset_class(cache):
    """The files of ETFs and indices have no names of exchanges."""
    for asset_class in ("etfs", "indices"):
        assert instruments_model.resolve_category(
            asset_class, "exchange", "Euronext Amsterdam", cache
        ) == ["AMS"]


def test_an_unknown_filter_value_names_the_valid_ones(cache):
    with pytest.raises(InvalidArgumentError, match="Did|Please pass one of") as error:
        instruments_model.get_instruments("stocks", {"sector": "Tech"}, cache=cache)

    assert "Information Technology" in str(error.value)
    assert "get_instrument_categories" in str(error.value)


def test_a_stock_matches_every_filter_and_word(cache, caplog):
    stocks = instruments_model.get_instruments(
        "stocks",
        {"exchange": ["AMS", "PAR"], "industry": "Chips"},
        description="chips packages",
        cache=cache,
    )
    assert list(stocks.index) == ["BESI.AS"]

    nothing = instruments_model.get_instruments(
        "stocks", {"country": "France", "exchange": "AMS"}, cache=cache
    )
    assert nothing.empty
    assert "matches every filter" in caplog.text


def test_the_shares_of_the_categories_add_up_to_one(cache):
    counts = instruments_model.get_instrument_categories(
        "stocks", "market_cap", cache=cache
    )

    assert counts.index.name == "Market Cap Size"
    assert counts["Instruments"].to_dict() == {
        "Mega Cap": 7,
        "Large Cap": 1,
        "Nano Cap": 2,
        "Mid Cap": 2,
    }
    assert counts["Share"].sum() == pytest.approx(1)


def test_a_profile_compares_instruments_of_different_classes(cache, caplog):
    profile = instruments_model.get_instrument_profile(
        ["asml.as", "BTC-USD", "ZZZ"], cache
    )

    assert list(profile.columns) == ["ASML.AS", "BTC-USD"]
    assert profile.loc["Asset Class"].tolist() == ["stocks", "cryptocurrencies"]
    assert pd.isna(profile.loc["Sector", "BTC-USD"])
    assert finance_database_model.SEARCH_NAME not in profile.index
    assert "does not have ZZZ" in caplog.text


def test_listings_share_an_isin_or_a_share_class(cache):
    listings = instruments_model.get_listings("ASML.AS", cache=cache)

    # ASME.DE has no ISIN and ASML another share class, but each shares the other one.
    assert listings.index[0] == "ASML.AS"
    assert set(listings.index) == {"ASML.AS", "ASML", "ASME.DE"}
    # No identifier is no match with the other stocks without one.
    assert list(instruments_model.get_listings("TINY.PA", cache=cache).index) == [
        "TINY.PA"
    ]
    assert instruments_model.get_listings("BTC-USD", cache=cache).empty


def test_similar_stocks_are_of_the_same_industry_and_closest_in_size(cache):
    similar = instruments_model.get_similar_stocks("ASML.AS", cache=cache)

    assert list(similar.index) == ["NVDA", "BESI.AS", "TINY.PA"]
    assert list(
        instruments_model.get_similar_stocks(
            "ASML.AS", same_country=True, cache=cache
        ).index
    ) == ["BESI.AS"]
    assert instruments_model.get_similar_stocks("^AEX", cache=cache).empty


def test_companies_on_one_domain_are_different_companies(cache):
    similar = instruments_model.get_similar_stocks("MING.OL", cache=cache)

    assert list(similar.index) == ["SRBNK.OL"]


def test_the_same_country_needs_a_country(cache, caplog):
    assert instruments_model.get_similar_stocks(
        "OIL.CO", same_country=True, cache=cache
    ).empty
    assert "with an industry and a country" in caplog.text


def test_a_cusip_can_start_with_a_letter():
    assert instruments_model.IDENTIFIERS["cusip"].fullmatch("G87110105")
