"""Tests for the sources an answer's data comes from (sources_model)."""

import pandas as pd

from financetoolkit.economics import helpers as economics_helpers
from financetoolkit.helpers import run_in_parallel
from financetoolkit.mcp_server.registry.formatting_model import format_result
from financetoolkit.utilities import sources_model
from financetoolkit.utilities.sources_model import (
    collect_sources,
    readable_sources,
    record_source,
    record_url,
    track_sources,
    without_sources,
)
from tests.mcp_server.answers import read_answer


def test_a_url_is_named_by_its_publisher_and_an_unknown_host_by_itself():
    assert (
        sources_model.source_of_url("https://financialmodelingprep.com/stable/quote")
        == "FinancialModelingPrep"
    )
    assert sources_model.source_of_url("https://data-api.ecb.europa.eu/x") == (
        "EuropeanCentralBank"
    )
    assert sources_model.source_of_url("https://ec.europa.eu/eurostat/api") == (
        "Eurostat"
    )
    assert sources_model.source_of_url("https://registers.esma.europa.eu/x") == "ESMA"
    assert sources_model.source_of_url("https://example.org/data.csv") == (
        "example.org"
    )
    assert readable_sources({"BIS", "FinancialModelingPrep", "example.org"}) == [
        "Bank for International Settlements",
        "FinancialModelingPrep",
        "example.org",
    ]


def test_sources_are_only_recorded_inside_a_collection_and_reach_worker_threads():
    record_source("FRED")

    with collect_sources() as sources:
        record_url("https://api.bls.gov/publicAPI/v2/timeseries/data/")
        run_in_parallel(record_source, [("BIS",), ("OECD",)])

    assert sources == {"BLS", "BIS", "OECD"}


@track_sources
class _Holder:
    """Keeps retrieved data between calls, as the Toolkit does."""

    def __init__(self):
        self._prices = pd.DataFrame()
        self._rates = pd.DataFrame()

    def get_prices(self):
        if self._prices.empty:
            record_source("FinancialModelingPrep")
            self._prices = pd.DataFrame({"Close": [1.0]})
        return self._prices

    def get_rates(self):
        if self._rates.empty:
            record_source("USTreasury")
            self._rates = pd.DataFrame({"Rate": [0.04]})
        return self._rates

    def get_returns(self):
        # Reads the kept prices directly rather than through get_prices.
        return self._prices.pct_change()

    @property
    def summary(self):
        return self.get_prices()


def test_data_kept_on_an_instance_still_names_its_source_when_reused():
    holder = _Holder()

    with collect_sources() as first:
        holder.get_prices()
        holder.get_rates()
    assert first == {"FinancialModelingPrep", "USTreasury"}

    # Nothing is retrieved again, yet each answer names where its data came from.
    with collect_sources() as through_method:
        holder.get_prices()
    with collect_sources() as through_attribute:
        holder.get_returns()
    with collect_sources() as through_property:
        _ = holder.summary

    assert through_method == {"FinancialModelingPrep"}
    assert through_attribute == {"FinancialModelingPrep"}
    assert through_property == {"FinancialModelingPrep"}


@track_sources
class _Statements:
    """Looks up the listing currency of its tickers before serving its statements."""

    def __init__(self):
        self._statistics = pd.DataFrame()
        self._statement = pd.DataFrame()

    def get_statistics(self):
        if self._statistics.empty:
            record_source("YahooFinance")
            self._statistics = pd.DataFrame({"AAPL": ["USD"]}, index=["Currency"])
        return self._statistics

    def get_statement(self):
        record_source("FinancialModelingPrep")
        with without_sources():
            currency = self.get_statistics().loc["Currency", "AAPL"]
        self._statement = pd.DataFrame({"AAPL": [1.0]}, index=[f"Revenue ({currency})"])
        return self._statement


def test_a_lookup_without_sources_leaves_only_the_source_of_the_answer():
    statements = _Statements()

    with collect_sources() as statement_sources:
        statements.get_statement()
    assert statement_sources == {"FinancialModelingPrep"}

    # Shown later from the same instance, the looked up data names its own source only.
    with collect_sources() as statistics_sources:
        statements.get_statistics()
    assert statistics_sources == {"YahooFinance"}

    with collect_sources() as again:
        statements.get_statement()
    assert again == {"FinancialModelingPrep"}


def test_without_sources_records_nothing_outside_a_collection():
    with without_sources():
        record_source("FRED")

    with collect_sources() as sources, without_sources():
        record_source("FRED")
    assert sources == set()


def test_a_tracked_method_runs_unchanged_outside_a_collection():
    holder = _Holder()

    assert holder.get_prices()["Close"].iloc[0] == 1.0
    assert sources_model.PROVENANCE_ATTRIBUTE not in vars(holder)


def test_a_fresher_publisher_is_named_only_when_it_extends_the_history():
    months = pd.period_range("2026-01", periods=3, freq="M")
    history = pd.DataFrame({"United States": [0.04, 0.041, 0.042]}, index=months)
    agreeing = pd.DataFrame(
        {"United States": [0.042, 0.043]},
        index=pd.period_range("2026-03", periods=2, freq="M"),
    )
    disagreeing = agreeing + 0.01

    with collect_sources() as extended:
        economics_helpers.extend_with_recent(
            history, agreeing, "United States", {"BLS"}
        )
    with collect_sources() as unchanged:
        economics_helpers.extend_with_recent(
            history, disagreeing, "United States", {"BLS"}
        )

    assert extended == {"BLS"}
    assert unchanged == set()


def test_choose_sources_takes_each_country_from_its_most_recent_source():
    months = pd.period_range("2026-01", periods=3, freq="M")
    eurostat = pd.DataFrame({"Germany": [1.0, 2.0, 3.0]}, index=months)
    bis = pd.DataFrame(
        {"Germany": [1.0, 2.0, None], "United States": [1.0, 2.0, 3.0]}, index=months
    )

    assert economics_helpers.choose_sources([eurostat, bis]) == {
        "Germany": 0,
        "United States": 1,
    }


def test_an_answer_lists_its_sources():
    frame = pd.DataFrame({"AAPL": [1.0]}, index=["2026"])

    answer = format_result(frame, sources=["FinancialModelingPrep"])

    assert read_answer(answer)["_sources"] == ["FinancialModelingPrep"]
    assert "_sources" not in format_result(frame)


def test_combined_sources_name_only_the_source_of_each_requested_country():
    from financetoolkit import Economics

    months = pd.period_range("2026-01", periods=3, freq="M")

    def eurostat():
        record_source("Eurostat")
        return pd.DataFrame({"Germany": [1.0, 2.0, 3.0]}, index=months)

    def bis():
        record_source("BIS")
        return pd.DataFrame(
            {"Germany": [1.0, 2.0, None], "United States": [1.0, 2.0, 3.0]},
            index=months,
        )

    economics = Economics(start_date="2026-01-01", end_date="2026-03-31")

    for countries, expected in (
        (["United States"], {"BIS"}),
        (["Germany"], {"Eurostat"}),
        (None, {"BIS", "Eurostat"}),
    ):
        with collect_sources() as sources:
            economics._combine_sources_for([(eurostat, None), (bis, None)], countries)
        assert sources == expected


def test_a_euro_member_without_a_source_of_its_own_brings_the_euro_area_source():
    from financetoolkit import Economics

    days = pd.date_range("2026-12-01", periods=3)
    retrieved = []

    def area():
        retrieved.append("Euro Area")
        return pd.DataFrame({"Euro Area": [0.02, 0.02, 0.02]}, index=days)

    def states():
        retrieved.append("United States")
        return pd.DataFrame({"United States": [0.04, 0.04, 0.04]}, index=days)

    economics = Economics(start_date="2026-12-01", end_date="2026-12-03")
    sources = [(area, "Euro Area"), (states, "United States")]

    economics._combine_sources_for(sources, ["United States"])
    assert retrieved == ["United States"]

    retrieved.clear()
    combined = economics._combine_sources_for(sources, ["United States", "Germany"])
    assert sorted(retrieved) == ["Euro Area", "United States"]
    assert "Euro Area" in combined.columns


@track_sources
class _DictHolder:
    """Keeps retrieved data in a dictionary it fills between calls, as Economics does
    with the Global Macro Database."""

    def __init__(self):
        self._datasets = {}

    def get_dataset(self, key):
        if key not in self._datasets:
            record_source("GMDB")
            self._datasets[key] = pd.DataFrame({"Value": [1.0]})
        return self._datasets[key]


def test_data_stored_in_a_kept_dictionary_still_names_its_source_when_reused():
    holder = _DictHolder()

    with collect_sources() as first:
        holder.get_dataset(False)
    with collect_sources() as reused:
        holder.get_dataset(False)

    assert first == {"GMDB"}
    assert reused == {"GMDB"}


def test_the_shared_gmdb_copy_and_its_cache_hit_name_the_gmdb(monkeypatch, tmp_path):
    from financetoolkit.cache.cache_controller import Cache  # noqa: PLC0415
    from financetoolkit.economics.sources import gmdb_model  # noqa: PLC0415

    dataset = pd.DataFrame(
        {("govdebt", "United States"): [2.0e7, 2.1e7]}, index=[2023, 2024]
    )
    downloads = []

    class FakeResponse:
        content = b""

        def raise_for_status(self):
            return None

    def fake_get_request(url, **kwargs):
        # The real get_request records the URL it requests.
        record_url(url)
        downloads.append(url)
        return FakeResponse()

    monkeypatch.setattr(gmdb_model, "get_latest_version", lambda: "2026_09")
    monkeypatch.setattr(gmdb_model, "get_request", fake_get_request)
    monkeypatch.setattr(
        gmdb_model, "_parse_dataset", lambda content, include_forecasts: dataset
    )
    monkeypatch.setattr(gmdb_model, "_SHARED_DATASETS", {})
    cache = Cache(location=tmp_path)

    answers = []
    for clear_shared_copy in (True, True, False):
        # Cleared as in a new process: the dataset is downloaded, then read from the
        # cache, then served from the copy kept in memory.
        if clear_shared_copy:
            gmdb_model._SHARED_DATASETS.clear()
        with collect_sources() as sources:
            gmdb_model.get_shared_dataset(cache=cache)
        answers.append(sources)

    assert len(downloads) == 1
    assert answers == [{"GlobalMacroDatabase"}] * 3
