"""Historical Caching Tests"""

import threading
import time

import pandas as pd
import pytest

from financetoolkit import historical_model
from financetoolkit.cache import cache_controller


@pytest.fixture(name="cache")
def fixture_cache(tmp_path):
    """Provide a cache backed by an isolated temporary database."""
    cache_controller.reset_cache_registry()

    yield cache_controller.Cache(location=tmp_path / "cache.db")

    cache_controller.reset_cache_registry()


@pytest.fixture(name="recorded_requests")
def fixture_recorded_requests(monkeypatch):
    """Replace the external price call with a recorder returning synthetic bars."""
    requests: list[dict] = []

    def fake_get_historical_data(ticker, api_key, start, end, **kwargs):
        requests.append({"ticker": ticker, "start": start, "end": end})

        index = pd.period_range(start=start, end=end, freq="D")

        return pd.DataFrame(
            {
                "Open": 1.0,
                "High": 1.0,
                "Low": 1.0,
                "Close": 1.0,
                "Adj Close": 1.0,
                "Volume": 100.0,
                "Dividends": 0.0,
            },
            index=index,
        )

    monkeypatch.setattr(
        historical_model.fmp_model, "get_historical_data", fake_get_historical_data
    )

    return requests


def collect(tickers, start, end, cache):
    """Run the historical collection against the stubbed source."""
    return historical_model.get_historical_data(
        tickers=tickers,
        api_key="test-key",
        enforce_source="FinancialModelingPrep",
        start=start,
        end=end,
        interval="1d",
        show_errors=False,
        cache=cache,
    )


def test_second_identical_run_makes_no_request(cache, recorded_requests):
    """Test that repeating the same request is served entirely from the cache."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)

    assert len(recorded_requests) == 1

    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)

    assert len(recorded_requests) == 1


def test_widening_the_period_only_requests_the_new_years(cache, recorded_requests):
    """Test that an earlier start date requests only the period not yet held."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)
    recorded_requests.clear()

    collect(["AAPL"], "2018-01-01", "2020-12-31", cache)

    assert len(recorded_requests) == 1
    assert recorded_requests[0]["start"] == "2018-01-01"
    assert recorded_requests[0]["end"] == "2019-12-31"


def test_adding_a_ticker_only_requests_that_ticker(cache, recorded_requests):
    """Test that extending the ticker list leaves the existing tickers untouched."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)
    recorded_requests.clear()

    collect(["AAPL", "MSFT"], "2020-01-01", "2020-12-31", cache)

    assert [request["ticker"] for request in recorded_requests] == ["MSFT"]


def test_widened_period_returns_the_full_range(cache, recorded_requests):
    """Test that the cached and freshly fetched halves are returned as one frame."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)

    historical_data, _ = collect(["AAPL"], "2018-01-01", "2020-12-31", cache)

    assert historical_data.index.min() == pd.Period("2018-01-01", freq="D")
    assert historical_data.index.max() == pd.Period("2020-12-31", freq="D")


def test_cumulative_return_is_recomputed_over_the_merged_window(
    cache, recorded_requests
):
    """Test that the window dependent columns reflect the merged range, not the fetch."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)

    historical_data, _ = collect(["AAPL"], "2018-01-01", "2020-12-31", cache)

    cumulative_return = historical_data["Cumulative Return"]["AAPL"]

    # The series is flat, so what matters is the column spanning the merged window.
    assert cumulative_return.notna().all()
    assert cumulative_return.loc[pd.Period("2018-06-01", freq="D")] == 1.0


def test_without_a_cache_every_run_requests_again(recorded_requests):
    """Test that behaviour is unchanged when no cache is supplied."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", None)
    collect(["AAPL"], "2020-01-01", "2020-12-31", None)

    assert len(recorded_requests) == 2


def test_price_history_is_cached_under_the_serving_provider(cache, recorded_requests):
    """Test that the cache source names the provider that actually served the data."""
    collect(["AAPL"], "2020-01-01", "2020-12-31", cache)

    contents = {(entry["source"], entry["dataset"]) for entry in cache.get_contents()}

    assert ("FinancialModelingPrep", "historical") in contents


def test_a_yahoo_served_ticker_is_cached_under_yahoo_finance(cache, monkeypatch):
    """Test that a ticker falling through to Yahoo Finance is stored as such."""
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_historical_data",
        lambda **kwargs: pd.DataFrame(),  # noqa: ARG005
    )

    def fake_yfinance(ticker, start, end, **kwargs):  # noqa: ARG001
        index = pd.period_range(start=start, end=end, freq="D")

        return pd.DataFrame(
            {
                "Open": 1.0,
                "High": 1.0,
                "Low": 1.0,
                "Close": 1.0,
                "Adj Close": 1.0,
                "Volume": 100.0,
            },
            index=index,
        )

    monkeypatch.setattr(
        historical_model.yfinance_model, "get_historical_data", fake_yfinance
    )

    historical_model.get_historical_data(
        tickers=["AAPL"],
        api_key="test-key",
        enforce_source=None,
        start="2020-01-01",
        end="2020-12-31",
        interval="1d",
        show_errors=False,
        cache=cache,
    )

    contents = {(entry["source"], entry["dataset"]) for entry in cache.get_contents()}

    assert ("YahooFinance", "historical") in contents
    assert ("FinancialModelingPrep", "historical") not in contents


def test_a_truncated_fmp_response_falls_back_to_yahoo_finance(cache, monkeypatch):
    """A non-empty but drastically truncated FMP response (observed with FMP's
    lower-tier commodities data: a few weeks back instead of the requested
    years) must still trigger the Yahoo fallback, not be silently accepted as
    "the data" just because it isn't literally empty."""

    def fake_fmp_thin_response(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        # Only the last 30 days of a 20-year requested window.
        index = pd.period_range(end="2020-12-31", periods=30, freq="D")
        return pd.DataFrame(
            {
                "Open": 1.0,
                "High": 1.0,
                "Low": 1.0,
                "Close": 1.0,
                "Adj Close": 1.0,
                "Volume": 100.0,
                "Dividends": 0.0,
            },
            index=index,
        )

    monkeypatch.setattr(
        historical_model.fmp_model, "get_historical_data", fake_fmp_thin_response
    )

    def fake_yfinance(ticker, start, end, **kwargs):  # noqa: ARG001
        index = pd.period_range(start=start, end=end, freq="D")
        return pd.DataFrame(
            {
                "Open": 1.0,
                "High": 1.0,
                "Low": 1.0,
                "Close": 1.0,
                "Adj Close": 1.0,
                "Volume": 100.0,
            },
            index=index,
        )

    monkeypatch.setattr(
        historical_model.yfinance_model, "get_historical_data", fake_yfinance
    )

    historical_data, _ = historical_model.get_historical_data(
        tickers=["GC=F"],
        api_key="test-key",
        enforce_source=None,
        start="2000-01-01",
        end="2020-12-31",
        interval="1d",
        show_errors=False,
        cache=cache,
    )

    assert historical_data.index.min() == pd.Period("2000-01-01", freq="D")

    contents = {(entry["source"], entry["dataset"]) for entry in cache.get_contents()}
    assert ("YahooFinance", "historical") in contents
    assert ("FinancialModelingPrep", "historical") not in contents


def test_a_response_covering_the_requested_span_is_not_treated_as_truncated(
    cache, recorded_requests
):
    """A full response over a genuinely long requested window must not be
    discarded -- only a response that falls short of what was asked for
    should ever trigger the Yahoo fallback."""
    historical_data, _ = collect(["AAPL"], "2020-01-01", "2020-12-31", cache)

    assert not historical_data.empty
    contents = {(entry["source"], entry["dataset"]) for entry in cache.get_contents()}
    assert ("FinancialModelingPrep", "historical") in contents


def test_intraday_data_is_cached(cache, monkeypatch):
    """Test that intraday bars are cached rather than silently refetched."""
    calls: list[str] = []

    def fake_intraday(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        calls.append(ticker)
        index = pd.period_range(start=start, end=end, freq="h")

        return pd.DataFrame(
            {
                "Open": 1.0,
                "High": 1.0,
                "Low": 1.0,
                "Close": 1.0,
                "Adj Close": 1.0,
                "Volume": 100.0,
            },
            index=index,
        )

    monkeypatch.setattr(historical_model.fmp_model, "get_intraday_data", fake_intraday)
    # The exchange of the listing, from FinancialModelingPrep's quote, and its time zone,
    # which Yahoo Finance's statistics of the listing hold.
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_financial_data",
        lambda url, **kwargs: pd.DataFrame([{"symbol": "AAPL", "exchange": "NASDAQ"}]),
    )
    monkeypatch.setattr(
        historical_model.yfinance_model,
        "get_historical_statistics",
        lambda ticker: pd.Series({"Exchange Timezone Name": "America/New_York"}),
    )

    def run():
        return historical_model.get_historical_data(
            tickers=["AAPL"],
            api_key="test-key",
            start="2024-01-01",
            end="2024-01-02",
            interval="1hour",
            show_errors=False,
            cache=cache,
        )

    run()

    assert len(calls) == 1
    assert ("FinancialModelingPrep", "intraday") in {
        (entry["source"], entry["dataset"]) for entry in cache.get_contents()
    }

    run()

    assert len(calls) == 1


def test_cached_intraday_bars_outlast_a_failed_request(cache, monkeypatch, caplog):
    """Yahoo Finance's few days do not take the place of a longer cached history."""

    def hourly(start, end):
        return pd.DataFrame(
            dict.fromkeys(("Open", "High", "Low", "Close", "Volume"), 1.0),
            index=pd.period_range(start=start, end=end, freq="h").asfreq("min"),
        )

    answers = {"fmp": hourly}
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_intraday_data",
        lambda start, end, **_: answers["fmp"](start, end),
    )
    monkeypatch.setattr(historical_model, "get_bar_timezone", lambda **_: "UTC")
    monkeypatch.setattr(
        historical_model.yfinance_model,
        "get_intraday_data",
        lambda start, end, **_: hourly("2024-01-09", end),
    )

    def run(end):
        data, _ = historical_model.get_historical_data(
            tickers=["AAPL"],
            api_key="test-key",
            start="2024-01-01",
            end=end,
            interval="1hour",
            return_column="Close",
            show_errors=False,
            cache=cache,
        )
        return data

    run("2024-01-10")
    answers["fmp"] = lambda *_: pd.DataFrame(columns=["LIMIT REACH"])

    assert str(run("2024-01-12").index[0]).startswith("2024-01-01")
    assert "could not be updated by Financial Modeling Prep" in caplog.text
    assert {entry["source"] for entry in cache.get_contents()} == {
        "FinancialModelingPrep"
    }

    # The part Yahoo Finance has more bars of than the cache comes from Yahoo Finance.
    assert str(run("2024-02-20").index[-1]).startswith("2024-02-20")


def bars(start, end):
    """Synthetic daily bars for the requested range."""
    return pd.DataFrame(
        {
            "Open": 1.0,
            "High": 1.0,
            "Low": 1.0,
            "Close": 1.0,
            "Adj Close": 1.0,
            "Volume": 100.0,
        },
        index=pd.period_range(start=start, end=end, freq="D"),
    )


def collect_from_any_provider(start, end, cache):
    """Run the collection with both providers allowed."""
    data, _ = historical_model.get_historical_data(
        tickers=["AAPL"],
        api_key="test-key",
        enforce_source=None,
        start=start,
        end=end,
        interval="1d",
        show_errors=False,
        cache=cache,
    )

    return data


def test_a_gap_served_by_the_other_provider_returns_the_full_range(cache, monkeypatch):
    """Cached FMP prices extended by Yahoo Finance are not cut down to the gap."""
    fmp_available = {"value": True}
    yahoo_requests: list[tuple[str, str]] = []

    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_historical_data",
        lambda ticker, api_key, start, end, **kwargs: (  # noqa: ARG005
            bars(start, end) if fmp_available["value"] else pd.DataFrame()
        ),
    )

    def fake_yfinance(ticker, start, end, **kwargs):  # noqa: ARG001
        yahoo_requests.append((start, end))
        return bars(start, end)

    monkeypatch.setattr(
        historical_model.yfinance_model, "get_historical_data", fake_yfinance
    )

    collect_from_any_provider("2018-01-01", "2020-12-31", cache)
    fmp_available["value"] = False

    data = collect_from_any_provider("2018-01-01", "2021-12-31", cache)

    assert str(data.index.min()) == "2018-01-01"
    assert str(data.index.max()) == "2021-12-31"
    # The gap first, then the whole range from the provider that has it now.
    assert yahoo_requests[-1] == ("2018-01-01", "2021-12-31")


def test_a_gap_that_cannot_be_retrieved_returns_the_cached_part(cache, monkeypatch):
    """A failed extension returns what is cached and is retried on the next run."""
    fmp_requests: list[tuple[str, str]] = []
    fmp_available = {"value": True}

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        fmp_requests.append((start, end))
        return bars(start, end) if fmp_available["value"] else pd.DataFrame()

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)
    monkeypatch.setattr(
        historical_model.yfinance_model,
        "get_historical_data",
        lambda **kwargs: pd.DataFrame(),  # noqa: ARG005
    )

    collect_from_any_provider("2018-01-01", "2020-12-31", cache)
    fmp_available["value"] = False

    data = collect_from_any_provider("2018-01-01", "2021-12-31", cache)

    assert str(data.index.min()) == "2018-01-01"
    assert str(data.index.max()) == "2020-12-31"

    fmp_available["value"] = True
    requests_before = len(fmp_requests)
    data = collect_from_any_provider("2018-01-01", "2021-12-31", cache)

    assert len(fmp_requests) == requests_before + 1
    assert str(data.index.max()) == "2021-12-31"


def test_a_key_prefers_financial_modeling_prep_over_cached_yahoo_finance_data(
    cache, monkeypatch
):
    """Prices Yahoo Finance served before the key was set do not stand in for FMP's."""
    requests_made = {"fmp": 0, "yahoo": 0}
    fmp_has_data = {"value": True}

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        requests_made["fmp"] += 1
        return bars(start, end) if fmp_has_data["value"] else pd.DataFrame()

    def fake_yfinance(ticker, start, end, **kwargs):  # noqa: ARG001
        requests_made["yahoo"] += 1
        return bars(start, end)

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)
    monkeypatch.setattr(
        historical_model.yfinance_model, "get_historical_data", fake_yfinance
    )

    def collect_with(api_key):
        data, _ = historical_model.get_historical_data(
            tickers=["AAPL"],
            api_key=api_key,
            start="2020-01-01",
            end="2020-12-31",
            interval="1d",
            show_errors=False,
            cache=cache,
        )
        return data

    collect_with("")
    assert requests_made == {"fmp": 0, "yahoo": 1}

    # A ticker FinancialModelingPrep has no data for falls back to the cached copy.
    fmp_has_data["value"] = False
    assert not collect_with("key").empty
    assert requests_made == {"fmp": 1, "yahoo": 1}

    # Otherwise FinancialModelingPrep's own prices are retrieved and cached.
    fmp_has_data["value"] = True
    collect_with("key")
    collect_with("key")
    assert requests_made == {"fmp": 2, "yahoo": 1}


def test_a_longer_yahoo_finance_history_is_remembered(cache, monkeypatch):
    """A Free plan's 5 years lose to Yahoo Finance's 20, without asking FMP each time."""
    requests_made = {"fmp": 0, "yahoo": 0}

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        requests_made["fmp"] += 1
        return bars(max(start, "2020-01-01"), end)

    def fake_yfinance(ticker, start, end, **kwargs):  # noqa: ARG001
        requests_made["yahoo"] += 1
        return bars(start, end)

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)
    monkeypatch.setattr(
        historical_model.yfinance_model, "get_historical_data", fake_yfinance
    )

    for _ in range(3):
        data, _ = historical_model.get_historical_data(
            tickers=["AAPL"],
            api_key="key",
            start="2005-01-01",
            end="2024-12-31",
            interval="1d",
            show_errors=False,
            cache=cache,
        )

        assert str(data.index.min()) == "2005-01-01"

    assert requests_made == {"fmp": 1, "yahoo": 1}


def test_a_new_dividend_adjustment_retrieves_the_whole_range_again(cache, monkeypatch):
    """Cached adjusted prices from before a dividend are not joined to rescaled ones."""
    fmp_requests: list[tuple[str, str]] = []
    adjustment = {"factor": 1.0}

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        fmp_requests.append((start, end))
        # FinancialModelingPrep answers with a year before the start as well, so a gap
        # overlaps the cached part.
        data = bars(str(pd.Timestamp(start) - pd.Timedelta(days=365))[:10], end)
        # A dividend that went ex after the first run scales every earlier Adj Close.
        data["Adj Close"] = adjustment["factor"]
        return data

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)

    collect_from_any_provider("2018-01-01", "2020-12-31", cache)
    adjustment["factor"] = 0.98

    data = collect_from_any_provider("2018-01-01", "2021-12-31", cache)

    assert fmp_requests[-1] == ("2018-01-01", "2021-12-31")
    assert (data["Adj Close"] == 0.98).all().all()


def test_prices_without_their_adjusted_close_are_not_cached(cache, monkeypatch):
    """A failed adjusted close or dividends request is returned but not stored."""
    fmp_requests: list[tuple[str, str]] = []

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        fmp_requests.append((start, end))
        # The prices came back, the adjusted close request hit a rate limit.
        data = bars(start, end)
        data.attrs["incomplete"] = True
        return data

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)

    collect_from_any_provider("2018-01-01", "2020-12-31", cache)
    collect_from_any_provider("2018-01-01", "2020-12-31", cache)

    assert len(fmp_requests) == 2


def test_a_failure_of_another_ticker_does_not_stop_caching(cache, monkeypatch):
    """A ticker fetched while another one fails concurrently is still cached."""
    requests: list[str] = []
    aapl_started = threading.Event()

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        requests.append(ticker)
        if ticker == "AAPL":
            aapl_started.set()
            time.sleep(0.3)
            return bars(start, end)
        # BADX fails while the request of AAPL is in flight.
        aapl_started.wait()
        historical_model.error_model.report_request_failure()
        return pd.DataFrame()

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)
    # Without a Yahoo Finance fallback, so only the FMP requests count.
    monkeypatch.setattr(
        historical_model.yfinance_model,
        "get_historical_data",
        lambda *args, **kwargs: pd.DataFrame(),  # noqa: ARG005
    )

    for _ in range(2):
        historical_model.get_historical_data(
            tickers=["AAPL", "BADX"],
            api_key="test-key",
            enforce_source=None,
            start="2018-01-01",
            end="2020-12-31",
            interval="1d",
            show_errors=False,
            cache=cache,
        )

    assert requests.count("AAPL") == 1


def test_a_corrected_latest_price_does_not_retrieve_the_whole_range(cache, monkeypatch):
    """Only the latest cached date differing, as an intraday close does, is no new basis."""
    fmp_requests: list[tuple[str, str]] = []
    run = {"number": 0}

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        fmp_requests.append((start, end))
        data = bars(str(pd.Timestamp(start) - pd.Timedelta(days=365))[:10], end)
        if run["number"] == 0:
            # The first run ended during the trading day of its last date.
            data.loc[data.index[-1], ["Close", "Adj Close"]] = 1.05
        return data

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)

    collect_from_any_provider("2018-01-01", "2020-12-31", cache)
    run["number"] = 1
    collect_from_any_provider("2018-01-01", "2021-12-31", cache)

    assert fmp_requests[-1] != ("2018-01-01", "2021-12-31")


def test_too_few_shared_dates_are_not_compared():
    """A median of a few prices is not taken as a new adjustment."""
    cached = bars("2020-01-01", "2020-01-04")
    new = bars("2020-01-02", "2020-01-10")
    new["Adj Close"] = 0.9

    assert not historical_model._adjustment_changed(cached, new)
    assert historical_model._adjustment_changed(bars("2020-01-01", "2020-01-20"), new)


def test_a_split_retrieves_the_whole_range_again(cache, monkeypatch):
    """A split rescales Close and Adj Close alike, which is a new basis as well."""
    fmp_requests: list[tuple[str, str]] = []
    price = {"value": 400.0}

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        fmp_requests.append((start, end))
        data = bars(str(pd.Timestamp(start) - pd.Timedelta(days=365))[:10], end)
        data[["Open", "High", "Low", "Close", "Adj Close"]] = price["value"]
        return data

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)

    collect_from_any_provider("2018-01-01", "2020-12-31", cache)
    # A 4-for-1 split after the first run divides the whole history by four.
    price["value"] = 100.0

    data = collect_from_any_provider("2018-01-01", "2021-12-31", cache)

    assert fmp_requests[-1] == ("2018-01-01", "2021-12-31")
    assert (data["Close"] == 100.0).all().all()
    assert not historical_model._adjustment_changed(
        bars("2020-01-01", "2020-01-20"), bars("2020-01-01", "2020-01-20")
    )
    split = bars("2020-01-01", "2020-01-20")
    split[["Close", "Adj Close"]] = 0.25
    assert historical_model._adjustment_changed(bars("2020-01-01", "2020-01-20"), split)


def test_yahoo_finance_prices_stored_by_an_older_yfinance_are_fetched_again(
    cache, monkeypatch
):
    """Test that a Yahoo Finance frame cached without the quote currency marker, as yfinance
    before 1.6 stored London prices in pounds, is not served."""
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_historical_data",
        lambda **kwargs: pd.DataFrame(),  # noqa: ARG005
    )

    def bars(close, start, end):
        return pd.DataFrame(
            {
                "Open": close,
                "High": close,
                "Low": close,
                "Close": close,
                "Adj Close": close,
                "Volume": 100.0,
            },
            index=pd.period_range(start=start, end=end, freq="D"),
        )

    cache.store(
        source="YahooFinance",
        dataset="historical",
        entity="ULVR.L",
        data=bars(50.4, "2020-01-01", "2020-12-31"),
        start="2020-01-01",
        end="2020-12-31",
        parameters={
            "interval": "1d",
            "return_column": "Adj Close",
            "include_dividends": True,
            "divide_ohlc_by": None,
            "user_subscription": "Free",
        },
    )

    monkeypatch.setattr(
        historical_model.yfinance_model,
        "get_historical_data",
        lambda ticker, start, end, **kwargs: bars(5040.0, start, end),  # noqa: ARG005
    )

    historical_data, _ = historical_model.get_historical_data(
        tickers=["ULVR.L"],
        api_key="test-key",
        enforce_source=None,
        start="2020-01-01",
        end="2020-12-31",
        interval="1d",
        show_errors=False,
        cache=cache,
    )

    assert (historical_data["Close"].stack().dropna() == 5040.0).all()


def fmp_prices_with_dividends(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
    """
    FinancialModelingPrep prices a year either side of the range with a quarterly dividend, whose adjusted close is
    built from every dividend in the window, so each window is on the basis of its own last day.
    """
    days = pd.period_range(
        pd.Timestamp(start) - pd.Timedelta(days=365),
        pd.Timestamp(end) + pd.Timedelta(days=365),
        freq="D",
    )
    elapsed = (days.to_timestamp() - pd.Timestamp("2000-01-01")).days.to_numpy()
    close = pd.Series(50 * 1.0002**elapsed, index=days)
    dividends = pd.Series(
        [0.5 if day.day == 1 and day.month % 3 == 0 else 0.0 for day in days],
        index=days,
    )
    data = pd.DataFrame(
        {
            "Open": close,
            "High": close,
            "Low": close,
            "Close": close,
            "Adj Close": historical_model.fmp_model._unrounded_adjusted_close(
                close, close, dividends
            ),
            "Volume": 100.0,
            "Dividends": dividends,
        }
    )
    return data


def test_overlapping_requests_keep_the_cache_on_one_adjustment_basis(
    cache, tmp_path, monkeypatch
):
    """A range retrieved again after a new adjustment replaces what is stored, so no false return sits at the join."""
    monkeypatch.setattr(
        historical_model.fmp_model, "get_historical_data", fmp_prices_with_dividends
    )

    collect_from_any_provider("2019-01-01", "2024-12-31", cache)
    # Starts and ends earlier, so its window is on the basis of another last day.
    collect_from_any_provider("2017-01-01", "2021-06-30", cache)
    again = collect_from_any_provider("2019-01-01", "2024-12-31", cache)
    fresh = collect_from_any_provider(
        "2019-01-01",
        "2024-12-31",
        cache_controller.Cache(location=tmp_path / "fresh.db"),
    )

    pd.testing.assert_series_equal(
        again["Return"]["AAPL"], fresh["Return"]["AAPL"], check_exact=False
    )
    pd.testing.assert_series_equal(
        again["Adj Close"]["AAPL"], fresh["Adj Close"]["AAPL"], check_exact=False
    )


FMP_DAYS = pd.period_range("2015-01-01", "2026-12-01", freq="D")
FMP_CLOSE = pd.Series(
    50
    * 1.0002 ** (FMP_DAYS.to_timestamp() - pd.Timestamp("2015-01-01")).days.to_numpy(),
    index=FMP_DAYS,
)
FMP_DIVIDENDS = pd.Series(
    [0.5 if day.day == 1 and day.month % 3 == 0 else 0.0 for day in FMP_DAYS],
    index=FMP_DAYS,
)


def fmp_prices_on_todays_basis(basis):
    """
    FinancialModelingPrep prices a year either side of the range, with an adjusted close rounded to cents that holds
    every dividend up to today, times `basis` for a dividend that went ex since.
    """
    adjusted = (
        historical_model.fmp_model.helpers.dividend_adjusted_close(
            FMP_CLOSE, FMP_DIVIDENDS
        )
        * basis["value"]
    ).round(2)

    def prices(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        window = slice(
            pd.Period(pd.Timestamp(start) - pd.Timedelta(days=365), freq="D"),
            pd.Period(pd.Timestamp(end) + pd.Timedelta(days=365), freq="D"),
        )
        close = FMP_CLOSE.loc[window]
        dividends = FMP_DIVIDENDS.loc[window]

        return pd.DataFrame(
            {
                "Open": close,
                "High": close,
                "Low": close,
                "Close": close,
                "Adj Close": historical_model.fmp_model._unrounded_adjusted_close(
                    close, adjusted.loc[window], dividends
                ),
                "Volume": 100.0,
                "Dividends": dividends,
            }
        )

    return prices


def test_the_adjusted_close_of_a_day_does_not_depend_on_the_requested_range(
    cache, tmp_path, monkeypatch
):
    """A short and a long range give a day the same adjusted close, in either order and stored or not."""
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_historical_data",
        fmp_prices_on_todays_basis({"value": 1.0}),
    )

    long_first = collect_from_any_provider("2017-01-02", "2024-12-31", cache)
    short_after = collect_from_any_provider("2017-01-02", "2017-01-31", cache)
    short = collect_from_any_provider(
        "2017-01-02",
        "2017-01-31",
        cache_controller.Cache(location=tmp_path / "fresh.db"),
    )

    for data in (long_first, short_after):
        pd.testing.assert_series_equal(
            data["Adj Close"]["AAPL"].loc[short.index],
            short["Adj Close"]["AAPL"],
            # Fitted to FMP's prices in cents, so equal up to that rounding.
            rtol=1e-5,
        )


def test_a_new_dividend_rebases_the_stored_prices_without_a_false_return(
    cache, tmp_path, monkeypatch
):
    """After a dividend that went ex since the stored range, an extended range has the returns of a fresh one."""
    basis = {"value": 1.0}
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_historical_data",
        fmp_prices_on_todays_basis(basis),
    )

    collect_from_any_provider("2019-01-01", "2020-12-31", cache)
    basis["value"] = 0.99
    monkeypatch.setattr(
        historical_model.fmp_model,
        "get_historical_data",
        fmp_prices_on_todays_basis(basis),
    )
    extended = collect_from_any_provider("2019-01-01", "2022-12-31", cache)
    fresh = collect_from_any_provider(
        "2019-01-01",
        "2022-12-31",
        cache_controller.Cache(location=tmp_path / "fresh.db"),
    )

    pd.testing.assert_series_equal(
        extended["Return"]["AAPL"], fresh["Return"]["AAPL"], check_exact=False
    )
    pd.testing.assert_series_equal(
        extended["Adj Close"]["AAPL"], fresh["Adj Close"]["AAPL"], rtol=1e-5
    )


def test_a_remembered_yahoo_finance_history_does_not_hide_earlier_provider_data(
    cache, monkeypatch
):
    """A row cap sends a long request to Yahoo Finance, whose EURUSD starts in December
    2003; a shorter request of earlier years still gets them from FinancialModelingPrep.
    """

    def fake_fmp(ticker, api_key, start, end, **kwargs):  # noqa: ARG001
        # At most about twelve years of rows, counted back from the end.
        return bars(
            max(start, str(pd.Timestamp(end) - pd.Timedelta(days=4400))[:10]), end
        )

    def fake_yfinance(ticker, start, end, **kwargs):  # noqa: ARG001
        return bars(max(start, "2003-12-01"), end)

    monkeypatch.setattr(historical_model.fmp_model, "get_historical_data", fake_fmp)
    monkeypatch.setattr(
        historical_model.yfinance_model, "get_historical_data", fake_yfinance
    )

    def collect_rates(start, end):
        data, _ = historical_model.get_historical_data(
            tickers=["EURUSD"],
            api_key="key",
            start=start,
            end=end,
            interval="1d",
            show_errors=False,
            cache=cache,
        )
        return data

    long_request = collect_rates("1998-12-23", "2026-12-04")
    assert str(long_request.index.min()) == "2003-12-01"

    for _ in range(2):
        earlier = collect_rates("1998-12-23", "2003-12-31")

        assert str(earlier.index.min()) == "1998-12-23"


def xetra_ticker(requested: list[dict]):
    """A stand-in for yfinance.Ticker with daily bars of a share on Xetra, which did not trade
    on Friday 31 December 2021, answering any range as Yahoo Finance does."""

    class XetraTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, start, end, **kwargs):  # noqa: ARG002
            requested.append({"start": start, "end": end})
            days = pd.bdate_range(start, end, inclusive="left", tz="Europe/Berlin")
            days = days[days != pd.Timestamp("2021-12-31", tz="Europe/Berlin")]
            return pd.DataFrame(
                {
                    "Open": 100.0,
                    "High": 100.0,
                    "Low": 100.0,
                    "Close": 100.0,
                    "Adj Close": 100.0,
                    "Volume": 1000,
                    "Dividends": 0.0,
                    "Stock Splits": 0.0,
                },
                index=days,
            )

    return XetraTicker


def test_filling_a_cached_range_without_trading_days_is_no_missing_data(
    cache, monkeypatch, caplog
):
    from financetoolkit import yfinance_model

    requested: list[dict] = []
    monkeypatch.setattr(yfinance_model.yf, "Ticker", xetra_ticker(requested))

    def collect_from(start):
        return historical_model.get_historical_data(
            tickers=["SAP.DE"],
            start=start,
            end="2023-03-31",
            enforce_source="YahooFinance",
            show_errors=True,
            cache=cache,
        )[0]

    # Yahoo Finance is asked for a year before the start, so the cache holds the prices
    # from the first trading day of 2022, Monday 3 January.
    collect_from("2023-01-01")
    with caplog.at_level("INFO", logger="financetoolkit"):
        prices = collect_from("2021-12-31")

    # The range the cache lacks, from Friday 31 December to Sunday 2 January, was asked for
    # and holds no trading day: that is no data missing for SAP.DE.
    assert len(requested) == 2  # noqa: PLR2004
    assert not [record for record in caplog.records if record.levelno >= 30]
    assert str(prices.index[0]) == "2022-01-03"
