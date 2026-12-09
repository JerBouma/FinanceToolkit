"""Tests that an MCP answer says what it leaves out and why, keeps the time of a date-time,
and reads the same from the cache as when it was worked out, in any server process."""

import pandas as pd
import pytest
import requests

from financetoolkit import fmp_model, yfinance_model
from financetoolkit.economics.helpers import collect_cached_data, collect_ranged_data
from financetoolkit.mcp_server.registry import formatting_model
from financetoolkit.mcp_server.registry.diagnostics_model import (
    call_state_notes,
    capture_call_messages,
    current_call_qualifiers,
    missing_data_notes,
)
from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider
from financetoolkit.utilities.logger_model import QUALIFIES_ANSWER, get_logger


def response(url: str, text: str, status: int = 200) -> requests.Response:
    """A response of a source as the request layer receives it."""
    answer = requests.Response()
    answer.status_code = status
    answer._content = text.encode()
    answer.url = url
    return answer


# ── The time of a date-time is kept (#903) ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (pd.Timestamp("2026-12-04 21:00:01"), "2026-12-04 21:00:01"),
        (pd.Timestamp("2026-11-16 08:50:00"), "2026-11-16 08:50"),
        (pd.Timestamp("2026-12-04"), "2026-12-04"),
        (pd.Timestamp("2026-12-05 22:28:22", tz="UTC"), "2026-12-05 22:28:22 UTC"),
        (
            pd.Timestamp("2026-12-04 16:00", tz="America/New_York"),
            "2026-12-04 21:00 UTC",
        ),
    ],
)
def test_a_date_time_keeps_its_time_and_a_date_stays_a_date(value, expected):
    quote = pd.DataFrame({"AAPL": [value, 278.5]}, index=["Timestamp", "Price"])
    releases = pd.DataFrame(
        {"Event": ["GDP Growth Rate QoQ (Q3)"]}, index=pd.DatetimeIndex([value])
    )

    quote_rows = formatting_model._df_to_records(quote)
    release_rows = formatting_model._df_to_records(releases)

    assert quote_rows[0]["AAPL"] == expected
    assert release_rows[0]["date"] == expected


# ── An answer with rows names what it leaves out (#907) ─────────────────────────────────────


def unreachable(*arguments):  # noqa: ARG001
    raise requests.ConnectionError("refused")


def test_a_source_that_could_not_be_reached_is_named_beside_the_rows(tmp_path):
    with capture_call_messages() as messages:
        collect_cached_data(
            source="JapanMinistryOfFinance",
            dataset="yields",
            entity="jgb",
            fetch=unreachable,
            description="Japanese government bond yields",
        )
        qualifiers = list(current_call_qualifiers() or [])

    assert missing_data_notes(messages, qualifiers) == [
        "Could not reach JapanMinistryOfFinance for the Japanese government bond yields "
        "(refused). No data is returned for it."
    ]


def test_a_cached_copy_standing_in_for_a_source_is_named(tmp_path):
    from financetoolkit.cache import cache_controller

    cache = cache_controller.Cache(location=str(tmp_path / "cache.sqlite"))
    cache_controller.set_active_cache(cache)
    first_half = pd.DataFrame(
        {"Bund": [0.025] * 10},
        index=pd.period_range("2025-11-01", periods=10, freq="D"),
    )
    try:
        cache.store(
            source="Bundesbank",
            dataset="yields",
            entity="bund",
            data=first_half,
            start="2025-11-01",
            end="2025-11-10",
        )

        with capture_call_messages() as messages:
            # The rest of the month cannot be retrieved, so the cached days stand in.
            served = collect_ranged_data(
                source="Bundesbank",
                dataset="yields",
                entity="bund",
                fetch=lambda start, end: unreachable(),
                start_date="2025-11-01",
                end_date="2025-11-30",
                description="German government bond yields",
            )
            qualifiers = list(current_call_qualifiers() or [])
    finally:
        cache_controller.clear_active_cache()

    assert not served.empty
    notes = missing_data_notes(messages, qualifiers)
    assert len(notes) == 1
    assert notes[0].startswith("Could not reach Bundesbank for the German government")
    assert "Serving the cached copy instead" in notes[0]


@pytest.mark.parametrize(
    ("log", "qualifies"),
    [
        (lambda: get_logger().error("Could not reach Eurostat for the HICP."), True),
        (lambda: get_logger().critical("The source failed."), True),
        (
            lambda: get_logger().warning(
                "A cached copy stands in for the BoE series.", extra=QUALIFIES_ANSWER
            ),
            True,
        ),
        (lambda: get_logger().warning("Retrying the request once more."), False),
        (lambda: get_logger().info("Obtaining historical data."), False),
    ],
)
def test_errors_and_flagged_warnings_qualify_any_answer(log, qualifies):
    with capture_call_messages() as messages:
        log()
        qualifiers = list(current_call_qualifiers() or [])

    assert bool(missing_data_notes(messages, qualifiers)) is qualifies


def test_a_range_without_its_source_names_the_gap(tmp_path):
    from financetoolkit.cache import cache_controller

    cache_controller.set_active_cache(
        cache_controller.Cache(location=str(tmp_path / "cache.sqlite"))
    )
    try:
        with capture_call_messages() as messages:
            collect_ranged_data(
                source="EEX",
                dataset="futures",
                entity="TTF",
                fetch=lambda start, end: unreachable(),
                start_date="2025-11-01",
                end_date="2025-11-30",
                description="gas futures",
            )
            qualifiers = list(current_call_qualifiers() or [])
    finally:
        cache_controller.clear_active_cache()

    notes = missing_data_notes(messages, qualifiers)
    assert notes and notes[0].startswith("Could not reach EEX for the gas futures")


# ── An answer is not cached while a request failed (#904) ────────────────────────────────


RELEASE = (
    '[{{"date": "{day} 12:30:00", "country": "US", "event": "Retail Sales MoM (Oct)", '
    '"currency": "USD", "impact": "High", "actual": 0.4, "unit": "%"}}]'
)


@pytest.fixture(name="calendar_source")
def fixture_calendar_source(monkeypatch):
    """The economic calendar of FinancialModelingPrep, a release per 90-day window, with
    the answer of the second window set by the test; every request is recorded."""
    served = {"second window": None}
    requested: list[str] = []

    def get_request(url, timeout=60):  # noqa: ARG001
        requested.append(url)
        first_day = url.split("&from=")[1][:10]
        if first_day > "2026-01-01" and served["second window"] is not None:
            text, status = served["second window"]
            return response(url, text, status)
        # A release a few days into the window, within the local dates asked for.
        day = (pd.Timestamp(first_day) + pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        return response(url, RELEASE.format(day=day))

    monkeypatch.setattr(fmp_model, "get_request", get_request)
    monkeypatch.setattr(fmp_model.time, "sleep", lambda seconds: None)
    return served, requested


def ask_calendar(provider: ToolkitProvider):
    with capture_call_messages():
        return provider.call_method(
            module_name="economics",
            method_name="get_economic_calendar",
            category="standalone",
            start_date="2025-11-01",
            end_date="2026-03-31",
            countries=["United States"],
        )


@pytest.mark.parametrize(
    ("second_window", "cached"),
    [
        (None, True),
        (('{"Error Message": "Invalid API KEY. Please retry."}', 401), False),
        (('{"Error Message": "Limit Reach . Please upgrade your plan."}', 200), False),
        (("Too Many Requests", 429), False),
        (("Bad Gateway", 502), False),
    ],
)
def test_an_answer_worked_out_while_a_request_failed_is_not_cached(
    calendar_source, tmp_path, second_window, cached
):
    served, requested = calendar_source
    served["second window"] = second_window
    provider = ToolkitProvider(
        cache_ttl=600,
        database_location=str(tmp_path / "cache.sqlite"),
        api_key="key",
    )

    first = ask_calendar(provider)
    asked = len(requested)
    # The provider answers, a key put right or the source back.
    served["second window"] = None
    again = ask_calendar(provider)

    assert not first.empty
    assert (len(requested) == asked) is cached
    assert len(again) >= len(first)


# ── A cached answer keeps the notes of the Toolkit that worked it out (#904) ───────────────


def eod_prices(url: str) -> str:
    """Daily prices of AAPL as FinancialModelingPrep answers them, none for other symbols."""
    if "symbol=AAPL" not in url:
        return "[]"
    days = pd.bdate_range("2025-01-02", "2025-03-31")
    return pd.DataFrame(
        {
            "symbol": "AAPL",
            "date": days.strftime("%Y-%m-%d"),
            "open": 200.0,
            "high": 201.0,
            "low": 199.0,
            "close": [200.0 + index for index in range(len(days))],
            "adjOpen": 200.0,
            "adjHigh": 201.0,
            "adjLow": 199.0,
            "adjClose": [200.0 + index for index in range(len(days))],
            "volume": 1000,
        }
    ).to_json(orient="records")


@pytest.fixture(name="price_source")
def fixture_price_source(monkeypatch):
    """FinancialModelingPrep with prices of AAPL only and Yahoo Finance without any."""
    requested: list[str] = []

    def get_request(url, timeout=60):  # noqa: ARG001
        requested.append(url)
        return response(url, eod_prices(url) if "historical-price-eod" in url else "[]")

    monkeypatch.setattr(fmp_model, "get_request", get_request)
    monkeypatch.setattr(
        yfinance_model, "get_historical_data", lambda **kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(
        yfinance_model, "get_historical_statistics", lambda ticker: pd.Series()
    )
    return requested


def test_a_cached_answer_has_the_notes_of_the_toolkit_in_another_process(
    price_source, tmp_path
):
    request = {
        "module_name": "toolkit",
        "method_name": "get_historical_data",
        "category": "toolkit",
        "tickers": ["AAPL", "NOPE"],
        "start_date": "2025-01-02",
        "end_date": "2025-03-31",
        "benchmark_ticker": None,
    }
    database = str(tmp_path / "cache.sqlite")
    notes = []

    # Each provider is a server process of its own on the same database.
    for _ in range(2):
        provider = ToolkitProvider(
            cache_ttl=600, database_location=database, api_key="key"
        )
        with capture_call_messages():
            provider.call_method(**request)
            notes.append(call_state_notes())
        asked = len(price_source)

    assert notes[0] == notes[1]
    assert "No data found for the following tickers: NOPE" in notes[0]
    # The second process answered from the cache.
    assert len(price_source) == asked


# ── Filled rows say why a ticker has no bar there (#903) ────────────────────────────────────


@pytest.mark.parametrize(
    ("index", "reason"),
    [
        (
            pd.period_range("2026-12-03 14:00", periods=4, freq="min"),
            "outside the trading hours of its exchange",
        ),
        (
            pd.period_range("2026-12-03 14:00", periods=4, freq="h"),
            "outside the trading hours of its exchange",
        ),
        (
            pd.period_range("2026-12-22", periods=4, freq="D"),
            "a holiday on its exchange",
        ),
    ],
)
def test_a_filled_row_names_why_the_ticker_did_not_trade(index, reason):
    prices = pd.concat(
        {
            "Close": pd.DataFrame(
                {"AAPL": [1.0, 1.0, 1.1, 1.2], "ASML.AS": [2.0, 2.1, 2.2, 2.3]}
            ),
            "Volume": pd.DataFrame(
                {"AAPL": [10, 0, 10, 10], "ASML.AS": [10, 10, 10, 10]}
            ),
            "Return": pd.DataFrame(
                {"AAPL": [None, None, 0.1, 0.09], "ASML.AS": [None, 0.05, 0.05, 0.05]}
            ),
        },
        axis=1,
    ).set_axis(index)

    notes = formatting_model.filled_day_notes(prices)

    assert len(notes) == 1
    assert notes[0].startswith(f"AAPL did not trade on {index[1]} ({reason}, ")


def fmp_hourly_bars(first: str, hours: int, days: list[str]) -> list[dict]:
    """Hourly bars as FinancialModelingPrep times them, each closing at 100 plus its hour."""
    return [
        {
            "date": (
                pd.Timestamp(f"{day} {first}") + pd.Timedelta(hours=hour)
            ).strftime("%Y-%m-%d %H:%M:%S"),
            "open": 100.0 + hour,
            "high": 100.0 + hour,
            "low": 100.0 + hour,
            "close": 100.0 + hour,
            "volume": 1000,
        }
        for day in days
        for hour in range(hours)
    ]


def test_a_row_off_the_bar_grid_of_a_ticker_is_not_called_outside_its_hours(
    monkeypatch,
):
    from urllib.parse import parse_qs, urlsplit

    from financetoolkit import historical_model

    days = ["2026-12-02", "2026-12-03", "2026-12-04"]
    # New York's hourly bars start at 09:30 local time, Amsterdam's at 09:00, and a coin's
    # around the clock at the full hour in New York time.
    listings = {
        "AAPL": ("NASDAQ", "America/New_York", fmp_hourly_bars("09:30", 7, days)),
        "ASML.AS": ("AMS", "Europe/Amsterdam", fmp_hourly_bars("09:00", 9, days)),
        "BTCUSD": ("CRYPTO", "UTC", fmp_hourly_bars("00:00", 24, days)),
    }

    def financial_data(url, raw=False, **kwargs):
        symbol = parse_qs(urlsplit(url).query)["symbol"][0]
        if "/stable/quote" in url:
            return pd.DataFrame([{"symbol": symbol, "exchange": listings[symbol][0]}])
        return listings[symbol][2]

    monkeypatch.setattr(fmp_model, "get_financial_data", financial_data)
    monkeypatch.setattr(
        yfinance_model,
        "get_historical_statistics",
        lambda ticker: pd.Series({"Exchange Timezone Name": listings[ticker][1]}),
    )

    prices, _ = historical_model.get_historical_data(
        tickers=list(listings),
        api_key="K",
        start="2026-12-03",
        end="2026-12-03",
        interval="1hour",
        return_column="Close",
    )
    notes = formatting_model.filled_day_notes(prices)

    # The coin trades all day: its rows at 30 minutes past the hour, where AAPL has bars,
    # are a matter of its grid, never of trading hours. The same goes for ASML at 14:30
    # and 15:30, within its trading hours, and AAPL at the full hours of the afternoon.
    assert notes == [
        f"{ticker} has no bar starting at {count} of the times in this table, as its bars "
        f"start at {start} past the hour and those of another ticker or the benchmark at "
        "other minutes: those rows repeat the last close with a Volume of 0 and no Return, "
        "so they do not count in returns or volatility. fill_nan=false leaves them empty."
        for ticker, count, start in [
            ("AAPL", 6, ":30"),
            ("ASML.AS", 2, ":00"),
            ("BTCUSD", 7, ":00"),
        ]
    ]
    assert not any("did not trade" in note for note in notes)
    # The coin's 09:00 New York bar is at 14:00 UTC.
    assert prices.loc["2026-12-03 14:00", ("Close", "BTCUSD")] == pytest.approx(109.0)


def test_a_row_on_the_bar_grid_of_a_ticker_is_outside_its_hours():
    # Hourly bars at the full hour with a gap between 12:00 and 16:00: the rows in between
    # are on the ticker's own grid, so it did not trade then.
    index = pd.period_range("2026-12-03 10:00", periods=8, freq="h").asfreq(
        "min", how="start"
    )
    prices = pd.concat(
        {
            "Close": pd.DataFrame(
                {
                    "A": [1.0, 1.1, 1.2, 1.2, 1.2, 1.2, 1.3, 1.4],
                    "B": [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7],
                }
            ),
            "Volume": pd.DataFrame({"A": [10, 10, 10, 0, 0, 0, 10, 10], "B": [10] * 8}),
            "Return": pd.DataFrame(
                {
                    "A": [None, 0.1, 0.09, None, None, None, 0.08, 0.07],
                    "B": [None] + [0.05] * 7,
                }
            ),
        },
        axis=1,
    ).set_axis(index)

    notes = formatting_model.filled_day_notes(prices)

    assert len(notes) == 1
    assert notes[0].startswith(
        "A did not trade on 2026-12-03 13:00, 2026-12-03 14:00, 2026-12-03 15:00 "
        "(outside the trading hours of its exchange, "
    )


# ── A refused API key is one note about the key (#911) ──────────────────────────────────────


@pytest.fixture(name="refused_key_server")
def fixture_refused_key_server(monkeypatch):
    """A server whose FinancialModelingPrep key is refused on every request, with Yahoo
    Finance's prices of the tickers asked for and no statements."""
    import asyncio

    from financetoolkit.mcp_server import mcp_controller

    requested: list[str] = []

    def get_request(url, timeout=60):  # noqa: ARG001
        requested.append(url)
        return response(url, '{"Error Message": "Invalid API KEY. Please retry."}', 401)

    def yahoo_prices(ticker, start, end, **kwargs):  # noqa: ARG001
        index = pd.period_range(start=start, end=end, freq="B")
        return pd.DataFrame(
            {
                "Open": 100.0,
                "High": 100.0,
                "Low": 100.0,
                "Close": 100.0,
                "Adj Close": 100.0,
                "Volume": 1000.0,
            },
            index=index,
        )

    monkeypatch.setenv("FINANCIAL_MODELING_PREP_API_KEY", "not-a-key")
    monkeypatch.setattr(fmp_model, "get_request", get_request)
    monkeypatch.setattr(fmp_model.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(yfinance_model, "get_historical_data", yahoo_prices)
    monkeypatch.setattr(
        yfinance_model,
        "get_historical_statistics",
        lambda ticker: pd.Series({"Currency": "USD"}),
    )
    monkeypatch.setattr(
        yfinance_model, "get_financial_statement", lambda **kwargs: pd.DataFrame()
    )
    server = mcp_controller._build_mcp_app("stdio")

    def call(tool, arguments):
        answer = asyncio.run(server.call_tool(tool, arguments))
        return (answer[0] if isinstance(answer, tuple) else answer)[0].text

    return call, requested


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (
            "valuation",
            {"indicator": "get_price_to_earnings_ratio", "start_date": "2023-01-01"},
        ),
        (
            "market_data",
            {
                "indicator": "get_historical_data",
                "start_date": "2025-11-03",
                "end_date": "2025-11-07",
                "show_columns": "Close",
            },
        ),
    ],
)
def test_a_refused_key_is_one_note_about_the_key(refused_key_server, tool, arguments):
    call, requested = refused_key_server

    text = call(tool, {**arguments, "tickers": "MSFT,SAP.DE", "end_date": "2025-11-07"})

    # The key was probed and refused, and that is said once, about the key.
    assert requested
    assert text.count("FinancialModelingPrep refused the API key") == 1
    # The probe's ticker is no ticker of the answer, and no request is named.
    assert "AAPL" not in text
    assert "income-statement" not in text
    # Where to get a key is for users of the package, not part of an answer.
    assert "15%" not in text
    assert "affiliate" not in text


def test_the_probe_of_the_key_is_no_failed_request(monkeypatch, caplog):
    from financetoolkit.utilities import error_model

    monkeypatch.setattr(
        fmp_model,
        "get_request",
        lambda url, timeout=60: response(  # noqa: ARG005
            url, '{"Error Message": "Invalid API KEY. Please retry."}', 401
        ),
    )

    with (
        caplog.at_level("WARNING", logger="financetoolkit"),
        error_model.count_request_failures() as failed_requests,
    ):
        plan, invalid_key = fmp_model.determine_subscription_plan("not-a-key")

    assert (plan, invalid_key) == ("Free", True)
    assert failed_requests() == 0
    assert caplog.text == ""
