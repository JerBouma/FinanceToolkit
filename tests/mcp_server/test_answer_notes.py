"""Tests that every MCP answer applies the parameters it is given or says why not, with notes
about the data in the answer only."""

import asyncio
import json
import logging

import pandas as pd
import pytest

from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry import registry_controller
from financetoolkit.mcp_server.registry.diagnostics_model import set_call_state_notes
from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider
from tests.mcp_server.answers import read_answer

FISCAL_NOTE = (
    "Fiscal years are shown as the calendar year they mostly fall in, so companies "
    "compare like for like: NVDA (e.g. fiscal 2026 as 2025)"
)


@pytest.fixture
def answer(monkeypatch):
    """Answer every tool call with the table set on it (and its log messages), instead of
    fetching data."""
    table = {"result": None, "log": [], "notes": []}

    def call_method(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        for message in table["log"]:
            logging.getLogger("financetoolkit").warning(message)
        # The notes the provider makes from the Toolkit that answered.
        set_call_state_notes(list(table["notes"]))
        return table["result"]

    monkeypatch.setattr(ToolkitProvider, "call_method", call_method)
    return table


def call(tool, arguments):
    text = asyncio.run(mcp_controller.mcp.call_tool(tool, arguments))[0].text
    try:
        return read_answer(text)
    except json.JSONDecodeError:
        return text


def test_show_columns_with_the_name_of_the_rows_keeps_only_those(answer):
    answer["result"] = pd.DataFrame(
        {"Name": ["Agilent", "Apple"], "Sector": ["Healthcare", "Technology"]},
        index=pd.Index(["A", "AAPL"], name="Symbol"),
    )

    result = call(
        "discovery",
        {"indicator": "get_index_constituents", "show_columns": "Symbol", "limit": 0},
    )

    assert result == ["A", "AAPL"]


def test_show_columns_that_match_nothing_are_named_first(answer):
    answer["result"] = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0]],
        index=pd.MultiIndex.from_product(
            [["AAPL"], [240, 250]], names=["Ticker", "Strike Price"]
        ),
        columns=pd.period_range("2026-11-26", periods=2, freq="D"),
    )

    result = call(
        "options",
        {
            "indicator": "get_black_scholes_model",
            "tickers": "AAPL",
            "show_columns": "182",
        },
    )

    assert len(result["data"][0]) == 4  # noqa: PLR2004
    assert result["_notes"][0].startswith(
        "show_columns: '182' is not part of this answer"
    )


def test_show_columns_that_match_nothing_get_the_closest_name_and_a_count():
    available = [f"Column {number}" for number in range(45)] + ["Util"]

    note = registry_controller._unmatched_columns_note(["Utils"], available)

    assert "Did you mean 'Util' for 'Utils'?" in note
    # The first forty names and how many more there are, never a silent cut.
    assert "Column 39 and 6 more." in note
    assert note.endswith("and 6 more.")
    assert registry_controller._unmatched_columns_note(["x"], ["Close"]).endswith(
        "Available: Close."
    )


def test_signals_only_keeps_the_periods_of_the_signal_show_columns_names(answer):
    days = pd.period_range("2026-01-05", periods=4, freq="D")
    signals = pd.DataFrame(
        {
            ("Moving Average Crossover", "NVDA"): [0.0, 1.0, 0.0, 0.0],
            ("RSI Oversold", "NVDA"): [1.0, 0.0, 1.0, 1.0],
        },
        index=days,
    )
    signals.index.name = "Date"
    answer["result"] = signals

    result = call(
        "momentum",
        {
            "indicator": "get_signals",
            "tickers": "NVDA",
            "signals_only": True,
            "show_columns": "Moving Average Crossover",
            "benchmark_ticker": "None",
        },
    )

    assert result == [
        {"ticker": "NVDA", "Date": "2026-01-06", "Moving Average Crossover": 1.0}
    ]


def test_a_portfolio_answer_names_no_ticker_as_missing(answer):
    answer["result"] = pd.DataFrame(
        {"Portfolio": [0.10, -0.02], "Benchmark": [0.09, -0.017]},
        index=pd.Index(["Annualized Return", "Value at Risk"], name="metric"),
    )

    result = call(
        "portfolio",
        {
            "indicator": "get_portfolio_risk_metrics",
            "tickers": "SPY,QQQ",
            "weights": '{"SPY": 0.5, "QQQ": 0.5}',
        },
    )

    assert not any("No data is available" in note for note in result.get("_notes", []))


def test_a_missing_ticker_among_answered_ones_is_still_named(answer):
    answer["result"] = pd.DataFrame(
        {"AAPL": [1.0, 2.0]}, index=pd.period_range("2024", periods=2, freq="Y")
    )

    result = call(
        "profitability",
        {"indicator": "get_return_on_equity", "tickers": "AAPL,NOPE"},
    )

    assert any(
        note.startswith("No data is available for NOPE") for note in result["_notes"]
    )


def test_the_fiscal_year_note_is_left_out_of_a_daily_price_answer(answer):
    answer["notes"] = [FISCAL_NOTE]
    answer["result"] = pd.DataFrame(
        {"NVDA": [180.0, 181.0]},
        index=pd.period_range("2026-11-23", periods=2, freq="D"),
    )

    result = call(
        "overlap",
        {"indicator": "get_moving_average", "tickers": "NVDA", "window": 50},
    )

    assert isinstance(result, list)  # no notes at all


def test_the_fiscal_year_note_stays_on_an_answer_per_fiscal_year(answer):
    answer["notes"] = [FISCAL_NOTE]
    answer["result"] = pd.DataFrame(
        [[0.017, 0.021]],
        index=["NVDA"],
        columns=pd.period_range("2024", periods=2, freq="Y"),
    )

    result = call(
        "solvency", {"indicator": "get_free_cash_flow_yield", "tickers": "NVDA"}
    )

    assert FISCAL_NOTE in result["_notes"]


def test_a_missing_change_of_a_country_not_in_the_answer_is_left_out(answer):
    answer["log"] = [
        "No change for United States in 2026-10: its base period 2025-10 has no value.",
        "No change for France in 2026-09: its base period 2025-09 has no value.",
    ]
    answer["result"] = pd.DataFrame(
        {"Germany": [0.029, 0.033], "France": [None, 0.037]},
        index=pd.period_range("2026-09", periods=2, freq="M"),
    )

    result = call(
        "macroeconomics",
        {"indicator": "get_inflation_rate", "countries": "Germany,France"},
    )

    assert result["_notes"] == [
        "No change for France in 2026-09: its base period 2025-09 has no value."
    ]


QUARTERS = pd.period_range("2024Q1", periods=8, freq="Q")


def test_sample_reads_a_quarterly_level_once_a_year(answer):
    answer["result"] = pd.DataFrame(
        {"United States": range(1, 9)}, index=QUARTERS, dtype=float
    )

    result = call(
        "macroeconomics",
        {
            "indicator": "get_gross_domestic_product",
            "countries": "United States",
            "sample": "yearly",
        },
    )

    assert result["data"] == [
        {"date": "2024Q4", "United States": 4.0},
        {"date": "2025Q4", "United States": 8.0},
    ]
    assert "Sampled to the last row of each year (2 of 8 rows)." in result["_notes"]


@pytest.mark.parametrize("parameter", ["sample", "period"])
def test_quarterly_growth_rates_are_not_read_once_a_year(answer, parameter):
    answer["result"] = pd.DataFrame(
        {"United States": [0.01] * 8}, index=QUARTERS, dtype=float
    )

    result = call(
        "macroeconomics",
        {
            "indicator": "get_gross_domestic_product_growth",
            "countries": "United States",
            parameter: "yearly",
        },
    )

    assert len(result["data"]) == len(QUARTERS)
    assert any(
        "growth rates over each quarter" in note
        and "the last one of a year is not the growth over that year" in note
        and "year_over_year=true gives the growth over the past year" in note
        for note in result["_notes"]
    )
    assert not any("is not used by" in note for note in result["_notes"])


def test_the_tracking_error_says_it_is_a_daily_figure(answer):
    answer["result"] = pd.DataFrame(
        {"TSLA": [0.022]}, index=pd.period_range("2026", periods=1, freq="Y")
    )

    result = call(
        "performance",
        {
            "indicator": "get_tracking_error",
            "tickers": "TSLA",
            "period": "yearly",
            "annualize": True,
        },
    )

    assert (
        "`annualize` is not used by `get_tracking_error` and was ignored."
        in result["_notes"]
    )
    assert any(
        "a daily figure: multiply it by the square root of 252" in note
        for note in result["_notes"]
    )


def test_a_rolling_tracking_error_names_its_period(answer):
    answer["result"] = pd.DataFrame(
        {"TSLA": [0.05, 0.06]},
        index=pd.period_range("2026-09", periods=2, freq="M"),
    )

    result = call(
        "performance",
        {
            "indicator": "get_tracking_error",
            "tickers": "TSLA",
            "period": "monthly",
            "rolling": 12,
        },
    )

    assert any(
        "monthly return differences over 12 months, a monthly figure" in note
        and "square root of 12" in note
        for note in result["_notes"]
    )


def test_the_garch_forecast_says_it_is_a_variance(answer):
    answer["result"] = pd.DataFrame(
        {"AAPL": [0.00027, 0.00028]},
        index=pd.period_range("2026-11-27", periods=2, freq="D"),
    )

    result = call("risk", {"indicator": "get_garch_forecast", "tickers": "AAPL"})

    assert (
        "The forecast is the variance of the daily return at each step ahead; its "
        "square root is the daily volatility." in result["_notes"]
    )


def test_year_over_year_growth_is_read_once_a_year(answer):
    answer["result"] = pd.DataFrame(
        {"United States": [0.02] * 8}, index=QUARTERS, dtype=float
    )

    result = call(
        "macroeconomics",
        {
            "indicator": "get_gross_domestic_product_growth",
            "countries": "United States",
            "year_over_year": True,
            "sample": "yearly",
        },
    )

    assert [row["date"] for row in result["data"]] == ["2024Q4", "2025Q4"]


def test_a_look_through_exposure_names_no_fund_as_missing(answer):
    answer["result"] = pd.DataFrame(
        {"Exposure": [0.2555, 0.1012]},
        index=pd.Index(["AAPL", "ASML.AS"], name="Asset"),
    )

    result = call(
        "portfolio",
        {
            "indicator": "get_look_through_exposure",
            "tickers": "QQQ,VWCE.DE,AAPL,ASML.AS",
            "weights": {"QQQ": 0.5, "VWCE.DE": 0.2, "AAPL": 0.2, "ASML.AS": 0.1},
        },
    )

    # A table alone is an answer without notes.
    assert isinstance(result, list)


def test_a_listed_ticker_without_statements_is_named_as_such(answer, monkeypatch):
    answer["result"] = pd.DataFrame(
        {"KO": [0.0216]}, index=pd.period_range("2026-11-27", periods=1, freq="D")
    )
    monkeypatch.setattr(
        ToolkitProvider,
        "get_listings",
        lambda self, **kwargs: {
            "KO": {"Instrument Type": "EQUITY"},
            "BND": {"Instrument Type": "ETF"},
        },
    )

    result = call(
        "valuation",
        {
            "indicator": "get_dividend_yield",
            "tickers": "KO,BND,NOPE",
            "show_daily": True,
        },
    )

    assert (
        "BND (ETF) is left out: listed, but without financial statements (as funds are), "
        "and `get_dividend_yield` is answered only for tickers with them. Its dividends are "
        "in `get_dividend_calendar` of `market_data`." in result["_notes"]
    )
    assert any(
        note.startswith("No data is available for NOPE,") for note in result["_notes"]
    )


def test_an_isin_is_read_as_a_ticker_and_named(answer, monkeypatch):
    from financetoolkit import yfinance_model
    from financetoolkit.mcp_server.registry import registry_controller

    asked = []

    def call_method(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        asked.append(kwargs["tickers"])
        return answer["result"]

    monkeypatch.setattr(ToolkitProvider, "call_method", call_method)
    monkeypatch.setattr(registry_controller, "_ISIN_TICKERS", {})
    monkeypatch.setattr(
        yfinance_model,
        "convert_isin_to_ticker",
        lambda isin: "VWRA.L" if isin == "IE00BK5BQT80" else isin,
    )
    monkeypatch.setattr(
        ToolkitProvider,
        "get_listings",
        lambda self, **kwargs: {
            "VWRA.L": {"Exchange Name": "LSE", "Currency": "USD"},
            "VWCE.DE": {"Exchange Name": "GER", "Currency": "EUR"},
        },
    )
    answer["result"] = pd.DataFrame(
        {"VWRA.L": [180.98], "VWCE.DE": [165.46]},
        index=pd.period_range("2026-11-27", periods=1, freq="D"),
    )

    result = call(
        "market_data",
        {"indicator": "get_historical_data", "tickers": "IE00BK5BQT80,VWCE.DE"},
    )

    assert asked == [["VWRA.L", "VWCE.DE"]]
    assert (
        "IE00BK5BQT80 is read as VWRA.L (exchange LSE, prices in USD), the listing Yahoo "
        "Finance's search finds first; an ISIN can have several listings, so pass the "
        "ticker of another to use it." in result["_notes"]
    )
    assert (
        "The prices are in each ticker's listing currency (VWRA.L: USD, VWCE.DE: EUR)."
        in (result["_notes"])
    )
    assert not any("left out" in note for note in result["_notes"])


def test_prices_all_in_us_dollars_name_no_currency(answer, monkeypatch):
    monkeypatch.setattr(
        ToolkitProvider,
        "get_listings",
        lambda self, **kwargs: {
            "AAPL": {"Currency": "USD"},
            "MSFT": {"Currency": "USD"},
        },
    )
    answer["result"] = pd.DataFrame(
        {"Price": [230.0, 480.0]}, index=pd.Index(["AAPL", "MSFT"])
    )

    result = call("market_data", {"indicator": "get_quote", "tickers": "AAPL,MSFT"})

    # A table alone is an answer without notes.
    assert isinstance(result, list)


def test_a_rolling_volatility_says_it_is_not_annualized(answer):
    answer["result"] = pd.DataFrame(
        {"AAPL": [0.0615]}, index=pd.period_range("2026-10", periods=1, freq="M")
    )

    result = call(
        "risk",
        {
            "indicator": "get_volatility",
            "tickers": "AAPL",
            "period": "monthly",
            "rolling": 12,
        },
    )

    assert (
        "A rolling volatility is the standard deviation of the monthly returns over 12 "
        "months, not annualized: multiply it by the square root of 12 for an annualized "
        "one." in result["_notes"]
    )


def test_amounts_as_published_are_not_called_converted(answer, monkeypatch):
    monkeypatch.setattr(
        ToolkitProvider,
        "get_listings",
        lambda self, **kwargs: {
            "AAPL": {"Currency": "USD"},
            "ULVR.L": {"Currency": "GBp"},
        },
    )
    answer["result"] = pd.DataFrame(
        {"Price": [324.35, 59.85]}, index=pd.Index(["AAPL", "ULVR.L"])
    )

    quote = call(
        "market_data",
        {"indicator": "get_quote", "tickers": "AAPL,ULVR.L", "currency": "EUR"},
    )
    calendar = call(
        "market_data",
        {
            "indicator": "get_dividend_calendar",
            "tickers": "AAPL,ULVR.L",
            "currency": "EUR",
        },
    )

    # The prices of the quote are in euros (the note of the request's currency says so), so
    # no note says they are in the listing currency.
    assert len(quote["_notes"]) == 1
    assert quote["_notes"][0].startswith(
        "Amounts of money are converted to EUR: prices"
    )
    assert calendar["_notes"] == ["The amounts are as published, not converted to EUR."]


def test_show_columns_finds_line_items_with_a_list_of_lags(answer):
    answer["result"] = pd.DataFrame(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8], [0.9, 1.0], [1.1, 1.2]],
        index=pd.MultiIndex.from_product(
            [["Revenue", "Cost of Goods Sold", "Net Income"], ["Lag 1", "Lag 4"]]
        ),
        columns=pd.period_range("2025Q3", periods=2, freq="Q"),
    )

    result = call(
        "market_data",
        {
            "indicator": "get_income_statement",
            "tickers": "AAPL",
            "quarterly": True,
            "growth": True,
            "lag": [1, 4],
            "show_columns": "Revenue,Net Income",
        },
    )

    # A table alone, without a note on names it did not find.
    assert isinstance(result, list)
    assert [(row["metric"], row["lag"]) for row in result] == [
        ("Revenue", "Lag 1"),
        ("Revenue", "Lag 4"),
        ("Net Income", "Lag 1"),
        ("Net Income", "Lag 4"),
    ]


def test_a_call_answered_by_another_tool_keeps_every_argument_sent(answer, monkeypatch):
    asked = []

    def call_method(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        asked.append(kwargs)
        return pd.DataFrame(
            {"AAPL": [1.0]}, index=pd.period_range("2025", periods=1, freq="Y")
        )

    monkeypatch.setattr(ToolkitProvider, "call_method", call_method)

    # Three years is the default of models, not of quality_models, which answers it.
    result = call(
        "models",
        {"indicator": "get_quality_score", "tickers": "AAPL", "growth_years": 3},
    )

    assert "quality_models" in " ".join(result["_notes"])
    assert asked[-1]["growth_years"] == 3  # noqa: PLR2004


def fmp_prices_without_a_holiday(
    ticker, api_key, start=None, end=None, **kwargs
):  # noqa: ARG001
    """The FinancialModelingPrep prices of a ticker from the offline dataset, where AAPL has
    no price on 25 November 2022 while MSFT and the benchmark have one."""
    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    prices = historical.xs("Benchmark" if ticker == "SPY" else ticker, axis=1, level=1)
    prices = prices[
        ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    ]
    if ticker == "AAPL":
        prices = prices.drop(pd.Period("2022-11-25", "D"))
    return prices.loc[start:end].copy()


def test_a_transform_of_prices_keeps_the_note_on_repeated_closes(monkeypatch):
    from financetoolkit import fmp_model, yfinance_model
    from financetoolkit.mcp_server.registry import provider_model

    # The key a client sends with its request, as the hosted server reads it.
    monkeypatch.setattr(provider_model, "resolve_api_key", lambda: "offline")
    monkeypatch.setattr(fmp_model, "get_historical_data", fmp_prices_without_a_holiday)
    # Every other request (the FinancialModelingPrep plan and profiles, the Treasury rates
    # and the listings from Yahoo Finance) answers without data.
    monkeypatch.setattr(
        fmp_model, "get_financial_data", lambda *args, **kwargs: pd.DataFrame()
    )
    for request in ("get_historical_data", "get_historical_statistics"):
        monkeypatch.setattr(
            yfinance_model, request, lambda *args, **kwargs: pd.DataFrame()
        )
    arguments = {
        "indicator": "get_historical_data",
        "tickers": "AAPL,MSFT",
        "show_columns": "Close",
        "start_date": "2022-11-21",
        "end_date": "2022-11-30",
        "limit": 0,
    }

    plain = call("market_data", arguments)
    smoothed = call("market_data", {**arguments, "transform": "sma:3"})
    for_msft = call(
        "market_data", {**arguments, "transform": "sma:3", "show_columns": "MSFT"}
    )

    assert any(
        note.startswith("AAPL did not trade on 2022-11-25 (")
        for note in plain["_notes"]
    )
    assert (
        "AAPL did not trade on 2022-11-25 (a holiday on its exchange, while another ticker or the "
        "benchmark traded): those rows repeat the last close with a Volume of 0 and no Return, and "
        "transform='sma:3' ran over them as they are. fill_nan=false leaves them empty."
        in smoothed["_notes"]
    )
    # The Return, which show_columns leaves out, is not named; neither is AAPL in an answer
    # that shows only MSFT.
    assert not any("'Return'" in note for note in smoothed["_notes"])
    assert not any(
        "AAPL" in note
        for note in (for_msft.get("_notes", []) if isinstance(for_msft, dict) else [])
    )


def test_a_listed_company_left_out_is_no_fund_and_gets_its_logged_reason(
    answer, monkeypatch
):
    answer["result"] = pd.DataFrame(
        {"KO": [0.0216]}, index=pd.period_range("2026-11-27", periods=1, freq="D")
    )
    answer["log"] = [
        "No seasonal decomposition for AAPL: At least two seasons (504 values) are "
        "needed, not 502."
    ]
    monkeypatch.setattr(
        ToolkitProvider,
        "get_listings",
        lambda self, **kwargs: {
            "KO": {"Instrument Type": "EQUITY"},
            "AAPL": {"Instrument Type": "EQUITY"},
            "ASML.AS": {"Instrument Type": "EQUITY"},
        },
    )

    result = call(
        "valuation",
        {
            "indicator": "get_dividend_yield",
            "tickers": "KO,AAPL,ASML.AS,NOPE",
            "show_daily": True,
        },
    )

    assert result["_notes"][-3:] == [
        "No seasonal decomposition for AAPL: At least two seasons (504 values) are "
        "needed, not 502.",
        "No data is available for ASML.AS, so it is left out.",
        "No data is available for NOPE, so it is left out. Please check the symbol "
        "(e.g. ASML.AS for Amsterdam).",
    ]
    assert not any("as funds are" in note for note in result["_notes"])


def test_a_table_of_maturities_is_not_cut_by_a_limit(answer):
    answer["result"] = pd.DataFrame(
        {"PC1": [0.1, 0.2, 0.3, 0.7], "PC2": [0.4, 0.1, -0.2, 0.2]},
        index=pd.Index(["1Y", "10Y", "30Y", "Explained Variance"], name="Maturity"),
    )

    result = call(
        "rates",
        {
            "indicator": "get_yield_curve_principal_components",
            "countries": "United States",
            "limit": -2,
        },
    )

    assert [row["Maturity"] for row in result["data"]] == [
        "1Y",
        "10Y",
        "30Y",
        "Explained Variance",
    ]
    assert (
        "limit=-2 was not applied: the answer has one row per maturity rather than one "
        "per period." in result["_notes"]
    )


def test_a_reason_is_not_repeated_in_the_notes(answer):
    answer["result"] = pd.DataFrame()
    answer["log"] = ["No commitment of traders data is available for AAPL, ASML.AS."]

    result = call(
        "market_data",
        {"indicator": "get_commitment_of_traders", "tickers": "AAPL,ASML.AS"},
    )

    assert result["reason"] == answer["log"][0]
    assert "_notes" not in result


def test_a_ticker_series_that_ends_early_is_not_said_to_await_publication(answer):
    dates = pd.period_range("2026-11-02", periods=6, freq="D")
    answer["result"] = pd.DataFrame(
        {
            "AAPL": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "MSFT": [1.0, None, 2.0, None, None, None],
        },
        index=dates,
    )

    result = call(
        "overlap",
        {"indicator": "get_fair_value_gaps", "tickers": "AAPL,MSFT", "limit": -2},
    )

    assert not any("published" in note for note in result["_notes"])
    assert any(note.startswith("MSFT (latest 2026-11-04)") for note in result["_notes"])


def test_a_trade_by_isin_says_the_currency_of_its_price(answer, monkeypatch):
    from financetoolkit import yfinance_model  # noqa: PLC0415

    monkeypatch.setattr(registry_controller, "_ISIN_TICKERS", {})
    monkeypatch.setattr(
        yfinance_model,
        "convert_isin_to_ticker",
        lambda isin: "IWDA.L" if isin == "IE00B4L5Y983" else isin,
    )
    monkeypatch.setattr(
        ToolkitProvider,
        "get_listings",
        lambda self, **kwargs: {
            ticker: {"Exchange Name": "LSE", "Currency": "USD"}
            for ticker in kwargs["tickers"]
        },
    )
    answer["result"] = pd.DataFrame({"Return": [0.25]}, index=["IWDA.L"])
    trade = {"date": "2025-01-06", "ticker": "IE00B4L5Y983", "volume": 10}
    overview = {"indicator": "get_portfolio_overview"}

    priced = call(
        "portfolio_performance",
        {**overview, "transactions": [{**trade, "price": 105.78}]},
    )
    in_euros = call(
        "portfolio_performance",
        {**overview, "transactions": [{**trade, "price": 105.78, "currency": "EUR"}]},
    )

    assert (
        "IE00B4L5Y983 is read as IWDA.L (exchange LSE, prices in USD), the listing Yahoo "
        "Finance's search finds first; an ISIN can have several listings, so pass the "
        "ticker of another to use it. The prices of its transactions are taken to be in "
        "USD, the currency of that listing, unless they have a currency."
        in priced["_notes"]
    )
    assert not any("taken to be in" in note for note in in_euros["_notes"])


def test_the_benchmark_alone_is_no_answer_for_a_ticker_without_data(answer):
    answer["result"] = pd.DataFrame(
        {"ZZZZNOEXIST": [float("nan")], "Benchmark": [589.49]},
        index=pd.period_range("2025-01-08", periods=1, freq="D"),
    )
    answer["log"] = ["No data found for the following tickers: ZZZZNOEXIST"]
    arguments = {
        "indicator": "get_historical_data",
        "tickers": "ZZZZNOEXIST",
        "start_date": "2025-01-02",
        "end_date": "2025-01-08",
    }

    ranked = call("market_data", {**arguments, "rank": True})
    plain = call("market_data", arguments)

    for result in (ranked, plain):
        assert result["error"] == "No data available."
        assert "ZZZZNOEXIST" in result["reason"]


def test_a_ticker_that_is_the_benchmark_keeps_its_answer(answer):
    answer["result"] = pd.DataFrame(
        {"ZZZZNOEXIST": [float("nan")], "Benchmark": [589.49]},
        index=pd.period_range("2025-01-08", periods=1, freq="D"),
    )

    result = call(
        "market_data",
        {
            "indicator": "get_historical_data",
            "tickers": "ZZZZNOEXIST,SPY",
            "benchmark_ticker": "SPY",
        },
    )

    assert "error" not in result
