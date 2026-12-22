"""point_in_time over the MCP server: the Toolkit's filing days and Economics' first releases."""

import asyncio
import json
import re

import pandas as pd
import pytest
import yaml

from financetoolkit import Toolkit, fmp_model, yfinance_model
from financetoolkit.economics.helpers import POINT_IN_TIME_METHODS
from financetoolkit.fixedincome.sources import fred_model
from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry import provider_model
from tests.mcp_server.answers import answer_text, records
from tests.test_economics_point_in_time import FRED_KEY, REVISED, fake_fred

STATEMENTS = {
    "income-statement": "tests/datasets/income_dataset.pickle",
    "balance-sheet-statement": "tests/datasets/balance_dataset.pickle",
    "cash-flow-statement": "tests/datasets/cash_dataset.pickle",
}
NORMALIZATION = {
    "income-statement": "financetoolkit/normalization/income.csv",
    "balance-sheet-statement": "financetoolkit/normalization/balance.csv",
    "cash-flow-statement": "financetoolkit/normalization/cash.csv",
}

# Each fiscal year ends on 30 September and AAPL's is accepted by the SEC on 15 November after
# the close, so it is public from the 16th. MSFT reports its period end as the filing date, as
# FinancialModelingPrep does for companies that do not file with the SEC, so point_in_time has
# no filing date for it.
PERIOD_END = "{year}-09-30"
ACCEPTED = "{year}-11-15 18:00:00"

# Between the end of the fiscal year 2022 and its filing.
PAST = {"start_date": "2020-01-01", "end_date": "2022-11-01"}


def fmp_statement(url: str) -> pd.DataFrame:
    """A statement as the FinancialModelingPrep API answers it, built from the offline
    dataset with the API's own field names."""
    location = next(name for name in STATEMENTS if f"/{name}?" in url)
    ticker = url.split("symbol=")[1].split("&", maxsplit=1)[0]
    dataset = pd.read_pickle(STATEMENTS[location]).loc[ticker]
    fields = pd.read_csv(NORMALIZATION[location]).set_index(
        pd.read_csv(NORMALIZATION[location]).columns[1]
    )
    rows = []
    for period in dataset.columns:
        year = period.year
        row = {
            fields.loc[item].iloc[0]: value
            for item, value in dataset[period].items()
            if item in fields.index and pd.notna(value)
        }
        period_end = PERIOD_END.format(year=year)
        row |= {
            "symbol": ticker,
            "date": period_end,
            "reportedCurrency": "USD",
            "fiscalYear": str(year),
            "period": "FY",
            "filingDate": period_end if ticker == "MSFT" else f"{year}-11-15",
            "acceptedDate": (
                f"{period_end} 00:00:00"
                if ticker == "MSFT"
                else ACCEPTED.format(year=year)
            ),
        }
        rows.append(row)

    # The API lists the latest period first.
    return pd.DataFrame(rows[::-1])


def fmp_financial_data(url, *args, **kwargs):  # noqa: ARG001
    """The FinancialModelingPrep API: the statements, and nothing for any other request."""
    if any(f"/{name}?" in url for name in STATEMENTS):
        return fmp_statement(url)

    return pd.DataFrame()


def fmp_prices(ticker, api_key, start=None, end=None, **kwargs):  # noqa: ARG001
    """The FinancialModelingPrep prices of a ticker from the offline dataset."""
    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    if ticker not in ("AAPL", "MSFT", "SPY"):
        return pd.DataFrame()
    prices = historical.xs("Benchmark" if ticker == "SPY" else ticker, axis=1, level=1)

    return prices[
        ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    ].loc[start:end]


@pytest.fixture
def filed_statements(monkeypatch, known_fmp_plan):
    """FinancialModelingPrep and Yahoo Finance answered at the network boundary."""
    monkeypatch.setattr(provider_model, "resolve_api_key", lambda: "offline")
    monkeypatch.setattr(fmp_model, "get_financial_data", fmp_financial_data)
    monkeypatch.setattr(fmp_model, "get_historical_data", fmp_prices)
    for request in (
        "get_historical_data",
        "get_historical_statistics",
        "get_financial_statement",
    ):
        monkeypatch.setattr(
            yfinance_model, request, lambda *args, **kwargs: pd.DataFrame()
        )
    monkeypatch.setattr(yfinance_model, "get_info_of_ticker", lambda ticker: None)


def ask(tool: str, arguments: dict) -> dict:
    return json.loads(answer_text(tool, arguments))


def test_the_tools_that_take_point_in_time_are_those_it_changes():
    schemas = {
        tool.name: tool.inputSchema["properties"]
        for tool in asyncio.run(mcp_controller.mcp.list_tools())
    }
    with open("financetoolkit/mcp_server/config.yaml", encoding="utf-8") as file:
        groups = yaml.safe_load(file)["tool_groups"]
    taking = {name for name, schema in schemas.items() if "point_in_time" in schema}

    # Every tool that reads the financial statements (those that take basket: the statements,
    # ratios and models, and the econometrics tools whose series can name them) takes it.
    statement_tools = {group["tool_name"] for group in groups if group.get("basket")}
    assert statement_tools <= taking
    # So does every tool of countries with an indicator FRED's first releases serve, and no
    # other tool of countries.
    first_release_tools = {
        re.search(r"\(tool `(\w+)`\)", answer_text("search_metrics", {"query": name}))[
            1
        ]
        for name in POINT_IN_TIME_METHODS
    }
    economics_tools = {
        group["tool_name"]
        for group in groups
        if group.get("module_name") in ("economics", "mixed", "fixedincome")
    }
    assert taking & economics_tools == first_release_tools
    # The tools of prices read the statements in one indicator each: the residual value of
    # the beta-implied return (the daily market cap), the share turnover (the share count)
    # and SRISK (the debt and market cap). The technical indicators, options, ETFs and
    # portfolios read prices and today's profiles only.
    assert taking - statement_tools - economics_tools == {
        "performance",
        "market_liquidity",
        "systemic_risk",
    }
    for tool in taking:
        assert schemas[tool]["point_in_time"]["default"] is False


def test_a_statement_holds_only_the_years_filed_by_the_end_date(filed_statements):
    arguments = {"indicator": "get_income_statement", "tickers": "AAPL,MSFT", **PAST}

    regular = ask("market_data", arguments)
    filed = ask("market_data", {**arguments, "point_in_time": True})

    assert regular["columns"][-1] == "2022"
    assert "AAPL" in json.dumps(regular["rows"]) and "MSFT" in json.dumps(
        regular["rows"]
    )
    # AAPL's 2022 is filed on 15 November, after the end date, and MSFT has no filing dates.
    assert filed["columns"][-1] == "2021"
    assert "MSFT" not in json.dumps(filed["rows"])
    left_out = [note for note in filed["_notes"] if "MSFT is left out" in note]
    assert len(left_out) == 1
    assert not any("check the symbol" in note for note in filed["_notes"])


def test_a_daily_ratio_divides_by_the_year_filed_by_then(filed_statements):
    arguments = {
        "indicator": "get_price_to_earnings_ratio",
        "tickers": "AAPL",
        "show_daily": True,
        "limit": -1,
        **PAST,
    }

    regular = records(ask("valuation", arguments))[-1]
    filed = records(ask("valuation", {**arguments, "point_in_time": True}))[-1]

    toolkit = Toolkit(
        "AAPL", api_key="offline", point_in_time=True, sleep_timer=False, **PAST
    )
    expected = toolkit.ratios.get_price_to_earnings_ratio(show_daily=True)["AAPL"]
    assert filed["AAPL"] == pytest.approx(expected.iloc[-1], rel=1e-4)
    # Without point_in_time the day already divides by the earnings of 2022.
    assert filed["AAPL"] != pytest.approx(regular["AAPL"], rel=1e-3)


def test_a_model_and_a_later_indicator_keep_the_note_on_tickers_left_out(
    filed_statements,
):
    arguments = {"tickers": "AAPL,MSFT", "point_in_time": True, **PAST}

    # The Toolkit of the request logs the tickers it leaves out once, with the first call.
    ask("market_data", {"indicator": "get_income_statement", **arguments})
    model = ask("distress_models", {"indicator": "get_altman_z_score", **arguments})

    assert model["columns"][-1] == "2021"
    assert "MSFT" not in json.dumps(model["rows"])
    assert any("MSFT is left out" in note for note in model["_notes"])


def test_point_in_time_reaches_economics_through_the_server(monkeypatch):
    urls: list[str] = []
    monkeypatch.setattr(fred_model, "get_request", fake_fred(urls))
    # The server's own FRED key, which serves every request, read when the server is built.
    monkeypatch.setenv("FRED_API_KEY", FRED_KEY)
    monkeypatch.setattr(mcp_controller, "_servers", {})
    arguments = {
        "indicator": "get_nonfarm_payrolls",
        "countries": "United States",
        "start_date": "2024-07-01",
        "end_date": "2024-12-31",
    }

    revised = records(ask("jobs", arguments))
    first = records(ask("jobs", {**arguments, "point_in_time": True}))

    assert [row["United States"] for row in revised] == list(REVISED.values())
    assert [row["United States"] for row in first] == [158900, 159042, 159296, 159005]


def test_true_and_false_never_share_a_toolkit_or_an_answer(filed_statements, tmp_path):
    provider = provider_model.ToolkitProvider(
        cache_ttl=3600,
        database_location=str(tmp_path / "answers.db"),
        api_key="offline",
        fred_api_key="",
    )
    arguments = {
        "module_name": "ratios",
        "method_name": "get_price_to_earnings_ratio",
        "category": "ticker",
        "tickers": ["AAPL"],
        "show_daily": True,
        **PAST,
    }

    regular = provider.call_method(**arguments)
    filed = provider.call_method(**arguments, point_in_time=True)
    filed_again = provider.call_method(**arguments, point_in_time=True)

    assert not regular.equals(filed)
    pd.testing.assert_frame_equal(filed, filed_again)
    instances = {
        setting: provider.get_toolkit_instance(
            tickers=["AAPL"],
            quarterly=False,
            benchmark_ticker="SPY",
            point_in_time=setting,
            **PAST,
        )
        for setting in (False, True)
    }
    assert instances[False] is not instances[True]
    assert instances[True]._point_in_time and not instances[False]._point_in_time


def test_an_econometrics_series_is_read_as_filed_by_the_end_date(filed_statements):
    arguments = {
        "indicator": "get_correlation",
        "series": "market_data:get_income_statement:AAPL:Revenue;"
        "market_data:get_income_statement:AAPL:Net Income",
        "changes": "none",
        **PAST,
    }

    regular = records(ask("econometrics", arguments))
    filed = records(ask("econometrics", {**arguments, "point_in_time": True}))

    # Three years correlate without point_in_time; with it, the two filed by the end date,
    # which two points correlate perfectly.
    assert regular[0]["Correlation"] < 1
    assert filed[0]["Correlation"] == pytest.approx(1.0)
