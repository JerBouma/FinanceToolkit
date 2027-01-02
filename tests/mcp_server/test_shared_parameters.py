"""Tests for the tool schemas, which list the parameters several indicators of a tool take,
while the tools still take the parameters only one indicator takes."""

import asyncio
import re
from collections import Counter

import pandas as pd
import pytest

from financetoolkit import Toolkit, fmp_model, yfinance_model
from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry import provider_model
from tests.mcp_server.answers import answer_text, read_answer

START_DATE = "2022-01-01"
END_DATE = "2022-12-31"


def router_tools():
    return [
        tool
        for tool in asyncio.run(mcp_controller.mcp.list_tools())
        if "indicator" in tool.inputSchema.get("$defs", {})
    ]


def indicator_parameters(tool_name, indicator):
    """The parameters search_metrics gives for an indicator of a tool."""
    text = answer_text("search_metrics", {"query": indicator})
    section = text.split(f"### `{indicator}` (tool `{tool_name}`)", 1)[1]
    section = section.split("\n### ", 1)[0]
    own = section.split("Parameters of the ", 1)[0]
    return set(re.findall(r"^- `(\w+)`:", own, flags=re.MULTILINE))


@pytest.fixture(scope="module")
def takers():
    """Per tool, how many of its indicators take each of their parameters."""
    return {
        tool.name: Counter(
            name
            for indicator in tool.inputSchema["$defs"]["indicator"]["enum"]
            for name in indicator_parameters(tool.name, indicator)
        )
        for tool in router_tools()
    }


def test_a_tool_schema_lists_the_parameters_two_of_its_indicators_take(takers):
    for tool in router_tools():
        listed = set(tool.inputSchema["properties"])
        shared = {name for name, count in takers[tool.name].items() if count >= 2}
        own = {name for name, count in takers[tool.name].items() if count == 1}

        assert shared <= listed, (tool.name, shared - listed)
        # Only the query of search_instruments is listed for a single indicator.
        assert own & listed == own & {"query"}, (tool.name, own & listed)
        assert tool.inputSchema["additionalProperties"] is True


def test_every_parameter_the_schema_leaves_out_is_described_by_search_metrics(takers):
    tool_manager = mcp_controller.mcp._tool_manager
    left_out = 0
    for tool in router_tools():
        accepted = set(
            tool_manager.get_tool(tool.name)
            .fn_metadata.arg_model.model_json_schema()
            .get("properties", {})
        )
        missing = accepted - set(tool.inputSchema["properties"])
        left_out += len(missing)

        # Each is a parameter of one indicator, whose search_metrics entry describes it.
        assert missing <= set(takers[tool.name]), (tool.name, missing)
        assert all(takers[tool.name][name] == 1 for name in missing), tool.name

    assert left_out > 500  # noqa: PLR2004


def offline_prices(ticker, api_key, start=None, end=None, **kwargs):  # noqa: ARG001
    """The FinancialModelingPrep prices of a ticker from the offline dataset."""
    historical = pd.read_pickle("tests/datasets/historical_dataset.pickle")
    prices = historical.xs("Benchmark" if ticker == "SPY" else ticker, axis=1, level=1)
    prices = prices[
        ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends"]
    ]
    return prices.loc[start:end].copy()


@pytest.fixture
def offline(monkeypatch):
    """Answer the data requests from the offline dataset; every other request (profiles,
    Treasury rates, Yahoo Finance) answers without data."""
    monkeypatch.setattr(provider_model, "resolve_api_key", lambda: "offline")
    monkeypatch.setattr(fmp_model, "get_historical_data", offline_prices)
    monkeypatch.setattr(
        fmp_model, "get_financial_data", lambda *args, **kwargs: pd.DataFrame()
    )
    for request in ("get_historical_data", "get_historical_statistics"):
        monkeypatch.setattr(
            yfinance_model, request, lambda *args, **kwargs: pd.DataFrame()
        )


def call(tool, indicator, **arguments):
    return answer_text(
        tool,
        {
            "indicator": indicator,
            "tickers": "AAPL,MSFT",
            "start_date": START_DATE,
            "end_date": END_DATE,
            **arguments,
        },
    )


def rows_of(answer):
    answer = read_answer(answer)
    return answer if isinstance(answer, list) else answer["data"]


def last_value(answer, column):
    """The last AAPL value of an answer: a column of the rows per ticker, or the ticker's
    own column."""
    rows = rows_of(answer)
    if "ticker" in rows[-1]:
        return [row for row in rows if row["ticker"] == "AAPL"][-1][column]
    return rows[-1]["AAPL"]


@pytest.mark.parametrize(
    ("tool", "module", "indicator", "parameter", "value", "column"),
    [
        ("momentum", "technicals", "get_kdj_indicator", "d_window", 5, "D"),
        ("volatility", "technicals", "get_mass_index", "ema_window", 5, None),
        ("risk", "risk", "get_drawdown_series", "recovery", True, None),
    ],
)
def test_a_parameter_only_one_indicator_takes_reaches_it(
    offline, tool, module, indicator, parameter, value, column
):
    tool_schema = next(t for t in router_tools() if t.name == tool).inputSchema
    assert parameter not in tool_schema["properties"]

    given = call(tool, indicator, limit=-1, **{parameter: value})
    default = call(tool, indicator, limit=-1)
    toolkit = Toolkit(
        ["AAPL", "MSFT"], api_key="offline", start_date=START_DATE, end_date=END_DATE
    )
    expected = getattr(getattr(toolkit, module), indicator)(**{parameter: value})

    # The answer is the indicator's own with the parameter, which changes it.
    assert "is not a parameter" not in given and "not used by" not in given
    assert last_value(given, column) != last_value(default, column)
    assert last_value(given, column) == pytest.approx(
        expected.iloc[-1][(column, "AAPL") if column else "AAPL"], abs=1e-4
    )


@pytest.mark.parametrize(
    ("tool", "indicator", "parameter", "value"),
    [
        ("momentum", "get_kdj_indicator", "d_window", "three"),
        ("risk", "get_drawdown_series", "recovery", "maybe"),
    ],
)
def test_a_parameter_only_one_indicator_takes_keeps_its_type(
    tool, indicator, parameter, value
):
    refusal = answer_text(
        tool, {"indicator": indicator, "tickers": "AAPL", parameter: value}
    )

    assert parameter in refusal and "validation error" in refusal


def test_an_unknown_parameter_names_what_the_indicator_takes(offline):
    unknown = read_answer(call("momentum", "get_kdj_indicator", limit=-1, colour=1))
    misspelt = read_answer(call("momentum", "get_kdj_indicator", limit=-1, d_windw=5))
    default = rows_of(call("momentum", "get_kdj_indicator", limit=-1))

    # Ignored, with the indicator's own parameters, which the tool schema leaves out, or
    # the one meant.
    assert unknown["data"] == misspelt["data"] == default
    assert (
        "`colour` is not a parameter of `momentum` and was ignored; `get_kdj_indicator` "
        "takes `period`, `close_column`, `window`, `k_window`, `d_window`,"
        in unknown["_notes"][0]
    )
    assert misspelt["_notes"] == [
        "`d_windw` is not a parameter of `momentum` and was ignored; did you mean `d_window`?"
    ]


def test_an_argument_of_a_series_indicator_is_shown_in_its_reference():
    from financetoolkit.mcp_server.registry.registry_controller import (
        unknown_parameter_notes,
    )

    notes = unknown_parameter_notes(
        "econometrics",
        ["measure", "perid"],
        ["period", "series", "level"],
        "get_level_significance",
        ["period", "level"],
        series="macroeconomics:get_inflation_rate:United States",
        values={"measure": "core_pce", "perid": "monthly"},
    )

    # The indicator's own argument goes in the reference; a misspelt one is the one meant.
    assert notes[0].endswith(
        "An argument of the indicator in `series` is written in its reference, e.g. "
        "series='macroeconomics:get_inflation_rate:United States:measure=core_pce'."
    )
    assert notes[1] == (
        "`perid` is not a parameter of `econometrics` and was ignored; did you mean `period`?"
    )
