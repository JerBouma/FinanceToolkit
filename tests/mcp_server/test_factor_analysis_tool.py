"""Tests for get_factor_analysis in the MCP tools of the ratios, technicals, models, risk and performance."""

import asyncio

import pandas as pd
import pytest

from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider


@pytest.fixture
def captured(monkeypatch):
    """Record what the tool wrapper passes to the provider instead of fetching data."""
    calls = []

    def fake_call_method(
        self, module_name, method_name, category, **kwargs
    ):  # noqa: ARG001
        calls.append({"module": module_name, "method": method_name, **kwargs})
        return pd.DataFrame(
            {"Mean IC": [0.05]},
            index=pd.MultiIndex.from_tuples([("get_return_on_equity", "1 Month")]),
        )

    monkeypatch.setattr(ToolkitProvider, "call_method", fake_call_method)
    return calls


def test_each_module_tool_offers_the_factor_analysis_with_metrics_and_detail():
    tools = {tool.name: tool for tool in asyncio.run(mcp_controller.mcp.list_tools())}

    for name in ("valuation", "momentum", "quality_models", "risk", "performance"):
        assert (
            "get_factor_analysis"
            in tools[name].inputSchema["$defs"]["indicator"]["enum"]
        ), name
        # Parameters of the factor analysis alone, which search_metrics describes rather
        # than the tool schema.
        described = asyncio.run(
            mcp_controller.mcp.call_tool(
                "search_metrics", {"query": "get_factor_analysis"}
            )
        )[0].text
        for parameter in (
            "metrics",
            "detail",
            "horizons",
            "quantiles",
            "periods_apart",
        ):
            assert f"- `{parameter}`:" in described, (name, parameter)
        assert "predictive power" in tools[name].description, name

    assert "factors" not in tools
    # The other ratio and indicator tools point to the module's factor analysis.
    assert "metrics='profitability'" in tools["profitability"].description
    assert "metrics='volatility'" in tools["volatility"].description


def test_the_factor_analysis_passes_the_parameters_of_the_metrics_on(captured):
    result = asyncio.run(
        mcp_controller.mcp.call_tool(
            "valuation",
            {
                "indicator": "get_factor_analysis",
                "tickers": "AAPL,MSFT,JNJ",
                "metrics": "profitability",
                "trailing": 4,
            },
        )
    )[0].text

    assert captured[-1]["method"] == "get_factor_analysis"
    assert captured[-1]["metrics"] == "profitability"
    # trailing is a parameter of the ratios, not of get_factor_analysis itself.
    assert captured[-1]["trailing"] == 4  # noqa: PLR2004
    # The answer is for the tickers together, so none is reported as missing.
    assert "No data is available" not in result
    assert "AAPL" not in result.split("get_return_on_equity")[-1]


def test_search_metrics_finds_the_factor_analysis_as_predictive_power():
    result = asyncio.run(
        mcp_controller.mcp.call_tool(
            "search_metrics", {"query": "predictive power of a ratio"}
        )
    )[0].text

    assert "get_factor_analysis" in result.split("\n\n")[0] or (
        "get_factor_analysis" in result[:600]
    )


@pytest.mark.parametrize("empty", [False, True])
def test_a_parameter_no_metric_takes_is_named_as_ignored(monkeypatch, empty):
    calls = []

    def fake_call_method(
        self, module_name, method_name, category, **kwargs
    ):  # noqa: ARG001
        calls.append(kwargs)
        return (
            pd.DataFrame()
            if empty
            else pd.DataFrame(
                {"Mean IC": [0.05]},
                index=pd.MultiIndex.from_tuples(
                    [("get_relative_strength_index", "1 Month")]
                ),
            )
        )

    monkeypatch.setattr(ToolkitProvider, "call_method", fake_call_method)

    # `metric` is a parameter of get_indicator_summary, sent with its own default value,
    # and no metric of the technicals takes it: it is ignored with a note, whether or not
    # the answer has data, rather than silently dropped.
    result = asyncio.run(
        mcp_controller.mcp.call_tool(
            "momentum",
            {
                "indicator": "get_factor_analysis",
                "tickers": "AAPL,MSFT,JNJ",
                "metric": "get_relative_strength_index",
                "window": 10,
            },
        )
    )[0].text

    assert "metric" not in calls[-1]
    # window is a parameter of the indicators, so it is passed on to them.
    assert calls[-1]["window"] == 10  # noqa: PLR2004
    assert (
        "`metric` is not used by `get_factor_analysis` and was ignored; did you mean "
        "`metrics`?"
    ) in result
    assert ("No data available" in result) is empty
