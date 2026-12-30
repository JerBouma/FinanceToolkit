"""Tests for a requested ticker that is also the benchmark."""

import asyncio
import json

import pandas as pd
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider


@pytest.fixture
def toolkit_calls(monkeypatch):
    """Answer like the Toolkit: a ticker that is also the benchmark is left out."""
    calls = []

    def fake_call_method(
        self, module_name, method_name, category, **kwargs
    ):  # noqa: ARG001
        calls.append(kwargs["benchmark_ticker"])
        tickers = [
            ticker
            for ticker in kwargs["tickers"]
            if ticker != kwargs["benchmark_ticker"]
        ]
        if method_name == "get_beta":
            return pd.DataFrame({ticker: [1.5] for ticker in tickers}, index=["2026"])
        return pd.DataFrame({"Price": 100.0}, index=pd.Index(tickers, name="ticker"))

    monkeypatch.setattr(ToolkitProvider, "call_method", fake_call_method)
    return calls


def call(tool, arguments):
    return asyncio.run(mcp_controller.mcp.call_tool(tool, arguments))[0].text


def test_a_quote_of_the_benchmark_ticker_is_returned(toolkit_calls):
    answer = call(
        "market_data",
        {"indicator": "get_quote", "tickers": "NVDA,SPY", "benchmark_ticker": "SPY"},
    )

    assert "SPY" in answer
    # Asked once with the benchmark, then once without it.
    assert toolkit_calls == ["SPY", None]
    assert "Benchmark" not in answer


def test_a_benchmark_based_metric_keeps_the_benchmark_and_says_so(toolkit_calls):
    answer = json.loads(
        call(
            "performance",
            {"indicator": "get_beta", "tickers": "NVDA,SPY", "benchmark_ticker": "SPY"},
        )
    )

    assert toolkit_calls == ["SPY"]
    assert "SPY is the benchmark, so it is left out as a ticker" in answer["_notes"][0]


def test_a_share_class_may_be_written_with_a_slash(toolkit_calls):
    answer = call(
        "performance",
        {
            "indicator": "get_beta",
            "tickers": "NVDA,brk/b",
            "benchmark_ticker": "SPY",
        },
    )

    assert "BRK/B" in answer
    with pytest.raises(ToolError, match="ticker"):
        call("performance", {"indicator": "get_beta", "tickers": "NVDA,../B"})


@pytest.mark.parametrize(
    ("tool", "indicator"),
    [
        ("etf", "get_holdings"),
        ("econometrics", "get_johansen_cointegration"),
        ("portfolio", "get_minimum_variance_weights"),
        ("performance", "get_beta"),
    ],
)
def test_the_default_benchmark_asked_as_a_ticker_stays_a_ticker(
    toolkit_calls, tool, indicator
):
    answer = call(tool, {"indicator": indicator, "tickers": "SPY,VT"})

    # SPY is analysed as one of the tickers, with the S&P 500 index as the benchmark.
    assert toolkit_calls == ["^GSPC"]
    assert '"SPY"' in answer
    assert "No data is available for SPY" not in answer
    assert "left out as a ticker" not in answer


def test_the_default_benchmark_swap_is_named_with_a_benchmark(monkeypatch):
    def beta(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        return pd.DataFrame({"SPY": [1.0], "VT": [1.1], "Benchmark": [1.0]})

    monkeypatch.setattr(ToolkitProvider, "call_method", beta)

    answer = call("performance", {"indicator": "get_beta", "tickers": "SPY,VT"})

    assert "SPY is one of the tickers, so ^GSPC is the benchmark" in answer


@pytest.mark.parametrize(
    ("tool", "indicator", "tickers"),
    [
        ("momentum", "get_internal_bar_strength", "SPY"),
        ("breadth", "get_volume_index", "SPY,QQQ"),
        ("performance", "get_beta", "SPY,QQQ,VT"),
    ],
)
def test_the_substitute_benchmark_is_the_same_in_every_tool(
    monkeypatch, tool, indicator, tickers
):
    calls = []

    def answer(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        calls.append(kwargs["benchmark_ticker"])
        return pd.DataFrame(
            {ticker: [0.5] for ticker in kwargs["tickers"]} | {"Benchmark": [0.5]},
            index=pd.period_range("2026-01-02", periods=1, freq="D"),
        )

    monkeypatch.setattr(ToolkitProvider, "call_method", answer)

    text = call(tool, {"indicator": indicator, "tickers": tickers})

    # Whatever the other tickers are, the S&P 500 index takes SPY's place, and the note says the rule.
    assert calls == ["^GSPC"]
    assert (
        "A benchmark that is one of the tickers is replaced by the first of ^GSPC"
        in text
    )


def test_a_chosen_benchmark_asked_as_a_ticker_is_kept(toolkit_calls):
    call(
        "etf",
        {"indicator": "get_holdings", "tickers": "SPY,VT", "benchmark_ticker": "SPY"},
    )

    assert toolkit_calls == ["SPY"]


def test_a_portfolio_says_the_benchmark_is_no_asset_of_it(monkeypatch):
    def exposure(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        # The Toolkit leaves SPY out of the tickers and shows it beside the portfolio.
        return pd.DataFrame(
            {"Exposure": [1.0], "Benchmark Exposure": [0.35]},
            index=pd.Index(["Technology"], name="metric"),
        )

    monkeypatch.setattr(ToolkitProvider, "call_method", exposure)

    answer = json.loads(
        call(
            "portfolio",
            {
                "indicator": "get_look_through_exposure",
                "tickers": "AAPL,SPY",
                "benchmark_ticker": "SPY",
            },
        )
    )

    benchmark_notes = [note for note in answer["_notes"] if "benchmark" in note]
    assert benchmark_notes == [
        "SPY is the benchmark, so it is left out as a ticker, also as an asset of a "
        "portfolio of the tickers; set benchmark_ticker to another ticker, or to None, "
        "to include it."
    ]


@pytest.mark.parametrize(
    ("indicator", "tickers"),
    [
        ("get_weight_limit_check", "AAPL,SPY"),
        ("get_look_through_exposure", "AAPL,SPY"),
        # Its rows do not show the benchmark, so a look-through says so either way.
        ("get_look_through_exposure", "AAPL,MSFT"),
    ],
)
def test_a_portfolio_can_include_the_benchmark(monkeypatch, indicator, tickers):
    def answer(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        assert kwargs["include_benchmark"] is True
        assert kwargs["benchmark_ticker"] == "SPY"
        return pd.DataFrame({"Exposure": [0.675]}, index=["Technology"])

    monkeypatch.setattr(ToolkitProvider, "call_method", answer)
    result = call(
        "portfolio",
        {
            "indicator": indicator,
            "tickers": tickers,
            "benchmark_ticker": "SPY",
            "weights": {"AAPL": 0.5, "Benchmark": 0.5},
            "include_benchmark": True,
        },
    )
    looked_through = indicator == "get_look_through_exposure"
    assert (
        "SPY is the benchmark and also has a weight in the portfolio." in result
    ) == looked_through
    assert (
        "SPY is available as a portfolio asset under 'Benchmark'" in result
    ) != looked_through
    assert "left out as a ticker" not in result


@pytest.mark.parametrize(
    ("benchmark", "weights", "note"),
    [
        ("SPY", None, "SPY is the benchmark and also has a weight in the portfolio."),
        (
            " spy ",
            {"AAPL": 0.5, "SPY": 0.5},
            "SPY is the benchmark and also has a weight in the portfolio.",
        ),
        (
            "SPY",
            {"AAPL": 0.5, "MSFT": 0.5},
            "SPY is the benchmark and has no weight in the portfolio.",
        ),
        # An index cannot be given a weight, so the note does not tell to give it one.
        (
            "^GSPC",
            {"AAPL": 0.5, "MSFT": 0.5},
            '^GSPC is the benchmark and has no weight in the portfolio."',
        ),
    ],
)
def test_a_look_through_says_whether_the_benchmark_has_a_weight(
    monkeypatch, benchmark, weights, note
):
    monkeypatch.setattr(
        ToolkitProvider,
        "call_method",
        lambda *_, **__: pd.DataFrame({"Exposure": [1.0]}, index=["Technology"]),
    )
    arguments = {"weights": weights} if weights else {}
    result = call(
        "portfolio",
        {
            "indicator": "get_look_through_exposure",
            "tickers": "AAPL,MSFT",
            "benchmark_ticker": benchmark,
            "include_benchmark": True,
            **arguments,
        },
    )
    assert note in result
    # An answer without data says nothing of what is in the portfolio.
    monkeypatch.setattr(
        ToolkitProvider, "call_method", lambda *_, **__: pd.Series(dtype=object)
    )
    assert "is the benchmark and" not in call(
        "portfolio",
        {
            "indicator": "get_look_through_exposure",
            "tickers": "AAPL,MSFT",
            "benchmark_ticker": benchmark,
            "include_benchmark": True,
            **arguments,
        },
    )


@pytest.mark.parametrize(
    ("tickers", "benchmark", "replaced"),
    [
        ("AAPL,SPY", None, "so \\^GSPC.*To include SPY, set `benchmark_ticker` to SPY"),
        ("AAPL,SPY,^GSPC", None, "SPY is one of the tickers, so QQQ is the benchmark"),
        ("SPY", None, "SPY is one of the tickers.*give any weight under SPY itself"),
        ("SPY", "SPY", "requested as both.*give any weight under SPY itself"),
        # A stock is not told to set it as the benchmark, which is refused as no fund.
        ("AAPL", "AAPL", "requested as both.*give any weight under AAPL itself\\.$"),
    ],
)
def test_a_look_through_does_not_include_a_replaced_benchmark(
    toolkit_calls, tickers, benchmark, replaced
):
    arguments = {"tickers": tickers, "include_benchmark": True}
    if benchmark:
        arguments["benchmark_ticker"] = benchmark
    # The server names the benchmark it would use and asks nothing of the Toolkit.
    with pytest.raises(ToolError, match=replaced):
        call("portfolio", {"indicator": "get_look_through_exposure", **arguments})
    assert toolkit_calls == []
    # Another indicator takes the replaced benchmark as an asset, as before.
    call("portfolio", {"indicator": "get_weight_limit_check", **arguments})
    assert len(toolkit_calls) == 1


def test_a_benchmark_metric_keeps_where_the_benchmark_data_went(monkeypatch):
    def beta(self, module_name, method_name, category, **kwargs):  # noqa: ARG001
        return pd.DataFrame({"NVDA": [1.5], "Benchmark": [1.0]}, index=["2026"])

    monkeypatch.setattr(ToolkitProvider, "call_method", beta)

    answer = call(
        "performance",
        {"indicator": "get_beta", "tickers": "NVDA,SPY", "benchmark_ticker": "SPY"},
    )

    assert "its data is reported under 'Benchmark'" in answer
    assert "left out as a ticker" not in answer


def test_a_model_that_needs_a_benchmark_is_asked_again_with_the_default(monkeypatch):
    calls = []

    def fake_call_method(
        self, module_name, method_name, category, **kwargs
    ):  # noqa: ARG001
        from financetoolkit.utilities.logger_model import get_logger

        calls.append(kwargs["benchmark_ticker"])

        if kwargs["benchmark_ticker"] is None:
            get_logger().error(
                "Please set a benchmark_ticker in the Toolkit class to calculate %s. "
                "For example: toolkit = Toolkit(['TSLA'], benchmark_ticker='SPY')",
                method_name,
            )
            return pd.DataFrame()

        return pd.DataFrame({"ASML": [800.0]}, index=["Intrinsic Value"])

    monkeypatch.setattr(ToolkitProvider, "call_method", fake_call_method)

    answer = json.loads(
        call(
            "models",
            {
                "indicator": "get_intrinsic_valuation",
                "tickers": "ASML",
                "benchmark_ticker": "None",
            },
        )
    )

    assert calls == [None, "SPY"]
    assert "800" in json.dumps(answer)
    notes = " ".join(answer["_notes"])
    assert "is calculated against SPY" in notes
    assert "needs a market index" in notes
    assert "Please set a benchmark_ticker" not in json.dumps(answer)
