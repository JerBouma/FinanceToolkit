"""Tests for the types the MCP tool schemas give parameters and the values they accept."""

import asyncio

import pandas as pd
import pytest

from financetoolkit.mcp_server import mcp_controller
from financetoolkit.mcp_server.registry.coercion_model import text_from_parsed_json
from financetoolkit.mcp_server.registry.provider_model import ToolkitProvider
from tests.mcp_server.answers import answer_text


@pytest.fixture
def captured(monkeypatch):
    """Record what the tool wrapper passes to the provider instead of fetching data."""
    calls = []

    def fake_call_method(
        self, module_name, method_name, category, **kwargs
    ):  # noqa: ARG001
        calls.append(kwargs)
        return pd.DataFrame({"Value": [1.0]})

    monkeypatch.setattr(ToolkitProvider, "call_method", fake_call_method)
    return calls


def without_null(schema):
    options = [
        option for option in schema.get("anyOf", []) if option != {"type": "null"}
    ]
    if len(options) == 1:
        return {**{k: v for k, v in schema.items() if k != "anyOf"}, **options[0]}
    return {**schema, "anyOf": options} if options else schema


@pytest.fixture(scope="module")
def schemas():
    """Per tool, the schema of each parameter: as the tool schema lists it, or for one that
    only one indicator takes, which the tool schema leaves out, as the arguments are
    validated."""
    tools = asyncio.run(mcp_controller.mcp.list_tools())
    tool_manager = mcp_controller.mcp._tool_manager
    return {
        tool.name: {
            **{
                name: without_null(schema)
                for name, schema in tool_manager.get_tool(tool.name)
                .fn_metadata.arg_model.model_json_schema()
                .get("properties", {})
                .items()
            },
            **tool.inputSchema["properties"],
        }
        for tool in tools
    }


def types_of(schema):
    return {option.get("type") for option in schema.get("anyOf", [schema])} - {"null"}


def call(tool, arguments):
    return answer_text(tool, arguments)


@pytest.mark.parametrize(
    ("tool", "parameter"),
    [
        ("discovery", "beta_lower"),
        ("discovery", "beta_higher"),
        ("discovery", "price_lower"),
        ("discovery", "price_higher"),
        ("discovery", "dividend_lower"),
        ("discovery", "dividend_higher"),
        ("volatility", "multiplier"),
        ("options", "time_to_expiration"),
    ],
)
def test_a_fractional_parameter_is_a_number(schemas, tool, parameter):
    assert types_of(schemas[tool][parameter]) == {"number"}


@pytest.mark.parametrize(
    ("indicator", "given", "expected"),
    [
        ("get_bollinger_bands", 2.5, 2.5),
        ("get_standard_deviation_channel", "1,2", [1.0, 2.0]),
        ("get_standard_deviation_channel", [1, 2.5], [1.0, 2.5]),
    ],
)
def test_the_band_width_is_a_number_or_a_list_of_bands(
    schemas, captured, indicator, given, expected
):
    # The Bollinger Bands take one width; the Standard Deviation Channel takes several bands.
    assert "number" in types_of(schemas["volatility"]["num_std_dev"])
    call(
        "volatility",
        {"indicator": indicator, "tickers": "AAPL", "num_std_dev": given},
    )

    assert captured[-1]["num_std_dev"] == expected


def test_the_screener_takes_a_fractional_beta(captured):
    call(
        "discovery",
        {"indicator": "get_stock_screener", "beta_higher": 0.8, "beta_lower": 1.5},
    )

    assert (captured[-1]["beta_higher"], captured[-1]["beta_lower"]) == (0.8, 1.5)


def test_a_restriction_matrix_is_an_array_of_arrays(schemas):
    matrix = schemas["statistical_tests"]["restriction_matrix"]

    # A parameter that may be left out is listed without its null option.
    assert types_of(matrix) == {"array"}
    assert matrix["items"]["type"] == "array"


@pytest.mark.parametrize("matrix", ["[[0, 1, 0], [0, 0, 1]]", [[0, 1, 0], [0, 0, 1]]])
def test_the_wald_test_takes_a_matrix_as_json_or_as_an_array(captured, matrix):
    call(
        "statistical_tests",
        {
            "indicator": "get_wald_test",
            "tickers": "AAPL,MSFT,AMZN",
            "restriction_matrix": matrix,
            "restriction_values": "[0, 0.5]",
        },
    )

    assert captured[-1]["restriction_matrix"] == [[0, 1, 0], [0, 0, 1]]
    assert captured[-1]["restriction_values"] == [0.0, 0.5]


def test_a_text_parameter_takes_a_json_list(captured):
    """The MCP SDK parses JSON-looking text into a list before validation."""
    call(
        "momentum",
        {
            "indicator": "get_know_sure_thing",
            "tickers": '["AAPL", "MSFT"]',
            "roc_windows": "[10, 15, 20, 30]",
        },
    )

    assert captured[-1]["tickers"] == ["AAPL", "MSFT"]
    assert captured[-1]["roc_windows"] == [10, 15, 20, 30]


def test_parsed_json_becomes_text_again():
    assert text_from_parsed_json(["AAPL", "MSFT"]) == "AAPL,MSFT"
    assert text_from_parsed_json([[0, 1], [1, 0]]) == "[[0, 1], [1, 0]]"
    assert text_from_parsed_json({"AAPL": 0.5}) == '{"AAPL": 0.5}'
    assert text_from_parsed_json("AAPL") == "AAPL"


def test_wls_and_gls_estimate_their_weights_and_covariance(schemas, captured):
    assert schemas["econometrics"]["weights"]["default"] == "feasible"
    assert schemas["econometrics"]["omega"]["default"] == "ar1"

    for indicator in ("get_wls", "get_gls"):
        text = call("econometrics", {"indicator": indicator, "tickers": "AAPL,MSFT"})
        assert "Required" not in text
    assert captured[0]["weights"] == "feasible"
    assert captured[1]["omega"] == "ar1"


@pytest.mark.parametrize("benchmark", ["None", "none", "null"])
def test_no_benchmark_written_as_text_means_no_benchmark(captured, benchmark):
    call(
        "breadth",
        {
            "indicator": "get_volume_index",
            "tickers": "SPY",
            "benchmark_ticker": benchmark,
        },
    )

    assert captured[-1]["benchmark_ticker"] is None


@pytest.mark.parametrize("maximum_weight", [0.4, {"AAPL": 0.3}, '{"AAPL": 0.3}', "0.4"])
def test_a_weight_bound_is_a_number_or_one_per_ticker(
    schemas, captured, maximum_weight
):
    assert types_of(schemas["portfolio"]["maximum_weight"]) == {"number", "object"}
    call(
        "portfolio",
        {
            "indicator": "get_minimum_variance_weights",
            "tickers": "AAPL,MSFT",
            "maximum_weight": maximum_weight,
            "sector_bounds": {"Technology": [0, 0.8]},
        },
    )

    assert captured[-1]["maximum_weight"] in (0.4, {"AAPL": 0.3})
    assert captured[-1]["sector_bounds"] == {"Technology": (0, 0.8)}


def test_the_sector_and_country_bounds_can_look_through_funds(schemas, captured):
    assert types_of(schemas["portfolio"]["look_through"]) == {"boolean"}
    call(
        "portfolio",
        {
            "indicator": "get_minimum_variance_weights",
            "tickers": "AAPL,MSFT",
            "country_bounds": {"US": [0, 0.6]},
            "look_through": True,
        },
    )

    assert captured[-1]["look_through"] is True
    assert captured[-1]["country_bounds"] == {"US": (0, 0.6)}
    # The check of given weights takes it as well.
    call(
        "portfolio",
        {
            "indicator": "get_weight_limit_check",
            "tickers": "AAPL,MSFT",
            "weights": {"AAPL": 0.4, "MSFT": 0.6},
            "country_bounds": {"US": [0, 0.6]},
            "look_through": True,
        },
    )

    assert captured[-1]["look_through"] is True


def test_the_tools_with_a_risk_free_rate_take_the_toolkit_setting(schemas):
    # Performance, risk, models and portfolio use the Toolkit's risk free rate; options has a
    # risk_free_rate of its own (the rate as a number), so it keeps that one.
    for tool in ("performance", "risk", "models", "portfolio"):
        assert schemas[tool]["risk_free_rate"]["default"] == "10y"
        assert schemas[tool]["risk_free_rate"]["enum"][:4] == [
            "13w",
            "5y",
            "10y",
            "30y",
        ]
        assert "eur_10y" in schemas[tool]["risk_free_rate"]["enum"]
    assert types_of(schemas["options"]["risk_free_rate"]) == {"number"}
    assert "risk_free_rate" not in schemas["momentum"]


@pytest.mark.parametrize(
    ("given", "expected"), [(None, "10y"), ("13W", "13w"), ("EUR_10Y", "eur_10y")]
)
def test_the_risk_free_rate_reaches_the_toolkit(captured, given, expected):
    arguments = {"indicator": "get_sharpe_ratio", "tickers": "AAPL"}
    if given:
        arguments["risk_free_rate"] = given
    call("performance", arguments)

    assert captured[-1]["toolkit_risk_free_rate"] == expected


@pytest.mark.parametrize(
    ("tool", "indicator"),
    [
        ("performance", "get_sharpe_ratio"),
        ("risk", "get_value_at_risk"),
        ("models", "get_weighted_average_cost_of_capital"),
        ("portfolio", "get_minimum_variance_weights"),
    ],
)
def test_every_tool_with_a_risk_free_rate_passes_it_on(captured, tool, indicator):
    text = call(
        tool, {"indicator": indicator, "tickers": "AAPL,MSFT", "risk_free_rate": "30y"}
    )

    assert "error" not in text.lower()
    assert captured[-1]["toolkit_risk_free_rate"] == "30y"
    assert "risk_free_rate" not in captured[-1]


@pytest.mark.parametrize("rate", [None, 0.04])
def test_options_keeps_its_own_risk_free_rate(captured, rate):
    # The options methods take the rate as a number; it must not meet the Toolkit setting.
    arguments = {"indicator": "get_black_scholes_model", "tickers": "AAPL"}
    if rate is not None:
        arguments["risk_free_rate"] = rate
    text = call("options", arguments)

    assert "error" not in text.lower()
    assert captured[-1]["risk_free_rate"] == rate
    assert captured[-1]["toolkit_risk_free_rate"] == "10y"


def test_an_unknown_risk_free_rate_is_refused(captured):
    text = call(
        "performance",
        {"indicator": "get_sharpe_ratio", "tickers": "AAPL", "risk_free_rate": "1y"},
    )

    assert "13w, 5y, 10y, 30y" in text
    assert not captured


def test_the_tools_on_tickers_take_the_currency(schemas):
    # Every tool on tickers converts its amounts of money to the currency of an investor;
    # the option chains stay in the listing currency, econometrics leaves it out to stay
    # within the size of a tool and portfolio_performance has the currency of its Portfolio.
    for tool in (
        "market_data",
        "valuation",
        "profitability",
        "momentum",
        "models",
        "etf",
        "performance",
        "risk",
        "portfolio",
    ):
        assert schemas[tool]["currency"]["default"] == ""
        assert types_of(schemas[tool]["currency"]) == {"string"}
    assert "currency" not in schemas["options"]
    assert "currency" not in schemas["econometrics"]


def test_the_currency_of_another_tool_keeps_its_own_description(schemas):
    # The commodity prices have a currency of their own, which is not the Toolkit's.
    assert "investor" in schemas["risk"]["currency"]["description"]
    assert "investor" not in schemas["macroeconomics"]["currency"]["description"]


@pytest.mark.parametrize(
    ("given", "expected"),
    # Cents of a rand are the rand, as for the Toolkit itself.
    [
        (None, ""),
        ("eur", "EUR"),
        ("GBp", "GBP"),
        ("ZAc", "ZAR"),
    ],  # codespell:ignore zar
)
def test_the_currency_reaches_the_toolkit(captured, given, expected):
    arguments = {"indicator": "get_value_at_risk", "tickers": "AAPL"}
    if given:
        arguments["currency"] = given
    call("risk", arguments)

    assert captured[-1]["toolkit_currency"] == expected
    assert "currency" not in captured[-1]


def test_an_invalid_currency_is_refused(captured):
    text = call(
        "portfolio",
        {
            "indicator": "get_minimum_variance_weights",
            "tickers": "AAPL,MSFT",
            "currency": "euros",
        },
    )

    assert "three-letter code such as 'EUR'" in text
    assert not captured


@pytest.mark.parametrize(
    ("risk_aversion", "expected"), [(3, 3), ("3", 3), ("market", "market")]
)
def test_the_black_litterman_risk_aversion_is_a_number_or_market(
    schemas, captured, risk_aversion, expected
):
    assert types_of(schemas["portfolio"]["risk_aversion"]) == {"number", "string"}
    call(
        "portfolio",
        {
            "indicator": "get_black_litterman_weights",
            "tickers": "AAPL,MSFT",
            "risk_aversion": risk_aversion,
        },
    )

    assert captured[-1]["risk_aversion"] == expected


def test_the_tools_that_read_statements_take_the_basket(schemas):
    for tool in (
        "market_data",
        "efficiency",
        "liquidity",
        "profitability",
        "solvency",
        "valuation",
        "models",
        "econometrics",
    ):
        assert schemas[tool]["basket"]["default"] is False
        assert types_of(schemas[tool]["basket"]) == {"boolean"}
    assert "basket" not in schemas["performance"]


@pytest.mark.parametrize(("given", "expected"), [(None, False), ("true", True)])
def test_the_basket_reaches_the_toolkit(captured, given, expected):
    arguments = {"indicator": "get_capex_coverage_ratio", "tickers": "AAPL,MSFT"}
    if given:
        arguments["basket"] = given
    text = call("solvency", arguments)

    assert "error" not in text.lower()
    assert captured[-1]["toolkit_basket"] is expected
    # A Toolkit setting, never an argument of the ratio itself.
    assert "basket" not in captured[-1]


def test_econometrics_passes_deflate_with_to_its_series(schemas):
    assert "deflate_with" in schemas["econometrics"]
    assert "deflate_with" not in schemas["performance"]


def test_a_number_parameter_keeps_its_label_and_per_ticker_forms(schemas, captured):
    # Maturities are numbers or labels such as '10Y'; rates are numbers, a list or one per
    # ticker. Each form reaches the indicator.
    assert types_of(schemas["fixed_income"]["long_maturity"]) == {
        "number",
        "array",
        "string",
    }
    assert types_of(schemas["models"]["rate_of_return"]) == {
        "number",
        "array",
        "object",
        "string",
    }

    call(
        "fixed_income",
        {
            "indicator": "get_yield_curve_spread",
            "short_maturity": "3M",
            "long_maturity": "10Y",
        },
    )
    assert (captured[-1]["short_maturity"], captured[-1]["long_maturity"]) == (
        "3M",
        "10Y",
    )

    call(
        "models",
        {
            "indicator": "get_gordon_growth_model",
            "tickers": "AAPL,MSFT",
            "rate_of_return": {"AAPL": 0.08, "MSFT": 0.09},
        },
    )
    assert captured[-1]["rate_of_return"] == {"AAPL": 0.08, "MSFT": 0.09}

    call(
        "models",
        {
            "indicator": "get_gordon_growth_model",
            "tickers": "AAPL,MSFT",
            "rate_of_return": "0.08,0.09",
        },
    )
    assert captured[-1]["rate_of_return"] == [0.08, 0.09]


@pytest.mark.parametrize(
    ("lag", "expected"), [("1,2", [1, 2]), ("[1, 2]", [1, 2]), ("2", 2), (2, 2)]
)
def test_lags_are_a_number_a_list_or_comma_separated_text(captured, lag, expected):
    call(
        "profitability",
        {
            "indicator": "get_gross_margin",
            "tickers": "AAPL",
            "growth": True,
            "lag": lag,
        },
    )

    assert captured[-1]["lag"] == expected


def test_an_empty_benchmark_is_the_default_benchmark(captured):
    call(
        "breadth",
        {
            "indicator": "get_volume_index",
            "tickers": "AAPL",
            "benchmark_ticker": "",
        },
    )

    assert captured[-1]["benchmark_ticker"] == "SPY"


def test_strategy_legs_are_an_array_of_objects(schemas):
    legs = schemas["options"]["legs"]

    assert types_of(legs) == {"array"}
    assert legs["items"]["type"] == "object"


def test_the_portfolio_tool_checks_given_weights_against_limits(captured, schemas):
    call(
        "portfolio",
        {
            "indicator": "get_weight_limit_check",
            "tickers": "AAPL,MSFT",
            "weights": {"AAPL": 0.38, "MSFT": 0.62},
            "maximum_weight": 0.3,
            "current_weights": '{"AAPL": 0.5, "MSFT": 0.5}',
            "maximum_turnover": 0.2,
        },
    )

    assert captured[-1]["weights"] == {"AAPL": 0.38, "MSFT": 0.62}
    assert captured[-1]["current_weights"] == {"AAPL": 0.5, "MSFT": 0.5}
    assert captured[-1]["maximum_weight"] == 0.3  # noqa: PLR2004
    assert captured[-1]["maximum_turnover"] == 0.2  # noqa: PLR2004
    # The tool schema leaves out a shared description of over 100 characters.
    assert "limit check" in schemas["portfolio"]["weights"]["description"]


@pytest.mark.parametrize(
    "legs",
    [
        [{"strike_price": 150, "put_option": False, "premium": 5}],
        '[{"strike_price": 150, "put_option": false, "premium": 5}]',
    ],
)
def test_the_strategy_payoff_takes_legs_as_objects_or_json(captured, legs):
    call(
        "options",
        {"indicator": "get_strategy_payoff", "tickers": "AAPL", "legs": legs},
    )

    assert captured[-1]["legs"] == [
        {"strike_price": 150, "put_option": False, "premium": 5}
    ]


def test_the_tools_with_fred_series_take_point_in_time(schemas):
    for tool in ("macroeconomics", "jobs", "rates"):
        assert schemas[tool]["point_in_time"]["default"] is False
        assert types_of(schemas[tool]["point_in_time"]) == {"boolean"}
    assert "point_in_time" not in schemas["government"]
    assert "point_in_time" not in schemas["momentum"]


@pytest.mark.parametrize(("given", "expected"), [(None, False), ("true", True)])
def test_point_in_time_reaches_economics(captured, given, expected):
    arguments = {"indicator": "get_nonfarm_payrolls", "countries": "United States"}
    if given:
        arguments["point_in_time"] = given
    text = call("jobs", arguments)

    assert "error" not in text.lower()
    assert captured[-1]["point_in_time"] is expected


def test_the_performance_tool_shows_the_currency_contribution(captured):
    call(
        "performance",
        {
            "indicator": "get_currency_contribution",
            "tickers": "AAPL,ASML.AS",
            "currency": "eur",
            "period": "monthly",
        },
    )

    assert captured[-1]["toolkit_currency"] == "EUR"
    assert captured[-1]["period"] == "monthly"

    # It reads the returns of the period itself, so a daily period needs no rolling window.
    call(
        "performance",
        {
            "indicator": "get_currency_contribution",
            "tickers": "AAPL",
            "currency": "EUR",
            "period": "daily",
        },
    )
    assert captured[-1]["period"] == "daily"


def test_null_reaches_a_parameter_that_takes_it_as_a_value(captured):
    """No autocall barrier is a barrier reverse convertible, not the default of 1."""
    call(
        "options",
        {
            "indicator": "get_autocallable_note",
            "tickers": "AAPL",
            "autocall_barrier": None,
        },
    )

    assert captured[-1].get("autocall_barrier", "left out") is None
