"""The source of an answer: the Finance Toolkit for figures it calculates, else the publisher of the data."""

from financetoolkit.cache import policy_model
from financetoolkit.mcp_server.registry.registry_controller import (
    TOOLKIT_SOURCE,
    _answer_sources,
)

RETRIEVED = {policy_model.FINANCIAL_MODELING_PREP, policy_model.YAHOO_FINANCE}


def test_calculated_figures_name_the_finance_toolkit():
    for module_name, method_name in [
        ("ratios", "get_gross_margin"),
        ("technicals", "get_relative_strength_index"),
        ("risk", "get_value_at_risk"),
        ("economics", "get_real_interest_rate"),
        ("fixedincome", "get_yield_to_maturity"),
        ("etf", "get_overlap"),
    ]:
        assert _answer_sources(module_name, method_name, RETRIEVED) == [TOOLKIT_SOURCE]


def test_published_data_names_its_publishers():
    expected = ["FinancialModelingPrep", "Yahoo Finance"]
    assert _answer_sources("toolkit", "get_income_statement", RETRIEVED) == expected
    assert _answer_sources("toolkit", "get_historical_data", RETRIEVED) == expected
    assert _answer_sources("discovery", "get_stock_screener", RETRIEVED) == expected
    assert _answer_sources(
        "economics", "get_energy_intensity", {policy_model.EUROSTAT}
    ) == ["Eurostat"]
    assert _answer_sources(
        "economics", "get_homicide_rate", {policy_model.UNITED_NATIONS}
    ) == ["United Nations Statistics Division (Global SDG Indicators Database)"]
    # The formula in the docstring is the publisher's own.
    assert _answer_sources(
        "economics", "get_economic_policy_uncertainty", {policy_model.FRED}
    ) == ["FRED (Federal Reserve Bank of St. Louis)"]


def test_the_returns_of_ken_french_name_his_data_library():
    # Published returns, which the performance tool only compounds per period.
    for method_name in ("get_factor_returns", "get_fama_and_french_portfolios"):
        assert _answer_sources(
            "performance", method_name, {policy_model.KEN_FRENCH}
        ) == ["Kenneth R. French Data Library"]
    # The factor models calculated from them are the Finance Toolkit's own.
    assert _answer_sources(
        "performance", "get_factor_correlations", {policy_model.KEN_FRENCH}
    ) == [TOOLKIT_SOURCE]
