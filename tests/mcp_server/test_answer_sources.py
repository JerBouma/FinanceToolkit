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
    # The formula in the docstring is the publisher's own.
    assert _answer_sources(
        "economics", "get_economic_policy_uncertainty", {policy_model.FRED}
    ) == ["FRED (Federal Reserve Bank of St. Louis)"]
