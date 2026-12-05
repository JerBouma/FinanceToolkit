"""An answer says when the Finance Toolkit calculated its figures, apart from where the data came from."""

import json

import pandas as pd

from financetoolkit.mcp_server.registry.formatting_model import format_result
from financetoolkit.mcp_server.registry.registry_controller import (
    CALCULATED_BY,
    _calculated_by,
    _combine_answers,
)


def test_metrics_are_calculated_by_the_toolkit():
    assert _calculated_by("ratios", "get_gross_margin") == CALCULATED_BY
    assert _calculated_by("technicals", "get_relative_strength_index") == CALCULATED_BY
    assert _calculated_by("risk", "get_value_at_risk") == CALCULATED_BY
    # In a module that mostly serves data, a formula in the docstring marks a calculation.
    assert _calculated_by("economics", "get_real_interest_rate") == CALCULATED_BY
    assert _calculated_by("fixedincome", "get_yield_to_maturity") == CALCULATED_BY
    assert _calculated_by("etf", "get_overlap") == CALCULATED_BY


def test_data_as_published_is_not_calculated():
    assert _calculated_by("toolkit", "get_income_statement") is None
    assert _calculated_by("toolkit", "get_historical_data") is None
    assert _calculated_by("discovery", "get_stock_screener") is None
    assert _calculated_by("economics", "get_gross_domestic_product") is None
    # The formula in the docstring is the publisher's own.
    assert _calculated_by("economics", "get_economic_policy_uncertainty") is None


def test_the_statement_sits_next_to_the_sources():
    answer = json.loads(
        format_result(
            pd.DataFrame({"2025": [0.75]}, index=["NVDA"]),
            sources=["FinancialModelingPrep"],
            calculated_by=CALCULATED_BY,
        )
    )

    assert answer["_calculated_by"] == CALCULATED_BY
    assert answer["_sources"] == ["FinancialModelingPrep"]


def test_several_indicators_state_it_once():
    one = format_result(
        pd.DataFrame({"2025": [0.75]}, index=["NVDA"]), calculated_by=CALCULATED_BY
    )
    two = format_result(
        pd.DataFrame({"2025": [0.62]}, index=["NVDA"]), calculated_by=CALCULATED_BY
    )

    combined = json.loads(
        _combine_answers({"get_gross_margin": one, "get_operating_margin": two})
    )

    assert combined["_calculated_by"] == CALCULATED_BY
    assert "_calculated_by" not in combined["get_gross_margin"]
    assert "_calculated_by" not in combined["get_operating_margin"]
