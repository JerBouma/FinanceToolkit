"""Labelled Option Inputs in Different Orders Tests"""

import inspect

import numpy as np
import pandas as pd
import pytest

from financetoolkit.options.greeks import greeks_model
from financetoolkit.options.pricing import black_scholes_model

PRICES = {"C": 114.0, "A": 103.0, "B": 85.0}
STRIKES = {"A": 100.0, "B": 90.0, "C": 110.0}
VOLATILITY = {"A": 0.2, "B": 0.3, "C": 0.25}
TIME = {"B": 2.0, "C": 1.0, "A": 0.5}
DIVIDEND_YIELD = {"B": 0.01, "C": 0.02, "A": 0.0}
FOREIGN_RATE = {"A": 0.025, "B": 0.015, "C": 0.02}

# Each input names the contracts in its own order, so only label matching gives the right pairs.
ORDERS = {
    "stock_price": ["C", "A", "B"],
    "strike_price": ["B", "C", "A"],
    "volatility": ["A", "B", "C"],
    "time_to_expiration": ["B", "C", "A"],
    "dividend_yield": ["B", "C", "A"],
    "foreign_risk_free_rate": ["A", "C", "B"],
}
VALUES = {
    "stock_price": PRICES,
    "strike_price": STRIKES,
    "volatility": VOLATILITY,
    "time_to_expiration": TIME,
    "dividend_yield": DIVIDEND_YIELD,
    "foreign_risk_free_rate": FOREIGN_RATE,
}
FUNCTIONS = [
    greeks_model.get_delta,
    greeks_model.get_theta,
    greeks_model.get_rho,
    greeks_model.get_gamma,
    greeks_model.get_vega,
    greeks_model.get_vanna,
    black_scholes_model.get_d1,
    black_scholes_model.get_black_scholes,
    black_scholes_model.get_garman_kohlhagen,
]


def _call_with_labels(function, labelled: dict[str, dict[str, float]], label, **fixed):
    """Call the function on the scalars of one contract, or on Series when no label is given."""
    kwargs = {"risk_free_rate": 0.03}
    for name, values in labelled.items():
        if label is None:
            kwargs[name] = pd.Series({key: values[key] for key in ORDERS[name]})
        else:
            kwargs[name] = values[label]
    return function(**kwargs, **fixed)


def _labelled_inputs(function, scenario):
    parameters = inspect.signature(function).parameters
    labelled = {name: VALUES[name] for name in ORDERS if name in parameters}
    if scenario == "zero_volatility":
        labelled["volatility"] = {**VOLATILITY, "A": 0.0}
    if scenario == "zero_time":
        labelled["time_to_expiration"] = {**TIME, "B": 0.0}
    return labelled


@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("scenario", ["normal", "zero_volatility", "zero_time"])
@pytest.mark.parametrize("put_option", [False, True])
def test_reordered_series_match_scalars_label_by_label(function, scenario, put_option):
    labelled = _labelled_inputs(function, scenario)
    fixed = {}
    if "put_option" in inspect.signature(function).parameters:
        fixed["put_option"] = put_option

    result = _call_with_labels(function, labelled, None, **fixed)

    for label in ["A", "B", "C"]:
        expected = _call_with_labels(function, labelled, label, **fixed)
        got = (
            result[label]
            if isinstance(result, pd.Series)
            else np.asarray(result)[["A", "B", "C"].index(label)]
        )
        assert got == pytest.approx(expected, nan_ok=True)


def test_theta_series_in_another_order_matches_the_scalar_call():
    # The reported case: Series in another order gave A = -0.26584 against -0.34124 as a scalar.
    stock = pd.Series({"C": 114.0, "A": 103.0, "B": 85.0})
    volatility = pd.Series({"A": 0.2, "B": 0.3, "C": 0.25})

    theta = greeks_model.get_theta(stock, 100.0, 0.03, volatility, 1.0)

    assert theta["A"] == pytest.approx(
        greeks_model.get_theta(103.0, 100.0, 0.03, 0.2, 1.0)
    )
    assert theta["A"] == pytest.approx(-0.3412372181738362)


def test_array_from_a_series_lists_the_contracts_in_the_pandas_union_order():
    # get_delta returns a NumPy array, which lists the contracts in the sorted union of the labels.
    stock = pd.Series({"C": 114.0, "A": 103.0, "B": 85.0})
    volatility = pd.Series({"A": 0.2, "B": 0.3, "C": 0.25})

    delta = greeks_model.get_delta(stock, 100.0, 0.03, 0.03, volatility, 1.0)

    expected = [
        greeks_model.get_delta(stock[label], 100.0, 0.03, 0.03, volatility[label], 1.0)
        for label in ["A", "B", "C"]
    ]
    assert isinstance(delta, np.ndarray)
    assert delta == pytest.approx(expected)


def test_dataframe_prices_with_series_parameters_align_on_columns():
    prices = pd.DataFrame(
        {"B": [85.0, 90.0], "C": [114.0, 120.0], "A": [103.0, 98.0]},
        index=["d1", "d2"],
    )
    strikes = pd.Series({"C": 110.0, "A": 100.0, "B": 90.0})
    volatility = pd.Series({"A": 0.2, "B": 0.3, "C": 0.25})

    for function in (greeks_model.get_theta, greeks_model.get_gamma):
        result = function(prices, strikes, 0.03, volatility, 1.0)

        assert isinstance(result, pd.DataFrame)
        for row in prices.index:
            for label in prices.columns:
                expected = function(
                    prices.loc[row, label], strikes[label], 0.03, volatility[label], 1.0
                )
                assert result.loc[row, label] == pytest.approx(expected)


def test_a_labelled_dividend_schedule_is_not_taken_for_contracts():
    prices = pd.Series({"B": 110.0, "A": 100.0})
    schedule = (pd.Series([0.5]), pd.Series([2.0]))

    result = black_scholes_model.get_black_scholes_cash_dividends(
        prices, 100.0, 0.03, 0.2, 1.0, *schedule
    )

    for label in prices.index:
        expected = black_scholes_model.get_black_scholes_cash_dividends(
            prices[label], 100.0, 0.03, 0.2, 1.0, [0.5], [2.0]
        )
        assert np.isclose(result[label], expected)
