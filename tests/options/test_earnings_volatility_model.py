"""Earnings Volatility Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from financetoolkit.options.market import earnings_volatility_model


def volatilities(days, time_to_earnings, move, before, after):
    """The volatility by time for a report with a move and a volatility before and after it."""
    result = {}
    for day in days:
        time = day / 365
        variance = before**2 * min(time, time_to_earnings)
        if time > time_to_earnings:
            variance += move**2 + after**2 * (time - time_to_earnings)
        result[time] = np.sqrt(variance / time)
    return pd.Series(result)


def test_the_example_of_the_paper():
    # Intel on July 15, 1997, in Dubinsky and Johannes, "Earnings Announcements and Equity
    # Options" (2004), page 26: 8.6% from the first two expiries, both after the announcement.
    terms = earnings_volatility_model.get_earnings_volatility_terms(
        pd.Series({0.0198: 0.7115, 0.0992: 0.4519, 0.2778: 0.4140}), 0.0
    )

    assert terms["Earnings Volatility"] == pytest.approx(0.086, abs=5e-4)
    assert terms["Expiries"] == 2
    assert terms["At-the-Money Volatility"] == 0.7115


@pytest.mark.parametrize(
    "days, before, after, used",
    [
        ((8, 15, 22, 29, 36), 0.3, 0.4, 4),
        ((15, 22, 29), 0.3, 0.4, 3),
        # Without a second expiry on a side, both sides have one volatility.
        ((8, 15, 22), 0.35, 0.35, 3),
        ((15, 22), 0.35, 0.35, 2),
        ((22, 29, 50), 0.35, 0.35, 2),
    ],
)
def test_the_move_and_the_volatilities_are_recovered(days, before, after, used):
    time = 18 / 365
    quoted = volatilities(days, time, 0.06, before, after)
    # The order and expiries without a volatility do not matter.
    shuffled = pd.concat([quoted.iloc[::-1], pd.Series({0.05: np.nan})])
    terms = earnings_volatility_model.get_earnings_volatility_terms(shuffled, time)
    first = quoted[quoted.index > time]

    assert terms["Earnings Volatility"] == pytest.approx(0.06)
    assert terms["Volatility Before"] == pytest.approx(before)
    assert terms["Volatility After"] == pytest.approx(after)
    assert terms["At-the-Money Volatility"] == pytest.approx(first.iloc[0])
    assert terms["Earnings Share"] == pytest.approx(
        0.06**2 / (first.iloc[0] ** 2 * first.index[0])
    )
    assert terms["Expiries"] == used


def test_an_expiry_on_the_announcement_is_left_out():
    time = 15 / 365
    quoted = volatilities((8, 15, 22, 29), time, 0.06, 0.3, 0.3)
    changed = quoted.copy()
    changed[time] = 0.9

    for values in (quoted, changed):
        terms = earnings_volatility_model.get_earnings_volatility_terms(values, time)
        assert terms["Earnings Volatility"] == pytest.approx(0.06)
        assert terms["Expiries"] == 3


@pytest.mark.parametrize("move", [0.0, 0.02, 0.1, 0.5])
def test_the_expected_move_is_that_of_a_lognormal_price(move):
    def size(value):
        change = np.exp(move * value - move**2 / 2) - 1
        return abs(change) * norm.pdf(value)

    expected = quad(size, -12, move / 2)[0] + quad(size, move / 2, 12)[0]

    assert earnings_volatility_model.get_expected_absolute_move(move) == pytest.approx(
        expected, abs=1e-10
    )


@pytest.mark.parametrize(
    "quoted",
    [
        # No step, a downward step, and a variance that falls after the announcement.
        volatilities((8, 15, 22, 29), 18 / 365, 0.0, 0.3, 0.3) * [1, 1, 0.99, 1],
        pd.Series({8 / 365: 0.4, 15 / 365: 0.4, 22 / 365: 0.3, 29 / 365: 0.3}),
        pd.Series({15 / 365: 0.3, 22 / 365: 0.9, 29 / 365: 0.5}),
        # Too few expiries.
        pd.Series({22 / 365: 0.5}),
        pd.Series({8 / 365: 0.5, 15 / 365: 0.5}),
        pd.Series(dtype=float),
    ],
)
def test_no_volatility_without_an_upward_step(quoted):
    terms = earnings_volatility_model.get_earnings_volatility_terms(quoted, 18 / 365)

    assert terms.drop(["At-the-Money Volatility", "Expiries"]).isna().all()


@pytest.mark.parametrize(
    "quoted, time",
    [
        ({0.1: 0.3, 0.2: 0.3}, np.nan),
        ({0.1: 0.3, 0.2: 0.3}, -0.1),
        ({0.0: 0.3, 0.2: 0.3}, 0.1),
        ({0.1: 0.0, 0.2: 0.3}, 0.1),
        ({0.1: -0.3, 0.2: 0.3}, 0.1),
        ({0.1: np.inf, 0.2: 0.3}, 0.1),
        ({np.nan: 0.2, 0.2: 0.3}, 0.1),
    ],
)
def test_impossible_inputs_are_refused(quoted, time):
    with pytest.raises(ValueError):
        earnings_volatility_model.get_earnings_volatility_terms(pd.Series(quoted), time)


@pytest.mark.parametrize("move", [-0.1, np.nan])
def test_an_impossible_move_is_refused(move):
    with pytest.raises(ValueError):
        earnings_volatility_model.get_expected_absolute_move(move)


def test_the_same_time_twice_is_refused():
    with pytest.raises(ValueError, match="only once"):
        earnings_volatility_model.get_earnings_volatility_terms(
            pd.Series([0.3, 0.4], index=[0.1, 0.1]), 0.05
        )
