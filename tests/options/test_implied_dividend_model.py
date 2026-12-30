"""Implied Dividend Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.options.market import implied_dividend_model
from financetoolkit.options.pricing import american_model

STRIKES = np.arange(50.0, 151.0, 5.0)
RATE = 0.045
TIME = 0.5
DISCOUNT = float(np.exp(-RATE * TIME))


def parity_prices(present_value: float = 98.5) -> tuple[np.ndarray, np.ndarray]:
    """A call and a put price at every strike whose difference follows put-call parity."""
    difference = present_value - DISCOUNT * STRIKES
    return np.maximum(difference, 0) + 2, np.maximum(-difference, 0) + 2


def chain(prices, spread: float = 0.1) -> pd.DataFrame:
    prices = np.asarray(prices, dtype=float)
    return pd.DataFrame(
        {"Bid": prices - spread / 2, "Ask": prices + spread / 2}, index=STRIKES
    )


def test_paired_quotes_need_both_sides_of_both_options():
    calls, puts = (chain(prices) for prices in parity_prices())
    calls.loc[60.0, "Bid"] = 0.0
    puts.loc[70.0, "Ask"] = np.nan
    paired = implied_dividend_model.get_paired_quotes(calls, puts)

    assert paired.index.tolist() == [k for k in STRIKES if k not in (60.0, 70.0)]
    np.testing.assert_allclose(paired["Quote Uncertainty"], 0.1)
    np.testing.assert_allclose(
        paired["Call Price"] - paired["Put Price"], 98.5 - DISCOUNT * paired.index
    )


@pytest.mark.parametrize("stale", [0, 3, 9])
def test_the_discount_factor_ignores_old_quotes(stale):
    calls, puts = parity_prices()
    calls[:stale] += np.linspace(3, 20, stale)
    discount, value, used = implied_dividend_model.get_implied_discount_factor(
        STRIKES, calls, puts, np.full(STRIKES.size, 0.1)
    )
    assert discount == pytest.approx(DISCOUNT, abs=1e-9)
    assert value == pytest.approx(98.5, abs=1e-7)
    assert used.sum() == STRIKES.size - stale


def test_the_discount_factor_needs_quotes_that_agree():
    calls, puts = parity_prices()
    uncertainty = np.full(STRIKES.size, 0.1)
    few = slice(0, implied_dividend_model.EUROPEAN_STRIKES - 1)
    assert np.isnan(
        implied_dividend_model.get_implied_discount_factor(
            STRIKES[few], calls[few], puts[few], uncertainty[few]
        )[0]
    )
    calls = calls + np.random.default_rng(0).uniform(0, 40, STRIKES.size)
    discount, value, used = implied_dividend_model.get_implied_discount_factor(
        STRIKES, calls, puts, uncertainty
    )
    assert np.isnan([discount, value]).all()
    assert not used.any()


# The dividend dates in days, the expiry in days, the amount of each and the strike.
@pytest.mark.parametrize(
    ("days", "dates", "amount", "strike"),
    [
        (80, [40], 0.6, 100.0),
        (200, [30, 121], 1.5, 105.0),
        (350, [20, 111, 202, 293], 0.5, 95.0),
    ],
)
def test_american_dividends_are_recovered_from_their_own_prices(
    days, dates, amount, strike
):
    times = np.array(dates) / 365
    amounts = np.full(len(dates), amount)
    call, put = (
        american_model.get_american_cash_dividends(
            100.0, strike, RATE, 0.25, days / 365, times, amounts, put_option
        )
        for put_option in (False, True)
    )
    # The projection may be wrong: it only gives the dates and the proportions.
    dividends, volatility = implied_dividend_model.get_american_implied_dividends(
        call, put, 100.0, strike, RATE, days / 365, times, 1.4 * amounts
    )
    assert dividends == pytest.approx(amounts @ np.exp(-RATE * times), abs=2e-3)
    assert volatility == pytest.approx(0.25, abs=1e-3)


@pytest.mark.parametrize("dividend_yield", [-0.02, 0.0, 0.03])
def test_american_dividends_without_dates_are_a_yield(dividend_yield):
    call, put = (
        float(
            american_model.get_qd_plus(
                100.0, 100.0, RATE, 0.3, 0.75, dividend_yield, put_option=put_option
            )
        )
        for put_option in (False, True)
    )
    dividends, volatility = implied_dividend_model.get_american_implied_dividends(
        call, put, 100.0, 100.0, RATE, 0.75
    )
    assert dividends == pytest.approx(
        100 * (1 - np.exp(-dividend_yield * 0.75)), abs=1e-3
    )
    assert volatility == pytest.approx(0.3, abs=1e-4)


def test_american_dividends_are_empty_without_a_solution():
    function = implied_dividend_model.get_american_implied_dividends
    # A missing price, and an option worth no more than exercising it.
    assert np.isnan(function(np.nan, 5.0, 100.0, 100.0, RATE, 0.5)).all()
    assert np.isnan(function(20.0, 1.0, 100.0, 80.0, RATE, 0.5)).all()


@pytest.mark.parametrize("position", [0, 1, 2, 3, 5])
def test_american_dividends_refuse_inputs_that_are_not_positive(position):
    arguments = [5.0, 5.0, 100.0, 100.0, RATE, 0.5]
    arguments[position] = 0.0
    with pytest.raises(ValueError):
        implied_dividend_model.get_american_implied_dividends(*arguments)


def test_european_terms_follow_from_parity():
    terms = implied_dividend_model.get_implied_dividend_terms(
        *(chain(prices) for prices in parity_prices()),
        100.0,
        TIME,
        np.nan,
        american_option=False,
    )
    assert terms["Interest Rate"] == pytest.approx(RATE)
    assert terms["Implied Dividends"] == pytest.approx(1.5)
    assert terms["Forward Price"] == pytest.approx(98.5 / DISCOUNT)
    assert terms["Implied Dividend Yield"] == pytest.approx(-np.log(0.985) / TIME)
    assert terms["Quote Uncertainty"] == pytest.approx(0.1)
    assert terms["Strikes"] == STRIKES.size


@pytest.mark.parametrize("american_option", [False, True])
def test_terms_without_quotes_are_empty(american_option):
    empty = chain(np.zeros(STRIKES.size), spread=0.0)
    terms = implied_dividend_model.get_implied_dividend_terms(
        empty, empty, 100.0, TIME, RATE, american_option
    )
    assert np.isnan(terms["Implied Dividends"])
    assert np.isnan(terms["Forward Price"])
    assert terms["Strikes"] == 0
