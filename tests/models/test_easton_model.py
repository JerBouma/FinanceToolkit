"""Easton Implied Cost of Capital Model Tests"""

import numpy as np
import pandas as pd
import pytest

from financetoolkit.models.valuation import easton_model


def test_implied_cost_of_capital_solves_eastons_valuation_equation():
    rng = np.random.default_rng(0)
    eps_one = rng.uniform(0.5, 10, 500)
    eps_two = eps_one + rng.uniform(0.01, 3, 500)
    price = rng.uniform(5, 500, 500)
    dividends = rng.uniform(0, 0.8, 500) * eps_one

    rate = easton_model.get_implied_cost_of_capital(
        pd.Series(eps_one), pd.Series(eps_two), pd.Series(price), pd.Series(dividends)
    ).to_numpy()

    # P0 = EPS1 / r + (EPS2 + r * DPS1 - (1 + r) * EPS1) / r^2
    abnormal_growth = eps_two + rate * dividends - (1 + rate) * eps_one
    implied_price = eps_one / rate + abnormal_growth / rate**2

    assert np.max(np.abs(implied_price / price - 1)) < 1e-12


def test_implied_cost_of_capital_peg_and_mpeg_by_hand():
    mpeg = easton_model.get_implied_cost_of_capital(5.0, 6.0, 100.0, 2.0)
    peg = easton_model.get_implied_cost_of_capital(5.0, 6.0, 100.0, 2.0, modified=False)

    assert mpeg == pytest.approx(0.01 + np.sqrt(0.01**2 + 0.01))
    assert peg == pytest.approx(0.1)


@pytest.mark.parametrize("eps_two, price", [(5.0, 100.0), (4.0, 100.0), (6.0, 0.0)])
def test_implied_cost_of_capital_is_nan_without_a_positive_root(eps_two, price):
    assert np.isnan(easton_model.get_implied_cost_of_capital(5.0, eps_two, price, 2.0))
    assert np.isnan(
        easton_model.get_implied_cost_of_capital(
            pd.Series([5.0]), pd.Series([eps_two]), pd.Series([price]), pd.Series([2.0])
        ).iloc[0]
    )


def test_implied_cost_of_capital_takes_scalar_earnings_with_series_prices():
    result = easton_model.get_implied_cost_of_capital(
        5.0, 6.0, pd.Series([100.0, 0.0]), pd.Series([2.0, 2.0])
    )

    assert result.iloc[0] == pytest.approx(0.01 + np.sqrt(0.01**2 + 0.01))
    assert np.isnan(result.iloc[1])


def test_gebhardt_lee_swaminathan_rate_equals_a_constant_return_on_equity():
    # With every forecast return on equity at 10% and a price equal to the book value, the
    # residual income is zero at r = 10%; with a full payout and the price at 12.5 the value is
    # a perpetuity of the earnings, 1 / r = 12.5, so r = 8%.
    at_book = easton_model.get_gebhardt_lee_swaminathan_cost_of_capital(
        10.0, 1.0, 1.0, 1.0, 10.0, 1.0, 0.10
    )
    perpetuity = easton_model.get_gebhardt_lee_swaminathan_cost_of_capital(
        10.0, 1.0, 1.0, 1.0, 12.5, 1.0, 0.10
    )

    assert at_book == pytest.approx(0.10, abs=1e-10)
    assert perpetuity == pytest.approx(0.08, abs=1e-10)


def test_gebhardt_lee_swaminathan_rate_solves_its_valuation_equation():
    book, eps, price, payout, target = 20.0, [3.0, 3.3, 3.5], 60.0, 0.4, 0.12
    rate = easton_model.get_gebhardt_lee_swaminathan_cost_of_capital(
        book, *eps, price, payout, target
    )

    # The twelve-year forecast written out by hand.
    books, returns = [book], []
    for value in eps:
        returns.append(value / books[-1])
        books.append(books[-1] + value * (1 - payout))
    for year in range(4, 13):
        returns.append(returns[2] + (year - 3) / 9 * (target - returns[2]))
        books.append(books[-1] * (1 + returns[-1] * (1 - payout)))
    value = book + sum(
        (returns[t - 1] - rate) * books[t - 1] / (1 + rate) ** t for t in range(1, 12)
    )
    value += (returns[11] - rate) * books[11] / (rate * (1 + rate) ** 11)

    assert value == pytest.approx(price, rel=1e-9)


def test_claus_thomas_rate_solves_its_valuation_equation():
    book, eps, price, payout, growth = 15.0, [2.0, 2.2, 2.4, 2.6, 2.8], 40.0, 0.3, 0.01
    rate = easton_model.get_claus_thomas_cost_of_capital(
        book, *eps, price, payout, growth
    )

    books = [book]
    for value in eps:
        books.append(books[-1] + value * (1 - payout))
    abnormal = [eps[t] - rate * books[t] for t in range(5)]
    value = book + sum(abnormal[t] / (1 + rate) ** (t + 1) for t in range(5))
    value += abnormal[4] * (1 + growth) / ((rate - growth) * (1 + rate) ** 5)

    assert value == pytest.approx(price, rel=1e-9)
    # A full payout, flat earnings of 1, a book value of 10 and no growth make the value 1 / r.
    assert easton_model.get_claus_thomas_cost_of_capital(
        10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 12.5, 1.0, 0.0
    ) == pytest.approx(0.08, abs=1e-10)


def test_ohlson_juettner_nauroth_rate_by_hand_and_as_mpeg_without_growth():
    rate = easton_model.get_ohlson_juettner_nauroth_cost_of_capital(
        5.0, 6.0, 100.0, 2.0, 0.01
    )
    half = 0.5 * (0.01 + 0.02)
    expected = half + np.sqrt(half**2 + 0.05 * (0.2 - 0.01))

    assert rate == pytest.approx(expected, abs=1e-12)
    # Without perpetual growth the model is Easton's MPEG.
    assert easton_model.get_ohlson_juettner_nauroth_cost_of_capital(
        5.0, 6.0, 100.0, 2.0, 0.0
    ) == pytest.approx(easton_model.get_implied_cost_of_capital(5.0, 6.0, 100.0, 2.0))
    assert np.isnan(
        easton_model.get_ohlson_juettner_nauroth_cost_of_capital(
            -1.0, 6.0, 100.0, 2.0, 0.01
        )
    )


def test_gordon_rate_is_the_forward_earnings_yield():
    rates = easton_model.get_gordon_cost_of_capital(
        pd.Series([5.0, -1.0, 2.0]), pd.Series([100.0, 50.0, 0.0])
    )

    assert rates.iloc[0] == pytest.approx(0.05)
    assert rates.iloc[1:].isna().all()


def test_implied_rates_without_a_root_or_inputs_are_nan():
    # A price far above anything the earnings explain at a rate of 0.01% has no implied rate.
    assert np.isnan(
        easton_model.get_gebhardt_lee_swaminathan_cost_of_capital(
            1.0, 0.01, 0.01, 0.01, 1e9, 0.0, 0.0
        )
    )
    assert np.isnan(
        easton_model.get_claus_thomas_cost_of_capital(
            -5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 0.5, 0.0
        )
    )
    frame = easton_model.get_gebhardt_lee_swaminathan_cost_of_capital(
        pd.DataFrame({"2024": [10.0, np.nan]}, index=["A", "B"]),
        1.0,
        1.0,
        1.0,
        10.0,
        1.0,
        0.10,
    )
    assert frame.loc["A", "2024"] == pytest.approx(0.10)
    assert np.isnan(frame.loc["B", "2024"])


def test_forecast_payout_ratio_uses_six_percent_of_assets_for_losses():
    payout = easton_model.get_forecast_payout_ratio(
        pd.Series([-1.0, 1.0, 5.0]),
        pd.Series([4.0, -2.0, 2.0]),
        pd.Series([100.0, 100.0, 100.0]),
    )

    assert payout.tolist() == pytest.approx([0.25, 1 / 6, 1.0])


def test_forecast_dispersion_is_the_range_over_the_absolute_consensus():
    dispersion = easton_model.get_forecast_dispersion(
        pd.Series([6.0, -1.0, 1.0]),
        pd.Series([4.0, -3.0, -1.0]),
        pd.Series([5.0, -2.0, 0.0]),
    )

    assert dispersion.iloc[0] == pytest.approx(0.4)
    assert dispersion.iloc[1] == pytest.approx(1.0)
    assert np.isnan(dispersion.iloc[2])
