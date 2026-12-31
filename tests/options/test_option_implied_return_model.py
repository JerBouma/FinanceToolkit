"""Option Implied Return Model Tests"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from financetoolkit.options.market import option_implied_return_model
from financetoolkit.options.pricing import american_model, black_scholes_model
from financetoolkit.options.volatility import heston_model, svi_model

STOCK = 100.0
NAMES = [
    "SVIX",
    "Expected Excess Return",
    "Expected Volatility",
    "Probability of Fall",
    "Probability of Rise",
    "Risk-Neutral Probability of Fall",
    "Risk-Neutral Probability of Rise",
]


def lognormal_terms(rate, dividend_yield, volatility, time, risk_aversion):
    """The exact values with one volatility, for which every expectation is known."""
    forward = STOCK * np.exp((rate - dividend_yield) * time)
    growth, variance = np.exp(rate * time), volatility**2 * time

    def below(price, aversion):
        return norm.cdf(
            (np.log(price / forward) + variance / 2 - aversion * variance)
            / np.sqrt(variance)
        )

    return [
        np.sqrt(np.expm1(variance) / time),
        growth * np.expm1(risk_aversion * variance) / time,
        growth * np.exp(risk_aversion * variance) * np.sqrt(np.expm1(variance) / time),
        below(90.0, risk_aversion),
        1 - below(110.0, risk_aversion),
        below(90.0, 0.0),
        1 - below(110.0, 0.0),
    ]


@pytest.mark.parametrize("american_option", [False, True])
@pytest.mark.parametrize("risk_aversion", [0.0, 1.0, 3.0])
def test_terms_of_a_lognormal_price(american_option, risk_aversion):
    rate, dividend_yield, volatility, time = 0.05, 0.02, 0.25, 0.75
    forward = STOCK * np.exp((rate - dividend_yield) * time)
    strikes = np.arange(40.0, 240.0, 5.0)
    function = (
        american_model.get_qd_plus
        if american_option
        else black_scholes_model.get_black_scholes
    )
    strip = pd.DataFrame(
        {
            name: [
                float(
                    function(
                        STOCK,
                        strike,
                        rate,
                        volatility,
                        time,
                        dividend_yield,
                        put_option=put_option,
                    )
                )
                for strike in strikes
            ]
            for name, put_option in (("Call Price", False), ("Put Price", True))
        },
        index=strikes,
    )
    smile = option_implied_return_model.get_out_of_the_money_volatility(
        strip, STOCK, forward, rate, time, american_option
    )
    terms = option_implied_return_model.get_option_implied_return_terms(
        smile, STOCK, forward, rate, time, risk_aversion
    )
    np.testing.assert_allclose(
        terms[NAMES],
        lognormal_terms(rate, dividend_yield, volatility, time, risk_aversion),
        atol=6e-4,
    )
    assert terms["Expected Volatility"] > 0
    if risk_aversion == 1:
        # The lower bound of Martin (2017).
        assert terms["Expected Excess Return"] == pytest.approx(
            np.exp(rate * time) * terms["SVIX"] ** 2
        )


def heston_smile(time=1.0):
    """The volatility by strike in a Heston model with a strong skew, and its exact moments."""
    parameters = (0.03, 2.0, 0.05, 0.5, -0.7)
    strikes = np.arange(35.0, 200.0, 2.5)
    strip = pd.DataFrame(
        {
            name: heston_model.get_heston_price(
                STOCK, strikes, 0.0, time, *parameters, put_option=put_option
            )
            for name, put_option in (("Call Price", False), ("Put Price", True))
        },
        index=strikes,
    )
    strip = strip[(strip > 0.01).all(axis=1)]
    smile = option_implied_return_model.get_out_of_the_money_volatility(
        strip, STOCK, STOCK, 0.0, time
    )

    def moment(power):
        return heston_model.get_heston_characteristic_function(
            np.array([-1j * power]), time, *parameters
        )[0].real

    return smile, moment


@pytest.mark.parametrize("risk_aversion", [1.0, 3.0])
def test_terms_with_a_skew_match_the_heston_model(risk_aversion):
    smile, moment = heston_smile()
    terms = option_implied_return_model.get_option_implied_return_terms(
        smile, STOCK, STOCK, 0.0, 1.0, risk_aversion
    )
    base, first, second = (moment(risk_aversion + order) for order in (0, 1, 2))
    mean = first / base

    assert terms["SVIX"] == pytest.approx(np.sqrt(moment(2) - 1), abs=5e-4)
    assert terms["Expected Excess Return"] == pytest.approx(mean - 1, abs=5e-4)
    assert terms["Expected Volatility"] == pytest.approx(
        np.sqrt(second / base - mean**2), abs=1.5e-3
    )


def test_probability_follows_the_put_prices():
    # The crash probability of Martin (2017), with the slope of the put price between two strikes.
    smile, _ = heston_smile()
    terms = option_implied_return_model.get_option_implied_return_terms(
        smile, STOCK, STOCK, 0.0, 1.0, price_change=0.2
    )
    parameters = (0.03, 2.0, 0.05, 0.5, -0.7)
    low, price, high = heston_model.get_heston_price(
        STOCK, np.array([79.9, 80.0, 80.1]), 0.0, 1.0, *parameters, put_option=True
    )
    slope = (high - low) / 0.2

    assert terms["Risk-Neutral Probability of Fall"] == pytest.approx(slope, abs=3e-3)
    assert terms["Probability of Fall"] == pytest.approx(
        (80 * slope - price) / STOCK, abs=3e-3
    )


def test_the_probability_follows_a_smile_that_no_smooth_curve_fits():
    # Two outcomes, as before an earnings report: the average of a lognormal price 8% above and
    # one 8% below the forward price.
    time, volatility = 0.05, 0.25
    strikes = np.arange(85.0, 120.0, 1.0)
    strip = pd.DataFrame(
        {
            name: np.mean(
                [
                    black_scholes_model.get_black_scholes(
                        STOCK * level, strikes, 0.0, volatility, time, put_option=put
                    )
                    for level in (0.92, 1.08)
                ],
                axis=0,
            )
            for name, put in (("Call Price", False), ("Put Price", True))
        },
        index=strikes,
    )
    smile = option_implied_return_model.get_out_of_the_money_volatility(
        strip, STOCK, STOCK, 0.0, time
    )
    terms = option_implied_return_model.get_option_implied_return_terms(
        smile, STOCK, STOCK, 0.0, time
    )
    deviation = volatility * np.sqrt(time)
    fall, rise = (
        np.mean(
            norm.cdf(
                (np.log(price / np.array([92.0, 108.0]))) / deviation + deviation / 2
            )
        )
        for price in (90.0, 110.0)
    )

    assert terms["Risk-Neutral Probability of Fall"] == pytest.approx(fall, abs=6e-3)
    assert terms["Risk-Neutral Probability of Rise"] == pytest.approx(
        1 - rise, abs=6e-3
    )


@pytest.mark.parametrize("price", [80.0, 95.0, 110.0])
def test_a_curve_that_is_too_steep_beyond_the_strikes_does_not_move_the_probability(
    price,
):
    # The curve of an index chain: it follows the quotes, but beyond the last strike the total
    # variance rises by 10 times the log-moneyness, where a distribution allows at most 2.
    time = 78 / 365
    curve = {"a": -0.38256, "b": 5.42491, "rho": 0.964345, "m": 1.09824}
    curve["sigma"] = 0.268357
    strikes = np.arange(70.0, 121.0, 1.0)

    def volatility(strike):
        return svi_model.get_svi_implied_volatility(
            np.log(strike / STOCK), time, **curve
        )

    low, high = (
        black_scholes_model.get_black_scholes(
            STOCK, strike, 0.0, volatility(strike), time, put_option=True
        )
        for strike in (price - 0.01, price + 0.01)
    )
    probability = option_implied_return_model.get_price_probability(
        price, pd.Series(volatility(strikes), index=strikes), curve, STOCK, time
    )

    assert probability == pytest.approx((high - low) / 0.02, abs=2e-3)


def test_old_quotes_are_left_out():
    smile, _ = heston_smile()
    clean = option_implied_return_model.get_option_implied_return_terms(
        smile, STOCK, STOCK, 0.0, 1.0
    )
    mixed = smile.copy()
    old = [2, 9, 17, 25, 30]
    mixed.iloc[old] += [0.2, 0.1, 0.15, 0.1, 0.3]
    terms = option_implied_return_model.get_option_implied_return_terms(
        mixed, STOCK, STOCK, 0.0, 1.0
    )
    assert terms["Strikes"] <= len(smile) - len(old)
    np.testing.assert_allclose(terms[NAMES], clean[NAMES], atol=3e-3)


def test_probability_beyond_the_strikes_is_empty():
    smile, _ = heston_smile()
    terms = option_implied_return_model.get_option_implied_return_terms(
        smile[smile.index > 85], STOCK, STOCK, 0.0, 1.0, price_change=0.2
    )
    assert np.isnan(terms["Probability of Fall"])
    assert np.isfinite(terms["Probability of Rise"])


def test_terms_without_a_smile_are_empty():
    smile, _ = heston_smile()
    for few in (smile.iloc[:0], smile.iloc[:3], smile[smile.index > STOCK]):
        terms = option_implied_return_model.get_option_implied_return_terms(
            few, STOCK, STOCK, 0.0, 1.0
        )
        assert terms[NAMES[:3]].isna().all()


@pytest.mark.parametrize(
    "invalid",
    [
        {"risk_aversion": -1.0},
        {"risk_aversion": 11.0},
        {"risk_aversion": np.nan},
        {"price_change": 0.0},
        {"price_change": 1.0},
        {"price_change": np.nan},
        {"stock_price": 0.0},
        {"time_to_expiration": -1.0},
    ],
)
def test_terms_refuse_impossible_inputs(invalid):
    arguments = {
        "volatility": pd.Series(0.2, index=np.arange(80.0, 121.0, 5.0)),
        "stock_price": STOCK,
        "forward_price": STOCK,
        "risk_free_rate": 0.03,
        "time_to_expiration": 0.5,
    } | invalid
    with pytest.raises(ValueError):
        option_implied_return_model.get_option_implied_return_terms(**arguments)
