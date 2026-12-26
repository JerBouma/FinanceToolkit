"""Constant Maturity Swap Model Tests

The reference values come from QuantLib 1.44: the CmsCoupon and CappedFlooredCmsCoupon of its
NumericHaganPricer with the standard yield curve model, on a flat curve of 3% (annually
compounded) and a 30/360 schedule. Its numerical integration agrees with the Toolkit to
about 1e-9.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from financetoolkit.fixedincome.helpers import discount_factors
from financetoolkit.fixedincome.swaps import cms_model, swap_model
from financetoolkit.options.volatility import sabr_model
from financetoolkit.utilities.error_model import InvalidArgumentError

FLAT_CURVE = pd.Series([0.03, 0.03], index=[1.0, 50.0])

NORMAL = {"volatility": 0.0085, "volatility_type": "normal"}
LOGNORMAL = {"volatility": 0.25, "volatility_type": "lognormal"}


def expected_payoff(payoff, forward, volatility, years) -> float:
    """The expectation of a payoff of a normally distributed swap rate, by quadrature."""
    deviation = volatility * np.sqrt(years)

    def integrand(z):
        density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        return payoff(forward + deviation * z) * density

    return quad(integrand, -10, 10, epsabs=1e-13, limit=400)[0]


@pytest.mark.parametrize(
    ("model", "tenor", "years", "delay", "expected"),
    [
        (NORMAL, 2, 5, 0.25, 0.03043579427385153),
        (NORMAL, 10, 1, 0.25, 0.030351098122884463),
        (NORMAL, 10, 5, 1, 0.03149010748145581),
        (NORMAL, 30, 20, 1, 0.046601645658413196),
        (LOGNORMAL, 10, 1, 1, 0.030240690545507893),
        (LOGNORMAL, 10, 5, 0.25, 0.03166594338018301),
        (LOGNORMAL, 30, 5, 1, 0.034184805162273554),
        (LOGNORMAL, 10, 20, 0.25, 0.0428329601900153),
    ],
)
def test_cms_rate_matches_quantlib(model, tenor, years, delay, expected):
    rate, adjustment = cms_model.get_cms_rate(
        0.03, years_to_fixing=years, tenor=tenor, payment_delay=delay, **model
    )

    assert rate == pytest.approx(expected, abs=2e-9)
    assert adjustment == pytest.approx(rate - 0.03, abs=1e-15)


@pytest.mark.parametrize(
    ("model", "strike", "is_cap", "expected"),
    [
        (NORMAL, 0.02, True, 0.014877996335744267),
        (NORMAL, 0.02, False, 0.003104067117099124),
        (NORMAL, 0.04, True, 0.004153965212131974),
        (NORMAL, 0.04, False, 0.012420326622446562),
        (LOGNORMAL, 0.02, True, 0.013359519204949169),
        (LOGNORMAL, 0.02, False, 0.001675859514369292),
        (LOGNORMAL, 0.04, True, 0.0045666599595031165),
        (LOGNORMAL, 0.04, False, 0.012918432889214508),
    ],
)
def test_cms_cap_floor_matches_quantlib(model, strike, is_cap, expected):
    terms = {
        "years_to_fixing": 5,
        "tenor": 10,
        "payment_delay": 0.25,
        "is_cap": is_cap,
        **model,
    }
    value = cms_model.get_cms_cap_floor(0.03, strike, **terms)

    assert value == pytest.approx(expected, abs=1e-9)
    assert cms_model.get_cms_cap_floor(
        0.03, strike, discount_factor=0.8, **terms
    ) == pytest.approx(0.8 * value)


@pytest.mark.parametrize("forward", [-0.004, 0.0, 0.05])
@pytest.mark.parametrize("fixed_frequency", [1, 2])
def test_replication_equals_the_expectation(forward, fixed_frequency):
    # The replication with swaptions is an exact rewriting of the expectation, also at zero
    # and negative rates.
    def ratio(rate):
        annuity = sum(
            (1 + rate / fixed_frequency) ** -payment / fixed_frequency
            for payment in range(1, 5 * fixed_frequency + 1)
        )
        return (1 + rate / fixed_frequency) ** (-0.5 * fixed_frequency) / annuity

    terms = (0.01, 4, 5, fixed_frequency, 0.5)
    _, adjustment = cms_model.get_cms_rate(forward, *terms)
    assert adjustment == pytest.approx(
        expected_payoff(
            lambda rate: (rate - forward) * (ratio(rate) / ratio(forward) - 1),
            forward,
            0.01,
            4,
        ),
        abs=1e-10,
    )

    strike = forward + 0.01
    for is_cap, sign in ((True, 1), (False, -1)):
        assert cms_model.get_cms_cap_floor(
            forward, strike, *terms, is_cap=is_cap
        ) == pytest.approx(
            expected_payoff(
                lambda rate, sign=sign: max(sign * (rate - strike), 0)
                * ratio(rate)
                / ratio(forward),
                forward,
                0.01,
                4,
            ),
            abs=1e-7,
        )


def test_at_the_money_cap_less_floor_is_the_convexity_adjustment():
    cap, floor = (
        cms_model.get_cms_cap_floor(0.03, 0.03, 0.01, 5, 10, is_cap=is_cap)
        for is_cap in (True, False)
    )
    _, adjustment = cms_model.get_cms_rate(0.03, 0.01, 5, 10)

    assert cap - floor == pytest.approx(adjustment, abs=1e-12)


def test_one_period_rate_paid_at_the_end_of_its_period_has_no_adjustment():
    # Then the payment date is that of the annuity.
    _, adjustment = cms_model.get_cms_rate(0.03, 0.01, 5, 1, payment_delay=1)

    assert adjustment == pytest.approx(0, abs=1e-16)


def test_known_rate_has_no_adjustment():
    assert cms_model.get_cms_rate(0.03, 0.01, 0, 10) == (0.03, 0.0)
    assert cms_model.get_cms_cap_floor(0.03, 0.02, 0.01, 0, 10) == pytest.approx(0.01)
    assert cms_model.get_cms_cap_floor(0.03, 0.02, 0.01, 0, 10, is_cap=False) == 0


def test_zero_volatility():
    assert cms_model.get_cms_rate(0.03, 0, 5, 10) == (0.03, 0.0)
    for volatility_type in ("normal", "lognormal"):
        assert cms_model.get_cms_cap_floor(
            0.03, 0.05, 0, 5, 10, volatility_type=volatility_type
        ) == pytest.approx(0, abs=1e-12)


def test_shifted_lognormal_admits_negative_rates():
    rate, adjustment = cms_model.get_cms_rate(
        -0.002, 0.25, 5, 10, volatility_type="lognormal", shift=0.03
    )

    assert adjustment > 0
    assert rate == pytest.approx(-0.002 + adjustment)


def test_smile_raises_the_adjustment():
    def smile(strikes):
        return sabr_model.get_sabr_volatility(
            strikes, 0.03, 5, alpha=0.043, beta=0.5, rho=-0.2, nu=0.4
        )

    at_the_money = float(smile(np.array([0.03]))[0])
    terms = {
        "years_to_fixing": 5,
        "tenor": 10,
        "payment_delay": 0.25,
        "volatility_type": "lognormal",
    }
    _, flat = cms_model.get_cms_rate(0.03, at_the_money, **terms)
    _, constant = cms_model.get_cms_rate(
        0.03, lambda strikes: np.full_like(strikes, at_the_money), **terms
    )
    _, with_smile = cms_model.get_cms_rate(0.03, smile, **terms)

    assert constant == pytest.approx(flat, rel=1e-12)
    # High strikes, which cost more on the smile, dominate the replication.
    assert with_smile > flat
    assert cms_model.get_cms_cap_floor(
        0.03, 0.03, smile, **terms
    ) - cms_model.get_cms_cap_floor(
        0.03, 0.03, smile, is_cap=False, **terms
    ) == pytest.approx(
        with_smile, abs=1e-9
    )


@pytest.mark.parametrize(
    ("model", "rate", "spread"),
    [
        (NORMAL, 0.030811861957061835, 0.0011435748461300008),
        (LOGNORMAL, 0.030717706103475895, 0.0010494189925440607),
    ],
)
def test_constant_maturity_swap_matches_quantlib(model, rate, spread):
    # The rate of a CmsLeg of 20 quarterly coupons on the 10-year rate.
    swap = cms_model.get_constant_maturity_swap(
        FLAT_CURVE, years_to_maturity=5, **model
    )

    assert swap["CMS Rate"] == pytest.approx(rate, abs=1e-9)
    assert swap["Floating Spread"] == pytest.approx(spread, abs=1e-9)
    assert swap["Unadjusted Rate"] == pytest.approx(0.03)
    assert swap["Convexity Adjustment"] == pytest.approx(rate - 0.03, abs=1e-9)


def test_constant_maturity_swap_of_one_period_swaps_is_a_floating_leg():
    # A 1-year rate paid annually in arrears is the floating rate itself.
    curve = pd.Series([0.02, 0.03, 0.045], index=[1, 5, 30])
    swap = cms_model.get_constant_maturity_swap(
        curve, 0.01, 5, tenor=1, payment_frequency=1
    )

    assert swap["Convexity Adjustment"] == pytest.approx(0, abs=1e-15)
    assert swap["Floating Spread"] == pytest.approx(0, abs=1e-15)
    assert swap["CMS Rate"] == pytest.approx(swap_model.get_swap_rate(curve, 5)[0])


def test_constant_maturity_swap_with_a_short_first_period():
    curve = pd.Series([0.02, 0.03, 0.045], index=[1, 5, 30])
    swap = cms_model.get_constant_maturity_swap(
        curve, 0, 0.75, tenor=5, payment_frequency=2
    )

    # Fixed today and after a quarter, paid after 0.25 and 0.75 years.
    weights = np.array([0.25, 0.5]) * discount_factors(curve, np.array([0.25, 0.75]))
    rates = [
        swap_model.get_swap_rate(curve, 5, forward_start=start)[0]
        for start in (0, 0.25)
    ]
    assert swap["CMS Rate"] == pytest.approx(weights @ rates / weights.sum())


def test_invalid_inputs():
    with pytest.raises(InvalidArgumentError, match="whole number of fixed periods"):
        cms_model.get_cms_rate(0.03, 0.01, 5, 2.5)
    with pytest.raises(InvalidArgumentError, match="volatility_type must be one of"):
        cms_model.get_cms_rate(0.03, 0.01, 5, 10, volatility_type="black")
    with pytest.raises(InvalidArgumentError, match="not positive"):
        cms_model.get_cms_rate(-0.01, 0.2, 5, 10, volatility_type="lognormal")
    with pytest.raises(InvalidArgumentError, match="not positive"):
        cms_model.get_cms_cap_floor(0.03, 0, 0.2, 5, 10, volatility_type="lognormal")
    with pytest.raises(InvalidArgumentError, match="must be positive"):
        cms_model.get_constant_maturity_swap(FLAT_CURVE, 0.01, 0)


@pytest.mark.parametrize("volatility, years_to_fixing", [(-0.01, 5), (0.01, -1)])
def test_cms_refuses_a_negative_volatility_or_time_to_fixing(
    volatility, years_to_fixing
):
    with pytest.raises(InvalidArgumentError, match="negative"):
        cms_model.get_cms_rate(0.03, volatility, years_to_fixing, 10)
    with pytest.raises(InvalidArgumentError, match="negative"):
        cms_model.get_cms_cap_floor(0.03, 0.02, volatility, years_to_fixing, 10)
