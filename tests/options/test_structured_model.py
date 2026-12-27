"""Structured Note Model Tests

The notes are checked against closed forms where they have one (barrier options, the normal
distribution at one date and the trivariate normal distribution over three) and against a
simulation where they do not.
"""

import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from financetoolkit.options.pricing import structured_model
from financetoolkit.options.pricing.exotics_model import get_barrier_option
from financetoolkit.utilities.error_model import InvalidArgumentError

STOCK = {
    "stock_price": 95.0,
    "reference_price": 100.0,
    "risk_free_rate": 0.04,
    "volatility": 0.3,
    "time_to_expiration": 3.0,
    "dividend_yield": 0.01,
}
DRIFT = 0.04 - 0.01 - 0.3**2 / 2


@pytest.mark.parametrize("observations", [1, 3, 12, 60])
def test_a_continuous_protection_barrier_is_a_down_and_in_put(observations):
    # Without early redemption the loss is a down-and-in put, however many dates there are.
    _, _, expected_loss = structured_model.get_autocallable_schedule(
        **STOCK,
        observations=observations,
        autocall_barrier=None,
        protection_barrier=0.6,
        monitoring="continuous",
    )
    put = get_barrier_option(
        stock_price=95.0,
        strike_price=100.0,
        barrier=60.0,
        risk_free_rate=0.04,
        volatility=0.3,
        time_to_expiration=3.0,
        dividend_yield=0.01,
        put_option=True,
        knock_type="in",
    )

    assert expected_loss * np.exp(-0.04 * 3) * 100 == pytest.approx(put, abs=1e-10)


def test_a_protection_barrier_at_maturity_and_coupons_without_memory():
    schedule, loss_probability, expected_loss = (
        structured_model.get_autocallable_schedule(
            **STOCK,
            autocall_barrier=None,
            coupon_barrier=0.8,
            protection_barrier=0.6,
            memory=False,
        )
    )
    deviation = 0.3 * np.sqrt(3)
    below = (np.log(60 / 95) - DRIFT * 3) / deviation
    forward = 0.95 * np.exp(0.03 * 3)
    assert loss_probability == pytest.approx(norm.cdf(below), abs=1e-14)
    assert expected_loss == pytest.approx(
        norm.cdf(below) - forward * norm.cdf(below - deviation), abs=1e-14
    )

    times = schedule.index.to_numpy()
    above = norm.cdf((np.log(95 / 80) + DRIFT * times) / (0.3 * np.sqrt(times)))
    np.testing.assert_allclose(schedule["Coupon Probability"], above, atol=1e-14)
    np.testing.assert_allclose(schedule["Expected Coupons"], above, atol=1e-14)


def test_redemption_probabilities_follow_the_multivariate_normal():
    barriers = [1.05, 1.0, 0.95]
    schedule, _, _ = structured_model.get_autocallable_schedule(
        **STOCK, observations=3, autocall_barrier=barriers
    )
    times = np.array([1.0, 2.0, 3.0])
    bounds = (np.log(np.array(barriers) * 100 / 95) - DRIFT * times) / (
        0.3 * np.sqrt(times)
    )
    correlation = 1 / np.sqrt(2)
    outstanding = [
        norm.cdf(bounds[0]),
        multivariate_normal.cdf(bounds[:2], cov=[[1, correlation], [correlation, 1]]),
    ]

    np.testing.assert_allclose(
        schedule["Redemption Probability"],
        [1 - outstanding[0], outstanding[0] - outstanding[1], outstanding[1]],
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "terms",
    [
        {"memory": True, "monitoring": "expiration"},
        {"memory": True, "monitoring": "continuous"},
        {"memory": False, "autocall_barrier": [None, 1.0, 0.95, 0.9]},
        {"memory": True, "coupon_barrier": 1.0},
    ],
)
def test_the_note_matches_a_simulation(terms):
    terms = {"autocall_barrier": 1.0, "coupon_barrier": 0.75, **terms}
    note = structured_model.get_autocallable_note(
        **STOCK, **terms, observations=4, coupon_rate=0.1, credit_spread=0.01
    )

    generator = np.random.default_rng(0)
    paths, interval = 200_000, 0.75
    deviation = 0.3 * np.sqrt(interval)
    barriers = terms["autocall_barrier"]
    barriers = barriers if isinstance(barriers, list) else [barriers] * 4
    level = np.log(0.6)
    price = np.full(paths, np.log(0.95))
    outstanding, crossed = np.ones(paths, bool), np.zeros(paths, bool)
    missed, value = np.zeros(paths), np.zeros(paths)
    for date, barrier in enumerate(barriers, start=1):
        previous = price
        price = previous + DRIFT * interval + deviation * generator.normal(size=paths)
        # The probability that a Brownian bridge between two prices crosses the barrier.
        crossing = np.exp(
            -2
            * np.maximum(previous - level, 0)
            * np.maximum(price - level, 0)
            / deviation**2
        )
        crossed |= generator.random(paths) < crossing
        discount = np.exp(-0.05 * interval * date)
        paid = outstanding & (price >= np.log(terms["coupon_barrier"]))
        periods = 1 + missed if terms["memory"] else 1
        value += paid * discount * 0.1 * interval * periods
        missed = np.where(paid, 0, missed + 1)
        if date < len(barriers) and barrier is not None:
            redeemed = outstanding & (price >= np.log(barrier))
            value += redeemed * discount
            outstanding &= ~redeemed
    if terms.get("monitoring") != "continuous":
        crossed = price < level
    lost = crossed & (price < np.log(barriers[-1]))
    value += outstanding * discount * np.where(lost, np.exp(np.minimum(price, 0)), 1)

    error = value.std() / np.sqrt(paths)
    assert note["Value"] == pytest.approx(value.mean(), abs=4 * error)
    assert note["Loss Probability"] == pytest.approx(
        (outstanding & lost & (price < 0)).mean(), abs=0.005
    )


def test_the_fair_coupon_of_a_protected_note_is_the_interest():
    # Without a risk of a loss, coupons that are always paid are those of a par bond.
    note = structured_model.get_autocallable_note(
        **STOCK, protection_barrier=0, coupon_barrier=0, credit_spread=0.02
    )

    assert note["Fair Coupon"] == pytest.approx((np.exp(0.06 / 4) - 1) * 4)
    assert note["Expected Loss"] == 0

    # A coupon that is never paid has no fair level.
    note = structured_model.get_autocallable_note(
        **STOCK, coupon_barrier=1e9, coupon_rate=0.1
    )
    assert np.isnan(note["Fair Coupon"])
    assert note["Value"] < 1


def test_the_note_tends_to_the_deterministic_path_at_a_low_volatility():
    # The forward rises 3% a year from 100, so the note is redeemed on the first date.
    stock = {**STOCK, "stock_price": 100.0, "volatility": 1e-6}
    note = structured_model.get_autocallable_note(**stock)
    assert note["Early Redemption Probability"] == pytest.approx(1)
    assert note["Expected Life"] == pytest.approx(0.25)
    assert note["Fair Coupon"] == pytest.approx((np.exp(0.01) - 1) * 4)

    # From 95 it takes 1.71 years, so the seventh quarterly date.
    note = structured_model.get_autocallable_note(**{**stock, "stock_price": 95.0})
    assert note["Expected Life"] == pytest.approx(1.75)


def test_invalid_inputs():
    for arguments, message in (
        ({"observations": 0}, "whole number"),
        ({"observations": 2.5}, "whole number"),
        ({"protection_barrier": 1.1}, "protection_barrier"),
        ({"autocall_barrier": [1.0]}, "one per observation date"),
        ({"monitoring": "daily"}, "monitoring must be one of"),
    ):
        with pytest.raises(InvalidArgumentError, match=message):
            structured_model.get_autocallable_schedule(**{**STOCK, **arguments})
    for arguments, message in (
        ({"volatility": 0.0}, "volatility"),
        ({"volatility": float("nan")}, "must be known"),
        ({"time_to_expiration": -1.0}, "time_to_expiration"),
        ({"coupon_barrier": -0.5}, "coupon_barrier"),
        ({"autocall_barrier": 0.0}, "autocall_barrier"),
        ({"issue_price": 0.0}, "issue_price"),
    ):
        with pytest.raises(ValueError, match=message):
            structured_model.get_autocallable_note(**{**STOCK, **arguments})


@pytest.mark.parametrize("barrier", [0.0, -1.0, float("nan"), [1.0, 0.0]])
def test_an_autocall_barrier_of_zero_or_below_is_an_error_in_the_call(barrier):
    with pytest.raises(InvalidArgumentError, match="autocall_barrier"):
        structured_model._get_autocall_barriers(barrier, 2)
