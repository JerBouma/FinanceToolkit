"""Exotics Model Tests"""

import numpy as np
import pytest

from financetoolkit.options.pricing import black_scholes_model, exotics_model


def test_barrier_option_once_the_barrier_is_breached():
    """A breached knock-out pays its rebate and a breached knock-in is a regular option."""
    from financetoolkit.options.pricing import black_scholes_model

    arguments = {
        "stock_price": 90,
        "strike_price": 100,
        "barrier": 95,
        "risk_free_rate": 0.05,
        "volatility": 0.2,
        "time_to_expiration": 1,
        "barrier_direction": "down",
    }

    assert (
        exotics_model.get_barrier_option(**arguments, knock_type="out", rebate=1) == 1
    )
    assert exotics_model.get_barrier_option(
        **arguments, knock_type="in"
    ) == pytest.approx(black_scholes_model.get_black_scholes(90, 100, 0.05, 0.2, 1))


def test_options_do_not_change_numpy_error_handling():
    """Ignoring division warnings inside a calculation does not leak into the caller."""
    import numpy as np

    before = np.geterr()
    exotics_model.get_barrier_option(100, 100, 95, 0.05, 0.2, 1)

    assert np.geterr() == before


def test_svi_fit_keeps_the_total_variance_non_negative():
    """Gatheral's a + b * sigma * sqrt(1 - rho^2) >= 0 holds, even for a smile touching zero."""
    import numpy as np

    from financetoolkit.options.volatility import svi_model

    log_moneyness = np.linspace(-0.4, 0.4, 15)
    smiles = [
        0.02 * np.abs(log_moneyness - 0.05),  # a V that touches zero total variance
        0.001 + 0.05 * log_moneyness**2 - 0.01 * log_moneyness,
        np.maximum(0.01 - 0.03 * log_moneyness, 1e-5),  # a steep one-sided skew
    ]

    for total_variance in smiles:
        parameters = svi_model.get_svi_parameters(log_moneyness, total_variance)
        minimum = parameters["a"] + parameters["b"] * parameters["sigma"] * np.sqrt(
            1 - parameters["rho"] ** 2
        )

        assert minimum >= -1e-12
        assert (
            svi_model.get_svi_total_variance(np.linspace(-3, 3, 601), **parameters)
            >= -1e-12
        ).all()


@pytest.mark.parametrize("days", [2, 10, 30, 365])
def test_svi_fit_finds_an_svi_curve_at_every_expiry(days):
    """The fit of an exact SVI curve gives that curve, also with little variance left."""
    from financetoolkit.options.volatility import svi_model

    time_to_expiration = days / 365
    # The strikes that are quoted and the smile both widen with the square root of time.
    width = np.sqrt(time_to_expiration)
    log_moneyness = np.linspace(-0.5, 0.4, 31) * width
    curve = {
        "a": 0.01 * time_to_expiration,
        "b": 0.06 * width,
        "rho": -0.4,
        "m": 0.02 * width,
        "sigma": 0.2 * width,
    }
    total_variance = svi_model.get_svi_total_variance(log_moneyness, **curve)

    fitted = svi_model.get_svi_total_variance(
        log_moneyness, **svi_model.get_svi_parameters(log_moneyness, total_variance)
    )

    np.testing.assert_allclose(
        np.sqrt(fitted / time_to_expiration),
        np.sqrt(total_variance / time_to_expiration),
        atol=1e-4,
    )


def test_svi_fit_implies_no_negative_probability():
    """
    A smile that is steep below the price and flat above it: the closest SVI curve bends so
    sharply below the lowest strike that the density there is negative.
    """
    from financetoolkit.options.volatility import risk_neutral_density_model, svi_model

    log_moneyness = np.linspace(-0.3, 0.33, 64)
    curve = {"a": 0.0019, "b": 0.2627, "rho": -0.999, "m": -0.3565, "sigma": 0.0692}
    total_variance = svi_model.get_svi_total_variance(log_moneyness, **curve)
    fitted = svi_model.get_svi_parameters(log_moneyness, total_variance)
    densities = [
        risk_neutral_density_model.get_risk_neutral_density(
            stock_price=100,
            forward_price=100,
            time_to_expiration=0.08,
            risk_free_rate=0.0,
            dividend_yield=0.0,
            svi_parameters=parameters,
        )
        for parameters in (curve, fitted)
    ]

    assert densities[0].min() < -1e-3
    assert densities[1].min() >= 0
    np.testing.assert_allclose(
        svi_model.get_svi_total_variance(log_moneyness, **fitted),
        total_variance,
        atol=0.15 * total_variance.mean(),
    )


def test_risk_neutral_density_recovers_the_lognormal_density():
    """
    A flat smile gives a lognormal density. The three-point second difference is accurate
    at every grid point, the second and penultimate included.
    """
    import numpy as np
    from scipy.stats import lognorm

    from financetoolkit.options.volatility import risk_neutral_density_model

    stock_price, risk_free_rate, dividend_yield, time, volatility = (
        100.0,
        0.04,
        0.01,
        0.5,
        0.25,
    )
    forward = stock_price * np.exp((risk_free_rate - dividend_yield) * time)
    flat_smile = {
        "a": volatility**2 * time,
        "b": 1e-12,
        "rho": 0.0,
        "m": 0.0,
        "sigma": 0.1,
    }

    for number_of_strikes in (50, 200):
        density = risk_neutral_density_model.get_risk_neutral_density(
            stock_price,
            forward,
            time,
            risk_free_rate,
            dividend_yield,
            flat_smile,
            0.5,
            number_of_strikes,
        )
        expected = lognorm.pdf(
            density.index,
            s=volatility * np.sqrt(time),
            scale=forward * np.exp(-0.5 * volatility**2 * time),
        )

        assert len(density) == number_of_strikes - 2
        np.testing.assert_allclose(
            density.to_numpy(), expected, rtol=0.01, atol=0.005 * expected.max()
        )

        if number_of_strikes == 200:  # noqa: PLR2004
            # The points next to the edges carried a bias of about 20% with a 2h stencil.
            relative_error = density.to_numpy() / expected - 1
            assert abs(relative_error[0]) < 0.01  # noqa: PLR2004
            assert abs(relative_error[-1]) < 0.01  # noqa: PLR2004


def test_barrier_option_requires_a_positive_volatility():
    with pytest.raises(ValueError, match="volatility must be positive"):
        exotics_model.get_barrier_option(
            stock_price=100,
            strike_price=100,
            barrier=120,
            risk_free_rate=0.05,
            volatility=0,
            time_to_expiration=1,
            barrier_direction="up",
        )


@pytest.mark.parametrize(
    ("direction", "barrier", "strike", "rate", "dividend", "put", "out", "in_rebate"),
    [
        ("up", 105.1, 105.0, 0.05, 0.0, False, 0.0061271527188795, 1.44810287005984),
        ("down", 95.1, 95.2, 0.0, 0.05, True, 0.0074066642824618, 1.71508284629830),
    ],
)
def test_barrier_option_at_low_volatility(
    direction, barrier, strike, rate, dividend, put, out, in_rebate
):
    """The image powers overflow even though the option prices are small.

    Reference values integrate the payoff against the terminal log-price density
    with the Brownian bridge crossing probability, in 48-digit arithmetic.
    """
    inputs = {
        "stock_price": 100.0,
        "strike_price": strike,
        "barrier": barrier,
        "risk_free_rate": rate,
        "volatility": 0.0025,
        "time_to_expiration": 1.0,
        "dividend_yield": dividend,
        "put_option": put,
        "barrier_direction": direction,
    }
    assert exotics_model.get_barrier_option(**inputs) == pytest.approx(out, abs=1e-10)
    assert exotics_model.get_barrier_option(
        **inputs, knock_type="in", rebate=3.0
    ) == pytest.approx(in_rebate, abs=1e-10)


def test_barrier_option_when_only_the_normal_tail_underflows():
    # Neither power overflows here. Dropping the tail overprices the knock-out
    # and underprices the knock-in by the same amount, preserving their sum.
    args = (1.0, 1.0, 1.0452, 0.05, 0.0025, 1.0)
    assert exotics_model.get_barrier_option(
        *args, barrier_direction="up"
    ) == pytest.approx(0.00040279482020245, abs=1e-12)
    assert exotics_model.get_barrier_option(
        *args, barrier_direction="up", knock_type="in"
    ) == pytest.approx(0.04836778067908354, abs=1e-12)


def test_barrier_option_grid_at_low_volatility():
    with np.errstate(over="raise"):
        prices = exotics_model.get_barrier_option(
            100.0,
            np.array([100.0, 105.0, 140.0, 100.0]),
            np.array([105.1, 105.1, 105.1, 95.0]),
            0.05,
            0.0025,
            1.0,
            dividend_yield=np.array([0.0, 0.0, 0.0, 0.10]),
            barrier_direction="up",
        )
    # The last two calls cannot pay off: one must hit the barrier to finish
    # in the money, and the other has already hit it.
    np.testing.assert_allclose(
        prices, [2.09320897478004, 0.00612715271888, 0.0, 0.0], rtol=0, atol=1e-10
    )


def test_barrier_option_with_a_negative_risk_free_rate():
    """The root in the rebate of a knock-out option is then that of a negative number, which
    made the price NaN, also without a rebate. The rebates are the integral of the discounted
    density of the time at which the barrier is reached, in 40-digit arithmetic."""
    for (
        barrier,
        direction,
        risk_free_rate,
        dividend_yield,
        volatility,
        time,
        rebate,
    ) in (
        (95.0, "down", -0.0075, -0.005, 0.07, 1.0, 4.894092130051181),
        (105.0, "up", -0.0075, -0.005, 0.07, 1.0, 4.633917404640914),
        (110.0, "up", -0.02, -0.02, 0.10, 2.0, 4.843324218433483),
        (80.0, "down", -0.02, -0.02, 0.10, 10.0, 5.813054143680185),
    ):
        for put_option in (False, True):
            inputs = {
                "stock_price": 100.0,
                "strike_price": 100.0,
                "barrier": barrier,
                "risk_free_rate": risk_free_rate,
                "volatility": volatility,
                "time_to_expiration": time,
                "dividend_yield": dividend_yield,
                "put_option": put_option,
                "barrier_direction": direction,
            }
            knock_out = exotics_model.get_barrier_option(**inputs)
            knock_in = exotics_model.get_barrier_option(**inputs, knock_type="in")
            vanilla = black_scholes_model.get_black_scholes(
                100.0,
                100.0,
                risk_free_rate,
                volatility,
                time,
                dividend_yield,
                put_option,
            )

            assert knock_out + knock_in == pytest.approx(vanilla, abs=1e-10)
            assert exotics_model.get_barrier_option(
                **inputs, rebate=10.0
            ) - knock_out == pytest.approx(rebate, abs=1e-10)


def test_barrier_option_on_a_grid_with_negative_and_positive_rates():
    inputs = {
        "stock_price": 100.0,
        "strike_price": 90.0,
        "barrier": 80.0,
        "volatility": 0.1,
        "dividend_yield": -0.01,
        "rebate": 3.0,
    }
    rates, times = np.meshgrid([-0.02, 0.0, 0.03], [0.0, 0.5, 5.0])
    grid = exotics_model.get_barrier_option(
        **inputs, risk_free_rate=rates, time_to_expiration=times
    )
    single = [
        exotics_model.get_barrier_option(
            **inputs, risk_free_rate=rate, time_to_expiration=time
        )
        for rate, time in zip(rates.ravel(), times.ravel())
    ]

    assert np.isfinite(grid).all()
    np.testing.assert_allclose(grid.ravel(), single, rtol=1e-12)
    np.testing.assert_allclose(grid[0], 10.0)


@pytest.mark.parametrize(
    ("volatility", "time_to_expiration"), [(0.0, 1.0), (0.2, 0.0), (0.0, 0.0)]
)
def test_an_asian_option_without_uncertainty_is_worth_its_discounted_payoff(
    volatility, time_to_expiration
):
    strikes = np.array([90.0, 100.0, 110.0])
    average = 100 * np.exp(0.5 * 0.03 * time_to_expiration)
    discount = np.exp(-0.03 * time_to_expiration)

    for put_option, sign in ((False, 1), (True, -1)):
        np.testing.assert_allclose(
            exotics_model.get_asian_option(
                100.0,
                strikes,
                0.03,
                volatility,
                time_to_expiration,
                put_option=put_option,
            ),
            discount * np.maximum(sign * (average - strikes), 0),
            atol=1e-12,
        )
