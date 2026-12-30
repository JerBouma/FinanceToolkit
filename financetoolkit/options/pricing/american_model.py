"""American Option Model"""

__docformat__ = "google"

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import ndtr

from financetoolkit.options.helpers import (
    validate_numeric_inputs,
    validate_time_to_expiration,
)
from financetoolkit.options.pricing.black_scholes_model import (
    MAXIMUM_IMPLIED_VOLATILITY,
    _dividends_before_expiration,
    _has_two_exercise_boundaries,
    _two_boundary_put,
    get_black_scholes,
)
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

# The lowest volatility the American implied volatility is searched from. Below it the
# quadratic approximations raise the exponent λ to powers that no longer fit a float, and
# a listed option is not quoted at such a volatility.
MINIMUM_AMERICAN_IMPLIED_VOLATILITY = 1e-3

# The Gauss-Legendre points of the early exercise premium integral of QD+, on the square
# root of the time from now, where the integrand is smooth.
_QD_PLUS_POINTS = 64
_QD_PLUS_NODES, _QD_PLUS_WEIGHTS = np.polynomial.legendre.leggauss(_QD_PLUS_POINTS)

# The QD+ exercise boundary is solved on the logarithm of boundary / strike over an interval
# of 60 natural log units: 12 halvings narrow it to 0.015, after which at most 50 steps of the
# Illinois method take it to 1e-13.
_BOUNDARY_BISECTIONS = 12
_BOUNDARY_ITERATIONS = 50
_BOUNDARY_TOLERANCE = 1e-13

# The QD fixed point boundary is held at 25 Chebyshev-Lobatto nodes in √τ and the iteration
# stops once the boundary changes less than 1e-12 relative (about 15 iterations).
# Its integrals use the tanh-sinh rule of Takahasi and Mori (1974) with a step of 1/12 (77
# points): near expiration the boundary moves like √(τ * ln τ), which Gauss-Legendre points
# converge on slowly (64 of them are 3e-6 off) and the tanh-sinh points, crowded at both ends,
# within about 1e-9.
_QD_FIXED_POINT_NODES = 24
_TANH_SINH_STEP = 1 / 12
_TANH_SINH_GRID = _TANH_SINH_STEP * np.arange(-38, 39)
_QD_FIXED_POINT_ROOTS = np.tanh(0.5 * np.pi * np.sinh(_TANH_SINH_GRID))
_QD_FIXED_POINT_WEIGHTS = (
    _TANH_SINH_STEP
    * 0.5
    * np.pi
    * np.cosh(_TANH_SINH_GRID)
    / np.cosh(0.5 * np.pi * np.sinh(_TANH_SINH_GRID)) ** 2
)
# FP-B gains a constant factor per iteration, as little as a fifth close to a risk-free rate
# of zero, so it needs more iterations than FP-A to reach the same tolerance.
_QD_FIXED_POINT_ITERATIONS = {"FP-A": 100, "FP-B": 1000}
_QD_FIXED_POINT_TOLERANCE = 1e-12

# The exercise dates of the coarser of the two prices that an American option with cash
# dividends is extrapolated from.
CASH_DIVIDEND_STEPS = 64


def _european_and_derivatives(
    stock_price,
    strike_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    time_to_expiration,
    sign: int,
):
    """
    Helper function that returns the generalized Black-Scholes price of a European option
    together with N(φ * d1) and the derivative of the price to the time to expiration, the
    three terms the quadratic approximations need at a candidate exercise boundary. The formula is as
    follows:

    - V = phi * (S * exp(-q * T) * N(phi * d_1) - K * exp(-r * T) * N(phi * d_2))
    - V_T = S * exp(-q * T) * n(d_1) * sigma / (2 * sqrt(T)) - phi * q * S * exp(-q * T) * N(phi * d_1) +
      phi * r * K * exp(-r * T) * N(phi * d_2)

    Where $$V_T$$ is the derivative of V to T, n the standard normal density, N the cumulative standard normal
    distribution and φ = 1 for a call and -1 for a put.

    Args:
        stock_price (float | np.ndarray): The stock price(s).
        strike_price (float): The strike price.
        risk_free_rate (float): The continuously compounded risk-free rate.
        dividend_yield (float): The continuous dividend yield.
        volatility (float): The volatility.
        time_to_expiration (float | np.ndarray): The time(s) to expiration in years.
        sign (int): φ, 1 for a call and -1 for a put.

    Returns:
        tuple: The European price, N(φ * d1) and ∂V/∂T.
    """
    root_time = np.sqrt(time_to_expiration)
    d1 = (
        np.log(stock_price / strike_price)
        + (risk_free_rate - dividend_yield + 0.5 * volatility**2) * time_to_expiration
    ) / (volatility * root_time)
    d2 = d1 - volatility * root_time

    stock_discount = stock_price * np.exp(-dividend_yield * time_to_expiration)
    strike_discount = strike_price * np.exp(-risk_free_rate * time_to_expiration)
    probability_d1 = ndtr(sign * d1)
    probability_d2 = ndtr(sign * d2)

    value = sign * (stock_discount * probability_d1 - strike_discount * probability_d2)
    time_derivative = (
        # n(d1), the standard normal density, written out as it is evaluated on scalars.
        stock_discount
        * np.exp(-0.5 * d1**2)
        / np.sqrt(2 * np.pi)
        * volatility
        / (2 * root_time)
        - sign * dividend_yield * stock_discount * probability_d1
        + sign * risk_free_rate * strike_discount * probability_d2
    )

    return value, probability_d1, time_derivative


def _early_exercise_is_optimal(
    risk_free_rate: float, dividend_yield: float, put_option: bool
) -> bool:
    """
    Whether exercising before expiration can be optimal with a single exercise boundary: for
    a call when the dividend yield is positive, for a put when the risk-free rate is. A put
    at r ≤ 0 with q < r and a call at q ≤ 0 with r < q have two boundaries instead (see
    _has_two_exercise_boundaries); otherwise the American option is worth its European
    value (floored at the exercise value).
    """
    if put_option:
        return risk_free_rate > 0
    return dividend_yield > 0


def _quadratic_exponent(
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    time_to_expiration: float,
    sign: int,
) -> tuple[float, float, float, float]:
    """
    Helper function with the exponent λ of the quadratic approximation of Barone-Adesi and
    Whaley (1987), as written by Ju and Zhong (1999), and its derivative λ_h to h. The formula is as
    follows:

    - alpha = 2 * r / sigma^2
    - beta = 2 * (r - q) / sigma^2
    - h = 1 - exp(-r * T)
    - lambda = (-(beta - 1) + phi * sqrt((beta - 1)^2 + 4 * alpha / h)) / 2
    - lambda_h = -phi * alpha / (h^2 * sqrt((beta - 1)^2 + 4 * alpha / h))

    Returns:
        tuple[float, float, float, float]: λ, λ', α and β.
    """
    alpha = 2 * risk_free_rate / volatility**2
    beta = 2 * (risk_free_rate - dividend_yield) / volatility**2
    h = -np.expm1(-risk_free_rate * time_to_expiration)
    root = np.sqrt((beta - 1) ** 2 + 4 * alpha / h)
    exponent = (-(beta - 1) + sign * root) / 2
    exponent_derivative = -sign * alpha / (h**2 * root)

    return exponent, exponent_derivative, alpha, beta


def _quadratic_critical_price(
    strike_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    time_to_expiration: float,
    sign: int,
    exponent: float,
) -> float:
    """
    Helper function that solves the critical stock price S* of Barone-Adesi and Whaley
    (1987), at which the approximation meets the exercise value with the same slope. The formula is as
    follows:

    - phi * (S_star - K) = V_E(S_star) + phi * (1 - exp(-q * T) * N(phi * d_1(S_star))) * S_star / lambda

    The root lies above the strike for a call and below it for a put, and is found with
    Brent's method on that side of the strike, the bracket of a call widened until the
    equation changes sign.

    Returns:
        float: The critical stock price S*.
    """

    def objective(price: float) -> float:
        value, probability_d1, _ = _european_and_derivatives(
            price,
            strike_price,
            risk_free_rate,
            dividend_yield,
            volatility,
            time_to_expiration,
            sign,
        )
        return float(
            sign * (price - strike_price)
            - value
            - sign
            * (1 - np.exp(-dividend_yield * time_to_expiration) * probability_d1)
            * price
            / exponent
        )

    if sign == -1:
        return brentq(
            objective,
            strike_price * 1e-12,
            strike_price,
            xtol=1e-12 * strike_price,
            maxiter=500,
        )

    upper = 2 * strike_price
    while objective(upper) < 0:
        upper *= 2

    return brentq(
        objective, strike_price, upper, xtol=1e-12 * strike_price, maxiter=500
    )


@lru_cache(maxsize=4096)
def _unit_critical_price(
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    time_to_expiration: float,
    sign: int,
) -> float:
    """
    Helper function with the critical stock price of _quadratic_critical_price for a strike
    of 1. The approximation is homogeneous of degree one in the stock and strike price, so
    the critical price of a strike K is K times this one, to the tolerance of the search.
    """
    return _quadratic_critical_price(
        1.0,
        risk_free_rate,
        dividend_yield,
        volatility,
        time_to_expiration,
        sign,
        _quadratic_exponent(
            risk_free_rate, dividend_yield, volatility, time_to_expiration, sign
        )[0],
    )


def _validate(
    stock_price,
    strike_price,
    risk_free_rate,
    volatility,
    time_to_expiration,
    dividend_yield,
    arrays: bool = False,
) -> None:
    """
    Rejects inputs that are not numbers, a stock or strike price that is not positive (the
    approximations divide by both, and the put-call symmetry swaps them) and a volatility
    that is not positive. With arrays=True the inputs may be arrays, for the methods that
    price a grid of strikes and expirations at once.
    """
    validate_numeric_inputs(
        arrays=arrays,
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    if np.any(np.asarray(stock_price) <= 0) or np.any(np.asarray(strike_price) <= 0):
        raise ValueError(
            "The stock price and the strike price must be positive, received "
            f"{stock_price!r} and {strike_price!r}."
        )
    # The approximations divide by the variance, which a constant price does not have.
    if np.any(np.asarray(volatility) <= 0):
        raise ValueError(f"volatility must be positive, received {volatility!r}.")


def _quadratic_approximation(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float,
    put_option: bool,
    ju_zhong: bool,
) -> float:
    """
    Helper function with the Barone-Adesi-Whaley price and, with `ju_zhong`, the correction of
    Ju and Zhong (1999), as they share the exponent and the critical stock price.
    """
    if np.ndim(strike_price) or np.ndim(time_to_expiration):
        return _quadratic_approximation_grid(
            stock_price,
            np.asarray(strike_price, dtype=float),
            risk_free_rate,
            volatility,
            np.asarray(time_to_expiration, dtype=float),
            dividend_yield,
            put_option,
            ju_zhong,
        )

    sign = -1 if put_option else 1
    exercise_value = max(sign * (stock_price - strike_price), 0.0)

    if time_to_expiration <= 0:
        return exercise_value

    european_value = float(
        get_black_scholes(
            stock_price=stock_price,
            strike_price=strike_price,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            time_to_expiration=time_to_expiration,
            dividend_yield=dividend_yield,
            put_option=put_option,
        )
    )

    if _has_two_exercise_boundaries(risk_free_rate, dividend_yield, put_option):
        return max(
            (
                _two_boundary_put(
                    stock_price,
                    strike_price,
                    risk_free_rate,
                    volatility,
                    time_to_expiration,
                    dividend_yield,
                )
                if put_option
                else _two_boundary_put(
                    strike_price,
                    stock_price,
                    dividend_yield,
                    volatility,
                    time_to_expiration,
                    risk_free_rate,
                )
            ),
            european_value,
        )

    if not _early_exercise_is_optimal(risk_free_rate, dividend_yield, put_option):
        return max(european_value, exercise_value)

    if risk_free_rate <= 0:
        # A call on a stock with a dividend yield above a non-positive rate: the exponent
        # divides by h = 1 - e^(-rT), so the call is priced as the put it equals under the
        # put-call symmetry of McDonald and Schroder (1998), with S and K and r and q
        # swapped, which has a positive rate, and floored at the European call like every
        # other case.  # noqa: E501
        return max(
            european_value,
            _quadratic_approximation(
                stock_price=strike_price,
                strike_price=stock_price,
                risk_free_rate=dividend_yield,
                volatility=volatility,
                time_to_expiration=time_to_expiration,
                dividend_yield=risk_free_rate,
                put_option=True,
                ju_zhong=ju_zhong,
            ),
        )

    exponent, exponent_derivative, alpha, beta = _quadratic_exponent(
        risk_free_rate, dividend_yield, volatility, time_to_expiration, sign
    )
    # The critical price is homogeneous of degree one in the strike, so a grid of strikes
    # with the same expiration solves it once, for a strike of 1.
    critical_price = strike_price * _unit_critical_price(
        float(risk_free_rate),
        float(dividend_yield),
        float(volatility),
        float(time_to_expiration),
        sign,
    )

    if sign * (stock_price - critical_price) >= 0:
        # Beyond the critical price the option is exercised right away.
        return exercise_value

    critical_value, critical_probability, critical_time_derivative = (
        _european_and_derivatives(
            critical_price,
            strike_price,
            risk_free_rate,
            dividend_yield,
            volatility,
            time_to_expiration,
            sign,
        )
    )

    if not ju_zhong:
        # A = φ * (1 - e^(-qT) * N(φ * d1(S*))) * S* / λ, the early exercise premium at S*.
        premium = (
            sign
            * (1 - np.exp(-dividend_yield * time_to_expiration) * critical_probability)
            * critical_price
            / exponent
        )
        return float(
            max(
                european_value + premium * (stock_price / critical_price) ** exponent,
                exercise_value,
            )
        )

    h = -np.expm1(-risk_free_rate * time_to_expiration)
    # The early exercise premium at S*, hA = φ * (S* - K) - V_E(S*).
    premium = sign * (critical_price - strike_price) - critical_value
    # ∂V_E/∂h = ∂V_E/∂T / (dh/dT), with dh/dT = r * e^(-rT) = r * (1 - h).
    european_h_derivative = critical_time_derivative / (risk_free_rate * (1 - h))
    denominator = 2 * exponent + beta - 1

    b_term = (1 - h) * alpha * exponent_derivative / (2 * denominator)
    c_term = (
        -(1 - h)
        * alpha
        / denominator
        * (european_h_derivative / premium + 1 / h + exponent_derivative / denominator)
    )
    log_ratio = np.log(stock_price / critical_price)
    chi = b_term * log_ratio**2 + c_term * log_ratio

    return float(
        max(
            european_value
            + premium * (stock_price / critical_price) ** exponent / (1 - chi),
            exercise_value,
        )
    )


@np.errstate(divide="ignore", invalid="ignore", over="ignore")
def _quadratic_approximation_grid(
    stock_price: float,
    strike_price: np.ndarray,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: np.ndarray,
    dividend_yield: float,
    put_option: bool,
    ju_zhong: bool,
) -> np.ndarray:
    """
    _quadratic_approximation on a grid of strikes and expirations at once, with the same
    formulas element by element. The cases that depend on the rates alone (two exercise
    boundaries, or early exercise with a non-positive rate) are evaluated per option, and
    the critical price is solved once per expiration, for a strike of 1.
    """
    strike_price, time_to_expiration = np.broadcast_arrays(
        strike_price, time_to_expiration
    )
    early = _early_exercise_is_optimal(risk_free_rate, dividend_yield, put_option)
    if _has_two_exercise_boundaries(risk_free_rate, dividend_yield, put_option) or (
        early and risk_free_rate <= 0
    ):
        return np.vectorize(_quadratic_approximation, otypes=[float])(
            stock_price,
            strike_price,
            risk_free_rate,
            volatility,
            time_to_expiration,
            dividend_yield,
            put_option,
            ju_zhong,
        )

    sign = -1 if put_option else 1
    exercise_value = np.maximum(sign * (stock_price - strike_price), 0.0)
    # The options at expiration are worth their exercise value: they are priced a year out
    # and replaced at the end.
    expired = time_to_expiration <= 0
    time = np.where(expired, 1.0, time_to_expiration)
    european_value = get_black_scholes(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time,
        dividend_yield=dividend_yield,
        put_option=put_option,
    )
    if not early:
        return np.where(
            expired, exercise_value, np.maximum(european_value, exercise_value)
        )

    exponent, exponent_derivative, alpha, beta = _quadratic_exponent(
        risk_free_rate, dividend_yield, volatility, time, sign
    )
    times, positions = np.unique(time, return_inverse=True)
    critical_price = strike_price * np.array(
        [
            _unit_critical_price(
                float(risk_free_rate),
                float(dividend_yield),
                float(volatility),
                float(unique_time),
                sign,
            )
            for unique_time in times
        ]
    )[positions].reshape(time.shape)
    critical_value, critical_probability, critical_time_derivative = (
        _european_and_derivatives(
            critical_price,
            strike_price,
            risk_free_rate,
            dividend_yield,
            volatility,
            time,
            sign,
        )
    )
    if ju_zhong:
        h = -np.expm1(-risk_free_rate * time)
        premium = sign * (critical_price - strike_price) - critical_value
        european_h_derivative = critical_time_derivative / (risk_free_rate * (1 - h))
        denominator = 2 * exponent + beta - 1
        b_term = (1 - h) * alpha * exponent_derivative / (2 * denominator)
        c_term = (
            -(1 - h)
            * alpha
            / denominator
            * (
                european_h_derivative / premium
                + 1 / h
                + exponent_derivative / denominator
            )
        )
        log_ratio = np.log(stock_price / critical_price)
        chi = b_term * log_ratio**2 + c_term * log_ratio
        value = european_value + premium * (
            stock_price / critical_price
        ) ** exponent / (1 - chi)
    else:
        premium = (
            sign
            * (1 - np.exp(-dividend_yield * time) * critical_probability)
            * critical_price
            / exponent
        )
        value = european_value + premium * (stock_price / critical_price) ** exponent

    # Beyond the critical price the option is exercised right away.
    exercised = expired | (sign * (stock_price - critical_price) >= 0)
    return np.where(exercised, exercise_value, np.maximum(value, exercise_value))


def get_barone_adesi_whaley(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the price of an American option, which may be exercised at any time up to
    expiration, with the quadratic approximation of Barone-Adesi and Whaley (1987).

    The early exercise premium satisfies the Black-Scholes partial differential equation, as
    the European price does. Barone-Adesi and Whaley write the premium as $$h(T) * f(S, h)$$ with
    h = 1 - e^(-rT) and drop the term with ∂f/∂h, which turns the equation into an ordinary
    one that is solved by a power of S. The power is matched to the exercise value at the
    critical stock price S*, found numerically. With φ = 1 for a call and -1 for a put, the formula is as
    follows:

    - alpha = 2 * r / sigma^2
    - beta = 2 * (r - q) / sigma^2
    - h = 1 - exp(-r * T)
    - lambda = (-(beta - 1) + phi * sqrt((beta - 1)^2 + 4 * alpha / h)) / 2
    - phi * (S_star - K) = V_E(S_star) + phi * (1 - exp(-q * T) * N(phi * d_1(S_star))) * S_star / lambda
    - A = phi * (1 - exp(-q * T) * N(phi * d_1(S_star))) * S_star / lambda
    - V = V_E(S) + A * (S / S_star)^lambda if phi * (S_star - S) > 0
    - V = phi * (S - K) if phi * (S_star - S) <= 0

    Where $$V_E$$ is the generalized Black-Scholes price of the European option with the same
    inputs, $$d_1(S_star)$$ its $$d_1$$ at the stock price $$S_star$$ and $$S_star$$ the critical stock price that solves
    the fifth line.

    A call on a stock without dividends (q ≤ 0 with r ≥ q) is never exercised early, and
    neither is a put at a non-positive rate with q ≥ r; these are worth their European
    price, floored at the exercise value. A call at a non-positive rate with a positive
    dividend yield is priced as the put it equals under the put-call symmetry of McDonald
    and Schroder (1998). A put at r ≤ 0 with q < r (and a call at q ≤ 0 with r < q) is
    exercised between two boundaries (Battauz, De Donno and Sbuelz, 2015), which the
    approximation does not describe: it is priced on a binomial tree instead, averaged over
    1,000 and 1,001 steps (within about 1e-3 of the exact value).

    Referenced against:
    - QuantLib, BaroneAdesiWhaleyApproximationEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_barone_adesi_whaley_approximation_engine.html

    Shares similar logic:
    - FinancePy, baw_value: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/black_scholes_analytic.py#L682

    Args:
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float): The time to expiration of the option, in years.
            At zero the option is worth its exercise value.
        dividend_yield (float): The continuous dividend yield of the stock. Defaults to 0.
        put_option (bool): Whether the option is a put option or not. Defaults to False.

    Returns:
        float: The Barone-Adesi-Whaley approximation of the American option value.

    Raises:
        TypeError: if any of the numeric inputs is not a float or int.
        ValueError: if the stock price, strike price or volatility is not positive.

    Notes:
        Reference: Barone-Adesi, G., & Whaley, R. E. (1987). "Efficient Analytic
        Approximation of American Option Values." The Journal of Finance, 42(2), 301-320.
        For S = K = 100, r = 5%, q = 3%, σ = 25% and T = 1 the put is 8.9030, where the
        exact American value is 8.8827.

        The quadratic approximation overprices long-dated options, as its exercise premium
        is fitted near expiration: for S = K = 100, r = 5%, q = 3%, σ = 30% and T = 30 the
        call is 47.933 against 43.169 for QuantLib's FdBlackScholesVanillaEngine (QuantLib's
        BaroneAdesiWhaleyApproximationEngine gives the same 47.933). `get_qd_plus` and
        `get_qd_fixed_point` price long maturities accurately (43.165 and 43.173).
    """
    _validate(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        dividend_yield,
        arrays=True,
    )

    return _quadratic_approximation(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
        put_option=put_option,
        ju_zhong=False,
    )


def get_ju_zhong(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the price of an American option, which may be exercised at any time up to
    expiration, with the approximation of Ju and Zhong (1999).

    The approximation corrects the Barone-Adesi-Whaley approximation for the term it drops.

    Barone-Adesi and Whaley (1987) leave the derivative of the early exercise premium to
    $$h = 1 - e^(-r * T)$$ out of the partial differential equation. Ju and Zhong keep it to first
    order, which divides the premium by $$1 - chi(S)$$, a quadratic in $$ln(S / S_star)$$, with $$S_star$$,
    $$lambda$$ and the premium $$A_h = h * A$$ at $$S_star$$ as in Barone-Adesi-Whaley. With $$phi$$ 1 for a
    call and -1 for a put, the formula is as follows:

    - alpha = 2 * r / sigma^2
    - beta = 2 * (r - q) / sigma^2
    - h = 1 - exp(-r * T)
    - lambda = (-(beta - 1) + phi * sqrt((beta - 1)^2 + 4 * alpha / h)) / 2
    - lambda_h = -phi * alpha / (h^2 * sqrt((beta - 1)^2 + 4 * alpha / h))
    - A_h = phi * (S_star - K) - V_E(S_star)
    - b = (1 - h) * alpha * lambda_h / (2 * (2 * lambda + beta - 1))
    - c = -(1 - h) * alpha / (2 * lambda + beta - 1) *
      (V_{E,h}(S_star) / A_h + 1 / h + lambda_h / (2 * lambda + beta - 1))
    - chi(S) = b * ln(S / S_star)^2 + c * ln(S / S_star)
    - V = V_E(S) + A_h * (S / S_star)^lambda / (1 - chi(S)) if phi * (S_star - S) > 0
    - V = phi * (S - K) if phi * (S_star - S) <= 0
    - V_{E,h} = V_{E,T} / (r * exp(-r * T))

    Where $$V_E$$ is the generalized Black-Scholes price of the European option, $$V_{E,T}$$ its derivative to T
    and $$V_{E,h}$$ its derivative to h at $$S_star$$.

    A call on a stock without dividends (q ≤ 0 with r ≥ q) is never exercised early, and
    neither is a put at a non-positive rate with q ≥ r; these are worth their European
    price, floored at the exercise value. A call at a non-positive rate with a positive
    dividend yield is priced as the put it equals under the put-call symmetry of McDonald
    and Schroder (1998). A put at r ≤ 0 with q < r (and a call at q ≤ 0 with r < q) is
    exercised between two boundaries (Battauz, De Donno and Sbuelz, 2015), which the
    approximation does not describe: it is priced on a binomial tree instead, averaged over
    1,000 and 1,001 steps (within about 1e-3 of the exact value).

    Referenced against:
    - QuantLib, JuQuadraticApproximationEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_ju_quadratic_approximation_engine.html

    Args:
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float): The time to expiration of the option, in years.
            At zero the option is worth its exercise value.
        dividend_yield (float): The continuous dividend yield of the stock. Defaults to 0.
        put_option (bool): Whether the option is a put option or not. Defaults to False.

    Returns:
        float: The Ju-Zhong approximation of the American option value.

    Raises:
        TypeError: if any of the numeric inputs is not a float or int.
        ValueError: if the stock price, strike price or volatility is not positive.

    Notes:
        Reference: Ju, N., & Zhong, R. (1999). "An Approximate Formula for Pricing
        American Options." The Journal of Derivatives, 7(2), 31-40. For S = K = 100,
        r = 5%, q = 3%, σ = 25% and T = 1 the put is 8.8573, where the exact American value
        is 8.8827.
    """
    _validate(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        dividend_yield,
        arrays=True,
    )

    return _quadratic_approximation(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
        put_option=put_option,
        ju_zhong=True,
    )


@np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore")
def _qd_plus_put_boundary(
    strike_price: float,
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    times: np.ndarray,
) -> np.ndarray:
    """
    Helper function with the early exercise boundary $$B(tau)$$ of an American put at the times
    to expiration $$tau$$, from the QD+ equation of Li (2010), solved for every $$tau$$ at once.

    The Ju-Zhong form of the premium, $$h * A * (S / B)^lambda / (1 - chi(S))$$, meets the exercise value
    $$K - S$$ with slope -1 at the boundary when the equation below holds. The formula is as follows:

    - (1 - exp(-q * tau) * N(-d_1(B))) * B + (lambda + c_0) * (K - B - p(B)) = 0

    With $$lambda$$, $$lambda'$$ and $$c_0 = c$$ of the Ju-Zhong approximation evaluated at B (so through
    $$h * A = K - B - p(B)$$ and the derivative of p to h at B). The boundary lies below
    $$K * min(1, r / q)$$, its value
    at expiration, and the root is found by bisection on $$ln(B / K)$$ below that limit.

    The times may be a matrix with a row per option (the quadrature times of an expiration),
    of which each row stops iterating once it has converged, so a row solved together with
    others gives the same boundary as solved on its own.

    Args:
        strike_price (float): The strike price.
        risk_free_rate (float): The positive continuously compounded risk-free rate.
        dividend_yield (float): The continuous dividend yield.
        volatility (float): The volatility.
        times (np.ndarray): The times to expiration τ, all positive, as a vector or a matrix
            of rows solved independently.

    Returns:
        np.ndarray: The boundary B(τ) at each time.
    """
    exponent, exponent_derivative, alpha, beta = _quadratic_exponent(
        risk_free_rate, dividend_yield, volatility, times, -1
    )
    h = -np.expm1(-risk_free_rate * times)
    denominator = 2 * exponent + beta - 1

    def objective(boundary: np.ndarray) -> np.ndarray:
        value, probability_d1, time_derivative = _european_and_derivatives(
            boundary,
            strike_price,
            risk_free_rate,
            dividend_yield,
            volatility,
            times,
            -1,
        )
        premium = strike_price - boundary - value
        european_h_derivative = time_derivative / (risk_free_rate * (1 - h))
        c_zero = (
            -(1 - h)
            * alpha
            / denominator
            * (
                european_h_derivative / premium
                + 1 / h
                + exponent_derivative / denominator
            )
        )
        return (1 - np.exp(-dividend_yield * times) * probability_d1) * boundary + (
            exponent + c_zero
        ) * premium

    limit = strike_price * (
        min(1.0, risk_free_rate / dividend_yield) if dividend_yield > 0 else 1.0
    )
    # Just below the limit the premium K - B - p(B) is positive and tends to zero, where the
    # objective is positive; far below it the objective is negative.
    upper = np.full_like(times, np.log(limit / strike_price) - 1e-12)
    lower = np.full_like(times, np.log(limit / strike_price) - 60.0)

    # Bisection narrows the bracket to where the objective is smooth, after which the
    # Illinois variant of the false position method (Dowell and Jarratt, 1971) converges
    # superlinearly while keeping the root bracketed.
    for _ in range(_BOUNDARY_BISECTIONS):
        middle = 0.5 * (lower + upper)
        positive = objective(strike_price * np.exp(middle)) > 0
        upper = np.where(positive, middle, upper)
        lower = np.where(positive, lower, middle)

    lower_value = objective(strike_price * np.exp(lower))
    upper_value = objective(strike_price * np.exp(upper))
    side = np.zeros_like(times)
    middle = np.zeros_like(times)
    # The rows still iterating; a converged row keeps its values.
    active = np.ones(times.shape[:-1] + (1,), dtype=bool)

    for _ in range(_BOUNDARY_ITERATIONS):
        step = (lower * upper_value - upper * lower_value) / (upper_value - lower_value)
        middle = np.where(
            active,
            np.where(np.isfinite(step), step, 0.5 * (lower + upper)),
            middle,
        )
        value = objective(strike_price * np.exp(middle))
        positive = value > 0

        # The end that stays put a second time has its value halved (Illinois).
        upper_value = np.where(
            active,
            np.where(
                positive, value, np.where(side == -1, upper_value / 2, upper_value)
            ),
            upper_value,
        )
        lower_value = np.where(
            active,
            np.where(
                positive, np.where(side == 1, lower_value / 2, lower_value), value
            ),
            lower_value,
        )
        upper = np.where(active & positive, middle, upper)
        lower = np.where(active & ~positive, middle, lower)
        side = np.where(active, np.where(positive, 1, -1), side)

        active = active & ~(
            np.all(upper - lower < _BOUNDARY_TOLERANCE, axis=-1, keepdims=True)
            | np.all(
                np.abs(value) < _BOUNDARY_TOLERANCE * strike_price,
                axis=-1,
                keepdims=True,
            )
        )
        if not active.any():
            break

    return strike_price * np.exp(middle)


@lru_cache(maxsize=4096)
def _qd_plus_unit_boundary(
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    time_to_expiration: float,
) -> np.ndarray:
    """
    Helper function with the QD+ boundary of a put with a strike of 1 at the quadrature
    times of _qd_plus_put and, last, today. The put is homogeneous of degree one in the
    stock and strike price, so the boundary of a strike K is K times this one: a grid of
    strikes with the same expiration solves it once (and a grid of calls, whose put-call
    symmetry swaps the stock and strike price, needs no scaling at all).
    """
    boundary = _qd_plus_unit_boundaries(
        risk_free_rate, dividend_yield, volatility, np.array([time_to_expiration])
    )[0]
    boundary.flags.writeable = False
    return boundary


def _qd_plus_unit_boundaries(
    risk_free_rate: float,
    dividend_yield: float,
    volatility: float,
    times_to_expiration: np.ndarray,
) -> np.ndarray:
    """
    Helper function with the unit-strike QD+ boundaries of _qd_plus_unit_boundary for every
    time to expiration at once, a row per expiration solved as on its own.
    """
    roots = 0.5 * np.sqrt(times_to_expiration)[:, None] * (_QD_PLUS_NODES + 1)

    return _qd_plus_put_boundary(
        1.0,
        risk_free_rate,
        dividend_yield,
        volatility,
        np.hstack(
            [times_to_expiration[:, None] - roots**2, times_to_expiration[:, None]]
        ),
    )


@np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore")
def _qd_plus_put(
    stock_price: np.ndarray,
    strike_price: np.ndarray,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: np.ndarray,
    dividend_yield: float,
    unit_boundary: np.ndarray,
) -> np.ndarray:
    """
    Helper function with the QD+ price of American puts with a positive risk-free rate:
    the European put plus the early exercise premium integrated over the QD+ boundary. The formula is as
    follows:

    - V = p(S) + Integral(0, T, r * K * exp(-r * t) * N(-d_2(t, S / B(T - t))) -
      q * S * exp(-q * t) * N(-d_1(t, S / B(T - t))))
    - d_1(t, x) = (ln(x) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
    - d_2(t, x) = d_1(t, x) - sigma * sqrt(t)

    Where Integral(0, T, f) is the integral of f over t from 0 to T. The integral
    is taken over u = √t with Gauss-Legendre quadrature, as the integrand changes fastest
    near $$t = 0$$. The stock prices, strike prices and times are arrays of one length, with a
    row of the unit-strike boundary (see _qd_plus_unit_boundary) per option.
    """
    roots = 0.5 * np.sqrt(time_to_expiration)[:, None] * (_QD_PLUS_NODES + 1)
    weights = 0.5 * np.sqrt(time_to_expiration)[:, None] * _QD_PLUS_WEIGHTS
    times_from_now = roots**2

    # The boundary at the quadrature times and, last, today's boundary B(T): at or below it
    # the put is exercised right away.
    boundary = strike_price[:, None] * unit_boundary
    exercised = stock_price <= boundary[:, -1]
    boundary = boundary[:, :-1]

    spread = volatility * roots
    d1 = (
        np.log(stock_price[:, None] / boundary)
        + (risk_free_rate - dividend_yield + 0.5 * volatility**2) * times_from_now
    ) / spread
    d2 = d1 - spread

    integrand = risk_free_rate * strike_price[:, None] * np.exp(
        -risk_free_rate * times_from_now
    ) * ndtr(-d2) - dividend_yield * stock_price[:, None] * np.exp(
        -dividend_yield * times_from_now
    ) * ndtr(
        -d1
    )
    # dt = 2u du.
    premium = np.sum(weights * integrand * 2 * roots, axis=1)

    # The European put with scipy's ndtr directly, as get_black_scholes adds checks that cost
    # more than the formula on a grid of QD+ prices.
    european_value = _european_and_derivatives(
        stock_price,
        strike_price,
        risk_free_rate,
        dividend_yield,
        volatility,
        time_to_expiration,
        -1,
    )[0]

    return np.where(
        exercised,
        strike_price - stock_price,
        np.maximum(european_value + premium, strike_price - stock_price),
    )


def get_qd_plus(
    stock_price: float | np.ndarray,
    strike_price: float | np.ndarray,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float | np.ndarray,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float | np.ndarray:
    """
    Calculate the price of an American option, which may be exercised at any time up to
    expiration, with the QD+ exercise boundary of Li (2010).

    The boundary is combined with the integral representation of the early exercise
    premium, as Andersen, Lake and Offengenden (2016) do.

    The American put is its European value plus the value of exercising early, an integral
    over the early exercise boundary B (Kim, 1990; Jacka, 1991; Carr, Jarrow and Myneni,
    1992). QD+ approximates the boundary at every time to expiration τ with the
    smooth-pasting condition of the Ju-Zhong form of the premium, which is more accurate
    than the quadratic approximations that value the premium in closed form. The formula is as follows:

    - alpha = 2 * r / sigma^2
    - beta = 2 * (r - q) / sigma^2
    - h(tau) = 1 - exp(-r * tau)
    - lambda = (-(beta - 1) - sqrt((beta - 1)^2 + 4 * alpha / h)) / 2
    - lambda_h = alpha / (h^2 * sqrt((beta - 1)^2 + 4 * alpha / h))
    - c_0 = -(1 - h) * alpha / (2 * lambda + beta - 1) *
      (p_h(B) / (K - B - p(B)) + 1 / h + lambda_h / (2 * lambda + beta - 1))
    - (1 - exp(-q * tau) * N(-d_1(tau, B / K))) * B + (lambda + c_0) * (K - B - p(tau, B)) = 0
    - P = p(S) + Integral(0, T, r * K * exp(-r * t) * N(-d_2(t, S / B(T - t))) -
      q * S * exp(-q * t) * N(-d_1(t, S / B(T - t)))) if S > B(T)
    - P = K - S if S <= B(T)
    - C(S, K, r, q) = P(K, S, q, r)
    - d_1(t, x) = (ln(x) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
    - d_2(t, x) = d_1(t, x) - sigma * sqrt(t)
    - p_h = p_tau / (r * exp(-r * tau))

    Where p is the European put, $$p_tau$$ and $$p_h$$ its derivatives to $$tau$$ and h, $$B(tau)$$ the boundary that
    solves the
    eighth line and Integral(0, T, f) the integral of f over t from 0 to T. The call follows from the put by
    the put-call symmetry of McDonald and Schroder (1998). The boundary is solved at each of the
    64 Gauss-Legendre points of the integral, taken over $$sqrt(t)$$, so it is not interpolated.

    A put at a non-positive rate with q ≥ r is never exercised early and a call without
    dividends (q ≤ 0 with r ≥ q) neither; these are worth their European price, floored at
    the exercise value. A put at r ≤ 0 with q < r (and a call at q ≤ 0 with r < q) is
    exercised between two boundaries (Battauz, De Donno and Sbuelz, 2015), which the single
    boundary of this method does not describe: it is priced on a binomial tree instead,
    averaged over 1,000 and 1,001 steps (within about 1e-3 of the exact value).

    The stock prices, strike prices and times to expiration may be arrays (a grid of strikes
    and expirations), which solve the boundary of every expiration at once and give the same
    values as one call per option.

    Referenced against:
    - QuantLib, QdPlusAmericanEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_qd_plus_american_engine.html

    Args:
        stock_price (float | np.ndarray): The current stock price.
        strike_price (float | np.ndarray): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float | np.ndarray): The time to expiration of the option, in
            years. At zero the option is worth its exercise value.
        dividend_yield (float): The continuous dividend yield of the stock. Defaults to 0.
        put_option (bool): Whether the option is a put option or not. Defaults to False.

    Returns:
        float | np.ndarray: The QD+ value of the American option, an array in the shape of
        the inputs when any of them is an array.

    Raises:
        TypeError: if any of the numeric inputs is not a float or int (or, for the stock
            price, strike price and time to expiration, an np.ndarray).
        ValueError: if the stock price, strike price or volatility is not positive.

    Notes:
        References: Li, M. (2010). "Analytical Approximations for the Critical Stock Prices
        of American Options: A Performance Comparison." Review of Derivatives Research,
        13(1), 75-99; Andersen, L., Lake, M., & Offengenden, D. (2016). "High-Performance
        American Option Pricing." Journal of Computational Finance, 20(1), 39-87; Kim, I. J.
        (1990). "The Analytic Valuation of American Options." The Review of Financial
        Studies, 3(4), 547-572.
        - Unlike QuantLib's QdPlusAmericanEngine, which interpolates the boundary between
          eight Chebyshev nodes and values a stock at or beyond the boundary with the
          integral as well, this function returns the exercise value there.
        - For S = K = 100, r = 5%, q = 3%, σ = 25% and T = 1 the put is 8.8886, where the
          exact American value is 8.8827; across typical inputs QD+ lies within 0.3% of the
          exact value.
    """
    _validate(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        dividend_yield,
        arrays=True,
    )
    validate_numeric_inputs(
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
    )

    if not put_option:
        # A call is the put with S and K and r and q swapped (McDonald and Schroder, 1998).
        return get_qd_plus(
            stock_price=strike_price,
            strike_price=stock_price,
            risk_free_rate=dividend_yield,
            volatility=volatility,
            time_to_expiration=time_to_expiration,
            dividend_yield=risk_free_rate,
            put_option=True,
        )

    stock_prices, strike_prices, times = np.broadcast_arrays(
        *(
            np.asarray(value, dtype=float)
            for value in (stock_price, strike_price, time_to_expiration)
        )
    )
    shape = times.shape
    stock_prices, strike_prices, times = (
        stock_prices.ravel(),
        strike_prices.ravel(),
        times.ravel(),
    )

    # At expiration the option is worth its exercise value.
    value = np.maximum(strike_prices - stock_prices, 0.0)
    alive = times > 0

    if alive.any():
        if _has_two_exercise_boundaries(
            risk_free_rate, dividend_yield, put_option=True
        ):
            value[alive] = [
                _two_boundary_put(
                    stock,
                    strike,
                    risk_free_rate,
                    volatility,
                    time,
                    dividend_yield,
                )
                for stock, strike, time in zip(
                    stock_prices[alive], strike_prices[alive], times[alive], strict=True
                )
            ]
        elif risk_free_rate <= 0:
            value[alive] = np.maximum(
                get_black_scholes(
                    stock_price=stock_prices[alive],
                    strike_price=strike_prices[alive],
                    risk_free_rate=risk_free_rate,
                    volatility=volatility,
                    time_to_expiration=times[alive],
                    dividend_yield=dividend_yield,
                    put_option=True,
                ),
                value[alive],
            )
        else:
            # The boundary of each distinct expiration once, for a strike of 1.
            unique_times, positions = np.unique(times[alive], return_inverse=True)
            unit_boundaries = (
                _qd_plus_unit_boundary(
                    float(risk_free_rate),
                    float(dividend_yield),
                    float(volatility),
                    float(unique_times[0]),
                )[None, :]
                if len(unique_times) == 1
                else _qd_plus_unit_boundaries(
                    float(risk_free_rate),
                    float(dividend_yield),
                    float(volatility),
                    unique_times,
                )
            )
            value[alive] = _qd_plus_put(
                stock_prices[alive],
                strike_prices[alive],
                risk_free_rate,
                volatility,
                times[alive],
                dividend_yield,
                unit_boundaries[positions],
            )

    value = value.reshape(shape)

    return value if value.ndim else float(value)


def _qd_fixed_point_interpolate(
    nodes: np.ndarray, values: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """
    Helper function with the polynomial through values at the Chebyshev-Lobatto nodes
    $$z_j = -cos(j * pi / n)$$, evaluated at points from -1 to 1 with the barycentric formula of the
    second kind (weights $$(-1)^j$$, halved at both ends), which is stable at every degree.
    """
    weights = (-1.0) ** np.arange(nodes.size)
    weights[[0, -1]] *= 0.5
    difference = points[..., None] - nodes
    on_node = difference == 0
    terms = weights / np.where(on_node, 1.0, difference)
    interpolated = (terms * values).sum(-1) / terms.sum(-1)
    # A point on a node takes that node's value, where the formula divides by zero.
    return np.where(on_node.any(-1), (on_node * values).sum(-1), interpolated)


@np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore")
def _qd_fixed_point_put(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float,
) -> float:
    """
    Helper function with the American put of a positive risk-free rate from the exercise
    boundary that solves the integral equation of Kim (1990) as a fixed point, the method
    of Andersen, Lake and Offengenden (2016).

    The boundary is held at the Chebyshev-Lobatto nodes of $$z = 2 * sqrt(tau / T) - 1$$ as
    $$H = ln(B / X)^2$$, with $$X = K * min(1, r / q)$$ its limit at expiration, and interpolated in
    between. Starting from the QD+ boundary, each iteration sets at every node the boundary of the
    equation the paper calls FP-A. The formula is as follows:

    - B(tau) = K * exp(-(r - q) * tau) * N_FP(tau, B) / D_FP(tau, B)
    - N_FP = n(d_Minus(tau, B / K)) / (sigma * sqrt(tau)) +
      r * Integral(0, tau, exp(r * u) * n(d_Minus(tau - u, B(tau) / B(u))) / (sigma * sqrt(tau - u)))
    - D_FP = n(d_Plus(tau, B / K)) / (sigma * sqrt(tau)) + N(d_Plus(tau, B / K)) +
      q * Integral(0, tau, exp(q * u) * (n(d_Plus(tau - u, B(tau) / B(u))) / (sigma * sqrt(tau - u)) +
      N(d_Plus(tau - u, B(tau) / B(u)))))
    - d_Plus(t, x) = (ln(x) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
    - d_Minus(t, x) = (ln(x) + (r - q - sigma^2 / 2) * t) / (sigma * sqrt(t))

    Where n is the standard normal density, N the cumulative standard normal distribution and
    Integral(0, tau, f) the integral of f over u from 0 to τ. When FP-A does not converge (it oscillates at
    a low volatility or a negative dividend yield), the iteration starts again from the QD+ boundary with
    FP-B, the same fixed point written with the normal distribution. The formula for FP-B is as follows:

    - N_FP = N(d_Minus(tau, B / K)) + r * Integral(0, tau, exp(r * u) * N(d_Minus(tau - u, B(tau) / B(u))))
    - D_FP = N(d_Plus(tau, B / K)) + q * Integral(0, tau, exp(q * u) * N(d_Plus(tau - u, B(tau) / B(u))))

    The integrals are taken over s = √(τ - u), which removes the 1 / √(τ - u), with the
    tanh-sinh rule, and the iteration stops once the boundary changes less than 1e-12
    relative between two iterations (at most 100 iterations of FP-A and 1,000 of FP-B). A boundary that
    converges with neither returns NaN.
    """
    limit = strike_price * (
        min(1.0, risk_free_rate / dividend_yield) if dividend_yield > 0 else 1.0
    )
    nodes = -np.cos(
        np.pi * np.arange(_QD_FIXED_POINT_NODES + 1) / _QD_FIXED_POINT_NODES
    )
    times = time_to_expiration * (1 + nodes[1:]) ** 2 / 4

    def boundary_at(log_distance: np.ndarray, time: np.ndarray) -> np.ndarray:
        # A time next to zero can round to just below it, where the square root has no value.
        squared = _qd_fixed_point_interpolate(
            nodes,
            log_distance,
            2 * np.sqrt(np.maximum(time, 0) / time_to_expiration) - 1,
        )
        return limit * np.exp(-np.sqrt(np.maximum(squared, 0)))

    def d_plus(time, ratio):
        return (
            np.log(ratio)
            + (risk_free_rate - dividend_yield + 0.5 * volatility**2) * time
        ) / (volatility * np.sqrt(time))

    def density(x):
        return np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

    starting_boundary = np.minimum(
        _qd_plus_put_boundary(
            strike_price, risk_free_rate, dividend_yield, volatility, times
        ),
        limit,
    )

    # u = τ - s², so du = 2s ds and the 1 / (σ√(τ - u)) = 1 / (σs) of FP-A cancels against it.
    roots = 0.5 * np.sqrt(times)[:, None] * (_QD_FIXED_POINT_ROOTS + 1)
    weights = 0.5 * np.sqrt(times)[:, None] * _QD_FIXED_POINT_WEIGHTS
    earlier_times = times[:, None] - roots**2
    root_times = np.sqrt(times)

    def iterate(equation: str) -> tuple[np.ndarray, bool]:
        boundary = starting_boundary
        for _ in range(_QD_FIXED_POINT_ITERATIONS[equation]):
            log_distance = np.append(0.0, np.log(boundary / limit) ** 2)
            earlier_boundary = boundary_at(log_distance, earlier_times)

            plus = d_plus(roots**2, boundary[:, None] / earlier_boundary)
            minus = plus - volatility * roots
            plus_today = d_plus(times, boundary / strike_price)
            minus_today = plus_today - volatility * root_times
            rate_weights = weights * np.exp(risk_free_rate * earlier_times)
            yield_weights = weights * np.exp(dividend_yield * earlier_times)

            if equation == "FP-A":
                numerator = density(minus_today) / (
                    volatility * root_times
                ) + risk_free_rate * np.sum(
                    rate_weights * 2 * density(minus) / volatility, axis=1
                )
                denominator = (
                    density(plus_today) / (volatility * root_times)
                    + ndtr(plus_today)
                    + dividend_yield
                    * np.sum(
                        yield_weights
                        * (2 * density(plus) / volatility + 2 * roots * ndtr(plus)),
                        axis=1,
                    )
                )
            else:
                numerator = ndtr(minus_today) + risk_free_rate * np.sum(
                    rate_weights * 2 * roots * ndtr(minus), axis=1
                )
                denominator = ndtr(plus_today) + dividend_yield * np.sum(
                    yield_weights * 2 * roots * ndtr(plus), axis=1
                )

            updated = np.minimum(
                strike_price
                * np.exp(-(risk_free_rate - dividend_yield) * times)
                * numerator
                / denominator,
                limit,
            )
            change = np.max(np.abs(updated / boundary - 1))
            boundary = updated

            if not np.all(np.isfinite(boundary) & (boundary > 0)):
                return boundary, False
            if change < _QD_FIXED_POINT_TOLERANCE:
                return boundary, True

        return boundary, False

    boundary, converged = iterate("FP-A")
    if not converged:
        # FP-A converges fastest, but it oscillates and diverges in some regimes (a low
        # volatility, a negative dividend yield). FP-B, the same fixed point, then converges.
        boundary, converged = iterate("FP-B")
    if not converged:
        return np.nan

    if stock_price <= boundary[-1]:
        return strike_price - stock_price

    log_distance = np.append(0.0, np.log(boundary / limit) ** 2)
    roots = 0.5 * np.sqrt(time_to_expiration) * (_QD_FIXED_POINT_ROOTS + 1)
    weights = 0.5 * np.sqrt(time_to_expiration) * _QD_FIXED_POINT_WEIGHTS
    times_from_now = roots**2
    plus = d_plus(
        times_from_now,
        stock_price / boundary_at(log_distance, time_to_expiration - times_from_now),
    )
    minus = plus - volatility * roots
    integrand = risk_free_rate * strike_price * np.exp(
        -risk_free_rate * times_from_now
    ) * ndtr(-minus) - dividend_yield * stock_price * np.exp(
        -dividend_yield * times_from_now
    ) * ndtr(
        -plus
    )
    # dt = 2u du, with the integral taken over u = √t.
    premium = float(np.sum(weights * integrand * 2 * roots))

    european_value = float(
        get_black_scholes(
            stock_price=stock_price,
            strike_price=strike_price,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            time_to_expiration=time_to_expiration,
            dividend_yield=dividend_yield,
            put_option=True,
        )
    )

    return max(european_value + premium, strike_price - stock_price)


def get_qd_fixed_point(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the price of an American option, which may be exercised at any time up to
    expiration, by solving its early exercise boundary as the fixed point of an integral
    equation (Andersen, Lake and Offengenden, 2016).

    Unlike the approximations (QD+, Barone-Adesi-Whaley, Ju-Zhong), this converges to the
    exact American value, within about 1e-6 of it and 1e-8 for most inputs.

    The American put is its European value plus the value of exercising early, an integral
    over the early exercise boundary B (Kim, 1990; Jacka, 1991; Carr, Jarrow and Myneni,
    1992). At the boundary the put is worth its exercise value $$K - B$$, which gives an
    integral equation in B that Andersen, Lake and Offengenden rewrite as a fixed point
    (their FP-A equation). The formula is as follows:

    - B(tau) = K * exp(-(r - q) * tau) * N_FP(tau, B) / D_FP(tau, B)
    - N_FP(tau, B) = n(d_Minus(tau, B(tau) / K)) / (sigma * sqrt(tau)) +
      r * Integral(0, tau, exp(r * u) * n(d_Minus(tau - u, B(tau) / B(u))) / (sigma * sqrt(tau - u)))
    - D_FP(tau, B) = n(d_Plus(tau, B(tau) / K)) / (sigma * sqrt(tau)) + N(d_Plus(tau, B(tau) / K)) +
      q * Integral(0, tau, exp(q * u) * (n(d_Plus(tau - u, B(tau) / B(u))) / (sigma * sqrt(tau - u)) +
      N(d_Plus(tau - u, B(tau) / B(u)))))
    - P = p(S) + Integral(0, T, r * K * exp(-r * t) * N(-d_Minus(t, S / B(T - t))) -
      q * S * exp(-q * t) * N(-d_Plus(t, S / B(T - t)))) if S > B(T)
    - P = K - S if S <= B(T)
    - C(S, K, r, q) = P(K, S, q, r)
    - d_Plus(t, x) = (ln(x) + (r - q + sigma^2 / 2) * t) / (sigma * sqrt(t))
    - d_Minus(t, x) = (ln(x) + (r - q - sigma^2 / 2) * t) / (sigma * sqrt(t))

    Where n and N are the standard normal density and distribution, p is the European put and
    $$Integral(a, b, f)$$ the integral of f from a to b (over u for the boundary and over t for the price). The
    call follows from the put by the put-call symmetry of McDonald and Schroder (1998). The boundary is
    held at 25
    expiration, starts from the QD+ boundary and is iterated until it changes less than
    1e-12; the integrals use the 77 point tanh-sinh rule (Takahasi and Mori, 1974) over the
    square root of the time, whose points crowd at the ends where the boundary near
    expiration changes fastest.

    A put at a non-positive rate with q ≥ r is never exercised early and a call without
    dividends (q ≤ 0 with r ≥ q) neither; these are worth their European price, floored at
    the exercise value. A put at r ≤ 0 with q < r (and a call at q ≤ 0 with r < q) is
    exercised between two boundaries (Battauz, De Donno and Sbuelz, 2015), which the single
    boundary of this method does not describe: it is priced on a binomial tree instead,
    averaged over 1,000 and 1,001 steps (within about 1e-3 of the exact value).

    Referenced against:
    - QuantLib, QdFpAmericanEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_qd_fp_american_engine.html
    - QuantLib, FdBlackScholesVanillaEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_fd_black_scholes_vanilla_engine.html

    Args:
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float): The time to expiration of the option, in years.
            At zero the option is worth its exercise value.
        dividend_yield (float): The continuous dividend yield of the stock. Defaults to 0.
        put_option (bool): Whether the option is a put option or not. Defaults to False.

    Returns:
        float: The value of the American option.

    Raises:
        TypeError: if any of the numeric inputs is not a float or int.
        ValueError: if the stock price, strike price or volatility is not positive.

    Notes:
        References: Andersen, L., Lake, M., & Offengenden, D. (2016). "High-Performance
        American Option Pricing." Journal of Computational Finance, 20(1), 39-87; Kim, I. J.
        (1990). "The Analytic Valuation of American Options." The Review of Financial
        Studies, 3(4), 547-572; Li, M. (2010) for the QD+ starting boundary.
        - QuantLib's QdFpAmericanEngine is used with its high precision scheme, and its
          Crank-Nicolson finite difference grid is extrapolated to zero step size. For
          S = K = 100, r = 5%, q = 3%, σ = 25% and T = 1 the put is 8.8827, where QD+ gives
          8.8886.
    """
    _validate(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        dividend_yield,
    )

    exercise_value = max(
        (strike_price - stock_price) if put_option else (stock_price - strike_price),
        0.0,
    )
    if time_to_expiration <= 0:
        return exercise_value

    if not put_option:
        # A call is the put with S and K and r and q swapped (McDonald and Schroder, 1998).
        return get_qd_fixed_point(
            stock_price=strike_price,
            strike_price=stock_price,
            risk_free_rate=dividend_yield,
            volatility=volatility,
            time_to_expiration=time_to_expiration,
            dividend_yield=risk_free_rate,
            put_option=True,
        )

    if _has_two_exercise_boundaries(risk_free_rate, dividend_yield, put_option=True):
        return _two_boundary_put(
            stock_price,
            strike_price,
            risk_free_rate,
            volatility,
            time_to_expiration,
            dividend_yield,
        )

    if risk_free_rate <= 0:
        european_value = float(
            get_black_scholes(
                stock_price=stock_price,
                strike_price=strike_price,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                time_to_expiration=time_to_expiration,
                dividend_yield=dividend_yield,
                put_option=True,
            )
        )
        return max(european_value, exercise_value)

    return _qd_fixed_point_put(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        dividend_yield,
    )


def get_american_option(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
    method: str = "qd_plus",
) -> float:
    """
    Calculate the price of an American option, which may be exercised at any time up to
    expiration, with the method of choice.

    The methods are the approximations QD+ (see `get_qd_plus`), Barone-Adesi-Whaley (see
    `get_barone_adesi_whaley`) and Ju-Zhong (see `get_ju_zhong`), and the exercise boundary
    solved as a fixed point (see `get_qd_fixed_point`).

    Referenced against:
    - QuantLib, QdPlusAmericanEngine (QD+): https://www.quantlib.org/reference/class_quant_lib_1_1_qd_plus_american_engine.html
    - QuantLib, BaroneAdesiWhaleyApproximationEngine (Barone-Adesi-Whaley): https://www.quantlib.org/reference/class_quant_lib_1_1_barone_adesi_whaley_approximation_engine.html
    - QuantLib, JuQuadraticApproximationEngine (Ju-Zhong): https://www.quantlib.org/reference/class_quant_lib_1_1_ju_quadratic_approximation_engine.html
    - QuantLib, QdFpAmericanEngine (fixed point): https://www.quantlib.org/reference/class_quant_lib_1_1_qd_fp_american_engine.html

    Shares similar logic:
    - FinancePy, baw_value (Barone-Adesi-Whaley): https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/models/black_scholes_analytic.py#L682

    Args:
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float): The time to expiration of the option, in years.
        dividend_yield (float): The continuous dividend yield of the stock. Defaults to 0.
        put_option (bool): Whether the option is a put option or not. Defaults to False.
        method (str): The method. Options are: "qd_plus" (QD+), "barone_adesi_whaley"
            (Barone-Adesi-Whaley), "ju_zhong" (Ju-Zhong), "qd_fixed_point" (the exercise
            boundary solved as a fixed point). Defaults to "qd_plus".

    Returns:
        float: The value of the American option.

    Raises:
        ValueError: if method is not one of the approximations or the stock price, strike
            price or volatility is not positive.
    """
    functions = {
        "qd_plus": get_qd_plus,
        "barone_adesi_whaley": get_barone_adesi_whaley,
        "ju_zhong": get_ju_zhong,
        "qd_fixed_point": get_qd_fixed_point,
    }
    check_option("method", method, functions)
    return functions[method](
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
        put_option=put_option,
    )


def _spread_of_steps(times: np.ndarray, time_to_expiration: float) -> list[int]:
    """
    The number of exercise dates in each interval between dividends, at least one and about
    `CASH_DIVIDEND_STEPS` over the whole life of the option.

    Args:
        times (np.ndarray): The ends of the intervals in years, the last the expiration.
        time_to_expiration (float): The time to expiration in years.

    Returns:
        list[int]: The number of steps per interval.
    """
    lengths = np.diff(np.concatenate([[0.0], times]))
    return [
        max(1, int(np.ceil(CASH_DIVIDEND_STEPS * length / time_to_expiration - 1e-9)))
        for length in lengths
    ]


def _bermudan_cash_dividends(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    ends: np.ndarray,
    dividends: np.ndarray,
    steps: list[int],
    put_option: bool,
) -> float:
    """
    The price of an option that may be exercised on a set of dates, on a stock that drops by a
    cash dividend at the end of some intervals: before the drop for a call and after it for a
    put, whichever is worth more.

    The value on each date is the discounted expectation of that on the next, a convolution
    with the normal density on a uniform grid of log prices. The last step before expiration
    is a Black-Scholes price, so that the kink of the payoff is not integrated over.

    Args:
        stock_price (float): The stock price.
        strike_price (float): The strike price.
        risk_free_rate (float): The continuously compounded risk-free rate.
        volatility (float): The volatility.
        ends (np.ndarray): The end of each interval in years, the last the expiration.
        dividends (np.ndarray): The dividend paid at the end of each interval, 0 for none.
        steps (list[int]): The number of exercise dates per interval.
        put_option (bool): Whether the option is a put.

    Returns:
        float: The price.
    """
    lengths = np.diff(np.concatenate([[0.0], ends])) / np.asarray(steps)
    drift = risk_free_rate - volatility**2 / 2
    spacing = volatility * np.sqrt(lengths.min()) / 2
    spread = volatility * np.sqrt(ends[-1])
    # The grid reaches seven standard deviations around the strike and the stock price, and
    # further down by the dividends, as the prices that matter lie between those.
    center = np.log(stock_price)
    reach = 7 * spread + abs(drift) * ends[-1]
    paid = float(np.clip(dividends.sum() / stock_price, 0, 0.9))
    lowest = min(center, np.log(strike_price)) - reach + np.log1p(-paid)
    highest = max(center, np.log(strike_price)) + reach
    first = int(np.floor((lowest - center) / spacing))
    last = int(np.ceil((highest - center) / spacing))
    log_prices = center + spacing * np.arange(first, last + 1)
    prices = np.exp(log_prices)
    sign = -1.0 if put_option else 1.0
    exercise = np.maximum(sign * (prices - strike_price), 0.0)

    def kernel(length: float) -> tuple[np.ndarray, int]:
        """The discounted normal density over a step at the grid points around its start."""
        deviation = volatility * np.sqrt(length)
        half = int(np.ceil((8 * deviation + abs(drift) * length) / spacing))
        offsets = spacing * np.arange(-half, half + 1)
        density = np.exp(-(((offsets - drift * length) / deviation) ** 2) / 2)
        return (
            density
            * spacing
            / (deviation * np.sqrt(2 * np.pi))
            * np.exp(-risk_free_rate * length),
            half,
        )

    def step_back(values: np.ndarray, weights: np.ndarray, half: int) -> np.ndarray:
        """The expectation one step earlier; beyond the grid the value is linear in the price."""
        below = np.exp(log_prices[0] - spacing * np.arange(half, 0, -1))
        above = np.exp(log_prices[-1] + spacing * np.arange(1, half + 1))
        low_slope = (values[1] - values[0]) / (prices[1] - prices[0])
        high_slope = (values[-1] - values[-2]) / (prices[-1] - prices[-2])
        padded = np.concatenate(
            [
                values[0] + low_slope * (below - prices[0]),
                values,
                values[-1] + high_slope * (above - prices[-1]),
            ]
        )
        return np.correlate(padded, weights, mode="valid")

    def before_dividend(values: np.ndarray, dividend: float, left: float) -> np.ndarray:
        """The value just before the stock drops by the dividend, to 0 at the lowest."""
        dropped = np.maximum(prices - dividend, 0.0)
        worthless = (
            strike_price * max(1.0, np.exp(-risk_free_rate * left))
            if put_option
            else 0.0
        )
        inside = CubicSpline(log_prices, values)(np.log(np.maximum(dropped, prices[0])))
        return np.where(
            dropped < prices[0],
            worthless + (values[0] - worthless) * dropped / prices[0],
            inside,
        )

    # A put that expires on an ex-dividend date is exercised after the drop, a call before it.
    values = np.asarray(
        get_black_scholes(
            stock_price=prices,
            strike_price=strike_price + (dividends[-1] if put_option else 0.0),
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            time_to_expiration=lengths[-1],
            put_option=put_option,
        ),
        dtype=float,
    )
    started = True
    for interval in range(len(steps) - 1, -1, -1):
        weights, half = kernel(lengths[interval])
        if not started:
            values = np.maximum(values, exercise)
            if dividends[interval] != 0:
                values = np.maximum(
                    before_dividend(
                        values, dividends[interval], ends[-1] - ends[interval]
                    ),
                    exercise,
                )
            values = step_back(values, weights, half)
        for _ in range(steps[interval] - 1):
            values = step_back(np.maximum(values, exercise), weights, half)
        started = False

    return float(max(values[-first], exercise[-first]))


def _american_cash_dividends(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    times: np.ndarray,
    amounts: np.ndarray,
    put_option: bool,
) -> float:
    """
    The price of `get_american_cash_dividends` for dividends that are already checked, sorted
    and before the expiration. A negative amount is a rise of the stock price, which only the
    search for an implied dividend uses.

    Args:
        stock_price (float): The stock price.
        strike_price (float): The strike price.
        risk_free_rate (float): The continuously compounded risk-free rate.
        volatility (float): The volatility.
        time_to_expiration (float): The time to expiration in years.
        times (np.ndarray): The ex-dividend dates in years, at least one.
        amounts (np.ndarray): The dividend per share on each date.
        put_option (bool): Whether the option is a put.

    Returns:
        float: The price.
    """
    # Dividends on the same date are paid as one.
    ends, positions = np.unique(times, return_inverse=True)
    dividends = np.bincount(positions, weights=amounts)
    if ends[-1] < time_to_expiration:
        ends = np.append(ends, time_to_expiration)
        dividends = np.append(dividends, 0.0)
    steps = _spread_of_steps(ends, time_to_expiration)

    few, many = (
        _bermudan_cash_dividends(
            stock_price,
            strike_price,
            risk_free_rate,
            volatility,
            ends,
            dividends,
            [factor * count for count in steps],
            put_option,
        )
        for factor in (1, 2)
    )
    exercise = max(
        strike_price - stock_price if put_option else stock_price - strike_price, 0.0
    )
    return float(max(2 * many - few, exercise))


def get_american_cash_dividends(
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_times: list[float] | np.ndarray,
    dividend_amounts: list[float] | np.ndarray,
    put_option: bool = False,
) -> float:
    """
    Calculate the price of an American option on a stock that pays known cash dividends: what
    a call or put is worth when the stock drops by each dividend on its ex-dividend date and
    the holder may exercise at any time.

    A dividend yield spreads the dividends over the year, but the right to exercise early
    depends on the dates. A call is only ever exercised just before an ex-dividend date, and a
    put is better held until just after one. The formula is as follows:

    - V_i(x) = max(X(x), exp(-r * Delta t) * E_x(V_{i+1}(S(t_{i+1}))))
    - W_i(x) = max(X(x), V_i(x - D_i))
    - V = 2 * V_{2n} - V_n

    where $$V_i(x)$$ is the value at time $$t_i$$ and stock price x, $$X(x)$$ what exercising pays, $$E_x$$ the
    expectation given that price, r the continuously compounded risk-free rate, $$Delta t$$ the time
    between two exercise dates, $$W_i(x)$$ the value just before an ex-dividend date, which replaces
    $$V_i(x)$$ there, and $$D_i$$ the dividend. The stock price follows a lognormal process
    between the dividends, as in the model of Haug, Haug and Lewis (2003). The last line is
    an extrapolation in the manner of Geske and Johnson (1984), from n and 2n exercise dates to
    exercise at any time.

    For more information, see the following papers:

    - Haug, E.G., Haug, J. and Lewis, A. (2003). "Back to Basics: a New Approach to the Discrete
      Dividend Problem." Wilmott Magazine, September, 37-47.
    - Geske, R. and Johnson, H.E. (1984). "The American Put Option Valued Analytically." The
      Journal of Finance, 39(5), 1511-1524.

    Args:
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float): The time to expiration in years.
        dividend_times (list[float] | np.ndarray): The times of the ex-dividend dates, in years
            from now. Those after the expiration or not after today are left out.
        dividend_amounts (list[float] | np.ndarray): The cash dividend per share of each
            ex-dividend date.
        put_option (bool, optional): Whether the option is a put. Defaults to False.

    Returns:
        float: The price of the American option. Without a dividend before the expiration this
        is the QD+ price (see `get_qd_plus`).

    Raises:
        TypeError: If an input is not a number.
        ValueError: If the stock price, strike price, volatility or time is not above 0, a
            dividend is negative or missing, or the times and amounts differ in length.
    """
    _validate(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        0.0,
    )
    validate_time_to_expiration(time_to_expiration)
    if not (
        np.isfinite(np.asarray(dividend_times, dtype=float)).all()
        and (np.asarray(dividend_amounts, dtype=float) >= 0).all()
        and np.isfinite(np.asarray(dividend_amounts, dtype=float)).all()
    ):
        raise InvalidArgumentError(
            "The dividend_times and dividend_amounts must be known, and the amounts 0 or above."
        )
    times, amounts = _dividends_before_expiration(
        dividend_times, dividend_amounts, time_to_expiration
    )
    if times.size == 0:
        return float(
            get_qd_plus(
                stock_price,
                strike_price,
                risk_free_rate,
                volatility,
                time_to_expiration,
                put_option=put_option,
            )
        )
    if not np.isfinite([stock_price, strike_price, risk_free_rate, volatility]).all():
        return np.nan

    return _american_cash_dividends(
        stock_price,
        strike_price,
        risk_free_rate,
        volatility,
        time_to_expiration,
        times,
        amounts,
        put_option,
    )


def get_american_implied_volatility(
    market_price: float,
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
    method: str = "qd_plus",
) -> float:
    """
    Calculate the American implied volatility: the volatility at which the American option
    price of `get_american_option` equals an observed market price.

    It is the root of American price(σ) - market price, found with Brent's method on the
    volatility interval [0.001, 5].

    Listed options on single stocks are American. Their price includes the right to
    exercise early, which a European (Black-Scholes) implied volatility attributes to a
    higher volatility instead: the in-the-money puts and the calls before a large dividend
    then show a European implied volatility above the American one.

    Referenced against:
    - QuantLib, QdPlusAmericanEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_qd_plus_american_engine.html

    Shares similar logic:
    - QuantLib, BaroneAdesiWhaleyApproximationEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_barone_adesi_whaley_approximation_engine.html

    Args:
        market_price (float): The observed market price of the option.
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The continuously compounded risk-free interest rate.
        time_to_expiration (float): The time to expiration of the option, in years.
        dividend_yield (float): The continuous dividend yield of the stock. Defaults to 0.
        put_option (bool): Whether the option is a put option or not. Defaults to False.
        method (str): The American method. Options are: "qd_plus" (QD+),
            "barone_adesi_whaley" (Barone-Adesi-Whaley), "ju_zhong" (Ju-Zhong),
            "qd_fixed_point" (the exercise boundary solved as a fixed point). Defaults to
            "qd_plus".

    Returns:
        float: The implied volatility, or NaN when the observed price admits no solution.

    Notes:
        - The American price rises with the volatility, so the root is bracketed. A price
          at or below the exercise value, or one that the lowest volatility already
          exceeds or the highest does not reach, has no solution and returns NaN.
        - The prices of QuantLib's QdPlusAmericanEngine invert to the volatility they were
          priced at.
    """
    # A strike without a usable quote has no price (NaN) and so no volatility.
    if time_to_expiration <= 0 or not market_price > 0:
        return np.nan

    exercise_value = max(
        (strike_price - stock_price) if put_option else (stock_price - strike_price),
        0.0,
    )
    if market_price <= exercise_value:
        return np.nan

    def objective(volatility: float) -> float:
        return (
            get_american_option(
                stock_price=stock_price,
                strike_price=strike_price,
                risk_free_rate=risk_free_rate,
                volatility=volatility,
                time_to_expiration=time_to_expiration,
                dividend_yield=dividend_yield,
                put_option=put_option,
                method=method,
            )
            - market_price
        )

    if (
        objective(MINIMUM_AMERICAN_IMPLIED_VOLATILITY) > 0
        or objective(MAXIMUM_IMPLIED_VOLATILITY) < 0
    ):
        return np.nan

    return brentq(
        objective,
        MINIMUM_AMERICAN_IMPLIED_VOLATILITY,
        MAXIMUM_IMPLIED_VOLATILITY,
        xtol=1e-10,
    )
