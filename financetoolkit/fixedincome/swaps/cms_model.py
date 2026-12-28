"""Constant Maturity Swap Model

Constant maturity swaps (CMS), whose floating leg pays the par swap rate of a fixed tenor
(such as the 10-year rate) on every payment date, and caps and floors on that rate.

A swap rate is a martingale in the measure of its own annuity, so its expectation in that
measure is the forward swap rate. A CMS payment is instead made once, shortly after the rate is
fixed. Its expected value is therefore above the forward swap rate by a convexity adjustment, which
is calculated here by replicating the payment with swaptions of every strike (Hagan, 2003).

Times are year fractions from today and every period of a swap is a regular one of
1 / frequency years, see `financetoolkit.fixedincome.swaps.swap_model`.
"""

__docformat__ = "google"

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

from financetoolkit.fixedincome.bonds.derivative_model import (
    VOLATILITY_TYPES,
    _check_method,
    _option_value,
)
from financetoolkit.fixedincome.helpers import discount_factors
from financetoolkit.fixedincome.swaps.swap_model import _schedule, get_swap_rate
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

# The model each kind of volatility is quoted in.
MODELS_BY_VOLATILITY = {"normal": "bachelier", "lognormal": "black"}

# The strikes of the replication reach this many standard deviations from the forward rate,
# beyond which an option is worth less than floating point noise.
REPLICATION_DEVIATIONS = 10.0

# The nodes and weights of the Gauss-Legendre quadrature over the strikes.
NODES, WEIGHTS = np.polynomial.legendre.leggauss(100)


def _annuity_ratio(
    swap_rate: float | np.ndarray,
    tenor: float,
    fixed_frequency: int,
    payment_delay: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The value of 1 paid on the payment date of a CMS, per unit of the annuity of the swap, as
    a function of the swap rate, with its first and second derivative.

    This is the "standard model" of Hagan (2003): on the fixing date every cash flow is
    discounted at the swap rate itself, as a yield. The formula is as follows:

    - G(S) = (1 + S / q)^(-q * d) / sum(j=1..n, (1 + S / q)^(-j) / q)

    where q is the fixed frequency, n the number of fixed payments and d the payment delay. The
    sum has a closed form, but that is undefined at a swap rate of 0.

    Args:
        swap_rate (float | np.ndarray): The swap rate(s) S.
        tenor (float): The tenor of the swap in years.
        fixed_frequency (int): The fixed payments per year of the swap.
        payment_delay (float): The years from the start of the swap to the CMS payment.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: G and its first two derivatives.
    """
    growth = 1 + np.asarray(swap_rate, dtype=float)[..., None] / fixed_frequency
    # 1 / G is a sum of powers of the growth factor.
    powers = fixed_frequency * payment_delay - np.arange(
        1, round(tenor * fixed_frequency) + 1
    )
    inverse = np.sum(growth**powers, axis=-1) / fixed_frequency
    slope = np.sum(powers * growth ** (powers - 1), axis=-1) / fixed_frequency**2
    curvature = (
        np.sum(powers * (powers - 1) * growth ** (powers - 2), axis=-1)
        / fixed_frequency**3
    )

    return (
        1 / inverse,
        -slope / inverse**2,
        2 * slope**2 / inverse**3 - curvature / inverse**2,
    )


def _check_cms(
    forward_swap_rate: float,
    volatility_type: str,
    shift: float,
    tenor: float,
    fixed_frequency: int,
    volatility: float | Callable[[np.ndarray], np.ndarray],
    years_to_fixing: float,
) -> None:
    """
    Raise a clear error for a swap or model the replication is not defined for.

    Args:
        forward_swap_rate (float): The forward swap rate.
        volatility_type (str): "normal" or "lognormal".
        shift (float): The displacement of the lognormal model.
        tenor (float): The tenor of the swap in years.
        fixed_frequency (int): The fixed payments per year of the swap.
        volatility (float | Callable): The volatility, or a function of the strikes.
        years_to_fixing (float): The years until the swap rate is fixed.
    """
    if not callable(volatility) and volatility < 0:
        raise InvalidArgumentError(
            f"The volatility can't be negative, not {volatility}."
        )
    if years_to_fixing < 0:
        raise InvalidArgumentError(
            f"The years to the fixing can't be negative, not {years_to_fixing}."
        )
    check_option("volatility_type", volatility_type, VOLATILITY_TYPES)
    periods = tenor * fixed_frequency
    if periods < 1 or not math.isclose(periods, round(periods), abs_tol=1e-9):
        raise InvalidArgumentError(
            f"The tenor of the swap rate ({tenor} years) must be a whole number of fixed "
            f"periods of 1/{fixed_frequency} year."
        )
    _check_method(
        MODELS_BY_VOLATILITY[volatility_type],
        forward_swap_rate,
        forward_swap_rate,
        shift,
    )


def _integrate_options(
    curvature: Callable[[np.ndarray], np.ndarray],
    forward_swap_rate: float,
    start_strike: float,
    is_call: bool,
    volatility: float | Callable[[np.ndarray], np.ndarray],
    years_to_fixing: float,
    volatility_type: str,
    shift: float,
    fixed_frequency: int,
) -> float:
    """
    The value of a payoff replicated with payer swaptions above a strike or receiver
    swaptions below it: the integral over the strikes of the second derivative of the payoff
    times the value of the option, per unit of annuity.

    Args:
        curvature (Callable): The second derivative of the payoff by swap rate.
        forward_swap_rate (float): The forward swap rate.
        start_strike (float): The strike the integral starts at.
        is_call (bool): Whether to integrate payers upwards rather than receivers downwards.
        volatility (float | Callable): The volatility, or a function of the strikes.
        years_to_fixing (float): The years until the swap rate is fixed.
        volatility_type (str): "normal" or "lognormal".
        shift (float): The displacement of the lognormal model.
        fixed_frequency (int): The fixed payments per year of the swap.

    Returns:
        float: The value per unit of annuity.
    """
    smile = volatility if callable(volatility) else None
    level = (
        float(np.asarray(smile(np.array([forward_swap_rate]))).reshape(-1)[0])
        if smile is not None
        else float(volatility)
    )
    deviation = level * math.sqrt(years_to_fixing)
    lognormal = volatility_type == "lognormal"

    # The strikes are spaced evenly in standard deviations of the (log) swap rate.
    if lognormal:
        start = math.log((start_strike + shift) / (forward_swap_rate + shift))
    else:
        start = start_strike - forward_swap_rate
    end = REPLICATION_DEVIATIONS * deviation * (1 if is_call else -1)
    if not lognormal and not is_call:
        # A rate of -100% per period or less can't be discounted at.
        end = max(end, -0.9 * fixed_frequency - forward_swap_rate)
    if (end <= start) if is_call else (end >= start):
        return 0.0

    half_width = (end - start) / 2
    position = start + half_width * (NODES + 1)
    if lognormal:
        strikes = (forward_swap_rate + shift) * np.exp(position) - shift
        spacing = strikes + shift
    else:
        strikes = forward_swap_rate + position
        spacing = np.ones_like(strikes)

    options = _option_value(
        MODELS_BY_VOLATILITY[volatility_type],
        forward_swap_rate,
        strikes,
        smile(strikes) if smile is not None else volatility,
        years_to_fixing,
        is_call,
        shift,
    )

    return float(
        abs(half_width) * np.sum(WEIGHTS * spacing * curvature(strikes) * options)
    )


def get_cms_rate(
    forward_swap_rate: float,
    volatility: float | Callable[[np.ndarray], np.ndarray],
    years_to_fixing: float,
    tenor: float,
    fixed_frequency: int = 1,
    payment_delay: float = 0.0,
    volatility_type: str = "normal",
    shift: float = 0.0,
) -> tuple[float, float]:
    """
    Calculate the convexity-adjusted rate of a constant maturity swap (CMS) payment: the fixed
    amount, agreed today, that is worth as much as receiving the swap rate of a given tenor
    once it is fixed.

    The forward swap rate is the expected swap rate for a payment spread over the life of the
    swap, its annuity. A CMS payment is made at once. When rates rise the annuity falls, so a
    payment of the high rate is worth more in units of annuity, and the other way around: the
    receiver gains more than is lost and the CMS rate is above the forward swap rate. The
    difference is the convexity adjustment, which grows with the variance of the rate and with
    the tenor of the swap.

    The formula is as follows:

    - CMS Rate = S_0 + E((S - S_0) * (G(S) / G(S_0) - 1))
    - G(S) = (1 + S / q)^(-q * d) / sum(j=1..n, (1 + S / q)^(-j) / q)

    where $$S_0$$ is the forward swap rate, S the swap rate on the fixing date, E the
    expectation in the annuity measure, q the fixed payments per year, $$n = `tenor` * q$$ the
    number of fixed payments and d the `payment_delay`. G(S) is the value of the payment per
    unit of annuity when both are discounted at the swap rate as a yield, the "standard model"
    of Hagan (2003).

    The expectation is calculated by static replication, without a further approximation:

    - E(g(S)) = integral(S_0..inf, g''(K) * Payer(K) dK) + integral(-inf..S_0, g''(K) * Receiver(K) dK)

    where Payer(K) and Receiver(K) are the values per unit of annuity of the swaptions struck
    at K and $$g(S) = (S - S_0) * (G(S) / G(S_0) - 1)$$. As every strike enters with its own
    volatility, a smile can be given as a function of the strike.

    For more information, see the following sources:

    - Hagan, P.S. (2003). "Convexity Conundrums: Pricing CMS Swaps, Caps, and Floors."
      Wilmott Magazine, March 2003, 38-45.
    - Andersen, L.B.G. and Piterbarg, V.V. (2010). "Interest Rate Modeling." Atlantic
      Financial Press, volume 3, chapter 16.

    Referenced against:
    - QuantLib, NumericHaganPricer: https://www.quantlib.org/reference/class_quant_lib_1_1_numeric_hagan_pricer.html

    Args:
        forward_swap_rate (float): The forward swap rate (decimal), see
            `swap_model.get_swap_rate`.
        volatility (float | Callable): The annualized volatility of the forward swap rate, on
            the basis of `volatility_type`, or a function that returns the volatilities of an
            array of strikes, such as a SABR smile.
        years_to_fixing (float): The years until the swap rate is fixed, which is also the
            start of the underlying swap. At 0 the rate is known and has no adjustment.
        tenor (float): The tenor of the swap rate in years, a whole number of fixed periods.
        fixed_frequency (int, optional): The fixed payments per year of the underlying swap.
            Defaults to 1.
        payment_delay (float, optional): The years from the fixing to the payment, such as
            0.25 for a quarterly CMS paid at the end of its period. Defaults to 0.
        volatility_type (str, optional): "normal" (Bachelier, an absolute volatility such as
            0.01 for 100 basis points) or "lognormal" (Black, relative to the rate). Defaults
            to "normal".
        shift (float, optional): The displacement of the lognormal model. Defaults to 0.

    Returns:
        tuple[float, float]: The CMS rate and the convexity adjustment it includes (decimals).

    Raises:
        InvalidArgumentError: If the tenor is not a whole number of fixed periods, the
            volatility type is unknown or a lognormal volatility is given for a forward swap
            rate that is not positive after the shift.
    """
    _check_cms(
        forward_swap_rate,
        volatility_type,
        shift,
        tenor,
        fixed_frequency,
        volatility,
        years_to_fixing,
    )
    if years_to_fixing <= 0:
        return float(forward_swap_rate), 0.0

    level = _annuity_ratio(forward_swap_rate, tenor, fixed_frequency, payment_delay)[0]

    def curvature(strikes: np.ndarray) -> np.ndarray:
        _, slope, second = _annuity_ratio(
            strikes, tenor, fixed_frequency, payment_delay
        )
        return (2 * slope + (strikes - forward_swap_rate) * second) / level

    adjustment = sum(
        _integrate_options(
            curvature,
            forward_swap_rate,
            forward_swap_rate,
            is_call,
            volatility,
            years_to_fixing,
            volatility_type,
            shift,
            fixed_frequency,
        )
        for is_call in (True, False)
    )

    return float(forward_swap_rate + adjustment), float(adjustment)


def get_cms_cap_floor(
    forward_swap_rate: float,
    strike_rate: float,
    volatility: float | Callable[[np.ndarray], np.ndarray],
    years_to_fixing: float,
    tenor: float,
    fixed_frequency: int = 1,
    payment_delay: float = 0.0,
    is_cap: bool = True,
    discount_factor: float = 1.0,
    volatility_type: str = "normal",
    shift: float = 0.0,
) -> float:
    """
    Calculate the value of a caplet or floorlet on a constant maturity swap (CMS) rate: an
    option that pays the difference between the swap rate of a given tenor and a strike once,
    per year of accrual.

    A CMS caplet differs from a payer swaption of the same strike, which pays the difference on
    every payment date of the swap: its payment is worth more in units of annuity the higher the
    swap rate is. It is replicated with a payer swaption at its own strike and further ones at
    every higher strike (Hagan, 2003); a floorlet with receiver swaptions at lower strikes.

    The formula is as follows:

    - Caplet = P * E(max(S - K, 0) * G(S) / G(S_0))
    - Floorlet = P * E(max(K - S, 0) * G(S) / G(S_0))

    where P is the `discount_factor`, K the strike, S the swap rate on the fixing date with
    forward $$S_0$$ and G(S) the value of the payment per unit of annuity, see `get_cms_rate`. The
    replication of the caplet is as follows:

    - E = h'(K) * Payer(K) + integral(K..inf, h''(x) * Payer(x) dx)

    with $$h(x) = (x - K) * G(x) / G(S_0)$$. At the strike $$K = S_0$$ a caplet minus a floorlet is
    worth P times the convexity adjustment. At other strikes the difference deviates slightly from
    $$P * (CMS Rate - K)$$, as in Hagan's model the expectation of G(S) is close to, but not
    exactly, $$G(S_0)$$.

    For more information, see the following source:

    - Hagan, P.S. (2003). "Convexity Conundrums: Pricing CMS Swaps, Caps, and Floors."
      Wilmott Magazine, March 2003, 38-45.

    Referenced against:
    - QuantLib, NumericHaganPricer: https://www.quantlib.org/reference/class_quant_lib_1_1_numeric_hagan_pricer.html

    Args:
        forward_swap_rate (float): The forward swap rate (decimal).
        strike_rate (float): The strike (decimal).
        volatility (float | Callable): The annualized volatility of the forward swap rate, on
            the basis of `volatility_type`, or a function that returns the volatilities of an
            array of strikes.
        years_to_fixing (float): The years until the swap rate is fixed.
        tenor (float): The tenor of the swap rate in years, a whole number of fixed periods.
        fixed_frequency (int, optional): The fixed payments per year of the underlying swap.
            Defaults to 1.
        payment_delay (float, optional): The years from the fixing to the payment. Defaults
            to 0.
        is_cap (bool, optional): Whether it is a caplet rather than a floorlet. Defaults to
            True.
        discount_factor (float, optional): The discount factor of the payment date, times the
            accrual and notional if wanted. Defaults to 1, the value on the payment date.
        volatility_type (str, optional): "normal" (Bachelier) or "lognormal" (Black). Defaults
            to "normal".
        shift (float, optional): The displacement of the lognormal model. Defaults to 0.

    Returns:
        float: The value of the caplet or floorlet.

    Raises:
        InvalidArgumentError: If the inputs of the rate are invalid, see `get_cms_rate`.
    """
    _check_cms(
        forward_swap_rate,
        volatility_type,
        shift,
        tenor,
        fixed_frequency,
        volatility,
        years_to_fixing,
    )
    model = MODELS_BY_VOLATILITY[volatility_type]
    _check_method(model, forward_swap_rate, strike_rate, shift)
    sign = 1 if is_cap else -1
    if years_to_fixing <= 0:
        return float(discount_factor * max(sign * (forward_swap_rate - strike_rate), 0))
    level = _annuity_ratio(forward_swap_rate, tenor, fixed_frequency, payment_delay)[0]

    def curvature(strikes: np.ndarray) -> np.ndarray:
        _, slope, second = _annuity_ratio(
            strikes, tenor, fixed_frequency, payment_delay
        )
        return sign * (2 * slope + (strikes - strike_rate) * second) / level

    strike_volatility = (
        float(np.asarray(volatility(np.array([strike_rate]))).reshape(-1)[0])
        if callable(volatility)
        else volatility
    )
    at_strike = _option_value(
        model,
        forward_swap_rate,
        strike_rate,
        strike_volatility,
        years_to_fixing,
        is_cap,
        shift,
    )
    ratio = _annuity_ratio(strike_rate, tenor, fixed_frequency, payment_delay)[0]
    value = ratio / level * at_strike + _integrate_options(
        curvature,
        forward_swap_rate,
        strike_rate,
        is_cap,
        volatility,
        years_to_fixing,
        volatility_type,
        shift,
        fixed_frequency,
    )

    return float(discount_factor * value)


def get_constant_maturity_swap(
    zero_curve: pd.Series,
    volatility: float | Callable[[np.ndarray], np.ndarray],
    years_to_maturity: float,
    tenor: float = 10,
    payment_frequency: int = 4,
    fixed_frequency: int = 1,
    volatility_type: str = "normal",
    shift: float = 0.0,
) -> dict[str, float]:
    """
    Calculate the fair terms of a new constant maturity swap (CMS) on a single curve: the
    average rate its CMS leg pays, how much of it is convexity, and the spread over the
    floating rate that makes the two legs worth the same.

    One leg of the swap pays, at the end of each period, the par swap rate of a fixed tenor as
    it stands at the start of the period, whereas a normal floating leg pays the short rate of
    the period. Its holder keeps an exposure to long rates that does not age.

    The formula is as follows:

    - Annuity = sum(i=1..N, tau_i * P(t_i))
    - Unadjusted Rate = sum(i=1..N, tau_i * P(t_i) * S(t_{i-1})) / Annuity
    - CMS Rate = sum(i=1..N, tau_i * P(t_i) * CMS(t_{i-1})) / Annuity
    - Convexity Adjustment = CMS Rate - Unadjusted Rate
    - Floating Spread = CMS Rate - (1 - P(t_N)) / Annuity

    where $$t_1$$ to $$t_N$$ are the payment dates, $$tau_i$$ the accrual of each period, P(t) the
    discount factors of the curve, S(t) the forward swap rate of the tenor starting at t and
    CMS(t) that rate with the convexity adjustment of `get_cms_rate` for a rate fixed at t and
    paid at the end of the period. The value of a floating leg per unit of notional is
    $$1 - P(t_N)$$.

    For more information, see the following sources:

    - Hagan, P.S. (2003). "Convexity Conundrums: Pricing CMS Swaps, Caps, and Floors."
      Wilmott Magazine, March 2003, 38-45.
    - Hull, J.C. (2022). "Options, Futures, and Other Derivatives." Pearson, 11th edition,
      chapter 34.

    Referenced against:
    - QuantLib, CmsLeg: https://www.quantlib.org/reference/class_quant_lib_1_1_cms_leg.html

    Args:
        zero_curve (pd.Series): The annually compounded zero-coupon rates (decimals),
            indexed by maturity in years.
        volatility (float | Callable): The annualized volatility of the forward swap rates, on
            the basis of `volatility_type`, or a function of the strikes. The same volatility
            is used for every fixing.
        years_to_maturity (float): The length of the CMS in years.
        tenor (float, optional): The tenor of the swap rate it pays, in years. Defaults to 10.
        payment_frequency (int, optional): The CMS payments per year. Defaults to 4.
        fixed_frequency (int, optional): The fixed payments per year of the swap whose rate is
            paid. Defaults to 1.
        volatility_type (str, optional): "normal" (Bachelier) or "lognormal" (Black). Defaults
            to "normal".
        shift (float, optional): The displacement of the lognormal model. Defaults to 0.

    Returns:
        dict[str, float]: The Unadjusted Rate, Convexity Adjustment, CMS Rate and Floating
        Spread (decimals, per year of accrual).

    Raises:
        InvalidArgumentError: If the maturity is not positive or the inputs of the rate are
            invalid, see `get_cms_rate`.
    """
    if years_to_maturity <= 0:
        raise InvalidArgumentError(
            f"The maturity of a constant maturity swap must be positive, not {years_to_maturity}."
        )

    times, accruals = _schedule(years_to_maturity, payment_frequency)
    present_values = accruals * discount_factors(zero_curve, times)
    rates = []
    # Each rate is fixed at the start of its period, the first one today.
    fixings = np.concatenate([[0.0], times[:-1]])
    for fixing, accrual in zip(fixings, accruals, strict=True):
        forward, _ = get_swap_rate(zero_curve, tenor, fixed_frequency, float(fixing))
        rates.append(
            get_cms_rate(
                forward,
                volatility,
                float(fixing),
                tenor,
                fixed_frequency,
                float(accrual),
                volatility_type,
                shift,
            )
        )

    annuity = present_values.sum()
    cms_rate, adjustment = present_values @ np.array(rates) / annuity
    floating_rate = (
        1 - float(discount_factors(zero_curve, years_to_maturity))
    ) / annuity

    return {
        "Unadjusted Rate": float(cms_rate - adjustment),
        "Convexity Adjustment": float(adjustment),
        "CMS Rate": float(cms_rate),
        "Floating Spread": float(cms_rate - floating_rate),
    }
