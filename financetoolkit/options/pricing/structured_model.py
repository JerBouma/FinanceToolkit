"""Structured Note Model

Notes whose coupons and redemption depend on the price of a stock: autocallable notes, with or
without a conditional (phoenix) or memory coupon, and barrier reverse convertibles, which are the
same note without the early redemption.

The stock price only matters on the observation dates (and, for a barrier that is watched all the
time, on whether it was crossed in between), so its distribution is carried from one date to the
next with the exact lognormal density and Gauss-Legendre quadrature. There is no time grid and no
simulation, and the probability of each outcome comes with the price.
"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.special import ndtr

from financetoolkit.options.helpers import (
    validate_numeric_inputs,
    validate_positive_inputs,
)
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

# The log price is integrated up to this many standard deviations from its mean, beyond which
# the normal distribution holds less than 1e-16, in panels of at most PANEL_WIDTH standard
# deviations of one period with PANEL_NODES nodes each.
INTEGRATION_WIDTH = 8.5
PANEL_WIDTH = 3.0
PANEL_NODES, PANEL_WEIGHTS = np.polynomial.legendre.leggauss(20)


def _log_level(level: float | None, above: bool) -> float:
    """
    The logarithm of a barrier as a fraction of the reference price.

    Args:
        level (float | None): The barrier, 0 or None when there is none.
        above (bool): Whether a missing barrier lies above every price rather than below.

    Returns:
        float: The logarithm, infinite without a barrier.
    """
    if level is None or level == 0:
        return np.inf if above else -np.inf

    return float(np.log(level))


def _get_autocall_barriers(
    autocall_barrier: float | list[float | None] | None, observations: int
) -> list[float]:
    """
    The logarithm of the autocall barrier on every observation date.

    Args:
        autocall_barrier (float | list[float | None] | None): One barrier for every date or one
            per date, None when the note can't be redeemed early.
        observations (int): The number of observation dates.

    Returns:
        list[float]: The log barriers, infinite on a date without early redemption.
    """
    if autocall_barrier is None or np.ndim(autocall_barrier) == 0:
        barriers = [autocall_barrier] * observations
    else:
        barriers = list(autocall_barrier)
    if len(barriers) != observations:
        raise InvalidArgumentError(
            f"Give one autocall_barrier or one per observation date ({observations}), not "
            f"{len(barriers)}."
        )
    for barrier in barriers:
        if barrier is not None:
            validate_numeric_inputs(autocall_barrier=barrier)
            # Also refuses NaN, and as an error in the call rather than missing data.
            if not np.greater(barrier, 0):
                raise InvalidArgumentError(
                    f"autocall_barrier must be above 0 or None, not {barrier!r}."
                )

    return [_log_level(barrier, above=True) for barrier in barriers]


def _get_nodes(
    lower: float, upper: float, breaks: tuple[float, ...], deviation: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    The nodes and weights of a composite Gauss-Legendre rule.

    Args:
        lower (float): The start of the range.
        upper (float): The end of the range.
        breaks (tuple[float, ...]): The points where the integrand jumps, which no panel crosses.
        deviation (float): The standard deviation the integrand varies over.

    Returns:
        tuple[np.ndarray, np.ndarray]: The nodes and weights, empty for an empty range.
    """
    if not lower < upper:
        return np.empty(0), np.empty(0)

    edges = [lower, *sorted(point for point in breaks if lower < point < upper), upper]
    grid = np.concatenate(
        [
            np.linspace(
                start, end, int(np.ceil((end - start) / (PANEL_WIDTH * deviation))) + 1
            )[:-1]
            for start, end in zip(edges[:-1], edges[1:], strict=True)
        ]
        + [[upper]]
    )
    half_width = np.diff(grid)[:, None] / 2
    middle = (grid[:-1] + grid[1:])[:, None] / 2

    return (
        (middle + half_width * PANEL_NODES).ravel(),
        (half_width * PANEL_WEIGHTS).ravel(),
    )


def get_autocallable_schedule(
    stock_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    observations: int = 12,
    autocall_barrier: float | list[float | None] | None = 1.0,
    coupon_barrier: float = 0.7,
    protection_barrier: float = 0.6,
    memory: bool = True,
    monitoring: str = "expiration",
    reference_price: float | None = None,
) -> tuple[pd.DataFrame, float, float]:
    """
    Calculate when an autocallable note is expected to be redeemed and to pay its coupons: the
    risk-neutral probability of each on every observation date, and that of a loss at maturity.

    The note is observed on N equally spaced dates. On each of them the holder receives the
    coupon when the stock price is at or above the coupon barrier, and the note is redeemed at
    par when it is at or above the autocall barrier. With a memory coupon, the coupons missed
    before are paid as well. A note that is not redeemed early pays par at maturity, unless the
    protection barrier was crossed: then it pays the stock price over the reference price, up to
    par.

    The formula is as follows:

    - Redemption Probability_i = E(O_i * H_i)
    - Coupon Probability_i = E(O_i * C_i)
    - Expected Coupons_i = E(O_i * C_i * (1 + M_i))
    - Expected Loss = E(O_N * (1 - H_N) * B * max(1 - S_N / S_0, 0))
    - O_{i+1} = O_i * (1 - H_i)
    - ln(S_{i+1} / S_i) = (r - q - sigma^2 / 2) * tau + sigma * sqrt(tau) * Z_i

    where $$O_i$$ is 1 while the note is outstanding before date i, $$H_i$$ is 1 when the stock price
    $$S_i$$ is at or above the autocall barrier of that date, $$C_i$$ is 1 when it is at or above the
    coupon barrier, $$M_i$$ is the number of coupons missed since the last one paid (0 without
    memory), B is 1 when the protection barrier was crossed, $$S_0$$ is the reference price, $$tau$$ is
    the years between two dates and $$Z_i$$ is a standard normal variable. On the last date every note
    that is still outstanding is redeemed, so the last Redemption Probability is $$E(O_N)$$ and they
    add up to 1.

    The expectations are integrals over the density of the logarithm of the stock price on the
    paths where the note is outstanding, which is carried from one date to the next.

    A protection barrier with logarithm b that is watched continuously is crossed between two
    dates with the probability of a Brownian bridge: a path from x to y, both above b, stays above
    it with probability $$1 - exp(-2 * (x - b) * (y - b) / (sigma^2 * tau))$$.

    For more information, see the following papers:

    - Guillaume, T. (2015). "Autocallable Structured Products." Journal of Derivatives, 22(3),
      73-94.
    - Andricopoulos, A.D., Widdicks, M., Duck, P.W. and Newton, D.P. (2003). "Universal Option
      Valuation Using Quadrature Methods." Journal of Financial Economics, 67(3), 447-471.

    Args:
        stock_price (float): The current stock price.
        risk_free_rate (float): The continuously compounded risk-free rate.
        volatility (float): The annualized volatility of the stock.
        time_to_expiration (float): The time to maturity in years.
        dividend_yield (float, optional): The continuous dividend yield. Defaults to 0.
        observations (int, optional): The number of observation dates N, equally spaced with the
            last at maturity. Defaults to 12.
        autocall_barrier (float | list[float | None] | None, optional): The autocall barrier as a
            fraction of the reference price, or one per observation date, such as a barrier that
            steps down. None is a date (or a note) without early redemption. Defaults to 1.
        coupon_barrier (float, optional): The coupon barrier as a fraction of the reference
            price. 0 pays every coupon. Defaults to 0.7.
        protection_barrier (float, optional): The protection barrier as a fraction of the
            reference price, at most 1. 0 protects the full capital. Defaults to 0.6.
        memory (bool, optional): Whether a coupon also pays those missed before it. Defaults to
            True.
        monitoring (str, optional): When the protection barrier is watched. Options are:
            "expiration" (at maturity only), "continuous" (all the time). Defaults to
            "expiration".
        reference_price (float | None, optional): The stock price at issue, which the barriers and
            the loss are relative to. Defaults to None, the current stock price.

    Returns:
        tuple[pd.DataFrame, float, float]: Per observation date (in years) the Redemption
        Probability, the Coupon Probability and the Expected Coupons (the number of coupons paid
        on that date, which includes those from memory), then the probability of a loss at
        maturity and the expected loss as a fraction of the nominal, over all paths.

    Raises:
        ValueError: If an input is missing or not positive or a barrier is negative.
        InvalidArgumentError: If there is no observation date, the protection barrier is above 1,
            monitoring is not one of its values or the number of autocall barriers is not that of
            the observation dates.
    """
    reference_price = stock_price if reference_price is None else reference_price
    validate_numeric_inputs(
        stock_price=stock_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
        observations=observations,
        coupon_barrier=coupon_barrier,
        protection_barrier=protection_barrier,
        reference_price=reference_price,
    )
    if not np.isfinite(
        [stock_price, risk_free_rate, volatility, time_to_expiration, dividend_yield]
    ).all():
        raise ValueError(
            "The stock price, rate, volatility, time and dividend yield must be known."
        )
    validate_positive_inputs(
        stock_price=stock_price,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        reference_price=reference_price,
    )
    validate_positive_inputs(
        allow_zero=True,
        coupon_barrier=coupon_barrier,
        protection_barrier=protection_barrier,
    )
    check_option("monitoring", monitoring, ("expiration", "continuous"))
    if observations != int(observations) or observations < 1:
        raise InvalidArgumentError(
            f"observations must be a whole number of at least 1, not {observations}."
        )
    if protection_barrier > 1:
        raise InvalidArgumentError(
            "protection_barrier can't be above 1, as the note repays at most its nominal, not "
            f"{protection_barrier}."
        )
    observations = int(observations)
    autocall_levels = _get_autocall_barriers(autocall_barrier, observations)
    coupon_level = _log_level(coupon_barrier, above=False)
    protection_level = _log_level(protection_barrier, above=False)
    continuous = monitoring == "continuous"

    interval = time_to_expiration / observations
    deviation = volatility * np.sqrt(interval)
    drift = (risk_free_rate - dividend_yield - volatility**2 / 2) * interval
    start = float(np.log(stock_price / reference_price))

    # The outstanding paths before the first date: one price with probability 1. `mass` is the
    # probability at each node, `missed` that times the coupons missed so far and `intact` the
    # part of it that never crossed a continuously watched protection barrier.
    nodes = np.array([start])
    mass = np.array([1.0])
    missed = np.array([0.0])
    intact = np.array([1.0 if start > protection_level else 0.0])

    rows = []
    for date, autocall_level in enumerate(autocall_levels, start=1):
        mean = nodes + drift
        above_coupon = ndtr((mean - coupon_level) / deviation)
        above_autocall = ndtr((mean - autocall_level) / deviation)
        maturity = date == observations
        rows.append(
            {
                "Redemption Probability": (
                    mass.sum() if maturity else mass @ above_autocall
                ),
                "Coupon Probability": mass @ above_coupon,
                "Expected Coupons": (mass + missed) @ above_coupon,
            }
        )

        # At maturity a loss needs a price below the reference price and the autocall barrier.
        width = INTEGRATION_WIDTH * deviation * np.sqrt(date)
        center = start + drift * date
        next_nodes, weights = _get_nodes(
            center - width,
            min(
                center + width,
                autocall_level,
                0.0 if maturity else np.inf,
            ),
            (coupon_level, protection_level),
            deviation,
        )
        density = np.exp(-0.5 * ((next_nodes[:, None] - mean) / deviation) ** 2) / (
            deviation * np.sqrt(2 * np.pi)
        )
        next_mass = weights * (density @ mass)
        next_missed = weights * (density @ (missed + mass))
        if not memory:
            next_missed = np.zeros_like(next_mass)
        next_missed[next_nodes >= coupon_level] = 0.0
        if continuous and np.isfinite(protection_level):
            distance = np.maximum(nodes - protection_level, 0.0)
            next_distance = np.maximum(next_nodes - protection_level, 0.0)
            stays_above = -np.expm1(
                -2 * next_distance[:, None] * distance / deviation**2
            )
            intact = weights * ((density * stays_above) @ intact)
        else:
            intact = np.where(next_nodes >= protection_level, next_mass, 0.0)
        nodes, mass, missed = next_nodes, next_mass, next_missed

    lost = mass - intact
    schedule = pd.DataFrame(
        rows,
        index=pd.Index(interval * np.arange(1, observations + 1), name="Time"),
    )

    return schedule, float(lost.sum()), float(lost @ -np.expm1(nodes))


def get_autocallable_note(
    stock_price: float,
    risk_free_rate: float,
    volatility: float,
    time_to_expiration: float,
    dividend_yield: float = 0.0,
    observations: int = 12,
    autocall_barrier: float | list[float | None] | None = 1.0,
    coupon_barrier: float = 0.7,
    protection_barrier: float = 0.6,
    memory: bool = True,
    monitoring: str = "expiration",
    reference_price: float | None = None,
    coupon_rate: float | None = None,
    issue_price: float = 1.0,
    credit_spread: float = 0.0,
) -> dict[str, float]:
    """
    Calculate the value of an autocallable note and the coupon that makes it worth its issue
    price, per unit of nominal, when the stock follows a lognormal process.

    The holder of the note has in effect sold a put on the stock that only counts below the
    protection barrier, and is paid for it through the coupon. The note ends early when the stock
    does well, so the coupon is high in return for a loss that is rare but large. Without an
    autocall barrier and with a coupon barrier of 0 it is a barrier reverse convertible.

    The formula is as follows:

    - Annuity = tau * sum(i=1..N, D_i * Expected Coupons_i)
    - Redemption = sum(i=1..N, D_i * Redemption Probability_i) - D_N * Expected Loss
    - Value = Coupon Rate * Annuity + Redemption
    - Fair Coupon = (Issue Price - Redemption) / Annuity
    - D_i = exp(-(r + s) * i * tau)

    where the probabilities, the Expected Coupons and the Expected Loss are those of
    `get_autocallable_schedule`, $$tau$$ is the years between two of the N observation dates, r the
    risk-free rate and s the credit spread of the issuer. The stock grows at the risk-free rate less
    dividends, while the payments of the note are discounted with the spread on top, as they depend
    on the issuer.

    For more information, see the following papers:

    - Deng, G., Mallett, J. and McCann, C. (2011). "Modeling Autocallable Structured Products."
      Journal of Derivatives & Hedge Funds, 17(4), 326-340.
    - Guillaume, T. (2015). "Autocallable Structured Products." Journal of Derivatives, 22(3),
      73-94.

    Args:
        stock_price (float): The current stock price.
        risk_free_rate (float): The continuously compounded risk-free rate.
        volatility (float): The annualized volatility of the stock.
        time_to_expiration (float): The time to maturity in years.
        dividend_yield (float, optional): The continuous dividend yield. Defaults to 0.
        observations (int, optional): The number of equally spaced observation dates. Defaults to
            12.
        autocall_barrier (float | list[float | None] | None, optional): The autocall barrier as a
            fraction of the reference price, one per observation date, or None without early
            redemption. Defaults to 1.
        coupon_barrier (float, optional): The coupon barrier as a fraction of the reference
            price. Defaults to 0.7.
        protection_barrier (float, optional): The protection barrier as a fraction of the
            reference price. Defaults to 0.6.
        memory (bool, optional): Whether a coupon also pays those missed before it. Defaults to
            True.
        monitoring (str, optional): When the protection barrier is watched. Options are:
            "expiration" (at maturity only), "continuous" (all the time). Defaults to
            "expiration".
        reference_price (float | None, optional): The stock price at issue. Defaults to None, the
            current stock price.
        coupon_rate (float | None, optional): The coupon per year. Defaults to None, the fair
            coupon.
        issue_price (float, optional): What the investor pays per unit of nominal, or that less
            the costs of the issuer. Defaults to 1.
        credit_spread (float, optional): The continuously compounded credit spread of the issuer.
            Defaults to 0.

    Returns:
        dict[str, float]: The Fair Coupon per year, the Value per unit of nominal at the coupon
        rate, the Early Redemption Probability, the Loss Probability, the Expected Loss (over all
        paths, as a fraction of the nominal) and the Expected Life in years.

    Raises:
        ValueError: If an input is not positive or a barrier is negative.
        InvalidArgumentError: If the terms of the note are invalid, see
            `get_autocallable_schedule`.
    """
    validate_numeric_inputs(issue_price=issue_price, credit_spread=credit_spread)
    validate_positive_inputs(issue_price=issue_price)
    if coupon_rate is not None:
        validate_numeric_inputs(coupon_rate=coupon_rate)
    schedule, loss_probability, expected_loss = get_autocallable_schedule(
        stock_price=stock_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
        observations=observations,
        autocall_barrier=autocall_barrier,
        coupon_barrier=coupon_barrier,
        protection_barrier=protection_barrier,
        memory=memory,
        monitoring=monitoring,
        reference_price=reference_price,
    )
    times = schedule.index.to_numpy()
    discount = np.exp(-(risk_free_rate + credit_spread) * times)
    redeemed = schedule["Redemption Probability"].to_numpy()
    annuity = times[0] * float(discount @ schedule["Expected Coupons"].to_numpy())
    redemption = float(discount @ redeemed) - discount[-1] * expected_loss
    # A coupon that is never paid can't bring the note to its issue price.
    fair_coupon = (issue_price - redemption) / annuity if annuity > 0 else np.nan
    rate = fair_coupon if coupon_rate is None else coupon_rate

    return {
        "Fair Coupon": float(fair_coupon),
        "Value": float(rate * annuity + redemption),
        "Early Redemption Probability": float(redeemed[:-1].sum()),
        "Loss Probability": loss_probability,
        "Expected Loss": expected_loss,
        "Expected Life": float(times @ redeemed),
    }
