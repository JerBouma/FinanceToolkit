"""Option Implied Return Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.stats import norm

from financetoolkit.options.helpers import (
    validate_numeric_inputs,
    validate_positive_inputs,
    validate_price_change,
    validate_risk_aversion,
)
from financetoolkit.options.market.market_metrics_model import (
    get_replicated_payoff,
)
from financetoolkit.options.pricing.american_model import get_qd_plus
from financetoolkit.options.pricing.black_scholes_model import (
    get_black_scholes,
    get_implied_volatility,
)
from financetoolkit.options.volatility import svi_model

# The strikes per standard deviation of the return at which the smile is read, and the fewest
# in total, so that the payoffs are close to linear between two strikes.
STRIKES_PER_DEVIATION = 50
MINIMUM_GRID = 200

# A quote whose volatility lies further from the smooth smile than this many times the median
# distance is left out, unless it is within MINIMUM_DISTANCE (one volatility point).
OUTLIER_THRESHOLD = 6.0
MINIMUM_DISTANCE = 0.01

# The volatility of an American option is found when a step changes it by less than this, which
# takes a few steps.
VOLATILITY_TOLERANCE = 1e-7
MAXIMUM_STEPS = 50

# How far the quotes around a strike count for the distance of the smile to the smooth curve, in
# standard deviations of the return: narrow enough to follow the smile, wide enough to average out
# the noise of single quotes.
SMILE_BANDWIDTH = 0.4
DISTANCE_GRID = 801


def _solve_volatility(
    market_price: float,
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    dividend_yield: float,
    put_option: bool,
    american_option: bool,
) -> float:
    """
    The volatility at which an out-of-the-money option is worth its market price. That of an
    American option is the European volatility of the price without the value of early exercise,
    which follows from the volatility itself and is found in a few steps.
    """
    terms = (stock_price, strike_price, risk_free_rate)
    volatility = get_implied_volatility(
        market_price, *terms, time_to_expiration, dividend_yield, put_option
    )
    if not american_option:
        return volatility

    for _ in range(MAXIMUM_STEPS):
        if np.isnan(volatility):
            return np.nan
        option = (*terms, volatility, time_to_expiration, dividend_yield)
        early_exercise = float(
            get_qd_plus(*option, put_option=put_option)
            - get_black_scholes(*option, put_option=put_option)
        )
        previous, volatility = volatility, get_implied_volatility(
            market_price - max(early_exercise, 0.0),
            *terms,
            time_to_expiration,
            dividend_yield,
            put_option,
        )
        if abs(volatility - previous) < VOLATILITY_TOLERANCE:
            return volatility

    return np.nan


def get_out_of_the_money_volatility(
    strip: pd.DataFrame,
    stock_price: float,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    american_option: bool = False,
) -> pd.Series:
    """
    Calculate the volatility at which the out-of-the-money option of every strike is worth its
    market price, with the right to exercise early taken into account.

    An American option is worth more than a European one, so its price can not be used where a
    formula asks for European options. The volatility of both is the same: solved with an American
    model it gives the European price.

    Args:
        strip (pd.DataFrame): The Call Price and Put Price of one expiry, indexed by strike.
        stock_price (float): The price of the underlying.
        forward_price (float): The forward price of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration in years.
        american_option (bool, optional): Whether the options can be exercised early. Defaults to
            False.

    Returns:
        pd.Series: The volatility by strike, of the put up to the forward price and of the call
        above it, without the strikes that have no price or no volatility.
    """
    dividend_yield = (
        risk_free_rate - np.log(forward_price / stock_price) / time_to_expiration
    )
    volatility = {}
    for strike, prices in strip.iterrows():
        put_option = float(strike) <= forward_price
        price = float(prices["Put Price" if put_option else "Call Price"])
        if price > 0:
            volatility[float(strike)] = _solve_volatility(
                price,
                stock_price,
                float(strike),
                risk_free_rate,
                time_to_expiration,
                dividend_yield,
                put_option,
                american_option,
            )

    return pd.Series(volatility, dtype=float).dropna().sort_index()


def _fit_smile(
    volatility: pd.Series, forward_price: float, time_to_expiration: float
) -> dict[str, float]:
    """The SVI parameters of a smile, fitted in units of the at-the-money standard deviation."""
    log_moneyness = np.log(volatility.index.to_numpy(dtype=float) / forward_price)
    variance = volatility.to_numpy() ** 2 * time_to_expiration
    level = float(variance[np.argmin(np.abs(log_moneyness))])
    width = np.sqrt(level)
    scaled = svi_model.get_svi_parameters(log_moneyness / width, variance / level)

    return {
        "a": scaled["a"] * level,
        "b": scaled["b"] * level / width,
        "rho": scaled["rho"],
        "m": scaled["m"] * width,
        "sigma": scaled["sigma"] * width,
    }


def get_smooth_smile(
    volatility: pd.Series, forward_price: float, time_to_expiration: float
) -> tuple[pd.Series, dict[str, float]]:
    """
    Fit a smooth smile to the volatility of the strikes of one expiry and leave out the strikes
    that lie far from it, whose quotes are old or wrong.

    The smile is the SVI curve of Gatheral (see `svi_model.get_svi_parameters`), fitted in units
    of the at-the-money standard deviation so that a week and a year are fitted equally well.

    Args:
        volatility (pd.Series): The volatility by strike.
        forward_price (float): The forward price of the underlying for the expiry.
        time_to_expiration (float): The time to expiration in years.

    Returns:
        tuple[pd.Series, dict[str, float]]: The volatility of the strikes that are kept and the
        parameters of the curve. Without enough strikes for a curve the volatility is empty.
    """
    fewest = svi_model.MINIMUM_OBSERVATIONS_FOR_SVI_FIT

    kept = volatility
    parameters: dict[str, float] = {}
    # Each round without the worst quotes gives a curve that the next ones stand out from.
    for _ in range(5):
        if len(kept) < fewest:
            return volatility.iloc[:0], {}
        parameters = _fit_smile(kept, forward_price, time_to_expiration)
        curve = svi_model.get_svi_implied_volatility(
            np.log(volatility.index.to_numpy(dtype=float) / forward_price),
            time_to_expiration,
            **parameters,
        )
        distance = (volatility - curve).abs()
        allowed = max(
            OUTLIER_THRESHOLD * float(distance[kept.index].median()), MINIMUM_DISTANCE
        )
        remaining = volatility[distance <= allowed]
        if remaining.index.equals(kept.index):
            break
        kept = remaining

    return kept, parameters


def _forward_prices(
    strikes: np.ndarray, volatility: np.ndarray, time_to_expiration: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    The European call and put prices at expiration, as a fraction of the forward price.

    Args:
        strikes (np.ndarray): The strikes as a fraction of the forward price.
        volatility (np.ndarray): The volatility at each strike.
        time_to_expiration (float): The time to expiration in years.

    Returns:
        tuple[np.ndarray, np.ndarray]: The call and the put prices.
    """
    deviation = volatility * np.sqrt(time_to_expiration)
    upper = -np.log(strikes) / deviation + deviation / 2
    calls = norm.cdf(upper) - strikes * norm.cdf(upper - deviation)
    puts = strikes * norm.cdf(deviation - upper) - norm.cdf(-upper)
    return calls, puts


def get_power_moment(
    volatility: pd.Series,
    forward_price: float,
    time_to_expiration: float,
    power: float,
) -> float:
    """
    Calculate the risk-neutral expectation of a power of the return relative to the risk free
    return, from the European prices at every strike that has a quote.

    The formula is as follows:

        - Power Moment = E((S_T / F)^p)

    with $$S_T$$ the stock price at expiration, F the forward price, p the power and E the expectation
    from `market_metrics_model.get_replicated_payoff`. The volatility is interpolated between the
    strikes, which removes the error of the distance between them. Nothing is added beyond the
    lowest and the highest strike, so the moment is somewhat low when the quotes stop early.

    Args:
        volatility (pd.Series): The volatility by strike, in ascending order.
        forward_price (float): The forward price of the underlying for the expiry.
        time_to_expiration (float): The time to expiration in years.
        power (float): The power.

    Returns:
        float: The moment, NaN without strikes on both sides of the forward price.
    """
    quoted = np.log(volatility.index.to_numpy(dtype=float) / forward_price)
    if quoted.size == 0 or not quoted[0] < 0 < quoted[-1]:
        return np.nan

    deviation = float(np.interp(0.0, quoted, volatility)) * np.sqrt(time_to_expiration)

    def side(end: float) -> np.ndarray:
        size = max(int(abs(end) / deviation * STRIKES_PER_DEVIATION), MINIMUM_GRID)
        return np.linspace(0.0, end, size + 1)

    grid = np.concatenate([side(quoted[0])[:0:-1], side(quoted[-1])])
    strikes = np.exp(grid)
    calls, puts = _forward_prices(
        strikes, np.interp(grid, quoted, volatility), time_to_expiration
    )
    return get_replicated_payoff(
        strikes, calls, puts, 1.0, 0.0, 1.0, lambda prices: prices**power
    )


def _smooth_distance(
    log_moneyness: np.ndarray, distance: np.ndarray, grid: np.ndarray, bandwidth: float
) -> np.ndarray:
    """
    The distance of the quoted smile to the smooth curve on a grid: at every point a straight line
    through the quotes around it, weighted by a normal density (a local linear regression).
    """
    gap = log_moneyness - grid[:, None]
    # In logs, so that the closest quote still counts where the strikes lie far apart.
    log_weights = -0.5 * (gap / bandwidth) ** 2
    weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    mean_gap, mean_distance = (weights * gap).sum(axis=1), weights @ distance
    spread = (weights * gap**2).sum(axis=1) - mean_gap**2
    covariance = (weights * gap) @ distance - mean_gap * mean_distance
    # The line needs quotes on more than one point; otherwise the average is used.
    slope = np.divide(
        covariance,
        spread,
        out=np.zeros_like(spread),
        where=spread > 1e-4 * bandwidth**2,
    )

    return mean_distance - slope * mean_gap


def _curve_volatility(
    log_moneyness: np.ndarray,
    svi_parameters: dict[str, float],
    time_to_expiration: float,
) -> np.ndarray:
    """The volatility of the smooth curve, see `get_smooth_smile`."""
    return np.asarray(
        svi_model.get_svi_implied_volatility(
            log_moneyness, time_to_expiration, **svi_parameters
        )
    )


def _smile_volatility(
    log_moneyness: np.ndarray,
    quoted: np.ndarray,
    distance: np.ndarray,
    svi_parameters: dict[str, float],
    time_to_expiration: float,
) -> np.ndarray:
    """
    The volatility of the smooth curve plus the average distance of the quotes to it. Beyond the
    lowest and highest strike it stays that of the last strike: the curve can rise there faster
    than any distribution allows, after which the probabilities no longer add up to 1.
    """
    deviation = float(
        _curve_volatility(np.array([0.0]), svi_parameters, time_to_expiration)[0]
    ) * np.sqrt(time_to_expiration)
    grid = np.linspace(quoted[0], quoted[-1], DISTANCE_GRID)
    smooth = _smooth_distance(quoted, distance, grid, SMILE_BANDWIDTH * deviation)
    nearest = np.clip(log_moneyness, quoted[0], quoted[-1])
    curve = _curve_volatility(nearest, svi_parameters, time_to_expiration)

    return np.maximum(curve + np.interp(nearest, grid, smooth), 1e-3)


def get_price_probability(
    price: float,
    volatility: pd.Series,
    svi_parameters: dict[str, float],
    forward_price: float,
    time_to_expiration: float,
    risk_aversion: float = 0.0,
) -> float:
    """
    Calculate the probability that the stock price is below a price at expiration, for an
    investor with a constant relative risk aversion who holds nothing but the stock.

    The formula is as follows:

        - Probability = E(I * S_T^g) / E(S_T^g)

    with $$S_T$$ the stock price at expiration, I equal to 1 when it is below the price K and 0
    otherwise, g the risk aversion and E the risk-neutral expectation under the smooth smile. The
    smile is the curve of `get_smooth_smile` plus the average distance of the quotes around each
    strike to it, as one curve can not follow every shape, such as that before an earnings report.
    With a risk aversion of 0 this is the risk-neutral probability, and with 1 the crash
    probability of Martin (2017), which follows from the put prices alone:

        - Probability = exp(r * T) * (K * Put Slope - Put Price) / F

    where the Put Slope is the change of the put price with the strike at K, F the forward price, r
    the continuously compounded risk free rate and T the time to expiration.

    For more information, see the following papers:

    - Martin, I. (2017). "What is the Expected Return on the Market?" The Quarterly Journal of
      Economics, 132(1), 367-433.

    Args:
        price (float): The price K.
        volatility (pd.Series): The volatility by strike, see `get_smooth_smile`.
        svi_parameters (dict[str, float]): The parameters of the smile, see `get_smooth_smile`.
        forward_price (float): The forward price of the underlying for the expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_aversion (float, optional): The relative risk aversion g. Defaults to 0.

    Returns:
        float: The probability.
    """

    deviation = float(
        _curve_volatility(np.array([0.0]), svi_parameters, time_to_expiration)[0]
    ) * np.sqrt(time_to_expiration)

    quoted = np.log(volatility.index.to_numpy(dtype=float) / forward_price)
    distance = volatility.to_numpy() - _curve_volatility(
        quoted, svi_parameters, time_to_expiration
    )

    def put_prices(strikes: np.ndarray) -> np.ndarray:
        smile = _smile_volatility(
            np.log(strikes), quoted, distance, svi_parameters, time_to_expiration
        )
        return _forward_prices(strikes, smile, time_to_expiration)[1]

    target = price / forward_price
    # The probability up to each strike is the slope of the put price; the steps between them
    # are the weights of the risk-neutral distribution.
    reach = max(12 * deviation, 2 * abs(np.log(target)))
    edges = np.exp(np.linspace(-reach, reach, 6001))
    step = edges * 0.02 * deviation
    below = (put_prices(edges + step) - put_prices(edges - step)) / (2 * step)
    middles = (edges[1:] + edges[:-1]) / 2
    weights = np.diff(below) * middles**risk_aversion
    total = np.concatenate([[0.0], np.cumsum(weights)])

    return float(np.clip(np.interp(target, edges, total) / total[-1], 0.0, 1.0))


def get_option_implied_return_terms(
    volatility: pd.Series,
    stock_price: float,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    risk_aversion: float = 1.0,
    price_change: float = 0.1,
) -> pd.Series:
    """
    Calculate the excess return, the volatility and the probabilities of a large fall and rise
    that an investor expects who holds the underlying at the option prices of one expiry.

    The formula is as follows:

        - SVIX = sqrt((E((S_T / F)^2) - 1) / T)
        - Expected Excess Return = exp(r * T) * (m_1 - 1) / T
        - Expected Volatility = exp(r * T) * sqrt((m_2 - m_1^2) / T)
        - m_n = E((S_T / F)^(g + n)) / E((S_T / F)^g)

    with $$S_T$$ the stock price at expiration, F the forward price, g the risk aversion, r the
    continuously compounded risk free rate, T the time to expiration, E the risk-neutral
    expectation from `get_power_moment` and $$m_n$$ the moments that the investor expects. An investor
    with a constant relative risk aversion who holds only the underlying weighs each outcome with
    $$S_T^g$$ compared to the option prices (Bliss and Panigirtzoglou, 2004). With a risk aversion of
    1 the Expected Excess Return is $$exp(r * T) * SVIX^2$$, the lower bound of Martin (2017).

    For more information, see the following papers:

    - Martin, I. (2017). "What is the Expected Return on the Market?" The Quarterly Journal of
      Economics, 132(1), 367-433.
    - Bliss, R.R. and Panigirtzoglou, N. (2004). "Option-Implied Risk Aversion Estimates." The
      Journal of Finance, 59(1), 407-446.

    Args:
        volatility (pd.Series): The volatility by strike, see `get_out_of_the_money_volatility`.
        stock_price (float): The price of the underlying.
        forward_price (float): The forward price of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration in years.
        risk_aversion (float, optional): The relative risk aversion g, from 0 to 10. Defaults to 1.
        price_change (float, optional): The fall and the rise of the stock price to give the
            probability of, between 0 and 1. Defaults to 0.1, for 10%.

    Returns:
        pd.Series: The SVIX, Expected Excess Return and Expected Volatility per year, the
        Probability of Fall and Probability of Rise, the same two in the Risk-Neutral
        distribution, and the number of Strikes used. The probabilities are NaN for a price
        beyond the lowest or highest strike, and everything is NaN without a smile.

    Raises:
        InvalidArgumentError: If the risk aversion or the price change is out of range.
    """
    validate_risk_aversion(risk_aversion)
    validate_price_change(price_change)
    inputs = {
        "stock_price": stock_price,
        "forward_price": forward_price,
        "time_to_expiration": time_to_expiration,
    }
    validate_numeric_inputs(risk_free_rate=risk_free_rate, **inputs)
    validate_positive_inputs(**inputs)

    kept, parameters = get_smooth_smile(volatility, forward_price, time_to_expiration)
    inputs_smile = kept, forward_price, time_to_expiration
    variance = get_power_moment(*inputs_smile, 2.0) - 1
    base, first, second = (
        get_power_moment(*inputs_smile, risk_aversion + order) for order in (0, 1, 2)
    )
    mean = first / base
    spread = second / base - mean**2
    growth = np.exp(risk_free_rate * time_to_expiration)

    def probability(price: float, aversion: float) -> float:
        if kept.empty or not kept.index[0] <= price <= kept.index[-1]:
            return np.nan
        return get_price_probability(
            price, kept, parameters, forward_price, time_to_expiration, aversion
        )

    fall, rise = stock_price * (1 - price_change), stock_price * (1 + price_change)

    return pd.Series(
        {
            "SVIX": np.sqrt(variance / time_to_expiration),
            "Expected Excess Return": growth * (mean - 1) / time_to_expiration,
            "Expected Volatility": growth * np.sqrt(spread / time_to_expiration),
            "Probability of Fall": probability(fall, risk_aversion),
            "Probability of Rise": 1 - probability(rise, risk_aversion),
            "Risk-Neutral Probability of Fall": probability(fall, 0.0),
            "Risk-Neutral Probability of Rise": 1 - probability(rise, 0.0),
            "Strikes": float(len(kept)),
        }
    )
