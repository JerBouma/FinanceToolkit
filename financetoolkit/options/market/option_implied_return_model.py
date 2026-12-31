"""Option Implied Return Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from financetoolkit.options.helpers import (
    validate_numeric_inputs,
    validate_positive_inputs,
)
from financetoolkit.options.market.market_metrics_model import (
    get_replicated_payoff,
)
from financetoolkit.options.pricing.american_model import get_qd_plus
from financetoolkit.options.pricing.black_scholes_model import get_black_scholes
from financetoolkit.options.volatility import svi_model
from financetoolkit.utilities.error_model import InvalidArgumentError

# The strikes per standard deviation of the return at which the smile is read, and the fewest
# in total, so that the payoffs are close to linear between two strikes.
STRIKES_PER_DEVIATION = 50
MINIMUM_GRID = 200

# A quote whose volatility lies further from the smooth smile than this many times the median
# distance is left out, unless it is within MINIMUM_DISTANCE (one volatility point).
OUTLIER_THRESHOLD = 6.0
MINIMUM_DISTANCE = 0.01

# The highest volatility that is searched for.
MAXIMUM_VOLATILITY = 10.0

# The highest relative risk aversion: beyond it the result rests on the prices of the few
# highest strikes.
MAXIMUM_RISK_AVERSION = 10.0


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
    price_option = get_qd_plus if american_option else get_black_scholes

    def solve(strike: float, market_price: float, put_option: bool) -> float:
        def error(volatility: float) -> float:
            return (
                float(
                    price_option(
                        stock_price,
                        strike,
                        risk_free_rate,
                        volatility,
                        time_to_expiration,
                        dividend_yield,
                        put_option=put_option,
                    )
                )
                - market_price
            )

        try:
            return brentq(error, 1e-3, MAXIMUM_VOLATILITY, xtol=1e-8)
        except ValueError:
            return np.nan

    volatility = {}
    for strike, prices in strip.iterrows():
        put_option = float(strike) <= forward_price
        price = float(prices["Put Price" if put_option else "Call Price"])
        if price > 0:
            volatility[float(strike)] = solve(float(strike), price, put_option)

    return pd.Series(volatility, dtype=float).dropna().sort_index()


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

    def fit(kept: pd.Series) -> dict[str, float]:
        log_moneyness = np.log(kept.index.to_numpy(dtype=float) / forward_price)
        variance = kept.to_numpy() ** 2 * time_to_expiration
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

    kept = volatility
    parameters: dict[str, float] = {}
    # Each round without the worst quotes gives a curve that the next ones stand out from.
    for _ in range(5):
        if len(kept) < fewest:
            return volatility.iloc[:0], {}
        parameters = fit(kept)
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


def get_price_probability(
    price: float,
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
    otherwise, g the risk aversion and E the risk-neutral expectation under the smooth smile.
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
        svi_parameters (dict[str, float]): The parameters of the smile, see `get_smooth_smile`.
        forward_price (float): The forward price of the underlying for the expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_aversion (float, optional): The relative risk aversion g. Defaults to 0.

    Returns:
        float: The probability.
    """

    def put_prices(strikes: np.ndarray) -> np.ndarray:
        smile = svi_model.get_svi_implied_volatility(
            np.log(strikes), time_to_expiration, **svi_parameters
        )
        return _forward_prices(strikes, np.asarray(smile), time_to_expiration)[1]

    level = svi_model.get_svi_implied_volatility(
        np.array([0.0]), time_to_expiration, **svi_parameters
    )
    deviation = float(np.asarray(level)[0]) * np.sqrt(time_to_expiration)
    target = price / forward_price
    # The probability up to each strike is the slope of the put price; the steps between them
    # are the weights of the risk-neutral distribution.
    reach = max(12 * deviation, 2 * abs(np.log(target)))
    edges = np.exp(np.linspace(-reach, reach, 6001))
    step = edges * 1e-4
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
            price, parameters, forward_price, time_to_expiration, aversion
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


def validate_risk_aversion(risk_aversion: float) -> None:
    """
    Refuse a relative risk aversion outside 0 to 10.

    Args:
        risk_aversion (float): The relative risk aversion.

    Raises:
        InvalidArgumentError: If it is not a number from 0 to 10.
    """
    if not 0 <= risk_aversion <= MAXIMUM_RISK_AVERSION:
        raise InvalidArgumentError(
            f"The risk_aversion must be a number from 0 to {MAXIMUM_RISK_AVERSION:g}, not "
            f"{risk_aversion!r}."
        )


def validate_price_change(price_change: float) -> None:
    """
    Refuse a price change that is not between 0 and 1.

    Args:
        price_change (float): The price change as a decimal.

    Raises:
        InvalidArgumentError: If it is not a number between 0 and 1.
    """
    if not 0 < price_change < 1:
        raise InvalidArgumentError(
            f"The price_change is a decimal between 0 and 1, 0.1 for 10%, not {price_change!r}."
        )
