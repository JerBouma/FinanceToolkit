"""Implied Dividend Model"""

__docformat__ = "google"

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares

from financetoolkit.options.helpers import (
    validate_numeric_inputs,
    validate_positive_inputs,
)
from financetoolkit.options.market.market_metrics_model import _two_sided_quotes
from financetoolkit.options.pricing import american_model
from financetoolkit.options.pricing.black_scholes_model import get_implied_volatility

# The strikes nearest to the stock price that an American expiry is solved at.
AMERICAN_STRIKES = 5

# How far the solved American prices may be from the market, as a fraction of the stock price.
PRICE_TOLERANCE = 1e-7

# The fewest strikes that show whether the quotes of a European expiry agree with each other.
EUROPEAN_STRIKES = 10


def get_paired_quotes(calls: pd.DataFrame, puts: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate the mid prices of the call and the put at every strike of one expiry at which
    both have a bid and an ask, with the uncertainty that the quotes leave.

    The last traded price is not used where a quote is missing: the call and the put would
    then be prices from different moments, and their difference moves with the stock.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Bid and Ask.
        puts (pd.DataFrame): The puts of the same expiry.

    Returns:
        pd.DataFrame: The Call Price, Put Price and Quote Uncertainty per strike in ascending
        order. The Quote Uncertainty is half the bid-ask spread of the call plus half that of
        the put: how far the difference of the two prices can be from that of the mid prices.
    """
    sides = {}
    for name, chain in (("Call", calls), ("Put", puts)):
        bid, ask, quoted = _two_sided_quotes(chain)
        sides[f"{name} Price"] = ((bid + ask) / 2)[quoted].groupby(level=0).mean()
        sides[f"{name} Spread"] = ((ask - bid) / 2)[quoted].groupby(level=0).mean()

    paired = pd.DataFrame(sides, dtype=float).dropna().sort_index()
    paired["Quote Uncertainty"] = paired["Call Spread"] + paired["Put Spread"]

    return paired[["Call Price", "Put Price", "Quote Uncertainty"]]


def get_implied_discount_factor(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    quote_uncertainty: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """
    Calculate the discount factor and the present value of the forward price that the prices
    of European calls and puts of one expiry imply, from put-call parity alone.

    The formula is as follows:

        - C(K) - P(K) = A - D * K
        - B_ij = (P(K_j) - C(K_j) - P(K_i) + C(K_i)) / (K_j - K_i)
        - A_i = C(K_i) - P(K_i) + D * K_i

    where $$C(K)$$ and $$P(K)$$ are the call and put price at strike K, D is the discount factor, the
    median of $$B_ij$$ over every pair of strikes, and A the present value of the forward price, the
    median of $$A_i$$ over every strike. Each pair of strikes is a box spread: it pays $$K_j - K_i$$ whatever the
    stock does. The median of the slopes is the estimator of Theil and Sen, which van Binsbergen,
    Diamond and Grotteria (2022) use.

    A chain can hold quotes that nobody has updated for months. A first line through all strikes,
    with the repeated medians of Siegel (1982) that up to half of the strikes can not move far,
    therefore selects the strikes that agree with it within their own bid-ask spreads, and the
    formula uses those. When fewer than half agree, the quotes are not from one moment and give no
    rate.

    For more information, see the following papers:

    - van Binsbergen, J.H., Diamond, W.F. and Grotteria, M. (2022). "Risk-Free Interest Rates."
      Journal of Financial Economics, 143(1), 1-29.
    - Siegel, A.F. (1982). "Robust Regression Using Repeated Medians." Biometrika, 69(1), 242-244.

    Args:
        strike_prices (np.ndarray): The strikes, each of them once.
        call_prices (np.ndarray): The call price at each strike.
        put_prices (np.ndarray): The put price at each strike.
        quote_uncertainty (np.ndarray): Half the bid-ask spread of the call plus half that of the
            put at each strike.

    Returns:
        tuple[float, float, np.ndarray]: The discount factor, the present value of the forward
        price and whether each strike is used. The first two are NaN with fewer than ten strikes,
        when fewer than half of them agree or without a positive discount factor.
    """
    strikes = np.asarray(strike_prices, dtype=float)
    difference = np.asarray(call_prices, dtype=float) - np.asarray(
        put_prices, dtype=float
    )
    # Prices without any spread still differ by their rounding.
    allowed = np.asarray(quote_uncertainty, dtype=float) + 1e-6 * strikes
    nothing = np.nan, np.nan, np.zeros(strikes.size, dtype=bool)
    if strikes.size < EUROPEAN_STRIKES:
        return nothing

    gaps = strikes[:, None] - strikes
    np.fill_diagonal(gaps, np.nan)
    slopes = (difference - difference[:, None]) / gaps
    first_discount = np.median(np.nanmedian(slopes, axis=1))
    first_value = np.median(difference + first_discount * strikes)
    used = np.abs(difference - first_value + first_discount * strikes) <= allowed
    if used.sum() < max(strikes.size / 2, 2):
        return nothing

    pairs = np.triu(np.outer(used, used), k=1)
    discount = float(np.median(slopes[pairs]))
    if not discount > 0:
        return nothing

    return discount, float(np.median((difference + discount * strikes)[used])), used


def _solve_dividend_and_volatility(
    price: Callable[[float, float, bool], float],
    call_price: float,
    put_price: float,
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
) -> tuple[float, float]:
    """
    The present value of the dividends and the volatility at which an American call and put with
    the same strike are both worth their market price.

    Args:
        price (Callable[[float, float, bool], float]): The American price by the present value of
            the dividends as a fraction of the stock price, the volatility and whether it is a put.
        call_price (float): The market price of the call.
        put_price (float): The market price of the put.
        stock_price (float): The price of the underlying.
        strike_price (float): The strike.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration in years.

    Returns:
        tuple[float, float]: The present value of the dividends as a fraction of the stock price
        and the volatility, NaN when none give both prices.
    """
    inputs = {
        "call_price": call_price,
        "put_price": put_price,
        "stock_price": stock_price,
        "strike_price": strike_price,
        "time_to_expiration": time_to_expiration,
    }
    validate_numeric_inputs(risk_free_rate=risk_free_rate, **inputs)
    validate_positive_inputs(**inputs)
    if not np.isfinite([risk_free_rate, *inputs.values()]).all():
        return np.nan, np.nan
    # An option at its exercise value would be exercised at any low enough volatility.
    call_time_value = call_price - max(stock_price - strike_price, 0)
    put_time_value = put_price - max(strike_price - stock_price, 0)
    if min(call_time_value, put_time_value) <= 0:
        return np.nan, np.nan

    put_is_out = strike_price <= stock_price
    out_price, in_price = (
        (put_price, call_price) if put_is_out else (call_price, put_price)
    )

    # Start from put-call parity and from the European volatility of the out-of-the-money
    # option, which the right to exercise early changes least.
    carried = (
        call_price
        - put_price
        + strike_price * np.exp(-risk_free_rate * time_to_expiration)
    )
    parity = 1 - carried / stock_price
    root_time = np.sqrt(time_to_expiration)
    volatility = (
        get_implied_volatility(
            market_price=out_price,
            stock_price=stock_price,
            strike_price=strike_price,
            risk_free_rate=risk_free_rate,
            time_to_expiration=time_to_expiration,
            dividend_yield=-np.log1p(-parity) / time_to_expiration,
            put_option=put_is_out,
        )
        if parity < 1
        else np.nan
    )
    if not volatility > 0:
        return np.nan, np.nan
    start = np.array([parity, np.log(volatility * root_time)])

    def errors(unknowns: np.ndarray) -> list[float]:
        volatility = float(np.exp(unknowns[1]) / root_time)
        return [
            (price(float(unknowns[0]), volatility, put_option) - market) / stock_price
            for put_option, market in ((False, call_price), (True, put_price))
        ]

    # The bounds keep the search away from dividends and volatilities that no option has.
    solution = least_squares(
        errors,
        start,
        bounds=(start - [0.5, 3], start + [0.5, 3]),
        diff_step=1e-4,
        x_scale=[0.01, 0.1],
        xtol=1e-12,
        ftol=1e-15,
        gtol=1e-15,
    )
    if np.max(np.abs(solution.fun)) <= PRICE_TOLERANCE:
        return float(solution.x[0]), float(np.exp(solution.x[1]) / root_time)

    # The search stops where the in-the-money option is exercised at once, as its price does not
    # move there. One unknown at a time gets past that: the volatility from the out-of-the-money
    # option, then the dividends from the other.
    def volatility_at(fraction: float) -> float:
        return brentq(
            lambda deviation: (
                price(fraction, deviation / root_time, put_is_out) - out_price
            ),
            np.exp(start[1] - 1.5),
            np.exp(start[1] + 1.5),
            xtol=1e-10,
        )

    def error_at(fraction: float) -> float:
        deviation = volatility_at(fraction)
        return price(fraction, deviation / root_time, not put_is_out) - in_price

    try:
        fraction = brentq(error_at, parity - 0.1, parity + 0.1, xtol=1e-9)
        deviation = volatility_at(fraction)
    except ValueError:
        return np.nan, np.nan

    return float(fraction), float(deviation / root_time)


def get_american_implied_dividends(
    call_price: float,
    put_price: float,
    stock_price: float,
    strike_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    dividend_times: list[float] | np.ndarray | None = None,
    dividend_amounts: list[float] | np.ndarray | None = None,
) -> tuple[float, float]:
    """
    Calculate the present value of the dividends up to expiration and the volatility at which an
    American call and an American put with the same strike are both worth their market price.

    The formula is as follows:

        - C(S, K, r, D, sigma, T) = Call Price
        - P(S, K, r, D, sigma, T) = Put Price

    solved for the dividends D and the volatility $$sigma$$, with C and P the American prices, S the
    stock price, K the strike, r the interest rate and T the time to expiration. Put-call parity
    does not hold for American options, as the right to exercise early is worth more for one than
    for the other. Both prices contain it here.

    That right depends on the dates of the dividends. With expected dividends their dates and
    proportions are used, and all amounts are multiplied by the same number until both prices are
    met (see `get_american_cash_dividends`). Without them the dividends are a continuous yield (see
    `get_qd_plus`), which fits what a stock without dividends has instead: a fee for borrowing it.

    Args:
        call_price (float): The price of the American call.
        put_price (float): The price of the American put with the same strike.
        stock_price (float): The price of the underlying.
        strike_price (float): The strike of both options.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration in years.
        dividend_times (list[float] | np.ndarray | None, optional): The expected ex-dividend dates
            in years from now. Defaults to None, a continuous yield.
        dividend_amounts (list[float] | np.ndarray | None, optional): The expected dividend per
            share on each date. Defaults to None, a continuous yield.

    Returns:
        tuple[float, float]: The present value of the dividends per share, negative when the
        prices imply a cost of holding the stock below the interest rate, and the volatility.
        NaN when nothing gives both prices, such as when an option is worth no more than
        exercising it today.

    Raises:
        TypeError: If an input is not a number.
        ValueError: If a price, the strike or the time is not positive, or the dates and amounts
            differ in length.
    """
    times, amounts = american_model._dividends_before_expiration(
        [] if dividend_times is None else dividend_times,
        [] if dividend_amounts is None else dividend_amounts,
        time_to_expiration,
    )
    present_value = float(amounts @ np.exp(-risk_free_rate * times))

    def price(fraction: float, volatility: float, put_option: bool) -> float:
        if present_value > 0:
            return american_model._american_cash_dividends(
                stock_price,
                strike_price,
                risk_free_rate,
                volatility,
                time_to_expiration,
                times,
                amounts * fraction * stock_price / present_value,
                put_option,
            )
        return float(
            american_model.get_qd_plus(
                stock_price,
                strike_price,
                risk_free_rate,
                volatility,
                time_to_expiration,
                -np.log1p(-fraction) / time_to_expiration,
                put_option=put_option,
            )
        )

    fraction, volatility = _solve_dividend_and_volatility(
        price,
        call_price,
        put_price,
        stock_price,
        strike_price,
        risk_free_rate,
        time_to_expiration,
    )
    return fraction * stock_price, volatility


def get_implied_dividend_terms(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    american_option: bool = True,
    dividend_times: list[float] | np.ndarray | None = None,
    dividend_amounts: list[float] | np.ndarray | None = None,
) -> pd.Series:
    """
    Calculate the dividends, the forward price and, for European options, the interest rate
    that the option prices of one expiry imply.

    The formula is as follows:

        - European Interest Rate = -ln(D) / T
        - European Implied Dividends = S - A
        - Forward Price = (S - Implied Dividends) * exp(Interest Rate * T)
        - Implied Dividend Yield = -ln(1 - Implied Dividends / S) / T

    where S is the stock price, T the time to expiration and D and A the discount factor and the
    present value of the forward price from `get_implied_discount_factor`. For American options the
    interest rate is given and the Implied Dividends are the median of
    `get_american_implied_dividends` over the five strikes nearest to the stock price.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Bid and Ask.
        puts (pd.DataFrame): The puts of the same expiry.
        stock_price (float): The price of the underlying.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate, only used for American
            options.
        american_option (bool, optional): Whether the options can be exercised early. Defaults to
            True.
        dividend_times (list[float] | np.ndarray | None, optional): The expected ex-dividend dates
            in years from now. Defaults to None, no expected dividends.
        dividend_amounts (list[float] | np.ndarray | None, optional): The expected dividend per
            share on each date. Defaults to None, no expected dividends.

    Returns:
        pd.Series: The Stock Price, Forward Price, Interest Rate, Implied Dividends (their present
        value), Implied Dividend Yield, Quote Uncertainty (the smallest of the strikes used) and
        Strikes (their number). The implied values are NaN without enough quotes.
    """
    quotes = get_paired_quotes(calls, puts)
    dividends, rate = np.nan, np.nan

    if american_option:
        rate = risk_free_rate
        distance = np.abs(quotes.index.to_numpy(dtype=float) - stock_price)
        quotes = quotes.iloc[
            np.sort(np.argsort(distance, kind="stable")[:AMERICAN_STRIKES])
        ]
        solved = pd.Series(
            [
                get_american_implied_dividends(
                    float(row["Call Price"]),
                    float(row["Put Price"]),
                    stock_price,
                    float(strike),
                    risk_free_rate,
                    time_to_expiration,
                    dividend_times,
                    dividend_amounts,
                )[0]
                for strike, row in quotes.iterrows()
            ],
            index=quotes.index,
            dtype=float,
        ).dropna()
        quotes = quotes.loc[solved.index]
        if len(solved):
            dividends = float(solved.median())
    else:
        discount, present_value, used = get_implied_discount_factor(
            quotes.index.to_numpy(dtype=float),
            quotes["Call Price"].to_numpy(),
            quotes["Put Price"].to_numpy(),
            quotes["Quote Uncertainty"].to_numpy(),
        )
        quotes = quotes.loc[used]
        rate = -np.log(discount) / time_to_expiration
        dividends = stock_price - present_value

    return pd.Series(
        {
            "Stock Price": stock_price,
            "Forward Price": (stock_price - dividends)
            * np.exp(rate * time_to_expiration),
            "Interest Rate": rate,
            "Implied Dividends": dividends,
            "Implied Dividend Yield": (
                -np.log1p(-dividends / stock_price) / time_to_expiration
            ),
            "Quote Uncertainty": quotes["Quote Uncertainty"].min(),
            "Strikes": float(len(quotes)),
        }
    )
