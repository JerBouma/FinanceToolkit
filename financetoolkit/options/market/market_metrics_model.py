"""Option Market Metrics Model"""

__docformat__ = "google"

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.special import ive

from financetoolkit.options.greeks import greeks_model
from financetoolkit.options.pricing import black_scholes_model
from financetoolkit.utilities import logger_model
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

logger = logger_model.get_logger()

# One option contract covers one hundred shares.
CONTRACT_SIZE = 100

# The delta that defines the wings of the volatility skew.
SKEW_DELTA = 0.25

# The delta of the far wings, further in the tails than the 25-delta options.
TAIL_DELTA = 0.10

# The expiries used have at least a week to expiration; the Cboe uses the Friday expiries
# between 23 and 37 days away for the VIX.
MINIMUM_DAYS = 7


def get_mid_prices(chain: pd.DataFrame) -> pd.Series:
    """
    Calculate the price of every option: the middle of the bid and ask when both are quoted,
    the last traded price otherwise (e.g. outside market hours, when quotes are zero) for an
    option that is still held or traded, which has an open interest or a volume above zero.

    An option without a two-sided quote, open interest or volume has no price: its last
    trade can be weeks old, from when the underlying stood elsewhere, and solving an implied
    volatility from it gives values such as 276% that the market does not quote.

    Args:
        chain (pd.DataFrame): The options of one expiry, indexed by strike, with Bid, Ask and
            Last Price columns, and the Volume and Open Interest columns of the chain. A chain
            without both of these keeps the last traded price wherever there is no quote.

    Returns:
        pd.Series: The price per strike, NaN for an option without a quote or activity.
    """
    bid, ask, quoted = _two_sided_quotes(chain)
    last = pd.to_numeric(chain.get("Last Price"), errors="coerce")

    activity = [
        pd.to_numeric(chain[column], errors="coerce") > 0
        for column in ("Volume", "Open Interest")
        if column in chain.columns
    ]
    if activity:
        last = last.where(np.logical_or.reduce(activity))

    return ((bid + ask) / 2).where(quoted, last)


def get_chain_implied_volatility(
    chain: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> pd.Series:
    """
    Calculate the implied volatility of every option of one expiry: the volatility at which
    the Black-Scholes price equals the option's mid price (see `get_mid_prices`), with the
    continuously compounded risk free rate and dividend yield, as `get_implied_volatility` of
    the Options module solves it. Where the price admits no solution (no quote, or a price
    outside the no-arbitrage bounds), the implied volatility the source quotes is kept.

    Args:
        chain (pd.DataFrame): The options of one expiry, indexed by strike, with the Bid,
            Ask, Last Price and Implied Volatility columns.
        stock_price (float): The price of the underlying.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        dividend_yield (float, optional): The continuously compounded dividend yield.
            Defaults to 0.
        put_option (bool, optional): Whether the chain holds puts. Defaults to False.

    Returns:
        pd.Series: The implied volatility per option, on the index of the chain.
    """
    solved = pd.Series(
        [
            (
                black_scholes_model.get_implied_volatility(
                    market_price=float(price),
                    stock_price=float(stock_price),
                    strike_price=float(strike),
                    risk_free_rate=float(risk_free_rate),
                    time_to_expiration=float(time_to_expiration),
                    dividend_yield=float(dividend_yield),
                    put_option=put_option,
                )
                if pd.notna(price)
                else np.nan
            )
            for strike, price in get_mid_prices(chain).items()
        ],
        index=chain.index,
        dtype=float,
    )
    if "Implied Volatility" not in chain:
        return solved
    return solved.fillna(pd.to_numeric(chain["Implied Volatility"], errors="coerce"))


def _two_sided_quotes(chain: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """The bid and ask of every option and whether both are quoted: above zero, the ask at or above the bid."""  # noqa: E501
    bid = pd.to_numeric(chain.get("Bid"), errors="coerce")
    ask = pd.to_numeric(chain.get("Ask"), errors="coerce")
    return bid, ask, (bid > 0) & (ask > 0) & (ask >= bid)


def _positive_volatility(chain: pd.DataFrame) -> pd.Series:
    """The quoted implied volatilities above zero, averaged per strike."""
    volatility = pd.to_numeric(chain["Implied Volatility"], errors="coerce")
    return volatility[volatility > 0].groupby(level=0).mean()


def get_put_call_ratio(calls: pd.DataFrame, puts: pd.DataFrame) -> pd.Series:
    """
    Calculate the put-call ratio by volume and by open interest: how many puts are traded or
    held per call.

    A ratio above one means more puts than calls are traded or held, usually read as hedging
    demand or bearish sentiment.

    Args:
        calls (pd.DataFrame): The calls of one expiry, with Volume and Open Interest columns.
        puts (pd.DataFrame): The puts of the same expiry.

    Returns:
        pd.Series: The Call Volume, Put Volume, Volume Put-Call Ratio, Call Open Interest,
        Put Open Interest and Open Interest Put-Call Ratio.
    """

    def total(chain: pd.DataFrame, column: str) -> float:
        return float(pd.to_numeric(chain[column], errors="coerce").sum())

    call_volume, put_volume = total(calls, "Volume"), total(puts, "Volume")
    call_interest = total(calls, "Open Interest")
    put_interest = total(puts, "Open Interest")

    return pd.Series(
        {
            "Call Volume": call_volume,
            "Put Volume": put_volume,
            "Volume Put-Call Ratio": (
                put_volume / call_volume if call_volume else np.nan
            ),
            "Call Open Interest": call_interest,
            "Put Open Interest": put_interest,
            "Open Interest Put-Call Ratio": (
                put_interest / call_interest if call_interest else np.nan
            ),
        }
    )


def get_max_pain(calls: pd.DataFrame, puts: pd.DataFrame) -> float:
    """
    Calculate the max pain strike: the expiry price at which the options outstanding would
    pay their holders the least, the sum over all calls of OI x max(S - K, 0) and over all
    puts of OI x max(K - S, 0) being smallest.

    Some traders expect the price to gravitate there as expiry nears.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Open Interest.
        puts (pd.DataFrame): The puts of the same expiry.

    Returns:
        float: The max pain strike, or NaN when there is no open interest.
    """
    call_interest = pd.to_numeric(calls["Open Interest"], errors="coerce").fillna(0)
    put_interest = pd.to_numeric(puts["Open Interest"], errors="coerce").fillna(0)
    strikes = np.unique(np.concatenate([call_interest.index, put_interest.index]))

    if call_interest.sum() + put_interest.sum() == 0:
        return np.nan

    call_strikes = call_interest.index.to_numpy(dtype=float)
    put_strikes = put_interest.index.to_numpy(dtype=float)
    payout = [
        float(
            (call_interest.to_numpy() * np.maximum(price - call_strikes, 0)).sum()
            + (put_interest.to_numpy() * np.maximum(put_strikes - price, 0)).sum()
        )
        for price in strikes
    ]

    return float(strikes[int(np.argmin(payout))])


def get_max_pain_distance(
    calls: pd.DataFrame, puts: pd.DataFrame, stock_price: float
) -> pd.Series:
    """
    Calculate the max pain strike of one expiry and how far it lies from the stock price.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Open Interest.
        puts (pd.DataFrame): The puts of the same expiry.
        stock_price (float): The price of the underlying.

    Returns:
        pd.Series: The Max Pain strike, the Stock Price and the Distance to Max Pain as a
        fraction of the price.
    """
    max_pain = get_max_pain(calls, puts)
    return pd.Series(
        {
            "Max Pain": max_pain,
            "Stock Price": stock_price,
            "Distance to Max Pain": max_pain / stock_price - 1,
        }
    )


def get_gamma_exposure(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
) -> pd.DataFrame:
    """
    Calculate the dealer gamma exposure per strike: the dollar amount of shares market
    makers would have to buy or sell for a 1% move in the underlying to stay delta-hedged,
    assuming they are long the calls and short the puts that investors trade (the common
    convention). The exposure is positive for calls and negative for puts (Sign is 1 for a call and -1 for a
    put), with 100 shares per contract and a 1% move. The formula is as follows:

        - Gamma Exposure = Sign * Gamma * Open Interest * 100 * Price^2 * 0.01

    Positive total exposure means dealers trade
    against moves, which dampens volatility; negative exposure means they trade with it.

    For more information, see the following sources:

    - SqueezeMetrics (2017). "Gamma Exposure (GEX)." White paper.
    - Perfiliev, S. (2021). "How to Calculate Gamma Exposure (GEX) and Zero Gamma Level."
      https://perfiliev.com/blog/how-to-calculate-gamma-exposure-and-zero-gamma-level/

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Open Interest
            and Implied Volatility.
        puts (pd.DataFrame): The puts of the same expiry.
        stock_price (float): The price of the underlying.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The risk free rate.
        dividend_yield (float, optional): The dividend yield. Defaults to 0.

    Returns:
        pd.DataFrame: The Call, Put and Net Gamma Exposure per strike.
    """

    def exposure(chain: pd.DataFrame, sign: int) -> pd.Series:
        volatility = pd.to_numeric(chain["Implied Volatility"], errors="coerce")
        interest = pd.to_numeric(chain["Open Interest"], errors="coerce").fillna(0)
        valid = volatility > 0
        strikes = chain.index.to_numpy(dtype=float)
        gamma = np.where(
            valid,
            greeks_model.get_gamma(
                stock_price=float(stock_price),
                strike_price=strikes,
                time_to_expiration=float(time_to_expiration),
                risk_free_rate=float(risk_free_rate),
                volatility=volatility.where(valid, 1.0).to_numpy(dtype=float),
                dividend_yield=float(dividend_yield),
            ),
            0.0,
        )
        values = (
            sign * gamma * interest.to_numpy() * CONTRACT_SIZE * stock_price**2 * 0.01
        )
        return pd.Series(values, index=chain.index).groupby(level=0).sum()

    call_exposure = exposure(calls, 1)
    put_exposure = exposure(puts, -1)
    table = pd.DataFrame(
        {"Call Gamma Exposure": call_exposure, "Put Gamma Exposure": put_exposure}
    ).fillna(0)
    table["Net Gamma Exposure"] = (
        table["Call Gamma Exposure"] + table["Put Gamma Exposure"]
    )
    table.index.name = "Strike Price"

    return table.sort_index()


def get_gamma_flip(
    expiries: list[tuple[pd.DataFrame, pd.DataFrame, float]],
    stock_price: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    price_range: float = 0.2,
    points: int = 201,
) -> float:
    """
    Calculate the gamma flip point: the price of the underlying at which the total dealer
    gamma exposure over all expiries changes sign, found by recalculating the exposure over
    a range of prices.

    Above it dealers dampen moves, below it they amplify them.

    Args:
        expiries (list[tuple[pd.DataFrame, pd.DataFrame, float]]): Per expiry the calls, the
            puts and the time to expiration in years.
        stock_price (float): The price of the underlying.
        risk_free_rate (float): The risk free rate.
        dividend_yield (float, optional): The dividend yield. Defaults to 0.
        price_range (float, optional): How far around the current price to search, as a
            fraction. Defaults to 0.2.
        points (int, optional): The number of prices to evaluate. Defaults to 201.

    Returns:
        float: The price where the exposure crosses zero closest to the current price, or
        NaN when it does not cross within the range.
    """
    prices = np.linspace(
        stock_price * (1 - price_range), stock_price * (1 + price_range), points
    )
    # The exposure of get_gamma_exposure summed over the strikes, for every price (rows) at once.
    totals = np.zeros(points)
    for calls, puts, time in expiries:
        for chain, sign in ((calls, 1), (puts, -1)):
            volatility = pd.to_numeric(
                chain["Implied Volatility"], errors="coerce"
            ).to_numpy(dtype=float)
            interest = pd.to_numeric(chain["Open Interest"], errors="coerce").to_numpy(
                dtype=float
            )
            held = (volatility > 0) & (interest > 0)
            if not held.any():
                continue
            gamma = greeks_model.get_gamma(
                stock_price=prices[:, None],
                strike_price=chain.index.to_numpy(dtype=float)[held],
                time_to_expiration=float(time),
                risk_free_rate=float(risk_free_rate),
                volatility=volatility[held],
                dividend_yield=float(dividend_yield),
            )
            totals += sign * np.nansum(gamma * interest[held], axis=1)
    totals *= CONTRACT_SIZE * prices**2 * 0.01
    crossings = np.where(np.diff(np.sign(totals)) != 0)[0]

    if crossings.size == 0:
        return np.nan

    # Linear interpolation between the two prices around each crossing.
    flips: list[float] = [
        float(
            prices[i]
            - totals[i] * (prices[i + 1] - prices[i]) / (totals[i + 1] - totals[i])
        )
        for i in crossings
    ]
    return min(flips, key=lambda flip: abs(flip - stock_price))


def get_at_the_money_volatility(
    calls: pd.DataFrame, puts: pd.DataFrame, stock_price: float
) -> float:
    """
    Calculate the at-the-money implied volatility: the implied volatility of calls and puts
    interpolated at the current price and averaged.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        stock_price (float): The price of the underlying.

    Returns:
        float: The at-the-money implied volatility, or NaN.
    """
    values = []
    for chain in (calls, puts):
        volatility = _positive_volatility(chain).sort_index()
        if len(volatility) >= 2:  # noqa: PLR2004
            values.append(
                float(
                    np.interp(
                        stock_price,
                        volatility.index.to_numpy(dtype=float),
                        volatility.to_numpy(),
                    )
                )
            )
    return float(np.mean(values)) if values else np.nan


def get_delta_volatility(
    chain: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    delta: float = SKEW_DELTA,
    put_option: bool = False,
) -> float:
    """
    Calculate the implied volatility at a given delta: the volatility of the call or put of
    one expiry whose Black-Scholes delta, in absolute terms, equals `delta`, the way the
    volatility smile is quoted in the currency market and compared across underlyings.

    The formula for the delta of each option is as follows:

    - d_1 = (ln(S / K) + (r - q + sigma^2 / 2) * T) / (sigma * sqrt(T))
    - Call Delta = exp(-q * T) * N(d_1)
    - Put Delta = -exp(-q * T) * N(-d_1)

    with S the stock price, K the strike, r the continuously compounded risk free rate, q
    the continuously compounded dividend yield, T the time to expiration in years and σ the
    option's own implied volatility (the spot delta, with the dividend discount, not the
    forward delta). The implied volatility at exactly `delta` is interpolated linearly in
    delta between the two quoted strikes around it, not read from a fitted smile. Far from the
    stock price a last trade of weeks ago can give an option the same delta once more, so the two
    strikes closest to the stock price are used.

    For more information, see the following book:

    - Clark, I. J. (2011). "Foreign Exchange Option Pricing: A Practitioner's Guide." Wiley,
      chapter 3 on delta conventions and the volatility smile quoted by delta.

    Args:
        chain (pd.DataFrame): The calls or the puts of one expiry, indexed by strike, with an
            Implied Volatility column (decimals).
        stock_price (float): The price of the underlying.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        dividend_yield (float, optional): The continuously compounded dividend yield.
            Defaults to 0.
        delta (float, optional): The absolute delta, between 0 and 1. Defaults to 0.25.
        put_option (bool, optional): Whether the chain holds puts. Defaults to False.

    Returns:
        float: The implied volatility at the delta (decimal), NaN when fewer than two strikes
        have an implied volatility or the quoted deltas do not reach `delta`.

    Notes:
    - Strikes quoted more than once are averaged first, and an implied volatility of zero
      counts as missing.
    - Linear interpolation in delta is exact when the quotes are dense around the delta;
      between strikes far apart it differs from interpolating a fitted smile (such as
      `get_svi_implied_volatility`) by the curvature of the smile between them.

    As an example:

    ```python
    import numpy as np
    import pandas as pd

    from financetoolkit.options.market import market_metrics_model

    strikes = np.arange(80.0, 121.0, 2.5)
    puts = pd.DataFrame(
        {"Implied Volatility": 0.2 + 0.004 * (100 - strikes)},
        index=pd.Index(strikes, name="Strike Price"),
    )

    market_metrics_model.get_delta_volatility(
        puts, 100, 30 / 365, 0.04, delta=0.25, put_option=True
    )
    ```

    Which returns:

    ```
    0.21465437641945903
    ```
    """
    volatility = _positive_volatility(chain)
    if len(volatility) < 2:  # noqa: PLR2004
        return np.nan
    strikes = volatility.index.to_numpy(dtype=float)
    option_delta = np.abs(
        greeks_model.get_delta(
            stock_price=float(stock_price),
            strike_price=strikes,
            time_to_expiration=float(time_to_expiration),
            risk_free_rate=float(risk_free_rate),
            volatility=volatility.to_numpy(dtype=float),
            dividend_yield=float(dividend_yield),
            put_option=put_option,
        )
    )
    volatility = volatility.to_numpy(dtype=float)
    around = np.flatnonzero(
        (np.minimum(option_delta[:-1], option_delta[1:]) <= delta)
        & (np.maximum(option_delta[:-1], option_delta[1:]) >= delta)
    )
    if around.size == 0:
        return np.nan
    distance = np.abs((strikes[around] + strikes[around + 1]) / 2 - stock_price)
    lower = around[np.argmin(distance)]
    pair = np.array([lower, lower + 1])
    pair = pair[np.argsort(option_delta[pair])]
    return float(np.interp(delta, option_delta[pair], volatility[pair]))


def get_volatility_skew(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    stock_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    deltas: list[float] | None = None,
) -> pd.Series:
    """
    Calculate the volatility skew of one expiry: how much more the market pays for downside
    than for upside protection (the risk reversal) and how much both tails cost relative to
    the centre (the butterfly), measured on the 25-delta and 10-delta options.

    The formula for each delta $$Delta$$ (25 for 0.25) is as follows, with $$IV_Call(Delta)$$ and
    $$IV_Put(Delta)$$ the implied volatility of the $$Delta$$-delta call and put and ATM IV the
    at-the-money volatility:

    - Risk Reversal(Delta) = IV_Call(Delta) - IV_Put(Delta)
    - Butterfly(Delta) = (IV_Call(Delta) + IV_Put(Delta)) / 2 - ATM IV

    $$Risk Reversal(Delta)$$ and $$Butterfly(Delta)$$ are the $$Delta$$-Delta Risk Reversal and Butterfly.

    The risk reversal is negative when puts are dearer than calls, the usual case for
    equities as investors pay for crash protection; the butterfly is the curvature of the
    smile, the price of tail risk on both sides (the "smile strangle" of the currency
    market, not the broker-quoted market strangle). The 10-delta options lie further in the
    tails, so their risk reversal and butterfly show the crash premium and the cost of
    tail protection that the 25-delta options only partly reflect.

    The volatilities at each delta come from `get_delta_volatility`: the Black-Scholes spot
    delta of each option from its own implied volatility, with the continuously compounded
    risk free rate and dividend yield, interpolated linearly in delta. The at-the-money
    volatility is that of calls and puts interpolated at the stock price and averaged (see
    `get_at_the_money_volatility`), not the delta-neutral straddle of the currency market.

    For more information, see the following books:

    - Gatheral, J. (2006). "The Volatility Surface: A Practitioner's Guide." Wiley.
    - Clark, I. J. (2011). "Foreign Exchange Option Pricing: A Practitioner's Guide." Wiley.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        stock_price (float): The price of the underlying.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        dividend_yield (float, optional): The continuously compounded dividend yield.
            Defaults to 0.
        deltas (list[float] | None, optional): The absolute deltas of the wings, each
            between 0 and 0.5. Defaults to None, which uses 0.25 and 0.10.

    Returns:
        pd.Series: Per delta the Put Volatility, then the At-the-Money Volatility, per delta
        the Call Volatility, and per delta the Risk Reversal and Butterfly (decimals), such as
        "25-Delta Put Volatility" and "10-Delta Butterfly". NaN for a delta the quoted
        strikes do not reach.

    As an example:

    ```python
    import numpy as np
    import pandas as pd

    from financetoolkit.options.market import market_metrics_model

    strikes = np.arange(70.0, 131.0, 2.5)
    smile = pd.DataFrame(
        {"Implied Volatility": 0.2 + 0.003 * (100 - strikes) + 0.0001 * (strikes - 100) ** 2},
        index=pd.Index(strikes, name="Strike Price"),
    )

    market_metrics_model.get_volatility_skew(smile, smile, 100, 30 / 365, 0.04).round(4)
    ```

    Which returns:

    |                          |       0 |
    |:-------------------------|--------:|
    | 25-Delta Put Volatility  |  0.2123 |
    | 10-Delta Put Volatility  |  0.2284 |
    | At-the-Money Volatility  |  0.2    |
    | 25-Delta Call Volatility |  0.1891 |
    | 10-Delta Call Volatility |  0.1832 |
    | 25-Delta Risk Reversal   | -0.0232 |
    | 25-Delta Butterfly       |  0.0007 |
    | 10-Delta Risk Reversal   | -0.0452 |
    | 10-Delta Butterfly       |  0.0058 |
    """
    deltas = [SKEW_DELTA, TAIL_DELTA] if deltas is None else list(deltas)
    for delta in deltas:
        if not 0 < delta < 0.5:  # noqa: PLR2004
            raise InvalidArgumentError(
                f"Each delta of the volatility skew lies between 0 and 0.5, not {delta}. "
                "Pass for example deltas=[0.25, 0.10]."
            )
    inputs = (stock_price, time_to_expiration, risk_free_rate, dividend_yield)
    labels = [f"{delta * 100:g}-Delta" for delta in deltas]
    put_wings = [get_delta_volatility(puts, *inputs, delta, True) for delta in deltas]
    call_wings = [
        get_delta_volatility(calls, *inputs, delta, False) for delta in deltas
    ]
    at_the_money = get_at_the_money_volatility(calls, puts, stock_price)

    skew = {
        f"{label} Put Volatility": put_wing
        for label, put_wing in zip(labels, put_wings, strict=True)
    }
    skew["At-the-Money Volatility"] = at_the_money
    skew.update(
        {
            f"{label} Call Volatility": call_wing
            for label, call_wing in zip(labels, call_wings, strict=True)
        }
    )
    for label, put_wing, call_wing in zip(labels, put_wings, call_wings, strict=True):
        skew[f"{label} Risk Reversal"] = call_wing - put_wing
        skew[f"{label} Butterfly"] = (call_wing + put_wing) / 2 - at_the_money

    return pd.Series(skew)


def get_implied_correlation(
    index_volatility: float | pd.Series,
    member_volatilities: pd.Series | pd.DataFrame,
    weights: pd.Series,
) -> float | pd.Series:
    """
    Calculate the implied correlation of an index: the average correlation between its
    members that makes their option-implied volatilities consistent with the implied
    volatility of the index, the measure behind the Cboe S&P 500 Implied Correlation
    Index. A high implied correlation means the market prices the members to move
    together (diversification is expected to fail, as in a sell-off); a low one means it
    expects dispersion between them.

    The variance of an index whose members all share one correlation $$rho$$ is
    $$sigma_I^2 = sum(i=1..n, w_i^2 * sigma_i^2) + 2 * rho * C$$, with C the sum of
    $$w_i * w_j * sigma_i * sigma_j$$ over the pairs $$i < j$$, which solved for $$rho$$ gives the
    implied correlation, with $$2 * C = sum(i=1..n, w_i * sigma_i)^2 - sum(i=1..n, w_i^2 * sigma_i^2)$$.

    The formula is as follows:

    - rho = (sigma_I^2 - sum(i=1..n, w_i^2 * sigma_i^2)) /
      (sum(i=1..n, w_i * sigma_i)^2 - sum(i=1..n, w_i^2 * sigma_i^2))

    with $$sigma_I$$ the implied volatility of the index, $$sigma_i$$ that of member i and $$w_i$$ its weight,
    normalised to sum to one over the members given (the Cboe uses the 50 largest members
    of the S&P 500, weighted by market capitalisation and normalised the same way).

    For more information, see the following sources:

    - Cboe (2009). "CBOE S&P 500 Implied Correlation Index." Chicago Board Options Exchange
      white paper.
    - Driessen, J., Maenhout, P. J., and Vilkov, G. (2009). "The Price of Correlation
      Risk: Evidence from Equity Options." Journal of Finance, 64(3), 1377-1406.

    Args:
        index_volatility (float | pd.Series): The implied volatility of the index (decimal),
            a single value or one per date.
        member_volatilities (pd.Series | pd.DataFrame): The implied volatilities of the
            members (decimals) of the same maturity as the index's, indexed by member, or a
            DataFrame with one column per member and one row per date.
        weights (pd.Series): The weight of each member in the index, indexed by member,
            normalised to sum to one over the members given.

    Returns:
        float | pd.Series: The implied correlation, a single value or one per date. NaN on
        a date where a member has no implied volatility. It can lie outside [-1, 1] when the
        volatilities are not consistent with one shared correlation.

    Notes:
    - All volatilities have to share one maturity (the Cboe interpolates them to the
      index's), and they are annualised, so their unit cancels.
    - A member without a weight is left out; a member in the weights without a volatility
      makes the result NaN rather than being dropped, so that the index stays the same.
    - The result above 1 or below -1 is returned as is, not clipped: it signals that the
      index volatility is above or below what any common correlation of these members gives.

    As an example:

    ```python
    import pandas as pd

    from financetoolkit.options.market import market_metrics_model

    market_metrics_model.get_implied_correlation(
        index_volatility=0.22,
        member_volatilities=pd.Series({"AAPL": 0.25, "MSFT": 0.22, "NVDA": 0.45}),
        weights=pd.Series({"AAPL": 0.35, "MSFT": 0.35, "NVDA": 0.3}),
    )
    ```

    Which returns:

    ```
    0.2865736742097081
    ```
    """
    weights = pd.Series(weights, dtype=float)
    weights = weights / weights.sum()
    member_volatilities = member_volatilities.reindex(
        weights.index, axis=0 if isinstance(member_volatilities, pd.Series) else 1
    )
    weighted = member_volatilities * weights

    if isinstance(weighted, pd.Series):
        own_variance = float((weighted**2).sum(min_count=len(weights)))
        cross_variance = float(weighted.sum(min_count=len(weights)) ** 2 - own_variance)
        if not cross_variance:
            return np.nan
        return (float(index_volatility) ** 2 - own_variance) / cross_variance

    own_variance = (weighted**2).sum(axis=1, min_count=len(weights))
    cross_variance = weighted.sum(axis=1, min_count=len(weights)) ** 2 - own_variance
    return (index_volatility**2 - own_variance) / cross_variance.replace(0, np.nan)


def get_straddle_quotes(
    calls: pd.DataFrame, puts: pd.DataFrame, strike: float
) -> pd.DataFrame:
    """
    Show how the call and the put at one strike are priced: from a two-sided quote, or
    from their last trade when there is none (see `get_mid_prices`), with the bid-ask spread
    of a quoted leg and the last trade date and open interest the chain reports.

    Strikes listed more than once are combined as `get_implied_move` averages their prices:
    a leg is priced from its last trade when any of its priced options at the strike is
    (and then has no spread), otherwise its spread is their average spread; the last trade
    date is the latest and the open interest the sum.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Bid, Ask and
            Last Price columns, and where the chain has them the Volume, Open Interest and
            Last Trade Date columns.
        puts (pd.DataFrame): The puts of the same expiry.
        strike (float): The strike of the call and the put.

    Returns:
        pd.DataFrame: Per leg ("Call" and "Put") whether it is priced from its Last Trade
        (1 or 0), its Bid-Ask Spread (in price, NaN without a two-sided quote), the Last
        Trade Date and the Open Interest (NaN when the chain has no such column).
    """
    legs = {}
    for leg, chain in (("Call", calls), ("Put", puts)):
        bid, ask, quoted = _two_sided_quotes(chain)
        at_strike = pd.Series(chain.index == strike, index=chain.index)
        priced = get_mid_prices(chain).notna() & at_strike
        last_trade = priced & ~quoted
        open_interest = pd.to_numeric(
            chain.get("Open Interest", pd.Series(np.nan, index=chain.index)),
            errors="coerce",
        )
        trade_dates = chain.get("Last Trade Date", pd.Series(np.nan, index=chain.index))
        legs[leg] = {
            "Last Trade": float(last_trade.any()),
            "Bid-Ask Spread": (
                np.nan if last_trade.any() else (ask - bid)[priced & quoted].mean()
            ),
            "Last Trade Date": trade_dates[at_strike].dropna().max(),
            "Open Interest": open_interest[at_strike].sum(min_count=1),
        }
    return pd.DataFrame.from_dict(legs, orient="index")


def get_implied_move(
    calls: pd.DataFrame, puts: pd.DataFrame, stock_price: float
) -> pd.Series:
    """
    Calculate the move the options market expects up to an expiry: the price of the
    at-the-money straddle (a call and a put at the strike closest to the current price)
    relative to the price.

    The straddle prices the expected absolute move, √(2/π) ≈ 0.8 standard deviations
    (Brenner and Subrahmanyam, 1988), so under a lognormal model about 57% of outcomes fall
    within one implied move and one standard deviation is about 1.25 times the straddle.

    The formula is as follows:

        - Straddle Price = Call Price + Put Price
        - Bid Ask Spread = (Call Ask - Call Bid + Put Ask - Put Bid) / Straddle Price
        - Implied Move = Straddle Price / Stock Price

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        stock_price (float): The price of the underlying.

    Returns:
        pd.Series: The Straddle Strike, Straddle Price, Bid-Ask Spread (as a fraction of
        the straddle price), Last Trade Legs, Implied Move (as a fraction of the price) and
        the Lower and Upper Price of the expected range.

    Notes:
    - The prices are the middle of the bid and ask, or the last traded price of an option
      without a two-sided quote that is still held or traded (see `get_mid_prices`).
    - The Bid-Ask Spread shows how firmly the straddle is quoted: both legs' spreads as a
      fraction of the straddle price, NaN when a leg has no two-sided quote. Above 0.5 the
      spread is wider than half the straddle, and the middle can lie far from where it trades.
    - The Last Trade Legs counts how many of the two legs (0, 1 or 2) are priced from their
      last trade instead of a quote. A last trade can be days or weeks old, from when the
      underlying stood elsewhere, so the implied move then may not reflect the live market.
    """
    call_prices = get_mid_prices(calls).groupby(level=0).mean()
    put_prices = get_mid_prices(puts).groupby(level=0).mean()
    strikes = call_prices.dropna().index.intersection(put_prices.dropna().index)

    if strikes.empty:
        return pd.Series(
            dict.fromkeys(
                [
                    "Straddle Strike",
                    "Straddle Price",
                    "Bid-Ask Spread",
                    "Last Trade Legs",
                    "Implied Move",
                    "Lower Price",
                    "Upper Price",
                ],
                np.nan,
            )
        )

    strike = float(
        strikes[np.argmin(np.abs(strikes.to_numpy(dtype=float) - stock_price))]
    )
    straddle = float(call_prices[strike] + put_prices[strike])
    legs = get_straddle_quotes(calls, puts, strike)

    return pd.Series(
        {
            "Straddle Strike": strike,
            "Straddle Price": straddle,
            # NaN unless both legs are quoted: a spread of one leg alone understates it.
            "Bid-Ask Spread": legs["Bid-Ask Spread"].astype(float).sum(min_count=2)
            / straddle,
            "Last Trade Legs": legs["Last Trade"].astype(float).sum(),
            "Implied Move": straddle / stock_price,
            "Lower Price": stock_price - straddle,
            "Upper Price": stock_price + straddle,
        }
    )


def get_model_free_strip(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
) -> tuple[pd.DataFrame, float]:
    """
    Calculate the strikes of one expiry that the Cboe VIX and SKEW methodologies use, and
    the forward price: the out-of-the-money options with a bid around the forward that the
    model-free measures sum over.

    The forward price follows from put-call parity at the strike where call and put prices
    are closest, $$F = K + e^(RT)$$ ($$C - P$$). $$K_0$$ is the first strike at or below the forward;
    from there the puts below and the calls above are added strike by strike while they have
    a bid, stopping after two consecutive strikes without one.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Bid and Ask.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.

    Returns:
        tuple[pd.DataFrame, float]: The Call Price and Put Price (see get_mid_prices) of the
        strikes used, indexed by strike in ascending order, and the forward price. Without
        a strip of puts and calls with a bid on both sides of K_0 the strikes are empty,
        and without three strikes quoted on both sides the forward price is NaN as well.
    """
    call_prices = get_mid_prices(calls).groupby(level=0).mean()
    put_prices = get_mid_prices(puts).groupby(level=0).mean()
    call_bids = pd.to_numeric(calls["Bid"], errors="coerce").groupby(level=0).max()
    put_bids = pd.to_numeric(puts["Bid"], errors="coerce").groupby(level=0).max()
    empty = pd.DataFrame(columns=["Call Price", "Put Price"], dtype=float)

    common = call_prices.dropna().index.intersection(put_prices.dropna().index)
    if len(common) < 3:  # noqa: PLR2004
        return empty, np.nan

    difference = (call_prices[common] - put_prices[common]).abs()
    parity_strike = float(difference.idxmin())
    growth = np.exp(risk_free_rate * time_to_expiration)
    forward = parity_strike + growth * float(
        call_prices[parity_strike] - put_prices[parity_strike]
    )

    strikes = np.array(
        sorted(set(call_prices.index) | set(put_prices.index)), dtype=float
    )
    below = strikes[strikes <= forward]
    if below.size == 0:
        return empty, float(forward)
    k0 = float(below.max())

    def selected(side_strikes: np.ndarray, bids: pd.Series) -> list[float]:
        # Walk away from K0 and stop after two strikes in a row without a bid.
        chosen, misses = [], 0
        for strike in side_strikes:
            if bids.get(strike, 0) > 0:
                chosen.append(float(strike))
                misses = 0
            else:
                misses += 1
                if misses >= 2:  # noqa: PLR2004
                    break
        return chosen

    puts_used = selected(strikes[strikes < k0][::-1], put_bids)[::-1]
    calls_used = selected(strikes[strikes > k0], call_bids)
    # Without a strip of bid options on both sides there is nothing to measure: K0 alone
    # gives only the correction terms.
    if not puts_used or not calls_used:
        return empty, float(forward)

    strikes_used = pd.Index(puts_used + [k0] + calls_used, name="Strike Price")
    strip = pd.DataFrame(
        {
            "Call Price": call_prices.reindex(strikes_used),
            "Put Price": put_prices.reindex(strikes_used),
        },
        index=strikes_used,
    )
    return strip, float(forward)


def get_out_of_the_money_prices(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    forward_price: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Calculate the out-of-the-money option prices $$Q(K_i)$$ and the strike intervals $$Delta K_i$$: the
    terms that discretise the integrals over option prices of the Cboe VIX and SKEW
    methodologies.

    $$K_0$$ is the highest strike at or below the forward price, $$P(K_i)$$ and $$C(K_i)$$ are the put
    and call price, and at the lowest and highest strike $$Delta K_i$$ is the distance to the
    neighbouring strike. The formula is as follows:

        - Q(K_i) = P(K_i) if K_i < K_0
        - Q(K_i) = C(K_i) if K_i > K_0
        - Q(K_i) = (P(K_i) + C(K_i)) / 2 if K_i = K_0
        - Delta K_i = (K_{i+1} - K_{i-1}) / 2

    Strikes without a price for their side are left out before the intervals are taken, so
    that their neighbours cover the gap.

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        forward_price (float): The forward price of the underlying for the expiry.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, float]: The strikes in ascending order, their
        prices Q(K_i) and intervals ΔK_i, and K_0. The arrays are empty when fewer than three
        strikes are priced or no strike lies at or below the forward price.
    """
    strikes = np.asarray(strike_prices, dtype=float)
    order = np.argsort(strikes)
    strikes = strikes[order]
    calls = np.asarray(call_prices, dtype=float)[order]
    puts = np.asarray(put_prices, dtype=float)[order]
    nothing = (np.array([]), np.array([]), np.array([]), np.nan)

    below = strikes[strikes <= forward_price]
    if below.size == 0:
        return nothing
    k0 = float(below.max())

    # At K0 the average of the put and the call, or the one of the two that has a price.
    average = np.where(
        np.isnan(puts), calls, np.where(np.isnan(calls), puts, (puts + calls) / 2)
    )
    prices = np.where(strikes < k0, puts, np.where(strikes == k0, average, calls))
    priced = np.isfinite(prices)
    strikes, prices = strikes[priced], prices[priced]
    if strikes.size < 3:  # noqa: PLR2004
        return nothing

    spacing = np.empty_like(strikes)
    spacing[1:-1] = (strikes[2:] - strikes[:-2]) / 2
    spacing[0] = strikes[1] - strikes[0]
    spacing[-1] = strikes[-1] - strikes[-2]
    return strikes, prices, spacing, k0


def get_model_free_variance(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
) -> tuple[float, float]:
    """
    Calculate the model-free implied variance of one expiry, as in the Cboe VIX methodology:
    the variance the option prices imply without a pricing model, a weighted sum of
    out-of-the-money option prices.

    The formula is as follows:

        - sigma^2 = 2 / T * sum(i=1..n, Delta K_i / K_i^2 * exp(R * T) * Q(K_i)) - 1 / T * (F / K_0 - 1)^2

    with the forward price F, $$K_0$$ and the strikes from `get_model_free_strip`, and $$Q(K_i)$$ and
    $$Delta K_i$$ from `get_out_of_the_money_prices`. R is the continuously compounded risk free rate.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike, with Bid and Ask.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.

    Returns:
        tuple[float, float]: The annualized variance and the forward price.
    """
    strip, forward = get_model_free_strip(
        calls, puts, time_to_expiration, risk_free_rate
    )
    if strip.empty:
        return np.nan, forward

    strikes, prices, spacing, k0 = get_out_of_the_money_prices(
        strip.index.to_numpy(dtype=float),
        strip["Call Price"].to_numpy(),
        strip["Put Price"].to_numpy(),
        forward,
    )
    if strikes.size == 0:
        return np.nan, forward

    growth = np.exp(risk_free_rate * time_to_expiration)
    contributions = spacing / strikes**2 * growth * prices
    variance = (2 / time_to_expiration) * float(contributions.sum()) - (
        1 / time_to_expiration
    ) * (forward / k0 - 1) ** 2

    return float(variance), float(forward)


def get_constant_maturity_volatility(
    near_variance: float,
    near_days: float,
    next_variance: float,
    next_days: float,
    target_days: int = 30,
) -> float:
    """
    Calculate the constant maturity volatility: the variances of two expiries interpolated
    to a constant maturity, as the Cboe does for the 30-day VIX, returned as an annualized
    volatility.

    Args:
        near_variance (float): The annualized variance of the near expiry.
        near_days (float): The days to the near expiry.
        next_variance (float): The annualized variance of the next expiry.
        next_days (float): The days to the next expiry.
        target_days (int, optional): The constant maturity in days. Defaults to 30.

    Returns:
        float: The annualized volatility at the constant maturity.
    """
    t1, t2, t = near_days / 365, next_days / 365, target_days / 365
    # Both terms need a valid variance; one alone, weighted, looks like a valid figure.
    if not (
        np.isfinite(near_variance)
        and near_variance > 0
        and np.isfinite(next_variance)
        and next_variance > 0
    ):
        return np.nan
    if next_days == near_days:
        return float(np.sqrt(near_variance))
    weight_near = (next_days - target_days) / (next_days - near_days)
    weight_next = (target_days - near_days) / (next_days - near_days)
    variance = (t1 * near_variance * weight_near + t2 * next_variance * weight_next) / t
    return float(np.sqrt(variance)) if variance > 0 else np.nan


def get_risk_neutral_moments(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
) -> pd.Series:
    """
    Calculate the risk-neutral volatility, skewness and kurtosis of the log return up to an
    expiry: the shape of the return distribution that option prices imply, from the prices
    of the quadratic, cubic and quartic contracts of Bakshi, Kapadia and Madan (2003).

    Each contract is a strip of out-of-the-money options (Carr and Madan, 2001). With
    $$R = ln(S_T / K_0)$$, $$y_i = ln(K_i / K_0)$$ and $$Q(K_i)$$ and $$Delta K_i$$ from
    `get_out_of_the_money_prices`, the integrals over option prices are summed like the VIX. The formula is as follows:

        - V = sum(i=1..n, 2 * (1 - y_i) * Q(K_i) * Delta K_i / K_i^2)
        - W = sum(i=1..n, (6 * y_i - 3 * y_i^2) * Q(K_i) * Delta K_i / K_i^2)
        - X = sum(i=1..n, (12 * y_i^2 - 4 * y_i^3) * Q(K_i) * Delta K_i / K_i^2)
        - mu = F / K_0 - 1 - exp(r * T) * V / 2 - exp(r * T) * W / 6 - exp(r * T) * X / 24
        - Skewness = (exp(r * T) * W - 3 * mu * exp(r * T) * V + 2 * mu^3) / (exp(r * T) * V - mu^2)^(3 / 2)
        - Kurtosis = (exp(r * T) * X - 4 * mu * exp(r * T) * W + 6 * exp(r * T) * mu^2 * V - 3 * mu^4) /
          (exp(r * T) * V - mu^2)^2
        - Volatility = sqrt((exp(r * T) * V - mu^2) / T)

    $$exp(r * T) * V$$, $$exp(r * T) * W$$ and $$exp(r * T) * X$$ are $$E(R^2)$$, $$E(R^3)$$ and
    $$E(R^4)$$ under the risk-neutral measure, and $$mu = E(R)$$ follows from the expansion of
    $$E(exp(R)) = F / K_0$$ up to the fourth power, as in the paper. Bakshi, Kapadia and Madan
    expand around the spot price without dividends, where $$F / S = exp(r * T)$$; expanding around
    $$K_0$$, the strike that separates the puts from the calls, keeps the replication exact and
    takes in dividends through the forward price. Skewness and kurtosis do not depend on that
    choice, since moments about the mean are the same for every expansion point, and the
    expected log return is given relative to the forward price, $$E(ln(S_T / F)) = mu - ln(F / K_0)$$, which is
    $$-sigma^2 * T / 2$$ for a lognormal price.

    For more information, see the following papers:

    - Bakshi, G., Kapadia, N. and Madan, D. (2003). "Stock Return Characteristics, Skew
      Laws, and the Differential Pricing of Individual Equity Options." The Review of
      Financial Studies, 16(1), 101-143.
    - Carr, P. and Madan, D. (2001). "Optimal Positioning in Derivative Securities."
      Quantitative Finance, 1(1), 19-37.

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        forward_price (float): The forward price of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration in years.

    Returns:
        pd.Series: The Expected Log Return (E[ln(S_T / F)], over the time to expiration),
        the annualized Volatility, the Skewness and the Kurtosis (3 for a normal
        distribution) of the log return. NaN when fewer than three strikes are priced or the variance is not positive.
    """
    columns = ["Expected Log Return", "Volatility", "Skewness", "Kurtosis"]
    strikes, prices, spacing, k0 = get_out_of_the_money_prices(
        strike_prices, call_prices, put_prices, forward_price
    )
    if strikes.size == 0:
        return pd.Series(dict.fromkeys(columns, np.nan))

    growth = np.exp(risk_free_rate * time_to_expiration)
    log_moneyness = np.log(strikes / k0)
    weights = prices * spacing / strikes**2
    # The second derivatives of R², R³ and R⁴ with respect to the price at strike K, times K².
    quadratic = float(np.sum(2 * (1 - log_moneyness) * weights))
    cubic = float(np.sum((6 * log_moneyness - 3 * log_moneyness**2) * weights))
    quartic = float(np.sum((12 * log_moneyness**2 - 4 * log_moneyness**3) * weights))

    mean = (
        forward_price / k0
        - 1
        - growth * quadratic / 2
        - growth * cubic / 6
        - growth * quartic / 24
    )
    variance = growth * quadratic - mean**2
    if not variance > 0:
        return pd.Series(dict.fromkeys(columns, np.nan))

    skewness = (
        growth * cubic - 3 * mean * growth * quadratic + 2 * mean**3
    ) / variance**1.5
    kurtosis = (
        growth * quartic
        - 4 * mean * growth * cubic
        + 6 * growth * mean**2 * quadratic
        - 3 * mean**4
    ) / variance**2

    return pd.Series(
        {
            "Expected Log Return": mean - np.log(forward_price / k0),
            "Volatility": float(np.sqrt(variance / time_to_expiration)),
            "Skewness": skewness,
            "Kurtosis": kurtosis,
        }
    )


def get_chain_risk_neutral_moments(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
) -> pd.Series:
    """
    Calculate the forward price and the risk-neutral volatility, skewness and kurtosis of one
    expiry from its option chain, through the model-free strip of out-of-the-money options.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.

    Returns:
        pd.Series: The Forward Price followed by the moments of get_risk_neutral_moments.
    """
    strip, forward = get_model_free_strip(
        calls, puts, time_to_expiration, risk_free_rate
    )
    moments = get_risk_neutral_moments(
        strip.index.to_numpy(dtype=float),
        strip["Call Price"].to_numpy(),
        strip["Put Price"].to_numpy(),
        forward,
        risk_free_rate,
        time_to_expiration,
    )
    return pd.concat([pd.Series({"Forward Price": forward}), moments])


def get_cboe_skewness(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
) -> float:
    """
    Calculate the price of skewness S of one expiry as in the Cboe SKEW Index white paper
    (2010): the risk-neutral skewness of the log return $$R = ln(S_T / F_0)$$, from the prices
    $$P_1$$, $$P_2$$ and $$P_3$$ of R, $$R^2$$ and $$R^3$$.

    Each price is a strip of out-of-the-money options. With $$y_i = ln(K_i / F_0)$$, $$Q(K_i)$$ and
    $$Delta K_i$$ from `get_out_of_the_money_prices` and $$K_0$$ the first strike at or below the
    forward price $$F_0$$, the formula is as follows:

        - P_1 = -exp(r * T) * sum(i=1..n, Q(K_i) * Delta K_i / K_i^2) + epsilon_1
        - P_2 = exp(r * T) * sum(i=1..n, 2 * (1 - y_i) * Q(K_i) * Delta K_i / K_i^2) + epsilon_2
        - P_3 = exp(r * T) * sum(i=1..n, 3 * (2 * y_i - y_i^2) * Q(K_i) * Delta K_i / K_i^2) + epsilon_3
        - epsilon_1 = -(1 + ln(F_0 / K_0) - F_0 / K_0)
        - epsilon_2 = 2 * ln(K_0 / F_0) * (F_0 / K_0 - 1) + ln(K_0 / F_0)^2
        - epsilon_3 = 3 * ln(K_0 / F_0)^2 * (ln(K_0 / F_0) / 3 - 1 + F_0 / K_0)
        - S = (P_3 - 3 * P_1 * P_2 + 2 * P_1^3) / (P_2 - P_1^2)^(3 / 2)

    The $$epsilon$$ terms correct for the expansion around $$F_0$$ while the puts and calls are split
    at $$K_0$$: $$epsilon_n = f(K_0) + g(K_0) * (F_0 - K_0)$$ for the payoff $$f(S) = ln(S / F_0)^n$$,
    with g the derivative of f. The white paper prints $$epsilon_2$$ with $$ln(K_0 / F_0)^2 / 2$$, half
    of the $$f(K_0) = ln(K_0 / F_0)^2$$ of that expansion; with the full term the skewness does not
    depend on whether the expansion is centred on $$F_0$$ or $$K_0$$. The difference is negligible for
    index options with strikes close together (below 0.0001 of $$P_2$$), but reaches several
    percent of $$P_2$$ for a stock whose forward price lies far from the nearest strike. Unlike the
    mean of Bakshi, Kapadia and Madan (2003), $$P_1$$ is the exact price of the log contract,
    without a truncated expansion.

    For more information, see the following papers:

    - Cboe Global Markets (2010). "The Cboe SKEW Index - SKEW." White paper.
    - Bakshi, G., Kapadia, N. and Madan, D. (2003). "Stock Return Characteristics, Skew
      Laws, and the Differential Pricing of Individual Equity Options." The Review of
      Financial Studies, 16(1), 101-143.

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        forward_price (float): The forward price F_0 of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration in years.

    Returns:
        float: The skewness S, NaN when fewer than three strikes are priced or the variance
        is not positive.
    """
    strikes, prices, spacing, k0 = get_out_of_the_money_prices(
        strike_prices, call_prices, put_prices, forward_price
    )
    if strikes.size == 0:
        return np.nan

    growth = np.exp(risk_free_rate * time_to_expiration)
    log_moneyness = np.log(strikes / forward_price)
    weights = prices * spacing / strikes**2
    # ln(K_0 / F_0) and F_0 / K_0 of the correction terms.
    log_k0 = np.log(k0 / forward_price)
    ratio = forward_price / k0
    epsilon_1 = -(1 - log_k0 - ratio)
    epsilon_2 = 2 * log_k0 * (ratio - 1) + log_k0**2
    epsilon_3 = 3 * log_k0**2 * (log_k0 / 3 - 1 + ratio)

    first = -growth * float(np.sum(weights)) + epsilon_1
    second = growth * float(np.sum(2 * (1 - log_moneyness) * weights)) + epsilon_2
    third = (
        growth * float(np.sum(3 * (2 * log_moneyness - log_moneyness**2) * weights))
        + epsilon_3
    )

    variance = second - first**2
    if not variance > 0:
        return np.nan
    return float((third - 3 * first * second + 2 * first**3) / variance**1.5)


def get_skew_index(
    near_skewness: float,
    near_days: float,
    next_skewness: float,
    next_days: float,
    target_days: int = 30,
) -> tuple[float, float]:
    """
    Calculate the SKEW index: the skewness of two expiries interpolated to a constant
    maturity and turned into an index as the Cboe does for the SKEW Index.

    The formula is as follows:

        - w = (T_next - T_target) / (T_next - T_near)
        - S = w * S_near + (1 - w) * S_next
        - SKEW = 100 - 10 * S

    Unlike the variance of the VIX, the skewness is interpolated linearly in time. A target
    outside the two expiries is extrapolated with the same weights. A SKEW of 100 means a
    symmetric distribution of log returns; equity indices usually lie between 110 and 150.

    Args:
        near_skewness (float): The skewness S of the near expiry.
        near_days (float): The days to the near expiry.
        next_skewness (float): The skewness S of the next expiry.
        next_days (float): The days to the next expiry.
        target_days (int, optional): The constant maturity in days. Defaults to 30.

    Returns:
        tuple[float, float]: The skewness at the constant maturity and the SKEW index. NaN
        when either expiry has no skewness.
    """
    if not (np.isfinite(near_skewness) and np.isfinite(next_skewness)):
        return np.nan, np.nan
    if next_days == near_days:
        skewness = float(near_skewness)
    else:
        weight = (next_days - target_days) / (next_days - near_days)
        skewness = float(weight * near_skewness + (1 - weight) * next_skewness)
    return skewness, 100 - 10 * skewness


def get_replication_weights(
    strike_prices: np.ndarray, payoff: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """
    Calculate the number of options at each strike that replicates a payoff at expiration on
    one side of a boundary strike, with the payoff taken as linear between the strikes, as
    Demeterfi, Derman, Kamal and Zou (1999), appendix A, do for the log contract.

    The formula is as follows:

        - w(K_0) = (f(K_1) - f(K_0)) / abs(K_1 - K_0)
        - w(K_i) = (f(K_{i+1}) - f(K_i)) / abs(K_{i+1} - K_i) - sum(j=0..i-1, w(K_j))

    so each weight is the change in the slope of the payoff f at its strike. The weight of the
    outermost strike $$K_n$$ uses $$K_{n+1}$$, one interval of the last width further out (half the
    strike for puts whose interval would reach zero), so that the replicated payoff keeps
    growing beyond the last quoted strike.

    Args:
        strike_prices (np.ndarray): The strikes of one side, starting at the boundary strike
            and moving away from it: ascending for calls, descending for puts.
        payoff (Callable[[np.ndarray], np.ndarray]): The payoff f by stock price at expiration.

    Returns:
        np.ndarray: The weight of each strike, in the order given. Zero weights when the
        side has fewer than two strikes.
    """
    strikes = np.asarray(strike_prices, dtype=float)
    if strikes.size < 2:  # noqa: PLR2004
        return np.zeros(strikes.size)

    last_interval = strikes[-1] - strikes[-2]
    beyond = strikes[-1] + last_interval
    if beyond <= 0:
        beyond = strikes[-1] / 2
    extended = np.append(strikes, beyond)

    slopes = np.diff(payoff(extended)) / np.abs(np.diff(extended))
    return np.concatenate([slopes[:1], np.diff(slopes)])


def get_replicated_payoff(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    boundary_strike: float,
    risk_free_rate: float,
    time_to_expiration: float,
    payoff: Callable[[np.ndarray], np.ndarray],
) -> float:
    """
    Calculate the risk-neutral expectation of any payoff at expiration from the prices of
    puts below and calls above a boundary strike, without a pricing model.

    The formula is as follows:

        - E(f(S_T)) = f(S_star) + exp(r * T) * (sum(p=1..n_p, w(K_p) * P(K_p)) + sum(c=1..n_c, w(K_c) * C(K_c)))

    with f the payoff, $$S_star$$ the boundary strike, the $$n_p$$ puts $$P(K_p)$$ at the strikes up to
    $$S_star$$, the $$n_c$$ calls $$C(K_c)$$ from $$S_star$$, the weights w from
    `get_replication_weights`, T the time to expiration and r the continuously compounded risk
    free rate.

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        boundary_strike (float): The strike S* between the puts and the calls, one of the
            strikes.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration T in years.
        payoff (Callable[[np.ndarray], np.ndarray]): The payoff f by stock price at expiration.

    Returns:
        float: The expectation. NaN when the boundary strike lacks a put or call price or
        either side has fewer than two priced strikes.
    """
    strikes = np.asarray(strike_prices, dtype=float)
    order = np.argsort(strikes)
    strikes = strikes[order]
    calls = np.asarray(call_prices, dtype=float)[order]
    puts = np.asarray(put_prices, dtype=float)[order]

    at_boundary = strikes == boundary_strike
    if not (
        np.isfinite(calls[at_boundary]).any() and np.isfinite(puts[at_boundary]).any()
    ):
        return np.nan

    # Strikes without a price for their side are left out, so their neighbours cover the gap.
    call_side = (strikes >= boundary_strike) & np.isfinite(calls)
    put_side = (strikes <= boundary_strike) & np.isfinite(puts)
    call_strikes, put_strikes = strikes[call_side], strikes[put_side][::-1]
    if call_strikes.size < 2 or put_strikes.size < 2:  # noqa: PLR2004
        return np.nan

    portfolio = float(
        get_replication_weights(call_strikes, payoff) @ calls[call_side]
        + get_replication_weights(put_strikes, payoff) @ puts[put_side][::-1]
    )
    return (
        float(payoff(np.array([boundary_strike]))[0])
        + float(np.exp(risk_free_rate * time_to_expiration)) * portfolio
    )


def get_variance_swap_weights(
    strike_prices: np.ndarray,
    boundary_strike: float,
    time_to_expiration: float,
) -> np.ndarray:
    """
    Calculate the variance swap weights: the number of options at each strike that
    replicates the log contract of a variance swap, from Demeterfi, Derman, Kamal and Zou
    (1999), appendix A.

    The payoff $$f(S_T)$$ is zero with a zero slope at the boundary strike $$S_star$$, and convex on
    both sides. Calls at the strikes rising from $$K_0 = S_star$$ through $$K_1$$ to $$K_n$$ replicate
    it above $$S_star$$, puts at the strikes falling from $$K_0 = S_star$$ to $$K_n$$ below it,
    piecewise linear between the strikes. The formula is as follows:

        - f(S_T) = 2 / T * ((S_T - S_star) / S_star - ln(S_T / S_star))
        - w(K_0) = (f(K_1) - f(K_0)) / abs(K_1 - K_0)
        - w(K_i) = (f(K_{i+1}) - f(K_i)) / abs(K_{i+1} - K_i) - sum(j=0..i-1, w(K_j))

    so each weight is the change in the slope of the payoff at its strike. The weight of the
    outermost strike $$K_n$$ uses $$K_{n+1}$$, one interval of the last width further out (half the
    strike for puts whose interval would reach zero), so that the replicated payoff keeps
    growing beyond the last quoted strike as in the paper's example.

    For finely spaced strikes $$w(K_i)$$ approaches $$2 / T * Delta K_i / K_i^2$$, the weight of the Cboe
    VIX methodology (see `get_model_free_variance`).

    Args:
        strike_prices (np.ndarray): The strikes of one side, starting at the boundary strike
            and moving away from it: ascending for calls, descending for puts.
        boundary_strike (float): The strike S* that separates the puts from the calls.
        time_to_expiration (float): The time to expiration T in years.

    Returns:
        np.ndarray: The weight of each strike, in the order given. Zero weights when the
        side has fewer than two strikes.
    """
    return get_replication_weights(
        strike_prices,
        lambda prices: (2 / time_to_expiration)
        * (
            (prices - boundary_strike) / boundary_strike
            - np.log(prices / boundary_strike)
        ),
    )


def get_variance_swap_fair_strike(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    boundary_strike: float | None = None,
) -> float:
    """
    Calculate the fair variance strike of a variance swap: the annualized variance that
    makes the swap worth nothing today, replicated with the discrete strikes of Demeterfi,
    Derman, Kamal and Zou (1999).

    The formula is as follows:

        - K_var = 2 / T * (ln(F / S_star) - (F / S_star - 1)) +
          exp(r * T) * (sum(p=1..n_p, w(K_p) * P(K_p)) + sum(c=1..n_c, w(K_c) * C(K_c)))

    with the forward price F, the boundary strike $$S_star$$, the $$n_p$$ puts $$P(K_p)$$ at the strikes
    up to $$S_star$$ and the $$n_c$$ calls $$C(K_c)$$ from $$S_star$$, the weights w from
    `get_variance_swap_weights` and r the continuously compounded risk free rate. Without dividends
    $$F = S_0 * exp(r * T)$$, and the first term is the paper's
    $$2 / T * (r * T - (S_0 * exp(r * T) / S_star - 1) - ln(S_star / S_0))$$.

    The Cboe VIX methodology (`get_model_free_variance`) discretises the same log contract with
    the midpoint rule, weights $$2 / T * Delta K / K^2$$, and approximates the first term by
    $$-1 / T * (F / K_0 - 1)^2$$. The weights here replicate the payoff exactly at every strike, so the two
    agree for finely spaced strikes and differ by the discretisation error otherwise.

    Referenced against:
    - QuantLib, ReplicatingVarianceSwapEngine: https://www.quantlib.org/reference/class_quant_lib_1_1_replicating_variance_swap_engine.html
    - FinancePy, EquityVarianceSwap.fair_strike: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_variance_swap.py#L102

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        forward_price (float): The forward price F of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration T in years.
        boundary_strike (float | None, optional): The strike S* between the puts and the calls,
            one of the strikes. Defaults to None, the highest strike at or below the forward
            price (K_0 of the Cboe methodology).

    Returns:
        float: The fair variance strike, annualized, as a decimal (0.04 is a volatility of
        20%). NaN when the boundary strike lacks a put or call price or either side has
        fewer than two priced strikes.
    """
    return get_weighted_variance_swap_fair_strike(
        strike_prices,
        call_prices,
        put_prices,
        forward_price,
        risk_free_rate,
        time_to_expiration,
        boundary_strike=boundary_strike,
    )


def get_weighted_variance_payoff(
    prices: np.ndarray,
    boundary_strike: float,
    forward_price: float,
    time_to_expiration: float,
    weighting: str = "variance",
    lower_barrier: float = 0.0,
    upper_barrier: float = np.inf,
) -> np.ndarray:
    """
    Calculate the payoff at expiration that replicates a weighted variance swap, which counts
    the variance of each day with a weight that depends on the price on that day.

    The formula is as follows:

        - f_Variance(S_T) = 2 / T * (S_T * (1 / s - 1 / m) - ln(m / s))
        - f_Gamma(S_T) = 2 / (T * F) * (S_T * ln(S_T / S_star) - S_T + S_star)
        - m = min(max(S_T, L), U)
        - s = min(max(S_star, L), U)

    where T is the time to expiration in years, F the forward price, $$S_star$$ the boundary strike,
    at which the payoff and its slope are zero, and L and U the barriers of a corridor: only the
    variance realized while the forward price is between them counts. Without barriers m is
    $$S_T$$ and s is $$S_star$$, which gives the payoff of the variance swap itself.

    By the formula of Ito, the expected value of $$f(S_T) - f(F)$$, with f either payoff, is the expected average of
    $$w(F_t) * sigma_t^2$$ for the payoff with the second derivative $$2 / T * w(K) / K^2$$. The weight w is
    1 for a variance swap, 1 or 0 for a corridor and $$F_t / F$$ for a gamma swap.

    For more information, see the following papers:

    - Carr, P. and Madan, D. (1998). "Towards a Theory of Volatility Trading." In Volatility:
      New Estimation Techniques for Pricing Derivatives, Risk Books, 417-427.
    - Lee, R. (2008). "Gamma Swap." University of Chicago.
      https://math.uchicago.edu/~rl/EQF_gammaswap.pdf

    Args:
        prices (np.ndarray): The stock prices at expiration.
        boundary_strike (float): The strike S* between the puts and the calls.
        forward_price (float): The forward price F of the underlying for the expiry.
        time_to_expiration (float): The time to expiration T in years.
        weighting (str, optional): The weight of the variance. Options are: "variance" (1, within
            the corridor when there is one), "gamma" (the price relative to the forward price).
            Defaults to "variance".
        lower_barrier (float, optional): The lower barrier L of the corridor, a price. Defaults
            to 0, no lower barrier.
        upper_barrier (float, optional): The upper barrier U of the corridor, a price. Defaults
            to infinity, no upper barrier.

    Returns:
        np.ndarray: The payoff at each price, annualized.

    Raises:
        InvalidArgumentError: If the weighting is not one of its values, a gamma swap is given a
            corridor or the barriers do not run from low to high.
    """
    check_option("weighting", weighting, ("variance", "gamma"))
    if not 0 <= lower_barrier < upper_barrier:
        raise InvalidArgumentError(
            "The lower_barrier must be 0 or above and below the upper_barrier, not "
            f"{lower_barrier!r} and {upper_barrier!r}."
        )
    prices = np.asarray(prices, dtype=float)

    if weighting == "gamma":
        if lower_barrier > 0 or upper_barrier < np.inf:
            raise InvalidArgumentError("A gamma swap has no corridor.")
        return (2 / (time_to_expiration * forward_price)) * (
            prices * np.log(prices / boundary_strike) - prices + boundary_strike
        )

    counted = np.clip(prices, lower_barrier, upper_barrier)
    start = float(np.clip(boundary_strike, lower_barrier, upper_barrier))
    return (2 / time_to_expiration) * (
        prices * (1 / start - 1 / counted) - np.log(counted / start)
    )


def get_weighted_variance_swap_fair_strike(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    weighting: str = "variance",
    lower_barrier: float = 0.0,
    upper_barrier: float = np.inf,
    boundary_strike: float | None = None,
) -> float:
    """
    Calculate the fair strike of a variance, gamma or corridor variance swap from the option
    prices of one expiry.

    The formula is as follows:

        - Fair Variance = E(f(S_T)) - f(F)

    with F the forward price, f the payoff from `get_weighted_variance_payoff` and E the
    expectation from `get_replicated_payoff`, which replicates the payoff exactly at the strikes
    and takes it as linear between them.

    The prices may follow any continuous process. A corridor or gamma swap that weighs with the
    stock price rather than the forward price needs options of every expiry in between when the
    interest rate and the dividend yield differ (Lee, 2008), so for those it is an approximation.

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        forward_price (float): The forward price F of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration T in years.
        weighting (str, optional): The weight of the variance. Options are: "variance" (1, within
            the corridor when there is one), "gamma" (the price relative to the forward price).
            Defaults to "variance".
        lower_barrier (float, optional): The lower barrier of the corridor, a price. Defaults to
            0, no lower barrier.
        upper_barrier (float, optional): The upper barrier of the corridor, a price. Defaults to
            infinity, no upper barrier.
        boundary_strike (float | None, optional): The strike S* between the puts and the calls,
            one of the strikes. Defaults to None, the highest strike at or below the forward
            price.

    Returns:
        float: The fair strike as an annualized variance, as a decimal. NaN when the boundary
        strike lacks a put or call price or either side has fewer than two priced strikes.

    Raises:
        InvalidArgumentError: If the weighting or the corridor is invalid.
    """
    if boundary_strike is None:
        strikes = np.asarray(strike_prices, dtype=float)
        below = strikes[strikes <= forward_price]
        if below.size == 0:
            return np.nan
        boundary_strike = float(below.max())

    def payoff(prices: np.ndarray) -> np.ndarray:
        return get_weighted_variance_payoff(
            prices,
            boundary_strike,
            forward_price,
            time_to_expiration,
            weighting,
            lower_barrier,
            upper_barrier,
        )

    expected = get_replicated_payoff(
        strike_prices,
        call_prices,
        put_prices,
        boundary_strike,
        risk_free_rate,
        time_to_expiration,
        payoff,
    )
    return float(expected - payoff(np.array([forward_price]))[0])


def get_volatility_swap_payoff(prices: np.ndarray, forward_price: float) -> np.ndarray:
    """
    Calculate the payoff at expiration whose value is the expected realized volatility: the
    synthetic volatility swap of Carr and Lee (2009). It looks like a straddle at the forward
    price with a convex left arm and a concave right arm.

    The formula is as follows:

        - f(S_T) = sqrt(pi / 2) * exp(x / 2) * abs(x * I_0(x / 2) - x * I_1(x / 2))
        - x = ln(S_T / F)

    where F is the forward price and $$I_0$$ and $$I_1$$ are the modified Bessel functions of the first
    kind of order 0 and 1.

    The expected value of the payoff is that of the square root of the total variance up to
    expiration when the volatility moves independently of the price. The payoff is built so that
    a correlation between the two has no first-order effect on it.

    For more information, see the following paper:

    - Carr, P. and Lee, R. (2009). "Robust Replication of Volatility Derivatives." Working paper,
      corollary 6.11.

    Args:
        prices (np.ndarray): The stock prices at expiration.
        forward_price (float): The forward price F of the underlying for the expiry.

    Returns:
        np.ndarray: The payoff at each price, a volatility over the whole period (not annualized).
    """
    half = np.log(np.asarray(prices, dtype=float) / forward_price) / 2
    # ive is the Bessel function times exp(-abs(half)), so that far strikes do not overflow.
    scale = np.exp(half + np.abs(half))
    return np.sqrt(np.pi / 2) * scale * np.abs(2 * half * (ive(0, half) - ive(1, half)))


def get_volatility_swap_fair_strike(
    strike_prices: np.ndarray,
    call_prices: np.ndarray,
    put_prices: np.ndarray,
    forward_price: float,
    risk_free_rate: float,
    time_to_expiration: float,
    boundary_strike: float | None = None,
) -> float:
    """
    Calculate the fair strike of a volatility swap, the expected realized volatility, from the
    option prices of one expiry with the method of Carr and Lee (2009).

    The formula is as follows:

        - Fair Volatility = E(f(S_T)) / sqrt(T)

    with T the time to expiration, f the payoff from `get_volatility_swap_payoff` and E the
    expectation from `get_replicated_payoff`.

    A variance swap can be replicated whatever the volatility does, a volatility swap can not.
    The strike is exact when the volatility moves independently of the price, and a correlation
    between the two has only a second-order effect on it.

    Args:
        strike_prices (np.ndarray): The strikes.
        call_prices (np.ndarray): The call price at each strike, NaN where there is none.
        put_prices (np.ndarray): The put price at each strike, NaN where there is none.
        forward_price (float): The forward price F of the underlying for the expiry.
        risk_free_rate (float): The continuously compounded risk free rate.
        time_to_expiration (float): The time to expiration T in years.
        boundary_strike (float | None, optional): The strike between the puts and the calls, one
            of the strikes. Defaults to None, the highest strike at or below the forward price.

    Returns:
        float: The fair strike as an annualized volatility, as a decimal. NaN when the boundary
        strike lacks a put or call price or either side has fewer than two priced strikes.
    """
    if boundary_strike is None:
        strikes = np.asarray(strike_prices, dtype=float)
        below = strikes[strikes <= forward_price]
        if below.size == 0:
            return np.nan
        boundary_strike = float(below.max())

    expected = get_replicated_payoff(
        strike_prices,
        call_prices,
        put_prices,
        boundary_strike,
        risk_free_rate,
        time_to_expiration,
        lambda prices: get_volatility_swap_payoff(prices, forward_price),
    )
    return float(expected / np.sqrt(time_to_expiration))


def get_realized_variance(
    prices: pd.Series | pd.DataFrame, trading_days: int = 252
) -> float | pd.Series:
    """
    Calculate the realized variance as a variance swap settles it: the annualized mean of
    the squared daily log returns, without subtracting their mean.

    The formula is as follows:

        - sigma_Realized^2 = A / N * sum(i=1..N, ln(S_i / S_{i-1})^2)

    with N the number of returns and A the trading days per year. Each column keeps its own
    history: missing prices are left out rather than counted as a zero return.

    Shares similar logic:
    - FinancePy, EquityVarianceSwap.realised_variance: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_variance_swap.py#L223

    Args:
        prices (pd.Series | pd.DataFrame): The prices, one column per ticker.
        trading_days (int, optional): The number of returns per year A. Defaults to 252.

    Returns:
        float | pd.Series: The realized variance as a decimal, per column for a DataFrame.
        NaN without any return.
    """
    squared = np.log(prices.where(prices > 0)).diff().iloc[1:] ** 2
    return squared.mean() * trading_days


def get_variance_swap_value(
    realized_variance: float,
    fair_variance: float,
    variance_strike: float,
    elapsed_fraction: float,
    remaining_time: float,
    risk_free_rate: float,
    variance_notional: float = 1.0,
) -> float:
    """
    Calculate the value of a variance swap to the buyer of variance (who receives the
    realized variance and pays the strike) during its life: what the swap is worth from the
    variance realized so far and the fair variance of the remaining time (Demeterfi, Derman,
    Kamal and Zou, 1999).

    The variance it settles on is the realized variance so far and the fair variance of the
    remaining time, weighted by their share of the whole period. The formula is as follows:

        - Value = N * exp(-r * (T - t)) * (t / T * sigma_Realized^2 + (T - t) / T * K_var(t, T) - K)

    with the variance notional N, the variance strike K, the realized variance $$sigma_Realized^2$$ up
    to t, the fair variance strike $$K_var(t, T)$$ of the remaining time and r the continuously
    compounded risk free rate. At the start ($$t = 0$$) the value is $$N * exp(-r * T) * (K_var - K)$$,
    zero for a swap struck at its fair strike.

    A variance notional N pays $$N * (sigma^2 - K)$$ on decimal variances. Quotes in vega notional
    $$N_vega$$, the profit of one volatility point (0.01 of decimal volatility) near the strike,
    translate to $$N = 100 * N_vega / (2 * sqrt(K))$$: a vega notional of 100,000 at a 20% strike is
    a variance notional of 25,000,000, which pays 102,500 when 21% is realized.

    Referenced against:
    - FinancePy, EquityVarianceSwap.value: https://github.com/domokane/FinancePy/blob/V1.1.2/financepy/products/equity/equity_variance_swap.py#L61

    Args:
        realized_variance (float): The annualized realized variance since the start.
        fair_variance (float): The fair variance strike of the remaining time.
        variance_strike (float): The variance strike K of the swap, the square of its
            volatility strike.
        elapsed_fraction (float): The share t / T of the swap's observations already made.
        remaining_time (float): The time to maturity T - t in years, for discounting.
        risk_free_rate (float): The continuously compounded risk free rate.
        variance_notional (float, optional): The variance notional N. Defaults to 1.0.

    Returns:
        float: The present value of the swap to the buyer of variance.
    """
    if not 0 <= elapsed_fraction <= 1:
        raise InvalidArgumentError(
            "The elapsed fraction of the swap must be between 0 and 1."
        )
    realized_part = (
        elapsed_fraction * realized_variance if elapsed_fraction > 0 else 0.0
    )
    expected_variance = realized_part + (1 - elapsed_fraction) * fair_variance
    return float(
        variance_notional
        * np.exp(-risk_free_rate * remaining_time)
        * (expected_variance - variance_strike)
    )


def get_variance_swap_terms(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
    prices: pd.DataFrame,
    ticker: str,
    expiration_date: str,
    strike: float | None = None,
    trade_date: str | None = None,
) -> pd.Series:
    """
    Calculate the fair strike of a variance swap on one expiry and, given a strike, the
    swap's value from the variance realized since the trade date.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        prices (pd.DataFrame): The daily (adjusted) close prices per ticker, with a daily
            PeriodIndex, for the realized variance.
        ticker (str): The ticker of the underlying.
        expiration_date (str): The expiration date of the swap.
        strike (float | None, optional): The volatility strike of the swap. Defaults to None,
            which returns the fair strike only.
        trade_date (str | None, optional): The date the swap was traded on. Defaults to None,
            a swap that starts today.

    Returns:
        pd.Series: The Forward Price, Boundary Strike, Fair Variance, Fair Volatility and Cboe
        Variance and, given a strike, the Variance Strike, Realized Variance, Elapsed Fraction
        and Variance Swap Value.
    """
    strip, forward = _get_strip_or_warn(
        calls, puts, time_to_expiration, risk_free_rate, ticker, expiration_date
    )
    below = strip.index[strip.index <= forward]
    boundary = float(below.max()) if len(below) else np.nan
    fair = (
        np.nan
        if strip.empty
        else get_variance_swap_fair_strike(
            strip.index.to_numpy(dtype=float),
            strip["Call Price"].to_numpy(),
            strip["Put Price"].to_numpy(),
            forward,
            risk_free_rate,
            time_to_expiration,
            boundary,
        )
    )
    cboe, _ = get_model_free_variance(calls, puts, time_to_expiration, risk_free_rate)
    result = {
        "Forward Price": forward,
        "Boundary Strike": boundary,
        "Fair Variance": fair,
        "Fair Volatility": np.sqrt(fair) if fair > 0 else np.nan,
        "Cboe Variance": cboe,
    }
    if strike is None:
        return pd.Series(result)

    history = prices[ticker].dropna()
    last_date = history.index[-1].to_timestamp()
    # The weekdays after the last historical date up to and including the expiry.
    remaining = int(
        np.busday_count(
            (last_date + pd.Timedelta(days=1)).date(),
            (pd.Timestamp(expiration_date) + pd.Timedelta(days=1)).date(),
        )
    )
    realized, observed = np.nan, 0
    if trade_date is not None:
        since = history[history.index >= pd.Period(trade_date, freq="D")]
        if since.empty:
            raise ValueError(
                f"The historical data of {ticker} ends before the trade date {trade_date}."
            )
        observed = len(since) - 1
        realized = float(get_realized_variance(since))
    elapsed = observed / (observed + remaining) if observed + remaining else 1.0
    result.update(
        {
            "Variance Strike": strike**2,
            "Realized Variance": realized,
            "Elapsed Fraction": elapsed,
            "Variance Swap Value": get_variance_swap_value(
                realized_variance=realized,
                fair_variance=fair,
                variance_strike=strike**2,
                elapsed_fraction=elapsed,
                remaining_time=time_to_expiration,
                risk_free_rate=risk_free_rate,
            ),
        }
    )
    return pd.Series(result)


def _get_strip_or_warn(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
    ticker: str,
    expiration_date: str,
) -> tuple[pd.DataFrame, float]:
    """
    The strip of `get_model_free_strip` and the forward price, with a warning when no options
    with a bid are left.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        ticker (str): The ticker of the underlying.
        expiration_date (str): The expiration date.

    Returns:
        tuple[pd.DataFrame, float]: The strip, empty without quotes, and the forward price.
    """
    strip, forward = get_model_free_strip(
        calls, puts, time_to_expiration, risk_free_rate
    )
    if strip.empty:
        logger.warning(
            "%s has no bid quotes for its %s options to build the strip from, so its fair "
            "strikes are empty. Outside US market hours Yahoo Finance reports a bid and ask "
            "of 0; try again during market hours.",
            ticker,
            expiration_date,
            extra=logger_model.QUALIFIES_ANSWER,
        )
    return strip, forward


def get_volatility_swap_terms(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
    ticker: str,
    expiration_date: str,
) -> pd.Series:
    """
    Calculate the fair strike of a volatility swap on one expiry next to that of a variance
    swap.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        ticker (str): The ticker of the underlying.
        expiration_date (str): The expiration date of the swap.

    Returns:
        pd.Series: The Forward Price, Volatility Swap Strike, Variance Swap Strike (as a
        volatility) and Convexity Adjustment. The strikes are NaN without a strip of options
        with a bid.
    """
    strip, forward = _get_strip_or_warn(
        calls, puts, time_to_expiration, risk_free_rate, ticker, expiration_date
    )
    inputs = (
        strip.index.to_numpy(dtype=float),
        strip["Call Price"].to_numpy(),
        strip["Put Price"].to_numpy(),
        forward,
        risk_free_rate,
        time_to_expiration,
    )
    volatility = get_volatility_swap_fair_strike(*inputs)
    variance = get_weighted_variance_swap_fair_strike(*inputs)
    variance_strike = np.sqrt(variance) if variance > 0 else np.nan

    return pd.Series(
        {
            "Forward Price": forward,
            "Volatility Swap Strike": volatility,
            "Variance Swap Strike": variance_strike,
            "Convexity Adjustment": variance_strike - volatility,
        }
    )


def get_weighted_variance_swap_terms(
    calls: pd.DataFrame,
    puts: pd.DataFrame,
    time_to_expiration: float,
    risk_free_rate: float,
    ticker: str,
    expiration_date: str,
    lower_barrier: float | None = None,
    upper_barrier: float | None = None,
) -> pd.Series:
    """
    Calculate the fair strikes of a variance swap, a gamma swap and the corridor variance swaps
    below and above the forward price on one expiry.

    Args:
        calls (pd.DataFrame): The calls of one expiry, indexed by strike.
        puts (pd.DataFrame): The puts of the same expiry.
        time_to_expiration (float): The time to expiration in years.
        risk_free_rate (float): The continuously compounded risk free rate.
        ticker (str): The ticker of the underlying.
        expiration_date (str): The expiration date of the swap.
        lower_barrier (float | None, optional): The lower barrier of a corridor as a fraction of
            the forward price. Defaults to None, no lower barrier.
        upper_barrier (float | None, optional): The upper barrier of a corridor as a fraction of
            the forward price. Defaults to None, no upper barrier.

    Returns:
        pd.Series: The Forward Price, Fair Variance, Gamma Variance, Down Variance, Up Variance
        and Downside Share, and with a barrier the Corridor Variance. The variances are NaN
        without a strip of options with a bid.
    """
    strip, forward = _get_strip_or_warn(
        calls, puts, time_to_expiration, risk_free_rate, ticker, expiration_date
    )

    def fair_strike(**weights) -> float:
        if strip.empty:
            return np.nan
        return get_weighted_variance_swap_fair_strike(
            strip.index.to_numpy(dtype=float),
            strip["Call Price"].to_numpy(),
            strip["Put Price"].to_numpy(),
            forward,
            risk_free_rate,
            time_to_expiration,
            **weights,
        )

    fair = fair_strike()
    down = fair_strike(upper_barrier=forward)
    result = {
        "Forward Price": forward,
        "Fair Variance": fair,
        "Gamma Variance": fair_strike(weighting="gamma"),
        "Down Variance": down,
        "Up Variance": fair_strike(lower_barrier=forward),
        "Downside Share": down / fair if fair > 0 else np.nan,
    }
    if lower_barrier is not None or upper_barrier is not None:
        result["Corridor Variance"] = fair_strike(
            lower_barrier=0.0 if lower_barrier is None else lower_barrier * forward,
            upper_barrier=np.inf if upper_barrier is None else upper_barrier * forward,
        )
    return pd.Series(result)
