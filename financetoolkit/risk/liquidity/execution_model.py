"""Execution Model

The cost of trading an order that is large compared with what a stock trades in a day: the price
impact to expect before trading, and how to spread the order over time to balance that impact
against the risk that the price moves while trading.

The other measures of market liquidity describe the market as it was. These models take the size
of an order and answer what it would cost.
"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.utilities.error_model import InvalidArgumentError

# The coefficients Almgren, Thum, Hauptmann and Li (2005) estimate from almost 30,000 US stock
# orders of Citigroup: the permanent and temporary impact, the exponent of the trading rate in
# the temporary impact and the exponent of the shares outstanding over the daily volume.
PERMANENT_COEFFICIENT = 0.314
TEMPORARY_COEFFICIENT = 0.142
TEMPORARY_EXPONENT = 3 / 5
SHARES_EXPONENT = 1 / 4

# An order filled along a square root impact path pays two thirds of the final impact on
# average, the integral of sqrt(x) from 0 to 1.
SQUARE_ROOT_AVERAGE = 2 / 3


def _check_positive(**values) -> None:
    """
    Raise a clear error for an argument that is not above zero. A missing value (NaN) is let
    through, as its result is missing too.

    Args:
        **values (float | pd.Series): The arguments by name.
    """
    for name, value in values.items():
        if np.any(np.asarray(value, dtype=float) <= 0):
            raise InvalidArgumentError(f"The {name} must be positive.")


def _check_volatility(volatility: float | pd.Series) -> None:
    """
    Raise a clear error for a negative volatility.

    Args:
        volatility (float | pd.Series): The volatility.
    """
    if np.any(np.asarray(volatility, dtype=float) < 0):
        raise InvalidArgumentError("The volatility can't be negative.")


def get_almgren_market_impact(
    order_shares: float | pd.Series,
    average_daily_volume: float | pd.Series,
    daily_volatility: float | pd.Series,
    shares_outstanding: float | pd.Series,
    horizon: float = 1.0,
) -> tuple[float | pd.Series, float | pd.Series, float | pd.Series]:
    """
    Calculate the expected market impact of an order with the model of Almgren, Thum, Hauptmann
    and Li (2005): how far the order moves the price for good, how much more it pays while
    trading, and the average cost of the two.

    An order moves the price in two ways. The permanent impact is the information the market
    takes from it: it depends on the size of the order only and is still there afterwards. The
    temporary impact is the price of immediacy: it depends on how fast the order trades and
    disappears when it is done. On average an order traded at an even pace pays half of the
    permanent impact, which builds up while trading, and all of the temporary impact.

    The formula is as follows:

    - Permanent Impact = 0.314 * sigma * X / V * (Theta / V)^(1 / 4)
    - Temporary Impact = 0.142 * sigma * (X / (V * T))^(3 / 5)
    - Cost = Permanent Impact / 2 + Temporary Impact

    where X is the order in shares, V the average daily volume, $$sigma$$ the daily volatility,
    $$Theta$$ the shares outstanding and T the `horizon` in trading days (of volume time). The
    coefficients are those the authors estimate for large US stocks.

    For more information, see the following paper:

    - Almgren, R., Thum, C., Hauptmann, E. and Li, H. (2005). "Direct Estimation of Equity
      Market Impact." Risk, 18(7), 58-62.

    Args:
        order_shares (float | pd.Series): The size of the order in shares, buying or selling.
        average_daily_volume (float | pd.Series): The average number of shares traded a day.
        daily_volatility (float | pd.Series): The standard deviation of the daily returns.
        shares_outstanding (float | pd.Series): The shares outstanding.
        horizon (float, optional): The trading days the order is spread over, 0.5 for half a
            day. Defaults to 1.

    Returns:
        tuple[float | pd.Series, float | pd.Series, float | pd.Series]: The permanent impact,
        the temporary impact and the cost, each as a fraction of the price (0.001 is 10 basis
        points).

    Raises:
        InvalidArgumentError: If a size, volume, number of shares or horizon is not positive,
            or the volatility is negative.
    """
    _check_positive(
        order_shares=order_shares,
        average_daily_volume=average_daily_volume,
        shares_outstanding=shares_outstanding,
        horizon=horizon,
    )
    _check_volatility(daily_volatility)
    volume_share = order_shares / average_daily_volume
    permanent = (
        PERMANENT_COEFFICIENT
        * daily_volatility
        * volume_share
        * (shares_outstanding / average_daily_volume) ** SHARES_EXPONENT
    )
    temporary = (
        TEMPORARY_COEFFICIENT
        * daily_volatility
        * (volume_share / horizon) ** TEMPORARY_EXPONENT
    )

    return permanent, temporary, permanent / 2 + temporary


def get_square_root_market_impact(
    order_shares: float | pd.Series,
    average_daily_volume: float | pd.Series,
    daily_volatility: float | pd.Series,
    coefficient: float = 1.0,
) -> tuple[float | pd.Series, float | pd.Series]:
    """
    Calculate the expected market impact of an order with the square root law: the impact grows
    with the square root of the share of the daily volume the order takes.

    The square root law is an empirical regularity found across markets, periods and trading
    styles. It says that the first shares of an order move the price the most, and that the
    pace of trading matters little within reasonable limits, so it needs no horizon.

    The formula is as follows:

    - Impact = Y * sigma * sqrt(X / V)
    - Cost = 2 / 3 * Impact

    where X is the order in shares, V the average daily volume, $$sigma$$ the daily volatility
    and Y the `coefficient`, which is close to 1. The Impact is that at the end of the order. The
    Cost is the average over its shares, as each is traded at the impact of the ones before it.

    For more information, see the following paper:

    - Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud,
      J.-P. (2011). "Anomalous Price Impact and the Critical Nature of Liquidity in Financial
      Markets." Physical Review X, 1(2), 021006.

    Args:
        order_shares (float | pd.Series): The size of the order in shares, buying or selling.
        average_daily_volume (float | pd.Series): The average number of shares traded a day.
        daily_volatility (float | pd.Series): The standard deviation of the daily returns.
        coefficient (float, optional): The coefficient Y. Defaults to 1.

    Returns:
        tuple[float | pd.Series, float | pd.Series]: The impact at the end of the order and
        its average cost, each as a fraction of the price.

    Raises:
        InvalidArgumentError: If the size, volume or coefficient is not positive, or the
            volatility is negative.
    """
    _check_positive(
        order_shares=order_shares,
        average_daily_volume=average_daily_volume,
        coefficient=coefficient,
    )
    _check_volatility(daily_volatility)
    impact = (
        coefficient * daily_volatility * (order_shares / average_daily_volume) ** 0.5
    )

    return impact, SQUARE_ROOT_AVERAGE * impact


def get_timing_risk(
    daily_volatility: float | pd.Series, horizon: float = 1.0
) -> float | pd.Series:
    """
    Calculate the timing risk of an order traded at an even pace: the standard deviation of its
    cost that comes from the price moving while it trades.

    The formula is as follows:

    - Timing Risk = sigma * sqrt(T / 3)

    where $$sigma$$ is the daily volatility and T the `horizon` in days. It is less than the
    volatility over the horizon, as the part of the order still open shrinks to nothing.

    For more information, see the following paper:

    - Almgren, R. and Chriss, N. (2001). "Optimal Execution of Portfolio Transactions."
      Journal of Risk, 3(2), 5-39.

    Args:
        daily_volatility (float | pd.Series): The standard deviation of the daily returns.
        horizon (float, optional): The trading days the order is spread over. Defaults to 1.

    Returns:
        float | pd.Series: The timing risk as a fraction of the price.

    Raises:
        InvalidArgumentError: If the horizon is not positive or the volatility is negative.
    """
    _check_positive(horizon=horizon)

    _check_volatility(daily_volatility)
    return daily_volatility * np.sqrt(horizon / 3)


def get_schedule_cost(
    holdings: np.ndarray | pd.Series,
    interval: float,
    price_volatility: float,
    temporary_impact: float,
    permanent_impact: float = 0.0,
    fixed_cost: float = 0.0,
) -> tuple[float, float]:
    """
    Calculate the expected cost of a trading schedule and its standard deviation, with the
    linear price impact of Almgren and Chriss (2001).

    The formula is as follows:

    - Expected Cost = gamma * X^2 / 2 + epsilon * sum(k=1..N, abs(n_k)) + eta_a / tau * sum(k=1..N, n_k^2)
    - Cost Deviation = sigma * sqrt(tau * sum(k=1..N, x_k^2))
    - eta_a = eta - gamma * tau / 2

    where $$x_k$$ are the shares left after interval k, $$n_k = x_{k-1} - x_k$$ the shares traded
    in it, X the order, $$tau$$ the length of an interval, $$sigma$$ the volatility of the price,
    $$eta$$ the temporary and $$gamma$$ the permanent impact and $$epsilon$$ the fixed cost.

    For more information, see the following paper:

    - Almgren, R. and Chriss, N. (2001). "Optimal Execution of Portfolio Transactions."
      Journal of Risk, 3(2), 5-39.

    Args:
        holdings (np.ndarray | pd.Series): The shares left at the start and after every
            interval, from the full order to 0.
        interval (float): The length of an interval in days.
        price_volatility (float): The daily volatility of the price, in currency per share.
        temporary_impact (float): The impact per share traded a day, in currency per share.
        permanent_impact (float, optional): The impact per share traded, in currency per
            share. Defaults to 0.
        fixed_cost (float, optional): The cost per share of any trade, such as half the
            bid-ask spread. Defaults to 0.

    Returns:
        tuple[float, float]: The expected cost and its standard deviation, in currency.

    Raises:
        InvalidArgumentError: If the interval is not positive or the volatility is negative.
    """
    _check_positive(interval=interval)
    _check_volatility(price_volatility)
    holdings = np.asarray(holdings, dtype=float)
    trades = -np.diff(holdings)
    adjusted_impact = temporary_impact - permanent_impact * interval / 2
    cost = (
        permanent_impact * holdings[0] ** 2 / 2
        + fixed_cost * np.abs(trades).sum()
        + adjusted_impact / interval * np.sum(trades**2)
    )
    deviation = price_volatility * np.sqrt(interval * np.sum(holdings[1:] ** 2))

    return float(cost), float(deviation)


def get_optimal_execution(
    order_shares: float,
    price_volatility: float,
    temporary_impact: float,
    permanent_impact: float = 0.0,
    risk_aversion: float = 1e-6,
    horizon: float = 5.0,
    intervals: int = 5,
) -> tuple[pd.Series, float]:
    """
    Calculate the optimal schedule to trade an order with the model of Almgren and Chriss
    (2001): how many shares to have left after each interval so that the expected cost plus the
    risk aversion times the variance of the cost is as low as possible.

    Trading fast costs more price impact, trading slowly leaves more of the order exposed to the
    price. Without risk aversion the order is best traded at an even pace. The more averse to
    risk, the larger the part that is traded at the start.

    The formula is as follows:

    - x_k = X * S(T - k * tau) / S(T)
    - S(u) = exp(kappa * u) - exp(-kappa * u)
    - kappa = ln(1 + w + sqrt(w * (w + 2))) / tau
    - w = tau^2 * lambda * sigma^2 / (2 * eta_a)
    - eta_a = eta - gamma * tau / 2

    where X is the order, T the `horizon`, $$tau$$ the length of an interval, $$lambda$$ the
    `risk_aversion`, $$sigma$$ the volatility of the price and $$eta$$ and $$gamma$$ the temporary and
    permanent impact. The half-life $$1 / kappa$$ is the time in which the position falls by a
    factor e when the horizon is no constraint. It depends on the stock and the risk aversion,
    not on the size of the order.

    For more information, see the following paper:

    - Almgren, R. and Chriss, N. (2001). "Optimal Execution of Portfolio Transactions."
      Journal of Risk, 3(2), 5-39.

    Args:
        order_shares (float): The size of the order in shares, buying or selling.
        price_volatility (float): The daily volatility of the price, in currency per share.
        temporary_impact (float): The impact per share traded a day, in currency per share.
        permanent_impact (float, optional): The impact per share traded, in currency per
            share. Defaults to 0.
        risk_aversion (float, optional): The cost accepted to lower the variance of the cost by
            one, per unit of currency. Defaults to 0.000001.
        horizon (float, optional): The trading days the order must be done in. Defaults to 5.
        intervals (int, optional): The number of intervals. Defaults to 5.

    Returns:
        tuple[pd.Series, float]: The shares left by time in days, from the full order at 0 to
        none at the horizon, and the half-life in days (infinite without risk aversion).

    Raises:
        InvalidArgumentError: If the size, horizon or temporary impact is not positive, there
            is no interval, the risk aversion or volatility is negative or the intervals are so
            long that the permanent impact exceeds the temporary one.
    """
    _check_positive(
        order_shares=order_shares,
        horizon=horizon,
        temporary_impact=temporary_impact,
        intervals=intervals,
    )
    _check_volatility(price_volatility)
    if risk_aversion < 0:
        raise InvalidArgumentError("The risk aversion can't be negative.")
    interval = horizon / intervals
    adjusted_impact = temporary_impact - permanent_impact * interval / 2
    if adjusted_impact <= 0:
        raise InvalidArgumentError(
            f"The intervals of {interval:g} days are too long for the permanent impact; use "
            "more intervals or a shorter horizon."
        )

    times = np.linspace(0, horizon, intervals + 1)
    # The hyperbolic arccosine of 1 + u, written so that it keeps its precision for a small u.
    excess = interval**2 * risk_aversion * price_volatility**2 / (2 * adjusted_impact)
    kappa = np.log1p(excess + np.sqrt(excess * (excess + 2))) / interval
    if kappa * horizon < 1e-8:  # noqa: PLR2004
        # The limit of the ratio, which loses its precision for a tiny kappa.
        left = 1 - times / horizon
    else:
        # The ratio of the hyperbolic sines without their overflow.
        left = (
            np.exp(-kappa * times)
            * np.expm1(-2 * kappa * (horizon - times))
            / np.expm1(-2 * kappa * horizon)
        )
    left[0], left[-1] = 1.0, 0.0

    schedule = pd.Series(
        order_shares * left, index=pd.Index(times, name="Day"), name="Shares Left"
    )

    return schedule, float(1 / kappa) if kappa > 0 else float("inf")
