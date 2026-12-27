"""Black Scholes Greeks Model"""

__docformat__ = "google"

import numpy as np
from scipy.stats import norm

from financetoolkit.options import helpers
from financetoolkit.options.pricing import black_scholes_model


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_delta(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the Option Delta using the Black-Scholes formula: how much the option value
    changes for a 1.00 change in the price of the underlying asset.

    Args:
        stock_price (float | np.ndarray | pd.Series): Current stock price, or an array
            or Series of stock prices.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Option Delta values.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )

    if put_option:
        option_delta = -np.exp(-dividend_yield * time_to_expiration) * norm.cdf(-d1)

    else:
        option_delta = np.exp(-dividend_yield * time_to_expiration) * norm.cdf(d1)

    return option_delta


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_dual_delta(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate Dual Delta using the Black-Scholes formula: how much the option value changes
    for a 1.00 change in the strike price.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Dual Delta value.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
    )

    if put_option:
        dual_delta = np.exp(-risk_free_rate * time_to_expiration) * norm.cdf(-d2)
    else:
        dual_delta = -np.exp(-risk_free_rate * time_to_expiration) * norm.cdf(d2)

    return dual_delta


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_vega(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate the Option Vega using the Black-Scholes formula: how much the option value
    changes for a one percentage point change in the volatility of the underlying asset.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.

    Returns:
        float: Option Vega value.

    Notes:
        The raw derivative dV/dsigma is divided by 100, so the returned value is the
        change in the option value per 1 percentage point change in volatility. The
        higher order volatility Greeks (Vanna, Vomma, Zomma, Vera, Ultima) are returned
        unscaled, per 1.00 of volatility; only Vega and Veta carry the 1/100 factor.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    vega = (
        stock_price
        * np.exp(-dividend_yield * time_to_expiration)
        * norm.pdf(d1)
        * np.sqrt(time_to_expiration)
    )

    # Divide by 100 to get the vega value
    vega = vega / 100

    return vega


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_theta(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the Option Theta using the Black-Scholes formula: how much the option value
    changes as time passes, its time decay.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Option Theta value.

    Notes:
        Theta is dV/dt, the change in the option value as calendar time passes, which is
        the negative of the derivative with respect to the time to maturity. It is
        divided by 365, so the returned value is the change per calendar day rather than
        per year. A long option normally has a negative Theta.

        With the forward exactly at the strike at expiration or without volatility (a
        tie), Theta is NaN at expiration, where the time decay of an at-the-money option
        grows without bound, and the value of the closed form without volatility.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    if put_option:
        theta = (
            -np.exp(-dividend_yield * time_to_expiration)
            * (stock_price * norm.pdf(d1) * volatility)
            / (2 * np.sqrt(time_to_expiration))
            + risk_free_rate
            * strike_price
            * np.exp(-risk_free_rate * time_to_expiration)
            * norm.cdf(-d2)
            - dividend_yield
            * stock_price
            * np.exp(-dividend_yield * time_to_expiration)
            * norm.cdf(-d1)
        )
    else:
        theta = (
            -np.exp(-dividend_yield * time_to_expiration)
            * (stock_price * norm.pdf(d1) * volatility)
            / (2 * np.sqrt(time_to_expiration))
            - risk_free_rate
            * strike_price
            * np.exp(-risk_free_rate * time_to_expiration)
            * norm.cdf(d2)
            + dividend_yield
            * stock_price
            * np.exp(-dividend_yield * time_to_expiration)
            * norm.cdf(d1)
        )

    # Without uncertainty left (at expiration or without volatility) the option is worth its
    # discounted intrinsic value off the strike, so only the carry of the strike and of the
    # stock remains: -r K e^(-r t) + q S e^(-q t) for a call in the money, mirrored for a put.  # noqa: E501
    if put_option:
        limit = risk_free_rate * strike_price * np.exp(
            -risk_free_rate * time_to_expiration
        ) * norm.cdf(-d2) - dividend_yield * stock_price * np.exp(
            -dividend_yield * time_to_expiration
        ) * norm.cdf(
            -d1
        )
    else:
        limit = -risk_free_rate * strike_price * np.exp(
            -risk_free_rate * time_to_expiration
        ) * norm.cdf(d2) + dividend_yield * stock_price * np.exp(
            -dividend_yield * time_to_expiration
        ) * norm.cdf(
            d1
        )

    theta = helpers.apply_expiration_limit(
        theta,
        limit,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )

    # Divide by 365 to get the theta value
    theta = theta / 365

    return theta


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_rho(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the Option Rho using the Black-Scholes formula: how much the option value
    changes for a 1.00 change in the risk free rate.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Option Rho value.

    Notes:
        Rho is returned unscaled, as the change in the option value per 1.00 (i.e. 100
        percentage points) change in the risk-free rate. Divide by 100 for the more
        commonly quoted move per 1.0% per annum (100 basis points). Epsilon and Vera
        follow the same unscaled convention.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    if put_option:
        rho = (
            -strike_price
            * time_to_expiration
            * np.exp(-risk_free_rate * time_to_expiration)
            * norm.cdf(-d2)
        )
    else:
        rho = (
            strike_price
            * time_to_expiration
            * np.exp(-risk_free_rate * time_to_expiration)
            * norm.cdf(d2)
        )

    return rho


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_epsilon(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the Option Epsilon using the Black-Scholes formula: how much the option value
    changes for a 1.00 change in the dividend yield.

    It is the derivative of the option value with respect to the dividend yield, ∂V/∂q, per
    1.00 change in the dividend yield, not a percentage change. The formula is as follows:

    - Call Epsilon = -S * t * exp(-q * t) * N(d_1)
    - Put Epsilon = S * t * exp(-q * t) * N(-d_1)

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Option Epsilon value.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )

    if put_option:
        epsilon = (
            stock_price
            * time_to_expiration
            * np.exp(-dividend_yield * time_to_expiration)
            * norm.cdf(-d1)
        )
    else:
        epsilon = (
            -stock_price
            * time_to_expiration
            * np.exp(-dividend_yield * time_to_expiration)
            * norm.cdf(d1)
        )

    return epsilon


@np.errstate(divide="ignore", over="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_lambda(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate the Option Lambda using the Black-Scholes formula: the percentage change in
    the option value per percentage change in the price of the underlying asset, the
    leverage the option gives.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Option Lambda value, NaN where the option is worth nothing or so little that
            the elasticity is not finite.
    """
    delta = get_delta(
        stock_price=stock_price,
        strike_price=strike_price,
        time_to_expiration=time_to_expiration,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        dividend_yield=dividend_yield,
        put_option=put_option,
    )

    option_price = black_scholes_model.get_black_scholes(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
        put_option=put_option,
    )

    # An option worth nothing (out of the money at expiration, or deep out of the money) has
    # no elasticity, so its lambda is NaN rather than the inf of a division by zero. A price so
    # small it underflows (about 1e-300 a day before expiry) overflows the division the same way.
    lambda_value = np.asarray(delta * np.divide(stock_price, option_price), dtype=float)
    lambda_value = np.where(np.isfinite(lambda_value), lambda_value, np.nan)

    return float(lambda_value) if lambda_value.ndim == 0 else lambda_value


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_gamma(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate the Option Gamma using the Black-Scholes formula: how much the delta changes
    for a 1.00 change in the price of the underlying asset.

    Args:
        stock_price (float | np.ndarray | pd.Series): Current stock price, or an array
            or Series of stock prices.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.

    Returns:
        float: Option Gamma values.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Gamma is NaN: the kink of the payoff turns it into a Dirac delta, infinite
        at the strike and 0 beside it.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    gamma = np.exp(-dividend_yield * time_to_expiration) * (
        norm.pdf(d1) / (stock_price * volatility * np.sqrt(time_to_expiration))
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        gamma,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_dual_gamma(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Dual Gamma using the Black-Scholes formula: how much the dual delta changes
    for a 1.00 change in the strike price.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.

    Returns:
        float: Dual Gamma value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Dual Gamma is NaN: the kink of the payoff turns it into a Dirac delta,
        infinite at the strike and 0 beside it.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
    )

    dual_gamma = np.exp(-risk_free_rate * time_to_expiration) * (
        norm.pdf(d2) / (strike_price * volatility * np.sqrt(time_to_expiration))
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        dual_gamma,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_vanna(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Vanna using the Black-Scholes formula: how much the delta changes for a 1.00
    change in the volatility, or equally the vega for a 1.00 change in the price of the
    underlying asset.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.

    Returns:
        float: Vanna value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Vanna is its limit e^(-q * t) * φ(0) * √t / 2 without volatility and 0 at
        expiration.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    vanna = (
        -np.exp(-dividend_yield * time_to_expiration) * norm.pdf(d1) * (d2 / volatility)
    )

    # With the forward at the strike d1 = σ√t / 2 and d2 = -σ√t / 2, which give this finite
    # limit as the volatility goes to 0 (and 0 at expiration).
    tie_limit = (
        np.exp(-dividend_yield * time_to_expiration)
        * norm.pdf(0.0)
        * np.sqrt(time_to_expiration)
        / 2
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        vanna,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
        tie_limit=tie_limit,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_charm(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
    put_option: bool = False,
) -> float:
    """
    Calculate Charm using the Black-Scholes formula: how much the delta changes as time
    passes, the delta decay.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.
        put_option (bool): True if it's a put option, False for a call option.
            Defaults to False.

    Returns:
        float: Charm value.

    Notes:
        Charm is dDelta/dt, the change in Delta as calendar time passes, which is the
        negative of the derivative with respect to the time to maturity. Unlike Theta it
        is returned per year rather than per day; divide by 365 for delta decay per
        calendar day. Color follows the same per-year convention.

        With the forward exactly at the strike at expiration or without volatility (a
        tie), Charm is NaN at expiration, where Delta jumps at the strike. Without
        volatility it is ±q * e^(-q * t) / 2 (+ for a call, - for a put) when r = q, and
        NaN otherwise, as the forward moves through the strike as time passes.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    if put_option:
        charm = -dividend_yield * np.exp(
            -dividend_yield * time_to_expiration
        ) * norm.cdf(-d1) - np.exp(-dividend_yield * time_to_expiration) * norm.pdf(
            -d1
        ) * (
            2 * (risk_free_rate - dividend_yield) * time_to_expiration
            - d2 * volatility * np.sqrt(time_to_expiration)
        ) / (
            2 * time_to_expiration * volatility * np.sqrt(time_to_expiration)
        )

    else:
        charm = dividend_yield * np.exp(
            -dividend_yield * time_to_expiration
        ) * norm.cdf(d1) - np.exp(-dividend_yield * time_to_expiration) * norm.pdf(
            d1
        ) * (
            2 * (risk_free_rate - dividend_yield) * time_to_expiration
            - d2 * volatility * np.sqrt(time_to_expiration)
        ) / (
            2 * time_to_expiration * volatility * np.sqrt(time_to_expiration)
        )

    # Without uncertainty left Delta is e^(-q t) in the money and 0 out of it, which only
    # changes through the dividend yield.
    limit = (
        -dividend_yield * np.exp(-dividend_yield * time_to_expiration) * norm.cdf(-d1)
        if put_option
        else dividend_yield
        * np.exp(-dividend_yield * time_to_expiration)
        * norm.cdf(d1)
    )

    # With the forward at the strike and no volatility, Delta is e^(-q t) / 2 and Charm its
    # dividend carry, but only when r = q: otherwise the forward moves through the strike as
    # time passes and Delta jumps, as it does at expiration, which leaves Charm infinite (NaN).
    tie_limit = np.where(
        (np.asarray(volatility) == 0) & (np.asarray(risk_free_rate) == dividend_yield),
        (-1 if put_option else 1)
        * dividend_yield
        * np.exp(-dividend_yield * time_to_expiration)
        / 2,
        np.nan,
    )
    return helpers.apply_expiration_limit(
        charm,
        limit,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
        tie_limit=tie_limit,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_vomma(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Vomma using the Black-Scholes formula: how much the vega changes for a 1.00
    change in the volatility, the convexity of the option value in the volatility.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.

    Returns:
        float: Vomma value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Vomma is its limit 0.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    vomma = (
        stock_price
        * np.exp(-dividend_yield * time_to_expiration)
        * norm.pdf(d1)
        * np.sqrt(time_to_expiration)
        * (d1 * d2)
        / volatility
    )

    # With the forward at the strike d1 = σ√t / 2 and d2 = -σ√t / 2, which give this finite
    # limit as the volatility goes to 0 (and 0 at expiration).
    tie_limit = 0.0

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        vomma,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
        tie_limit=tie_limit,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_vera(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Vera using the Black-Scholes formula: how much the rho changes for a 1.00
    change in the volatility.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.

    Returns:
        float: Vera value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Vera is its limit -K * e^(-r * t) * φ(0) * t^1.5 / 2 without volatility and
        0 at expiration.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    vera = (
        -strike_price
        * time_to_expiration
        * np.exp(-risk_free_rate * time_to_expiration)
        * norm.pdf(d2)
        # np.divide gives inf rather than raising for a volatility of 0.0.
        * np.divide(d1, volatility)
    )

    # With the forward at the strike d1 = σ√t / 2 and d2 = -σ√t / 2, which give this finite
    # limit as the volatility goes to 0 (and 0 at expiration).
    tie_limit = (
        -strike_price
        * np.exp(-risk_free_rate * time_to_expiration)
        * norm.pdf(0.0)
        * time_to_expiration
        * np.sqrt(time_to_expiration)
        / 2
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        vera,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
        tie_limit=tie_limit,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_veta(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Veta using the Black-Scholes formula: how much the vega changes as time
    passes.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.

    Returns:
        float: Veta value.

    Notes:
        Veta is the rate of change of Vega as calendar time passes, dVega/dt, which is
        the negative of the derivative with respect to the remaining time to maturity t.
        The closed form below equals dVega/dt as it stands, so no sign is changed.

        The formula is as follows:

        - Veta = S * exp(-q * t) * phi(d_1) * sqrt(t) *
          (q + (r - q) * d_1 / (sigma * sqrt(t)) - (1 + d_1 * d_2) / (2 * t))

        Where phi is the standard normal probability density.

        This points Veta the same way as Theta, Charm and Color, which all measure the
        change per unit of time elapsed rather than per unit of remaining maturity: an
        option close to the money loses Vega as expiry approaches, so Veta is typically
        negative for it.

        The result is divided by (100 * 365), expressing it per 1 percentage point of
        volatility per calendar day.

        With the forward exactly at the strike at expiration or without volatility (a
        tie), Veta is its limit S * e^(-q * t) * φ(0) * √t * ((r + q) / 2 - 1 / (2 * t))
        / 36,500 without volatility and NaN at expiration, where it grows without bound.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    # The published closed form is dVega/dt as it stands, so Veta measures the change per unit of time elapsed, as Theta, Charm and Color do.  # noqa: E501
    veta = (
        stock_price
        * np.exp(-dividend_yield * time_to_expiration)
        * norm.pdf(d1)
        * np.sqrt(time_to_expiration)
        * (
            dividend_yield
            + ((risk_free_rate - dividend_yield) * d1)
            / (volatility * np.sqrt(time_to_expiration))
            - (1 + d1 * d2) / (2 * time_to_expiration)
        )
    )

    # Expressed per 1% change in volatility per day, matching the documented convention.
    veta = veta / (100 * 365)

    # With the forward at the strike d1 = σ√t / 2 and d2 = -σ√t / 2, which give this finite
    # limit as the volatility goes to 0. At expiration it is infinite (NaN).
    tie_limit = (
        stock_price
        * np.exp(-dividend_yield * time_to_expiration)
        * norm.pdf(0.0)
        * np.sqrt(time_to_expiration)
        * (
            (risk_free_rate + dividend_yield) / 2
            - np.divide(1, 2 * np.asarray(time_to_expiration, dtype=float))
        )
        / (100 * 365)
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        veta,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
        tie_limit=tie_limit,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_second_order_partial_derivative(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float,
) -> float:
    """
    Calculate the second order partial derivative of the Black-Scholes model with respect to
    the Strike Price: how fast the dual delta changes with the strike price, the second
    derivative of the option value with respect to the strike price.

    Args:
        stock_price (float): The current stock price.
        strike_price (float): The option's strike price.
        risk_free_rate (float): The risk-free interest rate.
        volatility (float): The volatility of the stock.
        time_to_expiration (float): The time to expiration of the option.
        dividend_yield (float): Dividend yield (annualized).

    Returns:
        float: The second order partial derivative of the Black-Scholes model with
        respect to the strike price.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), the derivative is NaN: the risk-neutral density becomes a Dirac delta at
        the strike.
    """
    # The density is per unit of strike and in logarithms of both prices.
    helpers.validate_positive_inputs(stock_price=stock_price, strike_price=strike_price)
    # The variance up to expiration as a NumPy value, so that a time to expiration or a
    # volatility of 0.0 divides to inf (and the limit below) instead of raising.
    variance = np.multiply(volatility**2, time_to_expiration)

    second_order_partial_derivative = (
        np.exp(-risk_free_rate * time_to_expiration)
        * (1 / strike_price)
        * (1 / np.sqrt(2 * np.pi * variance))
        * np.exp(
            -(1 / (2 * variance))
            * (
                np.log(strike_price / stock_price)
                - ((risk_free_rate - dividend_yield) - (0.5 * volatility**2))
                * time_to_expiration
            )
            ** 2
        )
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        second_order_partial_derivative,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_speed(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Speed using the Black-Scholes formula: how much the gamma changes for a 1.00
    change in the price of the underlying asset.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.0.

    Returns:
        float: Speed value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Speed is NaN, as the derivative of Gamma's Dirac delta.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )

    speed = (
        -np.exp(-dividend_yield * time_to_expiration)
        * (norm.pdf(d1) / (stock_price**2 * volatility * np.sqrt(time_to_expiration)))
        * ((d1 / (volatility * np.sqrt(time_to_expiration))) + 1)
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        speed,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_zomma(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Zomma using the Black-Scholes formula: how much the gamma changes for a 1.00
    change in the volatility.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.

    Returns:
        float: Zomma value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Zomma is NaN, as Gamma grows without bound there.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1, volatility=volatility, time_to_expiration=time_to_expiration
    )

    zomma = np.exp(-dividend_yield * time_to_expiration) * (
        (norm.pdf(d1) * (d1 * d2 - 1))
        / (stock_price * volatility**2 * np.sqrt(time_to_expiration))
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        zomma,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_color(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Color using the Black-Scholes formula: how much the gamma changes as time
    passes.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.

    Returns:
        float: Color value.

    Notes:
        Color is dGamma/dt, the change in Gamma as calendar time passes, which is the
        negative of the derivative with respect to the remaining time to maturity t. The
        closed form below equals dGamma/dt as it stands.

        The formula is as follows:

        - Color = exp(-q * t) * phi(d_1) / (2 * S * t * sigma * sqrt(t)) *
          (2 * q * t + 1 + (2 * (r - q) * t - d_2 * sigma * sqrt(t)) / (sigma * sqrt(t)) * d_1)

        Where phi is the standard normal probability density.

        Tables that print this expression with a leading minus sign give the derivative
        with respect to the time to maturity instead. Color here points the same way as
        Theta, Charm and Veta. The result is per year, matching Charm; divide by 365 for
        gamma decay per calendar day.

        With the forward exactly at the strike at expiration or without volatility (a
        tie), Color is NaN, as Gamma grows without bound there.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
    )

    color = (
        np.exp(-dividend_yield * time_to_expiration)
        * (
            norm.pdf(d1)
            / (
                2
                * stock_price
                * time_to_expiration
                * volatility
                * np.sqrt(time_to_expiration)
            )
        )
        * (
            2 * dividend_yield * time_to_expiration
            + 1
            + (
                (
                    2 * (risk_free_rate - dividend_yield) * time_to_expiration
                    - d2 * volatility * np.sqrt(time_to_expiration)
                )
                / (volatility * np.sqrt(time_to_expiration))
            )
            * d1
        )
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        color,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
    )


@np.errstate(divide="ignore", invalid="ignore")
@helpers.align_labelled_inputs
def get_ultima(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    risk_free_rate: float,
    volatility: float,
    dividend_yield: float = 0.0,
) -> float:
    """
    Calculate Ultima using the Black-Scholes formula: how much the vomma changes for a 1.00
    change in the volatility.

    Args:
        stock_price (float): Current stock price.
        strike_price (float): Option strike price.
        time_to_expiration (float): Time to option expiry (in years).
        risk_free_rate (float): Risk-free interest rate (annualized).
        volatility (float): Volatility of the underlying stock.
        dividend_yield (float): Dividend yield (annualized). Defaults to 0.

    Returns:
        float: Ultima value.

    Notes:
        With the forward exactly at the strike at expiration or without volatility (a
        tie), Ultima is its limit -S * e^(-q * t) * φ(0) * t^1.5 / 4 without volatility
        and 0 at expiration.
    """
    d1 = black_scholes_model.get_d1(
        stock_price=stock_price,
        strike_price=strike_price,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
        dividend_yield=dividend_yield,
    )
    d2 = black_scholes_model.get_d2(
        d1=d1,
        volatility=volatility,
        time_to_expiration=time_to_expiration,
    )

    # get_vega is scaled by 1/100, and Ultima's formula needs the raw vega.
    vega = (
        get_vega(
            stock_price=stock_price,
            strike_price=strike_price,
            time_to_expiration=time_to_expiration,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            dividend_yield=dividend_yield,
        )
        * 100
    )

    ultima = (-vega / volatility**2) * (d1 * d2 * (1 - d1 * d2) + d1**2 + d2**2)

    # With the forward at the strike d1 = σ√t / 2 and d2 = -σ√t / 2, which give this finite
    # limit as the volatility goes to 0 (and 0 at expiration).
    tie_limit = (
        -stock_price
        * np.exp(-dividend_yield * time_to_expiration)
        * norm.pdf(0.0)
        * time_to_expiration
        * np.sqrt(time_to_expiration)
        / 4
    )

    # At expiration or without volatility the curvature is gone off the strike.
    return helpers.apply_expiration_limit(
        ultima,
        0.0,
        stock_price,
        strike_price,
        time_to_expiration,
        risk_free_rate,
        volatility,
        dividend_yield,
        tie_limit=tie_limit,
    )
