"""Return-Based Characteristics (Lottery Demand, Anchoring and Momentum Signals) Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.performance.helpers import get_rolling_factor_slope
from financetoolkit.utilities.error_model import InvalidArgumentError, validate_window
from financetoolkit.utilities.statistics_model import (
    by_own_trading_days,
    get_period_labels,
)


def get_maximum_daily_return(
    returns: pd.Series | pd.DataFrame,
    period: str = "monthly",
    top: int = 1,
) -> pd.Series | pd.DataFrame:
    """
    Calculate MAX of Bali, Cakici and Whitelaw (2011): the largest daily return within each period, or the average
    of the `top` largest, a measure of how lottery-like a stock is.

    The formula is as follows:

    - MAX(`top`) = sum(k=1..`top`, R_k) / `top`

    Where $$R_k$$ is the k-th largest daily return within the period.

    Investors who like lottery-like payoffs overpay for stocks with extreme positive daily returns, so the stocks
    with the highest MAX in a month earned lower returns in the next month (about 1% a month less for the highest
    decile than for the lowest in the paper). The paper measures it per calendar month, with $$max(1)$$ the largest
    daily return and $$max(5)$$ the average of the five largest as a robustness check.

    For more information, see the following paper:

    - Bali, T.G., Cakici, N. and Whitelaw, R.F. (2011). "Maxing Out: Stocks as Lotteries and the Cross-Section of
    Expected Returns." Journal of Financial Economics, 99(2), 427-446.

    Args:
        returns (pd.Series | pd.DataFrame): The daily returns with a daily PeriodIndex, one column per asset.
        period (str, optional): The period the largest returns are taken within. Options are: "weekly", "monthly",
            "quarterly", "yearly". Defaults to "monthly".
        top (int, optional): The number of largest daily returns averaged. Defaults to 1.

    Returns:
        pd.Series | pd.DataFrame: The MAX per period (rows) and asset (columns), NaN for a period with fewer than
        `top` returns.
    """
    validate_window("top", top, 1)
    groups = get_period_labels(returns.index, period)

    # The rank within the period, from the largest return down; missing returns get no rank.
    ranks = returns.groupby(groups).rank(ascending=False, method="first")
    largest_average = returns.where(ranks <= top).groupby(groups).mean()

    return largest_average.where(returns.groupby(groups).count() >= top)


@by_own_trading_days
def get_52_week_high_ratio(
    prices: pd.Series | pd.DataFrame,
    window: int = 252,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the 52-Week High Ratio of George and Hwang (2004): the price as a fraction of its highest price of
    the last year, how close a stock trades to the anchor investors compare it with.

    The formula is as follows:

    - High Ratio = Price_t / Max(Price, `window`)

    Where High Ratio is the 52-Week High Ratio and Max(Price, `window`) the highest price of the last `window`
    observations, t included.

    Investors anchor on the 52-week high and are reluctant to bid a stock up to it on good news, or let it fall
    far below it on bad news, so the information is absorbed slowly: stocks close to their 52-week high kept
    outperforming those far from it, and the ratio explained a large part of the profits of price momentum.
    George and Hwang divide the price at the end of a month by the highest price of the 12 months up to and
    including that day, so the ratio is at most 1.

    For more information, see the following paper:

    - George, T.J. and Hwang, C.Y. (2004). "The 52-Week High and Momentum Investing." The Journal of Finance,
    59(5), 2145-2176.

    Args:
        prices (pd.Series | pd.DataFrame): The daily prices, one column per asset.
        window (int, optional): The number of trading days of the high, the last one included. Defaults to 252.

    Returns:
        pd.Series | pd.DataFrame: The ratio, between 0 and 1, per date, NaN until `window` prices exist.
    """
    validate_window("window", window, 1)

    return prices / prices.rolling(window).max()


@by_own_trading_days
def get_information_discreteness(
    returns: pd.Series | pd.DataFrame,
    window: int = 252,
    skip: int = 21,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Information Discreteness of Da, Gurun and Warachka (2014): whether the momentum return of the
    formation period came in many small moves (continuous information) or in a few large ones (discrete
    information), the "frog in the pan" measure of momentum quality.

    The formula is as follows:

    - PRET = prod(i=1..W, 1 + Return_i) - 1
    - Information Discreteness = sign(PRET) * (Negative Share - Positive Share)

    Where the product runs over the W daily returns of the formation period, the `window` trading days up to the date
    without the last `skip` (the past 12 months without the most recent month, as for momentum), and the Negative Share
    and Positive Share are the shares of its daily returns below and above zero. A low (negative) value means a past
    winner rose on many days, or a past loser fell on many days: continuous information. Investors pay less attention to
    a series of small changes than to a few dramatic ones (the frog in slowly heated water), so momentum was strongest
    for stocks with continuous information and disappeared for those with discrete information in the paper.

    For more information, see the following paper:

    - Da, Z., Gurun, U.G. and Warachka, M. (2014). "Frog in the Pan: Continuous Information and Momentum." The
    Review of Financial Studies, 27(7), 2171-2218.

    Args:
        returns (pd.Series | pd.DataFrame): The daily returns, one column per asset.
        window (int, optional): The number of trading days back the formation period starts. Defaults to 252.
        skip (int, optional): The number of most recent trading days left out. Defaults to 21.

    Returns:
        pd.Series | pd.DataFrame: The Information Discreteness, between -1 and 1, per date, NaN until `window`
        returns exist.
    """
    validate_window("window", window, 2)
    if not 0 <= skip < window:
        raise InvalidArgumentError(
            f"skip ({skip}) is at least 0 and below the window ({window})."
        )

    formation = returns.shift(skip)
    days = window - skip

    cumulative_return = np.expm1(np.log1p(formation).rolling(days).sum())
    positive = (
        (formation > 0).astype(float).where(formation.notna()).rolling(days).mean()
    )
    negative = (
        (formation < 0).astype(float).where(formation.notna()).rolling(days).mean()
    )

    return np.sign(cumulative_return) * (negative - positive)


@by_own_trading_days
def get_time_series_momentum(
    returns: pd.Series | pd.DataFrame,
    risk_free_returns: pd.Series | pd.DataFrame,
    window: int = 252,
    target_volatility: float = 0.4,
    center_of_mass: float = 60,
    periods_per_year: float | pd.Series = 252,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Time Series Momentum position of Moskowitz, Ooi and Pedersen (2012): long when the excess return
    of the last year was positive and short when it was negative, scaled to a target volatility.

    The formula is as follows:

    - Excess Return = prod(i=1..W, 1 + Return_i) - prod(i=1..W, 1 + Risk Free Return_i)
    - sigma_t^2 = `periods_per_year` * sum(i=0..Infinity, (1 - delta) * delta^i * (Return(t-i) - EWMA Mean_t)^2)
    - Time Series Momentum = sign(Excess Return) * `target_volatility` / sigma_t

    Where the products run over the last W = `window` days and $$sigma_t$$ is the annualized exponentially weighted
    volatility of the daily returns, with the decay factor delta set by the center of mass $$delta / (1 - delta)$$, 60
    days by default. A position of 0.5 is a long position of half the capital, -2 a short position of twice the capital.
    Scaling by volatility gives every asset the same ex ante risk, the 40% target the paper uses for a single futures
    contract. In the paper the past 12-month excess return of each of 58 futures predicted its own return of the next
    month, and the strategy did best in extreme up and down markets.

    For more information, see the following paper:

    - Moskowitz, T.J., Ooi, Y.H. and Pedersen, L.H. (2012). "Time Series Momentum." Journal of Financial
    Economics, 104(2), 228-250.

    Args:
        returns (pd.Series | pd.DataFrame): The daily returns, one column per asset.
        risk_free_returns (pd.Series | pd.DataFrame): The risk free return over each daily return, on the same
            dates (one column per asset, or one Series for all).
        window (int, optional): The number of daily returns of the lookback. Defaults to 252.
        target_volatility (float, optional): The annualized volatility the position is scaled to. Defaults to 0.4.
        center_of_mass (float, optional): The center of mass of the exponential weights of the volatility, in
            days. Defaults to 60.
        periods_per_year (float | pd.Series, optional): The daily returns in a year to annualize the volatility
            with, one value or one per asset. Defaults to 252.

    Returns:
        pd.Series | pd.DataFrame: The position per date, NaN until `window` returns exist.
    """
    validate_window("window", window, 2)

    frame = returns.to_frame() if isinstance(returns, pd.Series) else returns
    risk_free = (
        risk_free_returns.reindex(columns=frame.columns)
        if isinstance(risk_free_returns, pd.DataFrame)
        else pd.DataFrame(
            {column: risk_free_returns for column in frame.columns}, index=frame.index
        )
    )
    annualization = (
        periods_per_year.reindex(frame.columns).to_numpy(dtype=float)
        if isinstance(periods_per_year, pd.Series)
        else float(periods_per_year)
    )

    excess_return = np.expm1(np.log1p(frame).rolling(window).sum()) - np.expm1(
        np.log1p(risk_free).rolling(window).sum()
    )
    # The exponentially weighted variance around the exponentially weighted mean (bias=True: the weights sum to 1).
    volatility = np.sqrt(
        frame.ewm(com=center_of_mass, min_periods=window).var(bias=True) * annualization
    )
    position = (
        np.sign(excess_return) * target_volatility / volatility.where(volatility > 0)
    )

    return position[returns.name] if isinstance(returns, pd.Series) else position


def get_residual_momentum(
    excess_returns: pd.Series | pd.DataFrame,
    factors: pd.DataFrame,
    window: int = 36,
    formation: int = 12,
    skip: int = 1,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Residual Momentum of Blitz, Huij and Martens (2011): the momentum of the part of the returns the
    Fama and French factors do not explain, standardized by its volatility.

    The formula is as follows:

    - Excess Return_t = alpha + beta_1 * MKT_t + beta_2 * SMB_t + beta_3 * HML_t + epsilon_t
    - Residual Momentum = sum(s=1..F, epsilon_s) / std(epsilon_s)

    Where $$MKT_t$$ is the market factor (Mkt-RF), the regression is ordinary least squares over the last `window`
    (36) months up to and including the month of the signal and the sum and the standard deviation run over the
    F formation months, the last `formation` months without the most recent `skip` (months t-12 up to t-2 for a
    signal used in month t). The standard deviation has $$n - 1$$ in the denominator. Ordinary
    momentum loads on the factors that did well, which made it crash when they reversed (as in 2009); ranking
    on the residuals removes those exposures, and in the paper residual momentum earned about the same return
    with half the volatility.

    For more information, see the following papers:

    - Blitz, D., Huij, J. and Martens, M. (2011). "Residual Momentum." Journal of Empirical Finance, 18(3),
    506-521.
    - Fama, E.F. and French, K.R. (1993). "Common Risk Factors in the Returns on Stocks and Bonds." Journal of
    Financial Economics, 33(1), 3-56.

    Args:
        excess_returns (pd.Series | pd.DataFrame): The monthly returns in excess of the risk free rate, one column
            per asset.
        factors (pd.DataFrame): The factor returns on the same months, one column per factor.
        window (int, optional): The number of months of the regression. Defaults to 36.
        formation (int, optional): The number of months back the formation period starts. Defaults to 12.
        skip (int, optional): The number of most recent months left out of the formation period. Defaults to 1.

    Returns:
        pd.Series | pd.DataFrame: The Residual Momentum per month, NaN for a month without `window` complete
        months of returns and factors.
    """
    validate_window("window", window, factors.shape[1] + 2)
    if not 0 <= skip < formation - 1 or formation > window:
        raise InvalidArgumentError(
            f"The formation period ({formation} months without the last {skip}) holds at least two months and "
            f"lies within the window ({window})."
        )

    frame = (
        excess_returns.to_frame()
        if isinstance(excess_returns, pd.Series)
        else excess_returns
    )
    factor_values = factors.reindex(frame.index).to_numpy(dtype=float)
    regressors = np.column_stack([np.ones(len(frame)), factor_values])
    residual_momentum = pd.DataFrame(
        index=frame.index, columns=frame.columns, dtype=np.float64
    )

    for column in frame.columns:
        values = frame[column].to_numpy(dtype=float)
        complete = ~np.isnan(values) & ~np.isnan(factor_values).any(axis=1)
        for end in range(window, len(frame) + 1):
            if not complete[end - window : end].all():
                continue
            design = regressors[end - window : end]
            target = values[end - window : end]
            coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
            residuals = (target - design @ coefficients)[
                window - formation : window - skip
            ]
            deviation = residuals.std(ddof=1)
            if deviation > 0:
                residual_momentum.iloc[
                    end - 1, residual_momentum.columns.get_loc(column)
                ] = (residuals.sum() / deviation)

    return (
        residual_momentum[excess_returns.name]
        if isinstance(excess_returns, pd.Series)
        else residual_momentum
    )


# The months of each momentum window: (the number of months, the most recent months skipped), counted back from
# the last month in the data.
MOMENTUM_WINDOWS = {
    "twelve_minus_one": (11, 1),
    "six_minus_one": (5, 1),
    "intermediate": (6, 6),
    "short_term_reversal": (1, 0),
    "medium_term_reversal": (6, 12),
    "long_term_reversal": (48, 12),
}


def get_momentum(
    returns: pd.Series | pd.DataFrame,
    method: str = "twelve_minus_one",
    years: tuple[int, int] = (2, 5),
) -> pd.Series | pd.DataFrame:
    """
    Calculate the price momentum and reversal signals of the asset pricing literature from monthly returns: the
    compound return over a window of past months, or the average return in the same calendar month of earlier
    years (seasonality).

    With month t the month after the last one in the data (the month the signal predicts), the windows are:

        - `twelve_minus_one`: the return of months t-12 to t-2 (Jegadeesh and Titman, 1993)
        - `six_minus_one`: the return of months t-6 to t-2 (Jegadeesh and Titman, 1993)
        - intermediate: the return of months t-12 to t-7 (Novy-Marx, 2012)
        - `short_term_reversal`: the return of month t-1 (Jegadeesh, 1990)
        - `medium_term_reversal`: the return of months t-18 to t-13 (De Bondt and Thaler, 1985)
        - `long_term_reversal`: the return of months t-60 to t-13 (De Bondt and Thaler, 1985)
        - seasonal: the average return of months t-12k for the years k in `years` (Heston and Sadka, 2008)
        - `off_season`: the average return of the other months of those years

    The return of a window is $$prod(1 + Return) - 1$$ over its months.

    - Jegadeesh, N. and Titman, S. (1993). "Returns to Buying Winners and Selling Losers: Implications for Stock
    Market Efficiency." The Journal of Finance, 48(1), 65-91.
    - Jegadeesh, N. (1990). "Evidence of Predictable Behavior of Security Returns." The Journal of Finance, 45(3),
    881-898.
    - Novy-Marx, R. (2012). "Is Momentum Really Momentum?" Journal of Financial Economics, 103(3), 429-453.
    - De Bondt, W.F.M. and Thaler, R. (1985). "Does the Stock Market Overreact?" The Journal of Finance, 40(3),
    793-805.
    - Heston, S.L. and Sadka, R. (2008). "Seasonality in the Cross-Section of Stock Returns." Journal of
    Financial Economics, 87(2), 418-445.

    Args:
        returns (pd.Series | pd.DataFrame): The monthly returns, one column per asset.
        method (str, optional): The signal. Options are: "twelve_minus_one", "six_minus_one", "intermediate",
            "short_term_reversal", "medium_term_reversal", "long_term_reversal", "seasonal", "off_season".
            Defaults to "twelve_minus_one".
        years (tuple[int, int], optional): The first and last year back of the seasonal and off-season averages.
            Defaults to (2, 5), the years 2 to 5 of Heston and Sadka.

    Returns:
        pd.Series | pd.DataFrame: The signal per month (the last month of the data it uses), NaN until every month
        of the window has a return.

    Raises:
        ValueError: When the years do not run from 1 up.
    """
    if method in MOMENTUM_WINDOWS:
        months, skip = MOMENTUM_WINDOWS[method]
        return np.expm1(np.log1p(returns).shift(skip).rolling(months).sum())

    first_year, last_year = years
    if not 1 <= first_year <= last_year:
        raise InvalidArgumentError(
            f"The years run from a first year of at least 1 to a last year at or after it, not {years}."
        )

    # Month t - 12k is the month 12k - 1 months before the last month in the data.
    season = [12 * year - 1 for year in range(first_year, last_year + 1)]
    lags = (
        season
        if method == "seasonal"
        else [
            lag
            for lag in range(12 * (first_year - 1), 12 * last_year)
            if lag not in season
        ]
    )

    return sum(returns.shift(lag) for lag in lags) / len(lags)


def get_liquidity_beta(
    excess_returns: pd.Series | pd.DataFrame,
    factors: pd.DataFrame,
    liquidity_factor: pd.Series,
    window: int = 60,
    minimum_observations: int = 36,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Liquidity Beta of Pastor and Stambaugh (2003): how much an asset's return moves
    with shocks to the liquidity of the whole stock market, holding the market, size and value
    factors fixed.

    The formula is as follows:

    - Excess Return_t = beta_0 + beta_L * L_t + beta_M * MKT_t + beta_S * SMB_t + beta_H * HML_t + epsilon_t
    - Liquidity Beta = beta_L

    Where $$L_t$$ is the innovation in aggregate liquidity (or the traded liquidity factor) and the
    regression is ordinary least squares on the monthly returns of the last `window` months, with
    at least `minimum_observations` of them, as the paper estimates historical liquidity betas
    from five years of monthly returns, requiring three. Stocks whose returns fall when market
    liquidity dries up (a high beta) earned about 7.5% a year more than those with a low beta,
    a premium for bearing liquidity risk.

    For more information, see the following paper:

    - Pastor, L. and Stambaugh, R. F. (2003). "Liquidity Risk and Expected Stock Returns." Journal
    of Political Economy, 111(3), 642-685.

    Args:
        excess_returns (pd.Series | pd.DataFrame): The monthly returns in excess of the risk free
            rate (one column per asset), with a monthly PeriodIndex.
        factors (pd.DataFrame): The monthly market, size and value factors (or any other control
            factors) on the same months.
        liquidity_factor (pd.Series): The monthly liquidity factor on the same months.
        window (int, optional): The number of months of each regression. Defaults to 60.
        minimum_observations (int, optional): The fewest months with a return and every factor
            a regression runs on. Defaults to 36.

    Returns:
        pd.Series | pd.DataFrame: The Liquidity Beta per month (and asset), NaN for a window with
        too few months.
    """
    validate_window("window", window, factors.shape[1] + 3)
    regressors = pd.concat([liquidity_factor.rename("Liquidity"), factors], axis=1)

    return get_rolling_factor_slope(
        excess_returns, regressors, "Liquidity", window, minimum_observations
    )


def get_intermediary_beta(
    excess_returns: pd.Series | pd.DataFrame,
    leverage_factor: pd.Series,
    window: int = 40,
    minimum_observations: int = 20,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Intermediary (Broker-Dealer Leverage) Beta of Adrian, Etula and Muir (2014): how
    much an asset's return moves with the leverage of securities broker-dealers, the risk appetite
    of the financial intermediaries that set prices.

    The formula is as follows:

    - Excess Return_t = c + beta_Lev * Leverage Factor_t + epsilon_t
    - Intermediary Beta = beta_Lev

    Where the leverage factor is the seasonally adjusted log change in broker-dealer leverage (see
    `get_leverage_factor`) and the regression is ordinary least squares on the quarterly returns of
    the last `window` quarters, with at least `minimum_observations` of them. When broker-dealers
    are forced to deleverage, their marginal value of wealth is high, so assets that fall in those
    quarters (a high beta) are risky and earn a premium: in the paper the single leverage factor
    prices the size, book-to-market, momentum and bond portfolios with a positive price of risk.

    For more information, see the following paper:

    - Adrian, T., Etula, E. and Muir, T. (2014). "Financial Intermediaries and the Cross-Section
    of Asset Returns." Journal of Finance, 69(6), 2557-2596.

    Args:
        excess_returns (pd.Series | pd.DataFrame): The quarterly returns in excess of the risk free
            rate (one column per asset), with a quarterly PeriodIndex.
        leverage_factor (pd.Series): The leverage factor on the same quarters.
        window (int, optional): The number of quarters of each regression. Defaults to 40.
        minimum_observations (int, optional): The fewest quarters with a return and a leverage
            factor a regression runs on. Defaults to 20.

    Returns:
        pd.Series | pd.DataFrame: The Intermediary Beta per quarter (and asset), NaN for a window
        with too few quarters.
    """
    validate_window("window", window, 3)

    return get_rolling_factor_slope(
        excess_returns,
        leverage_factor.rename("Leverage Factor").to_frame(),
        "Leverage Factor",
        window,
        minimum_observations,
    )
