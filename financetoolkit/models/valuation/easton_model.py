"""Implied Cost of Capital and Analyst Forecast Module"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from financetoolkit.models.helpers import apply_elementwise

# Gebhardt, Lee and Swaminathan (2001) forecast twelve years: three years of analyst forecasts,
# a return on equity that fades linearly to its long-run target by year twelve, and the
# residual income of year twelve as a perpetuity from then on.
GLS_FORECAST_YEARS = 3
GLS_HORIZON = 12

# Claus and Thomas (2001) and Gode and Mohanram (2003) set the growth in perpetuity at the
# expected inflation, which they approximate as the 10-year risk-free rate minus 3%.
REAL_RISK_FREE_RATE = 0.03

# Gebhardt, Lee and Swaminathan take the payout of a company with negative earnings as its
# dividends over 6% of its total assets, a normal return on assets.
GLS_NORMAL_RETURN_ON_ASSETS = 0.06

# The implied rates are searched between these bounds; a valuation equation without a root
# in between (a price no rate of 0.01% to 100% explains) has no implied rate.
LOWEST_RATE = 0.0001
HIGHEST_RATE = 1.0


def get_implied_cost_of_capital(
    earnings_per_share_one: pd.Series | pd.DataFrame | float,
    earnings_per_share_two: pd.Series | pd.DataFrame | float,
    share_price: pd.Series | pd.DataFrame | float,
    dividends_per_share: pd.Series | pd.DataFrame | float,
    modified: bool = True,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate Easton's (2004) implied cost of equity capital.

    It is the expected rate of return at which the share price equals the capitalized
    next-year earnings plus the capitalized abnormal growth in earnings of the year after,
    solved from two years of earnings forecasts and the share price.

    The formula is as follows:

        - r_PEG = sqrt((EPS_2 - EPS_1) / P_0)
        - r_MPEG = A + sqrt(A^2 + (EPS_2 - EPS_1) / P_0)
        - A = DPS_1 / (2 * P_0)

    Where $$r_PEG$$ is the PEG rate, $$r_MPEG$$ the MPEG rate, $$EPS_1$$ and $$EPS_2$$ are the expected
    earnings per share of the next two years, $$P_0$$ the share price today and $$DPS_1$$ the expected
    dividends per share of the next year. The MPEG rate is the positive root of Easton's
    valuation equation, whose formula is as follows (the second line is the first simplified):

        - P_0 = EPS_1 / r + (EPS_2 + r * DPS_1 - (1 + r) * EPS_1) / r^2
        - P_0 = (EPS_2 + r * DPS_1 - EPS_1) / r^2

    It is the capitalized next-year earnings plus the capitalized abnormal growth in earnings, which
    assumes the abnormal growth in earnings stays constant after the second year. The
    PEG rate leaves out the dividends (DPS₁ = 0), so it ignores the earnings on reinvested
    dividends; the MPEG rate is the one Easton prefers. The rate is a yearly rate, annually
    compounded, as are the earnings and dividends it is based on.

    See: Easton, P. D. (2004). PE Ratios, PEG Ratios, and Estimating the Implied Expected Rate
    of Return on Equity Capital. The Accounting Review, 79(1), 73-95.

    Args:
        earnings_per_share_one (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the next year (EPS₁).
        earnings_per_share_two (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the year after (EPS₂).
        share_price (pd.Series | pd.DataFrame | float): The share price today (P₀).
        dividends_per_share (pd.Series | pd.DataFrame | float): The expected dividends per share
            of the next year (DPS₁), used by the MPEG rate only.
        modified (bool, optional): Whether to return the MPEG rate (with dividends) instead of
            the PEG rate. Defaults to True.

    Returns:
        pd.Series | pd.DataFrame | float: The implied cost of equity capital as a decimal, NaN
            where the earnings do not grow (EPS₂ ≤ EPS₁), the share price is not positive or
            the root's argument is not positive.
    """
    earnings_growth = earnings_per_share_two - earnings_per_share_one
    if not isinstance(share_price, pd.Series | pd.DataFrame) and not share_price > 0:
        return np.nan

    half_dividend_yield = dividends_per_share / (2 * share_price) if modified else 0.0

    # The positive root of Easton's quadratic in r. Only growing earnings and a positive price give a real, positive rate; anything else has no implied rate in the model and is NaN, never 0.  # noqa: E501
    argument = half_dividend_yield**2 + earnings_growth / share_price
    valid = (earnings_growth > 0) & (share_price > 0) & (argument > 0)

    if isinstance(argument, pd.Series | pd.DataFrame):
        return half_dividend_yield + np.sqrt(argument.where(valid))

    return float(half_dividend_yield + np.sqrt(argument)) if valid else np.nan


def _solve_rate(difference, lower: float = LOWEST_RATE) -> float:
    """
    The rate within (lower, `HIGHEST_RATE`) at which a valuation equation's value minus the price
    is zero, NaN when the difference does not change sign in between.
    """
    try:
        low, high = difference(lower), difference(HIGHEST_RATE)
    except (ZeroDivisionError, OverflowError):
        return np.nan
    if not (np.isfinite(low) and np.isfinite(high)) or low * high > 0:
        return np.nan
    return float(brentq(difference, lower, HIGHEST_RATE, maxiter=500))


def get_forecast_payout_ratio(
    dividends: pd.Series | pd.DataFrame | float,
    net_income: pd.Series | pd.DataFrame | float,
    total_assets: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the payout ratio the residual income models of the implied cost of capital
    assume for every forecast year (Gebhardt, Lee and Swaminathan, 2001).

    The dividends count by their size. The first line applies to a positive Net Income, the
    second to a Net Income of zero or less (a normal return on assets of 6%).

    The formula is as follows:

        - Payout Ratio = abs(Dividends) / Net Income if Net Income > 0
        - Payout Ratio = abs(Dividends) / (0.06 * Total Assets) if Net Income <= 0

    The ratio is kept within 0 and 1: a company paying out more than it earns cannot keep
    doing so in a forecast built on clean surplus accounting.

    See: Gebhardt, W. R., Lee, C. M. C. and Swaminathan, B. (2001). Toward an Implied Cost of
    Capital. Journal of Accounting Research, 39(1), 135-176.

    Args:
        dividends (pd.Series | pd.DataFrame | float): The dividends paid over the year, as a
            positive amount.
        net_income (pd.Series | pd.DataFrame | float): The net income of the year.
        total_assets (pd.Series | pd.DataFrame | float): The total assets at the end of the
            year.

    Returns:
        pd.Series | pd.DataFrame | float: The payout ratio as a decimal within 0 and 1.
    """
    dividends = abs(dividends)
    earnings = (
        net_income if not isinstance(net_income, int | float) else float(net_income)
    )
    normal_earnings = GLS_NORMAL_RETURN_ON_ASSETS * total_assets

    if isinstance(earnings, pd.Series | pd.DataFrame):
        payout = (dividends / earnings.where(earnings > 0)).fillna(
            dividends / normal_earnings.where(normal_earnings > 0)
            if isinstance(normal_earnings, pd.Series | pd.DataFrame)
            else dividends / normal_earnings
        )
        return payout.clip(lower=0, upper=1)

    payout = dividends / earnings if earnings > 0 else dividends / normal_earnings
    return float(min(max(payout, 0.0), 1.0))


def _gebhardt_lee_swaminathan_rate(
    book_value_per_share: float,
    earnings_per_share_one: float,
    earnings_per_share_two: float,
    earnings_per_share_three: float,
    share_price: float,
    payout_ratio: float,
    target_return_on_equity: float,
) -> float:
    """The Gebhardt, Lee and Swaminathan rate of one company and period, see the public function."""
    inputs = [
        book_value_per_share,
        earnings_per_share_one,
        earnings_per_share_two,
        earnings_per_share_three,
        share_price,
        payout_ratio,
        target_return_on_equity,
    ]
    if (
        any(np.isnan(value) for value in inputs)
        or book_value_per_share <= 0
        or share_price <= 0
    ):
        return np.nan

    retention = 1 - payout_ratio
    book_values = [book_value_per_share]
    returns_on_equity = []
    for earnings in [
        earnings_per_share_one,
        earnings_per_share_two,
        earnings_per_share_three,
    ]:
        if book_values[-1] <= 0:
            return np.nan
        returns_on_equity.append(earnings / book_values[-1])
        book_values.append(book_values[-1] + earnings * retention)

    # From year four on the return on equity fades linearly to the target, reached in year twelve.
    last_forecast = returns_on_equity[-1]
    fade_years = GLS_HORIZON - GLS_FORECAST_YEARS
    for year in range(GLS_FORECAST_YEARS + 1, GLS_HORIZON + 1):
        return_on_equity = last_forecast + (year - GLS_FORECAST_YEARS) / fade_years * (
            target_return_on_equity - last_forecast
        )
        returns_on_equity.append(return_on_equity)
        book_values.append(book_values[-1] * (1 + return_on_equity * retention))

    def difference(rate: float) -> float:
        value = book_value_per_share
        for year in range(1, GLS_HORIZON):
            value += (
                (returns_on_equity[year - 1] - rate)
                * book_values[year - 1]
                / (1 + rate) ** year
            )
        value += (
            (returns_on_equity[GLS_HORIZON - 1] - rate)
            * book_values[GLS_HORIZON - 1]
            / (rate * (1 + rate) ** (GLS_HORIZON - 1))
        )
        return value - share_price

    return _solve_rate(difference)


def get_gebhardt_lee_swaminathan_cost_of_capital(
    book_value_per_share: pd.Series | pd.DataFrame | float,
    earnings_per_share_one: pd.Series | pd.DataFrame | float,
    earnings_per_share_two: pd.Series | pd.DataFrame | float,
    earnings_per_share_three: pd.Series | pd.DataFrame | float,
    share_price: pd.Series | pd.DataFrame | float,
    payout_ratio: pd.Series | pd.DataFrame | float,
    target_return_on_equity: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the implied cost of equity capital of Gebhardt, Lee and Swaminathan (2001): the
    discount rate at which a residual income valuation over twelve years equals the share price.

    The return on equity of the first three years follows from the analysts' earnings
    forecasts, fades linearly to a long-run target return on equity by year twelve, and the
    residual income of year twelve is kept as a perpetuity. The book value grows by clean
    surplus accounting: the earnings that are not paid out.

    The formula is as follows:

        - P_0 = B_0 + sum(t=1..11, (FROE_t - r) * B(t-1) / (1 + r)^t) + (FROE_12 - r) * B_11 / (r * (1 + r)^11)
        - FROE_t = EPS_t / B(t-1) if t <= 3
        - FROE_t = FROE_3 + (t - 3) / 9 * (Target ROE - FROE_3) if t >= 4
        - B_t = B(t-1) + FROE_t * B(t-1) * (1 - Payout Ratio)

    Where $$B_0$$ is the book value per share today, $$EPS_t$$ the expected earnings per share of year t,
    $$FROE_t$$ the forecast return on equity of year t (t up to 12) and r the implied cost of equity,
    a yearly rate, annually compounded.

    See: Gebhardt, W. R., Lee, C. M. C. and Swaminathan, B. (2001). Toward an Implied Cost of
    Capital. Journal of Accounting Research, 39(1), 135-176.

    Args:
        book_value_per_share (pd.Series | pd.DataFrame | float): The book value of equity per
            share today (B₀).
        earnings_per_share_one (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the next year (EPS₁).
        earnings_per_share_two (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the second year (EPS₂).
        earnings_per_share_three (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the third year (EPS₃).
        share_price (pd.Series | pd.DataFrame | float): The share price today (P₀).
        payout_ratio (pd.Series | pd.DataFrame | float): The share of the earnings paid out
            in every forecast year, within 0 and 1.
        target_return_on_equity (pd.Series | pd.DataFrame | float): The return on equity the
            forecast fades to by year twelve; Gebhardt, Lee and Swaminathan take the median of
            the company's industry.

    Returns:
        pd.Series | pd.DataFrame | float: The implied cost of equity as a decimal, NaN where an
            input is missing, the book value or price is not positive, or no rate between
            0.01% and 100% solves the equation.
    """
    return apply_elementwise(
        _gebhardt_lee_swaminathan_rate,
        book_value_per_share,
        earnings_per_share_one,
        earnings_per_share_two,
        earnings_per_share_three,
        share_price,
        payout_ratio,
        target_return_on_equity,
    )


def _claus_thomas_rate(
    book_value_per_share: float,
    earnings_per_share_one: float,
    earnings_per_share_two: float,
    earnings_per_share_three: float,
    earnings_per_share_four: float,
    earnings_per_share_five: float,
    share_price: float,
    payout_ratio: float,
    perpetual_growth_rate: float,
) -> float:
    """The Claus and Thomas rate of one company and period, see the public function."""
    earnings = [
        earnings_per_share_one,
        earnings_per_share_two,
        earnings_per_share_three,
        earnings_per_share_four,
        earnings_per_share_five,
    ]
    inputs = [
        book_value_per_share,
        *earnings,
        share_price,
        payout_ratio,
        perpetual_growth_rate,
    ]
    if (
        any(np.isnan(value) for value in inputs)
        or book_value_per_share <= 0
        or share_price <= 0
    ):
        return np.nan

    book_values = [book_value_per_share]
    for value in earnings:
        book_values.append(book_values[-1] + value * (1 - payout_ratio))

    def difference(rate: float) -> float:
        abnormal = [earnings[year] - rate * book_values[year] for year in range(5)]
        value = book_value_per_share + sum(
            abnormal[year] / (1 + rate) ** (year + 1) for year in range(5)
        )
        value += (
            abnormal[4]
            * (1 + perpetual_growth_rate)
            / ((rate - perpetual_growth_rate) * (1 + rate) ** 5)
        )
        return value - share_price

    # The perpetuity needs a rate above the growth rate.
    return _solve_rate(difference, lower=max(perpetual_growth_rate, 0) + LOWEST_RATE)


def get_claus_thomas_cost_of_capital(
    book_value_per_share: pd.Series | pd.DataFrame | float,
    earnings_per_share_one: pd.Series | pd.DataFrame | float,
    earnings_per_share_two: pd.Series | pd.DataFrame | float,
    earnings_per_share_three: pd.Series | pd.DataFrame | float,
    earnings_per_share_four: pd.Series | pd.DataFrame | float,
    earnings_per_share_five: pd.Series | pd.DataFrame | float,
    share_price: pd.Series | pd.DataFrame | float,
    payout_ratio: pd.Series | pd.DataFrame | float,
    perpetual_growth_rate: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the implied cost of equity capital of Claus and Thomas (2001): the discount rate at
    which five years of abnormal earnings forecasts, growing at the expected inflation from then
    on, value the company at its share price.

    The formula is as follows:

        - P_0 = B_0 + sum(t=1..5, AE_t / (1 + r)^t) + AE_5 * (1 + g) / ((r - g) * (1 + r)^5)
        - AE_t = EPS_t - r * B(t-1)
        - B_t = B(t-1) + EPS_t * (1 - Payout Ratio)

    Where B₀ is the book value per share today, EPSₜ the expected earnings per share of year t,
    g the growth of the abnormal earnings after year five (Claus and Thomas take the expected
    inflation: the 10-year risk-free rate minus 3%) and r the implied cost of equity, a yearly
    rate, annually compounded.

    See: Claus, J. and Thomas, J. (2001). Equity Premia as Low as Three Percent? Evidence from
    Analysts' Earnings Forecasts for Domestic and International Stock Markets. The Journal of
    Finance, 56(5), 1629-1666.

    Args:
        book_value_per_share (pd.Series | pd.DataFrame | float): The book value of equity per
            share today (B₀).
        earnings_per_share_one (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the next year (EPS₁).
        earnings_per_share_two (pd.Series | pd.DataFrame | float): Those of the second year.
        earnings_per_share_three (pd.Series | pd.DataFrame | float): Those of the third year.
        earnings_per_share_four (pd.Series | pd.DataFrame | float): Those of the fourth year.
        earnings_per_share_five (pd.Series | pd.DataFrame | float): Those of the fifth year.
        share_price (pd.Series | pd.DataFrame | float): The share price today (P₀).
        payout_ratio (pd.Series | pd.DataFrame | float): The share of the earnings paid out
            in every forecast year, within 0 and 1.
        perpetual_growth_rate (pd.Series | pd.DataFrame | float): The growth of the abnormal
            earnings after year five (g).

    Returns:
        pd.Series | pd.DataFrame | float: The implied cost of equity as a decimal, NaN where an
            input is missing, the book value or price is not positive, or no rate above the
            growth rate (and up to 100%) solves the equation.
    """
    return apply_elementwise(
        _claus_thomas_rate,
        book_value_per_share,
        earnings_per_share_one,
        earnings_per_share_two,
        earnings_per_share_three,
        earnings_per_share_four,
        earnings_per_share_five,
        share_price,
        payout_ratio,
        perpetual_growth_rate,
    )


def get_ohlson_juettner_nauroth_cost_of_capital(
    earnings_per_share_one: pd.Series | pd.DataFrame | float,
    earnings_per_share_two: pd.Series | pd.DataFrame | float,
    share_price: pd.Series | pd.DataFrame | float,
    dividends_per_share: pd.Series | pd.DataFrame | float,
    perpetual_growth_rate: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the implied cost of equity capital of Ohlson and Juettner-Nauroth (2005) as Gode and
    Mohanram (2003) implement it: the rate at which next year's earnings and their short-term
    growth, decaying to a perpetual growth rate, explain the share price.

    The formula is as follows:

        - r = A + sqrt(A^2 + EPS_1 / P_0 * (g_2 - (gamma - 1)))
        - A = 0.5 * ((gamma - 1) + DPS_1 / P_0)
        - g_2 = (EPS_2 - EPS_1) / EPS_1

    Where EPS₁ and EPS₂ are the expected earnings per share of the next two years, DPS₁ the
    dividends per share of the next year, P₀ the share price today and γ − 1 the perpetual
    growth rate of the abnormal earnings (Gode and Mohanram take the 10-year risk-free rate minus
    3%). The rate is a yearly rate, annually compounded. With γ − 1 = 0 it is Easton's (2004)
    MPEG rate.

    See: Ohlson, J. A. and Juettner-Nauroth, B. E. (2005). Expected EPS and EPS Growth as
    Determinants of Value. Review of Accounting Studies, 10(2-3), 349-365. Gode, D. and
    Mohanram, P. (2003). Inferring the Cost of Capital Using the Ohlson-Juettner Model. Review of
    Accounting Studies, 8(4), 399-431.

    Args:
        earnings_per_share_one (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the next year (EPS₁).
        earnings_per_share_two (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the year after (EPS₂).
        share_price (pd.Series | pd.DataFrame | float): The share price today (P₀).
        dividends_per_share (pd.Series | pd.DataFrame | float): The dividends per share of the
            next year (DPS₁).
        perpetual_growth_rate (pd.Series | pd.DataFrame | float): The perpetual growth rate of
            the abnormal earnings (γ − 1).

    Returns:
        pd.Series | pd.DataFrame | float: The implied cost of equity as a decimal, NaN where the
            earnings of either year or the price are not positive or the root's argument is
            negative.
    """
    half_term = 0.5 * (perpetual_growth_rate + dividends_per_share / share_price)
    short_term_growth = (
        earnings_per_share_two - earnings_per_share_one
    ) / earnings_per_share_one
    argument = half_term**2 + earnings_per_share_one / share_price * (
        short_term_growth - perpetual_growth_rate
    )
    valid = (
        (earnings_per_share_one > 0)
        & (earnings_per_share_two > 0)
        & (share_price > 0)
        & (argument >= 0)
    )

    if isinstance(argument, pd.Series | pd.DataFrame):
        return half_term + np.sqrt(argument.where(valid))

    return float(half_term + np.sqrt(argument)) if valid else np.nan


def get_gordon_cost_of_capital(
    earnings_per_share_one: pd.Series | pd.DataFrame | float,
    share_price: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the implied cost of equity capital of the Gordon (1962) growth model as Hou, van
    Dijk and Zhang (2012) apply it: the forward earnings yield.

    In the Gordon growth model the price is next year's dividend over the cost of equity minus
    the growth rate. When the retained earnings are reinvested at the cost of equity itself,
    the growth they bring is worth exactly what is retained, so the payout drops out and the
    price is next year's earnings over the cost of equity.

    The formula is as follows:

        - r = EPS_1 / P_0

    Where EPS₁ is the expected earnings per share of the next year and P₀ the share price
    today. The rate is a yearly rate, annually compounded.

    See: Gordon, M. J. (1962). The Investment, Financing, and Valuation of the Corporation.
    Irwin. Hou, K., van Dijk, M. A. and Zhang, Y. (2012). The Implied Cost of Capital: A New
    Approach. Journal of Accounting and Economics, 53(3), 504-526.

    Args:
        earnings_per_share_one (pd.Series | pd.DataFrame | float): The expected earnings per
            share of the next year (EPS₁).
        share_price (pd.Series | pd.DataFrame | float): The share price today (P₀).

    Returns:
        pd.Series | pd.DataFrame | float: The implied cost of equity as a decimal, NaN where the
            earnings or the price are not positive.
    """
    rate = earnings_per_share_one / share_price
    valid = (earnings_per_share_one > 0) & (share_price > 0)

    if isinstance(rate, pd.Series | pd.DataFrame):
        return rate.where(valid)

    return float(rate) if valid else np.nan


def get_forecast_dispersion(
    high_estimate: pd.Series | pd.DataFrame | float,
    low_estimate: pd.Series | pd.DataFrame | float,
    average_estimate: pd.Series | pd.DataFrame | float,
) -> pd.Series | pd.DataFrame | float:
    """
    Calculate the dispersion of analysts' forecasts as the range of the forecasts over the
    absolute consensus, a stand-in for the standard deviation over the absolute mean forecast of
    Diether, Malloy and Scherbina (2002) where only the highest, lowest and average forecast are
    known.

    The formula is as follows:

        - Forecast Dispersion = (High Estimate - Low Estimate) / abs(Average Estimate)

    See: Diether, K. B., Malloy, C. J. and Scherbina, A. (2002). Differences of Opinion and the
    Cross Section of Stock Returns. The Journal of Finance, 57(5), 2113-2141.

    Args:
        high_estimate (pd.Series | pd.DataFrame | float): The highest analyst estimate.
        low_estimate (pd.Series | pd.DataFrame | float): The lowest analyst estimate.
        average_estimate (pd.Series | pd.DataFrame | float): The average (consensus) estimate.

    Returns:
        pd.Series | pd.DataFrame | float: The forecast dispersion as a decimal, NaN where the
            average estimate is zero.
    """
    if isinstance(average_estimate, pd.Series | pd.DataFrame):
        return (high_estimate - low_estimate) / average_estimate.abs().where(
            average_estimate != 0
        )

    if average_estimate == 0:
        return np.nan
    return (high_estimate - low_estimate) / abs(average_estimate)
