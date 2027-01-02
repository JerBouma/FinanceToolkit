"""Earnings Volatility Model: the move on an earnings announcement that option prices imply."""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy.stats import norm

from financetoolkit.options.helpers import validate_numeric_inputs

# The expiries used on either side of the announcement: the closest two give the level and the
# slope of the variance there, and further ones say less about it.
EXPIRIES_PER_SIDE = 2


def get_expected_absolute_move(volatility: float) -> float:
    """
    Calculate the expected size of a price change, up or down, of which the logarithm is normally
    distributed and that does not change the price on average.

    The formula is as follows:

        - Expected Move = 4 * N(sigma / 2) - 2

    with N the cumulative standard normal distribution and σ the standard deviation of the
    logarithm of the change. For a small σ this is close to 0.8 times σ. It is also what a
    straddle at the money costs as a fraction of the forward price.

    Args:
        volatility (float): The standard deviation σ as a decimal, not per year.

    Returns:
        float: The expected absolute change as a decimal.

    Raises:
        ValueError: If the volatility is negative or NaN.
    """
    validate_numeric_inputs(volatility=volatility)
    if not volatility >= 0:
        raise ValueError(f"volatility must be 0 or above, received {volatility!r}.")

    return float(4 * norm.cdf(volatility / 2) - 2)


def _line_at(times: np.ndarray, variances: np.ndarray, time: float):
    """The value at a time of the line through two points, and its slope."""
    slope = (variances[1] - variances[0]) / (times[1] - times[0])
    return variances[0] + slope * (time - times[0]), slope


def get_earnings_volatility_terms(
    volatility: pd.Series, time_to_earnings: float
) -> pd.Series:
    """
    Calculate the volatility of the price change on an earnings announcement from the at-the-money
    implied volatilities of the expiries around it.

    The variance up to an expiry is that of the ordinary days, which grows with time, plus that of
    the announcement for an expiry after it. At the announcement it therefore makes a step:

        - Earnings Volatility = sqrt(w_after(t) - w_before(t))
        - w(T) = sigma(T)^2 * T

    with σ(T) the implied volatility of the expiry at T, t the time to the announcement and
    $$w_before$$ and $$w_after$$ the lines through w of the two closest expiries before and after it. With
    one expiry before the announcement its line starts at 0 today. With none, the ordinary
    volatility before it is taken equal to the one after, which gives the term structure estimator
    of Dubinsky, Johannes, Kaeck and Seeger (2019):

        - Earnings Volatility = sqrt((sigma(T_1)^2 - sigma(T_2)^2) / (1 / T_1 - 1 / T_2))

    With one expiry after the announcement its line has the slope of the one before.

    For more information, see the following paper:

    - Dubinsky, A., Johannes, M., Kaeck, A. and Seeger, N.J. (2019). "Option Pricing of Earnings
      Announcement Risks." The Review of Financial Studies, 32(2), 646-687.

    Args:
        volatility (pd.Series): The at-the-money implied volatility per year (decimals), indexed
            by the time to expiration in years. NaN values are left out.
        time_to_earnings (float): The time to the announcement in years, 0 or above. An expiry at
            this very time is left out.

    Returns:
        pd.Series: The Earnings Volatility and the Expected Earnings Move (not per year), the
        At-the-Money Volatility of the first expiry after the announcement, the Volatility Before
        and the Volatility After it, without the announcement and per year, the Earnings Share of
        the variance up to the first expiry after it, and the number of Expiries used. All but the
        At-the-Money Volatility and Expiries are NaN when the variance makes no upward step or
        falls with time, and when there are too few expiries.

    Raises:
        ValueError: If a time or a volatility is not above 0, or the time to earnings is below 0.
    """
    validate_numeric_inputs(time_to_earnings=time_to_earnings)
    if not time_to_earnings >= 0:
        raise ValueError(
            f"time_to_earnings must be 0 or above, received {time_to_earnings!r}."
        )
    quoted = volatility.dropna().sort_index()
    times = quoted.index.to_numpy(dtype=float)
    values = quoted.to_numpy(dtype=float)
    if not (
        np.isfinite(times) & (times > 0) & np.isfinite(values) & (values > 0)
    ).all():
        raise ValueError("The times and volatilities must be numbers above 0.")
    if len(np.unique(times)) != len(times):
        raise ValueError("Every time to expiration can be given only once.")

    variances = values**2 * times
    before = np.flatnonzero(times < time_to_earnings)[-EXPIRIES_PER_SIDE:]
    after = np.flatnonzero(times > time_to_earnings)[:EXPIRIES_PER_SIDE]

    terms = pd.Series(
        {
            "Earnings Volatility": np.nan,
            "Expected Earnings Move": np.nan,
            "At-the-Money Volatility": values[after[0]] if len(after) else np.nan,
            "Volatility Before": np.nan,
            "Volatility After": np.nan,
            "Earnings Share": np.nan,
            "Expiries": float(len(before) + len(after)),
        }
    )
    if not len(after) or len(before) + len(after) < 2:  # noqa: PLR2004
        return terms

    level_before = level_after = slope_before = slope_after = np.nan
    if len(before):
        known_times, known_variances = times[before], variances[before]
        if len(before) == 1:
            known_times = np.append(0.0, known_times)
            known_variances = np.append(0.0, known_variances)
        level_before, slope_before = _line_at(
            known_times, known_variances, time_to_earnings
        )
    if len(after) == 1:
        slope_after = slope_before
        level_after = variances[after[0]] - slope_after * (
            times[after[0]] - time_to_earnings
        )
    else:
        level_after, slope_after = _line_at(
            times[after], variances[after], time_to_earnings
        )
    if not len(before):
        slope_before = slope_after
        level_before = slope_before * time_to_earnings

    step = level_after - level_before
    if step <= 0 or slope_before < 0 or slope_after < 0:
        return terms

    terms["Earnings Volatility"] = np.sqrt(step)
    terms["Expected Earnings Move"] = get_expected_absolute_move(float(np.sqrt(step)))
    terms["Volatility Before"] = np.sqrt(slope_before)
    terms["Volatility After"] = np.sqrt(slope_after)
    terms["Earnings Share"] = step / variances[after[0]]
    return terms
