"""Absorption Ratio and Financial Turbulence (Systemic Risk of a Set of Assets) Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd

from financetoolkit.utilities.error_model import InvalidArgumentError, validate_window
from financetoolkit.utilities.statistics_model import get_returns_between_shared_dates

# Two assets are the fewest a covariance matrix of a set of assets has more than one eigenvector for.
MINIMUM_ASSETS = 2


def get_absorption_ratio(
    returns: pd.DataFrame,
    window: int = 500,
    half_life: float = 250,
    fraction: float = 0.2,
) -> pd.Series:
    """
    Calculate the Absorption Ratio of Kritzman, Li, Page and Rigobon (2011): the share of the total variance
    of a set of assets that the largest eigenvectors of their covariance matrix explain, a measure of how
    tightly the assets move together and so of how fragile the market is.

    The formula is as follows:

    - Absorption Ratio = sum(i=1..n, sigma_{E,i}^2) / sum(j=1..N, sigma_{A,j}^2)
    - n = max(1, Round(`fraction` * N))

    Where $$sigma_{E,i}^2$$ is the variance of the i-th eigenvector (its eigenvalue, from the largest down),
    $$sigma_{A,j}^2$$ the variance of asset j, N the number of assets, Round the rounding to the nearest whole
    number and n the number of eigenvectors.
    The covariance matrix of every date is estimated from the last `window` returns, weighted
    exponentially with a weight that halves every `half_life` returns into the past (the paper uses 500 days
    with a half-life of 250 days and one fifth of the assets).

    For more information, see the following paper:

    - Kritzman, M., Li, Y., Page, S. and Rigobon, R. (2011). "Principal Components as a Measure of Systemic
    Risk." The Journal of Portfolio Management, 37(4), 112-126.

    Args:
        returns (pd.DataFrame): The returns, one column per asset. Only the dates on which every asset has a
            return are used.
        window (int, optional): The number of returns of every covariance matrix. Defaults to 500.
        half_life (float, optional): The number of returns after which the weight of a return has halved.
            Defaults to 250.
        fraction (float, optional): The share of the number of assets that sets the number of eigenvectors.
            Defaults to 0.2.

    Returns:
        pd.Series: The Absorption Ratio, between 0 and 1, on every date with `window` returns before it
        (inclusive), NaN before.
    """
    validate_window("window", window, 2)
    if returns.shape[1] < MINIMUM_ASSETS:
        raise ValueError("The Absorption Ratio needs the returns of at least 2 assets.")
    if not 0 < fraction <= 1:
        raise InvalidArgumentError(
            "The fraction of eigenvectors is above 0 and at most 1."
        )

    complete = get_returns_between_shared_dates(returns)
    values = complete.to_numpy(dtype=float)
    eigenvectors = max(1, round(fraction * values.shape[1]))

    # The newest return weighs 1, the one `half_life` returns earlier 0.5.
    weights = 0.5 ** (np.arange(window)[::-1] / half_life)
    weights = weights / weights.sum()

    absorption_ratio = np.full(len(values), np.nan)
    for end in range(window, len(values) + 1):
        sample = values[end - window : end]
        deviation = sample - weights @ sample
        covariance = (deviation * weights[:, None]).T @ deviation
        eigenvalues = np.linalg.eigvalsh(covariance)[::-1]
        total_variance = eigenvalues.sum()
        if total_variance > 0:
            absorption_ratio[end - 1] = (
                eigenvalues[:eigenvectors].sum() / total_variance
            )

    return pd.Series(absorption_ratio, index=complete.index, name="Absorption Ratio")


def get_absorption_ratio_shift(
    absorption_ratio: pd.Series,
    short_window: int = 15,
    long_window: int = 252,
) -> pd.Series:
    """
    Calculate the standardized shift of the Absorption Ratio of Kritzman, Li, Page and Rigobon (2011): how
    far its recent average lies above its average of the last year, in standard deviations of the last year.

    The formula is as follows:

    - Standardized Shift = (SMA(AR, `short_window`) - SMA(AR, `long_window`)) / StdDev(AR, `long_window`)

    Where AR is the Absorption Ratio and the means and the standard deviation (with $$n - 1$$ in the
    denominator) are taken over its last `short_window` (15 days in the paper) and `long_window` (a year)
    values. In the paper every one of the 1% worst monthly drawdowns of the U.S. stock market followed a
    shift above 1.

    For more information, see the following paper:

    - Kritzman, M., Li, Y., Page, S. and Rigobon, R. (2011). "Principal Components as a Measure of Systemic
    Risk." The Journal of Portfolio Management, 37(4), 112-126.

    Args:
        absorption_ratio (pd.Series): The Absorption Ratio per date.
        short_window (int, optional): The number of values of the recent average. Defaults to 15.
        long_window (int, optional): The number of values of the long average and the standard deviation.
            Defaults to 252.

    Returns:
        pd.Series: The standardized shift, NaN until `long_window` values of the Absorption Ratio exist.
    """
    validate_window("short_window", short_window, 1)
    validate_window("long_window", long_window, 2)

    long_average = absorption_ratio.rolling(long_window).mean()
    long_deviation = absorption_ratio.rolling(long_window).std()

    shift = (
        absorption_ratio.rolling(short_window).mean() - long_average
    ) / long_deviation.where(long_deviation > 0)

    return shift.rename("Standardized Shift")


def get_financial_turbulence(
    returns: pd.DataFrame,
    window: int = 2520,
    minimum_periods: int = 756,
) -> pd.DataFrame:
    """
    Calculate the Financial Turbulence of Kritzman and Li (2010) and its split into the Magnitude Surprise and
    the Correlation Surprise of Kinlaw and Turkington (2014): how unusual the returns of a set of assets on a
    date are given their history, in the size of the moves and in how they move together.

    The formula is as follows:

    - Turbulence = d' * Sigma^(-1) * d / N
    - Magnitude Surprise = d' * D^(-1) * d / N
    - Correlation Surprise = Turbulence / Magnitude Surprise
    - d = y - mu

    Where y are the returns of the N assets on the date, $$mu$$ and $$Sigma$$ the mean and the sample covariance matrix
    (with n - 1 in the denominator) of the returns before it and D the diagonal of Σ, the covariance matrix
    without the correlations. The Turbulence is the squared Mahalanobis distance of the returns from their
    mean divided by N, as Kinlaw and Turkington do, so it averages about 1 (Kritzman and Li report it without
    the division). The Magnitude Surprise is the average squared z-score of the returns, which ignores how
    they move together; a Correlation Surprise above 1 means the assets moved against their usual correlations
    (assets that tend to move together diverging, or the other way around). The history starts with
    `minimum_periods` returns and grows to the last `window` returns, as in Kinlaw and Turkington (3 years
    growing to 10 years of daily returns).

    For more information, see the following papers:

    - Kritzman, M. and Li, Y. (2010). "Skulls, Financial Turbulence, and Risk Management." Financial Analysts
    Journal, 66(5), 30-41.
    - Kinlaw, W. and Turkington, D. (2014). "Correlation Surprise." Journal of Asset Management, 14(6),
    385-399.
    - Chow, G., Jacquier, E., Kritzman, M. and Lowry, K. (1999). "Optimal Portfolios in Good Times and Bad."
    Financial Analysts Journal, 55(3), 65-73.

    Shares similar logic:
    - scipy, mahalanobis: https://github.com/scipy/scipy/blob/v1.18.0/scipy/spatial/distance.py#L994

    Args:
        returns (pd.DataFrame): The returns, one column per asset. Only the dates on which every asset has a
            return are used.
        window (int, optional): The largest number of earlier returns the mean and covariance matrix are
            estimated from. Defaults to 2520 (10 years of daily returns).
        minimum_periods (int, optional): The fewest earlier returns a date needs. Defaults to 756 (3 years of
            daily returns).

    Returns:
        pd.DataFrame: The Turbulence, Magnitude Surprise and Correlation Surprise per date, NaN for the first
        `minimum_periods` dates.
    """
    validate_window("window", window, 2)
    validate_window("minimum_periods", minimum_periods, 2)
    if returns.shape[1] < MINIMUM_ASSETS:
        raise ValueError(
            "The Financial Turbulence needs the returns of at least 2 assets."
        )
    if minimum_periods > window:
        raise InvalidArgumentError(
            f"minimum_periods ({minimum_periods}) is at most the window ({window})."
        )

    complete = get_returns_between_shared_dates(returns)
    values = complete.to_numpy(dtype=float)
    assets = values.shape[1]

    turbulence = np.full((len(values), 3), np.nan)
    for end in range(minimum_periods, len(values)):
        history = values[max(0, end - window) : end]
        deviation = values[end] - history.mean(axis=0)
        covariance = np.cov(history, rowvar=False, ddof=1)
        variances = np.diag(covariance)
        if not (variances > 0).all():
            continue
        # The pseudo-inverse keeps a value when two assets are (almost) perfectly correlated.
        distance = deviation @ np.linalg.pinv(covariance) @ deviation / assets
        magnitude = (deviation**2 / variances).sum() / assets
        turbulence[end] = [
            distance,
            magnitude,
            distance / magnitude if magnitude > 0 else np.nan,
        ]

    return pd.DataFrame(
        turbulence,
        index=complete.index,
        columns=["Turbulence", "Magnitude Surprise", "Correlation Surprise"],
    )
