"""Independence Tests Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy import stats

from financetoolkit.econometrics.helpers import run_per_series
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

RUNS_CUTOFFS = ("mean", "median", "zero")

# The runs test needs observations on both sides of the cutoff, and its normal approximation
# a handful of each.
MINIMUM_RUNS_OBSERVATIONS = 2

# BDS (1996) recommend a distance of 0.5 to 2 standard deviations of the series; 1.5 is the
# middle of that range.
BDS_DISTANCE = 1.5

# The BDS statistic needs a few hundred observations for its normal approximation; below 20
# there is too little to embed.
MINIMUM_BDS_OBSERVATIONS = 20


def get_runs_test_statistics(values: np.ndarray, cutoff: str = "mean") -> pd.Series:
    """
    Calculate the Wald-Wolfowitz runs test of one series: whether the observations above and
    below a cutoff follow each other at random, judged by the number of runs.

    A run is a stretch of consecutive observations on the same side of the cutoff. Too few
    runs mean the series stays on one side (trends or momentum), too many that it alternates
    (mean reversion). Observations equal to the cutoff belong to neither side and are left
    out.

    The formula is as follows:

    - n₁ and n₂, the number of observations above and below the cutoff, and n = n₁ + n₂
    - R, the number of runs, one plus the number of times the side changes
    - E[R] = 2n₁n₂ / n + 1 and Var[R] = 2n₁n₂(2n₁n₂ - n) / (n²(n - 1))
    - Z = (R - E[R]) / √Var[R], standard normal, with P-Value = 2·(1 - Φ(|Z|))

    For more information, see the following paper:

    - Wald, A. and Wolfowitz, J. (1940). "On a Test Whether Two Samples are from the Same
    Population." The Annals of Mathematical Statistics, 11(2), 147-162.

    Referenced against:
    - statsmodels, runstest_1samp: https://www.statsmodels.org/stable/generated/statsmodels.sandbox.stats.runs.runstest_1samp.html

    Args:
        values (np.ndarray): The series, without missing values, in time order.
        cutoff (str, optional): The value that splits the observations. Options are: "mean"
            (the mean of the series), "median" (its median), "zero" (0, the sign of a return).
            Defaults to "mean".

    Returns:
        pd.Series: The number of runs, the expected number, the Z-statistic, its p-value and
        the observations above and below the cutoff, NaN when one side has none.
    """
    level = {"mean": np.mean, "median": np.median}.get(cutoff, lambda _: 0.0)(values)
    sides = np.sign(values - level)
    sides = sides[sides != 0]
    above = int(np.sum(sides > 0))
    below = int(np.sum(sides < 0))
    count = above + below

    if above < 1 or below < 1 or count <= MINIMUM_RUNS_OBSERVATIONS:
        statistic = expected = p_value = runs = np.nan
    else:
        runs = int(1 + np.sum(sides[1:] != sides[:-1]))
        product = 2 * above * below
        expected = product / count + 1
        variance = product * (product - count) / (count**2 * (count - 1))
        statistic = (runs - expected) / np.sqrt(variance)
        p_value = 2 * stats.norm.sf(abs(statistic))

    return pd.Series(
        {
            "Runs": runs,
            "Expected Runs": expected,
            "Z-Statistic": statistic,
            "P-Value": p_value,
            "Observations Above": above,
            "Observations Below": below,
        },
        dtype=float,
    )


def get_runs_test(
    returns: pd.Series | pd.DataFrame, cutoff: str = "mean"
) -> pd.Series | pd.DataFrame:
    """
    Calculate the Wald-Wolfowitz runs test of every series: whether the observations above and
    below a cutoff follow each other at random. See `get_runs_test_statistics` for the formula.

    Args:
        returns (pd.Series | pd.DataFrame): The values, a column per series, with dates or
            (period, date) as the index. Each series is tested on its own observations.
        cutoff (str, optional): The value that splits the observations. Options are: "mean"
            (the mean of the series), "median" (its median), "zero" (0, the sign of a return).
            Defaults to "mean".

    Returns:
        pd.Series | pd.DataFrame: The runs, expected runs, Z-statistic, p-value and the
        observations above and below the cutoff, a column per series.
    """
    check_option("cutoff", cutoff, RUNS_CUTOFFS)

    return run_per_series(returns, get_runs_test_statistics, cutoff=cutoff)


def get_bds_test_statistics(
    values: np.ndarray, dimension: int = 2, distance: float = BDS_DISTANCE
) -> pd.Series:
    """
    Calculate the BDS test of one series: whether its observations are independent and
    identically distributed, against any form of dependence, linear or not.

    The test compares the share of pairs of m-histories (m consecutive observations) that are
    all within ε of each other with what independence implies: the m-th power of the share
    of single observations within ε. Applied to the residuals of a fitted model (or to returns
    after removing their autocorrelation) a rejection points to nonlinear dependence such as
    volatility clustering or chaos.

    The formula is as follows:

    - Iₛₜ = 1 if |xₛ - xₜ| < ε, else 0, with ε = `distance` × the standard deviation of x (ddof = 1)
    - Cₘ = 2 / (nₘ(nₘ - 1))·Σ(s<t) Π(j=0..m-1) Iₛ₊ⱼ,ₜ₊ⱼ, the correlation integral over the
      nₘ = n - m + 1 histories of length m
    - C = C₁ over all n observations and C₁,ₘ = C₁ over the last nₘ observations
    - K = Σₜ(rₜ² - rₜ) / (n(n - 1)(n - 2)), with rₜ = Σ(s≠t) Iₛₜ, the probability that two
      observations are both within ε of a third
    - σₘ² = 4·(Kᵐ + 2·Σ(j=1..m-1) Kᵐ⁻ʲ·C²ʲ + (m - 1)²·C²ᵐ - m²·K·C²ᵐ⁻²)
    - W = √nₘ·(Cₘ - C₁,ₘᵐ) / σₘ, standard normal under independence, with
      P-Value = 2·(1 - Φ(|W|))

    The correlation integral of single observations over the same nₘ observations as Cₘ
    follows Kanzler (1999), which keeps the test correctly sized in smaller samples.

    For more information, see the following papers:

    - Brock, W.A., Dechert, W.D., Scheinkman, J.A. and LeBaron, B. (1996). "A Test for
    Independence Based on the Correlation Dimension." Econometric Reviews, 15(3), 197-235.
    - Kanzler, L. (1999). "Very Fast and Correctly Sized Estimation of the BDS Statistic."
    Working paper, University of Oxford.

    Referenced against:
    - statsmodels, bds: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.bds.html

    Args:
        values (np.ndarray): The series, without missing values, in time order.
        dimension (int, optional): The embedding dimension m, at least 2. Defaults to 2.
        distance (float, optional): The distance ε in standard deviations (ddof = 1) of the
            series. Defaults to 1.5.

    Returns:
        pd.Series: The BDS statistic, its p-value, the correlation integrals Cₘ and C₁,ₘ and
        ε, NaN for fewer than 20 observations or a series without variation.
    """
    count = len(values)
    deviation = values.std(ddof=1) if count > 1 else 0.0
    result = {
        "BDS Statistic": np.nan,
        "P-Value": np.nan,
        "Correlation Integral": np.nan,
        "Correlation Integral (Dimension 1)": np.nan,
        "Epsilon": np.nan,
    }

    if count < max(MINIMUM_BDS_OBSERVATIONS, dimension + 2) or deviation == 0:
        return pd.Series(result)

    epsilon = distance * deviation
    close = np.abs(values[:, None] - values[None, :]) < epsilon
    np.fill_diagonal(close, False)

    within = close.sum(axis=1).astype(float)
    pair_share = within.sum() / (count * (count - 1))
    triple_share = np.sum(within**2 - within) / (count * (count - 1) * (count - 2))

    histories = count - dimension + 1
    single = close[dimension - 1 :, dimension - 1 :]
    joint = single.copy()
    for shift in range(1, dimension):
        joint &= close[
            dimension - 1 - shift : count - shift, dimension - 1 - shift : count - shift
        ]
    pairs = histories * (histories - 1)
    correlation = joint.sum() / pairs
    correlation_single = single.sum() / pairs

    variance = 4 * (
        triple_share**dimension
        + 2
        * sum(
            triple_share ** (dimension - j) * pair_share ** (2 * j)
            for j in range(1, dimension)
        )
        + (dimension - 1) ** 2 * pair_share ** (2 * dimension)
        - dimension**2 * triple_share * pair_share ** (2 * dimension - 2)
    )

    if variance <= 0:
        return pd.Series(result | {"Epsilon": epsilon})

    statistic = (
        np.sqrt(histories)
        * (correlation - correlation_single**dimension)
        / np.sqrt(variance)
    )

    return pd.Series(
        {
            "BDS Statistic": float(statistic),
            "P-Value": float(2 * stats.norm.sf(abs(statistic))),
            "Correlation Integral": float(correlation),
            "Correlation Integral (Dimension 1)": float(correlation_single),
            "Epsilon": float(epsilon),
        }
    )


def get_bds_test(
    returns: pd.Series | pd.DataFrame,
    dimension: int = 2,
    distance: float = BDS_DISTANCE,
) -> pd.Series | pd.DataFrame:
    """
    Calculate the BDS test of every series: whether its observations are independent and
    identically distributed. See `get_bds_test_statistics` for the formula.

    Args:
        returns (pd.Series | pd.DataFrame): The values, a column per series, with dates or
            (period, date) as the index. Each series is tested on its own observations.
        dimension (int, optional): The embedding dimension, at least 2. Defaults to 2.
        distance (float, optional): The distance ε in standard deviations of the series,
            above 0. Defaults to 1.5.

    Returns:
        pd.Series | pd.DataFrame: The BDS statistic, its p-value, the correlation integrals
        and ε, a column per series.
    """
    if int(dimension) != dimension or dimension < 2:  # noqa: PLR2004
        raise InvalidArgumentError(
            f"dimension must be a whole number of at least 2, not {dimension}."
        )
    if not distance > 0:
        raise InvalidArgumentError(
            f"distance must be above 0 (BDS recommend 0.5 to 2), not {distance}."
        )

    return run_per_series(
        returns, get_bds_test_statistics, dimension=int(dimension), distance=distance
    )
