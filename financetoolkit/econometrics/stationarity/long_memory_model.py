"""Long Memory Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy import optimize, stats

from financetoolkit.utilities.error_model import InvalidArgumentError, check_option
from financetoolkit.utilities.statistics_model import has_variation

LONG_MEMORY_METHODS = ["gph", "local_whittle", "modified_rescaled_range"]

# The search range of the local Whittle estimate: d from the boundary of invertibility (-0.5) up
# to a unit root (1), as the estimator stays consistent for 0.5 <= d < 1 (Velasco, 1999).
LOCAL_WHITTLE_BOUNDS = (-0.4999, 0.9999)

# The terms of the series of Lo's (1991) distribution of the modified rescaled range; the terms
# beyond 100 are below 1e-300 for every statistic above 0.2.
KOLMOGOROV_TERMS = 100


def get_periodogram_ordinates(
    values: np.ndarray, frequencies: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    The periodogram I(λⱼ) = |Σ(t=1..n) xₜ·e^(-iλⱼt)|² / (2πn) at the first `frequencies` Fourier
    frequencies λⱼ = 2πj / n, j = 1, ..., m.
    """
    count = len(values)
    transform = np.fft.fft(values - values.mean())[1 : frequencies + 1]
    angular = 2 * np.pi * np.arange(1, frequencies + 1) / count

    return angular, np.abs(transform) ** 2 / (2 * np.pi * count)


def get_local_whittle_objective(
    d: float, angular: np.ndarray, periodogram: np.ndarray
) -> float:
    """
    Robinson's (1995b) local Whittle objective
    $$R(d) = ln(1 / m * sum(j=1..m, lambda_j^(2 * d) * I(lambda_j))) - 2 * d / m * sum(j=1..m, ln(lambda_j))$$.
    """
    return float(
        np.log(np.mean(angular ** (2 * d) * periodogram))
        - 2 * d * np.mean(np.log(angular))
    )


def get_modified_rescaled_range_probability(statistic: float) -> float:
    """
    The probability that Lo's (1991) modified rescaled range V of a series without long memory is
    at most `statistic`: $$F(v) = 1 + 2 * sum(k=1..Infinity, (1 - 4 * k^2 * v^2) * e^(-2 * k^2 * v^2))$$,
    the distribution of the range of a Brownian bridge.
    """
    if statistic <= 0:
        return 0.0
    terms = np.arange(1, KOLMOGOROV_TERMS + 1)
    exponent = 2 * (terms * statistic) ** 2

    return float(
        np.clip(1 + 2 * np.sum((1 - 2 * exponent) * np.exp(-exponent)), 0.0, 1.0)
    )


def get_long_memory_test(
    series: pd.Series,
    method: str = "gph",
    power: float = 0.5,
    lags: int | None = None,
) -> dict[str, float]:
    """
    Test a series for long memory: whether shocks fade so slowly (hyperbolically, rather than
    exponentially as in an ARMA) that the series is fractionally integrated with a memory
    parameter d above 0 (persistent) or below 0 (anti-persistent).

    The methods are as follows:

    - GPH (Geweke and Porter-Hudak, 1983): the least squares slope of $$ln(I(lambda_j))$$ on
      $$-ln(4 * sin(lambda_j / 2)^2)$$ over the first $$m = floor(n^`power`)$$ Fourier frequencies
      $$lambda_j = 2 * pi * j / n$$, with
      $$I(lambda) = abs(sum(t=1..n, (x_t - bar(x)) * e^(-i * lambda * t)))^2 / (2 * pi * n)$$ the
      periodogram, is d; its standard error is $$pi / sqrt(24 * m)$$ (Robinson, 1995a) and the
      statistic $$d / SE$$ is standard normal without long memory
    - Local Whittle (Robinson, 1995b): $$d = argmin(R(d))$$, with
      $$R(d) = ln(1 / m * sum(j=1..m, lambda_j^(2 * d) * I(lambda_j))) - 2 * d / m * sum(j=1..m, ln(lambda_j))$$
      over the same frequencies, with standard error $$1 / (2 * sqrt(m))$$
    - Modified rescaled range (Lo, 1991): $$V = (max(S_k) - min(S_k)) / (hat(sigma_q) * sqrt(n))$$,
      with the maximum and minimum over k of the partial sums $$S_k = sum(j=1..k, x_j - bar(x))$$ and
      $$hat(sigma_q)^2 = hat(gamma_0) + 2 * sum(j=1..q, (1 - j / (q + 1)) * hat(gamma_j))$$ the
      Newey-West variance, with $$hat(gamma_j)$$ the autocovariances (with n in the denominator);
      without long memory V follows the range of a Brownian bridge,
      $$F(v) = 1 + 2 * sum(k=1..Infinity, (1 - 4 * k^2 * v^2) * e^(-2 * k^2 * v^2))$$, and the p-value
      is two-sided; $$q = floor((3 * n / 2)^(1 / 3) * (2 * hat(rho) / (1 - hat(rho)^2))^(2 / 3))$$ from
      the first autocorrelation $$hat(rho)$$ (Andrews, 1991), as in Lo (1991), so short memory alone
      does not reject

    The Hurst exponent of a fractionally integrated series is $$H = d + 0.5$$.

    - Geweke, J. and Porter-Hudak, S. (1983). "The Estimation and Application of Long Memory
      Time Series Models." Journal of Time Series Analysis, 4(4), 221-238.
    - Robinson, P.M. (1995a). "Log-Periodogram Regression of Time Series with Long Range
      Dependence." The Annals of Statistics, 23(3), 1048-1072.
    - Robinson, P.M. (1995b). "Gaussian Semiparametric Estimation of Long Range Dependence."
      The Annals of Statistics, 23(5), 1630-1661.
    - Lo, A.W. (1991). "Long-Term Memory in Stock Market Prices." Econometrica, 59(5),
      1279-1313.
    - Andrews, D.W.K. (1991). "Heteroskedasticity and Autocorrelation Consistent Covariance
      Matrix Estimation." Econometrica, 59(3), 817-858.

    Args:
        series (pd.Series): The values, in time order, such as returns.
        method (str, optional): The test. Options are: "gph" (Geweke-Porter-Hudak log periodogram
            regression), "local_whittle" (Robinson's local Whittle estimator), "modified_rescaled_range"
            (Lo's modified rescaled range). Defaults to "gph".
        power (float, optional): The bandwidth m = ⌊n^power⌋ of the GPH and local Whittle
            estimates, between 0 and 1. Defaults to 0.5.
        lags (int | None, optional): The lags q of the modified rescaled range. Defaults to None,
            which takes Andrews' (1991) choice.

    Returns:
        dict[str, float]: For GPH and local Whittle the d, its Standard Error, the Statistic
        d / SE, its two-sided P-Value, the Hurst Exponent d + 0.5, the Frequencies m and the
        Observations; for the modified rescaled range the Statistic V, its P-Value, the Lags and
        the Observations.
    """
    check_option("method", method, LONG_MEMORY_METHODS)
    if not 0 < power < 1:
        raise InvalidArgumentError(f"power must be between 0 and 1, not {power}.")
    if lags is not None and lags < 0:
        raise InvalidArgumentError(f"lags must be 0 or more, not {lags}.")

    values = series.dropna().to_numpy(dtype=float)
    count = len(values)
    if count < 50:  # noqa: PLR2004
        raise ValueError(f"At least 50 values are needed, not {count}.")
    if not has_variation(values):
        raise ValueError(
            "At least two distinct values are needed to test for long memory."
        )

    if method == "modified_rescaled_range":
        if lags is not None and lags >= count:
            # A ValueError, as it depends on the series: another asset can have enough observations.
            raise ValueError(
                f"lags must be less than the number of observations ({count}), "
                f"not {lags}."
            )
        deviations = values - values.mean()
        if lags is None:
            first = np.sum(deviations[1:] * deviations[:-1]) / np.sum(deviations**2)
            first = np.clip(first, -0.99, 0.99)
            lags = min(
                int(
                    (1.5 * count) ** (1 / 3)
                    * (2 * abs(first) / (1 - first**2)) ** (2 / 3)
                ),
                count - 1,
            )
        autocovariances = np.array(
            [
                np.sum(deviations[lag:] * deviations[: count - lag]) / count
                for lag in range(lags + 1)
            ]
        )
        weights = 1 - np.arange(1, lags + 1) / (lags + 1)
        variance = autocovariances[0] + 2 * np.sum(weights * autocovariances[1:])
        cumulative = np.cumsum(deviations)
        statistic = (
            (cumulative.max() - cumulative.min()) / np.sqrt(variance * count)
            if variance > 0
            else np.nan
        )
        probability = (
            get_modified_rescaled_range_probability(statistic)
            if np.isfinite(statistic)
            else np.nan
        )

        return {
            "Statistic": float(statistic),
            "P-Value": float(2 * min(probability, 1 - probability)),
            "Lags": float(lags),
            "Observations": float(count),
        }

    frequencies = int(count**power)
    angular, periodogram = get_periodogram_ordinates(values, frequencies)

    if method == "gph":
        regressor = -np.log(4 * np.sin(angular / 2) ** 2)
        d = float(np.polyfit(regressor, np.log(periodogram), 1)[0])
        standard_error = np.pi / np.sqrt(24 * frequencies)
    else:
        d = float(
            optimize.minimize_scalar(
                get_local_whittle_objective,
                args=(angular, periodogram),
                bounds=LOCAL_WHITTLE_BOUNDS,
                method="bounded",
                options={"xatol": 1e-8},
            ).x
        )
        standard_error = 1 / (2 * np.sqrt(frequencies))

    statistic = d / standard_error

    return {
        "d": d,
        "Standard Error": float(standard_error),
        "Statistic": float(statistic),
        "P-Value": float(2 * stats.norm.sf(abs(statistic))),
        "Hurst Exponent": d + 0.5,
        "Frequencies": float(frequencies),
        "Observations": float(count),
    }
