"""Normality Tests Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy import stats

from financetoolkit.econometrics.helpers import run_per_series
from financetoolkit.utilities.error_model import check_option

NORMALITY_METHODS = (
    "shapiro_wilk",
    "anderson_darling",
    "lilliefors",
    "dagostino_pearson",
)

NORMALITY_STATISTIC_NAMES = {
    "shapiro_wilk": "Shapiro-Wilk Statistic",
    "anderson_darling": "Anderson-Darling Statistic",
    "lilliefors": "Lilliefors Statistic",
    "dagostino_pearson": "D'Agostino-Pearson Statistic",
}

# The fewest observations each test is defined for: Shapiro-Wilk from 3 (Royston, 1992), the
# D'Agostino skewness transformation from 8 and the empirical distribution tests from 5.
MINIMUM_OBSERVATIONS = {
    "shapiro_wilk": 3,
    "anderson_darling": 5,
    "lilliefors": 5,
    "dagostino_pearson": 8,
}

# Royston (1992): the polynomials in u = 1/√n that correct the two largest Shapiro-Wilk
# coefficients from their approximation c = m / ‖m‖, lowest power first.
SHAPIRO_WILK_LARGEST = (0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056)
SHAPIRO_WILK_SECOND = (0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633)

# Royston (1992): the normalising transformation of W, for 4 to 11 observations as a function
# of n and from 12 observations as a function of ln(n), lowest power first.
SHAPIRO_WILK_SMALL_GAMMA = (-2.273, 0.459)
SHAPIRO_WILK_SMALL_MEAN = (0.5440, -0.39978, 0.025054, -0.0006714)
SHAPIRO_WILK_SMALL_LOG_SD = (1.3822, -0.77857, 0.062767, -0.0020322)
SHAPIRO_WILK_LARGE_MEAN = (-1.5861, -0.31082, -0.083751, 0.0038915)
SHAPIRO_WILK_LARGE_LOG_SD = (-0.4803, -0.082676, 0.0030302)
SHAPIRO_WILK_SMALL_SAMPLE = 11
SHAPIRO_WILK_SECOND_CORRECTION = 5

# D'Agostino and Stephens (1986), Table 4.9: the p-value of the modified Anderson-Darling
# statistic A* for a normal distribution with estimated mean and variance, as
# (upper bound of A*, form, a, b, c) with p = 1 - exp(a + b·A* + c·A*²) or exp(a + b·A* + c·A*²).
ANDERSON_DARLING_P_VALUES = (
    (0.2, "lower", -13.436, 101.14, -223.73),
    (0.34, "lower", -8.318, 42.796, -59.938),
    (0.6, "upper", 0.9177, -4.279, -1.38),
    (np.inf, "upper", 1.2937, -5.709, 0.0186),
)

# Dallal and Wilkinson (1986): their approximation of the Lilliefors p-value holds up to 0.10,
# with samples above 100 observations scaled to 100.
DALLAL_WILKINSON_LIMIT = 0.1
DALLAL_WILKINSON_SAMPLE = 100

# Larger p-values come from the distribution of the statistic under normality, which does not
# depend on the mean or variance: simulated as Lilliefors (1967) did, in blocks of about two
# million draws, with a fixed seed so that a result can be repeated.
LILLIEFORS_SIMULATIONS = 10_000
LILLIEFORS_BLOCK_DRAWS = 2_000_000
LILLIEFORS_SEED = 1967


def _polynomial(coefficients: tuple[float, ...], value: float) -> float:
    """The polynomial with the coefficients (lowest power first) at a value."""
    return float(sum(c * value**power for power, c in enumerate(coefficients)))


def get_shapiro_wilk_test(values: np.ndarray) -> pd.Series:
    """
    Calculate the Shapiro-Wilk test: whether a sample is normally distributed, judged by how
    well its ordered values line up with the expected order statistics of a normal sample.

    The statistic W is the squared correlation between the ordered sample and the weights a,
    which Royston (1992) approximates from the normal quantiles m. W is 1 for a sample that
    is exactly in line, and a low W rejects normality. The p-value comes from Royston's
    normalising transformation of W.

    The formula is as follows:

    - W = (Σ aᵢ·x₍ᵢ₎)² / Σ(xᵢ - mean(x))², with x₍ᵢ₎ the i-th smallest value
    - mᵢ = Φ⁻¹((i - 3/8) / (n + 1/4)), cᵢ = mᵢ / ‖m‖ and u = 1 / √n
    - aₙ = cₙ + 0.221157u - 0.147981u² - 2.071190u³ + 4.434685u⁴ - 2.706056u⁵ and, from
      6 observations, aₙ₋₁ = cₙ₋₁ + 0.042981u - 0.293762u² - 1.752461u³ + 5.682633u⁴ - 3.582633u⁵
    - aᵢ = mᵢ / √φ for the other i, with φ = (‖m‖² - 2mₙ² - 2mₙ₋₁²) / (1 - 2aₙ² - 2aₙ₋₁²) (only
      the largest term below 6 observations), and a₁ = -aₙ, a₂ = -aₙ₋₁
    - From 12 observations: z = (ln(1 - W) - μ) / σ, with μ = -1.5861 - 0.31082·L - 0.083751·L²
      + 0.0038915·L³, ln σ = -0.4803 - 0.082676·L + 0.0030302·L² and L = ln(n)
    - From 4 to 11 observations: z = (-ln(γ - ln(1 - W)) - μ) / σ, with γ = -2.273 + 0.459n,
      μ = 0.5440 - 0.39978n + 0.025054n² - 0.0006714n³ and
      ln σ = 1.3822 - 0.77857n + 0.062767n² - 0.0020322n³
    - P-Value = 1 - Φ(z), and for 3 observations exactly (6 / π)·(arcsin(√W) - arcsin(√(3/4)))

    For more information, see the following papers:

    - Shapiro, S.S. and Wilk, M.B. (1965). "An Analysis of Variance Test for Normality
    (Complete Samples)." Biometrika, 52(3/4), 591-611.
    - Royston, P. (1992). "Approximating the Shapiro-Wilk W-test for non-normality."
    Statistics and Computing, 2(3), 117-119.

    Referenced against:
    - scipy, shapiro: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.shapiro.html

    Args:
        values (np.ndarray): The sample, without missing values.

    Returns:
        pd.Series: The Shapiro-Wilk statistic and its p-value, NaN for fewer than 3
        observations or a sample without variation.
    """
    count = len(values)
    deviations = np.sum((values - values.mean()) ** 2)

    if count < MINIMUM_OBSERVATIONS["shapiro_wilk"] or np.ptp(values) == 0:
        return pd.Series({"Shapiro-Wilk Statistic": np.nan, "P-Value": np.nan})

    ordered = np.sort(values)

    if count == MINIMUM_OBSERVATIONS["shapiro_wilk"]:
        weights = np.array([-np.sqrt(0.5), 0.0, np.sqrt(0.5)])
    else:
        quantiles = stats.norm.ppf((np.arange(1, count + 1) - 0.375) / (count + 0.25))
        squared_norm = np.sum(quantiles**2)
        approximation = quantiles / np.sqrt(squared_norm)
        u = 1 / np.sqrt(count)
        weights = quantiles.copy()
        weights[-1] = approximation[-1] + _polynomial(SHAPIRO_WILK_LARGEST, u)
        corrected = 1

        if count > SHAPIRO_WILK_SECOND_CORRECTION:
            weights[-2] = approximation[-2] + _polynomial(SHAPIRO_WILK_SECOND, u)
            corrected = 2

        phi = (squared_norm - 2 * np.sum(quantiles[-corrected:] ** 2)) / (
            1 - 2 * np.sum(weights[-corrected:] ** 2)
        )
        weights[corrected:-corrected] = quantiles[corrected:-corrected] / np.sqrt(phi)
        weights[:corrected] = -weights[-corrected:][::-1]

    statistic = min(float(np.sum(weights * ordered) ** 2 / deviations), 1.0)

    if count == MINIMUM_OBSERVATIONS["shapiro_wilk"]:
        p_value = 6 / np.pi * (np.arcsin(np.sqrt(statistic)) - np.arcsin(np.sqrt(0.75)))
        return pd.Series(
            {"Shapiro-Wilk Statistic": statistic, "P-Value": max(p_value, 0.0)}
        )

    with np.errstate(divide="ignore"):
        log_complement = np.log(1 - statistic)

    if count <= SHAPIRO_WILK_SMALL_SAMPLE:
        gamma = _polynomial(SHAPIRO_WILK_SMALL_GAMMA, count)
        # Beyond γ the transformation is undefined, where W is far too low for normality.
        if log_complement >= gamma:
            return pd.Series({"Shapiro-Wilk Statistic": statistic, "P-Value": 0.0})
        transformed = -np.log(gamma - log_complement)
        mean = _polynomial(SHAPIRO_WILK_SMALL_MEAN, count)
        deviation = np.exp(_polynomial(SHAPIRO_WILK_SMALL_LOG_SD, count))
    else:
        transformed = log_complement
        mean = _polynomial(SHAPIRO_WILK_LARGE_MEAN, np.log(count))
        deviation = np.exp(_polynomial(SHAPIRO_WILK_LARGE_LOG_SD, np.log(count)))

    p_value = float(stats.norm.sf((transformed - mean) / deviation))

    return pd.Series({"Shapiro-Wilk Statistic": statistic, "P-Value": p_value})


def _standardized_sorted(values: np.ndarray) -> np.ndarray | None:
    """The sorted sample standardised with its mean and standard deviation (ddof = 1)."""
    deviation = values.std(ddof=1)

    if not np.isfinite(deviation) or np.ptp(values) == 0:
        return None

    return np.sort((values - values.mean()) / deviation)


def get_anderson_darling_test(values: np.ndarray) -> pd.Series:
    """
    Calculate the Anderson-Darling test: whether a sample is normally distributed, judged by
    the distance between its empirical distribution and the normal one with the sample's mean
    and standard deviation, with the most weight on the tails.

    The p-value comes from the modified statistic A*, which corrects A² for the sample size
    when the mean and variance are estimated (D'Agostino and Stephens, 1986).

    The formula is as follows:

    - zᵢ = (x₍ᵢ₎ - mean(x)) / s, the ordered sample standardised with the standard deviation s
      (ddof = 1)
    - A² = -n - (1 / n)·Σ(i=1..n) (2i - 1)·(ln Φ(zᵢ) + ln(1 - Φ(zₙ₊₁₋ᵢ)))
    - A* = A²·(1 + 0.75 / n + 2.25 / n²)
    - P-Value = 1 - exp(-13.436 + 101.14A* - 223.73A*²) for A* < 0.2,
      1 - exp(-8.318 + 42.796A* - 59.938A*²) for A* < 0.34, exp(0.9177 - 4.279A* - 1.38A*²) for
      A* < 0.6 and exp(1.2937 - 5.709A* + 0.0186A*²) above, which falls until A* = 153.467 (the
      bottom of the parabola) and is 0 beyond it

    For more information, see the following papers:

    - Anderson, T.W. and Darling, D.A. (1954). "A Test of Goodness of Fit." Journal of the
    American Statistical Association, 49(268), 765-769.
    - D'Agostino, R.B. and Stephens, M.A. (1986). "Goodness-of-Fit Techniques." Marcel
    Dekker, New York, Table 4.9.

    Referenced against:
    - statsmodels, normal_ad: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.normal_ad.html
    - scipy, anderson: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.anderson.html

    Args:
        values (np.ndarray): The sample, without missing values.

    Returns:
        pd.Series: The Anderson-Darling statistic A² and its p-value, NaN for fewer than 5
        observations or a sample without variation.
    """
    count = len(values)
    standardized = (
        _standardized_sorted(values)
        if count >= MINIMUM_OBSERVATIONS["anderson_darling"]
        else None
    )

    if standardized is None:
        return pd.Series({"Anderson-Darling Statistic": np.nan, "P-Value": np.nan})

    weights = 2 * np.arange(1, count + 1) - 1
    statistic = (
        -count
        - np.sum(
            weights
            * (stats.norm.logcdf(standardized) + stats.norm.logsf(standardized[::-1]))
        )
        / count
    )
    modified = statistic * (1 + 0.75 / count + 2.25 / count**2)

    for upper, form, a, b, c in ANDERSON_DARLING_P_VALUES:
        if modified < upper:
            exponent = np.exp(a + b * modified + c * modified**2)
            p_value = 1 - exponent if form == "lower" else exponent
            break

    # The last parabola turns at -b / 2c = 153.467, beyond which the tail has no mass left.
    if modified >= -ANDERSON_DARLING_P_VALUES[-1][3] / (
        2 * ANDERSON_DARLING_P_VALUES[-1][4]
    ):
        p_value = 0.0

    return pd.Series(
        {
            "Anderson-Darling Statistic": float(statistic),
            "P-Value": float(min(max(p_value, 0.0), 1.0)),
        }
    )


def _kolmogorov_distance(standardized: np.ndarray) -> np.ndarray:
    """
    The largest distance between the empirical distribution of each row of sorted,
    standardised samples and the standard normal distribution.
    """
    count = standardized.shape[-1]
    probabilities = stats.norm.cdf(standardized)
    above = np.arange(1, count + 1) / count - probabilities
    below = probabilities - np.arange(count) / count

    return np.maximum(above.max(axis=-1), below.max(axis=-1))


def get_lilliefors_test(values: np.ndarray) -> pd.Series:
    """
    Calculate the Lilliefors test: whether a sample is normally distributed, judged by the
    largest distance between its empirical distribution and the normal one with the sample's
    mean and standard deviation.

    It is the Kolmogorov-Smirnov test with estimated parameters, whose statistic is smaller
    than with known ones, so it has its own distribution. The p-value is the approximation of
    Dallal and Wilkinson (1986) where that is 0.10 or lower, the range it was fitted on, and
    otherwise the share of 10,000 simulated normal samples of the same size with a larger
    statistic, which is the way Lilliefors (1967) tabulated it.

    The formula is as follows:

    - zᵢ = (x₍ᵢ₎ - mean(x)) / s, the ordered sample standardised with the standard deviation s
      (ddof = 1)
    - D = max(max(i / n - Φ(zᵢ)), max(Φ(zᵢ) - (i - 1) / n))
    - P-Value = exp(-7.01256·D'²·(n' + 2.78019) + 2.99587·D'·√(n' + 2.78019) - 0.122119
      + 0.974598 / √n' + 1.67997 / n'), with D' = D and n' = n up to 100 observations and
      D' = D·(n / 100)^0.49 and n' = 100 above, when that is at most 0.10

    For more information, see the following papers:

    - Lilliefors, H.W. (1967). "On the Kolmogorov-Smirnov Test for Normality with Mean and
    Variance Unknown." Journal of the American Statistical Association, 62(318), 399-402.
    - Dallal, G.E. and Wilkinson, L. (1986). "An Analytic Approximation to the Distribution of
    Lilliefors's Test Statistic for Normality." The American Statistician, 40(4), 294-296.

    Referenced against:
    - statsmodels, lilliefors: https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.lilliefors.html

    Args:
        values (np.ndarray): The sample, without missing values.

    Returns:
        pd.Series: The Lilliefors statistic and its p-value, NaN for fewer than 5
        observations or a sample without variation.

    Notes:
    - The statistic and the p-values up to 0.10 equal statsmodels' lilliefors. Above 0.10
    statsmodels interpolates a simulated table, which it scales beyond 100 observations; there
    its p-values are up to 0.06 higher than those of 100,000 simulated samples, which the
    simulated p-values here agree with.
    """
    count = len(values)
    standardized = (
        _standardized_sorted(values)
        if count >= MINIMUM_OBSERVATIONS["lilliefors"]
        else None
    )

    if standardized is None:
        return pd.Series({"Lilliefors Statistic": np.nan, "P-Value": np.nan})

    statistic = float(_kolmogorov_distance(standardized))

    scaled_count = min(count, DALLAL_WILKINSON_SAMPLE)
    scaled_statistic = statistic * (count / scaled_count) ** 0.49
    p_value = np.exp(
        -7.01256 * scaled_statistic**2 * (scaled_count + 2.78019)
        + 2.99587 * scaled_statistic * np.sqrt(scaled_count + 2.78019)
        - 0.122119
        + 0.974598 / np.sqrt(scaled_count)
        + 1.67997 / scaled_count
    )

    if p_value > DALLAL_WILKINSON_LIMIT:
        generator = np.random.default_rng(LILLIEFORS_SEED)
        block = max(1, LILLIEFORS_BLOCK_DRAWS // count)
        exceed = 0
        for start in range(0, LILLIEFORS_SIMULATIONS, block):
            samples = generator.standard_normal(
                (min(block, LILLIEFORS_SIMULATIONS - start), count)
            )
            samples = np.sort(
                (samples - samples.mean(axis=1, keepdims=True))
                / samples.std(axis=1, ddof=1, keepdims=True),
                axis=1,
            )
            exceed += int(np.sum(_kolmogorov_distance(samples) >= statistic))
        p_value = exceed / LILLIEFORS_SIMULATIONS

    return pd.Series({"Lilliefors Statistic": statistic, "P-Value": float(p_value)})


def get_dagostino_pearson_test(values: np.ndarray) -> pd.Series:
    """
    Calculate the D'Agostino-Pearson test: whether a sample is normally distributed, judged
    by its skewness and kurtosis after transforming each to a standard normal variable.

    Unlike the Jarque-Bera test, which compares the skewness and kurtosis with their
    asymptotic distribution, the transformations of D'Agostino (1970) and Anscombe and Glynn
    (1983) hold in small samples as well.

    The formula is as follows:

    - √b₁ = m₃ / m₂^(3/2) and b₂ = m₄ / m₂², with mₖ = (1 / n)·Σ(xᵢ - mean(x))ᵏ
    - Skewness: Y = √b₁·√((n + 1)(n + 3) / (6(n - 2))),
      β₂ = 3(n² + 27n - 70)(n + 1)(n + 3) / ((n - 2)(n + 5)(n + 7)(n + 9)), W² = -1 + √(2(β₂ - 1)),
      δ = 1 / √(ln W), α = √(2 / (W² - 1)) and Z₁ = δ·ln(Y / α + √((Y / α)² + 1))
    - Kurtosis: x = (b₂ - 3(n - 1) / (n + 1)) / √(24n(n - 2)(n - 3) / ((n + 1)²(n + 3)(n + 5))),
      √β₁ = 6(n² - 5n + 2) / ((n + 7)(n + 9))·√(6(n + 3)(n + 5) / (n(n - 2)(n - 3))),
      A = 6 + (8 / √β₁)·(2 / √β₁ + √(1 + 4 / β₁)) and
      Z₂ = (1 - 2 / (9A) - ∛((1 - 2 / A) / (1 + x·√(2 / (A - 4))))) / √(2 / (9A))
    - K² = Z₁² + Z₂², chi-squared with 2 degrees of freedom

    For more information, see the following papers:

    - D'Agostino, R.B. and Pearson, E.S. (1973). "Tests for Departure from Normality.
    Empirical Results for the Distributions of b₂ and √b₁." Biometrika, 60(3), 613-622.
    - D'Agostino, R.B. (1970). "Transformation to Normality of the Null Distribution of g₁."
    Biometrika, 57(3), 679-681.
    - Anscombe, F.J. and Glynn, W.J. (1983). "Distribution of the Kurtosis Statistic b₂ for
    Normal Samples." Biometrika, 70(1), 227-234.

    Referenced against:
    - scipy, normaltest: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.normaltest.html

    Args:
        values (np.ndarray): The sample, without missing values.

    Returns:
        pd.Series: The D'Agostino-Pearson statistic K², the skewness and kurtosis z-scores and
        the p-value, NaN for fewer than 8 observations or a sample without variation.
    """
    count = len(values)
    deviations = values - values.mean()
    second_moment = np.mean(deviations**2)
    empty = pd.Series(
        {
            "D'Agostino-Pearson Statistic": np.nan,
            "Skewness Z-Score": np.nan,
            "Kurtosis Z-Score": np.nan,
            "P-Value": np.nan,
        }
    )

    if count < MINIMUM_OBSERVATIONS["dagostino_pearson"] or np.ptp(values) == 0:
        return empty

    n = float(count)
    skewness = np.mean(deviations**3) / second_moment**1.5
    kurtosis = np.mean(deviations**4) / second_moment**2

    y = skewness * np.sqrt((n + 1) * (n + 3) / (6 * (n - 2)))
    beta_2 = (
        3
        * (n**2 + 27 * n - 70)
        * (n + 1)
        * (n + 3)
        / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    )
    w_squared = -1 + np.sqrt(2 * (beta_2 - 1))
    delta = 1 / np.sqrt(0.5 * np.log(w_squared))
    alpha = np.sqrt(2 / (w_squared - 1))
    skewness_z = delta * np.arcsinh(y / alpha)

    expected = 3 * (n - 1) / (n + 1)
    variance = 24 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5))
    x = (kurtosis - expected) / np.sqrt(variance)
    root_beta_1 = (
        6
        * (n**2 - 5 * n + 2)
        / ((n + 7) * (n + 9))
        * np.sqrt(6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
    )
    a = 6 + 8 / root_beta_1 * (2 / root_beta_1 + np.sqrt(1 + 4 / root_beta_1**2))
    denominator = 1 + x * np.sqrt(2 / (a - 4))
    kurtosis_z = (1 - 2 / (9 * a) - np.cbrt((1 - 2 / a) / denominator)) / np.sqrt(
        2 / (9 * a)
    )

    statistic = float(skewness_z**2 + kurtosis_z**2)

    return pd.Series(
        {
            "D'Agostino-Pearson Statistic": statistic,
            "Skewness Z-Score": float(skewness_z),
            "Kurtosis Z-Score": float(kurtosis_z),
            "P-Value": float(stats.chi2.sf(statistic, 2)),
        }
    )


NORMALITY_TESTS = {
    "shapiro_wilk": get_shapiro_wilk_test,
    "anderson_darling": get_anderson_darling_test,
    "lilliefors": get_lilliefors_test,
    "dagostino_pearson": get_dagostino_pearson_test,
}


def get_normality_test(
    returns: pd.Series | pd.DataFrame, method: str = "shapiro_wilk"
) -> pd.Series | pd.DataFrame:
    """
    Calculate a normality test of every series: whether its values are normally
    distributed, by the Shapiro-Wilk, Anderson-Darling, Lilliefors or D'Agostino-Pearson test.

    Each test has normality as its null hypothesis, so a low p-value rejects it. See the
    function of each test (`get_shapiro_wilk_test`, `get_anderson_darling_test`,
    `get_lilliefors_test` and `get_dagostino_pearson_test`) for its formula; the Jarque-Bera
    test is `diagnostics_model.get_jarque_bera_test`.

    Args:
        returns (pd.Series | pd.DataFrame): The values, a column per series, with dates or
            (period, date) as the index. Each series is tested on its own observations.
        method (str, optional): The test. Options are: "shapiro_wilk" (Shapiro-Wilk),
            "anderson_darling" (Anderson-Darling), "lilliefors" (Lilliefors),
            "dagostino_pearson" (D'Agostino-Pearson). Defaults to "shapiro_wilk".

    Returns:
        pd.Series | pd.DataFrame: The statistic and p-value of the test, a column per series.
    """
    check_option("method", method, NORMALITY_METHODS)

    return run_per_series(returns, NORMALITY_TESTS[method])
