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

    - W = sum(i=1..n, a_i * y_i)^2 / sum(i=1..n, (x_i - mean(x))^2)
    - m_i = Phi_inv((i - 3 / 8) / (n + 1 / 4))
    - c_i = m_i / sqrt(sum(j=1..n, m_j^2))
    - u = 1 / sqrt(n)
    - a_n = c_n + 0.221157 * u - 0.147981 * u^2 - 2.071190 * u^3 + 4.434685 * u^4 - 2.706056 * u^5
    - a_{n-1} = c_{n-1} + 0.042981 * u - 0.293762 * u^2 - 1.752461 * u^3 + 5.682633 * u^4 - 3.582633 * u^5
    - a_i = m_i / sqrt(phi)
    - phi = (sum(j=1..n, m_j^2) - 2 * m_n^2 - 2 * m_{n-1}^2) / (1 - 2 * a_n^2 - 2 * a_{n-1}^2)
    - a_1 = -a_n
    - a_2 = -a_{n-1}
    - z = (ln(1 - W) - mu) / sigma if n >= 12
    - mu = -1.5861 - 0.31082 * L - 0.083751 * L^2 + 0.0038915 * L^3 if n >= 12
    - ln(sigma) = -0.4803 - 0.082676 * L + 0.0030302 * L^2 if n >= 12
    - L = ln(n)
    - z = (-ln(gamma - ln(1 - W)) - mu) / sigma if n <= 11
    - gamma = -2.273 + 0.459 * n
    - mu = 0.5440 - 0.39978 * n + 0.025054 * n^2 - 0.0006714 * n^3 if n <= 11
    - ln(sigma) = 1.3822 - 0.77857 * n + 0.062767 * n^2 - 0.0020322 * n^3 if n <= 11
    - P Value = 1 - Phi(z) if n >= 4
    - P Value = (6 / pi) * (arctan(sqrt(W / (1 - W))) - pi / 3) if n = 3

    with $$y_i$$ the i-th smallest value, $$Phi$$ the standard normal distribution function and
    $$Phi_inv$$ its quantile function. $$a_{n-1}$$ applies from 6 observations; $$a_i = m_i / sqrt(phi)$$
    holds for the other i, with $$phi$$ taking only the largest term ($$a_n$$, $$m_n$$) below 6
    observations. The 3-observation p-value is exact: $$6 / pi$$ times the difference between the
    arcsines of $$sqrt(W)$$ and $$sqrt(3 / 4)$$, written with arctan in the last line.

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
    """The sorted sample standardised with its mean and standard deviation (with $$n - 1$$ in the denominator)."""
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

    - z_i = (y_i - mean(x)) / s
    - A^2 = -n - sum(i=1..n, (2 * i - 1) * (ln(Phi(z_i)) + ln(1 - Phi(z_{n+1-i})))) / n
    - A_adj = A^2 * (1 + 0.75 / n + 2.25 / n^2)
    - P Value = 1 - exp(-13.436 + 101.14 * A_adj - 223.73 * A_adj^2) if A_adj < 0.2
    - P Value = 1 - exp(-8.318 + 42.796 * A_adj - 59.938 * A_adj^2) if A_adj < 0.34
    - P Value = exp(0.9177 - 4.279 * A_adj - 1.38 * A_adj^2) if A_adj < 0.6
    - P Value = exp(1.2937 - 5.709 * A_adj + 0.0186 * A_adj^2) if A_adj <= 153.467
    - P Value = 0 if A_adj > 153.467

    with $$y_i$$ the i-th smallest value, s the standard deviation (with $$n - 1$$ in the denominator) and $$Phi$$ the
    standard normal distribution function. The p-value lines apply in order, the first whose condition holds; the last
    parabola falls until $$A_adj = 153.467$$, its bottom.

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

    - z_i = (y_i - mean(x)) / s
    - D = max(max(i / n - Phi(z_i)), max(Phi(z_i) - (i - 1) / n))
    - n_a = min(n, 100)
    - D_a = D * (n / n_a)^0.49
    - P Value = exp(-7.01256 * D_a^2 * (n_a + 2.78019) + 2.99587 * D_a * sqrt(n_a + 2.78019) + C)
    - C = -0.122119 + 0.974598 / sqrt(n_a) + 1.67997 / n_a

    with $$y_i$$ the i-th smallest value, s the standard deviation (with $$n - 1$$ in the denominator) and $$Phi$$ the
    standard normal distribution function. The P Value above is used when it is at most 0.10.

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

    - sqrt(b_1) = m_3 / m_2^(3 / 2)
    - b_2 = m_4 / m_2^2
    - Y = sqrt(b_1) * sqrt((n + 1) * (n + 3) / (6 * (n - 2)))
    - beta_2 = 3 * (n^2 + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    - W^2 = -1 + sqrt(2 * (beta_2 - 1))
    - delta = 1 / sqrt(ln(W))
    - alpha = sqrt(2 / (W^2 - 1))
    - Z_1 = delta * ln(Y / alpha + sqrt((Y / alpha)^2 + 1))
    - X = (b_2 - 3 * (n - 1) / (n + 1)) / sqrt(24 * n * (n - 2) * (n - 3) / ((n + 1)^2 * (n + 3) * (n + 5)))
    - sqrt(beta_1) = 6 * (n^2 - 5 * n + 2) / ((n + 7) * (n + 9)) * sqrt(6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
    - A = 6 + (8 / sqrt(beta_1)) * (2 / sqrt(beta_1) + sqrt(1 + 4 / beta_1))
    - Z_2 = (1 - 2 / (9 * A) - ((1 - 2 / A) / (1 + X * sqrt(2 / (A - 4))))^(1 / 3)) / sqrt(2 / (9 * A))
    - K^2 = Z_1^2 + Z_2^2

    with $$m_k = sum(i=1..n, (x_i - mean(x))^k) / n$$ the k-th central moment of the n values $$x_i$$,
    $$Z_1$$ the transformed skewness, $$Z_2$$ the transformed kurtosis and $$K^2$$ chi-squared with 2
    degrees of freedom.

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
