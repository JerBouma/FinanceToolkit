"""Hypothesis Testing Model"""

__docformat__ = "google"

import numpy as np
import pandas as pd
from scipy import stats

from financetoolkit.econometrics.least_squares_model import get_wald_statistic
from financetoolkit.econometrics.regression.regression_model import (
    _to_design_matrix,
    _to_target_vector,
    get_ols,
)
from financetoolkit.utilities.error_model import InvalidArgumentError, check_option

SIGNIFICANCE_LEVEL = 0.05


def get_two_sample_t_test(
    sample_a: pd.Series | np.ndarray,
    sample_b: pd.Series | np.ndarray,
    equal_variance: bool = False,
) -> pd.Series:
    """
    Calculate a two-sample t-test: whether two samples have different means.

    Also known as: independent samples t-test, Welch's t-test (unequal variances),
    Student's t-test (equal variances).

    Tests the null hypothesis that both samples are drawn from distributions with the
    same mean, `H0: mean(sample_a) = mean(sample_b)`, against the two-sided alternative
    that they differ. By default this is Welch's t-test, which does not assume the two
    samples share a common variance:

    - t = (mean_a - mean_b) / sqrt(s_a^2 / n_a + s_b^2 / n_b)
    - df = (s_a^2 / n_a + s_b^2 / n_b)^2 / ((s_a^2 / n_a)^2 / (n_a - 1) + (s_b^2 / n_b)^2 / (n_b - 1))

    With `s^2` the sample variances (with $$n - 1$$ in the denominator) and the degrees of freedom from the
    Welch-Satterthwaite equation. Student's test with equal variances instead pools the two
    sample variances into a single estimate (Student's original two-sample t-test):

    - s_p^2 = ((n_a - 1) * s_a^2 + (n_b - 1) * s_b^2) / (n_a + n_b - 2)
    - t = (mean_a - mean_b) / sqrt(s_p^2 * (1 / n_a + 1 / n_b)), df = n_a + n_b - 2

    The two-sided p-value is twice the probability that a t-distributed variable with df degrees
    of freedom exceeds $$abs(t)$$. The pooled test is more powerful but only
    valid when the two samples genuinely share the same variance -- Welch's version is
    the safer default since it reduces to Student's test when variances happen to be
    equal, but remains valid when they are not.

    For more information about the method, see the following papers:

    - Student (1908). "The Probable Error of a Mean." Biometrika, 6(1), 1-25.
    - Welch, B.L. (1947). "The Generalization of 'Student's' Problem when Several
    Different Population Variances are Involved." Biometrika, 34(1/2), 28-35.

    Referenced against:
    - statsmodels, ttest_ind: https://www.statsmodels.org/stable/generated/statsmodels.stats.weightstats.ttest_ind.html
    - scipy, ttest_ind: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html

    Args:
        sample_a (pd.Series | np.ndarray): The first sample.
        sample_b (pd.Series | np.ndarray): The second sample.
        equal_variance (bool, optional): Whether to assume the two samples share a
        common variance (Student's pooled t-test) rather than allowing for unequal
        variances (Welch's t-test). Defaults to False.

    Returns:
        pd.Series: The t-statistic, degrees of freedom, its p-value, and the two
        sample means.

    Raises:
        TypeError: If `sample_a` or `sample_b` is not one of the accepted types.

    Notes:
        - Both Welch's and Student's (pooled) versions are checked against statsmodels.
    """
    sample_a_values = _to_target_vector(sample_a)
    sample_b_values = _to_target_vector(sample_b)
    sample_a_values = sample_a_values[~np.isnan(sample_a_values)]
    sample_b_values = sample_b_values[~np.isnan(sample_b_values)]

    n_a, n_b = len(sample_a_values), len(sample_b_values)
    # A sample variance needs two observations; without them there is no test to report.
    if min(n_a, n_b) < 2:  # noqa: PLR2004
        return pd.Series(
            {
                "t-Statistic": np.nan,
                "Degrees of Freedom": np.nan,
                "P-Value": np.nan,
                "Mean A": float(sample_a_values.mean()) if n_a else np.nan,
                "Mean B": float(sample_b_values.mean()) if n_b else np.nan,
            }
        )
    variance_a = np.var(sample_a_values, ddof=1)
    variance_b = np.var(sample_b_values, ddof=1)

    # Two constant samples have no standard error, which leaves the statistic NaN or infinite.
    with np.errstate(divide="ignore", invalid="ignore"):
        if equal_variance:
            degrees_of_freedom = n_a + n_b - 2
            pooled_variance = (
                (n_a - 1) * variance_a + (n_b - 1) * variance_b
            ) / degrees_of_freedom
            standard_error = np.sqrt(pooled_variance * (1 / n_a + 1 / n_b))
        else:
            squared_error_a, squared_error_b = variance_a / n_a, variance_b / n_b
            standard_error = np.sqrt(squared_error_a + squared_error_b)
            degrees_of_freedom = (squared_error_a + squared_error_b) ** 2 / (
                squared_error_a**2 / (n_a - 1) + squared_error_b**2 / (n_b - 1)
            )

        t_statistic = (
            np.mean(sample_a_values) - np.mean(sample_b_values)
        ) / standard_error
    p_value = 2 * stats.t.sf(np.abs(t_statistic), degrees_of_freedom)

    return pd.Series(
        {
            "t-Statistic": float(t_statistic),
            "Degrees of Freedom": float(degrees_of_freedom),
            "P-Value": float(p_value),
            "Mean A": float(np.mean(sample_a_values)),
            "Mean B": float(np.mean(sample_b_values)),
        }
    )


TWO_SAMPLE_METHODS = (
    "t_test",
    "mann_whitney",
    "wilcoxon_signed_rank",
    "kolmogorov_smirnov",
    "levene",
    "brown_forsythe",
    "bartlett",
)


def get_two_sample_location_test(
    sample_a: pd.Series | np.ndarray,
    sample_b: pd.Series | np.ndarray,
    method: str = "mann_whitney",
) -> pd.Series:
    """
    Calculate a nonparametric two-sample test: whether two samples come from the same
    distribution (Mann-Whitney, Kolmogorov-Smirnov) or, paired by date, whether their
    differences are centred on zero (Wilcoxon signed-rank).

    The formula is as follows, with $$n_a$$ and $$n_b$$ the sizes of the two samples:

    - U = R_a - n_a * (n_a + 1) / 2
    - z_U = (U - n_a * n_b / 2 - 0.5 * sign(U - n_a * n_b / 2)) / sigma_U
    - sigma_U^2 = n_a * n_b / 12 * ((n + 1) - sum(t^3 - t) / (n * (n - 1)))
    - d_t = a_t - b_t
    - W_pos = sum(Rank(abs(d_t)) * max(sign(d_t), 0))
    - z_W = (W_pos - m * (m + 1) / 4) / sigma_W
    - sigma_W^2 = m * (m + 1) * (2 * m + 1) / 24 - sum(t^3 - t) / 48
    - D = max(abs(F_a(x) - F_b(x)))

    The Mann-Whitney test (U, $$z_U$$) uses $$R_a$$, the sum of the ranks of sample A in the pooled
    sample (ties get their average rank), $$n = n_a + n_b$$ and t the size of every group of
    ties; the 0.5 continuity correction pulls U towards its mean. The Wilcoxon signed-rank
    test ($$z_W$$) takes the differences $$d_t$$ on the dates both have, zeros dropped, with $$W_pos$$
    the sum of the ranks of $$abs(d_t)$$ over the positive $$d_t$$ and m the non-zero differences.
    The Kolmogorov-Smirnov D is the largest gap over x between the two empirical distribution
    functions, with the p-value of the Kolmogorov distribution of the one-sample statistic
    for $$n_a * n_b / (n_a + n_b)$$ observations (rounded). The p-values are two-sided, from the
    normal distribution for the Mann-Whitney and Wilcoxon tests.

    For more information about the methods, see the following papers:

    - Mann, H.B. and Whitney, D.R. (1947). "On a Test of Whether One of Two Random Variables is
    Stochastically Larger than the Other." Annals of Mathematical Statistics, 18(1), 50-60.
    - Wilcoxon, F. (1945). "Individual Comparisons by Ranking Methods." Biometrics Bulletin,
    1(6), 80-83.
    - Smirnov, N. (1948). "Table for Estimating the Goodness of Fit of Empirical
    Distributions." Annals of Mathematical Statistics, 19(2), 279-281.

    Referenced against:
    - scipy, mannwhitneyu (Mann-Whitney test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html
    - scipy, wilcoxon (Wilcoxon signed-rank test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html
    - scipy, ks_2samp (Kolmogorov-Smirnov test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html

    Args:
        sample_a (pd.Series | np.ndarray): The first sample.
        sample_b (pd.Series | np.ndarray): The second sample, of the same length and dates for
            the Wilcoxon signed-rank test.
        method (str, optional): The test. Options are: "mann_whitney" (Mann-Whitney U test),
            "wilcoxon_signed_rank" (Wilcoxon signed-rank test), "kolmogorov_smirnov" (two-sample
            Kolmogorov-Smirnov test). Defaults to "mann_whitney".

    Returns:
        pd.Series: The statistic, its p-value and the two sample medians.
    """
    if method == "wilcoxon_signed_rank":
        # Series are paired on their dates, arrays on their positions.
        paired = pd.concat([pd.Series(sample_a), pd.Series(sample_b)], axis=1).dropna()
        values_a = paired.iloc[:, 0].to_numpy(dtype=float)
        values_b = paired.iloc[:, 1].to_numpy(dtype=float)
    else:
        values_a = np.asarray(sample_a, dtype=float)
        values_b = np.asarray(sample_b, dtype=float)
        values_a = values_a[~np.isnan(values_a)]
        values_b = values_b[~np.isnan(values_b)]

    names = {
        "mann_whitney": "Mann-Whitney U Statistic",
        "wilcoxon_signed_rank": "Wilcoxon Signed-Rank Statistic",
        "kolmogorov_smirnov": "Kolmogorov-Smirnov Statistic",
    }
    medians = {
        "Median A": float(np.median(values_a)) if len(values_a) else np.nan,
        "Median B": float(np.median(values_b)) if len(values_b) else np.nan,
    }
    if min(len(values_a), len(values_b)) < 2:  # noqa: PLR2004
        return pd.Series({names[method]: np.nan, "P-Value": np.nan, **medians})

    if method == "mann_whitney":
        n_a, n_b = len(values_a), len(values_b)
        n = n_a + n_b
        ranks = stats.rankdata(np.concatenate([values_a, values_b]))
        statistic = ranks[:n_a].sum() - n_a * (n_a + 1) / 2
        ties = np.unique(ranks, return_counts=True)[1]
        variance = n_a * n_b / 12 * ((n + 1) - np.sum(ties**3 - ties) / (n * (n - 1)))
        deviation = statistic - n_a * n_b / 2
        corrected = np.sign(deviation) * max(abs(deviation) - 0.5, 0.0)
        p_value = 2 * stats.norm.sf(abs(corrected) / np.sqrt(variance))
    elif method == "wilcoxon_signed_rank":
        differences = values_a - values_b
        differences = differences[differences != 0]
        count = len(differences)
        if count == 0:
            return pd.Series({names[method]: np.nan, "P-Value": np.nan, **medians})
        ranks = stats.rankdata(np.abs(differences))
        statistic = ranks[differences > 0].sum()
        ties = np.unique(ranks, return_counts=True)[1]
        variance = (
            count * (count + 1) * (2 * count + 1) / 24 - np.sum(ties**3 - ties) / 48
        )
        p_value = 2 * stats.norm.sf(
            abs(statistic - count * (count + 1) / 4) / np.sqrt(variance)
        )
    else:
        pooled = np.sort(np.concatenate([values_a, values_b]))
        distribution_a = np.searchsorted(np.sort(values_a), pooled, side="right")
        distribution_b = np.searchsorted(np.sort(values_b), pooled, side="right")
        statistic = np.max(
            np.abs(distribution_a / len(values_a) - distribution_b / len(values_b))
        )
        effective = len(values_a) * len(values_b) / (len(values_a) + len(values_b))
        p_value = stats.kstwo.sf(statistic, round(effective))

    return pd.Series(
        {
            names[method]: float(statistic),
            "P-Value": float(min(p_value, 1.0)),
            **medians,
        }
    )


def get_two_sample_dispersion_test(
    sample_a: pd.Series | np.ndarray,
    sample_b: pd.Series | np.ndarray,
    method: str = "levene",
) -> pd.Series:
    """
    Calculate a two-sample test of equal variances: whether two samples are equally
    dispersed.

    The formula is as follows, with $$n_a$$ and $$n_b$$ the sizes of the two samples and $$n = n_a + n_b$$:

    - z_{i,j} = abs(x_{i,j} - bar(x_i))
    - W = (n - 2) * sum(i=1..2, n_i * (bar(z_i) - bar(z))^2) / sum((z_{i,j} - bar(z_i))^2)
    - T = ((n - 2) * ln(s_p^2) - sum(i=1..2, (n_i - 1) * ln(s_i^2))) / C
    - C = 1 + (sum(i=1..2, 1 / (n_i - 1)) - 1 / (n - 2)) / 3

    W is the Levene statistic, $$F(1, n - 2)$$ distributed, with $$bar(x_i)$$ the mean of sample i,
    $$bar(z_i)$$ the mean of $$z_{i,j}$$ in sample i and $$bar(z)$$ its overall mean. The Brown-Forsythe
    test is the same with $$bar(x_i)$$ replaced by the median of sample i, which keeps the test
    valid for fat-tailed returns. T is the Bartlett statistic, chi-squared with 1 degree of
    freedom, with $$s_i^2$$ the sample variances and $$s_p^2$$ the pooled variance; it assumes normal
    samples and rejects too often for fat-tailed returns.

    For more information about the methods, see the following papers:

    - Levene, H. (1960). "Robust Tests for Equality of Variances." In Contributions to
    Probability and Statistics, Stanford University Press, 278-292.
    - Brown, M.B. and Forsythe, A.B. (1974). "Robust Tests for the Equality of Variances."
    Journal of the American Statistical Association, 69(346), 364-367.
    - Bartlett, M.S. (1937). "Properties of Sufficiency and Statistical Tests." Proceedings
    of the Royal Society A, 160(901), 268-282.

    Referenced against:
    - scipy, levene (Levene and Brown-Forsythe tests): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.levene.html
    - scipy, bartlett (Bartlett test): https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bartlett.html

    Args:
        sample_a (pd.Series | np.ndarray): The first sample.
        sample_b (pd.Series | np.ndarray): The second sample.
        method (str, optional): The test. Options are: "levene" (Levene test), "brown_forsythe"
            (Brown-Forsythe test), "bartlett" (Bartlett test). Defaults to "levene".

    Returns:
        pd.Series: The statistic, its p-value and the two sample standard deviations.
    """
    values_a = np.asarray(sample_a, dtype=float)
    values_b = np.asarray(sample_b, dtype=float)
    values_a = values_a[~np.isnan(values_a)]
    values_b = values_b[~np.isnan(values_b)]
    name = {
        "levene": "Levene Statistic",
        "brown_forsythe": "Brown-Forsythe Statistic",
        "bartlett": "Bartlett Statistic",
    }[method]
    deviations = {
        "Standard Deviation A": (
            float(np.std(values_a, ddof=1)) if len(values_a) > 1 else np.nan
        ),
        "Standard Deviation B": (
            float(np.std(values_b, ddof=1)) if len(values_b) > 1 else np.nan
        ),
    }
    # Two values lie equally far from their centre, so two samples of two have no spread of
    # the deviations to compare the difference with.
    fewest = 4 if method == "bartlett" else 5
    if (
        min(len(values_a), len(values_b)) < 2  # noqa: PLR2004
        or len(values_a) + len(values_b) < fewest
    ):
        return pd.Series({name: np.nan, "P-Value": np.nan, **deviations})

    samples = (values_a, values_b)
    sizes = np.array([len(values_a), len(values_b)])
    n = sizes.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "bartlett":
            variances = np.array([np.var(sample, ddof=1) for sample in samples])
            pooled = np.sum((sizes - 1) * variances) / (n - 2)
            statistic = (
                (n - 2) * np.log(pooled) - np.sum((sizes - 1) * np.log(variances))
            ) / (1 + (np.sum(1 / (sizes - 1)) - 1 / (n - 2)) / 3)
            p_value = stats.chi2.sf(statistic, 1)
        else:
            centre = np.mean if method == "levene" else np.median
            spreads = [np.abs(sample - centre(sample)) for sample in samples]
            group_means = np.array([spread.mean() for spread in spreads])
            overall = np.concatenate(spreads).mean()
            within = sum(
                np.sum((spread - mean) ** 2)
                for spread, mean in zip(spreads, group_means, strict=True)
            )
            statistic = (n - 2) * np.sum(sizes * (group_means - overall) ** 2) / within
            p_value = stats.f.sf(statistic, 1, n - 2)

    return pd.Series({name: float(statistic), "P-Value": float(p_value), **deviations})


MULTIPLE_TESTING_METHODS = (
    "bonferroni",
    "holm",
    "hochberg",
    "benjamini_hochberg",
    "benjamini_yekutieli",
)


def get_multiple_testing_adjustment(
    p_values: pd.Series | pd.DataFrame | np.ndarray,
    method: str = "holm",
) -> pd.Series | pd.DataFrame | np.ndarray:
    """
    Calculate p-values adjusted for multiple testing: how significant every result of a set
    of tests is once the number of tests is taken into account.

    Running the same test on many tickers (or many strategies) and keeping the ones with a
    p-value below 5% finds about one in twenty by chance alone. The adjusted p-values can be
    compared with 5% directly: Bonferroni, Holm and Hochberg then keep the chance of any false
    rejection (the family-wise error rate) at 5%, Benjamini-Hochberg and Benjamini-Yekutieli
    the expected share of false rejections among the rejections (the false discovery rate).

    The formula is as follows, with p₍₁₎ ≤ ... ≤ p₍ₘ₎ the m p-values sorted from small to large and
    every adjusted p-value capped at 1:

    - Bonferroni_i = m * p_i
    - Holm_i = max((m - j + 1) * p_j)
    - Hochberg_i = min((m - j + 1) * p_j)
    - BH_i = min(m * p_j / j)
    - BY_i = min(c(m) * m * p_j / j)
    - c(m) = sum(k=1..m, 1 / k)

    with $$p_i$$ the i-th smallest p-value. Holm (step-down) takes the maximum over $$j <= i$$;
    Hochberg (step-up, valid for independent or positively dependent tests),
    Benjamini-Hochberg (BH) and Benjamini-Yekutieli (BY, valid for any dependence between
    the tests) take the minimum over $$j >= i$$.

    For more information about the methods, see the following papers:

    - Holm, S. (1979). "A Simple Sequentially Rejective Multiple Test Procedure."
    Scandinavian Journal of Statistics, 6(2), 65-70.
    - Hochberg, Y. (1988). "A Sharper Bonferroni Procedure for Multiple Tests of
    Significance." Biometrika, 75(4), 800-802.
    - Benjamini, Y. and Hochberg, Y. (1995). "Controlling the False Discovery Rate: A
    Practical and Powerful Approach to Multiple Testing." Journal of the Royal Statistical
    Society, Series B, 57(1), 289-300.
    - Benjamini, Y. and Yekutieli, D. (2001). "The Control of the False Discovery Rate in
    Multiple Testing under Dependency." Annals of Statistics, 29(4), 1165-1188.

    Also known as: multiple testing correction, multiple comparisons, Bonferroni correction,
    Holm-Bonferroni, false discovery rate, FDR, q-values, family-wise error rate.

    Referenced against:
    - statsmodels, multipletests: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html

    Args:
        p_values (pd.Series | pd.DataFrame | np.ndarray): The p-values of the tests; NaN values
            are left out of the count and stay NaN. A DataFrame is adjusted as one family over
            all its cells.
        method (str, optional): The adjustment. Options are: "bonferroni" (Bonferroni), "holm"
            (Holm), "hochberg" (Hochberg), "benjamini_hochberg" (Benjamini-Hochberg),
            "benjamini_yekutieli" (Benjamini-Yekutieli). Defaults to "holm".

    Returns:
        pd.Series | pd.DataFrame | np.ndarray: The adjusted p-values, in the shape of the input.
    """
    check_option("method", method, MULTIPLE_TESTING_METHODS)

    values = np.asarray(p_values, dtype=float)
    flat = values.ravel()
    adjusted = np.full(flat.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(flat))
    count = len(valid)

    if count:
        order = valid[np.argsort(flat[valid], kind="stable")]
        ranked = flat[order]
        positions = np.arange(1, count + 1)

        if method == "bonferroni":
            result = ranked * count
        elif method == "holm":
            result = np.maximum.accumulate((count - positions + 1) * ranked)
        elif method == "hochberg":
            result = np.minimum.accumulate(((count - positions + 1) * ranked)[::-1])[
                ::-1
            ]
        else:
            factor = np.sum(1 / positions) if method == "benjamini_yekutieli" else 1.0
            result = np.minimum.accumulate((factor * count * ranked / positions)[::-1])[
                ::-1
            ]

        adjusted[order] = np.minimum(result, 1.0)

    adjusted = adjusted.reshape(values.shape)

    if isinstance(p_values, pd.DataFrame):
        return pd.DataFrame(adjusted, index=p_values.index, columns=p_values.columns)
    if isinstance(p_values, pd.Series):
        return pd.Series(adjusted, index=p_values.index, name=p_values.name)

    return adjusted


def _validate_nested_models(result_restricted: dict, result_unrestricted: dict) -> int:
    """
    Shared nesting validation for `get_f_test` and `get_likelihood_ratio_test` --
    both compare a "restricted" (fewer regressors) against an "unrestricted" (more
    regressors) model fit on the same dependent variable, and share the exact same
    requirements for that comparison to be meaningful. Returns `q`, the number of
    restrictions (the difference in parameter counts).
    """
    if result_unrestricted["n_parameters"] <= result_restricted["n_parameters"]:
        raise InvalidArgumentError(
            "result_unrestricted must have strictly more parameters than "
            f'result_restricted, received {result_unrestricted["n_parameters"]} and '
            f'{result_restricted["n_parameters"]} respectively -- are these the right '
            "way around?"
        )
    if result_unrestricted["n_observations"] != result_restricted["n_observations"]:
        raise InvalidArgumentError(
            "result_restricted and result_unrestricted must be fit on the same "
            f'number of observations, received {result_restricted["n_observations"]} '
            f'and {result_unrestricted["n_observations"]} respectively -- are both '
            "models fit on the same y?"
        )

    return result_unrestricted["n_parameters"] - result_restricted["n_parameters"]


def _require_fit(result: dict) -> None:
    """
    Checks that `result` is a regression result dict produced by
    `regression_model.get_ols`/`get_wls`/`get_gls`, which carries the residual sum of
    squares, log-likelihood and inference degrees of freedom the nested-model and
    restriction tests below need. They use the fit's own covariance estimator, WLS
    weights and GLS covariance structure, so a test on a robust or weighted fit reports
    the result for that fit rather than for an unweighted, non-robust one.
    """
    if "log_likelihood" not in result:
        raise InvalidArgumentError(
            "This regression result carries no fitted model, so it cannot be used in a "
            "nested-model test. Fit it with get_ols, get_wls or get_gls first."
        )


def get_f_test(result_restricted: dict, result_unrestricted: dict) -> pd.Series:
    """
    Calculate a nested-model F-test: whether the extra regressors of a larger regression
    jointly improve the fit of a smaller regression nested in it.

    Also known as: nested F-test, restricted vs. unrestricted F-test, partial F-test.

    Given a "restricted" model (fewer regressors) and an "unrestricted" model (the
    same regressors plus `q` more, nesting the restricted one), both fit via
    `regression_model.get_ols`/`get_wls`/`get_gls` on the SAME dependent variable,
    tests the null hypothesis that the `q` extra regressors are all jointly zero --
    i.e. that the restricted model is not missing anything -- by comparing how much
    the Residual Sum of Squares (RSS) drops when they are added:

    - F = ((RSS_restricted - RSS_unrestricted) / q) / (RSS_unrestricted / (n - k_unrestricted))

    Where `q = k_unrestricted - k_restricted` is the number of restrictions. Under the
    null, `F` follows an $$F(q, n - k_unrestricted)$$ distribution. A significant (low
    p-value) result means the extra regressors meaningfully improve the fit and
    should not be dropped. This is the same nested-F construction used internally by
    `causality_model.get_granger_causality`, exposed here as a general-purpose
    primitive for any two nested regression result dicts. For WLS/GLS fits the RSS is
    the weighted (whitened) one, and the F-statistic always uses the RSS, whichever
    covariance estimator the fits used.

    Referenced against:
    - statsmodels, RegressionResults.compare_f_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_f_test.html

    Args:
        result_restricted (dict): The fitted restricted model (fewer
        regressors).
        result_unrestricted (dict): The fitted unrestricted model (more
        regressors, nesting `result_restricted`).

    Returns:
        pd.Series: The F-statistic, the numerator (`q`) and denominator
        (`n - k_unrestricted`) degrees of freedom, its p-value, and whether the
        restrictions are rejected (i.e. the extra regressors are jointly
        significant) at the 5% level.

    Raises:
        ValueError: If `result_unrestricted` does not have strictly more parameters
        than `result_restricted`, or if the two were not fit on the same number of
        observations.

    """
    _validate_nested_models(result_restricted, result_unrestricted)
    _require_fit(result_restricted)
    _require_fit(result_unrestricted)

    degrees_of_freedom_denominator = result_unrestricted["degrees_of_freedom"]
    degrees_of_freedom_numerator = (
        result_restricted["degrees_of_freedom"] - degrees_of_freedom_denominator
    )
    residual_sum_of_squares = result_unrestricted["sum_of_squared_residuals"]
    f_statistic = (
        (result_restricted["sum_of_squared_residuals"] - residual_sum_of_squares)
        / degrees_of_freedom_numerator
        / (residual_sum_of_squares / degrees_of_freedom_denominator)
    )
    p_value = stats.f.sf(
        f_statistic, degrees_of_freedom_numerator, degrees_of_freedom_denominator
    )

    return pd.Series(
        {
            "F-Statistic": float(max(f_statistic, 0.0)),
            "Df Numerator": degrees_of_freedom_numerator,
            "Df Denominator": degrees_of_freedom_denominator,
            "P-Value": float(p_value),
            "Reject Restrictions (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_wald_test(
    result: dict,
    restriction_matrix: np.ndarray,
    restriction_values: np.ndarray | None = None,
) -> pd.Series:
    """
    Calculate a Wald test: whether the coefficients of a fitted regression satisfy a set of
    linear restrictions.

    Also known as: Wald chi-squared test.

    Tests the null hypothesis `H0: R @ beta = r`, where `R` (`restriction_matrix`) is
    a `(q, k)` matrix encoding `q` linear restrictions on the `k` coefficients and `r`
    (`restriction_values`) is a length-`q` vector of hypothesized values (zero by
    default). This generalizes the single-coefficient t-test reported on every fitted
    regression to arbitrary linear combinations of coefficients -- e.g.
    testing that two coefficients are jointly zero (`R` with two one-hot rows),
    that one coefficient equals a specific non-zero value (`R` a single one-hot row,
    `r` that value), or that two coefficients are equal to each other
    (`R = [[0, 1, -1, 0, ...]]`, `r = 0`). The test statistic is:

    - W = (R @ beta_hat - r)' @ (R @ Cov(beta_hat) @ R')^-1 @ (R @ beta_hat - r)

    Which is chi-squared(q) distributed asymptotically. `W / q` also has a natural
    small-sample $$F(q, n - k)$$ interpretation and is reported alongside the chi-squared
    version -- for a single restriction (`q = 1`) this F-statistic is an exact
    algebraic identity with the corresponding coefficient's own squared t-statistic
    (`F = t^2`), since both use the same `Cov(beta_hat)`. `Cov(beta_hat)` is the fit's
    own covariance estimator, and the F denominator degrees of freedom are `n - k`, or
    the number of clusters minus one for a cluster-robust fit. When restrictions are
    linearly dependent, the inverse is the Moore-Penrose pseudo-inverse and `q` counts
    the independent ones (see `least_squares_model.get_wald_statistic`).

    For more information about the method, see the following paper:

    - Wald, A. (1943). "Tests of Statistical Hypotheses Concerning Several Parameters
    When the Number of Observations is Large." Transactions of the American
    Mathematical Society, 54(3), 426-482.

    Referenced against:
    - statsmodels, RegressionResults.wald_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.wald_test.html

    Args:
        result (dict): The fitted model whose coefficients are being
        tested.
        restriction_matrix (np.ndarray): The `(q, k)` restriction matrix `R`, `k`
        matching `result["n_parameters"]`.
        restriction_values (np.ndarray | None, optional): The length-`q` vector `r`
        of hypothesized values. Defaults to None, i.e. `r = 0` (the restrictions are
        all "equals zero").

    Returns:
        pd.Series: The Wald (chi-squared) statistic and its p-value, the small-sample
        F-statistic and its p-value, the number of restrictions `q`, and whether the
        restrictions are rejected at the 5% level (based on the chi-squared p-value).

    Raises:
        ValueError: If `restriction_matrix`'s number of columns does not match
        `result["n_parameters"]`, or `restriction_values`'s length does not match
        `restriction_matrix`'s number of rows.

    """
    restriction_matrix = np.atleast_2d(np.asarray(restriction_matrix, dtype=float))
    n_restrictions, n_coefficients = restriction_matrix.shape

    if n_coefficients != result["n_parameters"]:
        raise InvalidArgumentError(
            f"restriction_matrix has {n_coefficients} columns but the fitted model "
            f'has {result["n_parameters"]} coefficients -- these must match.'
        )

    if restriction_values is None:
        restriction_values = np.zeros(n_restrictions)
    else:
        restriction_values = np.asarray(restriction_values, dtype=float).ravel()
        if restriction_values.shape[0] != n_restrictions:
            raise InvalidArgumentError(
                f"restriction_values has {restriction_values.shape[0]} entries but "
                f"restriction_matrix has {n_restrictions} rows -- these must match."
            )

    _require_fit(result)
    wald_statistic, independent_restrictions = get_wald_statistic(
        result["coefficients"],
        result["covariance_matrix"],
        restriction_matrix,
        restriction_values,
    )

    chi2_p_value = float(stats.chi2.sf(wald_statistic, independent_restrictions))
    f_statistic = wald_statistic / independent_restrictions
    f_p_value = float(
        stats.f.sf(
            f_statistic,
            independent_restrictions,
            result["inference_degrees_of_freedom"],
        )
    )

    return pd.Series(
        {
            "Wald Statistic (Chi2)": wald_statistic,
            "Chi2 P-Value": chi2_p_value,
            "F-Statistic": f_statistic,
            "F P-Value": f_p_value,
            "Restrictions (q)": independent_restrictions,
            "Reject Restrictions (5%)": bool(chi2_p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_likelihood_ratio_test(
    result_restricted: dict, result_unrestricted: dict
) -> pd.Series:
    """
    Calculate a nested-model Likelihood Ratio (LR) test: whether the extra regressors of a
    larger regression jointly raise its likelihood above that of a smaller one nested in it.

    The test is the Maximum Likelihood analogue of the F-test of `get_f_test`.

    Also known as: LR test, Wilks' likelihood ratio test.

    Given the same "restricted vs. unrestricted" pair of nested OLS-family models as
    `get_f_test`, this instead compares them via the ratio of their (Gaussian)
    likelihoods rather than an exact F-distribution. For linear-Gaussian models the LR
    statistic reduces to a simple function of each model's Residual Sum of Squares
    (RSS):

    - LR = -2 * (ln L_restricted - ln L_unrestricted) = n * ln(RSS_restricted / RSS_unrestricted)

    Which is asymptotically chi-squared(q) distributed under the null that the `q`
    extra regressors in the unrestricted model are all jointly zero, where
    `q = k_unrestricted - k_restricted`. Unlike the F-test (which is exact in finite
    samples under the classical assumptions), the LR test's chi-squared distribution
    is only an asymptotic (large-`n`) approximation -- the two tests should agree
    for large samples and can diverge somewhat for small ones.

    For more information about the method, see the following paper:

    - Wilks, S.S. (1938). "The Large-Sample Distribution of the Likelihood Ratio for
    Testing Composite Hypotheses." Annals of Mathematical Statistics, 9(1), 60-62.

    Referenced against:
    - statsmodels, RegressionResults.compare_lr_test: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.compare_lr_test.html

    Args:
        result_restricted (dict): The fitted restricted model (fewer
        regressors).
        result_unrestricted (dict): The fitted unrestricted model (more
        regressors, nesting `result_restricted`).

    Returns:
        pd.Series: The LR statistic, its degrees of freedom (`q`), its p-value, and
        whether the restrictions are rejected at the 5% level.

    Raises:
        ValueError: If `result_unrestricted` does not have strictly more parameters
        than `result_restricted`, or if the two were not fit on the same number of
        observations.

    Notes:
        The log-likelihoods are those of the fits themselves (with the WLS weights or GLS
        covariance structure), whichever covariance estimator they used.
    """
    q = _validate_nested_models(result_restricted, result_unrestricted)
    _require_fit(result_restricted)
    _require_fit(result_unrestricted)

    lr_statistic = -2 * (
        result_restricted["log_likelihood"] - result_unrestricted["log_likelihood"]
    )
    p_value = stats.chi2.sf(
        lr_statistic,
        result_restricted["degrees_of_freedom"]
        - result_unrestricted["degrees_of_freedom"],
    )

    return pd.Series(
        {
            "LR Statistic": float(max(lr_statistic, 0.0)),
            "Degrees of Freedom": q,
            "P-Value": float(p_value),
            "Reject Restrictions (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def _combine_regressors(
    *parts: pd.DataFrame | pd.Series | np.ndarray | None,
) -> tuple[np.ndarray, list[str]]:
    """
    Column-stacks any number of regressor blocks (each a `pd.DataFrame`, `pd.Series`,
    `np.ndarray`, or `None`, which is skipped) into a single design matrix plus a
    combined list of feature names, reusing `regression_model._to_design_matrix` for
    each individual block so every accepted input type is handled consistently with
    the rest of this module.
    """
    values_list = []
    names_list: list[str] = []

    for part in parts:
        if part is None:
            continue
        values, names = _to_design_matrix(part, add_constant=False)
        values_list.append(values)
        names_list.extend(names)

    if not values_list:
        raise InvalidArgumentError("At least one regressor block must be provided.")

    return np.column_stack(values_list), names_list


def get_hausman_wu_test(
    y: pd.Series | np.ndarray,
    x_suspect: pd.Series | np.ndarray,
    instruments: pd.DataFrame | pd.Series | np.ndarray,
    x_other: pd.DataFrame | pd.Series | np.ndarray | None = None,
) -> pd.Series:
    """
    Calculate a regression-based Hausman-Wu test: whether a regressor is endogenous,
    correlated with the error term, so that OLS is biased and an instrumental-variables fit
    is needed.

    Also known as: Hausman test, Durbin-Wu-Hausman test, regression test for
    endogeneity.

    OLS requires regressors to be uncorrelated with the error term
    (`Cov(x, e) = 0`); when that fails (e.g. due to an omitted confounder, reverse
    causality, or measurement error) `x_suspect` is "endogenous" and OLS is biased,
    calling for an instrumental-variables approach instead (see
    `causal_inference_model.get_iv_2sls`). This function builds the classic two-regression
    version from `regression_model.get_ols`, useful to test endogeneity before committing
    to a full IV fit. This test operationalizes the Durbin-Wu-Hausman
    idea as two auxiliary OLS regressions:

    1. Regress `x_suspect` on `instruments` (and `x_other`, if given) and keep the
    residuals `v_hat` -- the part of `x_suspect` NOT explained by the instruments.
    2. Regress `y` on `x_suspect`, `v_hat` (and `x_other`), and test whether `v_hat`'s
    coefficient is significantly different from zero.

    If `x_suspect` were truly exogenous, `v_hat` (measurement noise/instrument-driven
    variation) would carry no additional information about `y` once `x_suspect`
    itself is already included, so its coefficient should be statistically zero. A
    significant coefficient on `v_hat` means the part of `x_suspect` that is
    correlated with the instruments' "exogenous variation" behaves differently from
    the part that isn't -- the signature of `x_suspect` being correlated with the
    structural error term, i.e. genuinely endogenous.

    For more information about the method, see the following papers:

    - Wu, D-M. (1973). "Alternative Tests of Independence Between Stochastic
    Regressors and Disturbances." Econometrica, 41(4), 733-750.
    - Hausman, J.A. (1978). "Specification Tests in Econometrics." Econometrica,
    46(6), 1251-1271.

    Shares similar logic:
    - linearmodels, IVResults.wu_hausman: https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.results.IVResults.wu_hausman.html

    Args:
        y (pd.Series | np.ndarray): The dependent variable, shape `(n,)`.
        x_suspect (pd.Series | np.ndarray): The (possibly endogenous) regressor being
        tested, shape `(n,)`.
        instruments (pd.DataFrame | pd.Series | np.ndarray): One or more instruments
        for `x_suspect` -- variables correlated with `x_suspect` but not, under the
        maintained identifying assumption, directly with `y`'s error term.
        x_other (pd.DataFrame | pd.Series | np.ndarray | None, optional): Any other
        (assumed exogenous) regressors to include in both auxiliary regressions.
        Defaults to None.

    Returns:
        pd.Series: The coefficient on `v_hat`, its t-statistic and p-value (from the
        second-stage regression), and whether `x_suspect` is flagged as endogenous at
        the 5% level.

    Raises:
        TypeError: If any input is not one of the accepted types.
        ValueError: If there are not more observations than parameters in either
        auxiliary regression, or `instruments`/`x_other` is empty.
    """
    y_values = _to_target_vector(y)
    x_suspect_matrix, x_suspect_names = _to_design_matrix(x_suspect, add_constant=False)
    x_suspect_values = x_suspect_matrix.ravel()

    stage_one_design, _ = _combine_regressors(instruments, x_other)
    stage_one = get_ols(x_suspect_values, stage_one_design, add_constant=True)
    v_hat = stage_one["residuals"]

    stage_two_parts = [x_suspect_matrix, v_hat.reshape(-1, 1)]
    stage_two_names = [x_suspect_names[0], "Residual"]

    if x_other is not None:
        other_values, other_names = _to_design_matrix(x_other, add_constant=False)
        stage_two_parts.append(other_values)
        stage_two_names.extend(other_names)

    stage_two_design = pd.DataFrame(
        np.column_stack(stage_two_parts), columns=stage_two_names
    )
    stage_two = get_ols(y_values, stage_two_design, add_constant=True)

    residual_index = stage_two["feature_names"].index("Residual")
    v_hat_coefficient = float(stage_two["coefficients"][residual_index])
    t_statistic = float(stage_two["t_statistics"][residual_index])
    p_value = float(stage_two["p_values"][residual_index])

    return pd.Series(
        {
            "V-Hat Coefficient": v_hat_coefficient,
            "t-Statistic": t_statistic,
            "Degrees of Freedom": stage_two["degrees_of_freedom"],
            "P-Value": p_value,
            "Endogenous (5%)": bool(p_value < SIGNIFICANCE_LEVEL),
        }
    )


def get_grs_test(excess_returns: pd.DataFrame, factors: pd.DataFrame) -> pd.Series:
    """
    Calculate the Gibbons, Ross and Shanken (GRS) test: whether a factor model prices a set of
    assets, judged by whether the intercepts (alphas) of their time-series regressions on the
    factors are all zero together.

    Testing each alpha on its own ignores that the regressions' errors are correlated; the GRS
    statistic tests them jointly and has an exact F distribution when the errors are normal.
    It also reads as the gap in squared Sharpe ratios: the alphas are zero exactly when the
    factors' tangency portfolio is as good as the one of the factors and the assets together.

    The formula is as follows:

    - r_{i,t} = alpha_i + beta_i' * f_t + epsilon_{i,t}
    - hat(Sigma) = hat(epsilon)' * hat(epsilon) / T
    - hat(Omega) = sum(t=1..T, g_t * g_t') / T
    - g_t = f_t - bar(f)
    - GRS = ((T - N - L) / N) * hat(alpha)' * hat(Sigma)^(-1) * hat(alpha) / (1 + bar(f)' * hat(Omega)^(-1) * bar(f))
    - hat(theta_p)^2 = bar(f)' * hat(Omega)^(-1) * bar(f)
    - hat(theta)^2 = hat(theta_p)^2 + hat(alpha)' * hat(Sigma)^(-1) * hat(alpha)

    with the regression for each asset i fitted by least squares on the T dates all assets
    and factors have. $$hat(Sigma)$$ is the covariance of the residuals and $$hat(Omega)$$ that of
    the factors, both maximum likelihood estimates. GRS is F-distributed with N and
    $$T - N - L$$ degrees of freedom, for N assets and L factors. $$hat(theta_p)^2$$ and
    $$hat(theta)^2$$ are the squared Sharpe ratios of the factors and of the factors and assets.

    For more information, see the following paper:

    - Gibbons, M.R., Ross, S.A. and Shanken, J. (1989). "A Test of the Efficiency of a Given
    Portfolio." Econometrica, 57(5), 1121-1152.

    Shares similar logic:
    - statsmodels, OLS: https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html

    Args:
        excess_returns (pd.DataFrame): The excess returns of the assets, a column per asset.
        factors (pd.DataFrame): The factor returns (excess returns or long-short returns), a
            column per factor, on the same dates.

    Returns:
        pd.Series: The GRS statistic, its p-value, the mean absolute alpha, the squared Sharpe
        ratios of the factors and of factors and assets together, and the observations,
        assets and factors. NaN when there are not more dates than assets and factors.

    Notes:
    - GRS (1989) is identical to ((T - N - L) / N)·(|Σ̂ᵣ| / |Σ̂| - 1), with Σ̂ᵣ the residual
    covariance of the regressions without an intercept, the likelihood ratio form.
    """
    data = pd.concat([excess_returns, factors], axis=1, join="inner").dropna()
    assets = excess_returns.shape[1]
    factor_count = factors.shape[1]
    observations = len(data)
    result = {
        "GRS Statistic": np.nan,
        "P-Value": np.nan,
        "Mean Absolute Alpha": np.nan,
        "Squared Sharpe Ratio Factors": np.nan,
        "Squared Sharpe Ratio Factors and Assets": np.nan,
        "Observations": observations,
        "Assets": assets,
        "Factors": factor_count,
    }

    if observations <= assets + factor_count:
        return pd.Series(result)

    returns = data.iloc[:, :assets].to_numpy(dtype=float)
    factor_values = data.iloc[:, assets:].to_numpy(dtype=float)
    design = np.column_stack([np.ones(observations), factor_values])
    coefficients, *_ = np.linalg.lstsq(design, returns, rcond=None)
    residuals = returns - design @ coefficients
    alphas = coefficients[0]

    residual_covariance = residuals.T @ residuals / observations
    factor_mean = factor_values.mean(axis=0)
    centered = factor_values - factor_mean
    factor_covariance = centered.T @ centered / observations

    alpha_term = float(alphas @ np.linalg.solve(residual_covariance, alphas))
    factor_sharpe = float(factor_mean @ np.linalg.solve(factor_covariance, factor_mean))
    denominator_degrees = observations - assets - factor_count
    statistic = denominator_degrees / assets * alpha_term / (1 + factor_sharpe)

    return pd.Series(
        result
        | {
            "GRS Statistic": statistic,
            "P-Value": float(stats.f.sf(statistic, assets, denominator_degrees)),
            "Mean Absolute Alpha": float(np.mean(np.abs(alphas))),
            "Squared Sharpe Ratio Factors": factor_sharpe,
            "Squared Sharpe Ratio Factors and Assets": factor_sharpe + alpha_term,
        }
    )
